"""Build static, browser-playable demo samples through the real job runner."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlsplit

import cv2

# Allow running by path (`python scripts/build_demo_samples.py`).
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from server.encode import BROWSER_WARNING, video_is_valid
from server.jobs.manager import JobManager
from server.jobs.store import Job, JobStore
from server.routes.jobs import public_job

MAX_SAMPLE_SECONDS = 15.0
MAX_SAMPLE_BYTES = 10_000_000
DEFAULT_PROBE_TIMEOUT = 60.0
JOB_TIMEOUT_SECONDS = 1800.0
DEFAULT_OUTPUT = Path("web/public/samples")
SAMPLE_VIDEO_NAME = "annotated.mp4"
SAMPLE_FILE_NAMES = (
    "job.json",
    "summary.json",
    "summary.csv",
    "plates.json",
    "plates.csv",
    SAMPLE_VIDEO_NAME,
)

CaptureFactory = Callable[..., Any]


class SampleError(Exception):
    """A sample could not be generated or failed a release check."""


@dataclass(frozen=True)
class SampleSpec:
    """One published sample slot and its neutral display filename."""

    key: str
    display_name: str


SAMPLE_SPECS = (
    SampleSpec("day", "clear-day.mp4"),
    SampleSpec("night", "rainy-night.mp4"),
)


@dataclass(frozen=True)
class ClipInfo:
    """Frame timing reported by OpenCV for one clip."""

    fps: float
    frame_count: int
    duration: float


def probe_clip(
    path: str | Path, *, capture_factory: CaptureFactory = cv2.VideoCapture
) -> ClipInfo:
    """Read clip timing and enforce the sample duration limit.

    Args:
        path: Video clip to inspect.
        capture_factory: OpenCV-compatible capture constructor.

    Returns:
        The clip's frame rate, frame count and duration.

    Raises:
        SampleError: The clip cannot be opened or has invalid or excessive timing.
    """
    capture = capture_factory(str(path))
    try:
        if not capture.isOpened():
            raise SampleError(f"Could not open clip: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0:
        raise SampleError(f"Clip has an invalid frame rate: {fps!r}")
    if not math.isfinite(frames) or frames <= 0:
        raise SampleError(f"Clip has an invalid frame count: {frames!r}")
    duration = frames / fps
    if duration > MAX_SAMPLE_SECONDS + 1e-9:
        raise SampleError(
            f"Clip duration {duration:.2f} s exceeds the {MAX_SAMPLE_SECONDS:g} s sample limit."
        )
    return ClipInfo(fps=fps, frame_count=int(frames), duration=duration)


def _output_name(snapshot: Mapping[str, Any]) -> str:
    """Return the recorded annotated video basename, rejecting paths and absence."""
    video_info = snapshot.get("video_info") or {}
    name = video_info.get("output")
    if not isinstance(name, str) or not name:
        raise SampleError("Sample has no annotated video output.")
    if Path(name).name != name or name in {".", ".."}:
        raise SampleError(f"Invalid annotated video output name: {name!r}")
    return name


def public_snapshot(manager: JobManager, job_id: str) -> dict[str, Any]:
    """Return a completed job's public API snapshot including its persisted summary.

    Args:
        manager: Running job manager that owns the job.
        job_id: Canonical job id.

    Returns:
        A JSON-ready dict with the same shape as ``GET /api/jobs/{id}``.

    Raises:
        SampleError: The job is not done or its persisted summary is missing.
    """
    job = manager.get(job_id)
    if job.status != "done":
        raise SampleError(f"Job ended with status {job.status!r}.")
    if job.summary is None:
        raise SampleError("Completed job has no persisted summary.")
    return public_job(job)


def package_sample(
    snapshot: Mapping[str, Any], job_dir: str | Path, target_dir: str | Path
) -> Path:
    """Copy the public detail and persisted artifacts into one sample folder.

    Args:
        snapshot: Public job snapshot to persist as ``job.json``.
        job_dir: Completed server job folder holding persisted outputs.
        target_dir: Destination folder for the sample files.

    Returns:
        The populated sample folder.

    Raises:
        SampleError: The snapshot has no valid video output or an artifact is missing.
    """
    job_dir = Path(job_dir)
    target_dir = Path(target_dir)
    artifacts = (
        "summary.json",
        "summary.csv",
        "plates.json",
        "plates.csv",
        _output_name(snapshot),
    )
    for name in artifacts:
        if not (job_dir / name).is_file():
            raise SampleError(f"Missing sample artifact: {name}")
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n"
    (target_dir / "job.json").write_text(payload, encoding="utf-8")
    for name in artifacts:
        shutil.copyfile(job_dir / name, target_dir / name)
    return target_dir


def build_index(details: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return the public list entries for the sample index in the given order.

    Each entry has the API list shape, so its ``summary`` is always ``None`` even
    when the detail snapshot carries rows.

    Args:
        details: Public job detail snapshots in display order (day, then night).

    Returns:
        New public job dictionaries with ``summary`` set to ``None``.
    """
    index: list[dict[str, Any]] = []
    for detail in details:
        entry = dict(detail)
        entry["summary"] = None
        index.append(entry)
    return index


def render_index(details: Sequence[Mapping[str, Any]]) -> str:
    """Serialize the public sample index as deterministic JSON text.

    Args:
        details: Public job detail snapshots in display order (day, then night).

    Returns:
        Indented JSON text of the list-shaped entries with ``summary`` set to
        ``None``, ending in a newline.
    """
    return json.dumps(build_index(details), indent=2, ensure_ascii=False) + "\n"


def enforce_sample_byte_cap(sample_dir: str | Path, label: str) -> int:
    """Reject a sample folder whose six files exceed the 10 MB total cap.

    Args:
        sample_dir: Sample folder containing the six published files.
        label: Sample name used in error messages.

    Returns:
        The total size of the sample folder's published files in bytes.

    Raises:
        SampleError: An expected sample file is missing or the total is too large.
    """
    sample_dir = Path(sample_dir)
    total = 0
    for name in SAMPLE_FILE_NAMES:
        path = sample_dir / name
        if not path.is_file():
            raise SampleError(f"{label}: missing sample artifact: {name}")
        total += path.stat().st_size
    if total > MAX_SAMPLE_BYTES:
        raise SampleError(
            f"{label}: sample size {total} bytes exceeds the 10 MB limit "
            f"({MAX_SAMPLE_BYTES} bytes)."
        )
    return total


def validate_sample_video(
    snapshot: Mapping[str, Any],
    job_dir: str | Path,
    *,
    valid_check: Callable[[Path, int], bool] = video_is_valid,
    capture_factory: CaptureFactory = cv2.VideoCapture,
) -> Path:
    """Check that a completed job has a usable, browser-sized annotated MP4.

    Args:
        snapshot: Public job detail snapshot.
        job_dir: Job folder holding the annotated output.
        valid_check: Media integrity probe accepting a path and expected frame count.
        capture_factory: OpenCV-compatible capture constructor for duration probing.

    Returns:
        The validated annotated video path.

    Raises:
        SampleError: The output is absent, not an MP4, warned as non-browser-playable,
            undecodable, or longer than the sample duration limit.
    """
    name = _output_name(snapshot)
    if name != SAMPLE_VIDEO_NAME:
        raise SampleError(f"Sample video must be {SAMPLE_VIDEO_NAME}, got {name!r}.")
    if BROWSER_WARNING in (snapshot.get("warnings") or []):
        raise SampleError(
            "Sample video is not browser-playable (encoder fallback warning)."
        )
    video_path = Path(job_dir) / name
    if not video_path.is_file():
        raise SampleError(f"Sample annotated video is missing: {name}")
    progress = snapshot.get("progress") or {}
    processed = progress.get("frame")
    if not isinstance(processed, int) or isinstance(processed, bool) or processed <= 0:
        raise SampleError("Sample has no processed frame count.")
    if not valid_check(video_path, processed):
        raise SampleError("Sample annotated video is missing or corrupt.")
    probe_clip(video_path, capture_factory=capture_factory)
    return video_path


class BrowserProbeError(Exception):
    """The local browser playback probe could not verify the video."""


class BrowserTimeout(BrowserProbeError):
    """The browser probe did not report within its time limit."""


@dataclass(frozen=True)
class PlaybackReport:
    """Verified browser playback timings in seconds."""

    duration: float
    seek_target: float
    seeked_to: float


_PATH_BROWSER_NAMES = (
    "chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "msedge",
    "microsoft-edge",
)


def _browser_candidates() -> tuple[Path, ...]:
    """Return standard local Chrome and Edge executable locations."""
    if os.name == "nt":
        roots = (
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        )
        candidates = []
        for root in roots:
            if not root:
                continue
            base = Path(root)
            candidates.append(base / "Google/Chrome/Application/chrome.exe")
            candidates.append(base / "Microsoft/Edge/Application/msedge.exe")
        return tuple(candidates)
    if sys.platform == "darwin":
        return (
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        )
    return (
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
        Path("/usr/bin/microsoft-edge"),
    )


def locate_browser(
    explicit: Optional[str | Path] = None,
    *,
    which: Callable[[str], Optional[str]] = shutil.which,
    candidates: Optional[Sequence[Path]] = None,
) -> Path:
    """Locate a local Chrome or Edge executable for the playback probe.

    Args:
        explicit: Optional browser path or executable name supplied by the user.
        which: Executable lookup used when searching by name.
        candidates: Explicit candidate paths; defaults to standard local installs.

    Returns:
        The browser executable path.

    Raises:
        SampleError: No usable browser was found.
    """
    if explicit is not None:
        path = Path(explicit).expanduser()
        if path.is_file():
            return path
        found = which(str(explicit))
        if found:
            return Path(found)
        raise SampleError(f"Browser not found: {explicit}")
    for name in _PATH_BROWSER_NAMES:
        found = which(name)
        if found:
            return Path(found)
    search = _browser_candidates() if candidates is None else candidates
    for candidate in search:
        if candidate.is_file():
            return candidate
    raise SampleError(
        "No local Chrome or Edge browser found for playback verification; "
        "install one or pass --browser."
    )


def _finite_number(value: Any) -> Optional[float]:
    """Return a finite float for numeric report values, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def validate_playback_report(report: Optional[Mapping[str, Any]]) -> PlaybackReport:
    """Validate the browser probe's playback, midpoint seek and end report.

    Args:
        report: Report posted by the probe page, or ``None`` if none arrived.

    Returns:
        The verified playback timings.

    Raises:
        SampleError: The report is missing, failed, incomplete or inconsistent.
    """
    if report is None:
        raise SampleError("Sample video browser check returned no report.")
    if not isinstance(report, Mapping):
        raise SampleError("Sample video browser check returned an invalid report.")
    error = report.get("error")
    if error:
        raise SampleError(f"Sample video failed browser playback: {error}")
    if report.get("ok") is not True:
        raise SampleError("Sample video failed browser playback.")
    duration = _finite_number(report.get("duration"))
    if duration is None or duration <= 0:
        raise SampleError("Sample video reported an invalid duration in the browser.")
    if report.get("advanced") is not True:
        raise SampleError("Sample video did not start playing in the browser.")
    seek_target = _finite_number(report.get("seek_target"))
    seeked_to = _finite_number(report.get("seeked_to"))
    if (
        seek_target is None
        or seeked_to is None
        or report.get("seeked") is not True
        or not math.isclose(seek_target, duration / 2, abs_tol=0.01)
    ):
        raise SampleError("Sample video did not complete a midpoint seek in the browser.")
    tolerance = max(0.5, duration * 0.1)
    if abs(seeked_to - seek_target) > tolerance:
        raise SampleError("Sample video did not complete a midpoint seek in the browser.")
    if report.get("ended") is not True:
        raise SampleError("Sample video did not play to the end in the browser.")
    return PlaybackReport(duration=duration, seek_target=seek_target, seeked_to=seeked_to)


_PROBE_PAGE = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>ALPR sample playback probe</title></head>
<body>
<video id="v" muted playsinline preload="auto" src="/video.mp4"></video>
<script>
const RUN = __RUN__;
const v = document.getElementById("v");
let stage = "metadata";
let advanced = false;
let seekTarget = null;
let seeked = false;
let seekedTo = null;
let posted = false;
function post(body) {
  if (posted) return;
  posted = true;
  body.run = RUN;
  fetch("/report", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
    keepalive: true
  }).catch(() => {});
}
function fail(message) {
  post({
    ok: false,
    error: String(message || "playback failed"),
    duration: Number.isFinite(v.duration) ? v.duration : null
  });
}
v.addEventListener("error", () => {
  const err = v.error;
  fail("media error " + (err ? err.code + ": " + err.message : "unknown"));
});
v.addEventListener("loadedmetadata", () => {
  if (!Number.isFinite(v.duration) || v.duration <= 0) {
    fail("invalid duration");
    return;
  }
  v.play().catch((e) => fail("play() rejected: " + e));
});
v.addEventListener("timeupdate", () => {
  if (stage === "metadata" && v.currentTime > 0.05 && !v.paused) {
    advanced = true;
    stage = "seeking";
    seekTarget = v.duration / 2;
    v.pause();
    v.currentTime = seekTarget;
  }
});
v.addEventListener("seeked", () => {
  if (stage !== "seeking") return;
  seeked = true;
  seekedTo = v.currentTime;
  stage = "ending";
  v.play().catch((e) => fail("resume play() rejected: " + e));
});
v.addEventListener("ended", () => {
  if (stage !== "ending") return;
  stage = "done";
  post({
    ok: true,
    duration: v.duration,
    advanced: advanced,
    seek_target: seekTarget,
    seeked: seeked,
    seeked_to: seekedTo,
    ended: true,
    error: null
  });
});
window.addEventListener("unhandledrejection", (e) => fail("unhandled rejection: " + e.reason));
</script>
</body>
</html>
"""


class _ProbeBoard:
    """Thread-safe holder for the first terminal probe report."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._report: Optional[dict[str, Any]] = None

    def record(self, report: dict[str, Any]) -> None:
        """Store the first report and wake any waiter."""
        with self._lock:
            if self._report is None:
                self._report = report
                self._event.set()

    def wait(self, timeout: float) -> bool:
        """Wait until a report arrives or the timeout expires."""
        return self._event.wait(timeout)

    @property
    def report(self) -> Optional[dict[str, Any]]:
        """Return the received report, if any."""
        with self._lock:
            return self._report


def _parse_range(header: str, size: int) -> Optional[tuple[int, int]]:
    """Parse a single HTTP byte range, returning inclusive bounds."""
    if not header.startswith("bytes="):
        return None
    spec = header[len("bytes="):].strip()
    if "," in spec or "-" not in spec:
        return None
    first, _, last = spec.partition("-")
    try:
        if first == "":
            suffix = int(last)
            if suffix <= 0:
                return None
            return max(size - suffix, 0), size - 1
        start = int(first)
        end = int(last) if last else size - 1
    except ValueError:
        return None
    if start < 0 or start >= size:
        return None
    end = min(end, size - 1)
    if end < start:
        return None
    return start, end


def _make_probe_handler(
    video_path: Path, token: str, board: _ProbeBoard
) -> type[BaseHTTPRequestHandler]:
    """Build a loopback-only request handler for the probe page and video."""
    page = _PROBE_PAGE.replace("__RUN__", json.dumps(token)).encode("utf-8")

    class ProbeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            """Silence per-request console logging."""
            return

        def _send_bytes(self, status: int, payload: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD" and payload:
                self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if path == "/":
                self._send_bytes(200, page, "text/html; charset=utf-8")
            elif path == "/video.mp4":
                self._serve_video()
            elif path == "/favicon.ico":
                self._send_bytes(204, b"", "image/x-icon")
            else:
                self._send_bytes(404, b"not found", "text/plain")

        def do_HEAD(self) -> None:  # noqa: N802
            if urlsplit(self.path).path == "/video.mp4":
                self._serve_video()
            else:
                self._send_bytes(404, b"", "text/plain")

        def do_POST(self) -> None:  # noqa: N802
            if urlsplit(self.path).path != "/report":
                self._send_bytes(404, b"not found", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > 16384:
                self._send_bytes(400, b"bad report", "text/plain")
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_bytes(400, b"bad report", "text/plain")
                return
            if not isinstance(body, dict) or body.get("run") != token:
                self._send_bytes(403, b"forbidden", "text/plain")
                return
            body.pop("run", None)
            board.record(body)
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _serve_video(self) -> None:
            try:
                size = video_path.stat().st_size
            except OSError:
                self._send_bytes(404, b"not found", "text/plain")
                return
            if size <= 0:
                self._send_bytes(404, b"not found", "text/plain")
                return
            start, end = 0, size - 1
            status = 200
            range_header = self.headers.get("Range")
            if range_header:
                parsed = _parse_range(range_header, size)
                if parsed is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, end = parsed
                status = 206
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                with video_path.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = handle.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return ProbeHandler


def _stop_process(process: subprocess.Popen[Any]) -> None:
    """Terminate a browser process tree and wait for it to exit."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        try:
            process.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            try:
                process.kill()
            except OSError:
                pass
        return
    try:
        process.terminate()
        process.wait(timeout=5)
        return
    except (subprocess.TimeoutExpired, OSError):
        pass
    try:
        process.kill()
    except OSError:
        pass
    try:
        process.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass


def _remove_profile(profile: Path) -> None:
    """Best-effort removal of a browser profile after its processes stop."""
    for _ in range(20):
        if not profile.exists():
            return
        shutil.rmtree(profile, ignore_errors=True)
        if not profile.exists():
            return
        time.sleep(0.1)


class _ProbeHTTPServer(ThreadingHTTPServer):
    """Loopback server that ignores clients disconnecting during teardown."""

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        """Ignore aborted connections; surface unexpected server errors."""
        if isinstance(sys.exc_info()[1], (ConnectionError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def run_browser_probe(
    video_path: str | Path,
    browser: str | Path,
    *,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
) -> dict[str, Any]:
    """Play the video once in headless Chrome/Edge and return its probe report.

    Args:
        video_path: Candidate MP4 to verify.
        browser: Browser executable to launch.
        timeout: Maximum seconds to wait for a report.

    Returns:
        The report posted by the probe page.

    Raises:
        BrowserTimeout: No terminal report arrived in time.
        BrowserProbeError: Launch failed, the browser exited early or playback failed.
    """
    video_path = Path(video_path)
    token = secrets.token_urlsafe(24)
    board = _ProbeBoard()
    handler = _make_probe_handler(video_path, token, board)
    server = _ProbeHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(
        target=server.serve_forever, name="alpr-browser-probe-http", daemon=True
    )
    thread.start()
    profile = Path(tempfile.mkdtemp(prefix="alpr-browser-probe-"))
    process: Optional[subprocess.Popen[Any]] = None
    try:
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/?run={token}"
        command = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            "--disable-component-update",
            "--disable-sync",
            "--metrics-recording-only",
            "--mute-audio",
            "--autoplay-policy=no-user-gesture-required",
            f"--user-data-dir={profile}",
            "--window-size=640,480",
            url,
        ]
        kwargs: dict[str, Any] = {
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "stdin": subprocess.DEVNULL,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(command, **kwargs)
        except OSError as exc:
            raise BrowserProbeError(f"Could not launch browser: {exc}") from exc
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BrowserTimeout(f"Browser probe timed out after {timeout:g} s.")
            if board.wait(min(0.25, remaining)):
                report = board.report
                if report is None:
                    break
                if report.get("ok") is True:
                    return report
                raise BrowserProbeError(str(report.get("error") or "playback failed"))
            if process.poll() is not None:
                if board.wait(0.2):
                    report = board.report
                    if report is not None:
                        if report.get("ok") is True:
                            return report
                        raise BrowserProbeError(
                            str(report.get("error") or "playback failed")
                        )
                raise BrowserProbeError(
                    "Browser exited before playback could be verified."
                )
    finally:
        if process is not None:
            _stop_process(process)
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        _remove_profile(profile)


def verify_browser_playback(
    video_path: str | Path,
    *,
    browser: Optional[str | Path] = None,
    timeout: float = DEFAULT_PROBE_TIMEOUT,
    probe: Callable[..., Optional[Mapping[str, Any]]] = run_browser_probe,
    which: Callable[[str], Optional[str]] = shutil.which,
    candidates: Optional[Sequence[Path]] = None,
) -> PlaybackReport:
    """Verify real browser playback, midpoint seeking and completion.

    Args:
        video_path: Candidate annotated MP4.
        browser: Optional explicit browser executable or name.
        timeout: Maximum seconds for the browser probe.
        probe: Probe implementation; tests inject a scripted report.
        which: Executable lookup used when locating a browser.
        candidates: Browser install paths to search.

    Returns:
        The verified playback report.

    Raises:
        SampleError: No browser is available, the probe fails/times out, or its
            report does not demonstrate full playback and seeking.
    """
    browser_path = locate_browser(browser, which=which, candidates=candidates)
    video_path = Path(video_path)
    try:
        report = probe(video_path, browser_path, timeout=timeout)
    except BrowserTimeout as exc:
        raise SampleError(
            f"Sample video browser playback timed out after {timeout:g} s."
        ) from exc
    except BrowserProbeError as exc:
        raise SampleError(f"Sample video browser playback failed: {exc}") from exc
    except OSError as exc:
        raise SampleError(
            f"Could not launch browser for playback verification: {exc}"
        ) from exc
    return validate_playback_report(report)


def _default_host_loader(device: str) -> Any:
    """Load the real model host lazily so ``--help`` needs no model imports."""
    from server.models import ModelHost

    return ModelHost.load(device)


def _wait_for_job(manager: JobManager, job_id: str, *, timeout: float) -> Job:
    """Poll a submitted job until it reaches a terminal status or times out."""
    deadline = time.monotonic() + timeout
    while True:
        job = manager.get(job_id)
        if job.status in {"done", "failed", "cancelled"}:
            return job
        if time.monotonic() >= deadline:
            raise SampleError(f"job {job_id} timed out after {timeout:g} s.")
        time.sleep(0.02)


def _build_sample(
    manager: JobManager,
    store: JobStore,
    spec: SampleSpec,
    source: Path,
    staging: Path,
    *,
    browser: Optional[str | Path],
    probe_timeout: float,
    job_timeout: float,
    valid_check: Callable[[Path, int], bool],
    capture_factory: CaptureFactory,
    playback_check: Callable[..., PlaybackReport],
) -> dict[str, Any]:
    """Run one clip through the job manager and stage its checked files.

    Returns:
        The public job detail snapshot.

    Raises:
        SampleError: The job failed or timed out, or a media, playback or size
            check rejected the output.
    """
    try:
        job = manager.submit(source, {}, source_filename=spec.display_name)
    except Exception as exc:
        raise SampleError(f"could not submit job: {exc}") from exc
    finished = _wait_for_job(manager, job.id, timeout=job_timeout)
    if finished.status != "done":
        reason = finished.error or f"status {finished.status}"
        raise SampleError(f"job failed: {reason}")
    snapshot = public_snapshot(manager, job.id)
    job_dir = store.root / job.id
    video_path = validate_sample_video(
        snapshot,
        job_dir,
        valid_check=valid_check,
        capture_factory=capture_factory,
    )
    playback = playback_check(video_path, browser=browser, timeout=probe_timeout)
    if playback.duration > MAX_SAMPLE_SECONDS + 1e-9:
        raise SampleError(
            f"browser duration {playback.duration:.2f} s exceeds the "
            f"{MAX_SAMPLE_SECONDS:g} s sample limit."
        )
    package_sample(snapshot, job_dir, staging / job.id)
    enforce_sample_byte_cap(staging / job.id, spec.key)
    return snapshot


def build_samples(
    day: str | Path,
    night: str | Path,
    *,
    output: str | Path = DEFAULT_OUTPUT,
    device: str = "cuda",
    browser: Optional[str | Path] = None,
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
    host_loader: Optional[Callable[[str], Any]] = None,
    reader_factory: Optional[Callable[[Path], Any]] = None,
    encoder_factory: Optional[Callable[[Path, float, int, int], Any]] = None,
    capture_factory: CaptureFactory = cv2.VideoCapture,
    valid_check: Callable[[Path, int], bool] = video_is_valid,
    playback_check: Callable[..., Any] = verify_browser_playback,
    job_timeout: float = JOB_TIMEOUT_SECONDS,
) -> Path:
    """Run both sample clips through the job runner and publish one complete bundle.

    Args:
        day: Explicit, already-cut clear daytime clip.
        night: Explicit, already-cut rainy night clip.
        output: Destination directory; must not already exist.
        device: Model device passed to the host loader, ``cpu`` or ``cuda``.
        browser: Optional explicit browser for the playback check.
        probe_timeout: Seconds allowed for each browser playback probe.
        host_loader: Model host loader; defaults to the real server host.
        reader_factory: Video reader factory; defaults to the server reader.
        encoder_factory: Annotated encoder factory; defaults to the server encoder.
        capture_factory: OpenCV-compatible capture constructor for duration probes.
        valid_check: Media integrity probe used for the annotated output.
        playback_check: Browser playback probe used for each annotated output.
        job_timeout: Seconds to wait for each job to finish.

    Returns:
        The published output directory.

    Raises:
        SampleError: Preflight fails, a job or media/browser/size check fails, or
            the destination already exists.
    """
    output = Path(output)
    if output.exists():
        raise SampleError(f"Destination already exists: {output}")
    inputs = {"day": Path(day), "night": Path(night)}
    for spec in SAMPLE_SPECS:
        source = inputs[spec.key]
        if not source.is_file():
            raise SampleError(f"{spec.key} sample: clip not found: {source}")
        try:
            probe_clip(source, capture_factory=capture_factory)
        except SampleError as exc:
            raise SampleError(f"{spec.key} sample ({source.name}): {exc}") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=str(output.parent))
    )
    job_root = tempfile.TemporaryDirectory(prefix="alpr-demo-jobs-")
    manager: Optional[JobManager] = None
    try:
        loader = host_loader or _default_host_loader
        try:
            host = loader(device)
        except SampleError:
            raise
        except Exception as exc:
            raise SampleError(
                f"Could not load models for device {device!r}: {exc}"
            ) from exc
        store = JobStore(Path(job_root.name) / "jobs")
        manager = JobManager(
            host,
            store,
            reader_factory=reader_factory,
            encoder_factory=encoder_factory,
        )
        manager.start()
        snapshots: list[dict[str, Any]] = []
        for spec in SAMPLE_SPECS:
            try:
                snapshot = _build_sample(
                    manager,
                    store,
                    spec,
                    inputs[spec.key],
                    staging,
                    browser=browser,
                    probe_timeout=probe_timeout,
                    job_timeout=job_timeout,
                    valid_check=valid_check,
                    capture_factory=capture_factory,
                    playback_check=playback_check,
                )
            except SampleError as exc:
                raise SampleError(f"{spec.key} sample: {exc}") from exc
            snapshots.append(snapshot)
        (staging / "index.json").write_text(render_index(snapshots), encoding="utf-8")
        if output.exists():
            raise SampleError(f"Destination already exists: {output}")
        try:
            staging.rename(output)
        except OSError as exc:
            raise SampleError(
                f"Could not publish staged samples to {output}: {exc}"
            ) from exc
        return output
    finally:
        if manager is not None:
            manager.close()
        job_root.cleanup()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for sample generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run two chosen clips through the ALPR job runner and publish "
            "browser-playable static demo samples."
        )
    )
    parser.add_argument("--day", required=True, type=Path, help="Clear daytime clip")
    parser.add_argument("--night", required=True, type=Path, help="Rainy night clip")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Detection and OCR device (default: cuda)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"New output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--browser",
        default=None,
        help="Optional Chrome or Edge executable for playback verification",
    )
    parser.add_argument(
        "--probe-timeout",
        type=float,
        default=DEFAULT_PROBE_TIMEOUT,
        help=f"Seconds allowed per browser playback check (default: {DEFAULT_PROBE_TIMEOUT:g})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None, **dependencies: Any) -> int:
    """Run the sample generator CLI and return its process exit code.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
        **dependencies: Injectable boundaries for tests (host loader, reader and
            encoder factories, capture factory, media and playback checks).

    Returns:
        Zero on success, nonzero after a sample error was reported.
    """
    args = build_parser().parse_args(argv)
    try:
        destination = build_samples(
            args.day,
            args.night,
            output=args.output,
            device=args.device,
            browser=args.browser,
            probe_timeout=args.probe_timeout,
            **dependencies,
        )
    except SampleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Built demo samples at {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
