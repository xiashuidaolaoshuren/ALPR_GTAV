"""Helpers for the real-GPU acceptance smoke tests.

The smoke tests talk to a real server process over HTTP, so these helpers cover
child-process lifecycle, polling, SSE parsing and frame extraction from local
clips.
"""

from collections.abc import Callable
from dataclasses import dataclass
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import httpx
import numpy as np

SERVER_START_TIMEOUT = 240.0
JOB_TIMEOUT = 900.0
TERMINAL_STATUSES = {"done", "failed", "cancelled"}

Event = tuple[Optional[str], Optional[int], dict]


@dataclass(frozen=True)
class SmokeInputs:
    """Local clips and device used by the smoke run."""

    day: Path
    night: Path
    long: Path
    device: str


@dataclass
class RunningServer:
    """A real app running in a child process on a temporary jobs root."""

    process: subprocess.Popen
    url: str
    jobs_root: Path
    log_path: Path

    def stop(self) -> None:
        """Stop the server if it is still running."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)

    def kill(self) -> None:
        """Hard-kill the server, as a crash or power loss would."""
        self.process.kill()
        self.process.wait(timeout=30)


def log_tail(path: Path, lines: int = 60) -> str:
    """Return the last lines of a server log, or a note when it is missing.

    Args:
        path: Server log file to read.
        lines: Number of trailing lines to keep.

    Returns:
        The tail of the log, or ``"(no server log)"``/``"(empty server log)"``.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "(no server log)"
    return "\n".join(text.splitlines()[-lines:]) or "(empty server log)"


def wait_for_health(
    server: RunningServer, timeout: float = SERVER_START_TIMEOUT
) -> dict[str, Any]:
    """Poll ``/api/health`` until the server is up or the deadline passes.

    Args:
        server: Running server to probe.
        timeout: Maximum seconds to wait for a healthy response.

    Returns:
        The health response body once the server answers 200.

    Raises:
        AssertionError: The process exited or never became healthy in time.
    """
    deadline = time.monotonic() + timeout
    last = "no response yet"
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise AssertionError(
                f"Server exited with code {server.process.returncode} during startup.\n"
                f"Log tail:\n{log_tail(server.log_path)}"
            )
        try:
            response = httpx.get(f"{server.url}/api/health", timeout=5.0)
            if response.status_code == 200:
                return response.json()
            last = f"HTTP {response.status_code}"
        except httpx.HTTPError as exc:
            last = repr(exc)
        time.sleep(0.5)
    raise AssertionError(
        f"Server was not healthy within {timeout:g} s ({last}).\n"
        f"Log tail:\n{log_tail(server.log_path)}"
    )


def submit_job(client: httpx.Client, clip: Path) -> dict[str, Any]:
    """Upload one clip as a new job and return the queued job.

    Args:
        client: HTTP client bound to a running server.
        clip: Local video file to upload.

    Returns:
        The queued job as returned by ``POST /api/jobs``.

    Raises:
        AssertionError: The server did not accept the upload with HTTP 202.
    """
    with clip.open("rb") as handle:
        response = client.post(
            "/api/jobs", files={"file": (clip.name, handle, "video/mp4")}
        )
    assert response.status_code == 202, response.text
    return response.json()


def wait_for_job(
    client: httpx.Client,
    job_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    what: str,
    timeout: float = JOB_TIMEOUT,
) -> dict[str, Any]:
    """Poll one job until ``predicate`` holds.

    Args:
        client: HTTP client bound to a running server.
        job_id: Job to poll.
        predicate: Condition on the job body that ends the poll.
        what: Description of the awaited state for the failure message.
        timeout: Maximum seconds to poll.

    Returns:
        The first job body that satisfies ``predicate``.

    Raises:
        AssertionError: The deadline passed; the last seen job is included.
    """
    deadline = time.monotonic() + timeout
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.text
        job = response.json()
        if predicate(job):
            return job
        time.sleep(0.05)
    raise AssertionError(
        f"Job {job_id} did not reach {what} within {timeout:g} s: {json.dumps(job)}"
    )


def extract_frame(clip: Path, index: int) -> np.ndarray:
    """Return the 0-based source frame ``index`` of ``clip`` as BGR pixels.

    Args:
        clip: Video file to decode.
        index: 0-based frame number to read.

    Returns:
        The decoded frame as a BGR array.

    Raises:
        AssertionError: The clip cannot be opened or has no such frame.
    """
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise AssertionError(f"Cannot open clip {clip}")
    try:
        frame = None
        for _ in range(index + 1):
            ok, frame = capture.read()
            if not ok:
                raise AssertionError(f"Clip {clip} has no frame {index}")
        return frame
    finally:
        capture.release()


def png_bytes(frame: np.ndarray) -> bytes:
    """Encode one BGR frame as PNG bytes for the image endpoint.

    Args:
        frame: BGR frame to encode.

    Returns:
        The encoded PNG bytes.

    Raises:
        AssertionError: OpenCV could not encode the frame.
    """
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise AssertionError("Could not encode the frame as PNG")
    return encoded.tobytes()


def read_sse(response: httpx.Response) -> list[Event]:
    """Read an SSE body into ``(event, id, data)`` tuples up to the terminal event.

    Args:
        response: Streaming GET response for a job's ``/events`` endpoint.

    Returns:
        The parsed events in order, including the final ``done`` or ``error``.
    """
    events: list[Event] = []
    block: dict[str, str] = {}
    for raw_line in response.iter_lines():
        line = raw_line.rstrip("\r")
        if line == "":
            if "data" in block:
                raw_id = block.get("id")
                events.append(
                    (
                        block.get("event"),
                        int(raw_id) if raw_id is not None else None,
                        json.loads(block["data"]),
                    )
                )
                if events[-1][0] in {"done", "error"}:
                    break
            block = {}
            continue
        if line.startswith(":"):
            continue  # keep-alive comment
        key, _, value = line.partition(":")
        block[key.strip()] = value.lstrip()
    return events
