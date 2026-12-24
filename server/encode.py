"""Video encoding helpers for the ALPR server."""

import importlib.util
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

BROWSER_CODECS = ("avc1", "H264", "X264")
BROWSER_WARNING = "Video may not play in browsers; download it to view."


def probe_browser_codec(
    candidates: tuple[str, ...], fps: float, size: tuple[int, int], workdir: Path,
) -> Optional[str]:
    """Probe candidates by writing and decoding a frame and checking its codec tag."""
    for codec in candidates:
        path = None
        writer = None
        try:
            with tempfile.NamedTemporaryFile(prefix=".probe-", suffix=".mp4", dir=workdir,
                                             delete=False) as tmp:
                path = Path(tmp.name)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
            if not writer.isOpened():
                continue
            writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
            writer.release()
            writer = None
            if not video_is_valid(path, 1):
                continue
            capture = cv2.VideoCapture(str(path))
            try:
                fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
                tag = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4)).lower()
            finally:
                capture.release()
            if tag in {"avc1", "avc3", "h264"}:
                return codec
        except (OSError, cv2.error, TypeError, ValueError):
            continue
        finally:
            if writer is not None:
                writer.release()
            if path is not None:
                path.unlink(missing_ok=True)
    return None


def video_is_valid(path: str | Path, expected_frames: int) -> bool:
    """Check that a nonempty video opens and its first and last frames decode."""
    path = Path(path)
    try:
        if expected_frames <= 0 or not path.is_file() or path.stat().st_size == 0:
            return False
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FRAME_COUNT) < expected_frames:
                return False
            if not capture.read()[0]:
                return False
            if expected_frames == 1:
                return True
            capture.set(cv2.CAP_PROP_POS_FRAMES, expected_frames - 1)
            return bool(capture.read()[0])
        finally:
            capture.release()
    except (OSError, cv2.error):
        return False


CONVERT_TIMEOUT_S = 600


def convert_to_h264(src: str | Path, dst: str | Path) -> bool:
    """Convert a staged video to browser-friendly H.264, without raising on failure."""
    exe = find_ffmpeg() or "ffmpeg"
    command = [
        exe, "-hide_banner", "-i", str(src), "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-movflags", "+faststart", "-y", str(dst),
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=CONVERT_TIMEOUT_S)
        if result.returncode == 0:
            return True
        logger.warning("FFmpeg conversion failed with exit code %s: %s", result.returncode,
                       result.stderr.decode("utf-8", errors="replace")[-2000:])
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("FFmpeg conversion could not run: %s", exc)
    try:
        Path(dst).unlink(missing_ok=True)
    except OSError:
        pass
    return False


@dataclass(frozen=True)
class EncodeResult:
    """Result of finalizing an annotated video."""

    path: Optional[Path]
    warnings: list[str]


class VideoEncoder:
    """Write annotated video frames."""

    def __init__(
        self,
        path: str | Path,
        fps: float,
        width: int,
        height: int,
        *,
        probe: Callable[..., Optional[str]] = probe_browser_codec,
        ffmpeg: Optional[Callable[[], bool]] = None,
        convert: Callable[[Path, Path], bool] = convert_to_h264,
    ) -> None:
        """Open an encoder for one output video.

        Args:
            path: Final video path. Its parent directory must exist.
            fps: Output frame rate.
            width: Frame width in pixels.
            height: Frame height in pixels.
            probe: Direct browser-codec probe. Tests can inject a result instead of
                probing. Used when conversion fails and no FFmpeg is available.
            ffmpeg: Availability check. The real check is used when this is omitted.
            convert: H.264 conversion tried first when FFmpeg is available.

        Raises:
            FileNotFoundError: If the output directory does not exist.
        """
        self.path = Path(path)
        if not self.path.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {self.path.parent}")
        self._probe = probe
        self._fps = fps
        self._size = (width, height)
        self.ffmpeg = (ffmpeg or ffmpeg_available)()
        if self.ffmpeg:
            codec = None
            self.staged = True
        else:
            codec = probe(BROWSER_CODECS, fps, (width, height), self.path.parent)
            self.staged = codec is None
        self.convert = convert
        self.staging_path = self.path.with_name(self.path.stem + ".staging.mp4")
        if self.staged:
            codec = "mp4v"
        writer_path = self.staging_path if self.staged else self.path

        def open_writer(target: Path, tag: str) -> Any:
            try:
                writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*tag),
                                         fps, (width, height))
                if writer.isOpened():
                    return writer
                writer.release()
            except cv2.error:
                pass
            return None

        self.writer = open_writer(writer_path, codec)
        if self.staged and self.writer is None:
            self.staging_path.unlink(missing_ok=True)
            self.staging_path = self.path.with_name(self.path.stem + ".staging.avi")
            self.writer = open_writer(self.staging_path, "XVID")
        self.failed = self.writer is None
        self.frames = 0
        self.result: Optional[EncodeResult] = None

    def discard(self) -> None:
        """Release and remove incomplete encoder output."""
        if self.result is not None:
            return
        if self.writer is not None:
            self.writer.release()
        self.path.unlink(missing_ok=True)
        self.staging_path.unlink(missing_ok=True)
        self.result = EncodeResult(None, ["Video was discarded."])

    def write(self, frame: np.ndarray) -> None:
        """Write one frame."""
        if not self.failed and self.result is None:
            try:
                self.writer.write(frame)
                self.frames += 1
            except cv2.error:
                self.failed = True

    def finalize(self) -> EncodeResult:
        """Close the video and return its location."""
        if self.result is not None:
            return self.result
        self.result = self._finalize()
        return self.result

    def _reencode_direct(self) -> bool:
        """Copy the staged frames into a direct browser codec; False if none works."""
        codec = self._probe(BROWSER_CODECS, self._fps, self._size, self.path.parent)
        if codec is None:
            return False
        self.path.unlink(missing_ok=True)
        capture = cv2.VideoCapture(str(self.staging_path))
        writer = None
        copied = False
        try:
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*codec),
                                     self._fps, self._size)
            if writer.isOpened():
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    writer.write(frame)
                copied = True
        except cv2.error:
            pass
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if copied and video_is_valid(self.path, self.frames):
            return True
        # Delete only after the writer is released; Windows locks open files.
        self.path.unlink(missing_ok=True)
        return False

    def _finalize(self) -> EncodeResult:
        if self.writer is not None:
            self.writer.release()
        if self.failed:
            self.path.unlink(missing_ok=True)
            self.staging_path.unlink(missing_ok=True)
            return EncodeResult(None, ["Video could not be created."])
        if self.staged:
            if self.ffmpeg and self.convert(self.staging_path, self.path):
                if video_is_valid(self.path, self.frames):
                    self.staging_path.unlink(missing_ok=True)
                    return EncodeResult(self.path, [])
                logger.warning("FFmpeg produced an invalid video: %s", self.path)
            if not video_is_valid(self.staging_path, self.frames):
                self.staging_path.unlink(missing_ok=True)
                self.path.unlink(missing_ok=True)
                return EncodeResult(None, ["Video could not be created."])
            if self.ffmpeg and self._reencode_direct():
                self.staging_path.unlink(missing_ok=True)
                return EncodeResult(self.path, [])
            fallback_path = self.path.with_suffix(self.staging_path.suffix)
            if fallback_path != self.path:
                self.path.unlink(missing_ok=True)
            self.staging_path.replace(fallback_path)
            warnings = [BROWSER_WARNING]
            if self.ffmpeg:
                warnings.append("Video conversion failed.")
            return EncodeResult(fallback_path, warnings)
        if not video_is_valid(self.path, self.frames):
            self.path.unlink(missing_ok=True)
            return EncodeResult(None, ["Video could not be created."])
        return EncodeResult(self.path, [])


def find_ffmpeg() -> Optional[str]:
    """Return an executable FFmpeg path (PATH, then imageio-ffmpeg), or None."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    if importlib.util.find_spec("imageio_ffmpeg") is None:
        return None
    import imageio_ffmpeg

    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (OSError, RuntimeError):
        return None


def ffmpeg_available() -> bool:
    """Return whether FFmpeg can be executed within a bounded time."""
    exe = find_ffmpeg()
    if not exe:
        return False
    try:
        result = subprocess.run(
            [exe, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
