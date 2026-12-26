"""Tests for video encoding and fallback behavior."""

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import pytest
import numpy as np


def test_encode_integrity(tmp_path):
    from server.encode import video_is_valid

    path = tmp_path / "video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    assert video_is_valid(path, 5)
    assert not video_is_valid(path, 6)
    assert not video_is_valid(path, 0)
    assert not video_is_valid(tmp_path / "missing.mp4", 1)
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    assert not video_is_valid(corrupt, 1)


@pytest.mark.parametrize(
    "outcome", [0, 1, FileNotFoundError(), subprocess.TimeoutExpired("ffmpeg", 600)],
)
def test_encode_convert(tmp_path, monkeypatch, outcome):
    from server import encode

    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(returncode=outcome, stderr=b"")

    monkeypatch.setattr(encode, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)
    source, destination = tmp_path / "in.mp4", tmp_path / "out.mp4"
    if outcome != 0:
        destination.write_bytes(b"partial")
    assert encode.convert_to_h264(source, destination) is (outcome == 0)
    command = calls[0][0]
    assert command[:4] == ["ffmpeg", "-hide_banner", "-i", str(source)]
    assert command[-1] == str(destination)
    for flag in ("libx264", "yuv420p", "+faststart", "pad=ceil(iw/2)*2:ceil(ih/2)*2"):
        assert flag in command
    assert calls[0][1]["timeout"] == 600
    if outcome != 0:
        assert not destination.exists()


def test_find_ffmpeg_prefers_path_then_imageio_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import shutil
    import sys

    from server.encode import find_ffmpeg

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/ffmpeg")
    assert find_ffmpeg() == "/usr/bin/ffmpeg"

    monkeypatch.setattr(shutil, "which", lambda name: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setitem(
        sys.modules,
        "imageio_ffmpeg",
        SimpleNamespace(get_ffmpeg_exe=lambda: "/bundled/ffmpeg.exe"),
    )
    assert find_ffmpeg() == "/bundled/ffmpeg.exe"

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert find_ffmpeg() is None


def test_encode_prefers_ffmpeg_over_direct_codec(tmp_path: Path) -> None:
    from server.encode import VideoEncoder

    probe_calls = []
    convert_calls = []

    def probe(*args: Any) -> str:
        probe_calls.append(args)
        return "avc1"

    def convert(src: Path, dst: Path) -> bool:
        convert_calls.append((src, dst))
        dst.write_bytes(src.read_bytes())
        return True

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(
        path, 10, 64, 48, probe=probe, ffmpeg=lambda: True, convert=convert,
    )
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert probe_calls == []
    assert convert_calls == [(tmp_path / "annotated.staging.mp4", path)]
    assert result.path == path
    assert result.warnings == []
    assert not (tmp_path / "annotated.staging.mp4").exists()


def test_encode_failed_conversion_reencodes_directly(tmp_path: Path) -> None:
    from server.encode import VideoEncoder, video_is_valid

    probe_calls = []

    def probe(*args: Any) -> str:
        probe_calls.append(args)
        return "mp4v"

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(
        path, 10, 64, 48, probe=probe, ffmpeg=lambda: True,
        convert=lambda *args: False,
    )
    for _ in range(3):
        encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert probe_calls == [(("avc1", "H264", "X264"), 10, (64, 48), tmp_path)]
    assert result.path == path
    assert result.warnings == []
    assert video_is_valid(path, 3)
    assert not list(tmp_path.glob("*.staging.*"))


def test_encode_invalid_conversion_reencodes_directly(tmp_path: Path) -> None:
    from server.encode import VideoEncoder, video_is_valid

    def convert(src: Path, dst: Path) -> bool:
        dst.write_bytes(b"not a video")
        return True

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(
        path, 10, 64, 48, probe=lambda *args: "mp4v", ffmpeg=lambda: True,
        convert=convert,
    )
    for _ in range(3):
        encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == path
    assert result.warnings == []
    assert video_is_valid(path, 3)
    assert not list(tmp_path.glob("*.staging.*"))


def test_encode_failed_reencode_falls_back_to_mp4v(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.encode import BROWSER_WARNING, VideoEncoder, video_is_valid

    path = tmp_path / "annotated.mp4"
    real_writer = cv2.VideoWriter

    class Failing:
        """A writer that holds its output file open and fails on the first frame."""

        def __init__(self, target: str) -> None:
            self.handle = open(target, "wb")

        def isOpened(self) -> bool:
            return True

        def write(self, frame: np.ndarray) -> None:
            raise cv2.error("write failed")

        def release(self) -> None:
            self.handle.close()

    def writer(target: str, *args: Any) -> Any:
        return Failing(target) if target == str(path) else real_writer(target, *args)

    monkeypatch.setattr(cv2, "VideoWriter", writer)
    encoder = VideoEncoder(
        path, 10, 64, 48, probe=lambda *args: "mp4v", ffmpeg=lambda: True,
        convert=lambda *args: False,
    )
    for _ in range(3):
        encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == path
    assert result.warnings == [BROWSER_WARNING, "Video conversion failed."]
    assert video_is_valid(path, 3)
    assert not list(tmp_path.glob("*.staging.*"))


def test_encode_convert_logs_ffmpeg_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from server import encode

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stderr=b"Unknown encoder 'libx264'\n")

    monkeypatch.setattr(encode, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)
    assert not encode.convert_to_h264(tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert "exit code 1" in caplog.text
    assert "Unknown encoder 'libx264'" in caplog.text


@pytest.mark.parametrize(
    "error", [FileNotFoundError("no ffmpeg"), subprocess.TimeoutExpired("ffmpeg", 600)],
)
def test_encode_convert_logs_launch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    from server import encode

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        raise error

    monkeypatch.setattr(encode, "find_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(subprocess, "run", run)
    assert not encode.convert_to_h264(tmp_path / "in.mp4", tmp_path / "out.mp4")
    assert str(error) in caplog.text


def test_encode_logs_invalid_conversion_output(
    tmp_path: Path, caplog: pytest.LogCaptureFixture,
) -> None:
    from server.encode import VideoEncoder

    def convert(src: Path, dst: Path) -> bool:
        dst.write_bytes(b"not a video")
        return True

    encoder = VideoEncoder(
        tmp_path / "annotated.mp4", 10, 64, 48, probe=lambda *args: "mp4v",
        ffmpeg=lambda: True, convert=convert,
    )
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    encoder.finalize()
    assert "invalid video" in caplog.text


def test_encode_integrity_single_frame(tmp_path):
    from server.encode import video_is_valid

    path = tmp_path / "single.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    assert writer.isOpened()
    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    assert video_is_valid(path, 1)


def test_encode_probe(tmp_path):
    from server.encode import probe_browser_codec

    assert probe_browser_codec(("mp4v",), 10, (64, 48), tmp_path) is None
    assert list(tmp_path.iterdir()) == []


def test_encode_direct(tmp_path):
    from server.encode import VideoEncoder

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(path, 10, 64, 48, probe=lambda *args: "mp4v", ffmpeg=lambda: False)
    for _ in range(3):
        encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == path
    assert result.warnings == []
    assert encoder.finalize() == result
    size = path.stat().st_size
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    assert path.stat().st_size == size


def test_encode_mp4v(tmp_path):
    from server.encode import BROWSER_WARNING, VideoEncoder

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == tmp_path / "annotated.mp4"
    assert result.path.exists()
    assert BROWSER_WARNING in result.warnings


def test_encode_converted(tmp_path):
    from server.encode import VideoEncoder

    calls = []

    def convert(src, dst):
        calls.append((src, dst))
        dst.write_bytes(src.read_bytes())
        return True

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(path, 10, 64, 48, probe=lambda *args: None,
                           ffmpeg=lambda: True, convert=convert)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert calls == [(tmp_path / "annotated.staging.mp4", path)]
    assert result.path == path and result.warnings == []
    assert not calls[0][0].exists()


def test_encode_convert_invalid_output(tmp_path):
    from server.encode import BROWSER_WARNING, VideoEncoder, video_is_valid

    def convert(src: Path, dst: Path) -> bool:
        dst.write_bytes(b"not a video")
        return True

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: True, convert=convert)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == tmp_path / "annotated.mp4"
    assert video_is_valid(result.path, 1)
    assert not list(tmp_path.glob("*.staging.*"))
    assert BROWSER_WARNING in result.warnings
    assert any("conversion" in warning.lower() for warning in result.warnings)


def test_encode_convert_fails(tmp_path):
    from server.encode import BROWSER_WARNING, VideoEncoder

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: True,
                           convert=lambda *args: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path.exists()
    assert BROWSER_WARNING in result.warnings
    assert any("conversion" in warning.lower() for warning in result.warnings)


def test_encode_xvid(tmp_path, monkeypatch):
    from server.encode import BROWSER_WARNING, VideoEncoder

    real_writer = cv2.VideoWriter
    mp4v = cv2.VideoWriter_fourcc(*"mp4v")
    calls = []

    class Closed:
        def isOpened(self):
            return False
        def release(self):
            pass

    def writer(path, codec, fps, size):
        calls.append(codec)
        return Closed() if codec == mp4v else real_writer(path, codec, fps, size)

    monkeypatch.setattr(cv2, "VideoWriter", writer)
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert calls == [mp4v, cv2.VideoWriter_fourcc(*"XVID")]
    assert result.path == tmp_path / "annotated.avi"
    assert BROWSER_WARNING in result.warnings


def test_encode_missing_directory(tmp_path):
    from server.encode import VideoEncoder

    with pytest.raises(OSError):
        VideoEncoder(tmp_path / "missing" / "annotated.mp4", 10, 64, 48,
                     probe=lambda *args: "mp4v")


def test_encode_xvid_invalid_conversion(tmp_path, monkeypatch):
    from server.encode import BROWSER_WARNING, VideoEncoder

    real_writer = cv2.VideoWriter
    mp4v = cv2.VideoWriter_fourcc(*"mp4v")

    class Closed:
        def isOpened(self):
            return False

        def release(self):
            pass

    def writer(path, codec, fps, size):
        return Closed() if codec == mp4v else real_writer(path, codec, fps, size)

    def convert(src: Path, dst: Path) -> bool:
        dst.write_bytes(b"not a video")
        return True

    monkeypatch.setattr(cv2, "VideoWriter", writer)
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: True, convert=convert)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path == tmp_path / "annotated.avi"
    assert result.path.exists()
    assert not (tmp_path / "annotated.mp4").exists()
    assert not list(tmp_path.glob("*.staging.*"))
    assert BROWSER_WARNING in result.warnings


def test_encode_write_exception(tmp_path, monkeypatch):
    from server.encode import VideoEncoder

    class Broken:
        def isOpened(self):
            return True
        def write(self, frame):
            raise cv2.error("write failed")
        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: Broken())
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: "avc1", ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path is None and result.warnings


def test_encode_writer_exception(tmp_path, monkeypatch):
    from server.encode import VideoEncoder

    def fail(*args):
        raise cv2.error("writer unavailable")

    monkeypatch.setattr(cv2, "VideoWriter", fail)
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path is None and result.warnings


def test_encode_total_failure(tmp_path, monkeypatch):
    from server.encode import VideoEncoder

    class Closed:
        def isOpened(self):
            return False
        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: Closed())
    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    assert result.path is None and result.warnings
    assert not list(tmp_path.iterdir())


def test_encode_real(tmp_path):
    from server.encode import VideoEncoder, video_is_valid

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48)
    for _ in range(20):
        encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    result = encoder.finalize()
    capture = cv2.VideoCapture(str(result.path))
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
    capture.release()
    tag = "".join(chr((fourcc >> (8 * index)) & 255) for index in range(4)).lower()
    assert result.path == tmp_path / "annotated.mp4"
    assert tag in {"avc1", "avc3", "h264"}
    assert result.warnings == []
    assert video_is_valid(result.path, 20)
    assert not list(tmp_path.glob("*.staging.*"))
    assert not list(tmp_path.glob(".probe-*"))


def test_encode_discard_staged(tmp_path):
    from server.encode import VideoEncoder

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: None, ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    encoder.discard()
    assert list(tmp_path.iterdir()) == []
    assert encoder.finalize().path is None


def test_encode_discard(tmp_path):
    from server.encode import VideoEncoder

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(path, 10, 64, 48, probe=lambda *args: "mp4v", ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    encoder.discard()
    assert not path.exists()
    result = encoder.finalize()
    assert result.path is None
    assert encoder.finalize() == result
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    assert not path.exists()


def test_encode_no_frames(tmp_path):
    from server.encode import VideoEncoder

    encoder = VideoEncoder(tmp_path / "annotated.mp4", 10, 64, 48,
                           probe=lambda *args: "mp4v", ffmpeg=lambda: False)
    result = encoder.finalize()
    assert result.path is None and result.warnings


def test_encode_corrupt(tmp_path):
    from server.encode import VideoEncoder

    path = tmp_path / "annotated.mp4"
    encoder = VideoEncoder(path, 10, 64, 48, probe=lambda *args: "mp4v", ffmpeg=lambda: False)
    encoder.write(np.zeros((48, 64, 3), dtype=np.uint8))
    encoder.writer.release()
    path.write_bytes(b"corrupt")
    result = encoder.finalize()
    assert result.path is None and result.warnings
