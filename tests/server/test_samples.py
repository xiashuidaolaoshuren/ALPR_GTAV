"""Tests for the static demo sample generator."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import pytest

from scripts.build_demo_samples import (
    MAX_SAMPLE_BYTES,
    SAMPLE_FILE_NAMES,
    BrowserProbeError,
    BrowserTimeout,
    PlaybackReport,
    SampleError,
    build_index,
    enforce_sample_byte_cap,
    main,
    package_sample,
    probe_clip,
    public_snapshot,
    render_index,
    validate_sample_video,
    verify_browser_playback,
)
from server.encode import BROWSER_WARNING
from server.jobs.manager import JobManager
from server.jobs.store import Job, JobStore
from server.routes.jobs import public_job
from tests.server.helpers import wait_until
from tests.server.test_jobs_api import ApiEncoder, ApiHost, ApiPipeline, ApiReader, track


class FakeCapture:
    """An OpenCV capture stand-in exposing frame rate and frame count."""

    def __init__(self, fps: float, frames: float, opened: bool = True) -> None:
        self.values = {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: frames}
        self.opened = opened
        self.released = 0

    def get(self, prop: int) -> float:
        return self.values[prop]

    def isOpened(self) -> bool:
        return self.opened

    def release(self) -> None:
        self.released += 1


def capture_factory(
    fps: float, frames: float, opened: bool = True
) -> tuple[Callable[[str], FakeCapture], list[FakeCapture]]:
    created = []

    def make(path: str) -> FakeCapture:
        capture = FakeCapture(fps, frames, opened)
        created.append(capture)
        return capture

    return make, created


def test_script_runs_directly_without_pythonpath() -> None:
    """Running the generator by path finds the server package without PYTHONPATH."""
    script = Path(__file__).resolve().parents[2] / "scripts" / "build_demo_samples.py"
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-B", str(script), "--help"],
        cwd=str(script.parents[1]),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--day" in result.stdout


def test_clip_duration_accepts_exactly_fifteen_seconds() -> None:
    """A clip of exactly the 15 s limit is accepted and its capture released."""
    make, created = capture_factory(30, 450)
    info = probe_clip("clip.mp4", capture_factory=make)
    assert info.duration == pytest.approx(15.0)
    assert info.frame_count == 450
    assert created[0].released == 1


def test_clip_duration_rejects_one_frame_beyond_limit() -> None:
    """One frame past 15 s is rejected and the capture is still released."""
    make, created = capture_factory(30, 451)
    with pytest.raises(SampleError, match="15"):
        probe_clip("clip.mp4", capture_factory=make)
    assert created[0].released == 1


@pytest.mark.parametrize(
    "fps,frames",
    [
        (0, 300),
        (-30, 300),
        (30, 0),
        (30, -1),
        (float("nan"), 300),
        (30, float("nan")),
        (float("inf"), 300),
        (30, float("inf")),
    ],
)
def test_clip_duration_rejects_zero_or_nonfinite_timing(fps: float, frames: float) -> None:
    """Invalid frame rate or frame count is rejected and the capture released."""
    make, created = capture_factory(fps, frames)
    with pytest.raises(SampleError):
        probe_clip("clip.mp4", capture_factory=make)
    assert created[0].released == 1


def test_clip_duration_rejects_unopenable_clip() -> None:
    """A clip OpenCV cannot open fails before inference and is released."""
    make, created = capture_factory(30, 450, opened=False)
    with pytest.raises(SampleError, match="Could not open"):
        probe_clip("clip.mp4", capture_factory=make)
    assert created[0].released == 1


def manager_fixture(
    tmp_path: Path, runs: list[list[dict[int, Any]]]
) -> tuple[JobManager, JobStore, Path]:
    """Start a real manager with scripted models and persisted jobs."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source-video")
    manager = JobManager(
        ApiHost(ApiPipeline(runs)),
        store,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    manager.start()
    return manager, store, source


def recognized_runs(
    text: str = "12ABC345", confidence: float = 0.9123456789
) -> list[list[dict[int, Any]]]:
    """One scripted run whose single track is recognized on both frames."""
    return [[{1: track(1, text, confidence)}, {1: track(1, text, confidence)}]]


def wait_done(manager: JobManager, job_id: str) -> Job:
    """Wait for a scripted job to reach a terminal state and return it."""
    wait_until(lambda: manager.get(job_id).status in {"done", "failed", "cancelled"})
    return manager.get(job_id)


def test_package_sample_matches_live_snapshot(tmp_path: Path) -> None:
    """The packaged detail equals the live public snapshot with raw summary values."""
    manager, store, source = manager_fixture(tmp_path, recognized_runs())
    try:
        job = manager.submit(source, {}, source_filename="clear-day.mp4")
        assert wait_done(manager, job.id).status == "done"
        live = public_snapshot(manager, job.id)
        assert live == public_job(manager.get(job.id))
        assert live["summary"][0]["confidence"] == 0.9123456789
        assert live["status"] == "done"
        target = tmp_path / "out" / live["id"]
        package_sample(live, store.root / job.id, target)
    finally:
        manager.close()

    expected_files = {
        "job.json",
        "summary.json",
        "summary.csv",
        "plates.json",
        "plates.csv",
        "annotated.mp4",
    }
    assert set(SAMPLE_FILE_NAMES) == expected_files
    assert {p.name for p in target.iterdir()} == expected_files
    assert json.loads((target / "job.json").read_text(encoding="utf-8")) == live
    for name in ("summary.json", "summary.csv", "plates.json", "plates.csv", "annotated.mp4"):
        assert (target / name).read_bytes() == (store.root / job.id / name).read_bytes()


def test_package_sample_accepts_empty_summary(tmp_path: Path) -> None:
    """A completed job with zero recognized tracks packages an explicit empty summary."""
    manager, store, source = manager_fixture(tmp_path, [[]])
    try:
        job = manager.submit(source, {}, source_filename="rainy-night.mp4")
        assert wait_done(manager, job.id).status == "done"
        live = public_snapshot(manager, job.id)
        assert live["summary"] == []
        target = tmp_path / "out" / live["id"]
        package_sample(live, store.root / job.id, target)
    finally:
        manager.close()

    assert json.loads((target / "job.json").read_text(encoding="utf-8"))["summary"] == []


def test_package_sample_rejects_incomplete_results(tmp_path: Path) -> None:
    """Missing persisted artifacts reject packaging instead of copying partial output."""
    manager, store, source = manager_fixture(tmp_path, recognized_runs())
    try:
        job = manager.submit(source, {}, source_filename="clear-day.mp4")
        assert wait_done(manager, job.id).status == "done"
        live = public_snapshot(manager, job.id)
    finally:
        manager.close()

    job_dir = store.root / job.id
    (job_dir / "plates.csv").unlink()
    target = tmp_path / "out" / live["id"]
    with pytest.raises(SampleError, match="plates.csv"):
        package_sample(live, job_dir, target)
    assert not target.exists() or not any(target.iterdir())


def test_public_snapshot_requires_persisted_summary(tmp_path: Path) -> None:
    """A done job without its persisted summary is not a completed public snapshot."""
    manager, store, source = manager_fixture(tmp_path, recognized_runs())
    try:
        job = manager.submit(source, {}, source_filename="clear-day.mp4")
        assert wait_done(manager, job.id).status == "done"
        (store.root / job.id / "summary.json").unlink()
        with pytest.raises(SampleError, match="summary"):
            public_snapshot(manager, job.id)
    finally:
        manager.close()


def test_build_index_orders_day_then_night_without_mutating_details(tmp_path: Path) -> None:
    """The index is day-then-night public metadata, not history order or embedded rows."""
    runs = recognized_runs("12ABC345", 0.91) + recognized_runs("98XYZ765", 0.84)
    manager, store, source = manager_fixture(tmp_path, runs)
    try:
        day_job = manager.submit(source, {}, source_filename="clear-day.mp4")
        assert wait_done(manager, day_job.id).status == "done"
        night_job = manager.submit(source, {}, source_filename="rainy-night.mp4")
        assert wait_done(manager, night_job.id).status == "done"
        day = public_snapshot(manager, day_job.id)
        night = public_snapshot(manager, night_job.id)
        history_ids = [job.id for job in manager.list()]
    finally:
        manager.close()

    assert history_ids == [night_job.id, day_job.id]
    index = build_index([day, night])
    assert [entry["id"] for entry in index] == [day_job.id, night_job.id]
    assert all(entry["summary"] is None for entry in index)
    assert set(index[0]) == set(day)
    assert [entry["source_filename"] for entry in index] == [
        "clear-day.mp4",
        "rainy-night.mp4",
    ]
    assert day["summary"][0]["text"] == "12ABC345"
    assert night["summary"][0]["text"] == "98XYZ765"
    first = render_index([day, night])
    assert first == render_index([day, night])
    assert json.loads(first) == index


def write_sample_files(folder: Path, sizes: dict[str, int]) -> None:
    """Create sparse sample files with the given sizes."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in sizes.items():
        with (folder / name).open("wb") as handle:
            handle.truncate(size)


def test_sample_byte_cap_accepts_exactly_ten_megabytes(tmp_path: Path) -> None:
    """A sample folder totaling exactly 10,000,000 bytes passes the cap."""
    folder = tmp_path / "day"
    write_sample_files(
        folder,
        {
            "job.json": 100,
            "summary.json": 100,
            "summary.csv": 100,
            "plates.json": 100,
            "plates.csv": 100,
            "annotated.mp4": MAX_SAMPLE_BYTES - 500,
        },
    )
    assert enforce_sample_byte_cap(folder, "day") == MAX_SAMPLE_BYTES


def test_sample_byte_cap_rejects_one_byte_over_with_small_video(tmp_path: Path) -> None:
    """One byte over 10 MB fails even when the video itself is small."""
    folder = tmp_path / "day"
    write_sample_files(
        folder,
        {
            "job.json": 100,
            "summary.json": 100,
            "summary.csv": 100,
            "plates.json": 100,
            "plates.csv": 9_000_001 - 400,
            "annotated.mp4": 1_000_000,
        },
    )
    with pytest.raises(SampleError, match=r"day.*10 MB"):
        enforce_sample_byte_cap(folder, "day")


def test_sample_byte_cap_is_per_sample_and_excludes_root_index(tmp_path: Path) -> None:
    """Each sample is measured alone; a large shared root index is not counted."""
    for key in ("day", "night"):
        write_sample_files(
            tmp_path / key,
            {
                "job.json": 100,
                "summary.json": 100,
                "summary.csv": 100,
                "plates.json": 100,
                "plates.csv": 100,
                "annotated.mp4": 9_000_000,
            },
        )
    (tmp_path / "index.json").write_bytes(b"x" * 20_000_000)
    assert enforce_sample_byte_cap(tmp_path / "day", "day") == 9_000_500
    assert enforce_sample_byte_cap(tmp_path / "night", "night") == 9_000_500


def sample_video_snapshot(**overrides: Any) -> dict[str, Any]:
    """Return a public job detail shaped for video guard tests."""
    snapshot = {
        "id": "sample-id",
        "status": "done",
        "phase": None,
        "progress": {"frame": 2, "total": 5, "fps": 10.0, "phase": "processing"},
        "settings": {},
        "source_filename": "clear-day.mp4",
        "video_info": {
            "fps": 10,
            "width": 6,
            "height": 4,
            "total_frames": 5,
            "output": "annotated.mp4",
        },
        "warnings": [],
        "error": None,
        "summary": [],
        "created_at": "2026-12-22T00:00:00+00:00",
    }
    snapshot.update(overrides)
    return snapshot


def test_validate_sample_video_checks_processed_frames_and_returns_path(tmp_path: Path) -> None:
    """A valid MP4 is checked with the processed frame count and its duration."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "annotated.mp4").write_bytes(b"video")
    seen = []

    def valid(path: Path, frames: int) -> bool:
        seen.append((Path(path).name, frames))
        return True

    make, _ = capture_factory(30, 450)
    path = validate_sample_video(
        sample_video_snapshot(),
        job_dir,
        valid_check=valid,
        capture_factory=make,
    )
    assert path == job_dir / "annotated.mp4"
    assert seen == [("annotated.mp4", 2)]


def video_info_with(output: Optional[str]) -> dict[str, Any]:
    """Return video info matching sample_video_snapshot with a chosen output name."""
    return {
        "fps": 10,
        "width": 6,
        "height": 4,
        "total_frames": 5,
        "output": output,
    }


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"video_info": video_info_with("annotated.avi")}, "annotated.mp4"),
        ({"video_info": video_info_with(None)}, "no annotated video"),
        ({"warnings": [BROWSER_WARNING]}, "browser-playable"),
        ({"progress": None}, "processed frame"),
    ],
)
def test_validate_sample_video_rejects_ineligible_output(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    """Non-MP4, missing, fallback-warned or untracked video does not qualify."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for name in ("annotated.mp4", "annotated.avi"):
        (job_dir / name).write_bytes(b"video")
    make, _ = capture_factory(30, 450)
    with pytest.raises(SampleError, match=match):
        validate_sample_video(
            sample_video_snapshot(**overrides),
            job_dir,
            valid_check=lambda path, frames: True,
            capture_factory=make,
        )


def test_validate_sample_video_rejects_missing_or_corrupt_video(tmp_path: Path) -> None:
    """An absent or undecodable annotated MP4 fails the sample."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    make, _ = capture_factory(30, 450)
    with pytest.raises(SampleError, match="missing"):
        validate_sample_video(
            sample_video_snapshot(),
            job_dir,
            valid_check=lambda path, frames: True,
            capture_factory=make,
        )
    (job_dir / "annotated.mp4").write_bytes(b"broken")
    with pytest.raises(SampleError, match="corrupt"):
        validate_sample_video(
            sample_video_snapshot(),
            job_dir,
            valid_check=lambda path, frames: False,
            capture_factory=make,
        )


def test_validate_sample_video_rejects_overlong_final_media(tmp_path: Path) -> None:
    """The annotated output must also fit the 15 s sample limit."""
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "annotated.mp4").write_bytes(b"video")
    make, _ = capture_factory(30, 451)
    with pytest.raises(SampleError, match="15"):
        validate_sample_video(
            sample_video_snapshot(),
            job_dir,
            valid_check=lambda path, frames: True,
            capture_factory=make,
        )


def playback_report(**overrides: Any) -> dict[str, Any]:
    """Return a successful browser probe report with optional overrides."""
    report = {
        "ok": True,
        "duration": 6.933333,
        "advanced": True,
        "seek_target": 3.4666665,
        "seeked": True,
        "seeked_to": 3.47,
        "ended": True,
        "error": None,
    }
    report.update(overrides)
    return report


def stub_browser_and_video(tmp_path: Path) -> tuple[Path, Path]:
    """Create placeholder video and browser files for injected probe tests."""
    video = tmp_path / "annotated.mp4"
    video.write_bytes(b"video")
    browser = tmp_path / "chrome.exe"
    browser.write_bytes(b"stub")
    return video, browser


def test_verify_browser_playback_accepts_valid_report(tmp_path: Path) -> None:
    """A complete playback/seek/end report passes and returns its timings."""
    video, browser = stub_browser_and_video(tmp_path)
    calls = []

    def fake_probe(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        calls.append((video_path, browser_path, timeout))
        return playback_report()

    result = verify_browser_playback(
        video,
        browser=browser,
        timeout=12.5,
        probe=fake_probe,
        which=lambda name: None,
    )
    assert result.duration == pytest.approx(6.933333)
    assert result.seek_target == pytest.approx(3.4666665)
    assert calls == [(video, browser, 12.5)]


def test_verify_browser_playback_accepts_playback_beyond_sample_limit(tmp_path: Path) -> None:
    """The playback check reports timings; the 15 s sample cap is not its concern."""
    video, browser = stub_browser_and_video(tmp_path)

    def long_probe(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        return playback_report(duration=16.0, seek_target=8.0, seeked_to=8.0)

    result = verify_browser_playback(
        video, browser=browser, which=lambda _: None, probe=long_probe
    )
    assert result.duration == 16.0


def test_verify_browser_playback_requires_available_browser(tmp_path: Path) -> None:
    """No local Chrome/Edge or a wrong explicit path fails before probing."""
    video, browser = stub_browser_and_video(tmp_path)

    def never_called(*args: Any, **kwargs: Any) -> None:
        pytest.fail("probe must not run without a browser")

    with pytest.raises(SampleError, match="browser"):
        verify_browser_playback(
            video,
            which=lambda name: None,
            candidates=(),
            probe=never_called,
        )
    with pytest.raises(SampleError, match="not found"):
        verify_browser_playback(
            video,
            browser=tmp_path / "missing.exe",
            which=lambda name: None,
            probe=never_called,
        )


def test_verify_browser_playback_rejects_failed_playback(tmp_path: Path) -> None:
    """The browser reporting a media error rejects the sample."""
    video, browser = stub_browser_and_video(tmp_path)

    def failed_probe(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        return {"ok": False, "error": "media error 4: unsupported codec"}

    with pytest.raises(SampleError, match="unsupported codec"):
        verify_browser_playback(
            video, browser=browser, which=lambda _: None, probe=failed_probe
        )


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"duration": float("nan")}, "invalid duration"),
        ({"duration": float("inf")}, "invalid duration"),
        ({"duration": 0}, "invalid duration"),
        ({"advanced": False}, "start playing"),
        ({"seeked": False}, "seek"),
        ({"seeked_to": 1.0}, "seek"),
        ({"ended": False}, "end"),
        ({"ok": False, "error": None}, "failed browser playback"),
    ],
)
def test_verify_browser_playback_rejects_invalid_report(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    """Incomplete, non-finite, overlong or failed probe results are rejected."""
    video, browser = stub_browser_and_video(tmp_path)

    def bad_probe(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        return playback_report(**overrides)

    with pytest.raises(SampleError, match=match):
        verify_browser_playback(
            video, browser=browser, which=lambda _: None, probe=bad_probe
        )


def test_verify_browser_playback_rejects_missing_report(tmp_path: Path) -> None:
    """A probe that returns nothing has not demonstrated playback."""
    video, browser = stub_browser_and_video(tmp_path)
    with pytest.raises(SampleError, match="no report"):
        verify_browser_playback(
            video,
            browser=browser,
            which=lambda _: None,
            probe=lambda *args, **kwargs: None,
        )


def test_verify_browser_playback_reports_timeout_and_early_exit(tmp_path: Path) -> None:
    """Probe timeouts and early browser exits surface as sample errors."""
    video, browser = stub_browser_and_video(tmp_path)

    def timed_out(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        raise BrowserTimeout("wait timed out")

    def exited(video_path: Path, browser_path: Path, *, timeout: float) -> dict[str, Any]:
        raise BrowserProbeError("Browser exited before playback could be verified.")

    with pytest.raises(SampleError, match="timed out"):
        verify_browser_playback(
            video, browser=browser, timeout=2, which=lambda _: None, probe=timed_out
        )
    with pytest.raises(SampleError, match="exited"):
        verify_browser_playback(
            video, browser=browser, which=lambda _: None, probe=exited
        )


def test_main_builds_two_samples_through_scripted_jobs(tmp_path: Path) -> None:
    """The CLI runs two isolated jobs, preserves originals and promotes one bundle."""
    day = tmp_path / "source-day.mp4"
    night = tmp_path / "source-night.mp4"
    day.write_bytes(b"day-original")
    night.write_bytes(b"night-original")
    dest = tmp_path / "published" / "samples"
    runs = recognized_runs("12ABC345", 0.91) + recognized_runs("98XYZ765", 0.84)
    pipeline = ApiPipeline(runs)
    host = ApiHost(pipeline)
    events = []
    captures = []

    def host_loader(device: str) -> Any:
        events.append(("host", device))
        return host

    def capture(path: Path) -> FakeCapture:
        events.append(("capture", Path(path).name))
        capture_obj = FakeCapture(30, 450)
        captures.append(capture_obj)
        return capture_obj

    def reader_factory(path: Path) -> ApiReader:
        events.append(("reader", Path(path).name))
        return ApiReader(2)

    def encoder_factory(path: Path, fps: float, width: int, height: int) -> ApiEncoder:
        return ApiEncoder(path)

    playback_calls = []

    def playback_check(
        video_path: Path, *, browser: Optional[str] = None, timeout: float = 60.0
    ) -> PlaybackReport:
        playback_calls.append(Path(video_path).name)
        return PlaybackReport(duration=15.0, seek_target=7.5, seeked_to=7.5)

    status = main(
        [
            "--day",
            str(day),
            "--night",
            str(night),
            "--device",
            "cpu",
            "--output",
            str(dest),
        ],
        host_loader=host_loader,
        reader_factory=reader_factory,
        encoder_factory=encoder_factory,
        capture_factory=capture,
        valid_check=lambda path, frames: True,
        playback_check=playback_check,
    )

    assert status == 0
    assert events[:3] == [
        ("capture", "source-day.mp4"),
        ("capture", "source-night.mp4"),
        ("host", "cpu"),
    ]
    assert [event for event in events if event[0] == "host"] == [("host", "cpu")]
    assert pipeline.reset_count == 2
    assert pipeline.frame_count == 0
    assert day.read_bytes() == b"day-original"
    assert night.read_bytes() == b"night-original"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["samples"]
    index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
    assert [entry["source_filename"] for entry in index] == [
        "clear-day.mp4",
        "rainy-night.mp4",
    ]
    assert all(entry["summary"] is None and entry["status"] == "done" for entry in index)
    assert set(index[0]) == set(index[1])
    assert len({entry["id"] for entry in index}) == 2
    assert sorted(p.name for p in dest.iterdir()) == sorted(
        ["index.json", index[0]["id"], index[1]["id"]]
    )
    expected_texts = ["12ABC345", "98XYZ765"]
    for entry, expected_text in zip(index, expected_texts):
        folder = dest / entry["id"]
        assert {p.name for p in folder.iterdir()} == set(SAMPLE_FILE_NAMES)
        detail = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        assert set(detail) == set(entry)
        persisted = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        assert detail["summary"] == persisted
        assert detail["summary"][0]["text"] == expected_text
        assert (folder / "summary.csv").read_text(encoding="utf-8").startswith(
            "track_id,text,confidence,first_frame,best_frame\n"
        )
        assert (folder / detail["video_info"]["output"]).is_file()
    assert playback_calls == ["annotated.mp4", "annotated.mp4"]
    assert all(capture_obj.released == 1 for capture_obj in captures)


def test_main_preflight_rejects_long_clip_before_loading_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An overlong input fails preflight with a nonzero exit and no model load."""
    day = tmp_path / "day.mp4"
    night = tmp_path / "night.mp4"
    day.write_bytes(b"day")
    night.write_bytes(b"night")
    dest = tmp_path / "samples"
    host_calls = []

    def host_loader(device: str) -> Any:
        host_calls.append(device)
        raise AssertionError("model loading must not start after a failed preflight")

    def capture(path: Path) -> FakeCapture:
        return FakeCapture(30, 451 if "night" in str(path) else 450)

    status = main(
        ["--day", str(day), "--night", str(night), "--output", str(dest)],
        host_loader=host_loader,
        capture_factory=capture,
        valid_check=lambda path, frames: True,
        playback_check=lambda *args, **kwargs: PlaybackReport(1.0, 0.5, 0.5),
    )
    error = capsys.readouterr().err
    assert status != 0
    assert host_calls == []
    assert not dest.exists()
    assert "night" in error and "15" in error


def cli_inputs_and_host(
    tmp_path: Path,
) -> tuple[Path, Path, Path, Callable[[str], Any], list[str], ApiPipeline]:
    """Build two placeholder clips, an output path and a scripted host."""
    day = tmp_path / "source-day.mp4"
    night = tmp_path / "source-night.mp4"
    day.write_bytes(b"day-original")
    night.write_bytes(b"night-original")
    dest = tmp_path / "published" / "samples"
    host_calls = []

    def host_loader(device: str) -> Any:
        host_calls.append(device)
        return ApiHost(pipeline)

    runs = recognized_runs("12ABC345", 0.91) + recognized_runs("98XYZ765", 0.84)
    pipeline = ApiPipeline(runs)
    return day, night, dest, host_loader, host_calls, pipeline


def cli_args(day: Path, night: Path, dest: Path) -> list[str]:
    """Return standard CLI arguments with explicit paths and CPU device."""
    return [
        "--day",
        str(day),
        "--night",
        str(night),
        "--device",
        "cpu",
        "--output",
        str(dest),
    ]


def test_main_failed_second_job_leaves_no_partial_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed second job reports the sample and discards all staging."""
    day, night, dest, host_loader, host_calls, pipeline = cli_inputs_and_host(tmp_path)
    original_process = pipeline.process_frame

    def explode_on_second(frame: Any) -> Any:
        if pipeline.reset_count == 2:
            raise RuntimeError("second detector exploded")
        return original_process(frame)

    pipeline.process_frame = explode_on_second
    status = main(
        cli_args(day, night, dest),
        host_loader=host_loader,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
        capture_factory=lambda path: FakeCapture(30, 450),
        valid_check=lambda path, frames: True,
        playback_check=lambda *args, **kwargs: PlaybackReport(15.0, 7.5, 7.5),
    )
    error = capsys.readouterr().err
    assert status != 0
    assert "night" in error and "second detector exploded" in error
    assert host_calls == ["cpu"]
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []
    assert day.read_bytes() == b"day-original"
    assert night.read_bytes() == b"night-original"


def test_main_media_check_failure_leaves_no_partial_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed playback check on the second sample names it and publishes nothing."""
    day, night, dest, host_loader, host_calls, pipeline = cli_inputs_and_host(tmp_path)
    calls = []

    def playback_check(
        video_path: Path, *, browser: Optional[str] = None, timeout: float = 60.0
    ) -> PlaybackReport:
        calls.append(Path(video_path).name)
        if len(calls) == 2:
            raise SampleError("Sample video failed browser playback: bogus codec")
        return PlaybackReport(15.0, 7.5, 7.5)

    status = main(
        cli_args(day, night, dest),
        host_loader=host_loader,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
        capture_factory=lambda path: FakeCapture(30, 450),
        valid_check=lambda path, frames: True,
        playback_check=playback_check,
    )
    error = capsys.readouterr().err
    assert status != 0
    assert calls == ["annotated.mp4", "annotated.mp4"]
    assert "night" in error and "bogus codec" in error
    assert host_calls == ["cpu"]
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


def test_main_rejects_browser_duration_beyond_sample_limit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A browser-reported duration past 15 s fails the sample and publishes nothing."""
    day, night, dest, host_loader, host_calls, pipeline = cli_inputs_and_host(tmp_path)
    status = main(
        cli_args(day, night, dest),
        host_loader=host_loader,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
        capture_factory=lambda path: FakeCapture(30, 450),
        valid_check=lambda path, frames: True,
        playback_check=lambda *args, **kwargs: PlaybackReport(16.0, 8.0, 8.0),
    )
    error = capsys.readouterr().err
    assert status != 0
    assert "day" in error and "15" in error
    assert host_calls == ["cpu"]
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


def test_main_preserves_preexisting_destination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An existing destination is rejected before model loading and left intact."""
    day, night, dest, host_loader, host_calls, pipeline = cli_inputs_and_host(tmp_path)
    dest.mkdir(parents=True)
    sentinel = dest / "keep.txt"
    sentinel.write_text("existing", encoding="utf-8")
    status = main(
        cli_args(day, night, dest),
        host_loader=host_loader,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
        capture_factory=lambda path: FakeCapture(30, 450),
        valid_check=lambda path, frames: True,
        playback_check=lambda *args, **kwargs: PlaybackReport(15.0, 7.5, 7.5),
    )
    error = capsys.readouterr().err
    assert status != 0
    assert "already exists" in error
    assert host_calls == []
    assert sentinel.read_text(encoding="utf-8") == "existing"
    assert sorted(p.name for p in dest.iterdir()) == ["keep.txt"]
