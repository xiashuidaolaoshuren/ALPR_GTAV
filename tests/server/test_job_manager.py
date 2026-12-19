"""Tests for the single-worker job manager."""

import asyncio
import copy
import json
import threading
from pathlib import Path

import numpy as np
import pytest

from server.encode import EncodeResult
from server.events import EventLog
from server.jobs.manager import JobManager
from server.jobs.store import JobConflict, JobStore
from src.tracking.tracker import PlateTrack
from tests.server.helpers import wait_until


class ManagedPipeline:
    """A pipeline that consumes one script per reset, in order."""

    def __init__(self, scripts):
        self.config = {"detection": {"confidence_threshold": 0.25}}
        self.scripts = list(scripts)
        self.current = None
        self.tracks = {}
        self.frame_count = 0
        self.order = []
        self.on_frame = None

    def reset(self):
        self.current = self.scripts.pop(0)
        self.tracks = {}
        self.frame_count = 0

    def process_frame(self, frame):
        self.frame_count += 1
        self.order.append((self.current["name"], self.frame_count))
        if self.on_frame is not None:
            self.on_frame(self.current["name"], self.frame_count)
        if self.current.get("boom") or self.current.get("boom_at") == self.frame_count:
            raise RuntimeError("detector exploded")
        self.tracks = self.current["frames"][self.frame_count - 1]
        return self.tracks


class Host:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.base_config = copy.deepcopy(pipeline.config)
        self.lock = threading.Lock()


class FixedReader:
    def __init__(self, frames):
        self.fps = 10
        self.total_frames = frames
        self.width = 6
        self.height = 4

    def read_frames(self, sample_rate):
        for index in range(self.total_frames):
            yield index, np.zeros((4, 6, 3), dtype=np.uint8)

    def release(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


class GateEncoder:
    def __init__(self, gate=None):
        self.gate = gate
        self.frames = 0

    def write(self, frame):
        self.frames += 1

    def finalize(self):
        if self.gate is not None:
            self.gate()
        return EncodeResult(None, [])

    def discard(self):
        pass


def _script(name, text="12ABC345", frames=2):
    return {
        "name": name,
        "frames": [
            {1: _track(1, text, 0.9)} for _ in range(frames)
        ],
    }


def _track(track_id, text, confidence):
    track = PlateTrack(track_id, (1, 1, 3, 3), 0.8)
    track.update_text(text, confidence)
    return track


def test_manager_fifo(tmp_path):
    """Two jobs run one at a time in submission order and publish after their files exist."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("first"), _script("second", "99XYZ999")])
    started = threading.Event()
    permit = threading.Event()
    finalizing = threading.Event()
    finish = threading.Event()
    encoder_calls = [0]

    def on_frame(name, frame_index):
        if name == "first" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=_encoder_factory(encoder_calls, finalizing, finish),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        first = manager.submit(source, {}, source_filename="a.mp4")
        second = manager.submit(source, {}, source_filename="b.mp4")

        assert started.wait(timeout=5)
        assert manager.get(second.id).status == "queued"
        assert pipeline.order == [("first", 1)]
        permit.set()

        wait_until(lambda: finalizing.is_set())
        running = manager.get(second.id)
        assert (running.status, running.phase) == ("running", "finalizing")
        assert manager.get(first.id).status == "done"
        finish.set()

        wait_until(lambda: manager.get(second.id).status == "done")
        assert pipeline.order == [
            ("first", 1),
            ("first", 2),
            ("second", 1),
            ("second", 2),
        ]
        first_done = manager.get(first.id)
        first_dir = store.root / first.id
        assert first_done.phase is None
        assert first_done.summary == json.loads(
            (first_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert not (first_dir / "input.mp4").exists()
        second_done = manager.get(second.id)
        assert second_done.summary[0]["text"] == "99XYZ999"
        assert json.loads(
            (store.root / second.id / "summary.json").read_text(encoding="utf-8")
        ) == second_done.summary
    finally:
        manager.close()


def test_manager_failure(tmp_path):
    """A failed job is reported, cleaned up, and the worker continues."""
    store = JobStore(tmp_path / "jobs")
    scripts = [
        {**_script("boom"), "boom": True},
        _script("encoder_boom"),
        _script("ok", "77ABC777"),
    ]
    encoder_calls = [0]

    def make_encoder(path, fps, width, height):
        encoder_calls[0] += 1
        if encoder_calls[0] == 2:
            return BoomEncoder()
        return GateEncoder()

    manager = JobManager(
        Host(ManagedPipeline(scripts)),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=make_encoder,
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        boom = manager.submit(source, {})
        encoder_boom = manager.submit(source, {})
        ok = manager.submit(source, {})

        wait_until(lambda: manager.get(ok.id).status == "done")

        for failed_id, message in (
            (boom.id, "detector exploded"),
            (encoder_boom.id, "encoder exploded"),
        ):
            failed = manager.get(failed_id)
            failed_dir = store.root / failed_id
            assert failed.status == "failed"
            assert failed.phase is None
            assert failed.error == message
            assert not (failed_dir / "input.mp4").exists()
            assert not (failed_dir / "summary.json").exists()
            assert not (failed_dir / "plates.json").exists()
            records = manager.events(failed_id).replay(0)
            assert records
            last = records[-1]
            assert last["type"] == "error"
            assert last["data"] == {"status": "failed", "message": message}
        assert manager.get(ok.id).summary[0]["text"] == "77ABC777"
    finally:
        manager.close()


class BoomEncoder:
    def write(self, frame):
        pass

    def finalize(self):
        raise RuntimeError("encoder exploded")

    def discard(self):
        pass


def test_recovery_after_interrupted_cancellation_commit(tmp_path):
    """Restarting between log rewrite and metadata commit fails without crashing."""
    from server.jobs.manager import RESTART_MESSAGE

    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    job = store.create(source, {})
    job.status = "running"
    job.phase = "processing"
    job.progress = {"frame": 1, "total": 2, "fps": 3.0, "phase": "processing"}
    store.save(job)
    job_dir = store.root / job.id
    log = EventLog(job_dir)
    log.append("progress", {"frame": 1, "total": 2, "fps": 3.0, "phase": "processing"})
    log.append(
        "plate",
        {
            "track_id": 1,
            "text": "55ABC555",
            "confidence": 0.9,
            "first_frame": 1,
            "best_frame": 1,
        },
    )
    cancelled_id = log.append("done", {"status": "cancelled"})
    assert cancelled_id > 2

    for _ in range(2):
        manager = JobManager(
            Host(ManagedPipeline([])),
            store,
            reader_factory=lambda path: FixedReader(1),
            encoder_factory=lambda path, fps, width, height: GateEncoder(),
        )
        manager.start()
        manager.close()

        failed = store.load(job.id)
        assert failed.status == "failed"
        assert failed.phase is None
        assert failed.error == RESTART_MESSAGE
        assert failed.progress == {
            "frame": 1,
            "total": 2,
            "fps": 3.0,
            "phase": "processing",
        }
        records = EventLog(job_dir).replay(0)
        assert [record["type"] for record in records] == ["progress", "error"]
        terminal = records[-1]
        assert terminal["id"] > cancelled_id
        assert terminal["data"] == {"status": "failed", "message": RESTART_MESSAGE}
        assert "55ABC555" not in (job_dir / "events.ndjson").read_text(encoding="utf-8")
        assert not (job_dir / "input.mp4").exists()


def test_export_failure_reports_error_not_done(tmp_path):
    """A managed export failure ends in error without a completion log."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    scripts = [_script("export_fail", "44ABC444"), _script("next", "77ABC777")]
    encoder_calls = [0]

    class BlockingSummaryEncoder(GateEncoder):
        def __init__(self, path):
            super().__init__()
            self.path = path

        def finalize(self):
            (self.path.parent / "summary.csv").mkdir()
            return super().finalize()

    def make_encoder(path, fps, width, height):
        encoder_calls[0] += 1
        if encoder_calls[0] == 1:
            return BlockingSummaryEncoder(path)
        return GateEncoder()

    manager = JobManager(
        Host(ManagedPipeline(scripts)),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=make_encoder,
    )
    manager.start()
    try:
        failing = manager.submit(source, {})
        following = manager.submit(source, {})
        wait_until(lambda: manager.get(following.id).status == "done")

        job = manager.get(failing.id)
        assert job.status == "failed"
        assert job.error
        records = manager.events(failing.id).replay(0)
        assert records[-1]["type"] == "error"
        assert records[-1]["data"]["status"] == "failed"
        assert not any(record["type"] == "done" for record in records)
        messages = [
            record["data"]["message"] for record in records if record["type"] == "log"
        ]
        assert "Results exported." not in messages
    finally:
        manager.close()


def test_recovery_terminal(tmp_path):
    """Recovery completes interrupted terminal commits exactly once."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    finished = store.create(source, {})
    finished.status = "done"
    store.save(finished)
    finished_dir = store.root / finished.id
    (finished_dir / "summary.json").write_text("[]\n", encoding="utf-8")
    finished_log = EventLog(finished_dir)
    finished_log.append("progress", {"frame": 1, "total": 1, "fps": 4, "phase": "finalizing"})

    cancelled = store.create(source, {})
    cancelled.status = "cancelled"
    store.save(cancelled)
    cancelled_dir = store.root / cancelled.id
    cancelled_log = EventLog(cancelled_dir)
    cancelled_log.append("progress", {"frame": 1, "total": 2, "fps": 3, "phase": "processing"})
    cancelled_log.append(
        "plate",
        {
            "track_id": 9,
            "text": "11SECRET1",
            "confidence": 0.7,
            "first_frame": 0,
            "best_frame": 0,
        },
    )
    cancelled_log.append("log", {"message": "recognized 11SECRET1"})

    for attempt in range(2):
        manager = JobManager(
            Host(ManagedPipeline([])),
            store,
            reader_factory=lambda path: FixedReader(1),
            encoder_factory=lambda path, fps, width, height: GateEncoder(),
        )
        manager.start()
        manager.close()
        done_records = [
            record for record in EventLog(finished_dir).replay(0) if record["type"] == "done"
        ]
        assert [record["data"] for record in done_records] == [{"status": "done"}]
        cancelled_records = EventLog(cancelled_dir).replay(0)
        assert [record["type"] for record in cancelled_records] == ["progress", "done"]
        assert cancelled_records[-1]["data"] == {"status": "cancelled"}
        raw = (cancelled_dir / "events.ndjson").read_text(encoding="utf-8")
        assert "11SECRET1" not in raw

    assert not (finished_dir / "input.mp4").exists()
    assert not (cancelled_dir / "input.mp4").exists()
    assert manager.get(finished.id).status == "done"


def test_recovery_input(tmp_path):
    """Missing, unopenable, or empty inputs fail that job without stalling the queue."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    missing = store.create(source, {})
    unopenable = store.create(source, {})
    empty = store.create(source, {})
    good = store.create(source, {})
    (store.root / missing.id / "input.mp4").unlink()
    unopenable_input = str(store.root / unopenable.id / "input.mp4")
    empty_input = str(store.root / empty.id / "input.mp4")

    def make_reader(path):
        path = str(path)
        if path == unopenable_input:
            raise ValueError("Failed to open video")
        if path == empty_input:
            return EmptyReader()
        return FixedReader(2)

    pipeline = ManagedPipeline(
        [_script("unopenable"), _script("empty"), _script("good", "88ABC888")]
    )
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=make_reader,
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        wait_until(lambda: manager.get(good.id).status == "done")

        assert manager.get(missing.id).status == "failed"
        assert manager.get(missing.id).error == "Input file is missing."
        assert manager.get(unopenable.id).status == "failed"
        assert "Failed to open video" in manager.get(unopenable.id).error
        assert manager.get(empty.id).status == "failed"
        assert manager.get(empty.id).error == "Video contains no decodable frames."
        assert manager.get(good.id).summary[0]["text"] == "88ABC888"
    finally:
        manager.close()


class EmptyReader(FixedReader):
    def __init__(self):
        super().__init__(0)


def test_recovery_order(tmp_path):
    """Recovery fails interrupted runs and restores queued jobs by ordinal."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    interrupted = store.create(source, {})
    interrupted.status = "running"
    interrupted.phase = "finalizing"
    interrupted.progress = {"frame": 1, "total": 2, "fps": 3, "phase": "finalizing"}
    store.save(interrupted)
    created_first = store.create(source, {})
    created_second = store.create(source, {})
    created_first.ordinal = 3
    store.save(created_first)
    created_second.ordinal = 2
    store.save(created_second)

    pipeline = ManagedPipeline([_script("ordinal_first"), _script("ordinal_second")])
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        wait_until(lambda: manager.get(created_first.id).status == "done")

        recovered = manager.get(interrupted.id)
        interrupted_dir = store.root / interrupted.id
        assert recovered.status == "failed"
        assert recovered.phase is None
        assert recovered.error == "Server restarted while this job was running."
        assert recovered.progress["phase"] == "finalizing"
        assert not (interrupted_dir / "input.mp4").exists()
        records = manager.events(interrupted.id).replay(0)
        assert records
        last = records[-1]
        assert last["type"] == "error"
        assert last["data"]["message"] == "Server restarted while this job was running."

        names = [name for name, _frame in pipeline.order]
        assert names == ["ordinal_first", "ordinal_first", "ordinal_second", "ordinal_second"]
        assert manager.get(created_second.id).status == "done"
    finally:
        manager.close()


def test_manager_shutdown(tmp_path):
    """Closing finishes the claimed job and leaves pending work queued."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("claimed"), _script("pending", "22ABC222")])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "claimed" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    claimed = manager.submit(source, {})
    pending = manager.submit(source, {})
    assert started.wait(timeout=5)

    closer = threading.Thread(target=manager.close)
    closer.start()
    permit.set()
    closer.join(timeout=5)

    assert not closer.is_alive()
    assert manager.get(claimed.id).status == "done"
    assert manager.get(pending.id).status == "queued"
    assert (store.root / pending.id / "input.mp4").exists()
    assert pipeline.order == [("claimed", 1), ("claimed", 2)]


def test_worker_survives_locked_artifact(tmp_path):
    """A file that cannot be removed does not stop cleanup, events, or the queue."""
    store = JobStore(tmp_path / "jobs")
    scripts = [{**_script("locked"), "boom": True}, _script("next", "77ABC777")]
    pipeline = ManagedPipeline(scripts)

    def on_frame(name, frame_index):
        if name == "locked":
            running = [job for job in store.list() if job.status == "running"]
            job_dir = store.root / running[0].id
            (job_dir / "plates.json").mkdir()
            (job_dir / "plates.json" / "held-open").write_bytes(b"x")

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        locked = manager.submit(source, {})
        following = manager.submit(source, {})

        wait_until(lambda: manager.get(following.id).status == "done")

        failed = manager.get(locked.id)
        assert failed.status == "failed"
        assert failed.error == "detector exploded"
        assert not (store.root / locked.id / "input.mp4").exists()
        records = manager.events(locked.id).replay(0)
        assert records[-1]["type"] == "error"
        assert records[-1]["data"] == {"status": "failed", "message": "detector exploded"}
    finally:
        manager.close()


def test_recovery_removes_staged_videos(tmp_path):
    """Recovery deletes staged video leftovers while keeping completed downloads."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")

    finished = store.create(source, {})
    finished.status = "done"
    store.save(finished)
    finished_dir = store.root / finished.id
    (finished_dir / "summary.json").write_text("[]\n", encoding="utf-8")
    (finished_dir / "annotated.mp4").write_bytes(b"video")

    running = store.create(source, {})
    running.status = "running"
    running.phase = "processing"
    store.save(running)
    running_dir = store.root / running.id
    (running_dir / "annotated.staging.mp4").write_bytes(b"partial")

    failed = store.create(source, {})
    failed.status = "failed"
    failed.error = "Video could not be created."
    store.save(failed)
    failed_dir = store.root / failed.id
    (failed_dir / "annotated.staging.avi").write_bytes(b"partial")

    cancelled = store.create(source, {})
    cancelled.status = "cancelled"
    store.save(cancelled)
    cancelled_dir = store.root / cancelled.id
    (cancelled_dir / "annotated.staging.mp4").write_bytes(b"partial")

    manager = JobManager(
        Host(ManagedPipeline([])),
        store,
        reader_factory=lambda path: FixedReader(1),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    manager.close()

    assert not (running_dir / "annotated.staging.mp4").exists()
    assert not (failed_dir / "annotated.staging.avi").exists()
    assert not (cancelled_dir / "annotated.staging.mp4").exists()
    assert (finished_dir / "annotated.mp4").read_bytes() == b"video"
    assert (finished_dir / "summary.json").is_file()


def test_recovery_removes_staged_videos_after_cancel_and_failure(tmp_path):
    """A real cancel or failure leaves no staging output behind."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")

    class StagingEncoder(GateEncoder):
        def __init__(self, path):
            super().__init__()
            self.path = path

        def write(self, frame):
            super().write(frame)
            self.staging = self.path.with_name(self.path.stem + ".staging.mp4")
            self.staging.write_bytes(b"partial")

        def discard(self):
            self.staging.unlink(missing_ok=True)

    started = threading.Event()
    permit = threading.Event()
    pipeline = ManagedPipeline([_script("slow", "55ABC555"), _script("after", "66ABC666")])

    def on_frame(name, frame_index):
        if name == "slow" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: StagingEncoder(path),
    )
    manager.start()
    try:
        slow = manager.submit(source, {})
        assert started.wait(timeout=5)
        manager.cancel(slow.id)
        permit.set()
        wait_until(lambda: manager.get(slow.id).status == "cancelled")
        slow_dir = store.root / slow.id
        assert not list(slow_dir.glob("annotated*"))
        after = manager.submit(source, {})
        wait_until(lambda: manager.get(after.id).status == "done")
    finally:
        permit.set()
        manager.close()


def test_cancel_cutoff(tmp_path):
    """A cancel accepted on the last frame wins, while finalizing rejects cancels."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("last", "44ABC444"), _script("final", "33ABC333")])
    last_frame = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "last" and frame_index == 2:
            last_frame.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    finalizing_seen = threading.Event()
    release_final = threading.Event()
    encoder_calls = [0]

    def make_encoder(path, fps, width, height):
        encoder_calls[0] += 1
        if encoder_calls[0] == 2:
            def gate():
                finalizing_seen.set()
                assert release_final.wait(timeout=5)

            return GateEncoder(gate)
        return GateEncoder()

    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=make_encoder,
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        last = manager.submit(source, {})
        final = manager.submit(source, {})
        assert last_frame.wait(timeout=5)

        manager.cancel(last.id)
        permit.set()
        wait_until(lambda: manager.get(last.id).status == "cancelled")
        records = manager.events(last.id).replay(0)
        assert [record["type"] for record in records] == ["progress", "progress", "done"]
        assert records[-1]["data"] == {"status": "cancelled"}

        # The next job may already be running when cancellation becomes visible.
        # Check the shared frame order once the second job is held in finalization.
        assert finalizing_seen.wait(timeout=5)
        assert pipeline.order == [("last", 1), ("last", 2), ("final", 1), ("final", 2)]
        assert manager.get(final.id).phase == "finalizing"
        with pytest.raises(JobConflict):
            manager.cancel(final.id)
        release_final.set()
        wait_until(lambda: manager.get(final.id).status == "done")

        with pytest.raises(JobConflict):
            manager.cancel(last.id)
    finally:
        permit.set()
        release_final.set()
        manager.close()


def test_cancel_wins_over_error(tmp_path):
    """An accepted cancellation is not converted into a pipeline failure."""
    store = JobStore(tmp_path / "jobs")
    doomed = {**_script("doomed", "00ABC000"), "boom_at": 1}
    pipeline = ManagedPipeline([doomed])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        job = manager.submit(source, {})
        assert started.wait(timeout=5)

        manager.cancel(job.id)
        permit.set()
        wait_until(lambda: manager.get(job.id).status == "cancelled")
        wait_until(
            lambda: any(
                record["type"] == "done"
                for record in manager.events(job.id).replay(0)
            )
        )

        cancelled = manager.get(job.id)
        assert cancelled.error is None
        records = manager.events(job.id).replay(0)
        assert records
        assert records[-1]["data"] == {"status": "cancelled"}
    finally:
        permit.set()
        manager.close()


def test_terminal_commit_retires_before_status_is_visible(tmp_path, monkeypatch):
    """Delete waits for completion retirement instead of racing a visible done status."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("finish")])
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    saving = threading.Event()
    allow = threading.Event()
    original_replace = Path.replace
    job_dir = None

    def gated_replace(self, target):
        if job_dir is not None and self.parent == job_dir and self.name == "job.json.tmp":
            try:
                payload = json.loads(self.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                payload = {}
            if payload.get("status") == "done":
                saving.set()
                assert allow.wait(timeout=5)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", gated_replace)
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        job = manager.submit(source, {})
        job_dir = store.root / job.id
        assert saving.wait(timeout=5)

        started = threading.Event()
        finished = threading.Event()
        outcome = []

        def get_then_delete():
            started.set()
            try:
                seen = manager.get(job.id)
                manager.delete(job.id)
                outcome.append(seen.status)
            except Exception as exc:
                outcome.append(exc)
            finally:
                finished.set()

        reader = threading.Thread(target=get_then_delete)
        reader.start()
        assert started.wait(timeout=5)
        assert not finished.wait(timeout=0.2)
        allow.set()
        reader.join(timeout=5)
        assert not reader.is_alive()
        assert outcome == ["done"]
        assert not (store.root / job.id).exists()
    finally:
        allow.set()
        manager.close()


def test_cancel_publication_waits_for_log_rewrite(tmp_path, monkeypatch):
    """Cancellation is not visible until plates are gone from the event log."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    pipeline = ManagedPipeline([_script("slow", "55ABC555")])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "slow" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    replacing = threading.Event()
    allow = threading.Event()
    original_replace = Path.replace
    job_dir = None

    def gated_replace(self, target):
        if job_dir is not None and self.parent == job_dir and self.name == "events.ndjson.tmp":
            replacing.set()
            assert allow.wait(timeout=5)
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", gated_replace)
    try:
        job = manager.submit(source, {})
        job_dir = store.root / job.id
        assert started.wait(timeout=5)
        manager.cancel(job.id)
        permit.set()
        assert replacing.wait(timeout=5)

        assert store.load(job.id).status == "running"
        listed = [item for item in manager.list() if item.id == job.id]
        assert listed[0].status == "running"
        raw = (job_dir / "events.ndjson").read_text(encoding="utf-8")
        assert "55ABC555" in raw

        allow.set()
        wait_until(lambda: manager.get(job.id).status == "cancelled")

        records = manager.events(job.id).replay(0)
        assert [record["type"] for record in records] == ["progress", "done"]
        assert records[-1]["data"] == {"status": "cancelled"}
        assert "55ABC555" not in (job_dir / "events.ndjson").read_text(encoding="utf-8")
        assert not (job_dir / "input.mp4").exists()
    finally:
        allow.set()
        permit.set()
        manager.close()


def test_cancel_running(tmp_path):
    """A running cancel stops at the next frame boundary and discards results."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("slow", "55ABC555"), _script("after", "66ABC666")])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "slow" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        slow = manager.submit(source, {})
        assert started.wait(timeout=5)

        manager.cancel(slow.id)
        permit.set()
        wait_until(lambda: manager.get(slow.id).status == "cancelled")

        cancelled = manager.get(slow.id)
        slow_dir = store.root / slow.id
        assert cancelled.phase is None
        assert cancelled.progress["frame"] == 1
        assert pipeline.order == [("slow", 1)]
        assert not (slow_dir / "input.mp4").exists()
        for name in ("summary.json", "summary.csv", "plates.json", "plates.csv"):
            assert not (slow_dir / name).exists()
        records = manager.events(slow.id).replay(0)
        assert [record["type"] for record in records] == ["progress", "done"]
        assert records[-1]["data"] == {"status": "cancelled"}
        assert "55ABC555" not in (slow_dir / "events.ndjson").read_text(encoding="utf-8")

        after = manager.submit(source, {})
        wait_until(lambda: manager.get(after.id).status == "done")
        assert manager.get(after.id).summary[0]["text"] == "66ABC666"
    finally:
        permit.set()
        manager.close()


def test_cancel_queued(tmp_path):
    """Cancelling a waiting job drops it from the queue without inference."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("running"), _script("never")])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "running" and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        running = manager.submit(source, {})
        waiting = manager.submit(source, {})
        assert started.wait(timeout=5)

        manager.cancel(waiting.id)

        cancelled = manager.get(waiting.id)
        waiting_dir = store.root / waiting.id
        assert cancelled.status == "cancelled"
        assert cancelled.phase is None
        assert not (waiting_dir / "input.mp4").exists()
        assert not (waiting_dir / "summary.json").exists()
        assert manager.events(waiting.id).replay(0) == [
            {"id": 1, "type": "done", "data": {"status": "cancelled"}}
        ]
        with pytest.raises(JobConflict):
            manager.cancel(waiting.id)

        permit.set()
        wait_until(lambda: manager.get(running.id).status == "done")
        assert pipeline.order == [("running", 1), ("running", 2)]
        assert len(pipeline.scripts) == 1
    finally:
        permit.set()
        manager.close()


def test_queued_subscription(tmp_path):
    """A stream acquired while queued follows the worker and receives cancellation."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ManagedPipeline([_script("first"), _script("second", "98ABC765")])
    first_started = threading.Event()
    first_permit = threading.Event()
    second_gate = threading.Event()
    second_permit = threading.Event()

    def on_frame(name, frame_index):
        if name == "first" and frame_index == 1:
            first_started.set()
            assert first_permit.wait(timeout=5)
        if name == "second" and frame_index == 2:
            second_gate.set()
            assert second_permit.wait(timeout=5)

    pipeline.on_frame = on_frame
    manager = JobManager(
        Host(pipeline),
        store,
        reader_factory=lambda path: FixedReader(2),
        encoder_factory=lambda path, fps, width, height: GateEncoder(),
    )
    manager.start()
    try:
        source = tmp_path / "clip.mp4"
        source.write_bytes(b"clip")
        manager.submit(source, {})
        second = manager.submit(source, {})
        assert first_started.wait(timeout=5)
        queued_log = manager.events(second.id)
        first_permit.set()
        assert second_gate.wait(timeout=5)

        async def follow():
            stream = queued_log.stream(0)
            pre = []
            while not ({"plate", "progress"} <= {event.event for event in pre}):
                pre.append(await anext(stream))
            await asyncio.to_thread(manager.cancel, second.id)
            second_permit.set()
            rest = [event async for event in stream]
            return pre, rest

        pre, rest = asyncio.run(asyncio.wait_for(follow(), timeout=3))
        pre_types = [event.event for event in pre]
        assert pre_types == ["log", "plate", "progress"]
        assert json.loads(pre[0].data) == {"message": "Processing video."}
        plate = json.loads(pre[1].data)
        assert plate == {
            "track_id": 1,
            "text": "98ABC765",
            "confidence": 0.9,
            "first_frame": 0,
            "best_frame": 0,
        }
        delivered = [(event.event, json.loads(event.data)) for event in rest]
        assert delivered[-1] == ("done", {"status": "cancelled"})
        assert all(event.event not in {"plate", "log"} for event in rest)
        assert manager.get(second.id).status == "cancelled"
    finally:
        first_permit.set()
        second_permit.set()
        manager.close()


def _encoder_factory(encoder_calls, finalizing, finish):
    def make(path, fps, width, height):
        encoder_calls[0] += 1
        if encoder_calls[0] == 2:
            def gate():
                finalizing.set()
                assert finish.wait(timeout=5)
            return GateEncoder(gate)
        return GateEncoder()

    return make
