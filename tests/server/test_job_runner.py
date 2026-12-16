"""Tests for one video job run."""

import copy
import json
import threading
import time

import numpy as np
import pytest

from server.encode import EncodeResult
from server.events import EventLog
from server.jobs.runner import JobCancelled, run_job
from server.jobs.store import JobStore
from src.tracking.tracker import PlateTrack


class ScriptedPipeline:
    """A pipeline whose calls and config changes are recorded."""

    def __init__(self):
        self.config = {
            "detection": {"confidence_threshold": 0.25},
            "tracking": {"max_age": 30},
        }
        self.tracks = {}
        self.frame_count = 7
        self.reset_calls = 0
        self.seen_thresholds = []
        self.frames = None

    def reset(self):
        self.reset_calls += 1
        self.tracks = {}
        self.frame_count = 0

    def process_frame(self, frame):
        assert self.reset_calls == 1
        assert frame.ndim == 3 and frame.shape[2] == 3
        self.seen_thresholds.append(self.config["detection"]["confidence_threshold"])
        self.frame_count += 1
        if self.frames is not None:
            self.tracks = self.frames[self.frame_count - 1]
            return self.tracks
        track = PlateTrack(self.frame_count, (1, 1, 3, 3), 0.8)
        self.tracks = {track.id: track}
        return self.tracks


class Host:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.base_config = copy.deepcopy(pipeline.config)
        self.lock = threading.Lock()


class RecordingReader:
    def __init__(self):
        self.fps = 10
        self.total_frames = 2
        self.width = 6
        self.height = 4
        self.released = False
        self.frames = None

    def read_frames(self, sample_rate):
        assert sample_rate == 1
        frames = self.frames or [np.zeros((4, 6, 3), dtype=np.uint8) for _ in range(2)]
        for index, frame in enumerate(frames):
            yield index, frame

    def release(self):
        self.released = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


class RecordingEncoder:
    def __init__(self, result=None, on_finalize=None):
        self.frames = []
        self.discarded = False
        self.finalize_calls = 0
        self.result = result or EncodeResult(None, [])
        self.on_finalize = on_finalize

    def write(self, frame):
        self.frames.append(frame.copy())

    def finalize(self):
        self.finalize_calls += 1
        if self.on_finalize is not None:
            self.on_finalize()
        return self.result

    def discard(self):
        self.discarded = True


def test_job_isolation(tmp_path):
    """A run resets the pipeline, uses its settings, and releases the reader."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {"detection.confidence_threshold": 0.6})
    pipeline = ScriptedPipeline()
    original = copy.deepcopy(pipeline.config)
    host = Host(pipeline)
    reader = RecordingReader()
    encoder = RecordingEncoder()
    started = threading.Event()
    release = threading.Event()
    original_process = pipeline.process_frame

    def process_and_pause(frame):
        started.set()
        assert release.wait(timeout=2)
        return original_process(frame)

    pipeline.process_frame = process_and_pause

    def run_while_locked():
        assert started.wait(timeout=2)
        assert not host.lock.acquire(blocking=False)
        release.set()

    checker = threading.Thread(target=run_while_locked)
    checker.start()
    run_job(
        job,
        store.root / job.id,
        host,
        EventLog(store.root / job.id),
        reader_factory=lambda path: reader,
        encoder_factory=lambda path, fps, width, height: encoder,
    )
    checker.join(timeout=2)

    assert not checker.is_alive()
    assert pipeline.reset_calls == 1
    assert pipeline.seen_thresholds == [0.6, 0.6]
    assert pipeline.frame_count == 0
    assert pipeline.tracks == {}
    assert pipeline.config == original
    assert reader.released
    assert not host.lock.locked()
    with pytest.raises(ValueError):
        run_job(
            store.create(source, {"missing.key": 1}),
            store.root,
            host,
            EventLog(tmp_path / "unused"),
            reader_factory=lambda path: reader,
            encoder_factory=lambda path, fps, width, height: encoder,
        )


def test_job_updates(tmp_path):
    """Each frame emits progress and only improved readings, then draws active boxes."""
    from src.pipeline.utils import draw_tracks_on_frame

    def frame_tracks(specs):
        tracks = {}
        for track_id, text, confidence, active, bbox in specs:
            track = PlateTrack(track_id, bbox, 0.8)
            track.update_text(text, confidence)
            track.is_active = active
            tracks[track_id] = track
        return tracks

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    pipeline = ScriptedPipeline()
    first_box = (10, 10, 60, 50)
    second_box = (80, 10, 130, 50)
    pipeline.frames = [
        frame_tracks(
            (
                (1, "12ABC345", 0.40, True, first_box),
                (2, None, 0.0, False, second_box),
            )
        ),
        frame_tracks(
            (
                (1, "12ABC345", 0.40, True, first_box),
                (2, "99XYZ999", 0.70, True, second_box),
            )
        ),
        frame_tracks(
            (
                (1, "12ABC345", 0.91, True, first_box),
                (2, "", 0.99, True, second_box),
            )
        ),
    ]
    reader = RecordingReader()
    reader.frames = [np.full((120, 160, 3), index, dtype=np.uint8) for index in (1, 2, 3)]
    reader.total_frames = 3
    encoder = RecordingEncoder()
    events = EventLog(store.root / job.id)
    started = time.perf_counter()

    run_job(
        job,
        store.root / job.id,
        Host(pipeline),
        events,
        reader_factory=lambda path: reader,
        encoder_factory=lambda path, fps, width, height: encoder,
    )

    records = events.replay(0)
    logs = [record for record in records if record["type"] == "log"]
    assert [record["data"] for record in logs] == [
        {"message": "Processing video."},
        {"message": "Finalizing video and exports."},
        {"message": "Results exported."},
    ]
    assert records[0] == {
        "id": 1,
        "type": "log",
        "data": {"message": "Processing video."},
    }
    progress = [record for record in records if record["type"] == "progress"]
    plates = [record for record in records if record["type"] == "plate"]
    assert [item["data"]["frame"] for item in progress] == [1, 2, 3]
    assert all(
        item["data"]["total"] == 3 and item["data"]["phase"] == "processing"
        for item in progress
    )
    assert all(item["data"]["fps"] > 0 for item in progress)
    assert time.perf_counter() - started < 1
    assert [item["data"]["text"] for item in plates] == ["12ABC345", "99XYZ999", "12ABC345"]
    assert plates[0]["data"] == {
        "track_id": 1,
        "text": "12ABC345",
        "confidence": 0.4,
        "first_frame": 0,
        "best_frame": 0,
    }
    assert plates[2]["data"]["confidence"] == 0.91
    assert plates[2]["data"]["best_frame"] == 2
    assert len(encoder.frames) == 3
    expected_annotations = [
        draw_tracks_on_frame(reader.frames[index], pipeline.frames[index])
        for index in range(3)
    ]
    for actual, expected, source_frame in zip(
        encoder.frames, expected_annotations, reader.frames
    ):
        assert np.array_equal(actual, expected)
        assert not np.array_equal(actual, source_frame)
    assert tuple(encoder.frames[0][10, 80]) == (1, 1, 1)
    assert tuple(encoder.frames[1][10, 80]) == (0, 255, 0)
    assert tuple(encoder.frames[2][10, 80]) == (0, 255, 0)
    assert all(tuple(encoder.frames[index][10, 10]) == (0, 255, 0) for index in range(3))
    assert all(tuple(frame[10, 80]) == (index, index, index)
               for index, frame in enumerate(reader.frames, start=1))
    assert json.dumps(records).count("99XYZ999") == 1


def test_job_summary(tmp_path):
    """Persisted summaries match the winning readings, including an empty result."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    pipeline = ScriptedPipeline()
    pipeline.frames = [
        _tracks((1, "12ABC345", 0.4, True)),
        _tracks((1, "12ABC345", 0.91, True)),
        _tracks((1, None, 0.0, False)),
    ]
    reader = RecordingReader()
    reader.total_frames = 3
    job_dir = store.root / job.id

    run_job(
        job,
        job_dir,
        Host(pipeline),
        EventLog(job_dir),
        reader_factory=lambda path: reader,
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(),
    )

    live = [
        record["data"]
        for record in EventLog(job_dir).replay(0)
        if record["type"] == "plate"
    ]
    winner = {
        "track_id": 1,
        "text": "12ABC345",
        "confidence": 0.91,
        "first_frame": 0,
        "best_frame": 1,
    }
    assert json.loads((job_dir / "summary.json").read_text(encoding="utf-8")) == [winner]
    assert live[-1] == winner
    assert (job_dir / "summary.csv").read_text(encoding="utf-8") == (
        "track_id,text,confidence,first_frame,best_frame\n1,12ABC345,0.91,0,1\n"
    )

    empty = store.create(source, {})
    empty_pipeline = ScriptedPipeline()
    empty_pipeline.frames = [_tracks((1, None, 0.0, True))]
    empty_reader = RecordingReader()
    empty_reader.frames = [np.zeros((4, 6, 3), dtype=np.uint8)]
    empty_reader.total_frames = 1
    empty_dir = store.root / empty.id
    run_job(
        empty,
        empty_dir,
        Host(empty_pipeline),
        EventLog(empty_dir),
        reader_factory=lambda path: empty_reader,
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(),
    )
    assert json.loads((empty_dir / "summary.json").read_text(encoding="utf-8")) == []
    assert (empty_dir / "summary.csv").read_text(encoding="utf-8") == (
        "track_id,text,confidence,first_frame,best_frame\n"
    )


def test_job_details(tmp_path):
    """Detailed exports use the CLI frame schema and survive later track mutation."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    pipeline = ScriptedPipeline()
    first = _tracks((1, "12ABC345", 0.8126, True), (2, None, 0.0, False))
    second = _tracks((1, "", 0.2, True))
    pipeline.frames = [first, second]
    reader = RecordingReader()
    reader.frames = [np.zeros((4, 6, 3), dtype=np.uint8) for _ in range(2)]
    reader.fps = 10
    reader.total_frames = 8
    job_dir = store.root / job.id
    started = time.perf_counter()

    run_job(
        job,
        job_dir,
        Host(pipeline),
        EventLog(job_dir),
        reader_factory=lambda path: reader,
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(),
    )
    first[1].text = "MUTATED"

    payload = json.loads((job_dir / "plates.json").read_text(encoding="utf-8"))
    stats = payload["statistics"]
    assert payload["frames"] == [
        {
            "frame": 0,
            "timestamp": 0.0,
            "tracks": [
                {
                    "id": 1,
                    "text": "12ABC345",
                    "ocr_confidence": 0.813,
                    "detection_confidence": 0.8,
                    "bbox": [1, 1, 3, 3],
                    "age": 0,
                }
            ],
        },
        {
            "frame": 1,
            "timestamp": 0.1,
            "tracks": [
                {
                    "id": 1,
                    "text": "",
                    "ocr_confidence": 0.0,
                    "detection_confidence": 0.8,
                    "bbox": [1, 1, 3, 3],
                    "age": 0,
                }
            ],
        },
    ]
    assert stats["frames_processed"] == 2
    assert stats["total_frames"] == 8
    assert stats["sample_rate"] == 1
    assert stats["plates_detected"] == 2
    assert stats["plates_recognized"] == 2
    assert stats["unique_plates"] == 1
    assert 0 <= stats["elapsed_time"] <= time.perf_counter() - started
    assert stats["fps"] == stats["frames_processed"] / stats["elapsed_time"]
    assert (job_dir / "plates.csv").read_text(encoding="utf-8") == (
        "frame,timestamp,track_id,text,ocr_confidence,detection_confidence,x1,y1,x2,y2,age\n"
        "0,0.00,1,12ABC345,0.813,0.8,1,1,3,3,0\n"
        "1,0.10,1,,0.0,0.8,1,1,3,3,0\n"
    )


def test_job_video_result(tmp_path):
    """The actual encoder output and warnings are recorded without losing data."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")

    fallback = store.create(source, {})
    fallback_dir = store.root / fallback.id
    output = fallback_dir / "annotated.avi"
    reader = RecordingReader()
    reader.total_frames = 2
    run_job(
        fallback,
        fallback_dir,
        Host(ScriptedPipeline()),
        EventLog(fallback_dir),
        reader_factory=lambda path: reader,
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(
            EncodeResult(output, ["Video may not play in browsers."])
        ),
    )

    assert fallback.video_info == {
        "fps": 10,
        "width": 6,
        "height": 4,
        "total_frames": 2,
        "output": "annotated.avi",
    }
    assert fallback.warnings == ["Video may not play in browsers."]
    assert (fallback_dir / "summary.json").is_file()
    fallback_logs = [
        record["data"]["message"]
        for record in EventLog(fallback_dir).replay(0)
        if record["type"] == "log"
    ]
    assert fallback_logs == [
        "Processing video.",
        "Finalizing video and exports.",
        "Video may not play in browsers.",
        "Results exported.",
    ]

    broken = store.create(source, {})
    broken_dir = store.root / broken.id
    broken_reader = RecordingReader()
    broken_reader.frames = [np.zeros((4, 6, 3), dtype=np.uint8)]
    broken_reader.total_frames = 1
    run_job(
        broken,
        broken_dir,
        Host(ScriptedPipeline()),
        EventLog(broken_dir),
        reader_factory=lambda path: broken_reader,
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(
            EncodeResult(None, ["Video could not be created."])
        ),
    )

    assert broken.video_info["output"] is None
    assert broken.warnings == ["Video could not be created."]
    assert (broken_dir / "summary.json").is_file()
    assert (broken_dir / "plates.json").is_file()
    broken_logs = [
        record["data"]["message"]
        for record in EventLog(broken_dir).replay(0)
        if record["type"] == "log"
    ]
    assert broken_logs == [
        "Processing video.",
        "Finalizing video and exports.",
        "Video could not be created.",
        "Results exported.",
    ]

    multi = store.create(source, {})
    multi_dir = store.root / multi.id
    multi_warnings = [
        "Video may not play in browsers.",
        "Video conversion failed.",
    ]
    run_job(
        multi,
        multi_dir,
        Host(ScriptedPipeline()),
        EventLog(multi_dir),
        reader_factory=lambda path: RecordingReader(),
        encoder_factory=lambda path, fps, width, height: RecordingEncoder(
            EncodeResult(multi_dir / "annotated.avi", multi_warnings)
        ),
    )
    multi_logs = [
        record["data"]["message"]
        for record in EventLog(multi_dir).replay(0)
        if record["type"] == "log"
    ]
    assert multi_logs == [
        "Processing video.",
        "Finalizing video and exports.",
        *multi_warnings,
        "Results exported.",
    ]


def test_unfinished_encoder_is_discarded(tmp_path):
    """Cancel and failure discard the encoder once; success finalizes without discarding."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")

    cancelled = store.create(source, {})
    cancel_encoder = RecordingEncoder()
    checks = [0]

    def should_cancel():
        checks[0] += 1
        return checks[0] > 1

    with pytest.raises(JobCancelled):
        run_job(
            cancelled,
            store.root / cancelled.id,
            Host(ScriptedPipeline()),
            EventLog(store.root / cancelled.id),
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: cancel_encoder,
            should_cancel=should_cancel,
        )
    assert cancel_encoder.discarded
    assert cancel_encoder.finalize_calls == 0
    assert len(cancel_encoder.frames) == 1

    failed = store.create(source, {})
    fail_encoder = RecordingEncoder()
    fail_pipeline = ScriptedPipeline()
    original_process = fail_pipeline.process_frame

    def boom_on_second(frame):
        if fail_pipeline.frame_count == 1:
            raise RuntimeError("detector exploded")
        return original_process(frame)

    fail_pipeline.process_frame = boom_on_second
    with pytest.raises(RuntimeError, match="detector exploded"):
        run_job(
            failed,
            store.root / failed.id,
            Host(fail_pipeline),
            EventLog(store.root / failed.id),
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: fail_encoder,
        )
    assert fail_encoder.discarded
    assert fail_encoder.finalize_calls == 0

    broken = store.create(source, {})
    broken_encoder = RecordingEncoder(
        on_finalize=lambda: (_ for _ in ()).throw(RuntimeError("encoder exploded"))
    )
    with pytest.raises(RuntimeError, match="encoder exploded"):
        run_job(
            broken,
            store.root / broken.id,
            Host(ScriptedPipeline()),
            EventLog(store.root / broken.id),
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: broken_encoder,
        )
    assert broken_encoder.discarded

    ok = store.create(source, {})
    ok_encoder = RecordingEncoder()
    run_job(
        ok,
        store.root / ok.id,
        Host(ScriptedPipeline()),
        EventLog(store.root / ok.id),
        reader_factory=lambda path: RecordingReader(),
        encoder_factory=lambda path, fps, width, height: ok_encoder,
    )
    assert ok_encoder.finalize_calls == 1
    assert not ok_encoder.discarded


def test_discard_failure_preserves_primary_error(tmp_path):
    """A failing discard must not mask the processing error or cancellation."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")

    class FailingDiscardEncoder(RecordingEncoder):
        def discard(self):
            super().discard()
            raise PermissionError("annotated.mp4 is locked")

    failed = store.create(source, {})
    pipeline = ScriptedPipeline()
    original_process = pipeline.process_frame

    def boom(frame):
        if pipeline.frame_count == 1:
            raise RuntimeError("detector exploded")
        return original_process(frame)

    pipeline.process_frame = boom
    encoder = FailingDiscardEncoder()
    with pytest.raises(RuntimeError, match="detector exploded"):
        run_job(
            failed,
            store.root / failed.id,
            Host(pipeline),
            EventLog(store.root / failed.id),
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: encoder,
        )
    assert encoder.discarded

    cancelled = store.create(source, {})
    cancel_encoder = FailingDiscardEncoder()
    checks = [0]

    def should_cancel():
        checks[0] += 1
        return checks[0] > 1

    with pytest.raises(JobCancelled):
        run_job(
            cancelled,
            store.root / cancelled.id,
            Host(ScriptedPipeline()),
            EventLog(store.root / cancelled.id),
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: cancel_encoder,
            should_cancel=should_cancel,
        )
    assert cancel_encoder.discarded


def test_finalizing_log_precedes_video_finalization(tmp_path):
    """Finalization acceptance is logged before the encoder finalizes."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    job_dir = store.root / job.id
    events = EventLog(job_dir)
    seen_at_finalize = []

    def snapshot():
        seen_at_finalize.extend(
            record["data"] for record in events.replay(0) if record["type"] == "log"
        )

    encoder = RecordingEncoder(on_finalize=snapshot)
    run_job(
        job,
        job_dir,
        Host(ScriptedPipeline()),
        events,
        reader_factory=lambda path: RecordingReader(),
        encoder_factory=lambda path, fps, width, height: encoder,
    )
    assert seen_at_finalize == [
        {"message": "Processing video."},
        {"message": "Finalizing video and exports."},
    ]

    refused = store.create(source, {})
    refused_dir = store.root / refused.id
    refused_events = EventLog(refused_dir)
    refused_encoder = RecordingEncoder()
    with pytest.raises(JobCancelled):
        run_job(
            refused,
            refused_dir,
            Host(ScriptedPipeline()),
            refused_events,
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: refused_encoder,
            begin_finalizing=lambda: False,
        )
    assert refused_encoder.finalize_calls == 0
    messages = [
        record["data"]["message"]
        for record in refused_events.replay(0)
        if record["type"] == "log"
    ]
    assert messages == ["Processing video."]


def test_reader_entry_failure_has_no_startup_log(tmp_path):
    """The processing message is emitted only after the reader opens."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    job_dir = store.root / job.id
    events = EventLog(job_dir)

    class BrokenReader:
        fps = 10
        total_frames = 2
        width = 6
        height = 4

        def __enter__(self):
            raise RuntimeError("cannot open video")

        def __exit__(self, *exc):
            pass

    with pytest.raises(RuntimeError, match="cannot open video"):
        run_job(
            job,
            job_dir,
            Host(ScriptedPipeline()),
            events,
            reader_factory=lambda path: BrokenReader(),
            encoder_factory=lambda path, fps, width, height: RecordingEncoder(),
        )
    assert events.replay(0) == []


def test_export_failure_has_no_completion_log(tmp_path):
    """A failed summary write never logs successful export."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    store = JobStore(tmp_path / "jobs")
    job = store.create(source, {})
    job_dir = store.root / job.id
    (job_dir / "summary.csv").mkdir()
    events = EventLog(job_dir)

    with pytest.raises(OSError):
        run_job(
            job,
            job_dir,
            Host(ScriptedPipeline()),
            events,
            reader_factory=lambda path: RecordingReader(),
            encoder_factory=lambda path, fps, width, height: RecordingEncoder(),
        )

    messages = [
        record["data"]["message"]
        for record in events.replay(0)
        if record["type"] == "log"
    ]
    assert messages == ["Processing video.", "Finalizing video and exports."]


def _tracks(*specs):
    tracks = {}
    for track_id, text, confidence, active in specs:
        track = PlateTrack(track_id, (1, 1, 3, 3), 0.8)
        track.update_text(text, confidence)
        track.is_active = active
        tracks[track_id] = track
    return tracks
