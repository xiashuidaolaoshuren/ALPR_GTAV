"""HTTP job lifecycle tests."""

import copy
import csv
import io
import json
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from fastapi.testclient import TestClient

from server.app import create_app
from server.encode import EncodeResult
from server.events import EventLog
from server.jobs.store import JobStore
from src.tracking.tracker import PlateTrack
from tests.server.helpers import wait_until


class ApiPipeline:
    """A scripted pipeline returning one frame of tracks per run."""

    def __init__(self, runs=None):
        self.config = {"detection": {"confidence_threshold": 0.25}}
        self.runs = list(runs or [])
        self.tracks = {}
        self.frame_count = 0
        self.current = None
        self.on_frame = None
        self.reset_count = 0

    def reset(self):
        self.tracks = {}
        self.frame_count = 0
        self.reset_count += 1
        if self.runs:
            self.current = self.runs.pop(0)

    def process_frame(self, frame):
        self.frame_count += 1
        if self.on_frame is not None:
            self.on_frame(self.frame_count)
        rows = self.current[self.frame_count - 1] if self.current else {}
        self.tracks = rows
        return rows


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "pipeline_config.yaml"


class ApiHost:
    """Minimal model host for the HTTP routes."""

    def __init__(self, pipeline=None):
        self.pipeline = pipeline or ApiPipeline()
        with CONFIG_PATH.open("r", encoding="utf-8") as handle:
            self.base_config = yaml.safe_load(handle)
        self.pipeline.config = copy.deepcopy(self.base_config)
        self.lock = threading.Lock()
        self.ffmpeg_available = True
        self.report_devices = lambda: {
            "devices": {"detection": "cpu", "ocr": "cpu"},
            "warnings": [],
        }


class ApiReader:
    """Yield synthetic frames without opening a codec."""

    def __init__(self, frames=2):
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


class ApiEncoder:
    """Complete annotated output without invoking a codec."""

    def __init__(
        self, path, fps=10, width=6, height=4, output="annotated.mp4", on_finalize=None
    ):
        self.path = path
        self.output = output
        self.on_finalize = on_finalize

    def write(self, frame):
        pass

    def finalize(self):
        if self.on_finalize is not None:
            self.on_finalize()
        if self.output is not None:
            self.path.write_bytes(b"video-bytes")
            return EncodeResult(self.path, [])
        return EncodeResult(None, [])

    def discard(self):
        pass


def track(track_id=1, text="12ABC345", confidence=0.9):
    item = PlateTrack(track_id, (1, 1, 3, 3), 0.8)
    item.update_text(text, confidence)
    return item


class RecordingCapture:
    """Stand-in for an external OpenCV capture reporting successful open/release."""

    def __init__(self, path):
        self.path = path
        self.released = False

    def isOpened(self):
        return True

    def release(self):
        self.released = True


def fake_video_capture(monkeypatch):
    """Replace the external OpenCV boundary for synthetic upload payloads."""
    captures = []

    def factory(path):
        capture = RecordingCapture(path)
        captures.append(capture)
        return capture

    monkeypatch.setattr("cv2.VideoCapture", factory)
    return captures


PUBLIC_JOB_KEYS = {
    "id",
    "status",
    "phase",
    "progress",
    "settings",
    "source_filename",
    "video_info",
    "warnings",
    "error",
    "summary",
    "created_at",
}


def test_jobs_history(tmp_path):
    """History lists newest submissions first with only public job fields."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    older = store.create(source, {}, source_filename="older.mp4")
    older.status = "done"
    store.save(older)
    (store.root / older.id / "summary.json").write_text("[]\n", encoding="utf-8")
    newer = store.create(
        source, {"detection.confidence_threshold": 0.4}, source_filename="newer.mp4"
    )
    newer.status = "failed"
    newer.error = "bad"
    store.save(newer)

    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        response = client.get("/api/jobs")

    assert response.status_code == 200
    items = response.json()
    assert [item["id"] for item in items] == [newer.id, older.id]
    assert all(set(item) == PUBLIC_JOB_KEYS for item in items)
    assert items[0]["settings"] == {"detection.confidence_threshold": 0.4}
    assert items[0]["source_filename"] == "newer.mp4"
    assert items[0]["error"] == "bad"
    assert items[0]["summary"] is None
    assert items[1]["summary"] is None
    assert items[0]["created_at"] == newer.created_at
    assert items[1]["created_at"] == older.created_at
    assert datetime.fromisoformat(items[0]["created_at"]).tzinfo is not None


def test_job_detail(tmp_path):
    """Detail returns persisted winners only when available and rejects bad ids."""
    import json

    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    done = store.create(source, {}, source_filename="done.mp4")
    done.status = "done"
    done.video_info = {"fps": 10, "width": 6, "height": 4, "total_frames": 2, "output": None}
    store.save(done)
    rows = [
        {"track_id": 3, "text": "12ABC345", "confidence": 0.91, "first_frame": 0, "best_frame": 1}
    ]
    (store.root / done.id / "summary.json").write_text(json.dumps(rows), encoding="utf-8")
    empty = store.create(source, {})
    empty.status = "done"
    store.save(empty)
    (store.root / empty.id / "summary.json").write_text("[]\n", encoding="utf-8")
    failed = store.create(source, {})
    failed.status = "failed"
    failed.error = "boom"
    store.save(failed)
    cancelled = store.create(source, {})
    cancelled.status = "cancelled"
    store.save(cancelled)
    (store.root / cancelled.id / "summary.json").write_text(json.dumps(rows), encoding="utf-8")

    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        detail = client.get(f"/api/jobs/{done.id}")
        blank = client.get(f"/api/jobs/{empty.id}")
        error = client.get(f"/api/jobs/{failed.id}")
        cancelled_response = client.get(f"/api/jobs/{cancelled.id}")
        missing = client.get("/api/jobs/not-a-uuid")

    assert detail.status_code == 200
    assert set(detail.json()) == PUBLIC_JOB_KEYS
    assert detail.json()["summary"] == rows
    assert blank.json()["summary"] == []
    assert error.json()["summary"] is None
    assert cancelled_response.json()["summary"] is None
    assert missing.status_code == 404


def test_job_detail_live(tmp_path):
    """Detail reports a running job's current phase and progress snapshot."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ApiPipeline([[{1: track()}] * 2])
    entered = threading.Event()
    release = threading.Event()

    def gate(frame_index):
        if frame_index == 2:
            entered.set()
            assert release.wait(timeout=5)

    pipeline.on_frame = gate
    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    try:
        with TestClient(app) as client:
            try:
                job = app.state.job_manager.submit(source, {})
                assert entered.wait(timeout=5)
                response = client.get(f"/api/jobs/{job.id}")
                assert response.status_code == 200
                payload = response.json()
                assert set(payload) == PUBLIC_JOB_KEYS
                assert payload["status"] == "running"
                assert payload["phase"] == "processing"
                assert payload["progress"]["frame"] == 1
                assert payload["progress"]["total"] == 2
                assert payload["progress"]["phase"] == "processing"
                assert payload["progress"]["fps"] > 0
                assert payload["summary"] is None
                assert payload["video_info"] is None

                listing = client.get("/api/jobs")
                assert listing.status_code == 200
                listed = next(item for item in listing.json() if item["id"] == job.id)
                assert set(listed) == PUBLIC_JOB_KEYS
                assert listed["status"] == "running"
                assert listed["phase"] == "processing"
                assert listed["progress"] == payload["progress"]
                assert listed["summary"] is None
                release.set()
                wait_until(lambda: app.state.job_manager.get(job.id).status == "done")
            finally:
                release.set()
    finally:
        release.set()


def test_upload_job(tmp_path, monkeypatch):
    """A rejected path-like name is display-only and the owned copy is staged."""
    import json
    import uuid

    captures = fake_video_capture(monkeypatch)
    store = JobStore(tmp_path / "jobs")
    pipeline = ApiPipeline([[{1: track()}] * 2])
    entered = threading.Event()
    release = threading.Event()

    def gate(frame_index):
        if frame_index == 1 and not entered.is_set():
            entered.set()
            assert release.wait(timeout=5)

    pipeline.on_frame = gate
    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/jobs",
                files={"file": ("../../My Clip.MP4", b"video-data", "video/mp4")},
                data={"settings": json.dumps({"detection.confidence_threshold": 0.42})},
            )
            assert response.status_code == 202
            payload = response.json()
            assert set(payload) == PUBLIC_JOB_KEYS
            assert payload["source_filename"] == "My Clip.MP4"
            assert payload["settings"] == {"detection.confidence_threshold": 0.42}
            assert payload["summary"] is None
            assert len(captures) == 1
            assert captures[0].path.endswith(".mp4")
            assert captures[0].released
            job_id = payload["id"]
            assert str(uuid.UUID(job_id)) == job_id
            assert entered.wait(timeout=5)
            owned = store.root / job_id / "input.mp4"
            assert owned.read_bytes() == b"video-data"
            assert not (tmp_path / "My Clip.MP4").exists()
            release.set()
    finally:
        release.set()

    done = store.load(job_id)
    assert done.status == "done", done.error
    assert not owned.exists()


def test_upload_settings(tmp_path):
    """Malformed, non-object, unknown or out-of-range settings never queue a job."""
    store = JobStore(tmp_path / "jobs")
    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    invalid = [
        "{",
        "[]",
        "null",
        '"text"',
        '{"unknown.setting": 1}',
        '{"detection.confidence_threshold": 2}',
        '{"tracking.ocr_interval": true}',
    ]
    with TestClient(app) as client:
        for raw in invalid:
            response = client.post(
                "/api/jobs",
                files={"file": ("clip.mp4", b"data", "video/mp4")},
                data={"settings": raw},
            )
            assert response.status_code == 422, raw

    assert store.list() == []
    assert not any(path.name.startswith(".upload-") for path in store.root.iterdir())


def test_upload_extension(tmp_path):
    """Unsupported or absent suffixes are rejected before a job is staged."""
    store = JobStore(tmp_path / "jobs")
    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        for name in ("clip.exe", "clip", "clip.mp4.exe", "folder\\clip.gif"):
            response = client.post(
                "/api/jobs",
                files={"file": (name, b"data", "application/octet-stream")},
            )
            assert response.status_code == 415, name

    assert store.list() == []
    assert not any(path.name.startswith(".upload-") for path in store.root.iterdir())


def test_upload_limit(tmp_path, monkeypatch):
    """The upload byte limit accepts the exact maximum and rejects one more byte."""
    from server.routes import jobs as job_routes

    monkeypatch.setattr(job_routes, "MAX_UPLOAD_BYTES", 6)
    captures = fake_video_capture(monkeypatch)
    store = JobStore(tmp_path / "jobs")
    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        too_large = client.post(
            "/api/jobs",
            files={"file": ("over.mp4", b"1234567", "video/mp4")},
        )
        assert too_large.status_code == 413
        assert store.list() == []
        assert captures == []
        assert not any(path.name.startswith(".upload-") for path in store.root.iterdir())

        exact = client.post(
            "/api/jobs",
            files={"file": ("exact.mp4", b"123456", "video/mp4")},
        )
        assert exact.status_code == 202
        assert len(captures) == 1
        assert captures[0].released
        job_id = exact.json()["id"]
        manager = app.state.job_manager
        wait_until(lambda: manager.get(job_id).status == "done")


def test_upload_unopenable(tmp_path):
    """A video OpenCV cannot open is rejected and leaves no staging file."""
    store = JobStore(tmp_path / "jobs")
    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            files={"file": ("broken.mp4", b"not a video", "video/mp4")},
        )
    assert response.status_code == 422
    assert store.list() == []
    assert not any(path.name.startswith(".upload-") for path in store.root.iterdir())


def test_job_cancel(tmp_path):
    """Cancel returns the live snapshot, rejects finalizing or terminal jobs and maps conflicts."""
    import uuid

    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    first = store.create(source, {})
    second = store.create(source, {})
    pipeline = ApiPipeline([[{1: track()}] * 2, [{1: track()}] * 2])
    processing = threading.Event()
    release_processing = threading.Event()
    finalizing = threading.Event()
    release_finalizing = threading.Event()

    def on_frame(frame_index):
        if pipeline.reset_count == 1 and frame_index == 1:
            processing.set()
            assert release_processing.wait(timeout=5)

    pipeline.on_frame = on_frame
    encoder_calls = [0]

    def make_encoder(path, fps, width, height):
        encoder_calls[0] += 1
        gate = None
        if encoder_calls[0] == 2:
            def gate():
                finalizing.set()
                assert release_finalizing.wait(timeout=5)
        return ApiEncoder(path, on_finalize=gate)

    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=make_encoder,
    )
    try:
        with TestClient(app) as client:
            try:
                manager = app.state.job_manager
                assert processing.wait(timeout=5)
                response = client.post(f"/api/jobs/{first.id}/cancel")
                assert response.status_code == 200
                assert set(response.json()) == PUBLIC_JOB_KEYS
                assert response.json()["status"] == "running"
                release_processing.set()
                wait_until(lambda: manager.get(first.id).status == "cancelled")
                assert client.post(f"/api/jobs/{first.id}/cancel").status_code == 409

                assert finalizing.wait(timeout=5)
                assert manager.get(second.id).phase == "finalizing"
                assert client.post(f"/api/jobs/{second.id}/cancel").status_code == 409
                release_finalizing.set()
                wait_until(lambda: manager.get(second.id).status == "done")
                missing = client.post(f"/api/jobs/{uuid.uuid4()}/cancel")
                assert missing.status_code == 404
            finally:
                release_processing.set()
                release_finalizing.set()
    finally:
        release_processing.set()
        release_finalizing.set()


def test_cancel_publication_is_atomic_for_rest_and_sse(tmp_path, monkeypatch):
    """REST, history, and SSE never expose a cancelled job with plate data."""
    store = JobStore(tmp_path / "jobs")
    pipeline = ApiPipeline([[{1: track(1, "55ABC555", 0.9)}] * 2])
    started = threading.Event()
    permit = threading.Event()

    def on_frame(frame_index):
        if pipeline.reset_count == 1 and frame_index == 1:
            started.set()
            assert permit.wait(timeout=5)

    pipeline.on_frame = on_frame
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
    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    try:
        with TestClient(app) as client:
            try:
                source = tmp_path / "clip.mp4"
                source.write_bytes(b"clip")
                job = app.state.job_manager.submit(source, {})
                job_dir = store.root / job.id
                assert started.wait(timeout=5)
                assert client.post(f"/api/jobs/{job.id}/cancel").status_code == 200
                permit.set()
                assert replacing.wait(timeout=5)

                listed = client.get("/api/jobs").json()
                assert [item["status"] for item in listed if item["id"] == job.id] == ["running"]
                raw = (job_dir / "events.ndjson").read_text(encoding="utf-8")
                assert "55ABC555" in raw

                allow.set()
                wait_until(lambda: store.load(job.id).status == "cancelled")
                detail = client.get(f"/api/jobs/{job.id}").json()
                assert detail["status"] == "cancelled"
                assert detail["progress"]["frame"] == 1
                listed = client.get("/api/jobs").json()
                assert [item["status"] for item in listed if item["id"] == job.id] == [
                    "cancelled"
                ]

                replay = parse_sse(client.get(f"/api/jobs/{job.id}/events").text)
                assert [event[0] for event in replay] == ["progress", "done"]
                assert replay[-1][2] == {"status": "cancelled"}
                assert "55ABC555" not in client.get(f"/api/jobs/{job.id}/events").text

                resumed = parse_sse(
                    client.get(
                        f"/api/jobs/{job.id}/events", headers={"Last-Event-ID": "1"}
                    ).text
                )
                assert [event[0] for event in resumed] == ["progress", "done"]
                assert [int(event[1]) for event in resumed] == sorted(
                    int(event[1]) for event in resumed
                )
                assert all(int(event[1]) > 1 for event in resumed)
                assert "55ABC555" not in str(resumed)

                for name in ("summary.csv", "plates.json", "plates.csv", "video"):
                    assert client.get(f"/api/jobs/{job.id}/{name}").status_code == 404
            finally:
                allow.set()
                permit.set()
    finally:
        allow.set()
        permit.set()


def test_job_delete(tmp_path):
    """Delete refuses active jobs and removes a terminal job folder once."""
    import uuid

    store = JobStore(tmp_path / "jobs")
    pipeline = ApiPipeline([[{1: track()}] * 2])
    entered = threading.Event()
    release = threading.Event()

    def gate(frame_index):
        if frame_index == 1:
            entered.set()
            assert release.wait(timeout=5)

    pipeline.on_frame = gate
    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    try:
        with TestClient(app) as client:
            try:
                manager = app.state.job_manager
                job = manager.submit(source, {})
                assert entered.wait(timeout=5)
                assert client.delete(f"/api/jobs/{job.id}").status_code == 409
                release.set()
                wait_until(lambda: manager.get(job.id).status == "done")
                response = client.delete(f"/api/jobs/{job.id}")
                assert response.status_code == 204
                assert response.content == b""
                assert not (store.root / job.id).exists()
                assert client.delete(f"/api/jobs/{job.id}").status_code == 404
                assert client.delete(f"/api/jobs/{uuid.uuid4()}").status_code == 404
            finally:
                release.set()
    finally:
        release.set()


def parse_sse(text):
    """Parse an SSE response body into (event, id, data) tuples."""
    events = []
    for block in text.replace("\r\n", "\n").strip().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            key, _, value = line.partition(": ")
            fields[key] = value
        events.append((fields.get("event"), fields.get("id"), json.loads(fields["data"])))
    return events


def test_job_events(tmp_path):
    """The SSE route replays stored events and closes at the terminal event."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    progress = {"frame": 1, "total": 2, "fps": 4, "phase": "processing"}
    plate = {
        "track_id": 1,
        "text": "12ABC345",
        "confidence": 0.9,
        "first_frame": 0,
        "best_frame": 0,
    }
    done = store.create(source, {})
    done.status = "done"
    store.save(done)
    log = EventLog(store.root / done.id)
    log.append("progress", progress)
    log.append("plate", plate)
    log.append("log", {"message": "recognized"})
    log.append("done", {"status": "done"})

    cancelled = store.create(source, {})
    cancelled.status = "cancelled"
    store.save(cancelled)
    cancel_log = EventLog(store.root / cancelled.id)
    cancel_log.append("progress", progress)
    cancel_log.append("plate", plate)
    cancel_log.append("log", {"message": "secret"})
    cancel_log.append("done", {"status": "cancelled"})

    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        response = client.get(f"/api/jobs/{done.id}/events")
        cancelled_response = client.get(f"/api/jobs/{cancelled.id}/events")
        missing = client.get("/api/jobs/not-a-uuid/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse_sse(response.text) == [
        ("progress", "1", progress),
        ("plate", "2", plate),
        ("log", "3", {"message": "recognized"}),
        ("done", "4", {"status": "done"}),
    ]
    assert cancelled_response.status_code == 200
    assert parse_sse(cancelled_response.text) == [
        ("progress", "1", progress),
        ("done", "4", {"status": "cancelled"}),
    ]
    assert "12ABC345" not in cancelled_response.text
    assert "secret" not in cancelled_response.text
    assert missing.status_code == 404


def test_job_resume(tmp_path):
    """Last-Event-ID resumes strictly after the cursor and rejects invalid values."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    done = store.create(source, {})
    done.status = "done"
    store.save(done)
    log = EventLog(store.root / done.id)
    for index in range(1, 5):
        if index < 4:
            log.append("progress", {"frame": index, "total": 3, "fps": 4, "phase": "processing"})
        else:
            log.append("done", {"status": "done"})

    app = create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with TestClient(app) as client:
        resumed = client.get(f"/api/jobs/{done.id}/events", headers={"Last-Event-ID": "2"})
        start = client.get(f"/api/jobs/{done.id}/events", headers={"Last-Event-ID": "0"})
        absent = client.get(f"/api/jobs/{done.id}/events")
        invalid = [
            client.get(f"/api/jobs/{done.id}/events", headers={"Last-Event-ID": raw})
            for raw in ("abc", "-1", "1.5", "+2", "", " 2")
        ]

    assert resumed.status_code == 200
    assert [event[1] for event in parse_sse(resumed.text)] == ["3", "4"]
    assert [event[1] for event in parse_sse(start.text)] == ["1", "2", "3", "4"]
    assert [event[1] for event in parse_sse(absent.text)] == ["1", "2", "3", "4"]
    assert all(response.status_code == 400 for response in invalid)


def test_slice_exit(tmp_path, monkeypatch):
    """Upload through HTTP, replay all SSE events, reopen and download every result."""
    from fastapi.testclient import TestClient as Client

    captures = fake_video_capture(monkeypatch)
    store = JobStore(tmp_path / "jobs")
    pipeline = ApiPipeline(
        [
            [
                {1: track(1, "12ABC345", 0.8)},
                {1: track(1, "12ABC346", 0.95001)},
            ]
        ]
    )
    app = create_app(
        ApiHost(pipeline),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    with Client(app) as client:
        manager = app.state.job_manager
        created = client.post(
            "/api/jobs",
            files={"file": ("drive.mp4", b"source-video", "video/mp4")},
            data={"settings": json.dumps({"detection.confidence_threshold": 0.35})},
        )
        assert created.status_code == 202
        job_id = created.json()["id"]
        assert created.json()["source_filename"] == "drive.mp4"
        assert created.json()["settings"] == {"detection.confidence_threshold": 0.35}
        assert len(captures) == 1
        assert captures[0].path.endswith(".mp4")
        assert captures[0].released
        wait_until(lambda: manager.get(job_id).status == "done")

        events_response = client.get(f"/api/jobs/{job_id}/events")
        detail = client.get(f"/api/jobs/{job_id}").json()
        summary_response = client.get(f"/api/jobs/{job_id}/summary.csv")
        json_response = client.get(f"/api/jobs/{job_id}/plates.json")
        csv_response = client.get(f"/api/jobs/{job_id}/plates.csv")
        video_response = client.get(f"/api/jobs/{job_id}/video")
        range_response = client.get(
            f"/api/jobs/{job_id}/video", headers={"Range": "bytes=0-4"}
        )
        finalizing_log = next(
            event
            for event in parse_sse(events_response.text)
            if event[0] == "log" and event[2] == {"message": "Finalizing video and exports."}
        )
        resume_response = client.get(
            f"/api/jobs/{job_id}/events",
            headers={"Last-Event-ID": finalizing_log[1]},
        )

    assert events_response.status_code == 200
    events = parse_sse(events_response.text)
    ids = [int(event[1]) for event in events]
    assert ids == list(range(1, len(events) + 1))
    types = [event[0] for event in events]
    assert types[-1] == "done"
    assert "plate" in types
    assert {"processing", "finalizing"} <= {
        event[2]["phase"] for event in events if event[0] == "progress"
    }
    finalizing_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "progress" and event[2]["phase"] == "finalizing"
    )
    assert types.index("done") > finalizing_index
    assert types.index("plate") < finalizing_index
    finalizing_log_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "log" and event[2] == {"message": "Finalizing video and exports."}
    )
    assert finalizing_log_index > finalizing_index
    assert finalizing_log_index < types.index("done")
    exported_index = next(
        index
        for index, event in enumerate(events)
        if event[0] == "log" and event[2] == {"message": "Results exported."}
    )
    assert finalizing_log_index < exported_index < types.index("done")
    assert resume_response.status_code == 200
    resumed = parse_sse(resume_response.text)
    assert resumed == [
        event for event in events if int(event[1]) > int(finalizing_log[1])
    ]
    assert events[-1][2] == {"status": "done"}

    assert set(detail) == PUBLIC_JOB_KEYS
    assert detail["status"] == "done"
    assert detail["phase"] is None
    assert detail["progress"]["frame"] == 2
    assert detail["video_info"]["output"] == "annotated.mp4"
    assert detail["summary"] == [
        {
            "track_id": 1,
            "text": "12ABC346",
            "confidence": 0.95001,
            "first_frame": 0,
            "best_frame": 1,
        }
    ]

    job_dir = store.root / job_id
    for name, response in (
        ("summary.csv", summary_response),
        ("plates.json", json_response),
        ("plates.csv", csv_response),
    ):
        assert response.status_code == 200
        assert response.content == (job_dir / name).read_bytes()
    rows = list(csv.DictReader(io.StringIO(summary_response.text)))
    assert len(rows) == len(detail["summary"]) == 1
    assert rows[0]["text"] == detail["summary"][0]["text"]
    assert float(rows[0]["confidence"]) == detail["summary"][0]["confidence"]
    detailed = json.loads(json_response.content)
    assert len(detailed["frames"]) == 2
    assert detailed["frames"][1]["tracks"][0]["text"] == "12ABC346"

    assert video_response.status_code == 200
    assert video_response.content == b"video-bytes"
    assert video_response.headers["content-type"] == "video/mp4"
    assert range_response.status_code == 206
    assert range_response.content == b"video"
    assert range_response.headers["content-range"] == "bytes 0-4/11"
    assert range_response.headers["content-length"] == "5"
    assert range_response.headers["accept-ranges"] == "bytes"
    assert not (job_dir / "input.mp4").exists()


def test_jobs_lifespan(tmp_path):
    """Entering the app recovers and runs jobs; leaving it closes the worker."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    interrupted = store.create(source, {})
    interrupted.status = "running"
    interrupted.phase = "processing"
    store.save(interrupted)
    queued = store.create(source, {})
    host = ApiHost(ApiPipeline([[{1: track()}] * 2]))
    app = create_app(
        host,
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )

    with TestClient(app):
        manager = app.state.job_manager
        wait_until(lambda: manager.get(queued.id).status == "done")
        assert manager.get(interrupted.id).status == "failed"

    assert not manager._worker.is_alive()
