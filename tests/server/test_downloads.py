"""Download endpoint tests."""

import csv
import io

from fastapi.testclient import TestClient

from server.app import create_app
from server.jobs.store import JobStore
from server.results import BestReadings
from tests.server.test_jobs_api import ApiEncoder, ApiHost, ApiPipeline, ApiReader, track


def make_app(tmp_path, store):
    return create_app(
        ApiHost(ApiPipeline()),
        jobs_root=store.root,
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )


def test_job_exports(tmp_path):
    """Completed exports are served byte-for-byte as attachments matching the summary table."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    job = store.create(source, {}, source_filename="clip.mp4")
    job.status = "done"
    job.video_info = {"fps": 10, "width": 6, "height": 4, "total_frames": 2, "output": None}
    store.save(job)
    readings = BestReadings()
    readings.observe(0, {2: track(2, "12ABC345", 0.91234), 3: track(3, "99XYZ999", 0.8)})
    job_dir = store.root / job.id
    (job_dir / "summary.json").write_text(readings.to_json() + "\n", encoding="utf-8")
    (job_dir / "summary.csv").write_text(readings.to_csv(), encoding="utf-8")
    (job_dir / "plates.json").write_text('{"detailed": true}\n', encoding="utf-8")
    (job_dir / "plates.csv").write_text("frame,id,text\n0,2,12ABC345\n", encoding="utf-8")

    empty = store.create(source, {})
    empty.status = "done"
    store.save(empty)
    (store.root / empty.id / "summary.json").write_text("[]\n", encoding="utf-8")
    (store.root / empty.id / "summary.csv").write_text(BestReadings().to_csv(), encoding="utf-8")

    app = make_app(tmp_path, store)
    with TestClient(app) as client:
        detail = client.get(f"/api/jobs/{job.id}").json()
        responses = {
            name: client.get(f"/api/jobs/{job.id}/{name}")
            for name in ("summary.csv", "plates.json", "plates.csv")
        }
        empty_detail = client.get(f"/api/jobs/{empty.id}").json()
        empty_csv = client.get(f"/api/jobs/{empty.id}/summary.csv")
        missing = client.get(f"/api/jobs/{empty.id}/plates.json")

    assert empty_detail["summary"] == []
    assert empty_csv.status_code == 200
    assert empty_csv.content == (store.root / empty.id / "summary.csv").read_bytes()
    assert list(csv.DictReader(io.StringIO(empty_csv.text))) == []
    for name, response in responses.items():
        assert response.status_code == 200
        assert response.content == (job_dir / name).read_bytes()
        assert response.headers["content-disposition"].startswith("attachment")
        assert name in response.headers["content-disposition"]
        expected_type = "application/json" if name.endswith(".json") else "text/csv"
        assert response.headers["content-type"].startswith(expected_type)
    assert missing.status_code == 404

    rows = list(csv.DictReader(io.StringIO(responses["summary.csv"].text)))
    assert len(rows) == len(detail["summary"])
    for row, winner in zip(rows, detail["summary"]):
        assert int(row["track_id"]) == winner["track_id"]
        assert row["text"] == winner["text"]
        assert float(row["confidence"]) == winner["confidence"]
        assert int(row["first_frame"]) == winner["first_frame"]
        assert int(row["best_frame"]) == winner["best_frame"]


def test_job_video(tmp_path):
    """Only the recorded MP4 or AVI output is served, inline, with byte ranges."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")

    def completed(output, files):
        job = store.create(source, {})
        job.status = "done"
        job.video_info = {
            "fps": 10,
            "width": 6,
            "height": 4,
            "total_frames": 2,
            "output": output,
        }
        store.save(job)
        for name, content in files.items():
            (store.root / job.id / name).write_bytes(content)
        return job

    mp4 = completed("annotated.mp4", {"annotated.mp4": b"0123456789"})
    avi = completed("annotated.avi", {"annotated.avi": b"RIFFdata"})
    absent = completed("annotated.mp4", {})
    no_video = completed(None, {"annotated.mp4": b"hidden"})
    unexpected = completed("other.mp4", {"other.mp4": b"hidden"})
    orphan = completed("annotated.avi", {"annotated.mp4": b"wrong"})
    cancelled = store.create(source, {})
    cancelled.status = "cancelled"
    store.save(cancelled)
    (store.root / cancelled.id / "annotated.mp4").write_bytes(b"partial")

    app = make_app(tmp_path, store)
    with TestClient(app) as client:
        full = client.get(f"/api/jobs/{mp4.id}/video")
        partial = client.get(f"/api/jobs/{mp4.id}/video", headers={"Range": "bytes=2-5"})
        tail = client.get(f"/api/jobs/{mp4.id}/video", headers={"Range": "bytes=-3"})
        unsatisfiable = client.get(
            f"/api/jobs/{mp4.id}/video", headers={"Range": "bytes=50-"}
        )
        malformed = client.get(f"/api/jobs/{mp4.id}/video", headers={"Range": "bytes=oops"})
        avi_response = client.get(f"/api/jobs/{avi.id}/video")
        hidden = [
            client.get(f"/api/jobs/{job.id}/video")
            for job in (absent, no_video, unexpected, orphan, cancelled)
        ]
        missing = client.get("/api/jobs/not-a-uuid/video")

    assert full.status_code == 200
    assert full.content == b"0123456789"
    assert full.headers["content-type"] == "video/mp4"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-length"] == "10"
    assert "attachment" not in full.headers.get("content-disposition", "")

    assert partial.status_code == 206
    assert partial.content == b"2345"
    assert partial.headers["content-range"] == "bytes 2-5/10"
    assert partial.headers["content-length"] == "4"
    assert partial.headers["accept-ranges"] == "bytes"
    assert tail.status_code == 206
    assert tail.content == b"789"
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == "*/10"
    assert malformed.status_code == 400

    assert avi_response.status_code == 200
    assert avi_response.content == b"RIFFdata"
    assert avi_response.headers["content-type"] == "video/x-msvideo"
    assert avi_response.headers["accept-ranges"] == "bytes"
    assert all(response.status_code == 404 for response in hidden)
    assert missing.status_code == 404


def test_job_exports_hidden(tmp_path):
    """Unfinished, failed, cancelled and missing jobs expose no downloads."""
    store = JobStore(tmp_path / "jobs")
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    jobs = {}
    for status in ("failed", "cancelled"):
        job = store.create(source, {})
        job.status = status
        job.error = "boom" if status == "failed" else None
        store.save(job)
        for name in ("summary.csv", "plates.json", "plates.csv"):
            (store.root / job.id / name).write_text("partial", encoding="utf-8")
        jobs[status] = job

    app = make_app(tmp_path, store)
    with TestClient(app) as client:
        for job in jobs.values():
            for name in ("summary.csv", "plates.json", "plates.csv"):
                assert client.get(f"/api/jobs/{job.id}/{name}").status_code == 404
        for name in ("summary.csv", "plates.json", "plates.csv"):
            assert client.get(f"/api/jobs/not-a-uuid/{name}").status_code == 404
