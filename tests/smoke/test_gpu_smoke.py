"""Real-GPU acceptance smoke test for the web UI removal gate (spec section 7).

Run with the locked environment::

    .venv/Scripts/python.exe -m pytest tests/smoke -m slow -q

Each test drives the real FastAPI app in a child process with the real detector
and OCR models over local clips. Jobs run on a temporary jobs root, so nothing
is written to ``outputs/jobs`` or ``web/public``.
"""

import base64
import csv
from dataclasses import dataclass
import io
import time
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import httpx
import numpy as np
import pytest

from scripts.build_demo_samples import verify_browser_playback
from server.jobs.manager import RESTART_MESSAGE
from tests.smoke.harness import (
    JOB_TIMEOUT,
    TERMINAL_STATUSES,
    Event,
    RunningServer,
    SmokeInputs,
    extract_frame,
    png_bytes,
    read_sse,
    submit_job,
    wait_for_job,
)

pytestmark = pytest.mark.slow

PLATES_HEADER = (
    "frame,timestamp,track_id,text,ocr_confidence,detection_confidence,"
    "x1,y1,x2,y2,age"
)


@dataclass(frozen=True)
class IsolationRun:
    """Facts gathered while running video A, one image and video B."""

    job_a: dict[str, Any]
    job_b: dict[str, Any]
    events: list[Event]
    image_row: dict[str, Any]
    image_status: int
    image_body: dict[str, Any]
    image_shape: tuple[int, ...]
    source_shape: tuple[int, ...]
    busy_status: int
    busy_body: dict[str, Any]
    jobs_root: Path


def _decode_annotated(body: dict[str, Any]) -> Optional[np.ndarray]:
    data = base64.b64decode(body["annotated_png"], validate=True)
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _post_while_busy(
    client: httpx.Client, job_id: str, shot: bytes
) -> tuple[int, dict[str, Any]]:
    """Post an image while a video job holds the inference lock."""
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] not in {"queued", "running"}:
            raise AssertionError(
                f"Job {job_id} reached {job['status']} before the busy check could run"
            )
        if job["status"] == "running" and client.get("/api/health").json()["busy"]:
            response = client.post(
                "/api/images", files={"file": ("frame.png", shot, "image/png")}
            )
            return response.status_code, response.json()
        time.sleep(0.02)
    raise AssertionError("Inference never reported busy while video B was processing")


@pytest.fixture(scope="module")
def isolation_run(
    client: httpx.Client,
    server: RunningServer,
    smoke_inputs: SmokeInputs,
) -> IsolationRun:
    """Run video A, one image at A's best frame, then video B over HTTP."""
    job_a = submit_job(client, smoke_inputs.day)
    job_a = wait_for_job(
        client,
        job_a["id"],
        lambda job: job["status"] in TERMINAL_STATUSES,
        what="a terminal status",
    )
    assert job_a["status"] == "done", job_a
    assert job_a["summary"], "Video A produced no recognized tracks"
    image_row = max(job_a["summary"], key=lambda row: row["confidence"])
    frame = extract_frame(smoke_inputs.day, image_row["best_frame"])
    shot = png_bytes(frame)
    image = client.post("/api/images", files={"file": ("frame.png", shot, "image/png")})
    assert image.status_code == 200, image.text
    image_body = image.json()
    annotated = _decode_annotated(image_body)
    assert annotated is not None, "Annotated PNG from the image endpoint did not decode"

    job_b = submit_job(client, smoke_inputs.night)
    busy_status, busy_body = _post_while_busy(client, job_b["id"], shot)
    with client.stream("GET", f"/api/jobs/{job_b['id']}/events") as stream:
        assert stream.status_code == 200, stream.read()
        events = read_sse(stream)
    job_b = wait_for_job(
        client,
        job_b["id"],
        lambda job: job["status"] in TERMINAL_STATUSES,
        what="a terminal status",
    )
    return IsolationRun(
        job_a=job_a,
        job_b=job_b,
        events=events,
        image_row=image_row,
        image_status=image.status_code,
        image_body=image_body,
        image_shape=tuple(annotated.shape),
        source_shape=tuple(frame.shape),
        busy_status=busy_status,
        busy_body=busy_body,
        jobs_root=server.jobs_root,
    )


def test_health_reports_actual_devices(client: httpx.Client) -> None:
    """Health reports the real detector and OCR devices and the FFmpeg flag."""
    health = client.get("/api/health").json()

    assert health["status"] == "ok"
    assert health["models"] == {
        "video_detector": True,
        "image_detector": True,
        "ocr": True,
    }
    devices = health["devices"]
    assert devices["detection"] == "cuda", devices
    assert devices["ocr"] in {"cuda", "cpu"}, devices
    if devices["ocr"] == "cpu":
        assert health["warnings"] == [
            "OCR fell back to CPU; detection is using CUDA."
        ]
    else:
        assert health["warnings"] == []
    assert isinstance(health["ffmpeg_available"], bool)
    assert health["busy"] is False


def test_video_image_video_keeps_tracker_isolated(isolation_run: IsolationRun) -> None:
    """A video, an image request and a second video keep tracker state apart."""
    run = isolation_run

    ids_a = [row["track_id"] for row in run.job_a["summary"]]
    assert min(ids_a) == 1, f"Video A should start at track ID 1: {ids_a}"
    assert max(ids_a) > 1, f"Video A needs track IDs past 1 to prove a reset: {ids_a}"

    assert run.image_status == 200
    plates = run.image_body["plates"]
    texts = [plate["text"] for plate in plates]
    assert plates and all(texts), f"Image endpoint recognized no plate text: {plates}"
    assert run.image_row["text"] in texts, (
        f"Frame {run.image_row['best_frame']} gave {texts} for the image endpoint; "
        f"the video best reading was {run.image_row['text']!r}"
    )
    assert run.image_shape == run.source_shape

    assert run.busy_status == 409, run.busy_body
    assert run.busy_body["code"] == "inference_busy"

    assert run.job_b["status"] == "done", run.job_b
    rows_b = run.job_b["summary"]
    assert rows_b, "Video B produced no recognized tracks"
    ids_b = [row["track_id"] for row in rows_b]
    assert min(ids_b) == 1, (
        f"Video B did not restart track IDs at 1 after the image request: {ids_b}"
    )

    event_ids = [event_id for _, event_id, _ in run.events]
    assert event_ids and event_ids == sorted(set(event_ids)), event_ids
    assert event_ids[0] == 1
    kinds = [kind for kind, _, _ in run.events]
    assert kinds[-1] == "done", kinds
    progress = [data for kind, _, data in run.events if kind == "progress"]
    total = run.job_b["video_info"]["total_frames"]
    assert progress[-1]["frame"] == progress[-1]["total"] == total
    assert any(data.get("phase") == "finalizing" for data in progress)

    latest: dict[int, dict[str, Any]] = {}
    for kind, _, data in run.events:
        if kind == "plate":
            latest[data["track_id"]] = data
    assert latest == {row["track_id"]: row for row in rows_b}


def test_exports_match_the_summary(
    client: httpx.Client, isolation_run: IsolationRun
) -> None:
    """Exports download for the finished job and agree with the summary."""
    job = isolation_run.job_b
    rows = job["summary"]

    summary = client.get(f"/api/jobs/{job['id']}/summary.csv")
    assert summary.status_code == 200
    parsed = list(csv.DictReader(io.StringIO(summary.content.decode("utf-8"))))
    assert [
        (
            int(row["track_id"]),
            row["text"],
            float(row["confidence"]),
            int(row["first_frame"]),
            int(row["best_frame"]),
        )
        for row in parsed
    ] == [
        (row["track_id"], row["text"], row["confidence"], row["first_frame"],
         row["best_frame"])
        for row in rows
    ]

    detail = client.get(f"/api/jobs/{job['id']}/plates.json")
    assert detail.status_code == 200
    payload = detail.json()
    assert set(payload) == {"statistics", "frames"}
    assert payload["frames"], "Detailed JSON export has no frame records"

    plates_csv = client.get(f"/api/jobs/{job['id']}/plates.csv")
    assert plates_csv.status_code == 200
    lines = plates_csv.content.decode("utf-8").splitlines()
    assert lines[0] == PLATES_HEADER
    assert len(lines) > 1, "Detailed CSV export has no rows"

    for job_id in (isolation_run.job_a["id"], job["id"]):
        folder = isolation_run.jobs_root / job_id
        assert not list(folder.glob("input.*")), f"Input copy kept in {folder}"


def test_annotated_video_plays_and_seeks_in_a_browser(
    client: httpx.Client, isolation_run: IsolationRun
) -> None:
    """The served annotated video supports byte ranges and plays in a browser."""
    job = isolation_run.job_b
    output = job["video_info"]["output"]
    path = isolation_run.jobs_root / job["id"] / output
    data = path.read_bytes()
    assert data, f"Annotated video is empty: {path}"

    full = client.get(f"/api/jobs/{job['id']}/video")
    assert full.status_code == 200
    assert full.content == data

    partial = client.get(
        f"/api/jobs/{job['id']}/video", headers={"Range": "bytes=0-99"}
    )
    assert partial.status_code == 206
    assert partial.content == data[:100]
    assert partial.headers["content-range"] == f"bytes 0-99/{len(data)}"

    report = verify_browser_playback(path)
    info = job["video_info"]
    expected = info["total_frames"] / info["fps"]
    assert abs(report.duration - expected) <= 0.5, (report.duration, expected)
    assert abs(report.seeked_to - report.seek_target) <= max(
        0.5, report.duration * 0.1
    )


def test_restart_recovery_after_hard_kill(
    server_factory: Callable[..., RunningServer], smoke_inputs: SmokeInputs
) -> None:
    """A hard kill marks the running job failed and restores the queued one."""
    first = server_factory()
    with httpx.Client(
        base_url=first.url, timeout=httpx.Timeout(JOB_TIMEOUT)
    ) as client:
        running = submit_job(client, smoke_inputs.long)
        queued = submit_job(client, smoke_inputs.day)
        wait_for_job(
            client,
            running["id"],
            lambda job: job["status"] == "running"
            and (job.get("progress") or {}).get("frame", 0) >= 1,
            what="running with a processed frame",
        )
        first.kill()

    second = server_factory(first.jobs_root)
    with httpx.Client(
        base_url=second.url, timeout=httpx.Timeout(JOB_TIMEOUT)
    ) as client:
        failed = wait_for_job(
            client,
            running["id"],
            lambda job: job["status"] == "failed",
            what="failed after restart",
        )
        assert failed["error"] == RESTART_MESSAGE
        failed_folder = first.jobs_root / running["id"]
        assert not list(failed_folder.glob("input.*"))
        assert not list(failed_folder.glob("annotated*"))

        finished = wait_for_job(
            client,
            queued["id"],
            lambda job: job["status"] in TERMINAL_STATUSES,
            what="a terminal status",
        )
        assert finished["status"] == "done", finished
        assert finished["summary"], "Restored queued job produced no recognized tracks"
        ids = [row["track_id"] for row in finished["summary"]]
        assert min(ids) == 1, f"Restored job did not start at track ID 1: {ids}"
        assert not list((first.jobs_root / queued["id"]).glob("input.*"))

        deleted = client.delete(f"/api/jobs/{running['id']}")
        assert deleted.status_code == 204, deleted.text
        assert not failed_folder.exists()
