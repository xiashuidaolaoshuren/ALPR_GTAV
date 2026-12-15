"""Job REST endpoints for the ALPR server."""

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from sse_starlette.sse import EventSourceResponse

from server.jobs.store import ALLOWED_SUFFIXES, JobConflict
from server.settings_schema import apply_settings

router = APIRouter(prefix="/api/jobs")

MAX_UPLOAD_BYTES = 500_000_000
_UPLOAD_CHUNK = 1024 * 1024


def display_filename(filename: str | None) -> str:
    """Return a display-only filename stripped of both path separator styles."""
    cleaned = (filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    return cleaned or "upload"


def video_openable(path: Path) -> bool:
    """Return whether OpenCV can open the staged video file."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        return capture.isOpened()
    finally:
        capture.release()


def parse_last_event_id(raw: str | None) -> int:
    """Parse an SSE resume cursor; absent means zero, malformed means 400."""
    if raw is None:
        return 0
    if not raw or not raw.isascii() or not raw.isdigit():
        raise HTTPException(status_code=400, detail="Invalid Last-Event-ID")
    try:
        return int(raw)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Last-Event-ID") from None


def parse_settings(raw: str | None) -> dict:
    """Decode and validate an optional JSON-object settings form field."""
    if raw is None or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid settings JSON: {exc.msg}"
        ) from None
    if not isinstance(value, dict):
        raise HTTPException(status_code=422, detail="Settings must be a JSON object")
    return value


_PUBLIC_FIELDS = (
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
)


def public_job(job) -> dict:
    """Return the public JSON shape for one job."""
    return {name: getattr(job, name) for name in _PUBLIC_FIELDS}


@router.get("")
def list_jobs(request: Request) -> list[dict]:
    """Return job history newest submission first without loading summaries."""
    return [public_job(job) for job in request.app.state.job_manager.list()]


@router.post("", status_code=202)
def submit_job(
    request: Request,
    file: UploadFile = File(...),
    settings: str | None = Form(None),
) -> dict:
    """Stage one multipart video input and queue it for processing."""
    display = display_filename(file.filename)
    suffix = Path(display).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Unsupported video format")
    overrides = parse_settings(settings)
    manager = request.app.state.job_manager
    try:
        apply_settings(manager.host.base_config, overrides)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    staging = manager.store.root / f".upload-{uuid.uuid4().hex}{suffix}"
    try:
        size = 0
        with staging.open("wb") as target:
            while chunk := file.file.read(_UPLOAD_CHUNK):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds 500 MB limit")
                target.write(chunk)
        if not video_openable(staging):
            raise HTTPException(status_code=422, detail="Video cannot be opened")
        job = manager.submit(staging, overrides, source_filename=display)
    finally:
        staging.unlink(missing_ok=True)
    return public_job(job)


@router.get("/{job_id}")
def get_job(job_id: str, request: Request) -> dict:
    """Return one job, including its persisted summary when completed."""
    try:
        job = request.app.state.job_manager.get(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    return public_job(job)


@router.get("/{job_id}/events")
def job_events(job_id: str, request: Request) -> EventSourceResponse:
    """Stream a job's events, replaying stored events before following new ones."""
    try:
        log = request.app.state.job_manager.events(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    after_id = parse_last_event_id(request.headers.get("last-event-id"))
    return EventSourceResponse(log.stream(after_id))


@router.delete("/{job_id}", status_code=204)
def delete_job(job_id: str, request: Request) -> Response:
    """Delete a terminal job folder."""
    try:
        request.app.state.job_manager.delete(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return Response(status_code=204)


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> dict:
    """Request cancellation of a queued or processing job."""
    try:
        job = request.app.state.job_manager.cancel(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    except JobConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return public_job(job)
