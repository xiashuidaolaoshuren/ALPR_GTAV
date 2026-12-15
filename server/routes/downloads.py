"""Result download endpoints for completed video jobs."""

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/jobs")


def _export_response(request: Request, job_id: str, filename: str) -> FileResponse:
    """Serve one persisted export only for a completed job."""
    manager = request.app.state.job_manager
    try:
        job = manager.get(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    if job.status != "done":
        raise HTTPException(status_code=404, detail="Download not found")
    path = manager.store.root / job_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Download not found")
    media_type = "application/json" if filename.endswith(".json") else "text/csv"
    return FileResponse(path, media_type=media_type, filename=filename)


_VIDEO_TYPES = {
    "annotated.mp4": "video/mp4",
    "annotated.avi": "video/x-msvideo",
}


@router.get("/{job_id}/video")
def job_video(job_id: str, request: Request) -> FileResponse:
    """Serve the recorded annotated video inline with byte-range support."""
    manager = request.app.state.job_manager
    try:
        job = manager.get(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found") from None
    if job.status != "done" or not job.video_info:
        raise HTTPException(status_code=404, detail="Video not found")
    output = job.video_info.get("output")
    media_type = _VIDEO_TYPES.get(output)
    if media_type is None:
        raise HTTPException(status_code=404, detail="Video not found")
    path = manager.store.root / job_id / output
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path, media_type=media_type)


@router.get("/{job_id}/summary.csv")
def summary_csv(job_id: str, request: Request) -> FileResponse:
    """Download the recognized-track summary CSV."""
    return _export_response(request, job_id, "summary.csv")


@router.get("/{job_id}/plates.json")
def plates_json(job_id: str, request: Request) -> FileResponse:
    """Download the detailed per-frame JSON export."""
    return _export_response(request, job_id, "plates.json")


@router.get("/{job_id}/plates.csv")
def plates_csv(job_id: str, request: Request) -> FileResponse:
    """Download the detailed per-frame CSV export."""
    return _export_response(request, job_id, "plates.csv")
