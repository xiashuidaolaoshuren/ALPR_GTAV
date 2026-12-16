"""Health endpoint for the ALPR server."""

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/api/health")
def health(request: Request) -> dict:
    """Report model readiness, actual devices and inference availability."""
    host = request.app.state.model_host
    report = host.report_devices()
    return {
        "status": "ok",
        "models": {
            "video_detector": host.video_detector is not None,
            "image_detector": host.image_detector is not None,
            "ocr": host.ocr_model is not None,
        },
        "devices": report["devices"],
        "warnings": report["warnings"],
        "ffmpeg_available": host.ffmpeg_available,
        "busy": host.lock.locked(),
    }
