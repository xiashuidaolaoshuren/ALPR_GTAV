"""Settings catalog endpoint for the ALPR server."""

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/api/settings")
def settings(request: Request) -> dict:
    """Return the settings snapshot captured at server startup."""
    return request.app.state.settings_snapshot
