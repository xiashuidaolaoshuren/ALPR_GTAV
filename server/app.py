"""FastAPI application factory for the ALPR server."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from server.routes import health, settings
from server.settings_schema import describe_settings

WEB_DIST_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"


def create_app(host=None, *, device: str = "cuda") -> FastAPI:
    """Create the app with an injected host or one loaded model host."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if host is not None:
            active_host = host
        else:
            from server.models import ModelHost

            active_host = await run_in_threadpool(ModelHost.load, device)
        app.state.model_host = active_host
        app.state.settings_snapshot = describe_settings(active_host.base_config)
        yield

    app = FastAPI(lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(settings.router)
    if WEB_DIST_DIR.is_dir() and (WEB_DIST_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(WEB_DIST_DIR), html=True), name="web")
    return app
