"""FastAPI application factory for the ALPR server."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from server.jobs.manager import JobManager
from server.jobs.store import JobStore
from server.routes import downloads, health, jobs, settings
from server.settings_schema import describe_settings

WEB_DIST_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"
JOBS_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "jobs"


def create_app(
    host=None,
    *,
    device: str = "cuda",
    jobs_root: Path | None = None,
    reader_factory=None,
    encoder_factory=None,
) -> FastAPI:
    """Create the app with an injected host or one loaded model host."""

    root = JOBS_ROOT if jobs_root is None else Path(jobs_root)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if host is not None:
            active_host = host
        else:
            from server.models import ModelHost

            active_host = await run_in_threadpool(ModelHost.load, device)
        app.state.model_host = active_host
        app.state.settings_snapshot = describe_settings(active_host.base_config)
        manager = JobManager(
            active_host,
            JobStore(root),
            reader_factory=reader_factory,
            encoder_factory=encoder_factory,
        )
        await run_in_threadpool(manager.start)
        app.state.job_manager = manager
        try:
            yield
        finally:
            await run_in_threadpool(manager.close)

    app = FastAPI(lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(settings.router)
    app.include_router(jobs.router)
    app.include_router(downloads.router)
    if WEB_DIST_DIR.is_dir() and (WEB_DIST_DIR / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(WEB_DIST_DIR), html=True), name="web")
    return app
