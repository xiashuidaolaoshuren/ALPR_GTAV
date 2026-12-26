"""FastAPI application factory for the ALPR server."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Optional

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

from server.jobs.manager import JobManager
from server.loop_errors import installed_loop_handler
from server.jobs.runner import EncoderFactory, ReaderFactory
from server.jobs.store import JobStore
from server.routes import downloads, health, images, jobs, settings
from server.settings_schema import describe_settings

if TYPE_CHECKING:
    from server.models import ModelHost

WEB_DIST_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"
JOBS_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "jobs"


class SPAStaticFiles(StaticFiles):
    """Serve the built frontend and fall back to ``index.html`` for client routes.

    A missing path falls back only when it is outside ``api/`` and has no file
    suffix, so unknown API paths and missing assets still return 404.

    Example:
        Mounted at ``/`` so browser routes such as ``/jobs/abc`` resolve to the
        SPA shell while requests under ``/api`` remain handled by the API.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """Return the static response, or the app shell for a client-side route.

        Args:
            path: Requested path relative to the static mount.
            scope: ASGI scope for the incoming request.

        Returns:
            The matching static file response, or ``index.html`` when a
            non-API path without a file suffix is not found.

        Raises:
            HTTPException: Propagates non-404 resolution errors, and keeps
                unknown ``api`` paths, missing assets, and a missing
                ``index.html`` as 404 responses.

        Example:
            >>> # GET /jobs/abc -> 200 with index.html
            >>> # GET /api/nope -> 404
            >>> # GET /assets/gone.js -> 404
        """
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            posix = PurePosixPath(path.replace("\\", "/"))
            if (posix.parts and posix.parts[0] == "api") or posix.suffix:
                raise
            return await super().get_response("index.html", scope)


def create_app(
    host: Optional["ModelHost"] = None,
    *,
    device: str = "cuda",
    jobs_root: Optional[Path] = None,
    reader_factory: Optional[ReaderFactory] = None,
    encoder_factory: Optional[EncoderFactory] = None,
) -> FastAPI:
    """Create the app with an injected host or one loaded model host.

    Args:
        host: Preloaded model host, or ``None`` to load one on startup.
        device: Requested inference device when loading models.
        jobs_root: Directory for job folders; defaults to ``outputs/jobs``.
        reader_factory: Builds a video reader for a server-owned input.
        encoder_factory: Builds an annotated-video encoder.

    Returns:
        The configured FastAPI application.
    """

    root = JOBS_ROOT if jobs_root is None else Path(jobs_root)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        with installed_loop_handler(asyncio.get_running_loop()):
            async with _serve(app):
                yield

    @asynccontextmanager
    async def _serve(app: FastAPI) -> AsyncIterator[None]:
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
    app.include_router(images.router)
    if WEB_DIST_DIR.is_dir() and (WEB_DIST_DIR / "index.html").is_file():
        app.mount("/", SPAStaticFiles(directory=str(WEB_DIST_DIR), html=True), name="web")
    return app
