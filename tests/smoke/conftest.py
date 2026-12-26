"""Fixtures for the real-GPU acceptance smoke tests.

The tests in this folder start a real server process, load the real models and
read local clips and weights. They run only when the ``slow`` marker is
selected explicitly::

    .venv/Scripts/python.exe -m pytest tests/smoke -m slow -q

A plain run skips them with an explanation instead of starting a model load.
"""

from collections.abc import Callable, Iterator
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Optional

import httpx
import pytest

from tests.smoke.harness import (
    JOB_TIMEOUT,
    RunningServer,
    SmokeInputs,
    wait_for_health,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DAY_CLIP = REPO_ROOT / "outputs" / "test_videos" / "day-clear_test_video_1.mp4"
DEFAULT_NIGHT_CLIP = (
    REPO_ROOT / "outputs" / "demo_review" / "night_rain_del-perro_02_42-48.mp4"
)
DEFAULT_LONG_CLIP = REPO_ROOT / "outputs" / "test_videos" / "night-rain_test_video_1.mp4"

_SERVER_LAUNCH = (
    "import sys\n"
    "import uvicorn\n"
    "from server.app import create_app\n"
    "app = create_app(device=sys.argv[1], jobs_root=sys.argv[2])\n"
    "uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[3]), log_level='info')\n"
)


def pytest_configure(config: pytest.Config) -> None:
    """Register the slow marker for the smoke tests in this folder."""
    config.addinivalue_line(
        "markers",
        "slow: real-GPU acceptance smoke test; needs weights, local clips and a browser",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Skip these tests unless they are selected explicitly with ``-m slow``."""
    if "slow" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="slow GPU smoke test; select it with -m slow")
    for item in items:
        if item.get_closest_marker("slow"):
            item.add_marker(skip)


def _free_port() -> int:
    """Return a free loopback TCP port for one server process."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def smoke_inputs() -> SmokeInputs:
    """Resolve the smoke clips and device, failing when a clip is missing."""
    inputs = SmokeInputs(
        day=Path(os.environ.get("ALPR_SMOKE_DAY", DEFAULT_DAY_CLIP)),
        night=Path(os.environ.get("ALPR_SMOKE_NIGHT", DEFAULT_NIGHT_CLIP)),
        long=Path(os.environ.get("ALPR_SMOKE_LONG", DEFAULT_LONG_CLIP)),
        device=os.environ.get("ALPR_SMOKE_DEVICE", "cuda"),
    )
    missing = [
        f"{path} (set ALPR_SMOKE_DAY, ALPR_SMOKE_NIGHT or ALPR_SMOKE_LONG, or restore it)"
        for path in (inputs.day, inputs.night, inputs.long)
        if not path.is_file()
    ]
    if missing:
        pytest.fail("Smoke input clips are missing: " + "; ".join(missing), pytrace=False)
    return inputs


@pytest.fixture(scope="session")
def server_factory(
    tmp_path_factory: pytest.TempPathFactory, smoke_inputs: SmokeInputs
) -> Iterator[Callable[..., RunningServer]]:
    """Return a factory that starts real servers and stops them at teardown."""

    started: list[RunningServer] = []

    def start(
        jobs_root: Optional[Path] = None, *, device: Optional[str] = None
    ) -> RunningServer:
        root = tmp_path_factory.mktemp("jobs") if jobs_root is None else Path(jobs_root)
        root.mkdir(parents=True, exist_ok=True)
        port = _free_port()
        log_path = root.parent / f"server-{port}.log"
        with log_path.open("w", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _SERVER_LAUNCH,
                    device or smoke_inputs.device,
                    str(root),
                    str(port),
                ],
                cwd=str(REPO_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        server = RunningServer(
            process=process,
            url=f"http://127.0.0.1:{port}",
            jobs_root=root,
            log_path=log_path,
        )
        started.append(server)
        wait_for_health(server)
        return server

    yield start
    for server in started:
        server.stop()


@pytest.fixture(scope="session")
def server(server_factory: Callable[..., RunningServer]) -> RunningServer:
    """One server instance shared by the health, isolation and playback tests."""
    return server_factory()


@pytest.fixture(scope="session")
def client(server: RunningServer) -> Iterator[httpx.Client]:
    """HTTP client bound to the shared smoke server."""
    with httpx.Client(base_url=server.url, timeout=httpx.Timeout(JOB_TIMEOUT)) as http:
        yield http
