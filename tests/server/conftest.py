"""Shared test fixtures for server tests."""

import pytest
from sse_starlette.sse import AppStatus


@pytest.fixture(autouse=True)
def reset_sse_exit_event():
    """Clear sse-starlette's loop-bound exit event between TestClient contexts."""
    AppStatus.should_exit_event = None
    yield
    AppStatus.should_exit_event = None
