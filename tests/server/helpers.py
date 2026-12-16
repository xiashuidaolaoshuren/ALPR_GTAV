"""Shared helpers for server tests."""

import time


def wait_until(predicate, timeout=5):
    """Poll ``predicate`` until truthy or raise after the monotonic deadline.

    Args:
        predicate: Callable returning whether the awaited condition holds.
        timeout: Maximum seconds to wait.

    Returns:
        None when the predicate becomes truthy.

    Raises:
        AssertionError: If the condition is not reached within ``timeout``.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")
