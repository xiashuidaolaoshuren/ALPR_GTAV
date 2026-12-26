"""Event-loop exception handling for the ALPR server.

On Windows, uvicorn runs on asyncio's proactor loop. When a browser drops a video
connection mid-transfer (for example while seeking), the proactor calls
``shutdown()`` on a socket the client already reset and CPython logs a
``ConnectionResetError`` traceback each time. The request itself succeeds, so the
traceback is noise. This module hides only that case and leaves every other loop
error to the default handler.
"""

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

_PROACTOR_CLOSE = "ProactorBasePipeTransport._call_connection_lost"


def is_client_reset_noise(context: dict[str, Any]) -> bool:
    """Return whether a loop error is a proactor close after a client reset.

    Args:
        context: The context dict passed to an event-loop exception handler.

    Returns:
        True only for a ``ConnectionResetError`` raised while a proactor pipe
        transport closes its connection.
    """
    exc = context.get("exception")
    if not isinstance(exc, ConnectionResetError):
        return False
    return _PROACTOR_CLOSE in repr(context.get("handle"))


def handle_loop_exception(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """Log client-reset noise at debug level; pass everything else to the default handler.

    Args:
        loop: The event loop that reported the error.
        context: The context dict passed to the exception handler.
    """
    if is_client_reset_noise(context):
        logger.debug("Client closed a connection before the transfer finished")
        return
    loop.default_exception_handler(context)


@contextmanager
def installed_loop_handler(loop: asyncio.AbstractEventLoop) -> Iterator[None]:
    """Install ``handle_loop_exception`` on a loop for the duration of the block.

    Args:
        loop: The running event loop to configure.

    Yields:
        None. The previous handler is restored when the block exits.
    """
    previous = loop.get_exception_handler()
    loop.set_exception_handler(handle_loop_exception)
    try:
        yield
    finally:
        loop.set_exception_handler(previous)
