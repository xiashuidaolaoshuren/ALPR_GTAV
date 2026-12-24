"""Tests for the event-loop handler that hides client-reset noise on Windows."""

import asyncio

from server.loop_errors import handle_loop_exception


class _ProactorCallback:
    """Stand-in for an asyncio Handle whose callback is a proactor connection close."""

    def __repr__(self) -> str:
        return "<Handle _ProactorBasePipeTransport._call_connection_lost(None)>"


class _OtherCallback:
    def __repr__(self) -> str:
        return "<Handle _SelectorSocketTransport._read_ready()>"


def _context(handle: object, exc: BaseException) -> dict:
    return {
        "message": "Exception in callback",
        "exception": exc,
        "handle": handle,
    }


def _forwarded_to_default(loop: asyncio.AbstractEventLoop, context: dict) -> list[dict]:
    seen: list[dict] = []
    loop.default_exception_handler = seen.append  # type: ignore[method-assign]
    handle_loop_exception(loop, context)
    return seen


def test_proactor_connection_reset_is_hidden() -> None:
    loop = asyncio.new_event_loop()
    try:
        ctx = _context(
            _ProactorCallback(),
            ConnectionResetError(10054, "An existing connection was forcibly closed"),
        )
        assert _forwarded_to_default(loop, ctx) == []
    finally:
        loop.close()


def test_other_reset_errors_still_reach_the_default_handler() -> None:
    loop = asyncio.new_event_loop()
    try:
        ctx = _context(_OtherCallback(), ConnectionResetError(10054, "reset"))
        assert _forwarded_to_default(loop, ctx) == [ctx]
    finally:
        loop.close()


def test_other_errors_from_proactor_close_still_reach_the_default_handler() -> None:
    loop = asyncio.new_event_loop()
    try:
        ctx = _context(_ProactorCallback(), RuntimeError("unexpected"))
        assert _forwarded_to_default(loop, ctx) == [ctx]
    finally:
        loop.close()


def test_installed_handler_is_active_only_inside_the_block() -> None:
    from server.loop_errors import installed_loop_handler

    async def run() -> None:
        loop = asyncio.get_running_loop()
        previous = loop.get_exception_handler()
        with installed_loop_handler(loop):
            assert loop.get_exception_handler() is handle_loop_exception
        assert loop.get_exception_handler() is previous

    asyncio.run(run())
