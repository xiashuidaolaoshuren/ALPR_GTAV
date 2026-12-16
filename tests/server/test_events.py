"""Tests for the per-job event log."""

import asyncio
import json
import threading

import pytest

from server.events import EventLog


def test_append_records(tmp_path):
    """Sequential appends return increasing ids and matching physical lines."""
    log = EventLog(tmp_path)

    first = log.append("log", {"message": "车牌\nnext"})
    second = log.append("progress", {"frame": 1, "total": 2, "fps": 12.5, "phase": "processing"})

    lines = (tmp_path / "events.ndjson").read_text(encoding="utf-8").splitlines()
    assert (first, second) == (1, 2)
    assert [json.loads(line) for line in lines] == [
        {"id": 1, "type": "log", "data": {"message": "车牌\nnext"}},
        {
            "id": 2,
            "type": "progress",
            "data": {"frame": 1, "total": 2, "fps": 12.5, "phase": "processing"},
        },
    ]


def test_resume_ids(tmp_path):
    """Reopening a nonterminal log continues after its highest stored id."""
    EventLog(tmp_path).append("progress", {"frame": 1, "total": 2, "fps": 1, "phase": "processing"})

    resumed = EventLog(tmp_path).append("log", {"message": "continued"})

    assert resumed == 2


def test_replay_after(tmp_path):
    """Replay returns stored records strictly after the cursor, in order."""
    log = EventLog(tmp_path)
    first = {
        "id": 1,
        "type": "progress",
        "data": {"frame": 1, "total": 2, "fps": 1, "phase": "processing"},
    }
    second = {"id": 2, "type": "log", "data": {"message": "later"}}
    log.append(first["type"], first["data"])
    log.append(second["type"], second["data"])

    assert EventLog(tmp_path / "empty").replay() == []
    assert log.replay(0) == [first, second]
    assert log.replay(1) == [second]
    assert log.replay(2) == []
    assert log.replay(9) == []


def test_sealed_log(tmp_path):
    """A done or error event rejects every later write, including after reopen."""
    done_dir = tmp_path / "done"
    done_dir.mkdir()
    done = EventLog(done_dir)
    done.append("done", {"status": "done"})
    with pytest.raises(RuntimeError):
        done.append("log", {"message": "too late"})
    with pytest.raises(RuntimeError):
        EventLog(done_dir).append("log", {"message": "still sealed"})

    failed_dir = tmp_path / "failed"
    failed_dir.mkdir()
    failed = EventLog(failed_dir)
    failed.append("error", {"status": "failed", "message": "pipeline"})
    with pytest.raises(RuntimeError):
        failed.append("progress", {"frame": 2, "total": 2, "fps": 1, "phase": "processing"})
    with pytest.raises(RuntimeError):
        EventLog(failed_dir).append("log", {"message": "still sealed"})


def _collect(stream):
    async def collect():
        return [event async for event in stream]

    return asyncio.run(asyncio.wait_for(collect(), timeout=2))


def test_finished_stream(tmp_path):
    """A finished stream emits each later event once, then ends."""
    log = EventLog(tmp_path)
    log.append("progress", {"frame": 1, "total": 1, "fps": 8, "phase": "finalizing"})
    log.append("error", {"status": "failed", "message": "pipeline"})

    events = _collect(log.stream(0))
    again = _collect(log.stream(2))

    assert [(event.event, event.id, json.loads(event.data)) for event in events] == [
        ("progress", "1", {"frame": 1, "total": 1, "fps": 8, "phase": "finalizing"}),
        ("error", "2", {"status": "failed", "message": "pipeline"}),
    ]
    assert [event.encode() for event in events] == [
        b"id: 1\r\nevent: progress\r\ndata: "
        b'{"frame": 1, "total": 1, "fps": 8, "phase": "finalizing"}\r\n\r\n',
        b'id: 2\r\nevent: error\r\ndata: {"status": "failed", "message": "pipeline"}\r\n\r\n',
    ]
    assert again == []


def test_live_follow(tmp_path):
    """An open stream follows worker appends until its terminal event."""
    log = EventLog(tmp_path)
    progress = {"frame": 1, "total": 4, "fps": 2, "phase": "processing"}
    started = {"message": "started"}
    during = {"message": "during"}
    done = {"status": "done"}
    log.append("progress", progress)
    log.append("log", started)

    async def follow():
        stream = log.stream(0)
        first = await anext(stream)
        writer = threading.Thread(target=lambda: log.append("log", during))
        writer.start()
        writer.join()
        second = await anext(stream)
        third = await anext(stream)
        finisher = threading.Thread(target=lambda: log.append("done", done))
        finisher.start()
        fourth = await anext(stream)
        finisher.join()
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        return first, second, third, fourth

    events = asyncio.run(asyncio.wait_for(follow(), timeout=2))
    assert [(event.event, event.id, json.loads(event.data)) for event in events] == [
        ("progress", "1", progress),
        ("log", "2", started),
        ("log", "3", during),
        ("done", "4", done),
    ]


def test_cancelled_log(tmp_path):
    """Cancellation keeps progress only and assigns the terminal a new id."""
    log = EventLog(tmp_path)
    early = {"frame": 1, "total": 10, "fps": 3, "phase": "processing"}
    plate = {
        "track_id": 7,
        "text": "12ABC345",
        "confidence": 0.8123,
        "first_frame": 2,
        "best_frame": 4,
    }
    later = {"frame": 4, "total": 10, "fps": 9, "phase": "processing"}
    log.append("progress", early)
    log.append("plate", plate)
    log.append("progress", later)
    log.append("log", {"message": "recognized 12ABC345"})

    cancelled_id = log.append("done", {"status": "cancelled"})

    raw = (tmp_path / "events.ndjson").read_text(encoding="utf-8")
    records = [json.loads(line) for line in raw.splitlines() if line]
    terminal = {"id": 5, "type": "done", "data": {"status": "cancelled"}}
    assert "12ABC345" not in raw
    assert cancelled_id == 5
    assert records == [
        {"id": 1, "type": "progress", "data": early},
        {"id": 3, "type": "progress", "data": later},
        terminal,
    ]
    assert not (tmp_path / "events.ndjson.tmp").exists()
    assert EventLog(tmp_path).replay(2) == [
        {"id": 3, "type": "progress", "data": later},
        terminal,
    ]
    with pytest.raises(RuntimeError):
        log.append("plate", plate)

    queued = tmp_path / "queued"
    queued.mkdir()
    queued_id = EventLog(queued).append("done", {"status": "cancelled"})
    queued_text = (queued / "events.ndjson").read_text(encoding="utf-8")
    assert queued_id == 1
    assert json.loads(queued_text) == {"id": 1, "type": "done", "data": {"status": "cancelled"}}


def test_cancel_during_replay(tmp_path):
    """A reader suspended mid-replay does not emit readings removed by cancellation."""
    log = EventLog(tmp_path)
    progress = {"frame": 1, "total": 3, "fps": 5, "phase": "processing"}
    plate = {
        "track_id": 1,
        "text": "99XYZ999",
        "confidence": 0.9,
        "first_frame": 1,
        "best_frame": 1,
    }
    log.append("progress", progress)
    log.append("plate", plate)
    log.append("log", {"message": "secret"})

    async def follow():
        stream = log.stream(0)
        first = await anext(stream)
        cancelled_id = log.append("done", {"status": "cancelled"})
        rest = [event async for event in stream]
        return first, cancelled_id, rest

    first, cancelled_id, rest = asyncio.run(asyncio.wait_for(follow(), timeout=2))
    raw = (tmp_path / "events.ndjson").read_text(encoding="utf-8")
    delivered = [(event.event, event.id, json.loads(event.data)) for event in rest]
    assert (first.event, first.id, json.loads(first.data)) == ("progress", "1", progress)
    assert delivered == [("done", "4", {"status": "cancelled"})]
    assert cancelled_id == 4
    assert "99XYZ999" not in raw
    assert "secret" not in raw
    assert EventLog(tmp_path).replay(0) == [
        {"id": 1, "type": "progress", "data": progress},
        {"id": 4, "type": "done", "data": {"status": "cancelled"}},
    ]


def test_cancel_caught_up(tmp_path):
    """A reader caught up on a long plate still receives the later cancellation."""
    log = EventLog(tmp_path)
    progress = {"frame": 1, "total": 2, "fps": 4, "phase": "processing"}
    plate = {
        "track_id": 4,
        "text": "12ABC345" + ("X" * 400),
        "confidence": 0.91,
        "first_frame": 1,
        "best_frame": 1,
    }
    log.append("progress", progress)
    log.append("plate", plate)

    async def follow():
        stream = log.stream(0)
        first = await anext(stream)
        second = await anext(stream)
        cancelled_id = log.append("done", {"status": "cancelled"})
        third = await anext(stream)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
        return first, second, cancelled_id, third

    first, second, cancelled_id, third = asyncio.run(asyncio.wait_for(follow(), timeout=2))
    assert (first.event, first.id) == ("progress", "1")
    assert (second.event, second.id) == ("plate", "2")
    assert cancelled_id == 3
    assert (third.event, third.id, json.loads(third.data)) == (
        "done",
        "3",
        {"status": "cancelled"},
    )


def test_commit_cancellation_withholds_terminal(tmp_path):
    """A waiting subscriber gets the cancellation only after commit returns."""
    log = EventLog(tmp_path)
    progress = {"frame": 1, "total": 3, "fps": 5, "phase": "processing"}
    plate = {
        "track_id": 1,
        "text": "99XYZ999",
        "confidence": 0.9,
        "first_frame": 1,
        "best_frame": 1,
    }
    log.append("progress", progress)
    log.append("plate", plate)
    callback_started = threading.Event()
    release_callback = threading.Event()
    failures = []

    def commit():
        callback_started.set()
        assert release_callback.wait(timeout=5)

    def run_commit():
        try:
            log.commit_cancellation({"status": "cancelled"}, commit=commit)
        except Exception as exc:  # pragma: no cover - surfaced below
            failures.append(exc)

    async def follow():
        stream = log.stream(0)
        first = await anext(stream)
        second = await anext(stream)
        worker = threading.Thread(target=run_commit)
        worker.start()
        try:
            started = await asyncio.to_thread(callback_started.wait, 2)
            assert started
            tail = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0.05)
            assert not tail.done(), "cancellation was visible before commit returned"
            release_callback.set()
            third = await asyncio.wait_for(tail, timeout=2)
            remaining = [event async for event in stream]
        finally:
            release_callback.set()
        worker.join(timeout=5)
        return first, second, third, remaining

    first, second, third, remaining = asyncio.run(asyncio.wait_for(follow(), timeout=3))
    assert (first.event, first.id) == ("progress", "1")
    assert (second.event, second.id) == ("plate", "2")
    assert (third.event, third.id, json.loads(third.data)) == (
        "done",
        "3",
        {"status": "cancelled"},
    )
    assert remaining == []
    assert failures == []
    assert log.replay(0) == [
        {"id": 1, "type": "progress", "data": progress},
        {"id": 3, "type": "done", "data": {"status": "cancelled"}},
    ]


def test_commit_cancellation_rolls_back_on_commit_failure(tmp_path):
    """A failed commit restores the log instead of publishing a cancellation."""
    log = EventLog(tmp_path)
    progress = {"frame": 1, "total": 2, "fps": 5, "phase": "processing"}
    plate = {
        "track_id": 1,
        "text": "99XYZ999",
        "confidence": 0.9,
        "first_frame": 1,
        "best_frame": 1,
    }
    log.append("progress", progress)
    log.append("plate", plate)

    with pytest.raises(OSError, match="disk full"):
        log.commit_cancellation(
            {"status": "cancelled"},
            commit=lambda: (_ for _ in ()).throw(OSError("disk full")),
        )

    assert log.replay(0) == [
        {"id": 1, "type": "progress", "data": progress},
        {"id": 2, "type": "plate", "data": plate},
    ]
    assert "99XYZ999" in (tmp_path / "events.ndjson").read_text(encoding="utf-8")
    assert log.append("done", {"status": "done"}) == 3
