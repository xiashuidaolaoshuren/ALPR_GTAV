"""Per-job event log persisted as newline-delimited JSON."""

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Callable, Optional

from sse_starlette.sse import ServerSentEvent
from starlette.concurrency import run_in_threadpool


class EventLog:
    """Persists ordered job events as newline-delimited JSON."""

    def __init__(self, job_dir: Path) -> None:
        """Create a log for an existing job directory.

        Args:
            job_dir: Directory that will contain ``events.ndjson``.
        """
        self.path = Path(job_dir) / "events.ndjson"
        self._lock = threading.Lock()
        self._generation = 0
        self._next_id, self._sealed = self._stored_state()

    def _stored_state(self) -> tuple[int, bool]:
        """Return the next id and whether a terminal event is already stored."""
        if not self.path.is_file():
            return 1, False
        next_id = 1
        sealed = False
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            record = json.loads(line)
            next_id = record["id"] + 1
            sealed = record["type"] in {"done", "error"}
        return next_id, sealed

    def append(self, event_type: str, data: dict) -> int:
        """Append one event and return its id.

        Args:
            event_type: One of the job event types.
            data: JSON-serializable event payload.

        Returns:
            The new event id.

        Raises:
            RuntimeError: If the log is already sealed by a terminal event.
        """
        with self._lock:
            if self._sealed:
                raise RuntimeError("Event log is sealed")
            if event_type == "done" and data.get("status") == "cancelled":
                return self._replace_with_terminal("done", data)
            event_id = self._next_id
            record = {"id": event_id, "type": event_type, "data": data}
            self._sealed = event_type in {"done", "error"}
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
            self._next_id += 1
            return event_id

    def _replace_with_terminal(self, event_type: str, data: dict) -> int:
        """Keep progress events and one newer terminal of ``event_type``.

        The caller must hold the log lock. Removed ids are not reused.
        """
        progress: list[dict] = []
        max_id = 0
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                record = json.loads(line)
                max_id = max(max_id, record["id"])
                if record["type"] == "progress":
                    progress.append(record)
        terminal_id = max_id + 1
        progress.append({"id": terminal_id, "type": event_type, "data": data})
        temporary = self.path.with_name(self.path.name + ".tmp")
        replaced = False
        try:
            lines = [json.dumps(record, ensure_ascii=False) + "\n" for record in progress]
            temporary.write_text("".join(lines), encoding="utf-8")
            temporary.replace(self.path)
            replaced = True
        finally:
            if not replaced:
                temporary.unlink(missing_ok=True)
        self._next_id = terminal_id + 1
        self._sealed = True
        self._generation += 1
        return terminal_id

    def rewrite_terminal(self, event_type: str, data: dict) -> int:
        """Replace a sealed terminal while retaining progress records.

        Used to reconcile a cancellation commit interrupted before metadata
        changed. Removed ids are not reused.

        Args:
            event_type: Replacement terminal type, such as ``error``.
            data: Replacement terminal payload.

        Returns:
            The new terminal event id.

        Raises:
            RuntimeError: If the log is not currently sealed.
        """
        with self._lock:
            if not self._sealed:
                raise RuntimeError("Event log is not sealed")
            return self._replace_with_terminal(event_type, data)

    def commit_cancellation(
        self, data: dict, commit: Optional[Callable[[], Any]] = None
    ) -> int:
        """Replace plate events with a cancellation terminal and run commit atomically.

        Readers stay behind the log lock until ``commit`` returns, so the
        rewritten log and the caller's persisted state become visible together.
        If ``commit`` raises, the previous log content is restored and the error
        propagates.

        Args:
            data: Cancellation payload, normally ``{"status": "cancelled"}``.
            commit: Optional callback run while readers are held.

        Returns:
            The terminal event id.

        Raises:
            RuntimeError: If the log is already sealed.
        """
        with self._lock:
            if self._sealed:
                raise RuntimeError("Event log is sealed")
            previous_bytes = self.path.read_bytes() if self.path.is_file() else None
            previous_next_id = self._next_id
            terminal_id = self._replace_with_terminal("done", data)
            if commit is not None:
                try:
                    commit()
                except BaseException:
                    if previous_bytes is None:
                        self.path.unlink(missing_ok=True)
                    else:
                        temporary = self.path.with_name(self.path.name + ".tmp")
                        temporary.write_bytes(previous_bytes)
                        temporary.replace(self.path)
                    self._next_id = previous_next_id
                    self._sealed = False
                    self._generation += 1
                    raise
            return terminal_id

    def replay(self, after_id: int = 0) -> list[dict]:
        """Return stored records whose ids are strictly above ``after_id``.

        Args:
            after_id: Last event id already seen by the caller.

        Returns:
            Matching records in stored order.
        """
        with self._lock:
            if not self.path.is_file():
                return []
            records = []
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line:
                    continue
                record = json.loads(line)
                if record["id"] > after_id:
                    records.append(record)
            return records

    def _read_after(
        self, offset: int, after_id: int, generation: int
    ) -> tuple[list[dict], int, bool, int]:
        """Return records, next offset, terminal state, and rewrite generation.

        ``offset`` belongs to ``generation``. A newer rewrite is read from the start.
        """
        with self._lock:
            current = self._generation
            if current != generation:
                offset = 0
            if not self.path.is_file():
                return [], 0, self._sealed, current
            records = []
            with self.path.open("rb") as handle:
                handle.seek(offset)
                while True:
                    line = handle.readline()
                    if not line:
                        offset = handle.tell()
                        break
                    text = line.decode("utf-8").strip()
                    if not text:
                        offset = handle.tell()
                        continue
                    record = json.loads(text)
                    if record["id"] > after_id:
                        records.append(record)
                    offset = handle.tell()
            return records, offset, self._sealed, current

    async def _still_current(self, generation: int) -> bool:
        """Return whether ``generation`` is current without blocking the event loop."""
        while True:
            if self._lock.acquire(blocking=False):
                try:
                    return self._generation == generation
                finally:
                    self._lock.release()
            await asyncio.sleep(0.01)

    async def stream(self, after_id: int = 0) -> AsyncIterator[ServerSentEvent]:
        """Yield events after ``after_id``, following writes until a terminal event.

        A cancellation invalidates records already read but not yet delivered.

        Args:
            after_id: Last event id already delivered to the caller.
        """
        cursor = after_id
        offset = 0
        generation = 0
        while True:
            read = await run_in_threadpool(
                self._read_after, offset, cursor, generation
            )
            records, offset, sealed, generation = read
            stale = False
            for record in records:
                if not await self._still_current(generation):
                    stale = True
                    offset = 0
                    break
                yield ServerSentEvent(
                    data=json.dumps(record["data"], ensure_ascii=False),
                    event=record["type"],
                    id=str(record["id"]),
                )
                cursor = record["id"]
                if record["type"] in {"done", "error"}:
                    return
            if stale:
                continue
            if sealed:
                return
            if not records:
                await asyncio.sleep(0.01)
