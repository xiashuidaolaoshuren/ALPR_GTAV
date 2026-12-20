"""FIFO single-worker job manager."""

import copy
import json
import logging
import threading
import uuid
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from server.events import EventLog
from server.jobs.runner import EncoderFactory, JobCancelled, ReaderFactory, run_job
from server.jobs.store import ACTIVE_STATUSES, Job, JobConflict, JobStore
from server.settings_schema import apply_settings

if TYPE_CHECKING:
    from server.models import ModelHost

logger = logging.getLogger(__name__)

RESTART_MESSAGE = "Server restarted while this job was running."
MISSING_INPUT_MESSAGE = "Input file is missing."

PARTIAL_ARTIFACTS = (
    "summary.json",
    "summary.csv",
    "plates.json",
    "plates.csv",
    "annotated.mp4",
    "annotated.avi",
    "annotated.staging.mp4",
    "annotated.staging.avi",
)


def _unlink_artifact(path: Path) -> None:
    """Remove one server-owned file, leaving the job's terminal state reachable."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove job artifact %s", path)


def _remove_partials(job_dir: Path) -> None:
    """Delete incomplete job outputs; completed downloads are not listed here."""
    for name in PARTIAL_ARTIFACTS:
        _unlink_artifact(job_dir / name)


def _default_reader(path: Path) -> Any:
    """Open a real video reader for a server-owned input."""
    from src.utils.video_io import VideoReader

    return VideoReader(path)


def _default_encoder(path: Path, fps: float, width: int, height: int) -> Any:
    """Open a real annotated-video encoder."""
    from server.encode import VideoEncoder

    return VideoEncoder(path, fps, width, height)


def _remove_input(job: Job, job_dir: Path) -> None:
    """Delete the server-owned input copy once a job ends."""
    _unlink_artifact(job_dir / f"input{job.input_suffix}")


class JobManager:
    """Runs submitted jobs one at a time in submission order."""

    def __init__(
        self,
        host: "ModelHost",
        store: JobStore,
        *,
        reader_factory: Optional[ReaderFactory] = None,
        encoder_factory: Optional[EncoderFactory] = None,
    ) -> None:
        """Create a manager around shared models and persistent job folders.

        Args:
            host: Shared model host providing the pipeline and inference lock.
            store: Persistent job store.
            reader_factory: Builds a video reader for an owned input.
            encoder_factory: Builds an annotated-video encoder.
        """
        self.host = host
        self.store = store
        self._reader_factory = reader_factory or _default_reader
        self._encoder_factory = encoder_factory or _default_encoder
        self._condition = threading.Condition()
        self._queue = deque()
        self._logs = {}
        self._current = None
        self._cancel_requested = set()
        self._closing = False
        self._worker = None

    def start(self) -> None:
        """Reconcile persisted jobs and start the worker thread once."""
        with self._condition:
            if self._worker is not None:
                return
            self._recover_locked()
            self._worker = threading.Thread(
                target=self._work, name="alpr-job-worker", daemon=True
            )
            self._worker.start()

    def _recover_locked(self) -> None:
        """Fail interrupted jobs and restore queued jobs in submission order."""
        for job in sorted(self.store.list(), key=lambda item: item.ordinal):
            job_dir = self.store.root / job.id
            if job.status == "running":
                restart_payload = {"status": "failed", "message": RESTART_MESSAGE}
                events = EventLog(job_dir)
                records = events.replay(0)
                last = records[-1] if records else None
                if last is not None and last["type"] == "error" and last["data"] == restart_payload:
                    pass
                elif last is not None and last["type"] in {"done", "error"}:
                    events.rewrite_terminal("error", restart_payload)
                else:
                    events.append("error", restart_payload)
                job.status = "failed"
                job.phase = None
                job.error = RESTART_MESSAGE
                self.store.save(job)
                _remove_input(job, job_dir)
                _remove_partials(job_dir)
            elif job.status == "queued":
                if not (job_dir / f"input{job.input_suffix}").is_file():
                    job.status = "failed"
                    job.phase = None
                    job.error = MISSING_INPUT_MESSAGE
                    self.store.save(job)
                    EventLog(job_dir).append(
                        "error", {"status": "failed", "message": MISSING_INPUT_MESSAGE}
                    )
                else:
                    self._queue.append(job.id)
            elif job.status in {"done", "failed", "cancelled"}:
                _remove_input(job, job_dir)
                if job.status != "done":
                    _remove_partials(job_dir)
                events = EventLog(job_dir)
                if not any(
                    record["type"] in {"done", "error"} for record in events.replay(0)
                ):
                    if job.status == "done":
                        events.append("done", {"status": "done"})
                    elif job.status == "cancelled":
                        events.append("done", {"status": "cancelled"})
                    else:
                        events.append(
                            "error",
                            {"status": "failed", "message": job.error or "Job failed."},
                        )

    def close(self) -> None:
        """Stop claiming jobs and join the worker outside all locks."""
        with self._condition:
            if self._worker is None:
                return
            self._closing = True
            self._condition.notify_all()
            worker = self._worker
        worker.join()

    def validate_settings(self, settings: Optional[Dict[str, Any]]) -> None:
        """Validate per-job overrides without changing the base configuration.

        Args:
            settings: Flat setting overrides; ``None`` validates as empty.

        Raises:
            ValueError: If a setting is unknown or out of range.
        """
        apply_settings(self.host.base_config, settings or {})

    def try_acquire_image(self) -> bool:
        """Try to reserve inference for one image without waiting for video jobs.

        Admission is synchronized with worker claims and terminal retirement so
        a video counts as active throughout its entire running interval.

        Returns:
            ``True`` when the caller now owns the model lock and must release it.
        """
        if not self._condition.acquire(blocking=False):
            return False
        try:
            if self._current is not None:
                return False
            return self.host.lock.acquire(blocking=False)
        finally:
            self._condition.release()

    def staging_path(self, suffix: str) -> Path:
        """Return a new temporary upload path in the store root.

        Args:
            suffix: Validated lowercase video suffix, including the dot.

        Returns:
            A server-owned staging path; the caller must remove it when done.
        """
        return self.store.root / f".upload-{uuid.uuid4().hex}{suffix}"

    def submit(
        self,
        file: Union[str, Path],
        settings: Optional[Dict[str, Any]] = None,
        *,
        source_filename: Optional[str] = None,
    ) -> Job:
        """Validate settings, copy the input, and queue the job.

        Args:
            file: Local video to copy into the job folder.
            settings: Flat setting overrides applied to the pipeline per job.
            source_filename: Display name, never used as a path.

        Returns:
            The queued job.
        """
        self.validate_settings(settings)
        job = self.store.stage(file, settings, source_filename=source_filename)
        with self._condition:
            if self._closing:
                raise RuntimeError("Job manager is closed")
            job.ordinal = self.store.next_ordinal()
            self.store.save(job)
            self._queue.append(job.id)
            self._condition.notify()
        return job

    def get(self, job_id: str) -> Job:
        """Return the current snapshot of one job.

        Args:
            job_id: Canonical job UUID.

        Returns:
            A detached job; finished jobs include their persisted summary.
        """
        with self._condition:
            if self._current is not None and self._current.id == job_id:
                job = Job.from_dict(self._current.to_dict())
            else:
                job = self.store.load(job_id)
        if job.status == "done":
            summary_path = self.store.root / job_id / "summary.json"
            if summary_path.is_file():
                job.summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return job

    def list(self) -> list[Job]:
        """Return job history newest submission first, with live progress for the current job."""
        jobs = self.store.list()
        # The worker holds the condition while committing cancellation. History
        # must remain readable then, so skip the live overlay rather than block.
        if not self._condition.acquire(blocking=False):
            return jobs
        try:
            current = self._current
            if current is None or current.status != "running" or current.progress is None:
                return jobs
            current_id = current.id
            progress = copy.deepcopy(current.progress)
        finally:
            self._condition.release()
        for job in jobs:
            if job.id == current_id and job.status == "running":
                job.progress = progress
                break
        return jobs

    def cancel(self, job_id: str) -> Job:
        """Cancel a queued job or request cancellation of a processing job.

        A processing job stops at its next frame boundary; finalizing and
        terminal jobs reject cancellation.

        Args:
            job_id: Canonical job UUID.

        Returns:
            The cancelled queued job snapshot, or the live snapshot after
            requesting cancellation of a processing job.

        Raises:
            JobConflict: The job is finalizing or already finished.
            KeyError: The job does not exist.
        """
        with self._condition:
            if self._current is not None and self._current.id == job_id:
                if self._current.phase == "finalizing":
                    raise JobConflict("Cannot cancel a finalizing job")
                self._cancel_requested.add(job_id)
                return Job.from_dict(self._current.to_dict())
            job = self.store.load(job_id)
            if job.status != "queued":
                raise JobConflict(f"Cannot cancel a {job.status} job")
            try:
                self._queue.remove(job_id)
            except ValueError:
                pass
            job.status = "cancelled"
            job.phase = None
            self.store.save(job)
            job_dir = self.store.root / job_id
            _remove_input(job, job_dir)
            events = self._logs.pop(job_id, None) or EventLog(job_dir)
            events.append("done", {"status": "cancelled"})
        return job

    def delete(self, job_id: str) -> None:
        """Delete a terminal job folder.

        Raises:
            JobConflict: The job is queued, running, or finishing.
            KeyError: The job does not exist.
        """
        with self._condition:
            if self._current is not None and self._current.id == job_id:
                raise JobConflict(f"Cannot delete a {self._current.status} job")
        self.store.delete(job_id)

    def events(self, job_id: str) -> EventLog:
        """Return the shared event log for an active job or its persisted log."""
        with self._condition:
            log = self._logs.get(job_id)
            if log is not None:
                return log
            job = self.store.load(job_id)
            if job.status in ACTIVE_STATUSES:
                log = EventLog(self.store.root / job_id)
                self._logs[job_id] = log
                return log
        return EventLog(self.store.root / job_id)

    def _work(self) -> None:
        """Claim queued jobs in order and run them one at a time."""
        while True:
            with self._condition:
                while not self._queue and not self._closing:
                    self._condition.wait()
                if self._closing or not self._queue:
                    return
                job_id = self._queue.popleft()
                job = self.store.load(job_id)
                job.status = "running"
                job.phase = "processing"
                self.store.save(job)
                self._current = job
                events = self._logs.setdefault(job_id, EventLog(self.store.root / job_id))
            job_dir = self.store.root / job_id
            try:
                run_job(
                    job,
                    job_dir,
                    self.host,
                    events,
                    reader_factory=self._reader_factory,
                    encoder_factory=self._encoder_factory,
                    should_cancel=lambda: self._should_cancel(job.id),
                    begin_finalizing=lambda: self._begin_finalizing(job),
                )
            except JobCancelled:
                self._finish_cancelled(job, events)
            except Exception as exc:
                if self._should_cancel(job.id):
                    self._finish_cancelled(job, events)
                else:
                    self._finish_failed(job, events, str(exc))
            else:
                self._finish_done(job, events)

    def _should_cancel(self, job_id: str) -> bool:
        """Return whether cancellation was accepted for a running job."""
        with self._condition:
            return job_id in self._cancel_requested

    def _begin_finalizing(self, job: Job) -> bool:
        """Atomically accept cancellation or persist the finalizing phase."""
        with self._condition:
            if job.id in self._cancel_requested:
                return False
            job.phase = "finalizing"
            self.store.save(job)
            events = self._logs.get(job.id)
            if events is not None and job.progress is not None:
                events.append("progress", {**job.progress, "phase": "finalizing"})
            return True

    def _retire_locked(self, job_id: str) -> None:
        """Clear active job state after a terminal commit; caller holds the condition."""
        if self._current is not None and self._current.id == job_id:
            self._current = None
        self._logs.pop(job_id, None)

    def _finish_cancelled(self, job: Job, events: EventLog) -> None:
        """Commit a cancelled job, keeping status and progress only."""
        job_dir = self.store.root / job.id
        cancelled = Job.from_dict(job.to_dict())
        cancelled.status = "cancelled"
        cancelled.phase = None
        cancelled.error = None
        _remove_input(job, job_dir)
        _remove_partials(job_dir)
        with self._condition:
            events.commit_cancellation(
                {"status": "cancelled"},
                commit=lambda: self.store.save(cancelled),
            )
            self._cancel_requested.discard(job.id)
            self._retire_locked(job.id)

    def _finish_done(self, job: Job, events: EventLog) -> None:
        """Commit a successful job after its artifacts are complete."""
        job_dir = self.store.root / job.id
        with self._condition:
            job.status = "done"
            job.phase = None
            self.store.save(job)
            _remove_input(job, job_dir)
            events.append("done", {"status": "done"})
            self._retire_locked(job.id)

    def _finish_failed(self, job: Job, events: EventLog, message: str) -> None:
        """Commit a failed job with its message and remove partial artifacts."""
        job_dir = self.store.root / job.id
        with self._condition:
            job.status = "failed"
            job.phase = None
            job.error = message
            self.store.save(job)
            _remove_input(job, job_dir)
            _remove_partials(job_dir)
            events.append("error", {"status": "failed", "message": message})
            self._retire_locked(job.id)
