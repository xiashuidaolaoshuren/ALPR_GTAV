"""Persisted video-job folders."""

import copy
import json
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
ACTIVE_STATUSES = {"queued", "running"}


class JobConflict(Exception):
    """A job operation conflicts with its current status."""


def _now() -> str:
    """Return the current UTC time as an ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: dict) -> None:
    """Replace JSON by writing a sibling temporary file first."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


@dataclass
class Job:
    """Metadata for one video job.

    Attributes:
        id: Server-generated UUID.
        ordinal: Monotonic submission order.
        created_at: UTC creation timestamp.
        source_filename: Display name supplied by the caller.
        input_suffix: Lowercase suffix of the server-owned input copy.
        settings: Independent copy of the submitted setting overrides.
        status: One of ``queued``, ``running``, ``done``, ``failed``, or ``cancelled``.
        phase: ``processing`` or ``finalizing`` while running.
        progress: Latest progress snapshot.
        video_info: Source properties and the actual annotated output name.
        warnings: Non-fatal messages retained with the result.
        error: Failure message for a failed job.
        updated_at: UTC timestamp of the latest metadata write.
        summary: Winning readings attached by the manager for finished jobs.
    """

    id: str
    ordinal: int
    created_at: str
    source_filename: str
    input_suffix: str
    settings: dict
    status: str = "queued"
    phase: str | None = None
    progress: dict | None = None
    video_info: dict | None = None
    warnings: list = field(default_factory=list)
    error: str | None = None
    updated_at: str | None = None
    summary: list | None = None

    def to_dict(self) -> dict:
        """Return a JSON-ready copy of the job, excluding the derived summary."""
        payload = asdict(self)
        payload.pop("summary", None)
        payload["settings"] = copy.deepcopy(self.settings)
        payload["progress"] = copy.deepcopy(self.progress)
        payload["video_info"] = copy.deepcopy(self.video_info)
        payload["warnings"] = list(self.warnings)
        return payload

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        """Return a job from persisted metadata."""
        return cls(**data)


class JobStore:
    """Creates and reloads job folders beneath one root."""

    def __init__(self, root: Path) -> None:
        """Create the store at ``root``, creating the directory if needed.

        Args:
            root: Directory containing one UUID folder per job.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._metadata = threading.RLock()

    def create(
        self,
        source: Path,
        settings: dict | None = None,
        *,
        source_filename: str | None = None,
    ) -> Job:
        """Copy a video into a new job folder.

        Args:
            source: Existing local video. It is copied, not moved.
            settings: Flat setting overrides stored independently of the caller.
            source_filename: Display name. It is never used as a filesystem path.

        Returns:
            The queued job.
        """
        job = self.stage(source, settings, source_filename=source_filename)
        job.ordinal = self.next_ordinal()
        self.save(job)
        return job

    def stage(
        self,
        source: Path,
        settings: dict | None = None,
        *,
        source_filename: str | None = None,
    ) -> Job:
        """Copy a video and build an unpublished queued job.

        The caller assigns the ordinal and saves the metadata, so a cancelled
        or failed admission never becomes visible in history.

        Args:
            source: Existing local video. It is copied, not moved.
            settings: Flat setting overrides stored independently of the caller.
            source_filename: Display name. It is never used as a filesystem path.

        Returns:
            A job with ordinal zero that has no ``job.json`` yet.
        """
        source = Path(source)
        suffix = source.suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValueError(f"Unsupported video suffix: {suffix!r}")
        job_id = str(uuid.uuid4())
        job_dir = self.root / job_id
        job_dir.mkdir()
        shutil.copyfile(source, job_dir / f"input{suffix}")
        created_at = _now()
        return Job(
            id=job_id,
            ordinal=0,
            created_at=created_at,
            source_filename=source.name if source_filename is None else source_filename,
            input_suffix=suffix,
            settings=copy.deepcopy(settings or {}),
            updated_at=created_at,
        )

    def save(self, job: Job) -> None:
        """Atomically replace the job's metadata."""
        job.updated_at = _now()
        with self._metadata:
            _atomic_json(self._directory(job.id) / "job.json", job.to_dict())

    def load(self, job_id: str) -> Job:
        """Reload one job by its UUID.

        Args:
            job_id: Canonical job UUID.

        Returns:
            A detached copy of the persisted job.

        Raises:
            KeyError: The id is not a canonical UUID or has no metadata.
        """
        path = self._directory(job_id) / "job.json"
        with self._metadata:
            if not path.is_file():
                raise KeyError(job_id)
            return Job.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def list(self) -> list[Job]:
        """Return jobs newest submission first."""
        jobs = []
        with self._metadata:
            for path in self.root.iterdir():
                if (path / "job.json").is_file():
                    jobs.append(self.load(path.name))

        jobs.sort(key=lambda job: job.ordinal, reverse=True)
        return jobs

    def delete(self, job_id: str) -> None:
        """Delete a finished job folder.

        Args:
            job_id: Canonical UUID of a terminal job.

        Raises:
            JobConflict: The job is queued or running.
            KeyError: The job does not exist.
        """
        with self._metadata:
            job = self.load(job_id)
            if job.status in ACTIVE_STATUSES:
                raise JobConflict(f"Cannot delete a {job.status} job")
            shutil.rmtree(self._directory(job_id))

    def _directory(self, job_id: str) -> Path:
        """Return the job directory after rejecting non-canonical ids."""
        try:
            parsed = uuid.UUID(job_id)
        except (ValueError, TypeError, AttributeError):
            raise KeyError(job_id) from None
        if str(parsed) != job_id:
            raise KeyError(job_id)
        return self.root / job_id

    def next_ordinal(self) -> int:
        """Return one more than the highest persisted submission ordinal."""
        highest = 0
        with self._metadata:
            for path in self.root.iterdir():
                metadata = path / "job.json"
                if not metadata.is_file():
                    continue
                ordinal = json.loads(metadata.read_text(encoding="utf-8")).get("ordinal") or 0
                highest = max(highest, ordinal)
        return highest + 1
