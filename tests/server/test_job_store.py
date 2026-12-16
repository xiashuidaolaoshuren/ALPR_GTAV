"""Tests for persisted video jobs."""

import os
import time
import uuid
from datetime import datetime

import pytest

from server.jobs.store import JobConflict, JobStore


def test_job_round_trip(tmp_path):
    """Creating a job copies its input and reloads independent metadata."""
    source = tmp_path / "camera.mp4"
    source.write_bytes(b"original")
    settings = {"detection.confidence_threshold": 0.5}
    store = JobStore(tmp_path / "jobs")

    job = store.create(source, settings, source_filename="..\\..\\secret.mp4")
    settings["detection.confidence_threshold"] = 0.2
    source.write_bytes(b"changed")
    job.status = "running"
    job.phase = "processing"
    job.progress = {"frame": 1, "total": 4, "fps": 2.0, "phase": "processing"}
    store.save(job)

    loaded = JobStore(store.root).load(job.id)
    created_at = datetime.fromisoformat(loaded.created_at)
    job_dir = store.root / job.id
    assert uuid.UUID(job.id).version == 4
    assert source.read_bytes() == b"changed"
    assert (job_dir / "input.mp4").read_bytes() == b"original"
    assert not (tmp_path / "secret.mp4").exists()
    assert loaded.source_filename == "..\\..\\secret.mp4"
    assert loaded.settings == {"detection.confidence_threshold": 0.5}
    assert loaded.ordinal == 1
    assert loaded.status == "running"
    assert loaded.phase == "processing"
    assert loaded.progress == {"frame": 1, "total": 4, "fps": 2.0, "phase": "processing"}
    assert created_at.tzinfo is not None
    assert not (job_dir / "job.json.tmp").exists()
    with pytest.raises(KeyError):
        store.load(str(uuid.uuid4()))
    with pytest.raises(KeyError):
        store.load("../camera")


def test_job_history(tmp_path):
    """History is newest submission first and active jobs cannot be deleted."""
    store = JobStore(tmp_path / "jobs")
    oldest = _create(store, tmp_path, "oldest")
    middle = _create(store, tmp_path, "middle")
    newest = _create(store, tmp_path, "newest")
    later = time.time() + 100
    os.utime(store.root / oldest.id, (later, later))

    assert [job.id for job in store.list()] == [newest.id, middle.id, oldest.id]

    with pytest.raises(JobConflict):
        store.delete(oldest.id)
    assert (store.root / oldest.id).is_dir()
    middle.status = "running"
    store.save(middle)
    with pytest.raises(JobConflict):
        store.delete(middle.id)

    newest.status = "done"
    store.save(newest)
    store.delete(newest.id)
    assert not (store.root / newest.id).exists()
    assert [job.id for job in store.list()] == [middle.id, oldest.id]


def _create(store, root, name):
    source = root / f"{name}.mp4"
    source.write_bytes(name.encode())
    return store.create(source, {}, source_filename=f"{name}.mp4")
