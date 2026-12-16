"""Execution of one persisted video job."""

import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from server.events import EventLog
from server.jobs.store import Job
from server.results import BestReadings
from server.settings_schema import apply_settings
from src.pipeline import frame_records
from src.pipeline.exports import export_csv, export_json
from src.pipeline.utils import draw_tracks_on_frame

if TYPE_CHECKING:
    from server.models import ModelHost

logger = logging.getLogger(__name__)

ReaderFactory = Callable[[Path], Any]
EncoderFactory = Callable[[Path, float, int, int], Any]


class JobCancelled(Exception):
    """The run stopped because cancellation won before finalization."""


def run_job(
    job: Job,
    job_dir: Path,
    host: "ModelHost",
    events: EventLog,
    *,
    reader_factory: ReaderFactory,
    encoder_factory: EncoderFactory,
    should_cancel: Optional[Callable[[], bool]] = None,
    begin_finalizing: Optional[Callable[[], bool]] = None,
) -> None:
    """Process one job with an isolated pipeline configuration.

    Args:
        job: Persisted job whose settings apply to this run.
        job_dir: Directory containing the server-owned input.
        host: Shared model host providing the pipeline and inference lock.
        events: Event log receiving progress and plate updates.
        reader_factory: Builds a video reader for the owned input.
        encoder_factory: Builds an encoder for the annotated output.
        should_cancel: Returns whether cancellation was requested.
        begin_finalizing: Atomically starts finalization; False means cancel won.

    Raises:
        JobCancelled: Cancellation won at a frame boundary or before finalization.
    """
    config = apply_settings(host.base_config, job.settings)
    pipeline = host.pipeline
    previous = pipeline.config
    job_dir = Path(job_dir)
    with host.lock:
        pipeline.config = config
        try:
            pipeline.reset()
            readings = BestReadings()
            results = []
            plates_detected = 0
            plates_recognized = 0
            started = time.perf_counter()
            completed = 0
            with reader_factory(job_dir / f"input{job.input_suffix}") as reader:
                events.append("log", {"message": "Processing video."})
                encoder = encoder_factory(
                    job_dir / "annotated.mp4", reader.fps, reader.width, reader.height
                )
                finalized = False
                try:
                    for index, frame in reader.read_frames(1):
                        if should_cancel is not None and should_cancel():
                            raise JobCancelled()
                        tracks = pipeline.process_frame(frame)
                        active = frame_records.select_active_tracks(tracks)
                        plates_detected += len(active)
                        plates_recognized += frame_records.count_recognized(active)
                        results.append(
                            frame_records.build_frame_record(index, reader.fps, active)
                        )
                        for row in readings.observe(index, active):
                            events.append("plate", asdict(row))
                        completed += 1
                        elapsed = time.perf_counter() - started
                        job.progress = {
                            "frame": completed,
                            "total": reader.total_frames,
                            "fps": completed / elapsed if elapsed else 0,
                            "phase": "processing",
                        }
                        events.append("progress", dict(job.progress))
                        encoder.write(draw_tracks_on_frame(frame, tracks))
                    if completed == 0:
                        raise ValueError("Video contains no decodable frames.")
                    if begin_finalizing is not None and not begin_finalizing():
                        raise JobCancelled()
                    events.append("log", {"message": "Finalizing video and exports."})
                    encode_result = encoder.finalize()
                    finalized = True
                finally:
                    if not finalized:
                        try:
                            encoder.discard()
                        except Exception:
                            logger.exception(
                                "Failed to discard encoder output for job %s", job.id
                            )
                job.video_info = {
                    "fps": reader.fps,
                    "width": reader.width,
                    "height": reader.height,
                    "total_frames": reader.total_frames,
                    "output": (
                        encode_result.path.name if encode_result.path is not None else None
                    ),
                }
                job.warnings = list(encode_result.warnings)
                for warning in job.warnings:
                    events.append("log", {"message": warning})
            elapsed = time.perf_counter() - started
            stats = frame_records.build_statistics(
                results,
                frames_processed=completed,
                total_frames=reader.total_frames,
                sample_rate=1,
                elapsed_time=elapsed,
                plates_detected=plates_detected,
                plates_recognized=plates_recognized,
            )
            export_json(results, str(job_dir / "plates.json"), stats)
            export_csv(results, str(job_dir / "plates.csv"))
            (job_dir / "summary.json").write_text(readings.to_json() + "\n", encoding="utf-8")
            (job_dir / "summary.csv").write_text(readings.to_csv(), encoding="utf-8")
            events.append("log", {"message": "Results exported."})
            pipeline.tracks = {}
            pipeline.frame_count = 0
        finally:
            pipeline.config = previous
