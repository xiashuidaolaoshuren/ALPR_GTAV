"""Execution of one persisted video job."""

import logging
import time
from dataclasses import asdict
from pathlib import Path

from server.jobs.store import Job
from server.results import BestReadings
from server.settings_schema import apply_settings
from src.pipeline.exports import export_csv, export_json
from src.pipeline.utils import draw_tracks_on_frame

logger = logging.getLogger(__name__)


class JobCancelled(Exception):
    """The run stopped because cancellation won before finalization."""


def run_job(
    job: Job,
    job_dir: Path,
    host,
    events,
    *,
    reader_factory,
    encoder_factory,
    should_cancel=None,
    begin_finalizing=None,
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
                        active = {
                            track_id: track
                            for track_id, track in tracks.items()
                            if track.is_active
                        }
                        recognized = [
                            track for track in active.values() if track.text is not None
                        ]
                        plates_detected += len(active)
                        plates_recognized += len(recognized)
                        results.append(
                            {
                                "frame": index,
                                "timestamp": index / reader.fps,
                                "tracks": [
                                    {
                                        "id": track.id,
                                        "text": track.text,
                                        "ocr_confidence": (
                                            round(track.ocr_confidence, 3)
                                            if track.text
                                            else 0.0
                                        ),
                                        "detection_confidence": round(
                                            track.detection_confidence, 3
                                        ),
                                        "bbox": list(track.bbox),
                                        "age": track.age,
                                    }
                                    for track in active.values()
                                ],
                            }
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
            stats = {
                "frames_processed": completed,
                "total_frames": reader.total_frames,
                "sample_rate": 1,
                "elapsed_time": elapsed,
                "fps": completed / elapsed if elapsed > 0 else 0,
                "plates_detected": plates_detected,
                "plates_recognized": plates_recognized,
                "unique_plates": len(
                    {
                        track["text"]
                        for frame_result in results
                        for track in frame_result["tracks"]
                        if track["text"]
                    }
                ),
            }
            export_json(results, str(job_dir / "plates.json"), stats)
            export_csv(results, str(job_dir / "plates.csv"))
            (job_dir / "summary.json").write_text(readings.to_json() + "\n", encoding="utf-8")
            (job_dir / "summary.csv").write_text(readings.to_csv(), encoding="utf-8")
            events.append("log", {"message": "Results exported."})
            pipeline.tracks = {}
            pipeline.frame_count = 0
        finally:
            pipeline.config = previous
