"""Shared detailed per-frame records and statistics for processing exports."""

from typing import Any, Dict, Mapping, Sequence

from src.tracking.tracker import PlateTrack


def select_active_tracks(tracks: Mapping[int, PlateTrack]) -> Dict[int, PlateTrack]:
    """Return active tracks in their original mapping order and keys.

    Args:
        tracks: Tracks keyed by tracker ID.

    Returns:
        A new mapping containing only active tracks.
    """
    return {
        track_id: track
        for track_id, track in tracks.items()
        if track.is_active
    }


def count_recognized(tracks: Mapping[int, PlateTrack]) -> int:
    """Count tracks whose text is present, including an empty string.

    Args:
        tracks: Tracks to inspect.

    Returns:
        Number of tracks where ``text`` is not ``None``.
    """
    return sum(1 for track in tracks.values() if track.text is not None)


def build_frame_record(
    frame_index: int,
    fps: float,
    active_tracks: Mapping[int, PlateTrack],
) -> Dict[str, Any]:
    """Build one detailed frame record from already-selected active tracks.

    Args:
        frame_index: Source frame index.
        fps: Source video frames per second.
        active_tracks: Active tracks in output order.

    Returns:
        A JSON-ready frame record with per-track values copied and rounded.
    """
    return {
        "frame": frame_index,
        "timestamp": frame_index / fps,
        "tracks": [
            {
                "id": track.id,
                "text": track.text,
                "ocr_confidence": round(track.ocr_confidence, 3) if track.text else 0.0,
                "detection_confidence": round(track.detection_confidence, 3),
                "bbox": list(track.bbox),
                "age": track.age,
            }
            for track in active_tracks.values()
        ],
    }


def build_statistics(
    results: Sequence[Mapping[str, Any]],
    *,
    frames_processed: int,
    total_frames: int,
    sample_rate: int,
    elapsed_time: float,
    plates_detected: int,
    plates_recognized: int,
) -> Dict[str, Any]:
    """Build detailed-export statistics using caller-maintained counts.

    Args:
        results: Detailed frame records already collected.
        frames_processed: Number of completed frame iterations.
        total_frames: Total frames reported by the reader.
        sample_rate: Processing sample rate.
        elapsed_time: Elapsed processing time in seconds.
        plates_detected: Sum of active tracks observed per frame.
        plates_recognized: Sum of active tracks with non-``None`` text per frame.

    Returns:
        A JSON-ready statistics mapping with the detailed-export field order.
    """
    fps = frames_processed / elapsed_time if elapsed_time > 0 else 0
    return {
        "frames_processed": frames_processed,
        "total_frames": total_frames,
        "sample_rate": sample_rate,
        "elapsed_time": elapsed_time,
        "fps": fps,
        "plates_detected": plates_detected,
        "plates_recognized": plates_recognized,
        "unique_plates": len(
            {
                track["text"]
                for result in results
                for track in result["tracks"]
                if track["text"]
            }
        ),
    }
