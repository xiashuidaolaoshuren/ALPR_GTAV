"""Per-track best-reading aggregation and summary outputs."""

import csv
import io
import json
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Mapping

from src.tracking.tracker import PlateTrack


@dataclass(frozen=True)
class TrackSummary:
    """The winning reading of one track.

    Attributes:
        track_id: Tracker-assigned ID within one job.
        text: Best valid plate text.
        confidence: Raw (unrounded) OCR confidence of that reading.
        first_frame: Frame where the track was first observed.
        best_frame: Frame of the best reading.
    """

    track_id: int
    text: str
    confidence: float
    first_frame: int
    best_frame: int


class BestReadings:
    """Keeps, per track, the valid reading with the highest raw OCR confidence."""

    def __init__(self) -> None:
        self._rows: Dict[int, TrackSummary] = {}
        self._first_seen: Dict[int, int] = {}

    def observe(self, frame_idx: int, tracks: Mapping[int, PlateTrack]) -> List[TrackSummary]:
        """Ingest one frame's tracks.

        Args:
            frame_idx: Index of the processed frame.
            tracks: Tracks as returned by ``ALPRPipeline.process_frame``.

        Returns:
            Rows created or improved by this frame.
        """
        changed: List[TrackSummary] = []
        for track in tracks.values():
            self._first_seen.setdefault(track.id, frame_idx)
            if not track.text or not track.text.strip():
                continue
            current = self._rows.get(track.id)
            if current is not None and track.ocr_confidence <= current.confidence:
                continue  # Strictly higher raw score only; the earlier reading wins ties
            row = TrackSummary(
                track.id,
                track.text,
                track.ocr_confidence,
                self._first_seen[track.id],
                frame_idx,
            )
            self._rows[track.id] = row
            changed.append(row)
        return changed

    def rows(self) -> List[TrackSummary]:
        """Return all rows in creation order."""
        return list(self._rows.values())

    def to_json(self) -> str:
        """Serialize rows as a JSON array (raw, unrounded confidences)."""
        return json.dumps([asdict(row) for row in self.rows()], indent=2)

    def to_csv(self) -> str:
        """Serialize rows as CSV, one row per recognized track, header always present."""
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=[f.name for f in fields(TrackSummary)], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(row) for row in self.rows())
        return buffer.getvalue()
