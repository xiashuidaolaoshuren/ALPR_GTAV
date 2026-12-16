"""Tests for per-track best-reading aggregation (server/results.py)."""

import csv
import io
import json

from server.results import BestReadings, TrackSummary
from src.tracking.tracker import PlateTrack


def make_track(track_id: int, text, confidence: float) -> PlateTrack:
    """Build a PlateTrack carrying an OCR reading."""
    track = PlateTrack(track_id, (0, 0, 10, 10), 0.9)
    track.update_text(text, confidence)
    return track


class TestObserve:
    def test_first_valid_reading_creates_row(self):
        readings = BestReadings()

        changed = readings.observe(3, {7: make_track(7, "12ABC345", 0.80)})

        expected = TrackSummary(
            track_id=7, text="12ABC345", confidence=0.80, first_frame=3, best_frame=3
        )
        assert changed == [expected]
        assert readings.rows() == [expected]

    def test_empty_text_never_creates_row(self):
        readings = BestReadings()

        changed = readings.observe(
            0, {1: make_track(1, None, 0.0), 2: make_track(2, "", 0.7), 3: make_track(3, "  ", 0.7)}
        )

        assert changed == []
        assert readings.rows() == []

    def test_higher_confidence_replaces_text_confidence_and_best_frame(self):
        readings = BestReadings()
        readings.observe(2, {1: make_track(1, "11AAA111", 0.60)})

        changed = readings.observe(9, {1: make_track(1, "22BBB222", 0.90)})

        expected = TrackSummary(1, "22BBB222", 0.90, first_frame=2, best_frame=9)
        assert changed == [expected]
        assert readings.rows() == [expected]

    def test_lower_confidence_and_later_empty_text_keep_best(self):
        readings = BestReadings()
        readings.observe(2, {1: make_track(1, "11AAA111", 0.90)})

        low = readings.observe(3, {1: make_track(1, "22BBB222", 0.40)})
        gone = readings.observe(4, {1: make_track(1, None, 0.0)})

        assert low == [] and gone == []
        assert readings.rows() == [TrackSummary(1, "11AAA111", 0.90, 2, 2)]

    def test_exact_tie_keeps_earlier_reading(self):
        readings = BestReadings()
        readings.observe(2, {1: make_track(1, "11AAA111", 0.80)})

        changed = readings.observe(5, {1: make_track(1, "22BBB222", 0.80)})

        assert changed == []
        assert readings.rows()[0].text == "11AAA111"

    def test_selection_uses_raw_scores_not_rounded(self):
        readings = BestReadings()
        readings.observe(1, {1: make_track(1, "11AAA111", 0.9101)})

        changed = readings.observe(2, {1: make_track(1, "22BBB222", 0.9104)})

        assert [row.text for row in changed] == ["22BBB222"]
        assert readings.rows()[0].confidence == 0.9104

    def test_first_frame_is_sighting_start_not_first_reading(self):
        readings = BestReadings()
        readings.observe(4, {1: make_track(1, None, 0.0)})
        readings.observe(5, {1: make_track(1, None, 0.0)})

        readings.observe(8, {1: make_track(1, "11AAA111", 0.70)})

        assert readings.rows() == [TrackSummary(1, "11AAA111", 0.70, first_frame=4, best_frame=8)]

    def test_duplicate_text_across_tracks_stays_separate(self):
        readings = BestReadings()

        readings.observe(1, {1: make_track(1, "11AAA111", 0.8), 2: make_track(2, "11AAA111", 0.9)})

        assert [(r.track_id, r.text) for r in readings.rows()] == [
            (1, "11AAA111"),
            (2, "11AAA111"),
        ]

    def test_expired_track_keeps_its_row(self):
        readings = BestReadings()
        readings.observe(1, {1: make_track(1, "11AAA111", 0.8)})

        readings.observe(2, {})
        readings.observe(3, {2: make_track(2, "22BBB222", 0.7)})

        assert [r.track_id for r in readings.rows()] == [1, 2]

    def test_no_recognized_tracks_gives_empty_result(self):
        readings = BestReadings()

        assert readings.observe(0, {}) == []
        assert readings.rows() == []


class TestSerialization:
    def _populated(self) -> BestReadings:
        readings = BestReadings()
        readings.observe(2, {1: make_track(1, "11AAA111", 0.912345678)})
        readings.observe(5, {2: make_track(2, "22BBB222", 0.5)})
        return readings

    def test_to_json_lists_rows_with_raw_confidence(self):
        payload = json.loads(self._populated().to_json())

        assert payload == [
            {"track_id": 1, "text": "11AAA111", "confidence": 0.912345678,
             "first_frame": 2, "best_frame": 2},
            {"track_id": 2, "text": "22BBB222", "confidence": 0.5,
             "first_frame": 5, "best_frame": 5},
        ]

    def test_to_json_empty_is_empty_list(self):
        assert json.loads(BestReadings().to_json()) == []

    def test_csv_matches_rows_one_for_one(self):
        readings = self._populated()

        parsed = list(csv.DictReader(io.StringIO(readings.to_csv())))

        assert [
            (int(r["track_id"]), r["text"], float(r["confidence"]),
             int(r["first_frame"]), int(r["best_frame"]))
            for r in parsed
        ] == [
            (r.track_id, r.text, r.confidence, r.first_frame, r.best_frame)
            for r in readings.rows()
        ]

    def test_csv_empty_has_header_only(self):
        lines = BestReadings().to_csv().strip().splitlines()

        assert lines == ["track_id,text,confidence,first_frame,best_frame"]
