"""Unit tests for shared detailed frame records and statistics."""

from src.pipeline.frame_records import (
    build_frame_record,
    build_statistics,
    count_recognized,
    select_active_tracks,
)
from src.tracking.tracker import PlateTrack


def _track(track_id, text, ocr_confidence, detection_confidence=0.8044, bbox=(1, 2, 3, 4)):
    track = PlateTrack(track_id, bbox, detection_confidence)
    track.update_text(text, ocr_confidence)
    track.age = 2
    return track


def test_select_active_tracks_preserves_mapping_order_and_keys():
    first = _track(1, "12ABC345", 0.9)
    second = _track(2, "99XYZ999", 0.8)
    second.is_active = False
    third = _track(3, None, 0.0)

    active = select_active_tracks({7: first, 8: second, 9: third})

    assert list(active) == [7, 9]
    assert active[7] is first
    assert active[9] is third


def test_count_recognized_treats_empty_text_as_recognized_not_none():
    tracks = {
        1: _track(1, "12ABC345", 0.9),
        2: _track(2, "", 0.0),
        3: _track(3, None, 0.0),
    }

    assert count_recognized(tracks) == 2


def test_build_frame_record_uses_source_timestamp_and_copies_track_fields():
    track = _track(4, "12ABC345", 0.8126, detection_confidence=0.8044, bbox=(10, 20, 30, 40))
    track.age = 5
    pending = _track(9, None, 0.99, detection_confidence=0.7777, bbox=(50, 60, 70, 80))
    empty = _track(10, "", 0.66, detection_confidence=0.6666, bbox=(1, 2, 3, 4))
    active = {8: track, 7: pending, 6: empty}

    record = build_frame_record(15, 30.0, active)

    assert record == {
        "frame": 15,
        "timestamp": 0.5,
        "tracks": [
            {
                "id": 4,
                "text": "12ABC345",
                "ocr_confidence": 0.813,
                "detection_confidence": 0.804,
                "bbox": [10, 20, 30, 40],
                "age": 5,
            },
            {
                "id": 9,
                "text": None,
                "ocr_confidence": 0.0,
                "detection_confidence": 0.778,
                "bbox": [50, 60, 70, 80],
                "age": 2,
            },
            {
                "id": 10,
                "text": "",
                "ocr_confidence": 0.0,
                "detection_confidence": 0.667,
                "bbox": [1, 2, 3, 4],
                "age": 2,
            },
        ],
    }
    assert list(record) == ["frame", "timestamp", "tracks"]
    assert list(record["tracks"][0]) == [
        "id",
        "text",
        "ocr_confidence",
        "detection_confidence",
        "bbox",
        "age",
    ]
    track.bbox = (99, 99, 99, 99)
    track.text = "MUTATED"
    assert record["tracks"][0]["bbox"] == [10, 20, 30, 40]
    assert record["tracks"][0]["text"] == "12ABC345"


def test_build_frame_record_keeps_empty_frame():
    assert build_frame_record(0, 10.0, {}) == {"frame": 0, "timestamp": 0.0, "tracks": []}


def test_build_statistics_preserves_order_and_uses_caller_counts():
    results = [
        {
            "frame": 0,
            "timestamp": 0.0,
            "tracks": [
                {"text": "12ABC345"},
                {"text": None},
                {"text": ""},
            ],
        },
        {
            "frame": 5,
            "timestamp": 0.5,
            "tracks": [
                {"text": "12ABC345"},
                {"text": "99XYZ999"},
            ],
        },
    ]

    stats = build_statistics(
        results,
        frames_processed=1,
        total_frames=20,
        sample_rate=5,
        elapsed_time=0.5,
        plates_detected=9,
        plates_recognized=4,
    )

    assert stats == {
        "frames_processed": 1,
        "total_frames": 20,
        "sample_rate": 5,
        "elapsed_time": 0.5,
        "fps": 2.0,
        "plates_detected": 9,
        "plates_recognized": 4,
        "unique_plates": 2,
    }
    assert list(stats) == [
        "frames_processed",
        "total_frames",
        "sample_rate",
        "elapsed_time",
        "fps",
        "plates_detected",
        "plates_recognized",
        "unique_plates",
    ]


def test_build_statistics_uses_zero_fps_for_nonpositive_elapsed_and_empty_results():
    for elapsed in (0.0, -1.0):
        stats = build_statistics(
            [],
            frames_processed=0,
            total_frames=0,
            sample_rate=1,
            elapsed_time=elapsed,
            plates_detected=0,
            plates_recognized=0,
        )
        assert stats["fps"] == 0
        assert stats["unique_plates"] == 0
