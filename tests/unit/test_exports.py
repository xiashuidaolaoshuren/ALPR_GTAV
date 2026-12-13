"""Tests for the detailed JSON/CSV export helpers.

The characterization cases pin the bytes produced by the existing CLI exports
before the logic moves to ``src/pipeline/exports.py``.
"""

import logging
import os

import pytest

import scripts.process_video as cli

STATS = {"frames_processed": 2, "note": "Ünïcode"}

RESULTS = [
    {
        "frame": 0,
        "timestamp": 0.0,
        "tracks": [
            {
                "id": 1,
                "text": "12ABC345",
                "ocr_confidence": 0.951,
                "detection_confidence": 0.9,
                "bbox": [100, 100, 200, 150],
                "age": 0,
            },
            {
                "id": 2,
                "text": None,
                "ocr_confidence": 0.0,
                "detection_confidence": 0.75,
                "bbox": [300, 50, 400, 90],
                "age": 3,
            },
        ],
    },
    {
        "frame": 30,
        "timestamp": 1 / 3,
        "tracks": [
            {
                "id": 1,
                "text": "12ABC345",
                "ocr_confidence": 0.951,
                "detection_confidence": 0.9,
                "bbox": [100, 100, 200, 150],
                "age": 1,
            }
        ],
    },
]

GOLDEN_JSON = """{
  "statistics": {
    "frames_processed": 2,
    "note": "Ünïcode"
  },
  "frames": [
    {
      "frame": 0,
      "timestamp": 0.0,
      "tracks": [
        {
          "id": 1,
          "text": "12ABC345",
          "ocr_confidence": 0.951,
          "detection_confidence": 0.9,
          "bbox": [
            100,
            100,
            200,
            150
          ],
          "age": 0
        },
        {
          "id": 2,
          "text": null,
          "ocr_confidence": 0.0,
          "detection_confidence": 0.75,
          "bbox": [
            300,
            50,
            400,
            90
          ],
          "age": 3
        }
      ]
    },
    {
      "frame": 30,
      "timestamp": 0.3333333333333333,
      "tracks": [
        {
          "id": 1,
          "text": "12ABC345",
          "ocr_confidence": 0.951,
          "detection_confidence": 0.9,
          "bbox": [
            100,
            100,
            200,
            150
          ],
          "age": 1
        }
      ]
    }
  ]
}"""

GOLDEN_CSV = (
    "frame,timestamp,track_id,text,ocr_confidence,detection_confidence,"
    "x1,y1,x2,y2,age\r\n"
    "0,0.00,1,12ABC345,0.951,0.9,100,100,200,150,0\r\n"
    "0,0.00,2,,0.0,0.75,300,50,400,90,3\r\n"
    "30,0.33,1,12ABC345,0.951,0.9,100,100,200,150,1\r\n"
)


def _read_bytes(path) -> str:
    return path.read_bytes().decode("utf-8")


def _platform_text(text: str) -> str:
    """Apply the newline translation a text-mode write performs."""
    return text.replace("\n", os.linesep)


class TestCliExportCharacterization:
    """Pin the current CLI export behavior before moving it."""

    def test_export_json_bytes_are_pinned(self, tmp_path):
        output = tmp_path / "nested" / "dir" / "plates.json"

        cli.export_json(RESULTS, str(output), STATS)

        assert output.exists()
        assert _read_bytes(output) == _platform_text(GOLDEN_JSON)

    def test_export_csv_bytes_are_pinned(self, tmp_path):
        output = tmp_path / "nested" / "dir" / "plates.csv"

        cli.export_csv(RESULTS, str(output))

        assert output.exists()
        assert _read_bytes(output) == GOLDEN_CSV

    def test_cli_export_failure_logs_and_continues(self, tmp_path, caplog):
        directory = tmp_path / "not-a-file"
        directory.mkdir()

        with caplog.at_level(logging.ERROR, logger="scripts.process_video"):
            cli.export_json(RESULTS, str(directory), STATS)
            cli.export_csv(RESULTS, str(directory))

        messages = [record.getMessage() for record in caplog.records]
        assert any("Failed to export JSON" in m for m in messages)
        assert any("Failed to export CSV" in m for m in messages)


def _shared():
    """Import the shared export module lazily so other cases collect first."""
    from src.pipeline import exports

    return exports


class TestSharedExports:
    """The shared module must produce byte-identical detailed exports."""

    def test_export_json_bytes_match_cli(self, tmp_path):
        output = tmp_path / "nested" / "dir" / "plates.json"

        _shared().export_json(RESULTS, str(output), STATS)

        assert _read_bytes(output) == _platform_text(GOLDEN_JSON)

    def test_export_csv_bytes_match_cli(self, tmp_path):
        output = tmp_path / "nested" / "dir" / "plates.csv"

        _shared().export_csv(RESULTS, str(output))

        assert _read_bytes(output) == GOLDEN_CSV

    def test_export_json_raises_on_failed_write(self, tmp_path):
        directory = tmp_path / "not-a-file"
        directory.mkdir()

        with pytest.raises(OSError):
            _shared().export_json(RESULTS, str(directory), STATS)

    def test_export_csv_raises_on_failed_write(self, tmp_path):
        directory = tmp_path / "not-a-file"
        directory.mkdir()

        with pytest.raises(OSError):
            _shared().export_csv(RESULTS, str(directory))
