"""Shared detailed JSON/CSV exports for processing results.

These writers produce the schemas of ``scripts/process_video.py`` (detailed
per-frame JSON and flat per-track CSV). The server calls them directly and
relies on write failures raising.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List


def export_json(results: List[Dict], output_path: str, stats: Dict) -> None:
    """
    Export results to JSON file.

    Args:
        results: List of frame results
        output_path: Path to output JSON file
        stats: Processing statistics

    Raises:
        OSError: If the destination cannot be created or written.
    """
    output_data = {"statistics": stats, "frames": results}

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


def export_csv(results: List[Dict], output_path: str) -> None:
    """
    Export results to CSV file.

    Args:
        results: List of frame results
        output_path: Path to output CSV file

    Raises:
        OSError: If the destination cannot be created or written.
    """
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Write header
        writer.writerow(
            [
                "frame",
                "timestamp",
                "track_id",
                "text",
                "ocr_confidence",
                "detection_confidence",
                "x1",
                "y1",
                "x2",
                "y2",
                "age",
            ]
        )

        # Write data
        for frame_result in results:
            for track in frame_result["tracks"]:
                writer.writerow(
                    [
                        frame_result["frame"],
                        f"{frame_result['timestamp']:.2f}",
                        track["id"],
                        track["text"] or "",
                        track["ocr_confidence"],
                        track["detection_confidence"],
                        track["bbox"][0],
                        track["bbox"][1],
                        track["bbox"][2],
                        track["bbox"][3],
                        track["age"],
                    ]
                )
