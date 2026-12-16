"""
Unit tests for batch video processing script (process_video.py).

Tests all core functionality including frame sampling, video I/O,
JSON/CSV export, progress tracking, and error handling.
"""

import unittest
import sys
import os
import json
import csv
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import the functions we need to test
from scripts.process_video import export_json, export_csv, parse_args


class TestVideoProcessingExports(unittest.TestCase):
    """Test JSON and CSV export functionality."""
    
    def setUp(self):
        """Create temporary directory for test outputs."""
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """Clean up temporary directory."""
        shutil.rmtree(self.test_dir)
    
    def test_export_json_basic(self):
        """Test basic JSON export with minimal data."""
        results = [
            {
                'frame': 0,
                'timestamp': 0.0,
                'tracks': [
                    {
                        'id': 1,
                        'text': 'ABC123',
                        'ocr_confidence': 0.95,
                        'detection_confidence': 0.85,
                        'bbox': [100, 100, 200, 150],
                        'age': 0
                    }
                ]
            }
        ]
        
        stats = {
            'frames_processed': 1,
            'total_frames': 100,
            'sample_rate': 10,
            'elapsed_time': 5.0,
            'fps': 0.2,
            'plates_detected': 1,
            'plates_recognized': 1,
            'unique_plates': 1
        }
        
        output_path = os.path.join(self.test_dir, 'test.json')
        export_json(results, output_path, stats)
        
        # Verify file exists and is valid JSON
        self.assertTrue(os.path.exists(output_path))
        
        with open(output_path, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(data['statistics']['frames_processed'], 1)
        self.assertEqual(data['statistics']['plates_detected'], 1)
        self.assertEqual(len(data['frames']), 1)
        self.assertEqual(data['frames'][0]['tracks'][0]['text'], 'ABC123')
    
    def test_export_json_empty_results(self):
        """Test JSON export with no detections."""
        results = []
        stats = {
            'frames_processed': 0,
            'total_frames': 0,
            'sample_rate': 1,
            'elapsed_time': 0.0,
            'fps': 0.0,
            'plates_detected': 0,
            'plates_recognized': 0,
            'unique_plates': 0
        }
        
        output_path = os.path.join(self.test_dir, 'empty.json')
        export_json(results, output_path, stats)
        
        with open(output_path, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data['frames']), 0)
        self.assertEqual(data['statistics']['plates_detected'], 0)
    
    def test_export_csv_basic(self):
        """Test basic CSV export with track data."""
        results = [
            {
                'frame': 0,
                'timestamp': 0.0,
                'tracks': [
                    {
                        'id': 1,
                        'text': 'ABC123',
                        'ocr_confidence': 0.95,
                        'detection_confidence': 0.85,
                        'bbox': [100, 100, 200, 150],
                        'age': 0
                    }
                ]
            },
            {
                'frame': 30,
                'timestamp': 1.0,
                'tracks': [
                    {
                        'id': 2,
                        'text': 'XYZ789',
                        'ocr_confidence': 0.90,
                        'detection_confidence': 0.80,
                        'bbox': [150, 120, 250, 170],
                        'age': 1
                    }
                ]
            }
        ]
        
        output_path = os.path.join(self.test_dir, 'test.csv')
        export_csv(results, output_path)
        
        # Verify file exists and has correct data
        self.assertTrue(os.path.exists(output_path))
        
        with open(output_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['track_id'], '1')
        self.assertEqual(rows[0]['text'], 'ABC123')
        self.assertEqual(rows[1]['track_id'], '2')
        self.assertEqual(rows[1]['text'], 'XYZ789')
    
    def test_export_csv_empty_text(self):
        """Test CSV export with tracks that have no recognized text."""
        results = [
            {
                'frame': 0,
                'timestamp': 0.0,
                'tracks': [
                    {
                        'id': 1,
                        'text': None,
                        'ocr_confidence': 0.0,
                        'detection_confidence': 0.75,
                        'bbox': [100, 100, 200, 150],
                        'age': 0
                    }
                ]
            }
        ]
        
        output_path = os.path.join(self.test_dir, 'empty_text.csv')
        export_csv(results, output_path)
        
        with open(output_path, 'r', newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['text'], '')  # None becomes empty string
        self.assertEqual(rows[0]['ocr_confidence'], '0.0')


class TestArgumentParsing(unittest.TestCase):
    """Test command-line argument parsing."""
    
    def test_parse_args_required_only(self):
        """Test parsing with only required arguments."""
        test_args = ['--input', 'video.mp4', '--output', 'output.mp4']
        
        with patch('sys.argv', ['process_video.py'] + test_args):
            args = parse_args()
        
        self.assertEqual(args.input, 'video.mp4')
        self.assertEqual(args.output, 'output.mp4')
        self.assertEqual(args.sample_rate, 1)  # Default
        self.assertFalse(args.no_video)  # Default
    
    def test_parse_args_all_options(self):
        """Test parsing with all available options."""
        test_args = [
            '--input', 'video.mp4',
            '--output', 'output.mp4',
            '--config', 'custom_config.yaml',
            '--sample-rate', '5',
            '--no-video',
            '--export-json', 'results.json',
            '--export-csv', 'data.csv',
            '--show-track-id',
            '--show-confidence'
        ]
        
        with patch('sys.argv', ['process_video.py'] + test_args):
            args = parse_args()
        
        self.assertEqual(args.input, 'video.mp4')
        self.assertEqual(args.output, 'output.mp4')
        self.assertEqual(args.config, 'custom_config.yaml')
        self.assertEqual(args.sample_rate, 5)
        self.assertTrue(args.no_video)
        self.assertEqual(args.export_json, 'results.json')
        self.assertEqual(args.export_csv, 'data.csv')
        self.assertTrue(args.show_track_id)
        self.assertTrue(args.show_confidence)


class TestVideoProcessingIntegration(unittest.TestCase):
    """Integration tests for complete video processing pipeline."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """Clean up test environment."""
        shutil.rmtree(self.test_dir)
    
    @patch('scripts.process_video.ALPRPipeline')
    @patch('scripts.process_video.VideoReader')
    @patch('scripts.process_video.VideoWriter')
    def test_fps_calculation_with_sampling(self, mock_writer, mock_reader, mock_pipeline):
        """Test that output FPS is correctly adjusted for frame sampling."""
        # Mock VideoReader
        mock_reader_instance = MagicMock()
        mock_reader_instance.fps = 30.0
        mock_reader_instance.width = 1920
        mock_reader_instance.height = 1080
        mock_reader_instance.total_frames = 300  # Add total_frames
        mock_reader_instance.read_frames.return_value = []
        mock_reader.return_value = mock_reader_instance
        
        # Mock VideoWriter to capture FPS
        mock_writer_instance = MagicMock()
        mock_writer.return_value = mock_writer_instance
        
        # Mock pipeline
        mock_pipeline_instance = MagicMock()
        mock_pipeline.return_value = mock_pipeline_instance
        
        # Import and run process_video function
        from scripts.process_video import process_video
        
        # Create mock args
        class MockArgs:
            input = 'test.mp4'
            output = 'output.mp4'
            config = 'configs/pipeline_config.yaml'
            sample_rate = 10
            no_video = False
            export_json = None
            export_csv = None
            show_track_id = False
            show_confidence = False
        
        # Process video
        with patch('builtins.print'):  # Suppress print statements
            process_video(MockArgs())
        
        # Verify VideoWriter was called with adjusted FPS
        mock_writer.assert_called_once()
        call_args = mock_writer.call_args[0]
        output_fps = call_args[1]
        
        # FPS should be original_fps / sample_rate = 30 / 10 = 3.0
        self.assertEqual(output_fps, 3.0)


class TestErrorHandling(unittest.TestCase):
    """Test error handling in video processing."""
    
    @patch('scripts.process_video.VideoReader')
    def test_invalid_video_path(self, mock_reader):
        """Test handling of invalid video file path."""
        mock_reader.side_effect = FileNotFoundError("Video file not found")
        
        from scripts.process_video import process_video
        
        class MockArgs:
            input = 'nonexistent.mp4'
            output = 'output.mp4'
            config = 'configs/pipeline_config.yaml'
            sample_rate = 1
            no_video = False
            export_json = None
            export_csv = None
            show_track_id = False
            show_confidence = False
        
        # Should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            process_video(MockArgs())
    
    @patch('scripts.process_video.ALPRPipeline')
    def test_invalid_config_path(self, mock_pipeline):
        """Test handling of invalid configuration file."""
        mock_pipeline.side_effect = FileNotFoundError("Config not found")
        
        from scripts.process_video import process_video
        
        class MockArgs:
            input = 'test.mp4'
            output = 'output.mp4'
            config = 'nonexistent.yaml'
            sample_rate = 1
            no_video = False
            export_json = None
            export_csv = None
            show_track_id = False
            show_confidence = False
        
        # Should raise FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            process_video(MockArgs())


def _process_video_args(tmp_path, **overrides):
    from types import SimpleNamespace

    defaults = dict(
        input=str(tmp_path / "in.mp4"),
        output=None,
        config="configs/pipeline_config.yaml",
        sample_rate=5,
        no_video=True,
        export_json=str(tmp_path / "plates.json"),
        export_csv=str(tmp_path / "plates.csv"),
        show_track_id=True,
        show_confidence=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_process_video_sampling_snapshots_and_stats(tmp_path):
    """Detailed CLI records follow sampled indices, timing, rounding and mutation rules."""
    from unittest.mock import MagicMock, patch

    from src.tracking.tracker import PlateTrack

    frames = [np.full((120, 160, 3), value, dtype=np.uint8) for value in (10, 20, 30)]
    track_one = PlateTrack(1, (10, 20, 50, 60), 0.8044)
    track_one.update_text("12ABC345", 0.8126)
    track_one.age = 2
    track_two = PlateTrack(2, (70, 30, 110, 70), 0.7777)
    track_two.update_text(None, 0.99)
    track_three = PlateTrack(3, (5, 5, 25, 25), 0.8)
    track_three.update_text("99XYZ999", 0.5)
    track_three.is_active = False

    calls = [0]

    def process_frame(frame):
        calls[0] += 1
        if calls[0] == 1:
            return {1: track_one, 2: track_two, 3: track_three}
        if calls[0] == 2:
            track_one.update_text("12ABC346", 0.5004)
            track_one.bbox = (11, 21, 51, 61)
            track_one.age = 3
            track_two.update_text("", 0.6606)
            track_two.age = 1
            return {1: track_one, 2: track_two}
        track_one.is_active = False
        track_two.is_active = False
        return {1: track_one, 2: track_two}

    pipeline = MagicMock()
    pipeline.process_frame.side_effect = process_frame
    reader = MagicMock()
    reader.fps = 10.0
    reader.width = 160
    reader.height = 120
    reader.total_frames = 20
    reader.read_frames.return_value = [
        (0, frames[0]),
        (5, frames[1]),
        (10, frames[2]),
    ]
    args = _process_video_args(tmp_path, sample_rate=5)

    from scripts.process_video import process_video

    with patch("scripts.process_video.ALPRPipeline", return_value=pipeline), \
         patch("scripts.process_video.VideoReader", return_value=reader), \
         patch(
             "scripts.process_video.time",
             MagicMock(time=MagicMock(side_effect=[100.0, 100.5])),
         ):
        stats = process_video(args)

    reader.read_frames.assert_called_once_with(5)
    reader.release.assert_called_once()
    payload = json.loads((tmp_path / "plates.json").read_text(encoding="utf-8"))
    assert payload["frames"] == [
        {
            "frame": 0,
            "timestamp": 0.0,
            "tracks": [
                {
                    "id": 1,
                    "text": "12ABC345",
                    "ocr_confidence": 0.813,
                    "detection_confidence": 0.804,
                    "bbox": [10, 20, 50, 60],
                    "age": 2,
                },
                {
                    "id": 2,
                    "text": None,
                    "ocr_confidence": 0.0,
                    "detection_confidence": 0.778,
                    "bbox": [70, 30, 110, 70],
                    "age": 0,
                },
            ],
        },
        {
            "frame": 5,
            "timestamp": 0.5,
            "tracks": [
                {
                    "id": 1,
                    "text": "12ABC346",
                    "ocr_confidence": 0.5,
                    "detection_confidence": 0.804,
                    "bbox": [11, 21, 51, 61],
                    "age": 3,
                },
                {
                    "id": 2,
                    "text": "",
                    "ocr_confidence": 0.0,
                    "detection_confidence": 0.778,
                    "bbox": [70, 30, 110, 70],
                    "age": 1,
                },
            ],
        },
        {"frame": 10, "timestamp": 1.0, "tracks": []},
    ]
    assert list(payload["frames"][0]["tracks"][0]) == [
        "id",
        "text",
        "ocr_confidence",
        "detection_confidence",
        "bbox",
        "age",
    ]
    assert list(payload["statistics"]) == [
        "frames_processed",
        "total_frames",
        "sample_rate",
        "elapsed_time",
        "fps",
        "plates_detected",
        "plates_recognized",
        "unique_plates",
    ]
    assert stats["frames_processed"] == 3
    assert stats["total_frames"] == 20
    assert stats["sample_rate"] == 5
    assert stats["elapsed_time"] == 0.5
    assert stats["fps"] == 6.0
    assert stats["plates_detected"] == 4
    assert stats["plates_recognized"] == 3
    assert stats["unique_plates"] == 2
    assert stats == payload["statistics"]
    assert (tmp_path / "plates.csv").read_bytes().decode("utf-8") == (
        "frame,timestamp,track_id,text,ocr_confidence,detection_confidence,"
        "x1,y1,x2,y2,age\r\n"
        "0,0.00,1,12ABC345,0.813,0.804,10,20,50,60,2\r\n"
        "0,0.00,2,,0.0,0.778,70,30,110,70,0\r\n"
        "5,0.50,1,12ABC346,0.5,0.804,11,21,51,61,3\r\n"
        "5,0.50,2,,0.0,0.778,70,30,110,70,1\r\n"
    )


def test_process_video_interrupted_writer_keeps_recorded_row(tmp_path):
    """KeyboardInterrupt during writing exports the current row without counting it processed."""
    from unittest.mock import MagicMock, patch

    from src.tracking.tracker import PlateTrack

    frames = [np.full((120, 160, 3), value, dtype=np.uint8) for value in (10, 20)]
    track = PlateTrack(1, (10, 20, 50, 60), 0.8)
    track.update_text("12ABC345", 0.9)
    second_track = PlateTrack(1, (12, 22, 52, 62), 0.8)
    second_track.update_text("99XYZ999", 0.7)

    pipeline = MagicMock()
    pipeline.process_frame.side_effect = [{1: track}, {1: second_track}]
    reader = MagicMock()
    reader.fps = 10.0
    reader.width = 160
    reader.height = 120
    reader.total_frames = 2
    reader.read_frames.return_value = [(0, frames[0]), (1, frames[1])]
    writer = MagicMock()
    writer.write_frame.side_effect = [None, KeyboardInterrupt()]
    args = _process_video_args(
        tmp_path,
        output=str(tmp_path / "out.mp4"),
        sample_rate=1,
        no_video=False,
    )

    from scripts.process_video import process_video

    with patch("scripts.process_video.ALPRPipeline", return_value=pipeline), \
         patch("scripts.process_video.VideoReader", return_value=reader), \
         patch("scripts.process_video.VideoWriter", return_value=writer) as writer_cls, \
         patch(
             "scripts.process_video.time",
             MagicMock(time=MagicMock(side_effect=[100.0, 100.5])),
         ):
        stats = process_video(args)

    writer_cls.assert_called_once_with(str(tmp_path / "out.mp4"), 10.0, 160, 120)
    assert writer.write_frame.call_count == 2
    reader.release.assert_called_once()
    writer.release.assert_called_once()
    assert stats["frames_processed"] == 1
    assert stats["total_frames"] == 2
    assert stats["sample_rate"] == 1
    assert stats["plates_detected"] == 2
    assert stats["plates_recognized"] == 2
    assert stats["unique_plates"] == 2
    assert stats["elapsed_time"] == 0.5
    assert stats["fps"] == 2.0
    payload = json.loads((tmp_path / "plates.json").read_text(encoding="utf-8"))
    assert payload["frames"] == [
        {
            "frame": 0,
            "timestamp": 0.0,
            "tracks": [
                {
                    "id": 1,
                    "text": "12ABC345",
                    "ocr_confidence": 0.9,
                    "detection_confidence": 0.8,
                    "bbox": [10, 20, 50, 60],
                    "age": 0,
                }
            ],
        },
        {
            "frame": 1,
            "timestamp": 0.1,
            "tracks": [
                {
                    "id": 1,
                    "text": "99XYZ999",
                    "ocr_confidence": 0.7,
                    "detection_confidence": 0.8,
                    "bbox": [12, 22, 52, 62],
                    "age": 0,
                }
            ],
        },
    ]
    assert (tmp_path / "plates.csv").read_bytes().decode("utf-8") == (
        "frame,timestamp,track_id,text,ocr_confidence,detection_confidence,"
        "x1,y1,x2,y2,age\r\n"
        "0,0.00,1,12ABC345,0.9,0.8,10,20,50,60,0\r\n"
        "1,0.10,1,99XYZ999,0.7,0.8,12,22,52,62,0\r\n"
    )


def run_tests():
    """Run all tests and return results."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestVideoProcessingExports))
    suite.addTests(loader.loadTestsFromTestCase(TestArgumentParsing))
    suite.addTests(loader.loadTestsFromTestCase(TestVideoProcessingIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorHandling))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    result = run_tests()
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)
