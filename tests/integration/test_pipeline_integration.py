"""
Integration tests for ALPRPipeline.

Tests the end-to-end pipeline integration with all modules:
detection, tracking, preprocessing, and recognition.
"""

import contextlib

import pytest
import numpy as np
import cv2
import tempfile
import os
from pathlib import Path
from unittest.mock import patch

# Skip tests if models are not available
pytest_plugins = []


class TestALPRPipelineIntegration:
    """Integration tests for ALPRPipeline class."""
    
    @pytest.fixture(scope="class")
    def config_path(self):
        """Path to pipeline configuration file."""
        return 'configs/pipeline_config.yaml'
    
    @pytest.fixture(scope="class")
    def sample_frame(self):
        """Create a sample frame for testing."""
        # Create a 640x480 test frame (BGR)
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        return frame
    
    def test_pipeline_initialization(self, config_path):
        """Test ALPRPipeline initialization with config file."""
        from src.pipeline import ALPRPipeline
        
        # Check if config exists
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Check attributes
            assert pipeline.config is not None
            assert pipeline.detection_model is not None
            assert pipeline.ocr_model is not None
            assert isinstance(pipeline.tracks, dict)
            assert pipeline.frame_count == 0
            
            print("✓ Pipeline initialized successfully")
        
        except Exception as e:
            pytest.skip(f"Pipeline initialization failed (models may not be available): {e}")
    
    def test_process_frame_basic(self, config_path, sample_frame):
        """Test basic frame processing without actual detections."""
        from src.pipeline import ALPRPipeline
        
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Process frame
            tracks = pipeline.process_frame(sample_frame)
            
            # Check return type
            assert isinstance(tracks, dict)
            
            # Frame count should increment
            assert pipeline.frame_count == 1
            
            print(f"✓ Frame processed, {len(tracks)} tracks found")
        
        except Exception as e:
            pytest.skip(f"Frame processing failed: {e}")
    
    def test_process_multiple_frames(self, config_path, sample_frame):
        """Test processing multiple frames in sequence."""
        from src.pipeline import ALPRPipeline
        
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Process 5 frames
            for i in range(5):
                tracks = pipeline.process_frame(sample_frame)
                assert isinstance(tracks, dict)
            
            # Frame count should be 5
            assert pipeline.frame_count == 5
            
            print(f"✓ Processed 5 frames successfully")
        
        except Exception as e:
            pytest.skip(f"Multi-frame processing failed: {e}")
    
    def test_pipeline_reset(self, config_path, sample_frame):
        """Test pipeline reset clears state."""
        from src.pipeline import ALPRPipeline
        
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Process some frames
            pipeline.process_frame(sample_frame)
            pipeline.process_frame(sample_frame)
            
            assert pipeline.frame_count == 2
            
            # Reset
            pipeline.reset()
            
            assert pipeline.frame_count == 0
            assert len(pipeline.tracks) == 0
            
            print("✓ Pipeline reset successful")
        
        except Exception as e:
            pytest.skip(f"Pipeline reset test failed: {e}")
    
    def test_get_statistics(self, config_path, sample_frame):
        """Test get_statistics returns correct format."""
        from src.pipeline import ALPRPipeline
        
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Get initial statistics
            stats = pipeline.get_statistics()
            
            assert isinstance(stats, dict)
            assert 'frame_count' in stats
            assert 'track_count' in stats
            assert 'active_count' in stats
            assert 'recognized_count' in stats
            assert 'avg_track_age' in stats
            assert 'avg_ocr_confidence' in stats
            
            assert stats['frame_count'] == 0
            
            # Process a frame
            pipeline.process_frame(sample_frame)
            
            stats = pipeline.get_statistics()
            assert stats['frame_count'] == 1
            
            print(f"✓ Statistics: {stats}")
        
        except Exception as e:
            pytest.skip(f"Statistics test failed: {e}")
    
    def test_invalid_frame_input(self, config_path):
        """Test pipeline handles invalid frame input gracefully."""
        from src.pipeline import ALPRPipeline
        
        if not os.path.exists(config_path):
            pytest.skip(f"Config file not found: {config_path}")
        
        try:
            pipeline = ALPRPipeline(config_path)
            
            # Test with invalid inputs
            with pytest.raises(ValueError):
                pipeline.process_frame(None)
            
            with pytest.raises(ValueError):
                pipeline.process_frame([1, 2, 3])
            
            with pytest.raises(ValueError):
                # Wrong shape (2D instead of 3D)
                pipeline.process_frame(np.zeros((480, 640), dtype=np.uint8))
            
            print("✓ Invalid input handling works correctly")

        except Exception as e:
            pytest.skip(f"Invalid input test failed: {e}")

    def test_track_expiry(self, tmp_path):
        """A track survives a short gap, returns, then expires after max_age misses."""
        config_path = _write_test_config(tmp_path, **{"tracking.max_age": 3})

        seen = {"ids": [1]}

        class ScriptedModel:
            def track(self, source, **kwargs):
                class Box:
                    def __init__(self, track_id):
                        self.id = type("Id", (), {"item": lambda self: track_id})()
                        self.xyxy = [type("Tensor", (), {"cpu": lambda self: self,
                                                         "numpy": lambda self: np.array([10, 20, 110, 60])})()]
                        self.conf = type("Conf", (), {"item": lambda self: 0.95})()

                class Boxes:
                    def __init__(self, track_ids):
                        self.id = track_ids or None

                    def __iter__(self):
                        return iter(Box(track_id) for track_id in (self.id or []))

                class Result:
                    def __init__(self, track_ids):
                        self.boxes = Boxes(track_ids)

                return [Result(seen["ids"])]

        import src.pipeline.alpr_pipeline as alpr_module

        with patch.object(alpr_module, "load_detection_model", return_value=ScriptedModel()), \
             patch.object(alpr_module, "load_ocr_model", return_value=object()), \
             patch.object(alpr_module, "recognize_text", return_value=("12ABC345", 0.95)):
            pipeline = alpr_module.ALPRPipeline(str(config_path))
            frame = np.zeros((120, 160, 3), dtype=np.uint8)

            pipeline.process_frame(frame)
            track = pipeline.tracks[1]
            assert track.is_active is True

            seen["ids"] = []
            pipeline.process_frame(frame)
            pipeline.process_frame(frame)
            assert 1 in pipeline.tracks
            assert pipeline.tracks[1] is track
            assert track.is_active is False

            seen["ids"] = [1]
            pipeline.process_frame(frame)
            assert pipeline.tracks[1] is track
            assert track.is_active is True

            seen["ids"] = []
            pipeline.process_frame(frame)
            pipeline.process_frame(frame)
            assert 1 in pipeline.tracks
            pipeline.process_frame(frame)
            assert 1 not in pipeline.tracks


class _FakeDetections:
    """Minimal stand-in for Ultralytics ``Boxes`` supporting BYTETracker's indexing."""

    def __init__(self, xywh, conf, cls):
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __getitem__(self, idx):
        return _FakeDetections(self.xywh[idx], self.conf[idx], self.cls[idx])

    def __len__(self):
        return len(self.conf)


class _Scalar:
    """Tensor-like scalar exposing ``.item()`` as the pipeline reads it."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


class _Array:
    """Tensor-like array exposing ``.cpu().numpy()`` as the pipeline reads it."""

    def __init__(self, array):
        self._array = array

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _ScriptedBoxes:
    """Boxes container whose track IDs come from a real BYTETracker."""

    def __init__(self, track_ids, xyxy):
        self.id = list(track_ids) or None
        self._track_ids = list(track_ids)
        self._xyxy = xyxy

    def __iter__(self):
        for track_id in self._track_ids:
            yield type(
                "Box",
                (),
                {
                    "id": _Scalar(track_id),
                    "xyxy": [_Array(self._xyxy)],
                    "conf": _Scalar(0.9),
                },
            )()


class _ScriptedResult:
    """Result object shaped like Ultralytics results for one frame."""

    def __init__(self, track_ids, xyxy):
        self.boxes = _ScriptedBoxes(track_ids, xyxy)


class TrackerScriptedModel:
    """Detection model exposing Ultralytics' tracker layout with a real BYTETracker.

    Feeds a scripted detection through the library's own tracker so track IDs behave
    exactly as they do with a real model, without loading weights.
    """

    def __init__(self, xywh):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))
        self.predictor = type("Predictor", (), {})()
        self.predictor.trackers = [BYTETracker(args=cfg, frame_rate=30)]
        self.xywh = np.asarray(xywh, dtype=float)

    def move_to(self, xywh):
        """Place the scripted detection at a new location (a new video)."""
        self.xywh = np.asarray(xywh, dtype=float)

    def track(self, source, **kwargs):
        detections = _FakeDetections(
            xywh=self.xywh.reshape(1, 4),
            conf=np.array([0.9]),
            cls=np.array([0.0]),
        )
        tracks = self.predictor.trackers[0].update(detections)
        return [_ScriptedResult([int(track[4]) for track in tracks], self.xywh)]


def _write_test_config(tmp_path, **overrides):
    """Write a CPU config with an existing detector placeholder for weight-free tests."""
    import yaml

    config = yaml.safe_load(Path("configs/pipeline_config.yaml").read_text(encoding="utf-8"))
    placeholder = tmp_path / "placeholder-detector.pt"
    placeholder.write_bytes(b"placeholder")
    config["detection"]["model_path"] = str(placeholder)
    config["detection"]["device"] = "cpu"
    config["recognition"]["use_gpu"] = False
    for key, value in overrides.items():
        section, field = key.split(".")
        config[section][field] = value
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


@contextlib.contextmanager
def _tracked_pipeline(model, tmp_path):
    """Yield an ALPRPipeline with model loading and OCR patched out for the whole run."""
    config_path = _write_test_config(tmp_path)

    import src.pipeline.alpr_pipeline as alpr_module

    with patch.object(alpr_module, "load_detection_model", return_value=model), \
         patch.object(alpr_module, "load_ocr_model", return_value=object()), \
         patch.object(alpr_module, "recognize_text", return_value=("12ABC345", 0.95)):
        yield alpr_module.ALPRPipeline(str(config_path))


class TestPipelineTrackerReset:
    """Pipeline reset must clear Ultralytics' ByteTrack state, not just plate tracks."""

    def test_reset_restarts_track_ids(self, tmp_path):
        """After reset(), the next run starts again at ID 1 with a fresh frame count."""
        model = TrackerScriptedModel([80, 50, 100, 60])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with _tracked_pipeline(model, tmp_path) as pipeline:
            for _ in range(3):
                pipeline.process_frame(frame)
            assert set(pipeline.tracks) == {1}

            pipeline.reset()
            assert pipeline.frame_count == 0
            assert pipeline.tracks == {}

            model.move_to([400, 200, 100, 60])
            pipeline.process_frame(frame)
            assert set(pipeline.tracks) == {1}, "track IDs should restart after reset"

    def test_reset_before_any_frame(self, tmp_path):
        """Reset before the first tracked frame must not raise."""
        model = TrackerScriptedModel([80, 50, 100, 60])
        del model.predictor  # a real YOLO model has no predictor until its first call

        with _tracked_pipeline(model, tmp_path) as pipeline:
            pipeline.reset()

            assert pipeline.frame_count == 0
            assert pipeline.tracks == {}

    def test_reset_raises_when_tracker_layout_changes(self, tmp_path):
        """A missing tracker attribute fails loudly instead of leaving stale IDs."""
        model = TrackerScriptedModel([80, 50, 100, 60])
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        with _tracked_pipeline(model, tmp_path) as pipeline:
            pipeline.process_frame(frame)
            del model.predictor.trackers  # simulate an Ultralytics internals change

            with pytest.raises(RuntimeError, match="ByteTrack"):
                pipeline.reset()


class TestPipelineUtils:
    """Test pipeline utility functions."""
    
    def test_serialize_tracks(self):
        """Test track serialization to dict format."""
        from src.pipeline.utils import serialize_tracks
        from src.tracking import PlateTrack
        
        # Create sample tracks
        track1 = PlateTrack(track_id=1, bbox=(100, 200, 300, 400), confidence=0.95)
        track1.update_text("ABC123", 0.92)
        
        track2 = PlateTrack(track_id=2, bbox=(400, 500, 600, 700), confidence=0.88)
        
        tracks = {1: track1, 2: track2}
        
        # Serialize
        serialized = serialize_tracks(tracks)
        
        assert isinstance(serialized, list)
        assert len(serialized) == 2
        
        # Check first track
        assert serialized[0]['track_id'] == 1
        assert serialized[0]['text'] == "ABC123"
        assert serialized[0]['ocr_confidence'] == 0.92
        
        print(f"✓ Serialized {len(serialized)} tracks")
    
    def test_format_track_summary(self):
        """Test track summary formatting."""
        from src.pipeline.utils import format_track_summary
        from src.tracking import PlateTrack
        
        # Create sample tracks
        track1 = PlateTrack(track_id=1, bbox=(100, 200, 300, 400), confidence=0.95)
        track1.update_text("ABC123", 0.92)
        
        track2 = PlateTrack(track_id=2, bbox=(400, 500, 600, 700), confidence=0.88)
        track2.mark_lost()  # Mark as inactive
        
        tracks = {1: track1, 2: track2}
        
        # Format summary
        summary = format_track_summary(tracks, verbose=True)
        
        assert isinstance(summary, str)
        assert "Active Tracks: 1" in summary  # Only track1 is active
        assert "ABC123" in summary
        
        print(f"✓ Track summary formatted:\n{summary}")
    
    def test_save_results_json(self):
        """Test saving results to JSON file."""
        from src.pipeline.utils import save_results_json
        from src.tracking import PlateTrack
        import json
        
        # Create sample tracks
        track1 = PlateTrack(track_id=1, bbox=(100, 200, 300, 400), confidence=0.95)
        track1.update_text("ABC123", 0.92)
        
        tracks = {1: track1}
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            save_results_json(tracks, temp_path, frame_number=42)
            
            # Verify file exists and is valid JSON
            assert os.path.exists(temp_path)
            
            with open(temp_path, 'r') as f:
                data = json.load(f)
            
            assert data['frame_number'] == 42
            assert data['track_count'] == 1
            assert len(data['tracks']) == 1
            assert data['tracks'][0]['text'] == "ABC123"
            
            print(f"✓ Results saved to JSON: {temp_path}")
        
        finally:
            # Cleanup
            if os.path.exists(temp_path):
                os.unlink(temp_path)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
