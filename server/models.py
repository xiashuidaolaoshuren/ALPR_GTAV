"""One-time model loading and ownership for the ALPR server."""

import copy
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from src.detection.model import load_detection_model
from src.pipeline.alpr_pipeline import ALPRPipeline

from server.encode import ffmpeg_available

DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "pipeline_config.yaml"
)


def _normalize_device(value: Any, label: str) -> str:
    """Normalize a Torch or Paddle device value for reporting."""
    if value is None:
        raise RuntimeError(f"Cannot determine {label} device")
    text = str(value).strip().lower()
    if text.startswith("cuda") or text.startswith("gpu"):
        return "cuda"
    if text == "cpu":
        return "cpu"
    raise RuntimeError(f"Cannot determine {label} device from {value!r}")


class ModelHost:
    """Loaded models shared by video jobs and single-image requests."""

    def __init__(
        self,
        pipeline: ALPRPipeline,
        image_detector: Any,
        *,
        requested_device: str,
        base_config: Dict[str, Any],
        lock: Optional[threading.Lock] = None,
        ffmpeg: bool = False,
    ) -> None:
        """Store the shared pipeline, image detector, config and inference lock."""
        self.pipeline = pipeline
        self.image_detector = image_detector
        self.requested_device = requested_device
        self.base_config = base_config
        self.lock = lock or threading.Lock()
        self.ffmpeg_available = ffmpeg

    @property
    def video_detector(self) -> Any:
        """The pipeline's tracking detector."""
        return self.pipeline.detection_model

    @property
    def ocr_model(self) -> Any:
        """The OCR model shared by video and image inference."""
        return self.pipeline.ocr_model

    @property
    def ocr_device(self) -> Optional[str]:
        """The device the OCR loader selected, when reported."""
        return self.pipeline.ocr_device

    def report_devices(self) -> Dict[str, Any]:
        """Report actual detector and OCR placement, with fallback warnings."""
        detection = _normalize_device(self.video_detector.device, "detection")
        image = _normalize_device(self.image_detector.device, "image detection")
        if detection != image:
            raise RuntimeError(
                "Detection and image detectors reported different devices: "
                f"{detection!r} != {image!r}"
            )
        if detection != self.requested_device:
            raise RuntimeError(
                f"Detection device {detection!r} does not match requested "
                f"{self.requested_device!r}"
            )
        ocr = _normalize_device(self.ocr_device, "OCR")
        warnings = []
        if self.requested_device == "cuda" and ocr == "cpu":
            warnings.append("OCR fell back to CPU; detection is using CUDA.")
        return {
            "devices": {"detection": detection, "ocr": ocr},
            "warnings": warnings,
        }

    @classmethod
    def load(
        cls, device: str, config_path: str | Path = DEFAULT_CONFIG_PATH
    ) -> "ModelHost":
        """Load the pipeline, a separate image detector and shared OCR once.

        Args:
            device: Requested inference device, ``cpu`` or ``cuda``.
            config_path: Pipeline YAML configuration path.

        Returns:
            A host whose devices were verified by ``report_devices``.

        Raises:
            ValueError: If ``device`` is not ``cpu`` or ``cuda``.
            RuntimeError: If model loading or device verification fails.
        """
        if device not in {"cpu", "cuda"}:
            raise ValueError(f"Device must be 'cpu' or 'cuda', got {device!r}")
        pipeline = ALPRPipeline(str(config_path), device_override=device)
        detection_config = pipeline.config["detection"]
        image_detector = load_detection_model(
            model_path=detection_config["model_path"], device=device
        )
        host = cls(
            pipeline,
            image_detector,
            requested_device=device,
            base_config=copy.deepcopy(pipeline.config),
            ffmpeg=ffmpeg_available(),
        )
        host.report_devices()
        return host
