"""Single-image detection endpoint for the ALPR server."""

import base64
import io
from typing import TypedDict

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError

from server.models import ModelHost
from src.detection.model import detect_plates
from src.detection.utils import crop_detections, draw_bounding_boxes
from src.recognition.model import recognize_text

router = APIRouter(prefix="/api/images")

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
MAX_IMAGE_BYTES = 20_000_000
MAX_IMAGE_PIXELS = 16_000_000

Detection = tuple[int, int, int, int, float]


class PlateRow(TypedDict):
    """One recognized plate in the image response."""

    text: str
    confidence: float
    bbox: list[int]


class ImagePayload(TypedDict):
    """Successful single-image detection response."""

    plates: list[PlateRow]
    annotated_png: str


class ImageInputError(Exception):
    """Reject one uploaded image with an HTTP status and user-facing detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def decode_image(data: bytes) -> np.ndarray:
    """Validate a still PNG, JPEG or WebP upload and return a BGR image array."""
    if not data:
        raise ImageInputError(422, "Image is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise ImageInputError(415, "Unsupported image format; use PNG, JPEG or WebP")
            if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) > 1:
                raise ImageInputError(422, "Animated images are not supported")
            width, height = image.size
            if max(1, width) * max(1, height) > MAX_IMAGE_PIXELS:
                raise ImageInputError(413, "Image exceeds 16 megapixel limit")
            image.load()
            upright = ImageOps.exif_transpose(image)
            try:
                rgb = np.asarray(upright.convert("RGB"), dtype=np.uint8)
            finally:
                if upright is not image:
                    upright.close()
    except ImageInputError:
        raise
    except Image.DecompressionBombError:
        raise ImageInputError(413, "Image exceeds 16 megapixel limit") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise ImageInputError(422, "Image cannot be decoded") from None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def read_plates(
    frame: np.ndarray, host: ModelHost
) -> tuple[list[Detection], list[PlateRow], list[str]]:
    """Run dedicated detection and shared OCR on one BGR image.

    The caller must hold the shared inference lock. Returns the detections,
    the recognized plate rows and drawing labels aligned with detections.
    """
    config = host.base_config
    detection = config.get("detection", {})
    detections = detect_plates(
        frame,
        host.image_detector,
        conf_threshold=detection.get("confidence_threshold", 0.25),
        iou_threshold=detection.get("iou_threshold", 0.45),
    )
    recognition = config.get("recognition", {})
    preprocessing = config.get("preprocessing", {})
    enable_enhancement = preprocessing.get("enable_enhancement", False)
    plates: list[PlateRow] = []
    labels: list[str] = []
    for detection_item, crop in zip(detections, crop_detections(frame, detections)):
        if crop.size == 0:
            labels.append("")
            continue
        text, confidence = recognize_text(
            preprocessed_image=crop,
            ocr_model=host.ocr_model,
            config=recognition,
            enable_adaptive_preprocessing=enable_enhancement,
            preprocessing_config=preprocessing,
        )
        labels.append(text or "")
        if not text:
            continue
        x1, y1, x2, y2, _ = detection_item
        plates.append(
            {
                "text": text,
                "confidence": confidence,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            }
        )
    return detections, plates, labels


def render_response(
    frame: np.ndarray,
    detections: list[Detection],
    plates: list[PlateRow],
    labels: list[str],
) -> ImagePayload:
    """Draw aligned labels and encode the annotated image as a base64 PNG."""
    annotated = draw_bounding_boxes(
        frame, detections, show_confidence=False, text_labels=labels
    )
    ok, encoded = cv2.imencode(".png", annotated)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode annotated image")
    return {
        "plates": plates,
        "annotated_png": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }


BUSY_RESPONSE = {
    "code": "inference_busy",
    "detail": "Models are busy. Try again shortly.",
}


@router.post("", response_model=None)
def detect_image(
    request: Request, file: UploadFile = File(...)
) -> ImagePayload | JSONResponse:
    """Recognize plates in one uploaded image and return an annotated PNG."""
    manager = request.app.state.job_manager
    if not manager.try_acquire_image():
        return JSONResponse(status_code=409, content=BUSY_RESPONSE)
    host = request.app.state.model_host
    try:
        data = file.file.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
        try:
            frame = decode_image(data)
        except ImageInputError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
        detections, plates, labels = read_plates(frame, host)
    finally:
        host.lock.release()
    return render_response(frame, detections, plates, labels)
