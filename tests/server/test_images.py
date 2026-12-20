"""Single-image detection endpoint tests."""

import base64
import io
import threading

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from server.app import create_app
from src.detection.utils import draw_bounding_boxes
from tests.server.helpers import wait_until
from tests.server.test_jobs_api import ApiEncoder, ApiHost, ApiPipeline, ApiReader, track


class FakeScalar:
    """Minimal tensor-like value exposing the cpu().numpy() boundary."""

    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        if self.value.size == 1:
            return self.value.item()
        return self.value


class FakeBox:
    """Minimal Ultralytics-style box used by detect_plates."""

    def __init__(self, detection):
        x1, y1, x2, y2, confidence = detection
        self.xyxy = [FakeScalar([x1, y1, x2, y2])]
        self.conf = [FakeScalar([confidence])]


class FakeResult:
    """Minimal prediction result carrying boxes or no boxes."""

    def __init__(self, detections):
        self.boxes = [FakeBox(item) for item in detections] or None


class FakeImageDetector:
    """Scripted image detector recording predictions and arguments."""

    def __init__(self, detections=()):
        self.detections = list(detections)
        self.calls = []

    def predict(self, frame, **kwargs):
        self.calls.append((frame.copy(), kwargs))
        return [FakeResult(self.detections)]


class FakeOCR:
    """Scripted PaddleOCR prediction boundary."""

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def predict(self, crop):
        self.calls.append(crop.copy())
        if self.responses:
            return self.responses.pop(0)
        return [{"rec_texts": [], "rec_scores": [], "rec_polys": []}]


class TrackedLock:
    """Real lock with optional gates around worker context-manager entry/exit."""

    def __init__(self, enter_permit=None, exit_permit=None):
        self._lock = threading.Lock()
        self.entered = threading.Event()
        self.exited = threading.Event()
        self.enter_permit = enter_permit
        self.exit_permit = exit_permit

    def __enter__(self):
        self.entered.set()
        if self.enter_permit is not None:
            assert self.enter_permit.wait(timeout=5)
        self._lock.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()
        self.exited.set()
        if self.exit_permit is not None:
            assert self.exit_permit.wait(timeout=5)
        return False

    def acquire(self, blocking=True):
        return self._lock.acquire(blocking=blocking)

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()


class GatedDetector(FakeImageDetector):
    """Image detector paused inside predict to simulate an in-flight request."""

    def __init__(self, detections=()):
        super().__init__(detections)
        self.started = threading.Event()
        self.permit = threading.Event()

    def predict(self, frame, **kwargs):
        self.calls.append((frame.copy(), kwargs))
        self.started.set()
        assert self.permit.wait(timeout=5)
        return [FakeResult(self.detections)]


class ImageHost(ApiHost):
    """HTTP test host exposing dedicated detector and shared OCR fakes."""

    def __init__(self, detector=None, ocr=None, pipeline=None):
        super().__init__(pipeline)
        self.image_detector = detector or FakeImageDetector()
        self.ocr_model = ocr or FakeOCR()


def png_bytes(width=32, height=24, color=(10, 20, 30)):
    """Encode a solid BGR test image as PNG."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = color
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def post_image(client, data, filename="shot.png", content_type="image/png"):
    """Submit one multipart image to the image endpoint."""
    return client.post(
        "/api/images",
        files={"file": (filename, data, content_type)},
    )


def decode_annotated(body):
    """Decode the base64 PNG from a successful image response."""
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(body["annotated_png"], validate=True), np.uint8),
        cv2.IMREAD_COLOR,
    )


def test_image_empty(tmp_path):
    """An image with no detections succeeds with an empty list and a PNG."""
    detector = FakeImageDetector()
    ocr = FakeOCR()
    host = ImageHost(detector=detector, ocr=ocr)
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(client, png_bytes(32, 24, (10, 20, 30)))

    assert response.status_code == 200
    body = response.json()
    assert body["plates"] == []
    annotated = decode_annotated(body)
    assert annotated is not None
    assert annotated.shape == (24, 32, 3)
    assert np.array_equal(annotated, np.full((24, 32, 3), (10, 20, 30), dtype=np.uint8))
    assert len(detector.calls) == 1
    frame, kwargs = detector.calls[0]
    assert frame.shape == (24, 32, 3)
    assert kwargs["conf"] == 0.25
    assert kwargs["iou"] == 0.45
    assert ocr.calls == []
    assert host.pipeline.frame_count == 0


def test_image_lock(tmp_path):
    """A held model lock returns busy before inference and failures release it."""
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        assert host.lock.acquire(blocking=False)
        try:
            busy = post_image(client, png_bytes())
        finally:
            host.lock.release()
        assert busy.status_code == 409
        assert busy.json() == {
            "code": "inference_busy",
            "detail": "Models are busy. Try again shortly.",
        }
        assert host.image_detector.calls == []
        assert not host.lock.locked()

        def boom(*args, **kwargs):
            raise RuntimeError("detector failed")

        original = host.image_detector.predict
        host.image_detector.predict = boom
        with pytest.raises(RuntimeError, match="detector failed"):
            post_image(client, png_bytes())
        assert not host.lock.locked()

        host.image_detector.predict = original
        retry = post_image(client, png_bytes())
        assert retry.status_code == 200
        assert len(host.image_detector.calls) == 1


def test_image_running_before_lock(tmp_path):
    """An image is refused while a claimed video has not yet acquired the lock."""
    enter_permit = threading.Event()
    lock = TrackedLock(enter_permit=enter_permit)
    host = ImageHost()
    host.lock = lock
    app = create_app(
        host,
        jobs_root=tmp_path / "jobs",
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    with TestClient(app) as client:
        manager = app.state.job_manager
        try:
            job = manager.submit(source, {}, source_filename="clip.mp4")
            assert lock.entered.wait(timeout=5)
            assert not lock.locked()
            assert manager.get(job.id).status == "running"

            busy = post_image(client, png_bytes())
            assert busy.status_code == 409
            assert busy.json()["code"] == "inference_busy"
            assert host.image_detector.calls == []
        finally:
            enter_permit.set()
        wait_until(lambda: manager.get(job.id).status == "done")
        assert post_image(client, png_bytes()).status_code == 200
        assert host.pipeline.reset_count == 1


def test_image_running_after_release(tmp_path):
    """An image is refused after the worker releases the lock but before commit."""
    exit_permit = threading.Event()
    lock = TrackedLock(exit_permit=exit_permit)
    host = ImageHost()
    host.lock = lock
    app = create_app(
        host,
        jobs_root=tmp_path / "jobs",
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    with TestClient(app) as client:
        manager = app.state.job_manager
        try:
            job = manager.submit(source, {}, source_filename="clip.mp4")
            assert lock.exited.wait(timeout=5)
            assert not lock.locked()
            assert manager.get(job.id).status == "running"

            busy = post_image(client, png_bytes())
            assert busy.status_code == 409
            assert busy.json()["code"] == "inference_busy"
            assert host.image_detector.calls == []
        finally:
            exit_permit.set()
        wait_until(lambda: manager.get(job.id).status == "done")
        assert post_image(client, png_bytes()).status_code == 200
        assert len(host.image_detector.calls) == 1


def test_image_running_image_first(tmp_path):
    """An image admitted first finishes before the worker starts the video."""
    detector = GatedDetector()
    lock = TrackedLock()
    host = ImageHost(detector=detector)
    host.lock = lock
    app = create_app(
        host,
        jobs_root=tmp_path / "jobs",
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    with TestClient(app) as client:
        manager = app.state.job_manager
        results = []

        def send():
            results.append(post_image(client, png_bytes()))

        worker = threading.Thread(target=send)
        worker.start()
        try:
            assert detector.started.wait(timeout=5)
            job = manager.submit(source, {}, source_filename="clip.mp4")
            assert lock.entered.wait(timeout=5)
            assert host.pipeline.frame_count == 0
            busy = post_image(client, png_bytes())
            assert busy.status_code == 409
        finally:
            detector.permit.set()
            worker.join(timeout=5)
        assert not worker.is_alive()
        assert results[0].status_code == 200
        assert len(detector.calls) == 1
        wait_until(lambda: manager.get(job.id).status == "done")
        assert host.pipeline.frame_count == 0
        assert host.pipeline.reset_count == 1
        assert post_image(client, png_bytes()).status_code == 200
        assert len(detector.calls) == 2


def animated_webp_bytes():
    """Create a two-frame animated WebP payload."""
    frames = [Image.new("RGB", (8, 8), color) for color in ((255, 0, 0), (0, 255, 0))]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="WEBP", save_all=True, append_images=frames[1:])
    return buffer.getvalue()


def bmp_bytes():
    """Create a valid image in an unsupported BMP format."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (255, 0, 0)).save(buffer, format="BMP")
    return buffer.getvalue()


@pytest.mark.parametrize(
    "data, status",
    [
        (b"", 422),
        (b"not an image", 422),
        (bmp_bytes(), 415),
        (animated_webp_bytes(), 422),
    ],
    ids=["empty", "malformed", "unsupported", "animated"],
)
def test_image_invalid(tmp_path, data, status):
    """Invalid image inputs are rejected before detector inference."""
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(client, data, filename="invalid.png")
        missing = client.post("/api/images")

    assert response.status_code == status
    assert missing.status_code == 422
    assert host.image_detector.calls == []
    assert not host.lock.locked()


def test_image_bytes(tmp_path, monkeypatch):
    """Uploads larger than the byte cap are refused before decoding."""
    payload = png_bytes()
    limit = len(payload) + 8
    from server.routes import images

    monkeypatch.setattr(images, "MAX_IMAGE_BYTES", limit, raising=False)
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        over = post_image(client, payload + b"\0" * (limit - len(payload) + 1))
        assert over.status_code == 413
        assert host.image_detector.calls == []
        assert not host.lock.locked()

        exact = post_image(client, payload + b"\0" * (limit - len(payload)))
        assert exact.status_code == 200
        assert len(host.image_detector.calls) == 1


def test_image_pixels(tmp_path, monkeypatch):
    """Small compressed files over the pixel cap are refused before decoding."""
    from server.routes import images

    monkeypatch.setattr(images, "MAX_IMAGE_PIXELS", 8 * 8, raising=False)
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        over = post_image(client, png_bytes(9, 8))
        assert over.status_code == 413
        assert host.image_detector.calls == []
        assert not host.lock.locked()

        exact = post_image(client, png_bytes(8, 8))
        assert exact.status_code == 200
        assert len(host.image_detector.calls) == 1


def test_image_pixel_bomb(tmp_path, monkeypatch):
    """Pillow's decompression-bomb error becomes a 413 without holding the lock."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(client, png_bytes(8, 8))

    assert response.status_code == 413
    assert host.image_detector.calls == []
    assert not host.lock.locked()


def ocr_response(text, score):
    """Build one PaddleOCR-style prediction result for a single text line."""
    poly = [[1, 1], [20, 1], [20, 12], [1, 12]]
    if not text:
        return [{"rec_texts": [], "rec_scores": [], "rec_polys": []}]
    return [{"rec_texts": [text], "rec_scores": [score], "rec_polys": [poly]}]


def three_region_png():
    """Create a 200x100 PNG with three differently colored plate regions."""
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    boxes = [(10, 10, 60, 40), (80, 10, 130, 40), (150, 10, 195, 40)]
    colors = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    for (x1, y1, x2, y2), color in zip(boxes, colors):
        image[y1:y2, x1:x2] = color
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_image_readings(tmp_path):
    """Distinct boxes yield separate rows, keeping duplicate text and omitting misses."""
    boxes = [(10, 10, 60, 40, 0.95), (80, 10, 130, 40, 0.90), (150, 10, 195, 40, 0.85)]
    detector = FakeImageDetector(boxes)
    ocr = FakeOCR(
        [
            ocr_response("12ABC345", 0.91),
            ocr_response("12abc345", 0.88),
            ocr_response("", 0.0),
        ]
    )
    host = ImageHost(detector=detector, ocr=ocr)
    lock_during_ocr = []
    original_predict = ocr.predict

    def recording_predict(crop):
        lock_during_ocr.append(host.lock.locked())
        return original_predict(crop)

    ocr.predict = recording_predict
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(client, three_region_png())

    assert response.status_code == 200
    assert response.json()["plates"] == [
        {"text": "12ABC345", "confidence": pytest.approx(0.91), "bbox": [10, 10, 60, 40]},
        {"text": "12ABC345", "confidence": pytest.approx(0.88), "bbox": [80, 10, 130, 40]},
    ]
    assert lock_during_ocr == [True, True, True, True]
    assert len(ocr.calls) == 4
    assert ocr.calls[0].shape == (30, 50, 3)
    assert ocr.calls[1].shape == (30, 50, 3)
    assert ocr.calls[2].shape == (30, 45, 3)
    assert np.array_equal(ocr.calls[0][0, 0], [1, 2, 3])
    assert np.array_equal(ocr.calls[1][0, 0], [4, 5, 6])
    assert np.array_equal(ocr.calls[2][0, 0], [7, 8, 9])
    assert not host.lock.locked()
    assert host.pipeline.frame_count == 0


def test_image_annotation(tmp_path):
    """Recognized boxes get text labels while unread boxes get no label."""
    detections = [(10, 10, 60, 40, 0.95), (150, 10, 195, 40, 0.85)]
    detector = FakeImageDetector(detections)
    ocr = FakeOCR([ocr_response("12ABC345", 0.91), ocr_response("", 0.0)])
    host = ImageHost(detector=detector, ocr=ocr)
    app = create_app(host, jobs_root=tmp_path / "jobs")
    original = cv2.imdecode(
        np.frombuffer(three_region_png(), np.uint8), cv2.IMREAD_COLOR
    )
    baseline = draw_bounding_boxes(original, detections, show_confidence=False)
    with TestClient(app) as client:
        response = post_image(client, three_region_png())

    assert response.status_code == 200
    body = response.json()
    assert [row["bbox"] for row in body["plates"]] == [[10, 10, 60, 40]]
    annotated = decode_annotated(body)
    assert not np.array_equal(annotated, baseline)
    assert np.any(annotated[41:75, 10:100] != baseline[41:75, 10:100])
    assert np.array_equal(annotated[41:75, 150:195], baseline[41:75, 150:195])


def test_image_annotation_unlocked(tmp_path, monkeypatch):
    """Annotation and PNG encoding run after the model lock is released."""
    from server.routes import images

    detector = FakeImageDetector([(10, 10, 60, 40, 0.95)])
    ocr = FakeOCR([ocr_response("12ABC345", 0.91)])
    host = ImageHost(detector=detector, ocr=ocr)
    payload = three_region_png()
    lock_during_draw = []
    lock_during_encode = []
    original_draw = images.draw_bounding_boxes
    original_encode = images.cv2.imencode

    def draw(*args, **kwargs):
        lock_during_draw.append(host.lock.locked())
        return original_draw(*args, **kwargs)

    def encode(*args, **kwargs):
        lock_during_encode.append(host.lock.locked())
        return original_encode(*args, **kwargs)

    monkeypatch.setattr(images, "draw_bounding_boxes", draw)
    monkeypatch.setattr(images.cv2, "imencode", encode)
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(client, payload)

    assert response.status_code == 200
    assert lock_during_draw == [False]
    assert lock_during_encode == [False]
    assert not host.lock.locked()


@pytest.mark.parametrize(
    "fmt, content_type",
    [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")],
)
def test_image_formats(tmp_path, fmt, content_type):
    """Static PNG, JPEG and WebP uploads are accepted and return a PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), (10, 20, 30)).save(buffer, format=fmt)
    host = ImageHost()
    app = create_app(host, jobs_root=tmp_path / "jobs")
    with TestClient(app) as client:
        response = post_image(
            client, buffer.getvalue(), filename=f"shot.{fmt.lower()}", content_type=content_type
        )

    assert response.status_code == 200
    assert response.json()["plates"] == []
    assert decode_annotated(response.json()).shape == (24, 32, 3)


def test_image_running_finalizing(tmp_path):
    """Images are refused during finalizing and succeed after completion."""
    finalizing = threading.Event()
    permit = threading.Event()

    def on_finalize():
        finalizing.set()
        assert permit.wait(timeout=5)

    host = ImageHost()
    app = create_app(
        host,
        jobs_root=tmp_path / "jobs",
        reader_factory=lambda path: ApiReader(2),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(
            path, fps, width, height, on_finalize=on_finalize
        ),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    with TestClient(app) as client:
        manager = app.state.job_manager
        try:
            job = manager.submit(source, {}, source_filename="clip.mp4")
            assert finalizing.wait(timeout=5)
            snapshot = manager.get(job.id)
            assert (snapshot.status, snapshot.phase) == ("running", "finalizing")
            busy = post_image(client, png_bytes())
            assert busy.status_code == 409
            assert busy.json()["code"] == "inference_busy"
            assert host.image_detector.calls == []
        finally:
            permit.set()
        wait_until(lambda: manager.get(job.id).status == "done")
        assert post_image(client, png_bytes()).status_code == 200


def test_image_between_videos(tmp_path):
    """An image request leaves the next video job's pipeline state untouched."""
    pipeline = ApiPipeline(
        runs=[
            [{1: track(1, "11AAA111", 0.9)}],
            [{1: track(1, "22BBB222", 0.9)}],
        ]
    )
    host = ImageHost(pipeline=pipeline)
    app = create_app(
        host,
        jobs_root=tmp_path / "jobs",
        reader_factory=lambda path: ApiReader(1),
        encoder_factory=lambda path, fps, width, height: ApiEncoder(path),
    )
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    with TestClient(app) as client:
        manager = app.state.job_manager
        first = manager.submit(source, {}, source_filename="a.mp4")
        wait_until(lambda: manager.get(first.id).status == "done")
        assert manager.get(first.id).summary[0]["text"] == "11AAA111"
        assert pipeline.reset_count == 1

        image = post_image(client, png_bytes())
        assert image.status_code == 200
        assert len(host.image_detector.calls) == 1
        assert pipeline.reset_count == 1
        assert pipeline.frame_count == 0

        second = manager.submit(source, {}, source_filename="b.mp4")
        wait_until(lambda: manager.get(second.id).status == "done")
        assert manager.get(second.id).summary[0]["text"] == "22BBB222"
        assert pipeline.reset_count == 2
        assert len(host.image_detector.calls) == 1
        assert {job.id for job in manager.list()} == {first.id, second.id}
