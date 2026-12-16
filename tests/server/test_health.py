"""Tests for server model ownership, device reporting and health routes."""

import sys
import types
from pathlib import Path

import pytest
import yaml

from src.pipeline import alpr_pipeline as alpr_module
from src.recognition import model as recognition_model

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "pipeline_config.yaml"


class FakePaddleDevice:
    """Minimal Paddle device capability surface."""

    def __init__(self, compiled_with_cuda: bool, device_count: int):
        self._compiled_with_cuda = compiled_with_cuda
        self.cuda = types.SimpleNamespace(device_count=lambda: device_count)

    def is_compiled_with_cuda(self) -> bool:
        return self._compiled_with_cuda


def install_ocr_fakes(
    monkeypatch,
    *,
    compiled_with_cuda: bool = False,
    device_count: int = 0,
    construct_error: Exception | None = None,
):
    """Install fake torch, paddle and PaddleOCR modules."""
    created = []

    class FakePaddleOCR:
        def __init__(self, **kwargs):
            if construct_error is not None:
                raise construct_error
            self.kwargs = kwargs
            created.append(self)

    fake_torch = types.ModuleType("torch")
    fake_paddle = types.ModuleType("paddle")
    fake_paddle.device = FakePaddleDevice(compiled_with_cuda, device_count)
    fake_paddleocr = types.ModuleType("paddleocr")
    fake_paddleocr.PaddleOCR = FakePaddleOCR
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "paddle", fake_paddle)
    monkeypatch.setitem(sys.modules, "paddleocr", fake_paddleocr)
    return created


def test_health_ocr_device_preserves_model_only_default(monkeypatch):
    created = install_ocr_fakes(monkeypatch)

    result = recognition_model.load_ocr_model({"use_gpu": False})

    assert result is created[0]
    assert created[0].kwargs["device"] == "cpu"


def test_health_ocr_device_returns_explicit_cpu_for_cpu_config(monkeypatch):
    created = install_ocr_fakes(monkeypatch)

    result = recognition_model.load_ocr_model(
        {"use_gpu": False}, return_device=True
    )

    model, device = result
    assert model is created[0]
    assert device == "cpu"
    assert created[0].kwargs["device"] == "cpu"


def test_health_ocr_device_falls_back_to_cpu_when_cuda_unavailable(monkeypatch):
    created = install_ocr_fakes(monkeypatch, compiled_with_cuda=False)

    model, device = recognition_model.load_ocr_model(
        {"use_gpu": True}, return_device=True
    )

    assert model is created[0]
    assert device == "cpu"
    assert created[0].kwargs["device"] == "cpu"


def test_health_ocr_device_falls_back_to_cpu_when_no_devices(monkeypatch):
    created = install_ocr_fakes(
        monkeypatch, compiled_with_cuda=True, device_count=0
    )

    model, device = recognition_model.load_ocr_model(
        {"use_gpu": True}, return_device=True
    )

    assert model is created[0]
    assert device == "cpu"
    assert created[0].kwargs["device"] == "cpu"


def test_health_ocr_device_reports_gpu_when_available(monkeypatch):
    created = install_ocr_fakes(
        monkeypatch, compiled_with_cuda=True, device_count=1
    )

    model, device = recognition_model.load_ocr_model(
        {"use_gpu": True}, return_device=True
    )

    assert model is created[0]
    assert device == "gpu"
    assert created[0].kwargs["device"] == "gpu"


def test_health_ocr_device_constructor_failure_is_not_reported_as_selected(
    monkeypatch,
):
    install_ocr_fakes(monkeypatch, construct_error=RuntimeError("missing models"))

    with pytest.raises(RuntimeError, match="missing models"):
        recognition_model.load_ocr_model({"use_gpu": False}, return_device=True)


def write_pipeline_config(tmp_path: Path, device: str) -> Path:
    """Write a valid config with a temporary dummy weights file."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"not a real model")
    config["detection"]["model_path"] = str(weights)
    config["detection"]["device"] = device
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def install_pipeline_loaders(monkeypatch, ocr_device: str = "cpu"):
    """Patch pipeline model loaders and record their arguments."""
    calls = []

    def fake_detection(model_path, device):
        calls.append(("detection", model_path, device))
        return types.SimpleNamespace(device=device)

    def fake_ocr(config, *, return_device=False):
        calls.append(("ocr", dict(config), return_device))
        model = object()
        if return_device:
            return model, ocr_device
        return model

    monkeypatch.setattr(alpr_module, "load_detection_model", fake_detection)
    monkeypatch.setattr(alpr_module, "load_ocr_model", fake_ocr)
    return calls


def test_health_override_keeps_yaml_device_when_omitted(monkeypatch, tmp_path):
    calls = install_pipeline_loaders(monkeypatch)

    pipeline = alpr_module.ALPRPipeline(str(write_pipeline_config(tmp_path, "cpu")))

    assert calls[0] == ("detection", str(tmp_path / "weights.pt"), "cpu")
    assert calls[1][2] is False
    assert pipeline.config["detection"]["device"] == "cpu"
    assert pipeline.ocr_device is None


def test_health_override_forces_cuda_before_loading(monkeypatch, tmp_path):
    calls = install_pipeline_loaders(monkeypatch, ocr_device="cpu")

    pipeline = alpr_module.ALPRPipeline(
        str(write_pipeline_config(tmp_path, "cpu")), device_override="cuda"
    )

    assert calls[0][2] == "cuda"
    assert calls[1][2] is True
    assert pipeline.config["detection"]["device"] == "cuda"
    assert pipeline.config["recognition"]["use_gpu"] is True
    assert pipeline.ocr_device == "cpu"


def test_health_override_forces_cpu_before_loading(monkeypatch, tmp_path):
    calls = install_pipeline_loaders(monkeypatch, ocr_device="cpu")

    pipeline = alpr_module.ALPRPipeline(
        str(write_pipeline_config(tmp_path, "cuda")), device_override="cpu"
    )

    assert calls[0][2] == "cpu"
    assert calls[1][2] is True
    assert pipeline.config["detection"]["device"] == "cpu"
    assert pipeline.config["recognition"]["use_gpu"] is False


def test_health_override_rejects_invalid_device_before_loading(monkeypatch, tmp_path):
    calls = install_pipeline_loaders(monkeypatch)

    with pytest.raises(ValueError, match="device_override"):
        alpr_module.ALPRPipeline(
            str(write_pipeline_config(tmp_path, "cpu")), device_override="gpu"
        )

    assert calls == []


def test_health_ownership_builds_isolated_detectors_and_shares_ocr(monkeypatch):
    import threading

    from server import models as server_models

    pipeline_config = {
        "detection": {"model_path": "models/detection/test.pt", "device": "cpu"},
        "recognition": {"use_gpu": False},
        "preprocessing": {"enable_enhancement": True},
    }
    video_detector = types.SimpleNamespace(device="cpu")
    image_detector = types.SimpleNamespace(device="cpu")
    ocr_model = object()
    pipeline = types.SimpleNamespace(
        config=pipeline_config,
        detection_model=video_detector,
        ocr_model=ocr_model,
        ocr_device="cpu",
    )
    calls = []

    def fake_pipeline(config_path, *, device_override=None):
        calls.append(("pipeline", config_path, device_override))
        return pipeline

    def fake_image_detector(model_path, device):
        calls.append(("image", model_path, device))
        return image_detector

    monkeypatch.setattr(server_models, "ALPRPipeline", fake_pipeline)
    monkeypatch.setattr(server_models, "load_detection_model", fake_image_detector)

    host = server_models.ModelHost.load(device="cpu", config_path="config.yaml")

    assert calls == [
        ("pipeline", "config.yaml", "cpu"),
        ("image", "models/detection/test.pt", "cpu"),
    ]
    assert host.pipeline is pipeline
    assert host.video_detector is video_detector
    assert host.image_detector is image_detector
    assert host.video_detector is not host.image_detector
    assert host.ocr_model is ocr_model
    assert host.ocr_device == "cpu"
    assert isinstance(host.lock, type(threading.Lock()))
    assert host.base_config == pipeline_config
    assert host.base_config is not pipeline_config
    assert host.base_config["detection"] is not pipeline_config["detection"]


def make_host(
    *,
    video_device: str = "cpu",
    image_device: str | None = None,
    requested_device: str = "cpu",
    ocr_device: str | None = "cpu",
    ffmpeg_available: bool = True,
    base_config: dict | None = None,
):
    """Build a ModelHost from lightweight model stand-ins."""
    from server.models import ModelHost

    image_device = video_device if image_device is None else image_device
    if base_config is None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            base_config = yaml.safe_load(handle)
    pipeline = types.SimpleNamespace(
        detection_model=types.SimpleNamespace(device=video_device),
        ocr_model=object(),
        ocr_device=ocr_device,
    )
    return ModelHost(
        pipeline,
        types.SimpleNamespace(device=image_device),
        requested_device=requested_device,
        base_config=base_config,
        ffmpeg=ffmpeg_available,
    )


def test_health_response_reports_injected_host_state(tmp_path):
    from fastapi.testclient import TestClient

    from server.app import create_app

    host = make_host(requested_device="cpu", ocr_device="cpu", ffmpeg_available=True)

    with TestClient(create_app(host, jobs_root=tmp_path / "jobs")) as client:
        response = client.get("/api/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "models": {
                "video_detector": True,
                "image_detector": True,
                "ocr": True,
            },
            "devices": {"detection": "cpu", "ocr": "cpu"},
            "warnings": [],
            "ffmpeg_available": True,
            "busy": False,
        }

        with host.lock:
            assert client.get("/api/health").json()["busy"] is True

        assert client.get("/api/health").json()["busy"] is False


def test_health_startup_loads_uninjected_host_once(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import models as server_models
    from server.app import create_app

    calls = []
    fake_host = make_host()

    def fake_load(cls, device):
        calls.append(device)
        return fake_host

    monkeypatch.setattr(server_models.ModelHost, "load", classmethod(fake_load))

    with TestClient(create_app(device="cpu", jobs_root=tmp_path / "jobs")) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").status_code == 200

    assert calls == ["cpu"]


def test_health_startup_propagates_model_load_failure(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import models as server_models
    from server.app import create_app

    def fake_load(cls, device):
        raise RuntimeError("Detection model initialization failed: missing weights")

    monkeypatch.setattr(server_models.ModelHost, "load", classmethod(fake_load))

    with pytest.raises(RuntimeError, match="missing weights"):
        with TestClient(create_app(device="cpu", jobs_root=tmp_path / "jobs")):
            pass


def test_health_startup_missing_weights_stops_before_loaders(monkeypatch, tmp_path):
    config_path = write_pipeline_config(tmp_path, "cpu")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["detection"]["model_path"] = str(tmp_path / "missing.pt")
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    calls = install_pipeline_loaders(monkeypatch)

    with pytest.raises(ValueError, match="Detection model not found"):
        alpr_module.ALPRPipeline(str(config_path))

    assert calls == []


def test_health_startup_image_loader_failure_never_publishes_host(monkeypatch):
    from server import models as server_models

    pipeline_config = {
        "detection": {"model_path": "models/detection/test.pt", "device": "cpu"}
    }
    monkeypatch.setattr(
        server_models,
        "ALPRPipeline",
        lambda config_path, *, device_override=None: types.SimpleNamespace(
            config=pipeline_config,
            detection_model=types.SimpleNamespace(device="cpu"),
            ocr_model=object(),
            ocr_device="cpu",
        ),
    )

    def fail_image(model_path, device):
        raise FileNotFoundError(f"image weights missing: {model_path}")

    monkeypatch.setattr(server_models, "load_detection_model", fail_image)

    with pytest.raises(FileNotFoundError, match="missing"):
        server_models.ModelHost.load(device="cpu", config_path="config.yaml")


def test_health_startup_pipeline_failure_skips_image_loader(monkeypatch):
    from server import models as server_models

    image_calls = []

    def fail_pipeline(config_path, *, device_override=None):
        raise RuntimeError("OCR model initialization failed")

    monkeypatch.setattr(server_models, "ALPRPipeline", fail_pipeline)
    monkeypatch.setattr(
        server_models,
        "load_detection_model",
        lambda model_path, device: image_calls.append((model_path, device)),
    )

    with pytest.raises(RuntimeError, match="OCR model initialization failed"):
        server_models.ModelHost.load(device="cpu", config_path="config.yaml")

    assert image_calls == []


def test_health_cli_defaults_and_overrides():
    from server.__main__ import build_parser

    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.device == "cuda"
    assert defaults.host == "127.0.0.1"
    assert defaults.port == 8000

    overrides = parser.parse_args(
        ["--device", "cpu", "--host", "0.0.0.0", "--port", "9000"]
    )
    assert overrides.device == "cpu"
    assert overrides.host == "0.0.0.0"
    assert overrides.port == 9000


def test_health_cli_rejects_invalid_device_before_importing_models():
    from server.__main__ import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["--device", "gpu"])


def test_health_static_serves_build_without_shadowing_api(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>ALPR</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('alpr')", encoding="utf-8")
    (dist / "api").mkdir()
    (dist / "api" / "health").write_text("shadow", encoding="utf-8")
    monkeypatch.setattr(server_app, "WEB_DIST_DIR", dist)

    with TestClient(server_app.create_app(make_host(), jobs_root=tmp_path / "jobs")) as client:
        assert client.get("/").text == "<html>ALPR</html>"
        assert client.get("/assets/app.js").text == "console.log('alpr')"
        assert client.get("/api/health").status_code == 200


def test_health_static_absent_build_still_serves_api(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app

    monkeypatch.setattr(server_app, "WEB_DIST_DIR", tmp_path / "missing")

    with TestClient(server_app.create_app(make_host(), jobs_root=tmp_path / "jobs")) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/").status_code == 404


def test_spa_deep_link_returns_index_html(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ALPR</html>", encoding="utf-8")
    monkeypatch.setattr(server_app, "WEB_DIST_DIR", dist)

    with TestClient(server_app.create_app(make_host(), jobs_root=tmp_path / "jobs")) as client:
        response = client.get("/jobs/abc")
        assert response.status_code == 200
        assert response.text == "<html>ALPR</html>"


def test_spa_unknown_api_path_stays_404(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>ALPR</html>", encoding="utf-8")
    monkeypatch.setattr(server_app, "WEB_DIST_DIR", dist)

    with TestClient(server_app.create_app(make_host(), jobs_root=tmp_path / "jobs")) as client:
        assert client.get("/api/nope").status_code == 404


def test_spa_missing_asset_stays_404(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from server import app as server_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>ALPR</html>", encoding="utf-8")
    monkeypatch.setattr(server_app, "WEB_DIST_DIR", dist)

    with TestClient(server_app.create_app(make_host(), jobs_root=tmp_path / "jobs")) as client:
        assert client.get("/assets/gone.js").status_code == 404


def test_settings_endpoint_returns_startup_snapshot(tmp_path):
    from fastapi.testclient import TestClient

    from server.app import create_app
    from server.settings_schema import describe_settings

    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    host = make_host()
    host.base_config = config

    with TestClient(create_app(host, jobs_root=tmp_path / "jobs")) as client:
        first = client.get("/api/settings")
        assert first.status_code == 200
        assert first.json() == describe_settings(config)
        assert len(first.json()["basic"]) == 4
        assert len(first.json()["advanced"]) == 12

        config["detection"]["confidence_threshold"] = 0.99
        second = client.get("/api/settings")

    assert second.json() == first.json()


def test_health_placement_reports_cuda_detection_and_cpu_ocr_fallback():
    host = make_host(
        video_device="cuda:0",
        requested_device="cuda",
        ocr_device="cpu",
    )

    report = host.report_devices()

    assert report["devices"] == {"detection": "cuda", "ocr": "cpu"}
    assert len(report["warnings"]) == 1
    assert report["warnings"][0] == (
        "OCR fell back to CPU; detection is using CUDA."
    )


def test_health_placement_does_not_warn_for_explicit_cpu():
    host = make_host(requested_device="cpu", ocr_device="cpu")

    report = host.report_devices()

    assert report["devices"] == {"detection": "cpu", "ocr": "cpu"}
    assert report["warnings"] == []


def test_health_placement_normalizes_gpu_for_all_cuda():
    host = make_host(
        video_device="cuda:0",
        requested_device="cuda",
        ocr_device="gpu:0",
    )

    report = host.report_devices()

    assert report["devices"] == {"detection": "cuda", "ocr": "cuda"}
    assert report["warnings"] == []


def test_health_placement_rejects_detector_mismatch():
    host = make_host(
        video_device="cuda:0",
        image_device="cpu",
        requested_device="cuda",
        ocr_device="cpu",
    )

    with pytest.raises(RuntimeError, match="different devices"):
        host.report_devices()


def test_health_placement_rejects_unexpected_detector_fallback():
    host = make_host(
        video_device="cpu",
        image_device="cpu",
        requested_device="cuda",
        ocr_device="cpu",
    )

    with pytest.raises(RuntimeError, match="requested"):
        host.report_devices()


def test_health_ffmpeg_reports_true_when_ffmpeg_runs(monkeypatch):
    from server import encode

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(encode.subprocess, "run", fake_run)

    assert encode.ffmpeg_available() is True
    assert calls[0][0] == ["ffmpeg", "-version"]
    assert calls[0][1]["timeout"] == 5


def test_health_ffmpeg_reports_false_for_nonzero_exit(monkeypatch):
    from server import encode

    monkeypatch.setattr(
        encode.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=1),
    )

    assert encode.ffmpeg_available() is False


def test_health_ffmpeg_reports_false_when_executable_is_missing(monkeypatch):
    from server import encode

    def missing(*args, **kwargs):
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(encode.subprocess, "run", missing)

    assert encode.ffmpeg_available() is False


def test_health_ffmpeg_reports_false_on_timeout(monkeypatch):
    import subprocess

    from server import encode

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", 5)

    monkeypatch.setattr(encode.subprocess, "run", timeout)

    assert encode.ffmpeg_available() is False


def test_health_placement_load_fails_for_detector_mismatch(monkeypatch):
    from server import models as server_models

    pipeline_config = {
        "detection": {"model_path": "models/detection/test.pt", "device": "cuda"}
    }

    def fake_pipeline(config_path, *, device_override=None):
        return types.SimpleNamespace(
            config=pipeline_config,
            detection_model=types.SimpleNamespace(device="cuda:0"),
            ocr_model=object(),
            ocr_device="cpu",
        )

    monkeypatch.setattr(server_models, "ALPRPipeline", fake_pipeline)
    monkeypatch.setattr(
        server_models,
        "load_detection_model",
        lambda model_path, device: types.SimpleNamespace(device="cpu"),
    )

    with pytest.raises(RuntimeError, match="different devices"):
        server_models.ModelHost.load(device="cuda", config_path="config.yaml")
