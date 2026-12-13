"""Tests for the server's declared settings and validation."""

from pathlib import Path

import pytest
import yaml

from server.settings_schema import SETTINGS, apply_settings, describe_settings

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "pipeline_config.yaml"


def load_config() -> dict:
    """Load the real pipeline config as a fresh dictionary."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def descriptors_by_key(config: dict) -> dict:
    """Index described settings by dotted key."""
    groups = describe_settings(config)
    return {item["key"]: item for group in ("basic", "advanced") for item in groups[group]}


def test_settings_catalog_describes_exact_basic_and_advanced_keys():
    config = load_config()

    groups = describe_settings(config)

    assert [item["key"] for item in groups["basic"]] == [
        "detection.confidence_threshold",
        "detection.iou_threshold",
        "tracking.ocr_interval",
        "recognition.min_conf",
    ]
    assert [item["key"] for item in groups["advanced"]] == [
        "recognition.regex",
        "tracking.ocr_confidence_threshold",
        "tracking.max_age",
        "preprocessing.enable_enhancement",
        "preprocessing.min_width",
        "preprocessing.use_gaussian_blur",
        "preprocessing.gaussian_kernel_size",
        "preprocessing.use_clahe",
        "preprocessing.clahe_clip_limit",
        "preprocessing.clahe_tile_grid_size",
        "preprocessing.use_sharpening",
        "preprocessing.sharpen_strength",
    ]
    assert {item.group for item in SETTINGS} == {"basic", "advanced"}


def test_settings_catalog_reports_types_ranges_and_config_defaults():
    config = load_config()
    items = descriptors_by_key(config)

    assert items["detection.confidence_threshold"] == {
        "key": "detection.confidence_threshold",
        "type": "number",
        "default": 0.25,
        "minimum": 0.0,
        "maximum": 1.0,
    }
    assert items["tracking.ocr_interval"]["type"] == "integer"
    assert items["tracking.ocr_interval"]["default"] == 30
    assert items["tracking.ocr_interval"]["minimum"] == 1
    assert items["tracking.ocr_interval"]["maximum"] == 300
    assert items["recognition.regex"]["type"] == "string"
    assert items["recognition.regex"]["default"] == r"^\d{2}[A-Z]{3}\d{3}$"
    assert items["preprocessing.enable_enhancement"] == {
        "key": "preprocessing.enable_enhancement",
        "type": "boolean",
        "default": True,
    }
    assert items["preprocessing.gaussian_kernel_size"] == {
        "key": "preprocessing.gaussian_kernel_size",
        "type": "integer_pair",
        "default": [3, 3],
        "length": 2,
        "minimum": 1,
        "odd": True,
    }
    assert items["preprocessing.clahe_tile_grid_size"]["odd"] is False
    assert items["preprocessing.min_width"]["maximum"] == 1000
    assert items["preprocessing.sharpen_strength"]["minimum"] == 0.0
    assert items["preprocessing.sharpen_strength"]["maximum"] == 3.0


def test_settings_copy_applies_valid_overrides_without_aliasing():
    config = load_config()
    user_settings = {
        "detection.confidence_threshold": 0.5,
        "preprocessing.gaussian_kernel_size": [5, 5],
    }

    result = apply_settings(config, user_settings)

    assert result["detection"]["confidence_threshold"] == 0.5
    assert result["preprocessing"]["gaussian_kernel_size"] == [5, 5]
    assert config["detection"]["confidence_threshold"] == 0.25
    assert config["preprocessing"]["gaussian_kernel_size"] == [3, 3]
    assert result is not config
    assert result["preprocessing"] is not config["preprocessing"]
    user_settings["preprocessing.gaussian_kernel_size"].append(7)
    assert result["preprocessing"]["gaussian_kernel_size"] == [5, 5]
    result["preprocessing"]["clahe_tile_grid_size"].append(4)
    assert config["preprocessing"]["clahe_tile_grid_size"] == [8, 8]


@pytest.mark.parametrize(
    "key",
    [
        "detection.device",
        "detection.img_size",
        "tracking.tracker_type",
        "tracking.min_hits",
        "pipeline.batch_size",
        "not.a.setting",
        "detection",
    ],
)
def test_settings_unknown_rejects_forbidden_overrides(key):
    config = load_config()

    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        apply_settings(config, {key: "cpu" if key == "detection.device" else {}})


def test_settings_unknown_rejects_nested_override_mapping():
    config = load_config()

    with pytest.raises(ValueError, match="detection"):
        apply_settings(config, {"detection": {"confidence_threshold": 0.5}})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("detection.confidence_threshold", "0.5"),
        ("detection.confidence_threshold", True),
        ("detection.confidence_threshold", None),
        ("detection.confidence_threshold", float("nan")),
        ("detection.confidence_threshold", float("inf")),
        ("detection.confidence_threshold", -0.01),
        ("detection.confidence_threshold", 1.01),
        ("tracking.ocr_interval", 1.5),
        ("tracking.ocr_interval", True),
        ("tracking.ocr_interval", "30"),
        ("tracking.ocr_interval", 0),
        ("tracking.ocr_interval", 301),
        ("preprocessing.enable_enhancement", 1),
        ("preprocessing.enable_enhancement", "true"),
        ("preprocessing.min_width", 49),
        ("preprocessing.min_width", 1001),
        ("preprocessing.sharpen_strength", -0.1),
        ("preprocessing.sharpen_strength", 3.1),
    ],
)
def test_settings_scalar_rejects_wrong_types_and_out_of_range_values(key, value):
    config = load_config()

    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        apply_settings(config, {key: value})


def test_settings_scalar_accepts_inclusive_boundaries():
    config = load_config()

    result = apply_settings(
        config,
        {
            "detection.confidence_threshold": 0.0,
            "detection.iou_threshold": 1,
            "tracking.ocr_interval": 1,
            "tracking.max_age": 300,
            "preprocessing.clahe_clip_limit": 10.0,
            "preprocessing.sharpen_strength": 0.0,
            "preprocessing.enable_enhancement": False,
        },
    )

    assert result["detection"]["confidence_threshold"] == 0.0
    assert result["detection"]["iou_threshold"] == 1
    assert result["tracking"]["max_age"] == 300
    assert result["preprocessing"]["enable_enhancement"] is False


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("preprocessing.gaussian_kernel_size", [3]),
        ("preprocessing.gaussian_kernel_size", [3, 4]),
        ("preprocessing.gaussian_kernel_size", [0, 3]),
        ("preprocessing.gaussian_kernel_size", [1.5, 3]),
        ("preprocessing.gaussian_kernel_size", [True, 3]),
        ("preprocessing.gaussian_kernel_size", "3,3"),
        ("preprocessing.gaussian_kernel_size", None),
        ("preprocessing.clahe_tile_grid_size", [8]),
        ("preprocessing.clahe_tile_grid_size", [0, 8]),
        ("preprocessing.clahe_tile_grid_size", [4.0, 4]),
        ("preprocessing.clahe_tile_grid_size", [True, 4]),
    ],
)
def test_settings_pair_rejects_malformed_values(key, value):
    config = load_config()

    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        apply_settings(config, {key: value})


def test_settings_pair_accepts_even_tile_and_odd_kernel():
    config = load_config()

    result = apply_settings(
        config,
        {
            "preprocessing.gaussian_kernel_size": [1, 5],
            "preprocessing.clahe_tile_grid_size": [4, 4],
        },
    )

    assert result["preprocessing"]["gaussian_kernel_size"] == [1, 5]
    assert result["preprocessing"]["clahe_tile_grid_size"] == [4, 4]


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "   ",
        "[",
        r"\d{2,3}[A-Z]{3}\d{3}",
        r"\d{2}[A-Z]{2,}\d{3}",
    ],
)
def test_settings_regex_rejects_unusable_patterns(pattern):
    config = load_config()

    with pytest.raises(ValueError, match="recognition.regex"):
        apply_settings(config, {"recognition.regex": pattern})


def test_settings_regex_accepts_default_and_unquantified_patterns():
    config = load_config()

    assert apply_settings(
        config, {"recognition.regex": r"^\d{2}[A-Z]{3}\d{3}$"}
    )["recognition"]["regex"] == r"^\d{2}[A-Z]{3}\d{3}$"
    assert apply_settings(config, {"recognition.regex": r"^\d[A-Z]\d$"})[
        "recognition"
    ]["regex"] == r"^\d[A-Z]\d$"
