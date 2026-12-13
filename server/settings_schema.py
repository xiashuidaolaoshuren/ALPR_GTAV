"""Declared user-editable settings for the ALPR server."""

import copy
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class Setting:
    """One exposed pipeline setting."""

    key: str
    group: str
    kind: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    odd: Optional[bool] = None


SETTINGS = (
    Setting("detection.confidence_threshold", "basic", "number", 0.0, 1.0),
    Setting("detection.iou_threshold", "basic", "number", 0.0, 1.0),
    Setting("tracking.ocr_interval", "basic", "integer", 1, 300),
    Setting("recognition.min_conf", "basic", "number", 0.0, 1.0),
    Setting("recognition.regex", "advanced", "string"),
    Setting("tracking.ocr_confidence_threshold", "advanced", "number", 0.0, 1.0),
    Setting("tracking.max_age", "advanced", "integer", 1, 300),
    Setting("preprocessing.enable_enhancement", "advanced", "boolean"),
    Setting("preprocessing.min_width", "advanced", "integer", 50, 1000),
    Setting("preprocessing.use_gaussian_blur", "advanced", "boolean"),
    Setting("preprocessing.gaussian_kernel_size", "advanced", "integer_pair", 1, None, True),
    Setting("preprocessing.use_clahe", "advanced", "boolean"),
    Setting("preprocessing.clahe_clip_limit", "advanced", "number", 0.1, 10.0),
    Setting("preprocessing.clahe_tile_grid_size", "advanced", "integer_pair", 1, None, False),
    Setting("preprocessing.use_sharpening", "advanced", "boolean"),
    Setting("preprocessing.sharpen_strength", "advanced", "number", 0.0, 3.0),
)


def read_setting(config: Dict[str, Any], key: str) -> Any:
    """Read a dotted setting from a pipeline config."""
    value: Any = config
    for part in key.split("."):
        value = value[part]
    return value


def _describe(setting: Setting, config: Dict[str, Any]) -> Dict[str, Any]:
    """Build the public descriptor for one setting."""
    default = read_setting(config, setting.key)
    if setting.kind == "integer_pair":
        default = list(default)
    item: Dict[str, Any] = {
        "key": setting.key,
        "type": setting.kind,
        "default": default,
    }
    if setting.kind in {"number", "integer"}:
        item["minimum"] = setting.minimum
        item["maximum"] = setting.maximum
    elif setting.kind == "integer_pair":
        item["length"] = 2
        item["minimum"] = setting.minimum
        item["odd"] = bool(setting.odd)
    return item


def describe_settings(config: Dict[str, Any]) -> Dict[str, list[Dict[str, Any]]]:
    """Describe the basic and advanced settings supported by the server."""
    return {
        "basic": [_describe(item, config) for item in SETTINGS if item.group == "basic"],
        "advanced": [
            _describe(item, config) for item in SETTINGS if item.group == "advanced"
        ],
    }


_CORRECTION_COUNT = re.compile(r"(?:\\d|\[A-Z\])\{([^}]*)\}")


def _validate_regex(pattern: str) -> None:
    """Reject patterns the OCR post-processing cannot use."""
    if not pattern.strip():
        raise ValueError("Invalid setting: recognition.regex must not be blank")
    try:
        re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"Invalid setting: recognition.regex: {exc}") from exc
    for match in _CORRECTION_COUNT.finditer(pattern):
        if not match.group(1).isdigit():
            raise ValueError(
                "Invalid setting: recognition.regex needs exact counts for "
                r"\d and [A-Z] quantifiers"
            )


def _validate_value(setting: Setting, value: Any) -> None:
    """Validate one setting value without coercion."""
    if setting.kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Invalid setting: {setting.key} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"Invalid setting: {setting.key} must be finite")
    elif setting.kind == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Invalid setting: {setting.key} must be an integer")
    elif setting.kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"Invalid setting: {setting.key} must be a boolean")
    elif setting.kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"Invalid setting: {setting.key} must be a string")
        if setting.key == "recognition.regex":
            _validate_regex(value)
    elif setting.kind == "integer_pair":
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError(f"Invalid setting: {setting.key} must be two integers")
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Invalid setting: {setting.key} must be two integers")
            if setting.minimum is not None and item < setting.minimum:
                raise ValueError(
                    f"Invalid setting: {setting.key} must be at least {setting.minimum}"
                )
            if setting.odd and item % 2 == 0:
                raise ValueError(f"Invalid setting: {setting.key} must be odd integers")
        return
    else:
        return

    if setting.minimum is not None and value < setting.minimum:
        raise ValueError(
            f"Invalid setting: {setting.key} must be at least {setting.minimum}"
        )
    if setting.maximum is not None and value > setting.maximum:
        raise ValueError(
            f"Invalid setting: {setting.key} must be at most {setting.maximum}"
        )


def apply_settings(config: Dict[str, Any], user_settings: Dict[str, Any]) -> Dict[str, Any]:
    """Return an independent config copy with user settings applied."""
    result = copy.deepcopy(config)
    values = copy.deepcopy(user_settings or {})
    settings_by_key = {setting.key: setting for setting in SETTINGS}
    for key, value in values.items():
        if key not in settings_by_key:
            raise ValueError(f"Unknown setting: {key}")
        _validate_value(settings_by_key[key], value)
        parts = key.split(".")
        target = result
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = value
    return result
