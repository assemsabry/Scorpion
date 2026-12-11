"""TOML configuration loading for Scorpion."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any


class ConfigError(RuntimeError):
    """Raised when a configuration file cannot be loaded."""


_ALLOWED_KEYS = {
    "profile": set(),
    "model": {"dtype", "quantization", "device_map", "cache_directory"},
    "prompts": {"evaluation_size", "split_seed"},
    "target_identity": {
        "model_name",
        "vendor",
        "owner",
        "founder",
        "product_line",
        "assistant_persona",
    },
}


def validate_config(config: dict[str, Any]) -> None:
    """Reject misspelled keys and invalid values before applying settings."""
    unknown = sorted(set(config) - set(_ALLOWED_KEYS))
    if unknown:
        raise ConfigError("Unknown configuration key(s): " + ", ".join(unknown))
    for section, allowed in _ALLOWED_KEYS.items():
        if section == "profile":
            continue
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ConfigError(f"{section} must be a TOML table")
        extra = sorted(set(values) - allowed)
        if extra:
            raise ConfigError(
                f"Unknown configuration key(s) in [{section}]: "
                + ", ".join(extra)
            )

    profile = config.get("profile")
    if profile is not None and (
        not isinstance(profile, str)
        or profile not in {"custom", "safety", "identity", "refusal"}
    ):
        raise ConfigError("profile must be custom, refusal, safety, or identity")

    model = config.get("model", {})
    if "dtype" in model and model["dtype"] not in (
        "auto", "float16", "bfloat16", "float32"
    ):
        raise ConfigError("model.dtype must be auto, float16, bfloat16, or float32")
    if "quantization" in model and model["quantization"] != "none":
        raise ConfigError(
            "model.quantization must be 'none'; quantized editing is unsupported"
        )
    if "device_map" in model and not isinstance(model["device_map"], str):
        raise ConfigError("model.device_map must be a string")
    if "cache_directory" in model and not isinstance(model["cache_directory"], str):
        raise ConfigError("model.cache_directory must be a path string")

    prompts = config.get("prompts", {})
    evaluation_size = prompts.get("evaluation_size")
    if evaluation_size is not None and (
        type(evaluation_size) is not int or evaluation_size <= 0
    ):
        raise ConfigError("prompts.evaluation_size must be a positive integer")
    split_seed = prompts.get("split_seed")
    if split_seed is not None and type(split_seed) is not int and split_seed != "none":
        raise ConfigError("prompts.split_seed must be an integer or the string 'none'")

    identity = config.get("target_identity", {})
    for key, value in identity.items():
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"target_identity.{key} must be a non-empty string")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a TOML config file into a dictionary."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")
    try:
        raw = config_path.read_bytes()
    except OSError as error:
        raise ConfigError(f"Could not read {config_path}: {error}") from error
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ConfigError(
            f"Configuration file must be UTF-8: {config_path}"
        ) from error
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(
            f"Invalid TOML in {config_path}: {error}"
        ) from error
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root must be a table: {config_path}")
    validate_config(data)
    return data


def config_value(
    config: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    """Return a nested config value, or the default when any key is missing."""
    current: Any = config
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def resolve_config_path(explicit: str | None) -> Path | None:
    """Pick the config path: explicit flag, then ./config.toml, else none."""
    if explicit:
        return Path(explicit)
    local = Path("config.toml")
    if local.is_file():
        return local
    return None
