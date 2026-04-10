"""Configuration loader — single source of truth for all pipeline parameters."""

import yaml
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_CONFIG = None


def load_config(path: str = None) -> dict:
    """Load and cache the YAML configuration."""
    global _CONFIG
    if _CONFIG is not None and path is None:
        return _CONFIG
    config_path = path or _ROOT / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        _CONFIG = yaml.safe_load(f)
    return _CONFIG


def get_path(key: str) -> Path:
    """Resolve a path key from config relative to project root."""
    cfg = load_config()
    return _ROOT / cfg["paths"][key]
