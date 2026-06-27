"""Load and validate configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config is None:
        raise ValueError(f"Empty config file: {config_path}")
    return config


def ensure_dirs(config: dict[str, Any]) -> None:
    for key in ("data_dir", "models_dir"):
        Path(config["paths"][key]).mkdir(parents=True, exist_ok=True)
