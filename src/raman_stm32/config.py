"""Configuration loading and path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path, *, model_dir: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["_config_path"] = str(config_path)
    config["_project_root"] = str(config_path.parents[2])
    if model_dir is not None:
        # A run groups its exports, reports and samples. Dataset paths stay
        # relative to the project, even when the run lives elsewhere.
        for name in ("models", "reports", "samples"):
            config["paths"][f"{name}_dir"] = str(Path(model_dir).resolve() / name)
    return config


def project_path(config: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config["_project_root"]) / path


def ensure_output_dirs(config: dict[str, Any]) -> None:
    for key in ("processed_dir", "models_dir", "reports_dir", "samples_dir"):
        project_path(config, config["paths"][key]).mkdir(parents=True, exist_ok=True)

