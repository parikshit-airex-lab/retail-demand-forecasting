"""Shared helpers: project paths, config loading and logging setup."""

import logging
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a path from the config relative to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def tracking_uri(cfg: dict[str, Any]) -> str:
    """MLflow server URI: the env var wins so Docker/Airflow can point elsewhere."""
    return os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
