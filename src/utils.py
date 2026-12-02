"""Shared helpers: project paths, config loading and logging setup."""

import logging
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # where the code and configs/ live
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"
# Where relative data/report paths from the config are resolved. Same as PROJECT_ROOT by default;
# Airflow sets DATA_ROOT because its code copy (synced from GitHub) is read-only and has no data.
DATA_ROOT = Path(os.environ.get("DATA_ROOT", PROJECT_ROOT))


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a data/report path from the config relative to DATA_ROOT."""
    path = Path(path)
    return path if path.is_absolute() else DATA_ROOT / path


def tracking_uri(cfg: dict[str, Any]) -> str:
    """MLflow server URI: the env var wins so Docker/Airflow can point elsewhere."""
    return os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"])


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
