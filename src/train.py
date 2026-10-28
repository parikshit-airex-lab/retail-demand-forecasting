"""Step 3 - Train: seasonal-naive baseline vs LightGBM, evaluated on the validation months.

Run: python -m src.train [--config configs/config.yaml]
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # renders straight to file, no display needed

from src.features import TARGET, model_input, split_train_valid
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

logger = logging.getLogger(__name__)


def mape(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean absolute percentage error in %, skipping zero-sales days (undefined there)."""
    nonzero = y != 0
    return float(100 * np.mean(np.abs(y[nonzero] - pred[nonzero]) / y[nonzero]))


def smape(y: np.ndarray, pred: np.ndarray) -> float:
    """Symmetric MAPE in %; a day with y = pred = 0 counts as zero error."""
    denom = np.abs(y) + np.abs(pred)
    ratio = np.divide(2 * np.abs(y - pred), denom, out=np.zeros_like(denom, dtype=float),
                      where=denom != 0)
    return float(100 * np.mean(ratio))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def evaluate(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"mape": mape(y, pred), "smape": smape(y, pred), "rmse": rmse(y, pred)}


def seasonal_naive(df: pd.DataFrame) -> np.ndarray:
    """Baseline: forecast = sales on the same weekday one week earlier."""
    return df["lag_7"].to_numpy()


def train_lightgbm(train: pd.DataFrame, cfg: dict[str, Any]) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**cfg["model"]["lightgbm"], random_state=cfg["seed"])
    model.fit(model_input(train, cfg), train[TARGET])
    return model


def plot_feature_importance(model: lgb.LGBMRegressor, path: Path) -> None:
    """Bar chart of total gain per feature (how much each feature reduced the loss)."""
    importance = pd.Series(
        model.booster_.feature_importance(importance_type="gain"),
        index=model.booster_.feature_name(),
    ).sort_values()
    fig = Figure(figsize=(7, 4), layout="tight")
    ax = fig.subplots()
    ax.barh(importance.index, importance.values / importance.sum())
    ax.set_xlabel("Share of total gain")
    ax.set_title("LightGBM feature importance")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)


def run(cfg: dict[str, Any]) -> dict[str, dict[str, float]]:
    np.random.seed(cfg["seed"])
    features = pd.read_parquet(resolve(cfg["data"]["features_path"]))
    train, valid = split_train_valid(features, cfg["dates"]["validation_start"])
    y_valid = valid[TARGET].to_numpy()

    results = {"seasonal_naive": evaluate(y_valid, seasonal_naive(valid))}

    model = train_lightgbm(train, cfg)
    results["lightgbm"] = evaluate(y_valid, model.predict(model_input(valid, cfg)))

    for name, metrics in results.items():
        logger.info("%-15s %s", name, "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    importance_path = resolve(cfg["reports"]["feature_importance"])
    plot_feature_importance(model, importance_path)
    logger.info("Saved feature importance plot to %s", importance_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
