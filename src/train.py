"""Step 3/4 - Train: seasonal-naive baseline vs LightGBM on the validation months,
logged to MLflow (params, metrics, feature-importance plot, config and model).

Needs the MLflow server running (see README).
Run: python -m src.train [--config configs/config.yaml]
"""

import argparse
import logging
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # renders straight to file, no display needed
from mlflow.models import infer_signature

from src.features import TARGET, model_input, split_train_valid
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging, tracking_uri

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


def run_params(cfg: dict[str, Any], train: pd.DataFrame, valid: pd.DataFrame) -> dict[str, Any]:
    """Everything needed to reproduce the run, as flat MLflow params."""
    return {
        **cfg["model"]["lightgbm"],
        "seed": cfg["seed"],
        "horizon": cfg["features"]["horizon"],
        "lags": cfg["features"]["lags"],
        "rolling_windows": cfg["features"]["rolling_windows"],
        "train_start": train["date"].min().date(),
        "validation_start": valid["date"].min().date(),
        "validation_end": valid["date"].max().date(),
        "n_train_rows": len(train),
    }


def run(cfg: dict[str, Any], config_path: str | Path = DEFAULT_CONFIG) -> str:
    """Train, evaluate and log one MLflow run. Returns the run id."""
    np.random.seed(cfg["seed"])
    features = pd.read_parquet(resolve(cfg["data"]["features_path"]))
    train, valid = split_train_valid(features, cfg["dates"]["validation_start"])
    x_valid, y_valid = model_input(valid, cfg), valid[TARGET].to_numpy()

    mlflow.set_tracking_uri(tracking_uri(cfg))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name="lightgbm") as active_run:
        mlflow.log_params(run_params(cfg, train, valid))

        baseline = evaluate(y_valid, seasonal_naive(valid))
        model = train_lightgbm(train, cfg)
        metrics = evaluate(y_valid, model.predict(x_valid))
        # LightGBM metrics as-is (used to pick the champion); baseline with a prefix
        mlflow.log_metrics(metrics | {f"baseline_{k}": v for k, v in baseline.items()})
        for name, values in [("seasonal_naive", baseline), ("lightgbm", metrics)]:
            logger.info("%-15s %s", name, "  ".join(f"{k}={v:.3f}" for k, v in values.items()))

        importance_path = resolve(cfg["reports"]["feature_importance"])
        plot_feature_importance(model, importance_path)
        mlflow.log_artifact(str(importance_path))
        mlflow.log_artifact(str(config_path))

        model_info = mlflow.lightgbm.log_model(
            model, name="model", signature=infer_signature(x_valid, model.predict(x_valid))
        )
        mlflow.set_tag("model_uri", model_info.model_uri)  # used by src.register
        logger.info("Logged run %s to %s", active_run.info.run_id, tracking_uri(cfg))
        return active_run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config), args.config)


if __name__ == "__main__":
    main()
