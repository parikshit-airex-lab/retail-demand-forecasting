"""Step 2 - Features: lags, leak-free rolling means and calendar features per store-item series.

Assumes every store-item series has one row per day with no gaps (checked in validate.py),
so shifting by n rows equals going back n days.

Run: python -m src.features [--config configs/config.yaml]
"""

import argparse
import logging
from typing import Any

import pandas as pd

from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

logger = logging.getLogger(__name__)

KEYS = ["store", "item"]
TARGET = "sales"


def feature_columns(cfg: dict[str, Any]) -> list[str]:
    """Model input columns, in a fixed order (shared by train and serve)."""
    lags = [f"lag_{lag}" for lag in cfg["features"]["lags"]]
    rolls = [f"rolling_mean_{w}" for w in cfg["features"]["rolling_windows"]]
    return KEYS + lags + rolls + ["day_of_week", "month", "week_of_year"]


def add_lag_features(df: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    sales = df.groupby(KEYS)[TARGET]
    for lag in lags:
        df[f"lag_{lag}"] = sales.shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list[int], horizon: int) -> pd.DataFrame:
    """Mean of sales over `window` days ending `horizon` days before each row (shift, then roll)."""
    sales = df.groupby(KEYS)[TARGET]
    for w in windows:
        df[f"rolling_mean_{w}"] = sales.transform(
            lambda s, w=w: s.shift(horizon).rolling(w, min_periods=w).mean()
        )
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["day_of_week"] = df["date"].dt.dayofweek  # Monday = 0
    df["month"] = df["date"].dt.month
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int64")
    return df


def model_input(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Select feature columns and make store/item categorical with fixed category sets.

    Done at model time (not stored) because Parquet does not round-trip integer categories.
    Fixed sets mean training and serving always encode store/item identically.
    """
    x = df[feature_columns(cfg)].copy()
    x["store"] = pd.Categorical(x["store"], categories=range(1, cfg["data"]["n_stores"] + 1))
    x["item"] = pd.Categorical(x["item"], categories=range(1, cfg["data"]["n_items"] + 1))
    return x


def build_features(sales: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Return date, features and target (store/item stay integers; see model_input).

    Rows without full lag history are dropped. The target may be NaN (future dates when serving).
    """
    fcfg = cfg["features"]
    if min(fcfg["lags"]) < fcfg["horizon"]:
        raise ValueError("All lags must be >= horizon, otherwise features leak the future.")

    df = sales.sort_values(KEYS + ["date"]).reset_index(drop=True)
    df = add_lag_features(df, fcfg["lags"])
    df = add_rolling_features(df, fcfg["rolling_windows"], fcfg["horizon"])
    df = add_calendar_features(df)

    df = df.dropna(subset=feature_columns(cfg)).reset_index(drop=True)
    return df[["date"] + feature_columns(cfg) + [TARGET]]


def split_train_valid(df: pd.DataFrame, validation_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split: everything before validation_start is train, the rest is validation."""
    is_valid = df["date"] >= pd.Timestamp(validation_start)
    return df[~is_valid].reset_index(drop=True), df[is_valid].reset_index(drop=True)


def run(cfg: dict[str, Any]) -> None:
    history = pd.read_parquet(resolve(cfg["data"]["history_path"]))
    features = build_features(history, cfg)
    logger.info("Dropped %d warm-up rows without full lag history", len(history) - len(features))

    train, valid = split_train_valid(features, cfg["dates"]["validation_start"])
    for name, part in [("train", train), ("valid", valid)]:
        logger.info(
            "%s: %d rows (%s to %s)",
            name,
            len(part),
            part["date"].min().date(),
            part["date"].max().date(),
        )

    path = resolve(cfg["data"]["features_path"])
    features.to_parquet(path, index=False)
    logger.info("Wrote %d rows x %d columns to %s", *features.shape, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
