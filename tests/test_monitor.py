"""Drift detection and the retraining decision on synthetic data (no MLflow or real data)."""

from typing import Any

import pandas as pd
import pytest

pytest.importorskip("evidently")  # skipped if the `monitor` dependency group is not installed

from src.features import build_features  # noqa: E402
from src.monitor import PREDICTION, drift_report, drifted_columns, summarize, to_datasets  # noqa: E402

SHIFTED = ["lag_7", "lag_14", "lag_28", "rolling_mean_7", "rolling_mean_28", "sales", PREDICTION]


@pytest.fixture
def periods(sales: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two periods of the same stationary synthetic data; prediction = seasonal naive (lag_7).

    Whole weeks (14 days vs the next 7) so that every weekday has the same share in both.
    """
    df = build_features(sales, cfg)
    df[PREDICTION] = df["lag_7"]
    days = df["date"].drop_duplicates().sort_values().reset_index(drop=True)
    return df[df["date"] < days[14]], df[df["date"].between(days[14], days[20])]


def test_no_drift_between_periods_from_the_same_distribution(periods, cfg) -> None:
    reference, current = periods
    assert drifted_columns(drift_report(*to_datasets(reference, current, cfg), cfg)) == []


def test_shifted_sales_level_is_detected_as_drift(periods, cfg) -> None:
    reference, current = periods
    current = current.assign(**{c: current[c] + 50 for c in SHIFTED})  # sales level jumps by 50

    drifted = drifted_columns(drift_report(*to_datasets(reference, current, cfg), cfg))
    assert sorted(drifted) == sorted(SHIFTED)  # day_of_week did not change


def test_retraining_recommended_only_when_smape_rises_beyond_limit(periods, cfg) -> None:
    reference, current = (df.assign(**{PREDICTION: df["sales"] * 1.1}) for df in periods)
    assert not summarize(reference, current, [], cfg)["retrain_recommended"]  # same 10% error

    worse = current.assign(**{PREDICTION: current["sales"] * 1.5})  # 50% over-forecast
    summary = summarize(reference, worse, [], cfg)
    assert summary["smape_increase"] > cfg["monitoring"]["max_smape_increase"]
    assert summary["retrain_recommended"]
