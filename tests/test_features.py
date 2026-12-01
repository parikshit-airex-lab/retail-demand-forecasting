"""Feature logic: correct lags and rolling means, no leakage, time-based split, fixed encoding."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.features import build_features, model_input, split_train_valid

DAY = pd.Timedelta(days=1)


@pytest.mark.parametrize("lag", [7, 14, 28])
def test_lag_equals_sales_n_days_earlier(sales, cfg, lag):
    features = build_features(sales, cfg)
    earlier = sales.assign(date=sales["date"] + lag * DAY).rename(columns={"sales": "expected"})
    merged = features.merge(earlier, on=["date", "store", "item"])

    assert len(merged) == len(features)  # every feature row has a sale exactly `lag` days before
    np.testing.assert_array_equal(merged[f"lag_{lag}"], merged["expected"])


def test_rolling_mean_covers_window_ending_horizon_days_back(sales, cfg):
    features = build_features(sales, cfg)
    series = sales[(sales["store"] == 3) & (sales["item"] == 17)].set_index("date")["sales"]

    for _, row in features[(features["store"] == 3) & (features["item"] == 17)].iterrows():
        window = series[row["date"] - 13 * DAY : row["date"] - 7 * DAY]  # 7 days, ends 7 days back
        assert row["rolling_mean_7"] == pytest.approx(window.mean())


def test_features_do_not_use_future_sales(sales, cfg):
    """Change all sales after a cutoff: features up to cutoff + horizon must not move."""
    cutoff = pd.Timestamp("2017-02-15")
    horizon = cfg["features"]["horizon"]
    changed = sales.copy()
    changed.loc[changed["date"] > cutoff, "sales"] += 1000

    base, perturbed = build_features(sales, cfg), build_features(changed, cfg)
    up_to = cutoff + horizon * DAY
    pd.testing.assert_frame_equal(
        base[base["date"] <= up_to].drop(columns="sales"),
        perturbed[perturbed["date"] <= up_to].drop(columns="sales"),
    )
    # sanity check that the test can detect a change: the next day does use changed sales
    next_day = up_to + DAY
    assert not base[base["date"] == next_day]["lag_7"].equals(
        perturbed[perturbed["date"] == next_day]["lag_7"]
    )


def test_warmup_rows_dropped_and_no_missing_features(sales, cfg):
    features = build_features(sales, cfg)
    # rolling_mean_28 needs 28 days ending 7 days back -> first full row is day 35
    assert features["date"].min() == sales["date"].min() + 34 * DAY
    assert not features.drop(columns="sales").isna().any().any()


def test_lag_shorter_than_horizon_is_rejected(sales, cfg):
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["features"]["lags"] = [1, 7]
    with pytest.raises(ValueError, match="leak"):
        build_features(sales, bad_cfg)


def test_split_is_time_based(sales, cfg):
    train, valid = split_train_valid(build_features(sales, cfg), "2017-02-20")
    assert train["date"].max() < pd.Timestamp("2017-02-20") <= valid["date"].min()


def test_model_input_encodes_store_item_the_same_for_a_single_row(sales, cfg):
    """A one-row request must get the same category codes as in training (store 3 -> code 2)."""
    features = build_features(sales, cfg)
    store3_item17 = features[(features["store"] == 3) & (features["item"] == 17)]
    one_row = model_input(store3_item17.head(1), cfg)

    assert one_row["store"].cat.codes.iloc[0] == 2
    assert one_row["item"].cat.codes.iloc[0] == 16
    assert len(one_row["store"].cat.categories) == cfg["data"]["n_stores"]
