"""Offline checks of the BigQuery SQL (no GCP access needed).

The full check, SQL result == pandas result on the real data, runs against BigQuery itself:
python -m src.bigquery features
"""

from typing import Any

import pytest

pytest.importorskip("google.cloud.bigquery")  # skipped if the `gcp` group is not installed

from src.bigquery import features_sql, table_id  # noqa: E402


def test_sql_frames_follow_the_config(cfg: dict[str, Any]) -> None:
    sql = features_sql(cfg)
    # lags and rolling frames end `horizon` (7) rows back: same as shift(7) in pandas
    for lag in cfg["features"]["lags"]:
        assert f"LAG(sales, {lag}) OVER w AS FLOAT64) AS lag_{lag}" in sql
    assert "ROWS BETWEEN 13 PRECEDING AND 7 PRECEDING" in sql  # 7-day mean
    assert "ROWS BETWEEN 34 PRECEDING AND 7 PRECEDING" in sql  # 28-day mean
    assert "PARTITION BY store, item ORDER BY date" in sql


def test_sql_reads_history_only(cfg: dict[str, Any]) -> None:
    sql = features_sql(cfg)
    assert f"FROM `{table_id(cfg)}`" in sql
    assert f"date < DATE '{cfg['dates']['production_start']}'" in sql


def test_sql_rejects_leaky_lags(cfg: dict[str, Any]) -> None:
    leaky = {**cfg, "features": {**cfg["features"], "lags": [1, 7]}}
    with pytest.raises(ValueError, match="leak"):
        features_sql(leaky)
