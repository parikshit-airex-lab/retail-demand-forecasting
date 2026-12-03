"""The Spark features must equal the pandas features exactly (same rows, columns and values)."""

from typing import Any

import pandas as pd
import pytest

pytest.importorskip("pyspark")  # skipped if the `spark` dependency group is not installed

from src.features import build_features  # noqa: E402
from src.features_spark import build_features_spark, get_spark  # noqa: E402


@pytest.fixture(scope="module")
def spark(cfg: dict[str, Any]):
    session = get_spark(cfg)  # starting the JVM takes a few seconds, so once per module
    yield session
    session.stop()


def test_spark_matches_pandas(spark, sales: pd.DataFrame, cfg: dict[str, Any]) -> None:
    expected = build_features(sales, cfg)
    result = build_features_spark(spark.createDataFrame(sales), cfg).toPandas()

    # Integer widths differ (Spark int32 vs pandas int64 for e.g. month), values must not
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_spark_rejects_leaky_lags(spark, sales: pd.DataFrame, cfg: dict[str, Any]) -> None:
    leaky = {**cfg, "features": {**cfg["features"], "lags": [1, 7]}}
    with pytest.raises(ValueError, match="leak"):
        build_features_spark(spark.createDataFrame(sales), leaky)
