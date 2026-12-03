"""Step 11 - The same features as src/features.py, computed with PySpark window functions.

pandas holds the whole table in one process's memory; Spark splits it into partitions and
processes them in parallel (here in local mode: one JVM on this machine, `spark.master` threads).
The output is identical to build_features() (proven in tests/test_features_spark.py), so the
pipeline can move to Spark when the data outgrows one machine without changing the model inputs.

Run: python -m src.features_spark [--config configs/config.yaml]
Needs Java 17+ (JAVA_HOME) and the `spark` dependency group: uv sync --active --group spark
"""

import argparse
import logging
import time
from typing import Any

import pandas as pd
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from src.features import KEYS, TARGET, feature_columns
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

logger = logging.getLogger(__name__)


def get_spark(cfg: dict[str, Any]) -> SparkSession:
    scfg = cfg["spark"]
    spark = (
        SparkSession.builder.appName("retail-features")
        .master(scfg["master"])
        .config("spark.driver.memory", scfg["driver_memory"])
        .config("spark.sql.shuffle.partitions", scfg["shuffle_partitions"])
        .config("spark.sql.session.timeZone", "UTC")  # no time-zone shifts of the dates
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")  # fast pandas <-> Spark
        .config("spark.ui.enabled", "false")  # no web UI on port 4040 (shared server)
        .config("spark.ui.showConsoleProgress", "false")  # no progress bars in the logs
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def rolling_mean(window: int, horizon: int) -> Column:
    """Mean of sales over `window` rows ending `horizon` rows before the current row.

    Same as pandas s.shift(horizon).rolling(window, min_periods=window).mean(): rows whose frame
    is not complete (start of a series) get null instead of a mean over fewer days.
    """
    frame = Window.partitionBy(*KEYS).orderBy("date").rowsBetween(-(horizon + window - 1), -horizon)
    complete = F.count(TARGET).over(frame) == window
    return F.when(complete, F.avg(TARGET).over(frame))


def build_features_spark(sales: DataFrame, cfg: dict[str, Any]) -> DataFrame:
    """Spark version of features.build_features: same rows, columns, order and values."""
    fcfg = cfg["features"]
    if min(fcfg["lags"]) < fcfg["horizon"]:
        raise ValueError("All lags must be >= horizon, otherwise features leak the future.")

    series = Window.partitionBy(*KEYS).orderBy("date")  # one ordered series per store-item
    df = sales
    for lag in fcfg["lags"]:
        # cast: pandas lags are float (NaN forces float); keep the same type here
        df = df.withColumn(f"lag_{lag}", F.lag(TARGET, lag).over(series).cast("double"))
    for w in fcfg["rolling_windows"]:
        df = df.withColumn(f"rolling_mean_{w}", rolling_mean(w, fcfg["horizon"]))

    df = (
        # Spark: Sunday=1 .. Saturday=7; pandas: Monday=0 .. Sunday=6
        df.withColumn("day_of_week", (F.dayofweek("date") + 5) % 7)
        .withColumn("month", F.month("date"))
        .withColumn("week_of_year", F.weekofyear("date"))  # ISO week, like pandas isocalendar()
    )

    columns = ["date"] + feature_columns(cfg) + [TARGET]
    return df.dropna(subset=feature_columns(cfg)).select(*columns).orderBy(*KEYS, "date")


def run(cfg: dict[str, Any]) -> None:
    spark = get_spark(cfg)
    try:
        # Read with pandas, then hand over to Spark: pandas writes nanosecond timestamps, which
        # Spark's Parquet reader rejects (Spark itself writes microseconds).
        history = spark.createDataFrame(pd.read_parquet(resolve(cfg["data"]["history_path"])))

        start = time.perf_counter()
        features = build_features_spark(history, cfg)
        path = resolve(cfg["data"]["spark_features_path"])
        features.write.mode("overwrite").parquet(str(path))  # Spark is lazy: work happens here
        logger.info("Computed and wrote features in %.1f s", time.perf_counter() - start)

        written = spark.read.parquet(str(path))
        n_rows, n_cols = written.count(), len(written.columns)
        logger.info("Wrote %d rows x %d columns to %s/", n_rows, n_cols, path)
    finally:
        spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
