"""Step 12 - BigQuery: the sales table in a cloud data warehouse, and the features as SQL.

  upload   : data/raw/train.csv -> BigQuery table <project>.<dataset>.<table> (replaces the table)
  features : compute the features with SQL window functions inside BigQuery, download them and
             check they equal the pandas features (src/features.py) for the same history
Ingest can also read the sales from BigQuery: python -m src.ingest --source bigquery

Auth: Application Default Credentials (gcloud auth application-default login), no key files.
Sandbox (no billing): tables expire 60 days after upload; run `upload` again if the table is gone.

Run: python -m src.bigquery {upload,features} [--config configs/config.yaml]
Needs the `gcp` dependency group: uv sync --active --group gcp
"""

import argparse
import logging
import time
from typing import Any

import pandas as pd
from google.cloud import bigquery

from src.features import KEYS, TARGET, build_features, feature_columns
from src.ingest import COLUMNS, read_csv
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

logger = logging.getLogger(__name__)

SCHEMA = [
    bigquery.SchemaField("date", "DATE", mode="REQUIRED"),
    bigquery.SchemaField("store", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("item", "INT64", mode="REQUIRED"),
    bigquery.SchemaField("sales", "INT64", mode="REQUIRED"),
]


def get_client(cfg: dict[str, Any]) -> bigquery.Client:
    """Client for the configured project; credentials are found via ADC."""
    return bigquery.Client(project=cfg["gcp"]["project_id"], location=cfg["gcp"]["location"])


def table_id(cfg: dict[str, Any]) -> str:
    g = cfg["gcp"]
    return f"{g['project_id']}.{g['dataset']}.{g['table']}"


def upload_sales(client: bigquery.Client, cfg: dict[str, Any]) -> None:
    """Load the raw CSV into BigQuery with a load job (free in the sandbox, unlike INSERT)."""
    g = cfg["gcp"]
    dataset = bigquery.Dataset(f"{g['project_id']}.{g['dataset']}")
    dataset.location = g["location"]
    client.create_dataset(dataset, exists_ok=True)

    df = read_csv(cfg["data"]["raw_csv"])
    df["date"] = df["date"].dt.date  # Python dates map to BigQuery DATE (no time part)
    job_config = bigquery.LoadJobConfig(schema=SCHEMA, write_disposition="WRITE_TRUNCATE")
    client.load_table_from_dataframe(df, table_id(cfg), job_config=job_config).result()

    table = client.get_table(table_id(cfg))
    logger.info("Loaded %d rows into %s (expires %s)", table.num_rows, table_id(cfg), table.expires)


def query_to_pandas(client: bigquery.Client, sql: str) -> pd.DataFrame:
    """Run a query and return it with the same dtypes as our pandas code uses."""
    job = client.query(sql)
    df = job.to_dataframe(create_bqstorage_client=False)  # plain REST download, no extra API
    logger.info("Query processed %.1f MB in BigQuery", job.total_bytes_processed / 1e6)

    # BigQuery returns DATE as db-dtypes "dbdate" and INT64 as nullable Int64
    df["date"] = df["date"].astype("datetime64[ns]")
    ints = [c for c in df.columns if str(df[c].dtype) == "Int64"]
    return df.astype({c: "int64" for c in ints})


def read_sales(client: bigquery.Client, cfg: dict[str, Any]) -> pd.DataFrame:
    """The full sales table (used by ingest when the source is bigquery)."""
    return query_to_pandas(client, f"SELECT {', '.join(COLUMNS)} FROM `{table_id(cfg)}`")


def features_sql(cfg: dict[str, Any]) -> str:
    """BigQuery SQL computing the same features as features.build_features on the history."""
    fcfg = cfg["features"]
    horizon = fcfg["horizon"]
    if min(fcfg["lags"]) < horizon:
        raise ValueError("All lags must be >= horizon, otherwise features leak the future.")

    exprs = [f"CAST(LAG(sales, {lag}) OVER w AS FLOAT64) AS lag_{lag}" for lag in fcfg["lags"]]
    for window in fcfg["rolling_windows"]:
        # the `window` rows ending `horizon` rows back; NULL until that frame is complete
        frame = f"(w ROWS BETWEEN {horizon + window - 1} PRECEDING AND {horizon} PRECEDING)"
        exprs.append(
            f"IF(COUNT(sales) OVER {frame} = {window}, AVG(sales) OVER {frame}, NULL)"
            f" AS rolling_mean_{window}"
        )
    exprs += [
        "MOD(EXTRACT(DAYOFWEEK FROM date) + 5, 7) AS day_of_week",  # Sunday=1 -> Monday=0
        "EXTRACT(MONTH FROM date) AS month",
        "EXTRACT(ISOWEEK FROM date) AS week_of_year",
    ]
    computed = ",\n    ".join(exprs)
    not_null = " AND ".join(f"{c} IS NOT NULL" for c in feature_columns(cfg))
    output = ", ".join(["date"] + feature_columns(cfg) + [TARGET])
    order = ", ".join(KEYS + ["date"])

    return f"""
WITH features AS (
  SELECT
    date, store, item, sales,
    {computed}
  FROM `{table_id(cfg)}`
  WHERE date < DATE '{cfg["dates"]["production_start"]}'  -- history only, like features.py
  WINDOW w AS (PARTITION BY store, item ORDER BY date)
)
SELECT {output}
FROM features
WHERE {not_null}
ORDER BY {order}
"""


def check_features(client: bigquery.Client, cfg: dict[str, Any]) -> None:
    """Fail loudly if the SQL features differ from the pandas features."""
    start = time.perf_counter()
    sql_features = query_to_pandas(client, features_sql(cfg))
    elapsed = time.perf_counter() - start
    logger.info("BigQuery: %d rows (query + download) in %.1f s", len(sql_features), elapsed)

    expected = build_features(pd.read_parquet(resolve(cfg["data"]["history_path"])), cfg)
    pd.testing.assert_frame_equal(sql_features, expected, check_dtype=False)
    logger.info("BigQuery SQL features == pandas features (%d rows x %d columns)", *expected.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["upload", "features"])
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    client = get_client(cfg)
    if args.command == "upload":
        upload_sales(client, cfg)
    else:
        check_features(client, cfg)


if __name__ == "__main__":
    main()
