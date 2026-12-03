"""Step 1 - Ingest: load raw daily sales and hold back the last months as "production" data.

Run: python -m src.ingest [--config configs/config.yaml] [--source csv|bigquery]
"""

import argparse
import logging
from typing import Any

import pandas as pd

from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

logger = logging.getLogger(__name__)

COLUMNS = ["date", "store", "item", "sales"]


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(resolve(path), usecols=COLUMNS, parse_dates=["date"])


def load_sales(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load the full sales table from the configured source, sorted by store, item, date."""
    source = cfg["data"]["source"]
    if source == "csv":
        df = read_csv(cfg["data"]["raw_csv"])
    elif source == "bigquery":
        # imported here: google-cloud-bigquery is in the optional `gcp` group, not in the images
        from src.bigquery import get_client, read_sales

        df = read_sales(get_client(cfg), cfg)
    else:
        raise ValueError(f"Unknown data source: {source!r}")

    df = df[COLUMNS].sort_values(["store", "item", "date"]).reset_index(drop=True)
    logger.info(
        "Loaded %d rows from %s (%s to %s)",
        len(df),
        source,
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def split_holdout(df: pd.DataFrame, production_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split into history (used for training) and held-back production data."""
    is_production = df["date"] >= pd.Timestamp(production_start)
    return df[~is_production].reset_index(drop=True), df[is_production].reset_index(drop=True)


def run(cfg: dict[str, Any]) -> None:
    df = load_sales(cfg)
    history, production = split_holdout(df, cfg["dates"]["production_start"])

    for frame, key in [(history, "history_path"), (production, "production_path")]:
        path = resolve(cfg["data"][key])
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        logger.info(
            "Wrote %d rows (%s to %s) to %s",
            len(frame),
            frame["date"].min().date(),
            frame["date"].max().date(),
            path,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--source", choices=["csv", "bigquery"], help="overrides data.source")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    if args.source:
        cfg["data"]["source"] = args.source
    run(cfg)


if __name__ == "__main__":
    main()
