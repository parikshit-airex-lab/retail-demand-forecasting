"""Step 7 - Validate: data-quality gate with Great Expectations.

Checks the ingested sales tables and raises DataValidationError if any check fails,
so the pipeline stops before features and training run on bad data.

Run: python -m src.validate [--config configs/config.yaml]
     python -m src.validate --file some_table.parquet     # check any file instead
"""

import argparse
import logging
import os
from typing import Any

import pandas as pd

from src.ingest import COLUMNS
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging

os.environ.setdefault("GX_ANALYTICS_ENABLED", "False")  # no usage telemetry; read at import
import great_expectations as gx  # noqa: E402
import great_expectations.expectations as gxe  # noqa: E402

logger = logging.getLogger(__name__)


class DataValidationError(Exception):
    """Raised when the data fails one or more expectations."""


def build_suite(df: pd.DataFrame, cfg: dict[str, Any]) -> gx.ExpectationSuite:
    n_stores, n_items = cfg["data"]["n_stores"], cfg["data"]["n_items"]
    n_days = (df["date"].max() - df["date"].min()).days + 1

    suite = gx.ExpectationSuite(name="sales")
    for column in COLUMNS:
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=column))
    suite.add_expectation(gxe.ExpectColumnValuesToBeBetween(column="sales", min_value=0))
    suite.add_expectation(
        gxe.ExpectColumnDistinctValuesToEqualSet(
            column="store", value_set=list(range(1, n_stores + 1))
        )
    )
    suite.add_expectation(
        gxe.ExpectColumnDistinctValuesToEqualSet(
            column="item", value_set=list(range(1, n_items + 1))
        )
    )
    suite.add_expectation(
        gxe.ExpectCompoundColumnsToBeUnique(column_list=["date", "store", "item"])
    )
    # Continuous dates: with unique keys and exactly the expected stores/items, a row count of
    # days x stores x items means every store-item series has every day between min and max.
    suite.add_expectation(gxe.ExpectTableRowCountToEqual(value=n_days * n_stores * n_items))
    return suite


def validate_sales(df: pd.DataFrame, cfg: dict[str, Any], name: str) -> None:
    """Run the suite on one table; log every check and raise if any failed."""
    batch = (
        gx.get_context(mode="ephemeral")
        .data_sources.add_pandas("pandas")
        .add_dataframe_asset(name)
        .add_batch_definition_whole_dataframe("all")
        .get_batch(batch_parameters={"dataframe": df})
    )
    result = batch.validate(build_suite(df, cfg))

    failures = []
    for check in result.results:
        exp = check.expectation_config
        label = f"{exp.type}({exp.kwargs.get('column') or exp.kwargs.get('column_list', '')})"
        if check.success:
            logger.info("PASS %s: %s", name, label)
        else:
            details = {
                k: v
                for k, v in check.result.items()
                if k in ("observed_value", "unexpected_count", "partial_unexpected_list")
            }
            logger.error("FAIL %s: %s %s", name, label, details)
            failures.append(label)

    if failures:
        raise DataValidationError(f"{name}: {len(failures)} check(s) failed: {failures}")
    logger.info("%s: all %d checks passed (%d rows)", name, len(result.results), len(df))


def run(cfg: dict[str, Any]) -> None:
    for key in ["history_path", "production_path"]:
        df = pd.read_parquet(resolve(cfg["data"][key]))
        validate_sales(df, cfg, name=key.removesuffix("_path"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--file", help="validate this Parquet file instead of the configured ones")
    args = parser.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    if args.file:
        validate_sales(pd.read_parquet(args.file), cfg, name=args.file)
    else:
        run(cfg)


if __name__ == "__main__":
    main()
