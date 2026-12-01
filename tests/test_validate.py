"""Data quality gate: clean data passes, each kind of corruption is caught."""

import pandas as pd
import pytest

from src.validate import DataValidationError, validate_sales


def test_clean_data_passes(sales, cfg):
    validate_sales(sales, cfg, name="clean")  # raises if any check fails


def _null_sales(df):
    df = df.copy()
    df.loc[5, "sales"] = None
    return df


def _negative_sales(df):
    df = df.copy()
    df.loc[5, "sales"] = -1
    return df


def _duplicate_row(df):
    return pd.concat([df, df.iloc[[0]]], ignore_index=True)


def _missing_day(df):
    return df.drop(index=10).reset_index(drop=True)  # one series loses one day


def _missing_store(df):
    return df[df["store"] != 7].reset_index(drop=True)


def _extra_item(df):
    return pd.concat([df, df.iloc[[0]].assign(item=51)], ignore_index=True)


@pytest.mark.parametrize(
    "corrupt",
    [_null_sales, _negative_sales, _duplicate_row, _missing_day, _missing_store, _extra_item],
)
def test_corrupted_data_fails(sales, cfg, corrupt):
    with pytest.raises(DataValidationError):
        validate_sales(corrupt(sales), cfg, name=corrupt.__name__)
