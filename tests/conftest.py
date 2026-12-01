"""Shared fixtures: the real config and a small synthetic sales table (no real data needed)."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.utils import load_config

N_DAYS = 60
START = pd.Timestamp("2017-01-01")


@pytest.fixture(scope="session")
def cfg() -> dict[str, Any]:
    return load_config()


@pytest.fixture
def sales(cfg: dict[str, Any]) -> pd.DataFrame:
    """Complete daily grid: 60 days x all stores x all items, seeded random sales."""
    grid = pd.MultiIndex.from_product(
        [
            pd.date_range(START, periods=N_DAYS),
            range(1, cfg["data"]["n_stores"] + 1),
            range(1, cfg["data"]["n_items"] + 1),
        ],
        names=["date", "store", "item"],
    ).to_frame(index=False)
    grid["sales"] = np.random.default_rng(0).integers(0, 100, len(grid))
    return grid.sort_values(["store", "item", "date"]).reset_index(drop=True)
