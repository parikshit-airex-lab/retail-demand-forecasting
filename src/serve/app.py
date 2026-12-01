"""Step 5 - Serving: FastAPI app that forecasts daily sales with the champion model.

At startup it loads models:/<model_name>@<alias> from MLflow and all known sales
(history + production). Each request builds features with the same code as training.

Run: uvicorn src.serve.app:app --host 127.0.0.1 --port 8000
"""

import datetime as dt
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from src.features import build_features, model_input
from src.utils import load_config, resolve, setup_logging, tracking_uri

logger = logging.getLogger(__name__)


class PredictRequest(BaseModel):
    store: int = Field(ge=1, description="Store id", examples=[3])
    item: int = Field(ge=1, description="Item id", examples=[17])
    date: dt.date = Field(description="Day to forecast (YYYY-MM-DD)", examples=["2018-01-05"])


class PredictResponse(BaseModel):
    store: int
    item: int
    date: dt.date
    forecast: float = Field(description="Predicted units sold that day")
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    last_known_date: dt.date


def load_champion(cfg: dict[str, Any]) -> tuple[Any, str]:
    """Load the model the alias points to; return it with its registry version."""
    mcfg = cfg["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(cfg))
    version = MlflowClient().get_model_version_by_alias(mcfg["model_name"], mcfg["alias"])
    model = mlflow.lightgbm.load_model(f"models:/{mcfg['model_name']}@{mcfg['alias']}")
    logger.info("Loaded %s@%s (version %s)", mcfg["model_name"], mcfg["alias"], version.version)
    return model, version.version


def split_by_series(sales: pd.DataFrame) -> dict[tuple[int, int], pd.DataFrame]:
    """One DataFrame per (store, item) for fast lookup."""
    return {key: group.reset_index(drop=True) for key, group in sales.groupby(["store", "item"])}


def load_sales(cfg: dict[str, Any]) -> dict[tuple[int, int], pd.DataFrame]:
    """All known daily sales (history + production), split per series."""
    sales = pd.concat(
        [pd.read_parquet(resolve(cfg["data"][key])) for key in ["history_path", "production_path"]]
    )
    return split_by_series(sales)


def features_for_day(series: pd.DataFrame, day: dt.date, cfg: dict[str, Any]) -> pd.DataFrame:
    """Feature row for one future (or past) day of one series; empty if not computable."""
    target = pd.Timestamp(day)
    last = series["date"].max()
    if target > last:
        # unknown future sales are NaN; features only look >= horizon days back, so they
        # stay computable up to last + horizon and become NaN (dropped) after that
        future = pd.DataFrame({"date": pd.date_range(last + pd.Timedelta(days=1), target)})
        future[["store", "item"]] = series[["store", "item"]].iloc[0].to_numpy()
        series = pd.concat([series, future.assign(sales=np.nan)], ignore_index=True)
    features = build_features(series, cfg)
    return features[features["date"] == target]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once at startup: load config, model and sales into app.state."""
    setup_logging()
    cfg = load_config()
    app.state.cfg = cfg
    app.state.model, app.state.model_version = load_champion(cfg)
    app.state.sales = load_sales(cfg)
    app.state.last_known = max(s["date"].max() for s in app.state.sales.values()).date()
    yield


app = FastAPI(title="Store Demand Forecaster", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_version=app.state.model_version,
        last_known_date=app.state.last_known,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    cfg = app.state.cfg
    series = app.state.sales.get((req.store, req.item))
    if series is None:
        raise HTTPException(404, f"Unknown store/item: {req.store}/{req.item}")

    row = features_for_day(series, req.date, cfg)
    if row.empty:
        raise HTTPException(
            422,
            f"Cannot forecast {req.date}: features need enough sales history before it, and "
            f"the date can be at most {cfg['features']['horizon']} days after the last known "
            f"date {app.state.last_known}.",
        )

    forecast = float(app.state.model.predict(model_input(row, cfg))[0])
    return PredictResponse(
        store=req.store,
        item=req.item,
        date=req.date,
        forecast=round(max(forecast, 0.0), 2),  # sales cannot be negative
        model_version=app.state.model_version,
    )
