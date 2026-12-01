"""API: endpoints, request validation and errors, with a fake model and synthetic sales.

No MLflow server or real data needed: the two loaders used at startup are replaced.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.serve import app as app_module


class Lag7Model:
    """Stand-in model whose forecast is lag_7, so the expected answer is known exactly."""

    def predict(self, x: pd.DataFrame):
        return x["lag_7"].to_numpy()


@pytest.fixture
def client(monkeypatch, sales):
    monkeypatch.setattr(app_module, "load_champion", lambda cfg: (Lag7Model(), "test"))
    monkeypatch.setattr(app_module, "load_sales", lambda cfg: app_module.split_by_series(sales))
    with TestClient(app_module.app) as c:  # `with` runs the startup (lifespan) code
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_version": "test", "last_known_date": "2017-03-01"}


def test_predict_future_day_uses_sales_seven_days_earlier(client, sales):
    response = client.post("/predict", json={"store": 3, "item": 17, "date": "2017-03-05"})

    assert response.status_code == 200
    series = sales[(sales["store"] == 3) & (sales["item"] == 17)].set_index("date")["sales"]
    expected = series[pd.Timestamp("2017-02-26")]
    assert response.json() == {
        "store": 3, "item": 17, "date": "2017-03-05",
        "forecast": float(expected), "model_version": "test",
    }


def test_predict_beyond_horizon_is_rejected(client):
    # last known day 2017-03-01 + 7 days = 2017-03-08 is the last forecastable day
    last_ok = client.post("/predict", json={"store": 3, "item": 17, "date": "2017-03-08"})
    assert last_ok.status_code == 200
    response = client.post("/predict", json={"store": 3, "item": 17, "date": "2017-03-09"})
    assert response.status_code == 422
    assert "at most 7 days" in response.json()["detail"]


def test_predict_unknown_store_is_404(client):
    response = client.post("/predict", json={"store": 99, "item": 17, "date": "2017-03-05"})
    assert response.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"store": "abc", "item": 17, "date": "2017-03-05"},   # not an integer
        {"store": 0, "item": 17, "date": "2017-03-05"},       # below minimum id
        {"store": 3, "item": 17, "date": "05-03-2017"},       # wrong date format
        {"store": 3, "item": 17},                             # missing field
    ],
)
def test_predict_invalid_request_is_422(client, body):
    assert client.post("/predict", json=body).status_code == 422
