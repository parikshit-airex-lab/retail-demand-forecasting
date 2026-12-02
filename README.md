# Retail Demand Forecasting — end-to-end MLOps

Forecast daily sales per store–item (10 stores × 50 items, Kaggle "Store Item Demand Forecasting Challenge") and run the model like a production system.

> Work in progress. Full architecture, run instructions and results come in Phase 5.

## Setup

```bash
uv venv retail_venv --python 3.11   # create an empty virtual environment
source retail_venv/bin/activate
uv sync --active                    # install the exact pinned deps from uv.lock into it
python -m src.ingest     # step 1: data/raw/train.csv -> data/processed/{history,production}.parquet
python -m src.features   # step 2: lag / rolling / calendar features -> data/processed/features.parquet
```

## MLflow (steps 3–4)

```bash
# terminal 1: tracking server (runs in mlflow_data/mlflow.db, files in mlflow_data/mlartifacts/)
mlflow server --backend-store-uri sqlite:///mlflow_data/mlflow.db \
  --artifacts-destination ./mlflow_data/mlartifacts --host 127.0.0.1 --port 5000

# terminal 2
python -m src.train      # baseline vs LightGBM, logged to MLflow
python -m src.register   # best run -> store_demand_forecaster@champion
```
UI: http://localhost:5000

## Serving API (step 5)

```bash
uvicorn src.serve.app:app --host 127.0.0.1 --port 8000   # needs the MLflow server running
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"store": 3, "item": 17, "date": "2018-01-05"}'
```
Interactive docs: http://localhost:8000/docs. Forecasts are possible up to 7 days after the last known
sales date (2017-12-31 → 2018-01-07).

## Data quality and tests (steps 7–8)

```bash
python -m src.validate                                   # Great Expectations gate; exit 1 on failure
python -m src.validate --file data/corrupted/nulls.parquet
pytest -v                                                # 24 tests, ~6 s, no MLflow/real data needed
ruff check src tests
```

## Docker (step 6)

MLflow server + API + Airflow + git-sync in containers, using the same `mlflow_data/` and `data/`.
Stop any local MLflow/uvicorn on ports 5000/8000 first.

```bash
cd docker
printf "UID=$(id -u)\nGID=$(id -g)\n" > .env   # once: containers write files as you, not root
docker compose up --build                       # Ctrl+C to stop, or add -d to run in background
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"store": 3, "item": 17, "date": "2018-01-05"}'
docker compose down
```

## Airflow, CI and deployment (steps 9–10)

```
dev branch ──push──► GitHub Actions (airflow_ci.yml): ruff + ruff format + pytest
                     + DAG integrity (Airflow 3.3.2) + docker build api/airflow
           ──PR──►   main (protected: PR required, all 3 CI jobs green)
                     ──git-sync (every 5 min)──► Airflow on Pascal runs the merged code
```

- DAG `retail_demand_forecast`: ingest → validate → features → train → register, Mondays 06:00 IST,
  `catchup=False`, `max_active_runs=1`. UI: http://localhost:8080 (user `admin`, password via
  `docker compose logs airflow | grep "Password for user"`).
- Airflow reads `dags/` and `src/` from the git-synced `main` branch, not from the working copy.
  Changes to `pyproject.toml`, `uv.lock` or a Dockerfile still need `docker compose build airflow`.
- Pause scheduling with the DAG toggle in the UI; stop everything with `docker compose down`.
