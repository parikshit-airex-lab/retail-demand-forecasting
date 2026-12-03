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
pytest -v                     # 32 tests, ~20 s, no MLflow/real data/GCP needed (Spark needs Java)
ruff check src tests
```

## PySpark features (step 11)

The same features as `src/features.py`, written with Spark window functions (`lag`, and averages
over the rows from 34 to 7 days back within each store–item series). Spark runs in local mode
(one JVM on this machine, 4 threads).
`tests/test_features_spark.py` proves the output equals the pandas output; on the full history both
give the same 850,000 rows × 12 columns.

```bash
# once: Java 17+ on PATH (JAVA_HOME set) and the optional spark dependency group
uv sync --active --group spark --group gcp --group monitor   # plain `uv sync` removes these groups
python -m src.features_spark   # -> data/processed/features_spark/ (a folder of part files)
```
At this size pandas is faster (0.5 s vs ~7 s, mostly Spark's fixed start-up and scheduling
cost); Spark pays off when the data no longer fits on one machine. PySpark is in its own
dependency group, so the Docker images (`uv sync --no-dev`) don't install it.

## BigQuery (step 12)

The sales table lives in BigQuery (`retail-forecast-513013.retail.sales`, free sandbox) and the
features are also written as SQL window functions (`LAG`, `AVG ... ROWS BETWEEN 34 PRECEDING AND
7 PRECEDING`), computed inside BigQuery and checked against the pandas features.
Authentication uses Application Default Credentials; no key file exists in the project.

```bash
gcloud auth application-default login --no-launch-browser   # once; stores ~/.config/gcloud/...
uv sync --active --group spark --group gcp --group monitor
python -m src.bigquery upload              # data/raw/train.csv -> BigQuery (load job)
python -m src.bigquery features            # SQL features == pandas features, else error
python -m src.ingest --source bigquery     # step 1 reading from BigQuery instead of the CSV
```
Sandbox tables expire 60 days after upload; run `upload` again if the table is gone.

## Monitoring with Evidently (step 13)

Compares the champion on two periods it never trained on: **reference** = validation
(2017-07-01 → 09-30) and **current** = held-back production data (2017-10-01 → 12-31).

```bash
uv sync --active --group spark --group gcp --group monitor
python -m src.monitor    # needs the MLflow server; writes reports/data_drift.html,
                         # reports/regression.html and reports/monitoring_summary.json
```

| | Reference (Jul–Sep) | Current (Oct–Dec) |
|---|---|---|
| SMAPE | 11.06 | 12.53 (+13.3%) |
| MAPE | 11.26 | 12.83 |
| RMSE | 8.57 | 7.72 |

- Drift in 7 of 8 columns (all lags, rolling means, sales and predictions; not `day_of_week`):
  sales are seasonally lower in Q4, so every sales-based feature shifts.
- RMSE falls although the model got worse: RMSE is in sales units and Q4 sales are smaller.
  The decision therefore uses SMAPE (scale-free): +13.3% > +10% limit → retraining recommended.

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
