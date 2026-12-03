# Retail Demand Forecasting — end-to-end MLOps

[![airflow-ci](https://github.com/parikshit-airex-lab/retail-demand-forecasting/actions/workflows/airflow_ci.yml/badge.svg)](https://github.com/parikshit-airex-lab/retail-demand-forecasting/actions/workflows/airflow_ci.yml)

Forecasts daily unit sales 1–7 days ahead for 500 store–item series (10 stores × 50 items,
Kaggle "Store Item Demand Forecasting Challenge", 2013–2017), and runs the model the way a
production system would: validated data, tracked experiments, a model registry, a serving API,
containers, weekly orchestrated retraining, CI/CD, scalable feature pipelines and drift monitoring.

The last 3 months (2017-10-01 → 12-31) are held back as unseen "production" data.

## Results

Validation period 2017-07-01 → 09-30 (46,000 store-item-days), model trained only on earlier data.

| Model | SMAPE | MAPE | RMSE |
|---|---|---|---|
| Seasonal naive (sales 7 days earlier) | 15.52 | 16.09 | 12.18 |
| **LightGBM** (champion) | **11.06** | **11.26** | **8.57** |
| Improvement | −28.8% | −30.0% | −29.6% |

Monitoring on the held-back production period (Evidently, [step 13](#monitoring-step-13)):

| | Validation (Jul–Sep) | Production (Oct–Dec) |
|---|---|---|
| SMAPE | 11.06 | 12.53 (+13.3%) |
| RMSE | 8.57 | 7.72 |
| Drifted columns | — | 7 of 8 (all sales-based) |

Production SMAPE rose by 13.3%, above the 10% limit, so the monitor recommends retraining. RMSE
fell anyway because Q4 sales are smaller (RMSE is in sales units), which is why the decision
uses the scale-free SMAPE.

Other checks: the same features computed in **pandas, PySpark and BigQuery SQL** are identical
(850,000 rows × 12 columns); offline and API forecasts are identical (no training/serving skew);
40 automated tests run in CI on every push.

## Architecture

```mermaid
flowchart LR
    subgraph sources[Data sources]
        CSV[Kaggle train.csv]
        BQ[(BigQuery<br/>retail.sales)]
    end

    subgraph pipeline["Weekly pipeline (Airflow DAG, Mondays 06:00 IST)"]
        direction LR
        I[ingest] --> V[validate<br/>Great Expectations] --> F[features<br/>lags, rolling, calendar] --> T[train<br/>baseline + LightGBM] --> R[register<br/>best run → @champion]
    end

    CSV --> I
    BQ --> I
    CSV -. upload .-> BQ

    T -- params, metrics, model --> ML[(MLflow tracking<br/>+ model registry)]
    R -- alias champion --> ML
    ML -- loads champion --> API[FastAPI predict endpoint<br/>Docker]
    ML -- loads champion --> MON[Evidently monitor<br/>drift + regression reports]

    F -. same features .- SP[PySpark features]
    F -. same features .- SQL[BigQuery SQL features]
```

```mermaid
flowchart LR
    DEV[dev branch] -- push --> CI[GitHub Actions<br/>ruff · pytest · DAG integrity · docker build]
    CI -- PR, all checks green --> MAIN[main<br/>protected]
    MAIN -- git-sync every 5 min --> AF[Airflow on the server<br/>runs merged code only]
```

## Tech stack

| Step | What | Tool | Code |
|---|---|---|---|
| 1 | Ingest CSV or BigQuery, hold back last 3 months | pandas | [src/ingest.py](src/ingest.py) |
| 2 | Leak-free features for a 7-day horizon | pandas | [src/features.py](src/features.py) |
| 3 | Baseline vs LightGBM, experiment tracking | LightGBM, MLflow | [src/train.py](src/train.py) |
| 4 | Best run → registry alias `champion` | MLflow registry | [src/register.py](src/register.py) |
| 5 | Forecast API | FastAPI, Pydantic | [src/serve/app.py](src/serve/app.py) |
| 6 | MLflow + API + Airflow + git-sync containers | Docker Compose | [docker/](docker/) |
| 7 | Data-quality gate | Great Expectations | [src/validate.py](src/validate.py) |
| 8 | Unit tests | pytest | [tests/](tests/) |
| 9 | Weekly retraining DAG | Airflow 3 | [dags/forecast_dag.py](dags/forecast_dag.py) |
| 10 | CI, branch protection, pull-based deploy | GitHub Actions, git-sync | [.github/workflows/airflow_ci.yml](.github/workflows/airflow_ci.yml) |
| 11 | Same features on Spark | PySpark | [src/features_spark.py](src/features_spark.py) |
| 12 | Warehouse source + features in SQL | BigQuery | [src/bigquery.py](src/bigquery.py) |
| 13 | Drift and performance monitoring | Evidently | [src/monitor.py](src/monitor.py) |

## Key design decisions

- **No leakage for a 7-day horizon.** Every feature uses sales at least 7 days old: lags 7/14/28
  and rolling means of the 7 or 28 days ending 7 days back. A test perturbs future sales and
  checks that no feature changes. The train/validation split is by time, never random.
- **One feature function for training and serving.** The API calls the same `build_features` as
  training, so offline and online forecasts are identical.
- **Registry alias instead of version numbers.** The API and the monitor load
  `models:/store_demand_forecaster@champion`; promoting a new model needs no code change.
- **Data-quality gate before training.** Great Expectations checks nulls, negative sales, the
  store/item sets, duplicate keys and a complete daily grid; a failure stops the DAG.
- **Only reviewed code reaches production.** `main` requires a PR with green CI; Airflow runs
  the code that git-sync pulls from `main`, not the working copy.
- **Config-driven and seeded.** Paths, dates, features and hyperparameters live in
  [configs/config.yaml](configs/config.yaml); dependencies are pinned in `uv.lock`.
- **Heavy tools kept out of the production images.** PySpark, BigQuery and Evidently are in
  optional dependency groups (`spark`, `gcp`, `monitor`); the Docker images install only the
  pipeline and serving dependencies.

## Project structure

```
configs/config.yaml        all paths, dates, features, model and monitoring settings
src/                       one module per step, each runnable as python -m src.<module>
  serve/app.py             FastAPI app
tests/                     pytest suite (synthetic data; no MLflow, GCP or real data needed)
dags/forecast_dag.py       Airflow DAG: ingest → validate → features → train → register
docker/                    Dockerfiles (API, Airflow) and docker-compose.yml
.github/workflows/         CI: lint + tests, DAG integrity, Docker builds
reports/                   feature importance, monitoring summary (HTML reports are generated)
data/                      raw/ and processed/ (not committed)
mlflow_data/               MLflow database and artifacts (not committed)
```

## Quickstart

Requirements: Linux, [uv](https://docs.astral.sh/uv/), Python 3.11 (uv installs it), a Kaggle
account. Optional: Docker (step 6, 9), Java 17+ (step 11), a GCP project (step 12).

```bash
git clone https://github.com/parikshit-airex-lab/retail-demand-forecasting.git
cd retail-demand-forecasting
uv venv retail_venv --python 3.11 && source retail_venv/bin/activate
uv sync --active                     # pinned deps from uv.lock (add --group spark/gcp/monitor as needed)

# data: accept the competition rules on Kaggle first, token in ~/.kaggle/kaggle.json
uvx kaggle competitions download -c demand-forecasting-kernels-only -p data/raw   # uvx: run without installing
unzip data/raw/demand-forecasting-kernels-only.zip train.csv -d data/raw

# MLflow server (separate terminal, or append & to run in the background)
mlflow server --backend-store-uri sqlite:///mlflow_data/mlflow.db \
  --artifacts-destination ./mlflow_data/mlartifacts --host 127.0.0.1 --port 5000

python -m src.ingest      # train.csv → data/processed/history.parquet + production.parquet
python -m src.validate    # data-quality gate (exit code 1 on failure)
python -m src.features    # → data/processed/features.parquet
python -m src.train       # baseline + LightGBM, logged to MLflow (UI: http://localhost:5000)
python -m src.register    # best run by SMAPE → store_demand_forecaster@champion
```

## Running each part

### Serving API (step 5)

```bash
uvicorn src.serve.app:app --host 127.0.0.1 --port 8000      # needs the MLflow server
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"store": 3, "item": 17, "date": "2018-01-05"}'
```
Docs at http://localhost:8000/docs. Forecasts go up to 7 days past the last known sales date
(2017-12-31 → 2018-01-07); further dates return 422, unknown stores/items 404.

### Docker: MLflow + API + Airflow + git-sync (steps 6, 9, 10)

Stop any local MLflow/uvicorn on ports 5000/8000 first.

```bash
cd docker
printf "UID=$(id -u)\nGID=$(id -g)\n" > .env    # once: containers write files as you, not root
docker compose up --build -d
docker compose logs airflow | grep "Password for user"   # Airflow UI login (user admin)
docker compose down
```
MLflow http://localhost:5000, API http://localhost:8000, Airflow http://localhost:8080.

- DAG `retail_demand_forecast`: Mondays 06:00 IST, `catchup=False`, `max_active_runs=1`, one
  retry per task. Pause scheduling with the DAG toggle in the UI.
- Airflow reads `dags/` and `src/` from the git-synced `main` branch. Changes to
  `pyproject.toml`, `uv.lock` or a Dockerfile need `docker compose build airflow`.

### Data quality and tests (steps 7, 8, 10)

```bash
python -m src.validate --file data/corrupted/nulls.parquet   # a corrupted copy fails the gate
pytest -v                        # 32 tests, ~20 s (Spark tests need Java; groups optional)
ruff check src tests dags && ruff format --check src tests dags
```
CI ([airflow_ci.yml](.github/workflows/airflow_ci.yml)) runs on every push: ruff, all tests with
every dependency group, the DAG integrity test (8 tests) on Airflow 3.3.2, then both Docker builds.

### PySpark features (step 11)

```bash
uv sync --active --group spark --group gcp --group monitor   # plain `uv sync` removes these groups
python -m src.features_spark   # → data/processed/features_spark/ (folder of part files)
```
Spark window functions (`lag`, `avg` over `rowsBetween(-34, -7)`) in local mode with 4 threads.
At this size pandas is faster (0.5 s vs ~7 s, mostly Spark's fixed start-up cost); Spark pays
off once the data no longer fits on one machine.

### BigQuery (step 12)

```bash
gcloud auth application-default login --no-launch-browser   # Application Default Credentials
python -m src.bigquery upload            # train.csv → retail-forecast-513013.retail.sales
python -m src.bigquery features          # SQL window-function features == pandas, else error
python -m src.ingest --source bigquery   # step 1 reading from the warehouse
```
No key files: credentials stay in `~/.config/gcloud/`. The free sandbox deletes tables 60 days
after upload; run `upload` again if the table is gone.

### Monitoring (step 13)

```bash
python -m src.monitor   # needs the MLflow server; writes reports/data_drift.html,
                        # reports/regression.html and reports/monitoring_summary.json
```
Reference = validation period, current = production period; the champion never trained on
either. Month and week-of-year are excluded from the drift check because the two periods cover
different months by definition.

## Screenshots

**MLflow run of the champion:** LightGBM metrics next to the seasonal-naive baseline, parameters,
and the registered model version.
![MLflow run with metrics and parameters](docs/images/mlflow_runs.png)

**MLflow model registry:** four versions, the alias `champion` on version 4.
![MLflow registry with champion alias](docs/images/mlflow_registry.png)

**FastAPI `/docs`:** a forecast request answered by the champion (version 4).
![FastAPI predict request and response](docs/images/api_docs.png)

**Airflow:** a successful run of the weekly DAG, ingest → validate → features → train → register.
![Airflow DAG run graph](docs/images/airflow_dag.png)

**GitHub Actions:** lint and tests, DAG integrity, then Docker builds.
![GitHub Actions CI run](docs/images/ci.png)

**Evidently data drift report:** validation period vs held-back production period.
![Evidently data drift summary](docs/images/drift_report.png)

## Limitations and next steps

- Monitoring runs by hand; the next step is a DAG task that triggers retraining when
  `retrain_recommended` is true.
- Airflow runs in `standalone` mode (one container, SQLite); production would use a scheduler,
  workers and Postgres. MLflow also uses SQLite.
- Docker images are large (API 2.4 GB, Airflow 5.5 GB), mostly from MLflow and Great
  Expectations dependencies; a slimmer serving image would load the model with LightGBM only.
- One global model for all 500 series; no promotions, prices or holidays (not in the dataset).
