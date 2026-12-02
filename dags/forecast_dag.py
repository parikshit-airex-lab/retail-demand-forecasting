"""Weekly retraining pipeline: ingest -> validate -> features -> train -> register.

Each task runs one module from src/ with the project's own Python environment, so Airflow
orchestrates exactly the code you run by hand (no duplicated logic). If a task fails
(e.g. the data-quality gate), the downstream tasks do not run.
"""

import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, chain

CODE_DIR = "/opt/project-git/repo"  # main branch synced from GitHub by git-sync (read-only)
PYTHON = "/opt/project-venv/bin/python"  # venv built from uv.lock in Dockerfile.airflow
# data/ and reports/ are mounted under DATA_ROOT=/opt/project (set in docker-compose.yml)
STEPS = ["ingest", "validate", "features", "train", "register"]

with DAG(
    dag_id="retail_demand_forecast",
    description="Retrain the store-item demand model and promote the best run to champion",
    schedule="0 6 * * 1",  # cron: minute 0, hour 6, any day of month, any month, Monday
    start_date=pendulum.datetime(2026, 1, 1, tz="Asia/Kolkata"),
    catchup=False,  # don't back-fill the Mondays missed since start_date
    max_active_runs=1,  # runs share data files and the registry, so never overlap
    default_args={"retries": 1, "retry_delay": pendulum.duration(minutes=1)},
    tags=["retail", "mlops"],
):
    chain(
        *[
            BashOperator(task_id=step, bash_command=f"cd {CODE_DIR} && {PYTHON} -m src.{step}")
            for step in STEPS
        ]
    )
