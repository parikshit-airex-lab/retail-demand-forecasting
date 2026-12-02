"""DAG integrity: the DAG file loads in Airflow without errors and has the expected shape.

Needs Airflow installed, so it runs in the CI job `dag-integrity` (pytest ... --noconftest)
and is skipped in the normal test run, where Airflow is not installed.
"""

from pathlib import Path

import pytest

pytest.importorskip("airflow")
from airflow.dag_processing.dagbag import DagBag  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DAG_ID = "retail_demand_forecast"
STEPS = ["ingest", "validate", "features", "train", "register"]


@pytest.fixture(scope="module")
def dagbag() -> DagBag:
    return DagBag(dag_folder=ROOT / "dags")  # Airflow 3 loads example DAGs separately


def test_dags_import_without_errors(dagbag):
    assert dagbag.import_errors == {}


def test_tasks_run_in_pipeline_order(dagbag):
    dag = dagbag.dags[DAG_ID]
    assert [t.task_id for t in dag.topological_sort()] == STEPS
    for upstream, downstream in zip(STEPS, STEPS[1:], strict=False):
        assert dag.get_task(upstream).downstream_task_ids == {downstream}


def test_schedule_is_weekly_on_monday_without_catchup(dagbag):
    dag = dagbag.dags[DAG_ID]
    assert dag.schedule == "0 6 * * 1"
    assert dag.catchup is False
    assert dag.max_active_runs == 1


@pytest.mark.parametrize("step", STEPS)
def test_each_task_runs_an_existing_src_module(dagbag, step):
    """Tasks only call our modules (no duplicated logic), and each module exists."""
    task = dagbag.dags[DAG_ID].get_task(step)
    assert f"-m src.{step}" in task.bash_command
    assert (ROOT / "src" / f"{step}.py").exists()
