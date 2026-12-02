"""Step 4 - Register: put the best run's model in the MLflow registry and alias it "champion".

"Best" = lowest validation `selection_metric` among finished runs of the experiment.
Safe to re-run: a run that is already registered is not registered twice.

Run: python -m src.register [--config configs/config.yaml]
"""

import argparse
import logging
from typing import Any

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion

from src.utils import DEFAULT_CONFIG, load_config, setup_logging, tracking_uri

logger = logging.getLogger(__name__)


def best_run(client: MlflowClient, experiment: str, metric: str) -> Run:
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise RuntimeError(f"Experiment {experiment!r} not found; run src.train first.")
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} ASC"],
        max_results=1,
    )
    if not runs:
        raise RuntimeError(f"No finished runs in experiment {experiment!r}.")
    return runs[0]


def get_or_register(client: MlflowClient, run: Run, model_name: str) -> ModelVersion:
    existing = client.search_model_versions(
        f"name = '{model_name}' and run_id = '{run.info.run_id}'"
    )
    if existing:
        return existing[0]
    return mlflow.register_model(run.data.tags["model_uri"], model_name)


def run(cfg: dict[str, Any]) -> ModelVersion:
    mcfg = cfg["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(cfg))
    client = MlflowClient()

    best = best_run(client, mcfg["experiment"], mcfg["selection_metric"])
    version = get_or_register(client, best, mcfg["model_name"])
    client.set_registered_model_alias(mcfg["model_name"], mcfg["alias"], version.version)
    logger.info(
        "%s@%s -> version %s (run %s, %s=%.3f)",
        mcfg["model_name"],
        mcfg["alias"],
        version.version,
        best.info.run_id,
        mcfg["selection_metric"],
        best.data.metrics[mcfg["selection_metric"]],
    )
    return version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
