"""Step 13 - Monitoring: data drift and model performance on the held-back production data.

Reference = validation period (2017-07-01 .. 2017-09-30), current = production period
(2017-10-01 .. 2017-12-31). The champion was trained on data before 2017-07-01, so its
predictions for both periods are out-of-sample and comparable.

Writes two Evidently HTML reports (data drift, regression quality) and a small JSON summary with
the decision: retraining is recommended if production SMAPE rose by more than max_smape_increase.

Run: python -m src.monitor [--config configs/config.yaml]
Needs the MLflow server (champion model) and the `monitor` group: uv sync --active --group monitor
"""

import argparse
import json
import logging
from typing import Any

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.core.report import Snapshot
from evidently.presets import DataDriftPreset, RegressionPreset

from src.features import TARGET, build_features, model_input
from src.train import evaluate
from src.utils import DEFAULT_CONFIG, load_config, resolve, setup_logging, tracking_uri

logger = logging.getLogger(__name__)

PREDICTION = "prediction"
CATEGORICAL = ["day_of_week"]  # 7 values: compared as categories, not as numbers


def load_champion(cfg: dict[str, Any]) -> Any:
    mcfg = cfg["mlflow"]
    mlflow.set_tracking_uri(tracking_uri(cfg))
    return mlflow.lightgbm.load_model(f"models:/{mcfg['model_name']}@{mcfg['alias']}")


def predict_periods(model: Any, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features + champion predictions for the reference and current periods."""
    sales = pd.concat(
        [pd.read_parquet(resolve(cfg["data"][key])) for key in ["history_path", "production_path"]],
        ignore_index=True,
    )
    df = build_features(sales, cfg)
    df[PREDICTION] = model.predict(model_input(df, cfg)).clip(min=0)  # as the API does

    validation_start = pd.Timestamp(cfg["dates"]["validation_start"])
    production_start = pd.Timestamp(cfg["dates"]["production_start"])
    reference = df[(df["date"] >= validation_start) & (df["date"] < production_start)]
    current = df[df["date"] >= production_start]
    return reference.reset_index(drop=True), current.reset_index(drop=True)


def to_datasets(
    reference: pd.DataFrame, current: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[Dataset, Dataset]:
    """Tell Evidently which columns are numerical/categorical and which are target/prediction."""
    columns = cfg["monitoring"]["drift_columns"]
    definition = DataDefinition(
        numerical_columns=[c for c in columns if c not in CATEGORICAL],
        categorical_columns=[c for c in columns if c in CATEGORICAL],
        regression=[Regression(target=TARGET, prediction=PREDICTION)],
    )
    return (
        Dataset.from_pandas(reference, data_definition=definition),
        Dataset.from_pandas(current, data_definition=definition),
    )


def drift_report(reference: Dataset, current: Dataset, cfg: dict[str, Any]) -> Snapshot:
    """Per-column drift test: Evidently picks the statistical test from column type and size."""
    preset = DataDriftPreset(columns=cfg["monitoring"]["drift_columns"])
    return Report([preset], include_tests=True).run(current_data=current, reference_data=reference)


def regression_report(reference: Dataset, current: Dataset) -> Snapshot:
    """Error metrics (MAE, RMSE, MAPE, R2, ...) and error plots, current next to reference."""
    return Report([RegressionPreset()]).run(current_data=current, reference_data=reference)


def drifted_columns(snapshot: Snapshot) -> list[str]:
    """Columns whose per-column drift test failed (= drift detected)."""
    drifted = []
    for test in snapshot.dict()["tests"]:
        params = test["metric_config"]["params"]
        if params["type"].endswith(":ValueDrift") and test["status"] == "FAIL":
            drifted.append(params["column"])
    return drifted


def period(df: pd.DataFrame) -> list[str]:
    return [str(df["date"].min().date()), str(df["date"].max().date())]


def summarize(
    reference: pd.DataFrame, current: pd.DataFrame, drifted: list[str], cfg: dict[str, Any]
) -> dict[str, Any]:
    """Metrics for both periods (same definitions as in training) and the retraining decision."""
    metrics = {
        name: evaluate(df[TARGET].to_numpy(), df[PREDICTION].to_numpy())
        for name, df in [("reference", reference), ("current", current)]
    }
    smape_increase = metrics["current"]["smape"] / metrics["reference"]["smape"] - 1
    return {
        "reference_period": period(reference),
        "current_period": period(current),
        "drifted_columns": drifted,
        "drift_share": len(drifted) / len(cfg["monitoring"]["drift_columns"]),
        "metrics": metrics,
        "smape_increase": smape_increase,
        "retrain_recommended": smape_increase > cfg["monitoring"]["max_smape_increase"],
    }


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    mon = cfg["monitoring"]
    reference, current = predict_periods(load_champion(cfg), cfg)
    ref_data, cur_data = to_datasets(reference, current, cfg)

    drift = drift_report(ref_data, cur_data, cfg)
    drift.save_html(str(resolve(mon["drift_report"])))
    regression_report(ref_data, cur_data).save_html(str(resolve(mon["regression_report"])))

    summary = summarize(reference, current, drifted_columns(drift), cfg)
    with open(resolve(mon["summary"]), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Drift in %d/%d columns: %s",
        len(summary["drifted_columns"]),
        len(mon["drift_columns"]),
        ", ".join(summary["drifted_columns"]) or "none",
    )
    for name in ["reference", "current"]:
        m = summary["metrics"][name]
        logger.info("%s: SMAPE %.2f  MAPE %.2f  RMSE %.2f", name, m["smape"], m["mape"], m["rmse"])
    log = logger.warning if summary["retrain_recommended"] else logger.info
    log(
        "SMAPE changed by %+.1f%% (limit +%.0f%%): retraining %s",
        100 * summary["smape_increase"],
        100 * mon["max_smape_increase"],
        "RECOMMENDED" if summary["retrain_recommended"] else "not needed",
    )
    logger.info("Reports: %s, %s", resolve(mon["drift_report"]), resolve(mon["regression_report"]))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    setup_logging()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
