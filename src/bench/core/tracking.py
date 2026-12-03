"""Experiment tracking with MLflow: a searchable view across runs; the run directory stays the record.

One MLflow run per trained model, in the experiment named after the config's `[experiment] name`,
with a nested run per Optuna trial. The store is `MLFLOW_TRACKING_URI`, by default
`sqlite:///mlruns/mlflow.db`. Skipped without MLflow (the service's image) or with
`BENCH_TRACKING=off`, and an MLflow error never fails a stage.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger("tracking")

DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
SWITCH = "BENCH_TRACKING"

TAG_RUN_ID = "bench.run_id"
TAG_TASK = "bench.task"
TAG_SOLVER = "bench.solver"
TAG_STAGE = "bench.stage"


def enabled() -> bool:
    if os.environ.get(SWITCH, "on").strip().lower() in {"off", "0", "false", "no"}:
        return False
    return importlib.util.find_spec("mlflow") is not None


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)


def _mlflow() -> Any:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    uri = tracking_uri()
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        # A relative SQLite path: its directory must exist before MLflow opens the file.
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    return mlflow


@contextmanager
def _guarded(what: str) -> Iterator[None]:
    """Tracking is a side record: a failure is reported, never raised."""
    try:
        yield
    except Exception as error:  # any MLflow error, by design
        logger.warning("MLflow tracking skipped (%s): %s", what, error)


def _finite(metrics: dict[str, Any]) -> dict[str, float]:
    """MLflow rejects NaN and infinity; an undefined metric is left out."""
    return {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, int | float) and math.isfinite(float(value))
    }


def _flatten(prefix: str, value: Any) -> dict[str, Any]:
    """Nested parameters as dotted keys, the form MLflow params take."""
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, inner in value.items():
            flat.update(_flatten(f"{prefix}.{key}" if prefix else str(key), inner))
        return flat
    if isinstance(value, list | tuple):
        return {prefix: json.dumps(value)}
    return {prefix: value}


def _metric_key(name: str) -> str:
    """MLflow keys allow letters, digits, `_ - . /` and spaces; anything else becomes `_`."""
    return "".join(character if character.isalnum() or character in "_-./ " else "_" for character in name)


def log_training(
    experiment: str,
    run_id: str,
    task: str,
    solver: str,
    params: dict[str, Any],
    plugins: dict[str, Any],
    metric_table: pd.DataFrame,
    slice_table: pd.DataFrame | None,
    provenance: dict[str, Any],
    artifacts: list[Path],
    optuna_dir: Path,
) -> None:
    """One MLflow run for one trained model, with a nested run per Optuna trial."""
    if not enabled():
        return
    with _guarded("training"):
        mlflow = _mlflow()
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=f"{run_id} {task}/{solver}") as active:
            mlflow.set_tags(
                {
                    TAG_RUN_ID: run_id,
                    TAG_TASK: task,
                    TAG_SOLVER: solver,
                    TAG_STAGE: "train",
                    **{f"bench.code.{key}": str(value) for key, value in provenance.items()},
                }
            )
            mlflow.log_params({**_flatten("task", params), **_flatten("plugin", plugins)})
            mlflow.log_metrics(_finite(_metric_table_to_metrics(metric_table)))
            if slice_table is not None and not slice_table.empty:
                mlflow.log_metrics(_finite(_slice_table_to_metrics(slice_table)))
            best = optuna_dir / "best_params.json"
            if best.is_file():
                summary = json.loads(best.read_text())
                mlflow.log_metrics(_finite({"cv_score": summary.get("cv_score")}))
            for path in artifacts:
                if path.is_file():
                    mlflow.log_artifact(str(path))
            _log_optuna_trials(mlflow, optuna_dir, active.info.experiment_id)


def _metric_table_to_metrics(table: pd.DataFrame) -> dict[str, Any]:
    """test_metrics.csv rows: metric, split, value, interval bounds."""
    metrics: dict[str, Any] = {}
    for row in table.itertuples(index=False):
        prefix = "test" if row.split == "test" else str(row.split)
        metrics[_metric_key(f"{prefix}.{row.metric}")] = row.value
        if row.split == "test":
            metrics[_metric_key(f"test.{row.metric}.low")] = row.interval_low
            metrics[_metric_key(f"test.{row.metric}.high")] = row.interval_high
    return metrics


def _slice_table_to_metrics(table: pd.DataFrame) -> dict[str, Any]:
    """slice_metrics.csv rows: slice column, slice value, metric, value."""
    return {
        _metric_key(f"slice.{row.slice}={row.slice_value}.{row.metric}"): row.value
        for row in table.itertuples(index=False)
    }


def _log_optuna_trials(mlflow: Any, optuna_dir: Path, experiment_id: str) -> None:
    trials_path = optuna_dir / "trials.csv"
    if not trials_path.is_file():
        return
    trials = pd.read_csv(trials_path)
    parameter_columns = [column for column in trials.columns if column.startswith("params_")]
    for trial in trials.itertuples(index=False):
        row = trial._asdict()
        with mlflow.start_run(run_name=f"trial {row['number']}", nested=True, experiment_id=experiment_id):
            mlflow.set_tag("bench.optuna_state", str(row.get("state")))
            mlflow.log_params({column.removeprefix("params_"): row[column] for column in parameter_columns})
            mlflow.log_metrics(_finite({"cv_score": row.get("value")}))


def log_figures(experiment: str, run_id: str, task: str, solver: str, figures: list[Path]) -> None:
    """Attach the evaluation figures to the training's MLflow run."""
    if not enabled() or not figures:
        return
    with _guarded("figures"):
        mlflow = _mlflow()
        found = mlflow.search_runs(
            experiment_names=[experiment],
            filter_string=(
                f"tags.`{TAG_RUN_ID}` = '{run_id}' and tags.`{TAG_TASK}` = '{task}' "
                f"and tags.`{TAG_SOLVER}` = '{solver}' and tags.`{TAG_STAGE}` = 'train'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if found.empty:
            logger.warning("No MLflow run for %s %s/%s; figures not attached.", run_id, task, solver)
            return
        with mlflow.start_run(run_id=found.iloc[0]["run_id"]):
            for figure in figures:
                mlflow.log_artifact(str(figure), artifact_path="figs")
