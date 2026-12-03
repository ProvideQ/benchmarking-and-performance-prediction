"""MLflow tracking: the train stage logs a run with its Optuna trials, evaluate adds the figures."""

from __future__ import annotations

import os
import shutil
import subprocess

import pandas as pd
import pytest

from conftest import PROJECT_ROOT, TOY_CURVE_SOLVER, stage_command

mlflow = pytest.importorskip("mlflow")

TASK = "anytime_curve"


def test_training_and_figures_are_tracked(toy_curve_run, tmp_path):
    # A copy, so retraining leaves the session's run as it was.
    run_dir = shutil.copytree(toy_curve_run, tmp_path / toy_curve_run.name)
    store = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    environment = {**os.environ, "BENCH_TRACKING": "on", "MLFLOW_TRACKING_URI": store}
    arguments = ["--config", str(run_dir / "config.toml"), "--run-dir", str(run_dir)]
    arguments += ["--solver", TOY_CURVE_SOLVER, "--task", TASK]
    for stage in ("train", "evaluate"):
        completed = subprocess.run(
            stage_command(stage, *arguments), cwd=PROJECT_ROOT, env=environment, capture_output=True, text=True
        )
        assert completed.returncode == 0, completed.stderr
        assert "MLflow tracking skipped" not in completed.stderr

    mlflow.set_tracking_uri(store)
    runs = mlflow.search_runs(experiment_names=["toy-curve"], output_format="list")
    parents = [run for run in runs if "mlflow.parentRunId" not in run.data.tags]
    trials = [run for run in runs if "mlflow.parentRunId" in run.data.tags]
    assert len(parents) == 1
    parent = parents[0]

    assert parent.data.tags["bench.run_id"] == run_dir.name
    assert parent.data.tags["bench.solver"] == TOY_CURVE_SOLVER
    assert parent.data.params["plugin.solver.name"] == TOY_CURVE_SOLVER
    assert "test.curve_mean_absolute_error" in parent.data.metrics
    assert "cv_score" in parent.data.metrics

    trials_table = run_dir / "models" / TASK / TOY_CURVE_SOLVER / "optuna" / "trials.csv"
    assert len(trials) == len(pd.read_csv(trials_table)) > 0
    assert all(run.data.tags["mlflow.parentRunId"] == parent.info.run_id for run in trials)

    client = mlflow.MlflowClient()
    logged = {artifact.path for artifact in client.list_artifacts(parent.info.run_id)}
    assert {"model.json", "test_metrics.csv"} <= logged
    assert client.list_artifacts(parent.info.run_id, "figs")
