"""Every stage, on the toy runtime experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bench.stages.build_dataset import config_source
from conftest import run_stage

SOLVER = "toy_solver"
TASK = "runtime_aft"
EXTRACTOR = "toy_features"


@pytest.fixture(scope="module")
def run_dir(toy_run: Path) -> Path:
    return toy_run


@pytest.fixture(scope="module")
def model_dir(run_dir: Path) -> Path:
    return run_dir / "models" / TASK / SOLVER


def test_every_stage_wrote_where_the_layout_says(run_dir: Path, model_dir: Path):
    for expected in (
        run_dir / "manifest.json",
        run_dir / "config.toml",
        run_dir / "dataset" / "instances.csv",
        run_dir / "features" / EXTRACTOR / "features.csv",
        run_dir / "features" / EXTRACTOR / "failures.csv",
        run_dir / "features" / EXTRACTOR / "summary.json",
        run_dir / "runs" / SOLVER / "runs.csv",
        model_dir / "dataset" / "model_matrix.csv",
        model_dir / "dataset" / "exclusions.csv",
        model_dir / "dataset" / "targets.csv",
        model_dir / "model" / "model.json",
        model_dir / "model" / "booster.json",
        model_dir / "model" / "feature_names.json",
        model_dir / "metrics" / "test_metrics.csv",
        model_dir / "predictions" / "predictions.csv",
        model_dir / "figs" / "calibration_test.png",
    ):
        assert expected.is_file(), f"missing: {expected.relative_to(run_dir)}"


def test_shard_parts_are_cleaned_up(run_dir: Path):
    assert not list(run_dir.rglob("*.part-*.csv"))


def test_the_resolved_config_is_copied_into_the_run(run_dir: Path):
    import tomllib

    recorded = tomllib.loads((run_dir / "config.toml").read_text())

    assert recorded["experiment"]["name"] == "toy"
    assert recorded["solvers"][0]["plugin"] == SOLVER


def test_the_manifest_records_typed_values_not_strings(run_dir: Path):
    manifest = json.loads((run_dir / "manifest.json").read_text())

    budget = manifest["stages"][f"solvers_{SOLVER}"]["time_budget_sec"]
    assert isinstance(budget, (int, float))


def test_versions_are_recorded_per_plugin_not_per_host(run_dir: Path):
    manifest = json.loads((run_dir / "manifest.json").read_text())

    assert manifest["stages"]["features"]["plugin"]["version"] == {"toy_features": "1"}


def test_runs_carry_the_declared_metric_columns(run_dir: Path):
    runs = pd.read_csv(run_dir / "runs" / SOLVER / "runs.csv")

    assert "metric_difficulty_score" in runs.columns
    assert "metric_iterations" in runs.columns


def test_log_paths_are_relative_to_the_run(run_dir: Path):
    runs = pd.read_csv(run_dir / "runs" / SOLVER / "runs.csv")

    for log_path in runs["log_path"]:
        assert not Path(log_path).is_absolute()
        assert (run_dir / log_path).is_file()


def test_the_toy_run_censors_some_instances(run_dir: Path):
    runs = pd.read_csv(run_dir / "runs" / SOLVER / "runs.csv")

    censored = int(runs["censored"].sum())
    assert 0 < censored < len(runs)
    assert (runs.loc[runs["censored"], "status"] == "time_limit").all()


def test_the_two_kinds_of_dropped_column_are_told_apart(model_dir: Path):
    exclusions = pd.read_csv(model_dir / "dataset" / "exclusions.csv")
    by_name = dict(zip(exclusions["name"], exclusions["kind"], strict=True))

    assert by_name["never_computed"] == "dropped_column_all_missing"
    assert by_name["always_one"] == "dropped_column_constant"


def test_the_model_matrix_has_the_aft_bounds(model_dir: Path):
    matrix = pd.read_csv(model_dir / "dataset" / "model_matrix.csv")

    censored = matrix["censored"].astype(bool)
    assert matrix.loc[censored, "y_upper"].apply(lambda v: v == float("inf")).all()
    assert (matrix.loc[~censored, "y_lower"] == matrix.loc[~censored, "y_upper"]).all()


def test_the_test_set_is_reported_and_stratified(model_dir: Path):
    split = pd.read_csv(model_dir / "metrics" / "dataset_split.csv")

    assert set(split["split"]) == {"train", "test"}
    shares = split["stratum_share"].tolist()
    assert abs(shares[0] - shares[1]) < 0.15


def test_metrics_carry_a_bootstrap_interval(model_dir: Path):
    metrics = pd.read_csv(model_dir / "metrics" / "test_metrics.csv")
    test = metrics[metrics["split"] == "test"].set_index("metric")

    row = test.loc["concordance_all"]
    assert row["interval_low"] <= row["value"] <= row["interval_high"]
    train = metrics[metrics["split"] == "train_in_sample"]
    assert train["bootstrap_samples"].eq(0).all()


def test_predictions_carry_the_interval_and_the_budget_risk(model_dir: Path):
    """The point estimate alone is not the prediction: the interval and P(exceeds)
    are what the censored instances are read through."""
    predictions = pd.read_csv(model_dir / "predictions" / "predictions.csv")

    assert predictions["interval"].eq(0.80).all()
    assert predictions["time_budget_sec"].eq(0.35).all()
    assert predictions["probability_exceeds_budget"].between(0.0, 1.0).all()

    assert (predictions["interval_lower_sec"] < predictions["predicted_runtime_sec"]).all()
    assert (predictions["predicted_runtime_sec"] < predictions["interval_upper_sec"]).all()

    # The same columns `predict` prints for one instance, so a run's record and a
    # prediction cannot drift apart.
    assert {"interval_lower_sec", "interval_upper_sec", "probability_exceeds_budget"} <= set(predictions.columns)


def test_a_wider_interval_reports_wider_bounds():
    """The width is a parameter, not a property of the fitted model."""
    import numpy as np

    from bench.plugins.tasks.runtime_aft import RuntimeDistribution

    prediction = RuntimeDistribution(np.array([10.0]), sigma=0.5, distribution="normal")
    eighty = prediction.columns({"time_budget_sec": 60.0})
    ninety_eight = prediction.columns({"time_budget_sec": 60.0, "interval": 0.98})

    assert ninety_eight["interval_lower_sec"][0] < eighty["interval_lower_sec"][0]
    assert ninety_eight["interval_upper_sec"][0] > eighty["interval_upper_sec"][0]
    assert eighty["interval"] == 0.80


def test_the_model_is_self_describing(model_dir: Path):
    recorded = json.loads((model_dir / "model" / "model.json").read_text())

    assert recorded["task"] == TASK
    assert recorded["solver"] == SOLVER
    assert recorded["feature_extractor"]["name"] == EXTRACTOR
    assert recorded["artifacts"] == ["booster.json"]
    assert "timeout_sec" in recorded["feature_extractor"]["params"]
    assert recorded["task_params"]["time_budget_sec"] == 0.35
    assert recorded["host"]["machine"]


def test_predict_runs_from_the_model_alone(run_dir: Path, model_dir: Path, tmp_path: Path):
    output = tmp_path / "prediction.csv"
    completed = run_stage(
        "predict",
        "--instance",
        str(run_dir.parent / "instances" / "toy_0007.json"),
        "--model-dir",
        str(model_dir),
        "--timeout",
        "10",
        "--output",
        str(output),
    )

    assert "predicted" in completed.stdout
    assert "P(exceeds)" in completed.stdout

    row = pd.read_csv(output).iloc[0]
    assert row["predicted_runtime_sec"] > 0
    assert 0.0 <= row["probability_exceeds_budget"] <= 1.0
    assert row["interval_lower_sec"] < row["predicted_runtime_sec"] < row["interval_upper_sec"]


def test_the_manifest_records_no_absolute_paths(toy_run, tmp_path, monkeypatch):
    assert "/" not in json.loads((toy_run / "manifest.json").read_text())["stages"]["dataset"]["config_source"]

    monkeypatch.chdir(tmp_path)
    (tmp_path / "experiments").mkdir()
    assert config_source(tmp_path / "experiments" / "x.toml") == "experiments/x.toml"
    assert config_source(Path("/elsewhere/y.toml")) == "y.toml"
