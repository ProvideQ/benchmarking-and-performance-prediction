"""Every stage, on the toy anytime-curve experiment: the TRACE path end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from conftest import run_stage

SOLVER = "toy_anytime_solver"
TASK = "anytime_curve"


@pytest.fixture(scope="module")
def run_dir(toy_curve_run: Path) -> Path:
    return toy_curve_run


@pytest.fixture(scope="module")
def model_dir(run_dir: Path) -> Path:
    return run_dir / "models" / TASK / SOLVER


def test_every_stage_wrote_where_the_layout_says(run_dir: Path, model_dir: Path):
    for expected in (
        run_dir / "runs" / SOLVER / "runs.csv",
        run_dir / "runs" / SOLVER / "traces",
        model_dir / "dataset" / "model_matrix.csv",
        model_dir / "dataset" / "exclusions.csv",
        model_dir / "dataset" / "targets.csv",
        model_dir / "model" / "model.json",
        model_dir / "model" / "booster.json",
        model_dir / "model" / "target_scaling.json",
        model_dir / "metrics" / "test_metrics.csv",
        model_dir / "predictions" / "predictions.csv",
        model_dir / "figs" / "example_curves_test.png",
        model_dir / "figs" / "parameters_test.png",
    ):
        assert expected.exists(), f"missing: {expected.relative_to(run_dir)}"


def test_every_run_points_at_a_trace_inside_the_run(run_dir: Path):
    runs = pd.read_csv(run_dir / "runs" / SOLVER / "runs.csv")

    assert (runs["status"] == "completed").all()
    assert not runs["censored"].any()
    for trace_path in runs["trace_path"]:
        assert not Path(trace_path).is_absolute()
        trace = pd.read_csv(run_dir / trace_path)
        assert list(trace.columns[:3]) == ["step", "elapsed_sec", "quality"]


def test_runs_without_a_target_are_named_not_silently_dropped(run_dir: Path, model_dir: Path):
    targets = pd.read_csv(model_dir / "dataset" / "targets.csv")
    exclusions = pd.read_csv(model_dir / "dataset" / "exclusions.csv")
    matrix = pd.read_csv(model_dir / "dataset" / "model_matrix.csv")

    undefined = set(targets.loc[targets["fit_status"] == "quality_undefined", "instance"])
    assert undefined, "the toy solver leaves some runs without quality, deliberately"
    assert undefined == set(exclusions.loc[exclusions["kind"] == "no_target", "name"])
    assert not undefined & set(matrix["instance"])


def test_diagnostics_do_not_leak_into_the_features(model_dir: Path):
    feature_names = json.loads((model_dir / "model" / "feature_names.json").read_text())

    for diagnostic in ("fit_status", "fit_rmse", "fit_r_squared", "parameters_at_bound"):
        assert diagnostic not in feature_names
    for target in ("quality_ceiling", "gap_amplitude", "decay_exponent", "observed_steps"):
        assert target not in feature_names


def test_the_model_beats_predicting_the_mean_curve(model_dir: Path):
    metrics = pd.read_csv(model_dir / "metrics" / "test_metrics.csv")
    test = metrics[metrics["split"] == "test"].set_index("metric")["value"]

    assert test["curve_mean_absolute_error"] < test["curve_mean_absolute_error_constant_baseline"]


def test_the_model_records_both_artifacts(model_dir: Path):
    recorded = json.loads((model_dir / "model" / "model.json").read_text())

    assert recorded["task"] == TASK
    assert recorded["artifacts"] == ["booster.json", "target_scaling.json"]
    # How the labels were produced travels with the model.
    assert recorded["solver_params"]["steps"] == 30


def test_predict_prints_the_curve_from_the_model_alone(run_dir: Path, model_dir: Path, tmp_path: Path):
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

    assert "curve      :" in completed.stdout
    row = pd.read_csv(output).iloc[0]
    assert 0.0 <= row["predicted_quality_ceiling"] <= 1.05
    assert row["quality_at_step_1"] <= row["quality_at_step_50"]
