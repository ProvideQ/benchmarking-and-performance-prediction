"""Slice metrics: the held-out metrics per family, written by training, drawn by evaluation."""

from __future__ import annotations

import pandas as pd

from bench.evaluation.slices import MIN_SLICE_INSTANCES
from conftest import TOY_CURVE_SOLVER


def test_training_reports_held_out_metrics_per_family(toy_curve_run):
    model_dir = toy_curve_run / "models" / "anytime_curve" / TOY_CURVE_SOLVER
    slices = pd.read_csv(model_dir / "metrics" / "slice_metrics.csv")
    split = pd.read_csv(model_dir / "predictions" / "predictions.csv")
    instances = pd.read_csv(toy_curve_run / "dataset" / "instances.csv")

    assert set(slices["slice"]) == {"family"}
    assert set(slices["metric"]) >= {"curve_mean_absolute_error", "curve_mean_absolute_error_constant_baseline"}
    assert (slices["instances"] >= MIN_SLICE_INSTANCES).all()

    held_out = split.loc[split["split"] == "test", "instance"]
    per_family = instances[instances["instance"].isin(held_out)].groupby("family").size()
    reported = slices.drop_duplicates("slice_value").set_index("slice_value")["instances"]
    assert reported.to_dict() == per_family[per_family >= MIN_SLICE_INSTANCES].to_dict()

    assert (model_dir / "figs" / "slice_metrics.png").is_file()
