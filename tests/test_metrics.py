"""Metrics on rows where they are undefined say so with NaN, rather than failing the stage."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bench.evaluation.curve_metrics import curve_mean_absolute_error, evaluate_curve_predictions
from bench.evaluation.metrics import evaluate_predictions
from bench.plugins.tasks.curve_fitting import PARAMETER_NAMES, power_law

pytest.importorskip("lifelines")


def test_runtime_metrics_on_an_all_censored_slice_are_nan_not_an_error():
    metrics = evaluate_predictions(
        predicted_durations=np.array([5.0, 6.0]),
        lower_bounds=np.array([10.0, 10.0]),
        upper_bounds=np.array([np.inf, np.inf]),
        time_budget_sec=10.0,
        runtime_floor_sec=0.01,
    )

    assert math.isnan(metrics["concordance_all"])
    assert metrics["share_of_censored_predicted_below_bound"] == 1.0


def test_curve_error_is_the_mean_gap_over_the_observed_steps():
    def line(steps, offset):
        return np.full_like(steps, offset)

    # Gaps of 0.1 over 3 steps and 0.3 over 1 step: per-instance means 0.1 and 0.3.
    error = curve_mean_absolute_error(line, np.array([[0.5], [0.5]]), np.array([[0.4], [0.2]]), np.array([3.0, 1.0]))

    assert error == pytest.approx(0.2)


def test_a_perfect_prediction_beats_the_constant_baseline():
    true_parameters = np.array([[0.9, 0.5, 0.5], [0.7, 0.3, 1.5], [0.8, 0.6, 0.8]])

    metrics = evaluate_curve_predictions(
        power_law, PARAMETER_NAMES, true_parameters, true_parameters, np.array([10.0, 10.0, 10.0])
    )

    assert metrics["curve_mean_absolute_error"] == pytest.approx(0.0)
    assert metrics["curve_mean_absolute_error_constant_baseline"] > 0.0
    assert metrics["decay_exponent_r_squared"] == pytest.approx(1.0)
