"""The power-law fit, and how the curve task turns runs into targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bench.core.solvers import TracePoint, write_trace
from bench.plugins.tasks.anytime_curve import AnytimeCurveTask, CurvePrediction, TargetScaling
from bench.plugins.tasks.curve_fitting import (
    MINIMUM_POINTS,
    fit_power_law,
    power_law,
    steps_to_reach_share_of_ceiling,
)

STEPS = np.arange(1, 51, dtype=float)


def test_the_fit_recovers_the_parameters_of_an_exact_curve():
    fit = fit_power_law(STEPS, power_law(STEPS, 0.9, 0.7, 0.8))

    assert fit.converged
    assert fit.parameters["quality_ceiling"] == pytest.approx(0.9, abs=1e-6)
    assert fit.parameters["gap_amplitude"] == pytest.approx(0.7, abs=1e-6)
    assert fit.parameters["decay_exponent"] == pytest.approx(0.8, abs=1e-6)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.parameters_at_bound == ()


def test_a_flat_trace_fits_and_says_its_amplitude_is_unconstrained():
    fit = fit_power_law(STEPS, np.ones_like(STEPS))

    assert fit.converged
    assert "gap_amplitude" in fit.parameters_at_bound
    # No variance to explain: R² is undefined, not perfect.
    assert np.isnan(fit.r_squared)


def test_too_few_points_is_refused():
    with pytest.raises(ValueError):
        fit_power_law(STEPS[: MINIMUM_POINTS - 1], np.ones(MINIMUM_POINTS - 1))


def test_steps_to_reach_share_of_ceiling_solves_the_curve():
    steps = steps_to_reach_share_of_ceiling(1.0, 0.5, 1.0, share=0.9)

    assert power_law(steps, 1.0, 0.5, 1.0) == pytest.approx(0.9)


def test_target_scaling_round_trips_through_json():
    targets = np.array([[0.9, 0.5, 1.0], [1.0, 0.7, 2.0], [0.95, 0.6, 3.0]])
    scaling = TargetScaling.from_training(targets)
    rebuilt = TargetScaling.from_json(scaling.to_json())

    assert np.allclose(rebuilt.restore(rebuilt.standardize(targets)), targets)
    assert np.allclose(scaling.standardize(targets).mean(axis=0), 0.0)


def test_a_prediction_summary_describes_exactly_one_instance():
    with pytest.raises(ValueError):
        CurvePrediction(np.ones((2, 3))).summary()


def _run_row(instance: str, status: str, censored: bool, trace_path: str | None) -> dict:
    return {
        "instance": instance,
        "solver": "some_trace_solver",
        "status": status,
        "censored": censored,
        "trace_path": trace_path,
    }


def test_build_targets_names_why_each_run_has_or_lacks_a_target(tmp_path):
    def trace(name: str, quality: np.ndarray) -> str:
        path = tmp_path / "traces" / f"{name}.csv"
        write_trace(
            path,
            [
                TracePoint(step=step, elapsed_sec=0.0, quality=float(value))
                for step, value in enumerate(quality, start=1)
            ],
        )
        return str(path.relative_to(tmp_path))

    runs = pd.DataFrame(
        [
            _run_row("good", "completed", False, trace("good", power_law(STEPS, 0.95, 0.8, 0.6))),
            _run_row("undefined", "completed", False, trace("undefined", np.full(10, np.nan))),
            _run_row("short", "completed", False, trace("short", np.array([0.2, 0.9]))),
            _run_row("cut_off", "time_limit", True, None),
            _run_row("broken", "error", False, None),
        ]
    )

    targets = AnytimeCurveTask().build_targets(runs, tmp_path, {}).set_index("instance")

    assert targets["fit_status"].to_dict() == {
        "good": "ok",
        "undefined": "quality_undefined",
        "short": "too_few_points",
        "cut_off": "time_limit",
        "broken": "solver_error",
    }
    assert targets.loc["good", "observed_steps"] == 50
    assert targets.drop(index="good")["quality_ceiling"].isna().all()


def test_build_targets_refuses_a_quality_outside_the_unit_interval(tmp_path):
    path = tmp_path / "trace.csv"
    write_trace(path, [TracePoint(step, 0.0, 10.0 * step) for step in range(1, 6)])
    runs = pd.DataFrame([_run_row("raw_energy", "completed", False, "trace.csv")])

    with pytest.raises(ValueError, match="outside"):
        AnytimeCurveTask().build_targets(runs, tmp_path, {})
