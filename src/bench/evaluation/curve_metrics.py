"""Scores an anytime-curve model by comparing predicted and fitted curves, not parameters.

curve MAE = mean over instances of mean_t |f(t; true) - f(t; predicted)|, t = 1..observed steps.
The constant baseline predicts the mean parameters of the scored rows for every instance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

CurveFunction = Callable[..., np.ndarray]

# relative tolerance at least-squares fit precision, not floating point
VALUES_EQUAL_TOLERANCE = 1e-6


def curve_mean_absolute_error(
    curve: CurveFunction,
    true_parameters: np.ndarray,
    predicted_parameters: np.ndarray,
    observed_steps: np.ndarray,
) -> float:
    """Returns the mean over instances of the mean |true curve − predicted curve| over steps 1..observed."""
    per_instance_errors = [
        float(np.mean(np.abs(instance_curve_gap(curve, true_row, predicted_row, step_count))))
        for true_row, predicted_row, step_count in zip(
            true_parameters, predicted_parameters, observed_steps, strict=True
        )
    ]
    return float(np.mean(per_instance_errors)) if per_instance_errors else float("nan")


def instance_curve_gap(
    curve: CurveFunction,
    true_row: np.ndarray,
    predicted_row: np.ndarray,
    step_count: float,
) -> np.ndarray:
    """Returns true minus predicted curve at steps 1..step_count."""
    steps = np.arange(1, int(step_count) + 1, dtype=float)
    return curve(steps, *true_row) - curve(steps, *predicted_row)


def r_squared(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    """Returns the coefficient of determination; NaN when the true values vary only within fit precision."""
    spread = float(np.ptp(true_values)) if true_values.size else 0.0
    if spread <= VALUES_EQUAL_TOLERANCE * max(1.0, float(np.max(np.abs(true_values), initial=0.0))):
        return float("nan")
    total_sum_of_squares = float(np.sum((true_values - true_values.mean()) ** 2))
    residual_sum_of_squares = float(np.sum((true_values - predicted_values) ** 2))
    return 1.0 - residual_sum_of_squares / total_sum_of_squares


def evaluate_curve_predictions(
    curve: CurveFunction,
    parameter_names: tuple[str, ...],
    true_parameters: np.ndarray,
    predicted_parameters: np.ndarray,
    observed_steps: np.ndarray,
) -> dict[str, float]:
    """Returns every curve metric for (instances, parameters) arrays in `parameter_names` order."""
    true_parameters = np.asarray(true_parameters, dtype=float)
    predicted_parameters = np.asarray(predicted_parameters, dtype=float)
    observed_steps = np.asarray(observed_steps)

    constant_prediction = np.tile(true_parameters.mean(axis=0), (len(true_parameters), 1))

    metrics = {
        "curve_mean_absolute_error": curve_mean_absolute_error(
            curve, true_parameters, predicted_parameters, observed_steps
        ),
        "curve_mean_absolute_error_constant_baseline": curve_mean_absolute_error(
            curve, true_parameters, constant_prediction, observed_steps
        ),
    }
    for index, name in enumerate(parameter_names):
        true_column = true_parameters[:, index]
        predicted_column = predicted_parameters[:, index]
        metrics[f"{name}_mean_absolute_error"] = float(np.mean(np.abs(true_column - predicted_column)))
        metrics[f"{name}_r_squared"] = r_squared(true_column, predicted_column)
        metrics[f"{name}_standard_deviation"] = float(np.std(true_column))
    return metrics
