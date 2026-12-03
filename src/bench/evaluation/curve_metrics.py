"""How an anytime-curve model is scored.

The model predicts a curve's parameters, but parameters trade off against one another:
a power law with a larger amplitude and a faster decay can trace nearly the same curve
as one with a smaller amplitude and a slower decay. Scoring each parameter on its own
would punish a model for choosing the other of two equivalent curves. So the headline
metric compares curves, not parameters:

* `curve_mean_absolute_error` -- for each instance, the mean absolute gap between the
  predicted curve and the curve fitted to its trace, over the steps that trace
  actually observed; then averaged over instances. In quality units.
* `curve_mean_absolute_error_constant_baseline` -- the same, for a model that predicts
  the mean parameters of the rows being scored for every instance. A model that does
  not beat it has learned nothing from the features. The mean is taken over the scored
  rows themselves, which flatters the baseline, so the comparison is conservative.

Per-parameter MAE and R² are reported beside them, as diagnostics. The curve function and
parameter names are passed in, so nothing here depends on the parametric form.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

CurveFunction = Callable[..., np.ndarray]

# Values closer than this, relative to their magnitude, are the same value. Set at the
# precision of a least-squares fit, not of floating point: two fits pinned to the same
# bound land within ~1e-7 of it, and differences that small are not information.
VALUES_EQUAL_TOLERANCE = 1e-6


def curve_mean_absolute_error(
    curve: CurveFunction,
    true_parameters: np.ndarray,
    predicted_parameters: np.ndarray,
    observed_steps: np.ndarray,
) -> float:
    """Mean over instances of the mean |true curve − predicted curve| over steps 1..observed."""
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
    """True minus predicted curve, at steps 1..step_count."""
    steps = np.arange(1, int(step_count) + 1, dtype=float)
    return curve(steps, *true_row) - curve(steps, *predicted_row)


def r_squared(true_values: np.ndarray, predicted_values: np.ndarray) -> float:
    """Coefficient of determination; NaN when the true values do not vary.

    "Do not vary" includes differing only within fit precision. Fitted parameters often
    sit at the same bound, and a bootstrap resample of only those has a spread of ~1e-7:
    dividing by it would report an R² of −10²⁸ rather than admit there is nothing to explain.
    """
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
    """Every curve metric, from the rows given and nothing else.

    `true_parameters` and `predicted_parameters` are (instances, parameters) arrays in
    `parameter_names` order.
    """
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
        # How much the fitted value varies at all. An R² over a near-constant target
        # is not meaningful, and this is what shows it.
        metrics[f"{name}_standard_deviation"] = float(np.std(true_column))
    return metrics
