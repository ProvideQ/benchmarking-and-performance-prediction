"""The anytime curve: its parametric form, and fitting it to one trace.

The form is the three-parameter saturating power law

    q(s) = quality_ceiling − gap_amplitude · s^(−decay_exponent)

over steps s = 1, 2, ... As s grows the curve rises towards `quality_ceiling`;
`gap_amplitude` is how far below the ceiling it starts, and `decay_exponent` how
quickly that gap closes. Domhan, Springenberg and Hutter (2015) fit eleven
parametric families to anytime learning curves and find power-law variants among the
strongest single fits.

Pure functions, no registry: the task fits with these, and the metrics and plots
evaluate predicted curves with the same `power_law`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

PARAMETER_NAMES: tuple[str, ...] = ("quality_ceiling", "gap_amplitude", "decay_exponent")

# Why the ceiling may reach 1.05 and not only 1.0: the curve approaches its ceiling
# strictly from below and never attains it, so the fitted ceiling must sit above the
# largest observed quality, which can be 1 for a run that reaches the optimum.
#
# Why the exponent stops at 10: steps are integers, and 2^(−10) ≈ 0.001, so a curve
# with a larger exponent cannot be told apart from one that converged after its first
# step. Unbounded, a trace that is flat from step 1 lets the exponent run off to
# arbitrary values, which would dominate the standardized regression targets.
#
# A zero amplitude or exponent collapses the curve to a constant, so both stay
# strictly positive.
LOWER_BOUNDS: tuple[float, ...] = (0.0, 1e-9, 1e-9)
UPPER_BOUNDS: tuple[float, ...] = (1.05, np.inf, 10.0)

# Three parameters, plus one point so the fit has a residual.
MINIMUM_POINTS = len(PARAMETER_NAMES) + 1

MAX_FUNCTION_EVALUATIONS = 5000
AT_BOUND_TOLERANCE = 1e-6
INITIAL_DECAY_EXPONENT = 0.5


def power_law(
    steps: np.ndarray,
    quality_ceiling: float,
    gap_amplitude: float,
    decay_exponent: float,
) -> np.ndarray:
    """q(s) = quality_ceiling − gap_amplitude · s^(−decay_exponent), for steps s ≥ 1."""
    return quality_ceiling - gap_amplitude * np.power(steps, -decay_exponent)


def steps_to_reach_share_of_ceiling(
    quality_ceiling: float,
    gap_amplitude: float,
    decay_exponent: float,
    share: float,
) -> float:
    """The step at which the curve reaches `share` of its own ceiling.

    Solves quality_ceiling − gap_amplitude · s^(−decay_exponent) = share · quality_ceiling
    for s. A curve that is already there at step 1 returns 1.
    """
    remaining_gap = (1.0 - share) * quality_ceiling
    if remaining_gap <= 0.0:
        return float("inf")
    return max(1.0, float((gap_amplitude / remaining_gap) ** (1.0 / decay_exponent)))


@dataclass(frozen=True)
class CurveFit:
    """One trace's fit. Diagnostics are NaN, and `parameters` empty, when it failed."""

    converged: bool
    parameters: dict[str, float] = field(default_factory=dict)
    rmse: float = float("nan")
    r_squared: float = float("nan")
    # A parameter at its bound was not constrained by the data: the fit reports the
    # bound, not a measurement.
    parameters_at_bound: tuple[str, ...] = ()


def _parameters_at_bound(fitted_values: np.ndarray) -> tuple[str, ...]:
    at_bound = []
    for name, value, lower, upper in zip(PARAMETER_NAMES, fitted_values, LOWER_BOUNDS, UPPER_BOUNDS, strict=True):
        if abs(value - lower) <= AT_BOUND_TOLERANCE or (
            np.isfinite(upper) and abs(value - upper) <= AT_BOUND_TOLERANCE
        ):
            at_bound.append(name)
    return tuple(at_bound)


def fit_power_law(steps: np.ndarray, quality: np.ndarray) -> CurveFit:
    """Fit the power law to one trace under its bounds.

    Uses scipy's Trust Region Reflective method, which respects box bounds natively.
    Non-convergence is returned as `converged=False` rather than raised: it is a
    property of this trace, and the task records it as one.
    """
    steps = np.asarray(steps, dtype=float)
    quality = np.asarray(quality, dtype=float)
    if steps.shape != quality.shape:
        raise ValueError(f"steps shape {steps.shape} != quality shape {quality.shape}")
    if steps.size < MINIMUM_POINTS:
        raise ValueError(f"a power-law fit needs at least {MINIMUM_POINTS} points, got {steps.size}")

    # Started from the trace itself: the last point is near the ceiling, and the rise
    # from first to last is the amplitude it has to close.
    initial_guess = (
        float(np.clip(quality[-1], LOWER_BOUNDS[0], UPPER_BOUNDS[0])),
        max(float(quality[-1] - quality[0]), 1e-3),
        INITIAL_DECAY_EXPONENT,
    )

    try:
        with warnings.catch_warnings():
            # The covariance is not used. scipy warns it cannot be estimated whenever a
            # parameter is unconstrained, as the exponent is on a trace that is flat
            # from step 1, and that is not a failed fit.
            warnings.simplefilter("ignore", OptimizeWarning)
            fitted_values, _covariance = curve_fit(
                power_law,
                steps,
                quality,
                p0=initial_guess,
                bounds=(LOWER_BOUNDS, UPPER_BOUNDS),
                method="trf",
                maxfev=MAX_FUNCTION_EVALUATIONS,
            )
    except (RuntimeError, ValueError):
        # "Optimal parameters not found", or a residual that is not finite.
        return CurveFit(converged=False)

    residuals = quality - power_law(steps, *fitted_values)
    total_sum_of_squares = float(np.sum((quality - quality.mean()) ** 2))
    r_squared = (
        1.0 - float(np.sum(residuals**2)) / total_sum_of_squares
        if total_sum_of_squares > 0.0
        # A flat trace has no variance to explain, so R² is undefined, not perfect.
        else float("nan")
    )

    return CurveFit(
        converged=True,
        parameters={name: float(value) for name, value in zip(PARAMETER_NAMES, fitted_values, strict=True)},
        rmse=float(np.sqrt(np.mean(residuals**2))),
        r_squared=r_squared,
        parameters_at_bound=_parameters_at_bound(fitted_values),
    )
