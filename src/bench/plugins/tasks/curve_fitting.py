"""The anytime curve's saturating power-law form and its fit to one trace.

    q(s) = quality_ceiling − gap_amplitude · s^(−decay_exponent),  s = 1, 2, ...

Power law after Domhan, Springenberg and Hutter (2015).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

PARAMETER_NAMES: tuple[str, ...] = ("quality_ceiling", "gap_amplitude", "decay_exponent")

# Ceiling above 1 since the curve never attains it; exponent capped since 2^(−10) ≈ 0.001.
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
    """Returns q(s) = quality_ceiling − gap_amplitude · s^(−decay_exponent), for steps s ≥ 1."""
    return quality_ceiling - gap_amplitude * np.power(steps, -decay_exponent)


def steps_to_reach_share_of_ceiling(
    quality_ceiling: float,
    gap_amplitude: float,
    decay_exponent: float,
    share: float,
) -> float:
    """Returns the step, at least 1, at which the curve reaches `share` of its ceiling."""
    remaining_gap = (1.0 - share) * quality_ceiling
    if remaining_gap <= 0.0:
        return float("inf")
    return max(1.0, float((gap_amplitude / remaining_gap) ** (1.0 / decay_exponent)))


@dataclass(frozen=True)
class CurveFit:
    """One trace's fit; diagnostics are NaN and `parameters` empty when it failed."""

    converged: bool
    parameters: dict[str, float] = field(default_factory=dict)
    rmse: float = float("nan")
    r_squared: float = float("nan")
    # parameters at a bound were not constrained by the data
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
    """Fits the power law to one trace; non-convergence returns `converged=False` instead of raising."""
    steps = np.asarray(steps, dtype=float)
    quality = np.asarray(quality, dtype=float)
    if steps.shape != quality.shape:
        raise ValueError(f"steps shape {steps.shape} != quality shape {quality.shape}")
    if steps.size < MINIMUM_POINTS:
        raise ValueError(f"a power-law fit needs at least {MINIMUM_POINTS} points, got {steps.size}")

    # start from the trace: last point as ceiling, rise as amplitude
    initial_guess = (
        float(np.clip(quality[-1], LOWER_BOUNDS[0], UPPER_BOUNDS[0])),
        max(float(quality[-1] - quality[0]), 1e-3),
        INITIAL_DECAY_EXPONENT,
    )

    try:
        with warnings.catch_warnings():
            # covariance unused; scipy warns whenever a parameter is unconstrained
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
        # a flat trace has no variance, so R² is undefined
        else float("nan")
    )

    return CurveFit(
        converged=True,
        parameters={name: float(value) for name, value in zip(PARAMETER_NAMES, fitted_values, strict=True)},
        rmse=float(np.sqrt(np.mean(residuals**2))),
        r_squared=r_squared,
        parameters_at_bound=_parameters_at_bound(fitted_values),
    )
