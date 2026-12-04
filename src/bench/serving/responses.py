"""Builds the response body of a prediction, per task.

A curve response carries the curve's family and parameters, sampled points and derived numbers.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from bench.plugins.tasks.anytime_curve import (
    EXTRAPOLATION_FACTOR,
    REPORTED_SHARE_OF_CEILING,
    REPORTED_STEPS,
    predicted_column,
)
from bench.plugins.tasks.curve_fitting import PARAMETER_NAMES, power_law, steps_to_reach_share_of_ceiling

# used when the bundle does not record max_trained
DEFAULT_SAMPLED_STEPS = max(REPORTED_STEPS)
# points per curve; longer ranges are spaced logarithmically
MAXIMUM_SAMPLES = 60


def sampled_steps(maximum_step: int) -> list[int]:
    if maximum_step <= MAXIMUM_SAMPLES:
        return list(range(1, maximum_step + 1))
    spaced = np.unique(np.round(np.geomspace(1, maximum_step, MAXIMUM_SAMPLES)).astype(int))
    return [int(step) for step in spaced]


def anytime_curve_response(bundle, prediction) -> dict[str, Any]:
    summary = prediction.summary()
    parameters = {name: summary[predicted_column(name)] for name in PARAMETER_NAMES}
    values = [parameters[name] for name in PARAMETER_NAMES]

    max_trained = bundle.binding["x_axis"].get("max_trained")
    maximum_step = int(max_trained) if max_trained else DEFAULT_SAMPLED_STEPS
    steps = sampled_steps(maximum_step)
    samples = [[step, float(power_law(float(step), *values))] for step in steps]

    steps_to_share = steps_to_reach_share_of_ceiling(*values, share=REPORTED_SHARE_OF_CEILING)
    return {
        "curve": {
            "family": "power_law",
            "formula": "q(s) = quality_ceiling - gap_amplitude * s^(-decay_exponent)",
            "params": parameters,
        },
        "samples": samples,
        "derived": {
            "stepsToShareOfCeiling": {
                "share": REPORTED_SHARE_OF_CEILING,
                # null when extrapolated far past the trained range
                "steps": (
                    steps_to_share
                    if math.isfinite(steps_to_share) and steps_to_share <= EXTRAPOLATION_FACTOR * maximum_step
                    else None
                ),
            },
            "qualityAtLastTrainedStep": samples[-1][1],
        },
    }


RESPONSE_BUILDERS = {"anytime_curve": anytime_curve_response}
