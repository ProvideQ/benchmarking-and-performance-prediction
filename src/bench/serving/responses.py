"""What a prediction looks like on the wire, per task.

The caller -- ProvideQ's toolbox-server, and through it the web UI -- should be able to plot
a curve without knowing its formula, and still have the formula for anything cleverer. So a
curve response carries the family and parameters, points sampled from it, and derived
numbers computed here with the same functions the training pipeline evaluates curves with.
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

# Steps sampled when the bundle does not say how far its traces ran: what `predict` reports.
DEFAULT_SAMPLED_STEPS = max(REPORTED_STEPS)
# At most this many points per curve; the rest of the range is spaced logarithmically.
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
                # Null rather than a number read off the power law far past any trace.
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
