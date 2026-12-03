"""Whether an instance lies inside the region a model was trained on.

A booster extrapolates flat: outside the training range it returns whatever its edge
leaves predicted, with no sign that it is guessing. The bundle carries each feature's
range over the training split, and an instance outside any of them is flagged. The
prediction is still returned -- it may be all there is -- but labelled for what it is.
"""

from __future__ import annotations

import math

import pandas as pd


def out_of_domain_warnings(features: pd.DataFrame, training_domain: dict[str, list[float]]) -> list[str]:
    """One warning per feature whose value falls outside its training [min, max]."""
    row = features.iloc[0]
    warnings = []
    for name, (low, high) in training_domain.items():
        if name not in row.index:
            continue
        value = float(row[name])
        if math.isnan(value):
            continue
        if value < low or value > high:
            warnings.append(f"{name} = {value:g} lies outside the training range [{low:g}, {high:g}]")
    return warnings
