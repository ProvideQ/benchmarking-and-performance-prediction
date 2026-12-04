"""Checks whether an instance lies inside a model's training domain."""

from __future__ import annotations

import math

import pandas as pd


def out_of_domain_warnings(features: pd.DataFrame, training_domain: dict[str, list[float]]) -> list[str]:
    """Returns one warning per feature outside its training [min, max]."""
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
