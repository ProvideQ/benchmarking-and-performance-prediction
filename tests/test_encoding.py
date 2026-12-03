"""The one encoder both `build_model_matrix` and `predict` call."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bench.core.features import ExtractorSpec
from bench.features.encoding import count_unrepresentable, encode_raw_features

SPEC = ExtractorSpec(name="test", missing_sentinel=-512.0, categorical_columns=frozenset({"probtype"}))


@pytest.mark.parametrize("value", [1e100, -1e100, np.inf, -np.inf, 1e39])
def test_a_value_the_model_cannot_represent_becomes_missing(value):
    """XGBoost holds float32, and feature calculators write 1e100 for a quantity that
    does not exist. Either way it is not a measurement."""
    raw = pd.DataFrame({"instance": ["a", "b"], "lp_objval": [value, 3.5]})

    encoded = encode_raw_features(raw, SPEC)

    assert encoded["lp_objval"].isna().iloc[0]
    assert encoded["lp_objval"].iloc[1] == 3.5
    assert count_unrepresentable(raw) == {"lp_objval": 1}


def test_representable_values_and_the_sentinel_are_untouched_and_converted():
    raw = pd.DataFrame({"instance": ["a", "b", "c"], "n_vars": [-512.0, 1e38, 2.0]})

    encoded = encode_raw_features(raw, SPEC)

    assert encoded["n_vars"].isna().iloc[0]
    assert encoded["n_vars"].iloc[1] == 1e38
    assert count_unrepresentable(raw) == {}
