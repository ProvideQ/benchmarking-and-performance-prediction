"""Volpe et al.'s statistical features of a QUBO instance: nine numbers, no probing.

They describe how dense the instance is and how its coefficients are distributed,
which shapes both the energy landscape and how many two-qubit interactions a quantum
solver has to express.

Second-order coefficient convention
-----------------------------------
Volpe writes the objective as

    H(x) = Σ_i a_i·x_i + Σ_{i<j} b_ij·x_i·x_j,

so b_ij is the single coefficient multiplying x_i·x_j. The stored matrix is symmetric,
with Q_ij = Q_ji = b_ij / 2 (see `bench.plugins.problems.qubo`), so b_ij = 2·Q_ij over the
upper triangle, which makes these features compare like-for-like with Volpe.

Empty categories
----------------
A QUBO with no nonzero linear terms has no mean linear coefficient: the mean of
nothing is undefined, not zero. Those cells are written empty and become missing
values, which XGBoost consumes as such. No sentinel is declared, because any real
number could be a genuine mean.

The raw matrix is used as persisted. Rescaling Q does not move its minimizer, but it
would erase the coefficient-scale information that the mean and variance features carry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench.core.features import ExtractionFailure, FailureReason
from bench.core.registry import EXTRACTORS
from bench.plugins.problems.qubo import load_qubo_matrix

FEATURE_NAMES: tuple[str, ...] = (
    "num_variables",
    "num_nonzero_first_order_terms",
    "num_nonzero_second_order_terms",
    "mean_nonzero_first_order_terms",
    "variance_nonzero_first_order_terms",
    "mean_nonzero_second_order_terms",
    "variance_nonzero_second_order_terms",
    "mean_all_nonzero_coefficients",
    "variance_all_nonzero_coefficients",
)


def _mean_or_missing(values: np.ndarray) -> float:
    return float(values.mean()) if values.size else float("nan")


def _variance_or_missing(values: np.ndarray) -> float:
    """Population variance, as Volpe computes it."""
    return float(values.var()) if values.size else float("nan")


def compute_volpe_features(qubo_matrix: np.ndarray) -> dict[str, float]:
    """The nine features for one symmetric QUBO matrix. Undefined ones are NaN."""
    diagonal = np.diag(qubo_matrix)
    nonzero_first_order = diagonal[diagonal != 0.0]

    upper_rows, upper_columns = np.triu_indices(qubo_matrix.shape[0], k=1)
    second_order = 2.0 * qubo_matrix[upper_rows, upper_columns]
    nonzero_second_order = second_order[second_order != 0.0]

    all_nonzero = np.concatenate([nonzero_first_order, nonzero_second_order])

    return {
        "num_variables": float(qubo_matrix.shape[0]),
        "num_nonzero_first_order_terms": float(nonzero_first_order.size),
        "num_nonzero_second_order_terms": float(nonzero_second_order.size),
        "mean_nonzero_first_order_terms": _mean_or_missing(nonzero_first_order),
        "variance_nonzero_first_order_terms": _variance_or_missing(nonzero_first_order),
        "mean_nonzero_second_order_terms": _mean_or_missing(nonzero_second_order),
        "variance_nonzero_second_order_terms": _variance_or_missing(nonzero_second_order),
        "mean_all_nonzero_coefficients": _mean_or_missing(all_nonzero),
        "variance_all_nonzero_coefficients": _variance_or_missing(all_nonzero),
    }


@EXTRACTORS.register
class QuboVolpeFeatureExtractor:
    """Read a QUBO matrix and summarize its coefficients."""

    name = "qubo_volpe"
    problem_types = frozenset({"qubo"})
    missing_sentinel = None
    categorical_columns = frozenset()

    def __init__(self, timeout_sec: float = 60.0) -> None:
        # Accepted for a uniform interface, not enforced: one pass over a small matrix.
        self.timeout_sec = timeout_sec

    def precheck(self) -> None:
        """Nothing to check: pure numpy."""

    def describe_version(self) -> dict[str, str]:
        return {"qubo_volpe": "1"}

    def parameters(self) -> dict[str, object]:
        return {"timeout_sec": self.timeout_sec}

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        try:
            qubo_matrix = load_qubo_matrix(instance_path)
        except (OSError, ValueError) as error:
            return ExtractionFailure(instance_path.name, FailureReason.PARSE_ERROR, str(error))

        features = compute_volpe_features(qubo_matrix)
        return {
            "instance": instance_path.name,
            # An undefined feature is an empty cell, which the encoder reads as missing.
            **{name: ("" if np.isnan(value) else repr(value)) for name, value in features.items()},
        }
