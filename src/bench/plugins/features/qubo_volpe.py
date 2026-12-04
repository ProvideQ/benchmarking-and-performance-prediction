"""Volpe et al.'s nine statistical features of a QUBO instance.

Volpe's H(x) = Σ_i a_i·x_i + Σ_{i<j} b_ij·x_i·x_j gives b_ij = 2·Q_ij over the upper triangle.
Undefined features, such as the mean of no nonzero terms, are NaN and written as empty cells.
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
    """Returns the population variance, as Volpe computes it."""
    return float(values.var()) if values.size else float("nan")


def compute_volpe_features(qubo_matrix: np.ndarray) -> dict[str, float]:
    """Returns the nine features of a symmetric QUBO matrix; undefined ones are NaN."""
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
    """A feature extractor that summarizes a QUBO's coefficients."""

    name = "qubo_volpe"
    problem_types = frozenset({"qubo"})
    missing_sentinel = None
    categorical_columns = frozenset()

    def __init__(self, timeout_sec: float = 60.0) -> None:
        # accepted for a uniform interface, not enforced
        self.timeout_sec = timeout_sec

    def precheck(self) -> None:
        """Nothing to check."""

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
            # undefined feature -> empty cell
            **{name: ("" if np.isnan(value) else repr(value)) for name, value in features.items()},
        }
