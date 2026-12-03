"""How an instance is described before it is solved.

An extractor is built with its parameters, so a trained model can record them and inference
can rebuild the same extractor. `missing_sentinel` and `categorical_columns` let the features
be encoded without knowing which extractor produced them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable


class FailureReason(str, Enum):
    """Why an instance produced no feature row."""

    PARSE_ERROR = "parse_error"
    MODEL_FAILED = "model_failed"


@dataclass(frozen=True)
class ExtractionFailure:
    """An instance the extractor could not describe, and why. Recorded, not dropped."""

    instance: str
    reason: FailureReason
    detail: str


@dataclass(frozen=True)
class ExtractorSpec:
    """An extractor's encoding rules, without the extractor, so encoding can be tested alone."""

    name: str
    missing_sentinel: float | None
    categorical_columns: frozenset[str] = field(default_factory=frozenset)


def spec_of(extractor: FeatureExtractor) -> ExtractorSpec:
    """An extractor's encoding rules."""
    return ExtractorSpec(extractor.name, extractor.missing_sentinel, extractor.categorical_columns)


@runtime_checkable
class FeatureExtractor(Protocol):
    """Describe one instance, before it is solved."""

    # Must equal the name it is registered under.
    name: str
    # Checked against the dataset's problem type when the config loads.
    problem_types: frozenset[str]
    # What this extractor prints for a feature it could not compute.
    missing_sentinel: float | None
    # Category codes, one-hot encoded later rather than split on as magnitudes.
    categorical_columns: frozenset[str]

    def precheck(self) -> None:
        """Raise if this extractor cannot run here, e.g. its weights file is missing."""
        ...

    def describe_version(self) -> dict[str, str]:
        """What identifies this extractor's version: two runs' features are comparable only if it agrees."""
        ...

    def parameters(self) -> dict[str, object]:
        """The parameters this was built with.

        A model records them, so inference rebuilds the same extractor: other parameters would
        give different features under the same column names, without an error.
        """
        ...

    # Optional: assets() -> {parameter: path}, the files the features depend on beyond the
    # code. Bundle export copies them, and the service points the parameter at its copy.

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        """The raw feature row for one instance, or why there isn't one.

        Values stay strings, sentinels included; `build_model_matrix` converts them.
        """
        ...
