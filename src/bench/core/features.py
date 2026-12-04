"""The feature extractor protocol, which describes an instance before it is solved."""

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
    """An instance the extractor could not describe, and why."""

    instance: str
    reason: FailureReason
    detail: str


@dataclass(frozen=True)
class ExtractorSpec:
    """An extractor's encoding rules, without the extractor."""

    name: str
    missing_sentinel: float | None
    categorical_columns: frozenset[str] = field(default_factory=frozenset)


def spec_of(extractor: FeatureExtractor) -> ExtractorSpec:
    """Returns an extractor's encoding rules."""
    return ExtractorSpec(extractor.name, extractor.missing_sentinel, extractor.categorical_columns)


@runtime_checkable
class FeatureExtractor(Protocol):
    """Describes one instance before it is solved."""

    # Must equal the name it is registered under.
    name: str
    # checked against the dataset's problem type at config load
    problem_types: frozenset[str]
    # value written for a feature that could not be computed
    missing_sentinel: float | None
    # category codes, one-hot encoded rather than split on as magnitudes
    categorical_columns: frozenset[str]

    def precheck(self) -> None:
        """Raises if this extractor cannot run here, e.g. its weights file is missing."""
        ...

    def describe_version(self) -> dict[str, str]:
        """Returns what identifies this extractor's version."""
        ...

    def parameters(self) -> dict[str, object]:
        """Returns the parameters this extractor was built with."""
        ...

    # optional: assets() -> {parameter: path}, the files the features depend on; copied into bundles

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        """Returns the raw feature row for one instance as strings, or why there is none."""
        ...
