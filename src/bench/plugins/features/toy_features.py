"""Trivial features for the toy dataset: the numbers its instances carry."""

from __future__ import annotations

import json
from pathlib import Path

from bench.core.features import ExtractionFailure, FailureReason
from bench.core.registry import EXTRACTORS

TOY_MISSING_SENTINEL = -999.0


@EXTRACTORS.register
class ToyFeatureExtractor:
    """Read the numbers back out of a toy instance as features."""

    name = "toy_features"
    problem_types = frozenset({"toy"})
    missing_sentinel = TOY_MISSING_SENTINEL
    categorical_columns = frozenset({"family"})

    def __init__(self, timeout_sec: float = 10.0) -> None:
        self.timeout_sec = timeout_sec

    def precheck(self) -> None:
        """Nothing to check: this extractor is pure Python and always available."""

    def describe_version(self) -> dict[str, str]:
        return {"toy_features": "1"}

    def parameters(self) -> dict[str, object]:
        return {"timeout_sec": self.timeout_sec}

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        try:
            payload = json.loads(instance_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            return ExtractionFailure(instance_path.name, FailureReason.PARSE_ERROR, str(error))

        size = payload["size"]
        hardness = payload["hardness"]

        return {
            "instance": instance_path.name,
            "family": str(payload["family"]),
            "size": str(size),
            "hardness": f"{hardness:.6f}",
            "log_size": f"{size**0.5:.6f}",
            "never_computed": str(TOY_MISSING_SENTINEL),
            # A column that is genuinely constant.
            "always_one": "1.0",
        }
