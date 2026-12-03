"""Predicting from a trained model directory: shared by `predict` and the prediction service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bench.core.features import ExtractionFailure
from bench.core.layout import ModelLayout
from bench.core.registry import EXTRACTORS


class DescriptionFailed(Exception):
    """The extractor could not describe the instance; carries its ExtractionFailure."""

    def __init__(self, failure: ExtractionFailure) -> None:
        super().__init__(f"could not describe {failure.instance} [{failure.reason.value}]: {failure.detail}")
        self.failure = failure


def load_model_manifest(model_dir: Path) -> dict[str, Any]:
    path = ModelLayout(model_dir).manifest
    if not path.is_file():
        raise FileNotFoundError(
            f"{model_dir} is not a trained model: no {path.name}. "
            f"A model directory is results/<RUN_ID>/models/<task>/<solver>."
        )
    return json.loads(path.read_text())


def rebuild_extractor(
    manifest: dict[str, Any], timeout_sec: float | None = None, parameter_overrides: dict | None = None
):
    """The extractor exactly as the training run configured it.

    Only the timeout is the caller's own. `parameter_overrides` says where an artifact lives
    on this host (a bundle's copy of the encoder weights), never what a feature means.
    """
    record = manifest["feature_extractor"]
    params = {**record["params"], **(parameter_overrides or {})}
    if timeout_sec is not None:
        params["timeout_sec"] = timeout_sec
    return EXTRACTORS.create(record["name"], params)


def extract_raw_row(extractor, instance_path: Path) -> dict[str, str]:
    """The extractor's row for one instance, as the `features` stage records it. Raises DescriptionFailed.

    Separate from aligning it to a model, so one row can serve several models.
    """
    raw_row = extractor.extract(instance_path)
    if isinstance(raw_row, ExtractionFailure):
        raise DescriptionFailed(raw_row)
    return raw_row
