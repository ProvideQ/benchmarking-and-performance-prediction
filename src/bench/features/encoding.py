"""Raw extractor output to model columns, the same way for training and prediction: a model
given other columns than it was fitted on does not fail, it predicts nonsense.

`build_model_matrix` encodes, then drops columns that are constant or never computed across
the training instances. Prediction (`predict`, the service) calls `align_to_model`, which
reindexes one encoded row onto the model's `feature_names`, inheriting that choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bench.core.features import ExtractorSpec

# XGBoost holds features as float32 and refuses anything beyond it ("Input data contains `inf`
# or a value too large"), e.g. a 1e100 sentinel or arithmetic on one.
FLOAT32_MAX = float(np.finfo(np.float32).max)

# Never features: identifiers, run bookkeeping, the label.
NON_FEATURE_COLUMNS = frozenset(
    {
        "instance",
        "solver",
        "status",
        "censored",
        "log_path",
        "trace_path",
        "wall_runtime_sec",
        "solver_reported_time_sec",
        "time_budget_sec",
    }
)


def one_hot_prefix(column: str) -> str:
    """How a one-hot column is named (`probtype` gives `probtype_1`); encoder and reindex share it."""
    return f"{column}_"


def is_feature_column(name: str, target_columns: frozenset[str] | set[str]) -> bool:
    """Whether a model-matrix column is a feature; the task's targets are excluded by name."""
    return name not in NON_FEATURE_COLUMNS and name not in target_columns


def encode_raw_features(raw: pd.DataFrame, spec: ExtractorSpec) -> pd.DataFrame:
    """Sentinel to NaN, then one-hot the categoricals. Does not prune.

    The sentinel must be NaN before anything measures how much a column varies: otherwise an
    all-sentinel column looks constant and a part-sentinel one more varied than it is.
    """
    encoded = raw.copy()

    numeric_columns = [name for name in encoded.columns if name != "instance"]
    for name in numeric_columns:
        encoded[name] = pd.to_numeric(encoded[name], errors="coerce")

    # The sentinel marks the absence of a number, not a small one.
    if spec.missing_sentinel is not None:
        encoded[numeric_columns] = encoded[numeric_columns].replace(spec.missing_sentinel, np.nan)

    # Unrepresentable values are missing too, for the same reason: 1e100 makes a column look varied.
    numeric = encoded[numeric_columns]
    encoded[numeric_columns] = numeric.where(np.isfinite(numeric) & (numeric.abs() <= FLOAT32_MAX), np.nan)

    # A category is not a magnitude: as an integer, trees would split on a made-up order.
    for column in sorted(spec.categorical_columns):
        if column not in encoded.columns:
            continue
        codes = encoded.pop(column).astype("Int64")
        dummies = pd.get_dummies(codes, prefix=column, dtype=float)
        encoded = pd.concat([encoded, dummies], axis=1)

    return encoded


def count_unrepresentable(raw: pd.DataFrame) -> dict[str, int]:
    """Per column, how many values `encode_raw_features` will treat as missing because float32
    cannot hold them. Reported, so it is visible how much of a column was never a measurement."""
    counts: dict[str, int] = {}
    for name in raw.columns:
        if name == "instance":
            continue
        numeric = pd.to_numeric(raw[name], errors="coerce")
        offending = numeric.notna() & (~np.isfinite(numeric) | (numeric.abs() > FLOAT32_MAX))
        count = int(offending.sum())
        if count:
            counts[name] = count
    return counts


@dataclass(frozen=True)
class AlignedFeatures:
    """One instance's row in the model's columns, with what went wrong getting there."""

    frame: pd.DataFrame
    extractor_name: str
    uncomputed_features: list[str] = field(default_factory=list)
    unknown_features: list[str] = field(default_factory=list)
    unseen_categorical_levels: dict[str, str] = field(default_factory=dict)

    @property
    def concerns(self) -> list[str]:
        messages: list[str] = []

        if self.uncomputed_features:
            messages.append(
                f"{len(self.uncomputed_features)} feature(s) came back missing and are "
                f"being treated as such, though the model was trained on them: "
                f"{', '.join(self.uncomputed_features)}"
            )
        if self.unknown_features:
            messages.append(
                f"{len(self.unknown_features)} feature(s) the model expects were not "
                f"produced by the '{self.extractor_name}' extractor at all: it, or "
                f"something it depends on, may have changed since the model was "
                f"trained: {', '.join(self.unknown_features)}"
            )
        for column, level in self.unseen_categorical_levels.items():
            messages.append(
                f"{column} {level} never occurred in the training set, so every "
                f"{column} column is zero: this instance is a kind of problem the "
                f"model has not seen"
            )
        return messages


def align_to_model(raw_row: dict[str, str], spec: ExtractorSpec, feature_names: list[str]) -> AlignedFeatures:
    """One raw row to the frame the model was fitted on; `feature_names` is the model's column order."""
    candidate = {name: value for name, value in raw_row.items() if name not in NON_FEATURE_COLUMNS}

    encoded = encode_raw_features(pd.DataFrame([candidate]), spec)

    # One row yields only its own level's dummy. The model's other levels are zeros, not missing,
    # and must not be reported as columns the extractor failed to produce.

    unseen: dict[str, str] = {}
    categorical_columns: set[str] = set()
    for column in sorted(spec.categorical_columns):
        prefix = one_hot_prefix(column)
        expected = [name for name in feature_names if name.startswith(prefix)]
        if not expected:
            continue
        categorical_columns.update(expected)

        produced = [name for name in encoded.columns if name.startswith(prefix)]
        for name in expected:
            encoded[name] = 0.0
        for name in produced:
            if name in expected:
                encoded[name] = 1.0
            else:
                unseen[column] = name.removeprefix(prefix)

    frame = encoded.reindex(columns=feature_names)

    # Two findings: a feature the extractor could not compute, and one it does not emit at all.
    # Dummies are derived, so they are neither.
    uncomputed = [
        name
        for name in feature_names
        if name in encoded.columns and name not in categorical_columns and bool(frame[name].isna().iloc[0])
    ]
    unknown = [name for name in feature_names if name not in encoded.columns and name not in categorical_columns]

    return AlignedFeatures(
        frame=frame,
        extractor_name=spec.name,
        uncomputed_features=uncomputed,
        unknown_features=unknown,
        unseen_categorical_levels=unseen,
    )
