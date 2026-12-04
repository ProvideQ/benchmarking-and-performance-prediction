"""Encodes raw extractor output into model columns, the same way for training and prediction.

`build_model_matrix` prunes constant and uncomputed columns; `align_to_model` reindexes a row onto the model's
`feature_names`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bench.core.features import ExtractorSpec

# XGBoost holds features as float32
FLOAT32_MAX = float(np.finfo(np.float32).max)

# identifiers, run bookkeeping, labels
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
    """Returns the one-hot column prefix (`probtype` gives `probtype_1`)."""
    return f"{column}_"


def is_feature_column(name: str, target_columns: frozenset[str] | set[str]) -> bool:
    """Returns whether a model-matrix column is a feature."""
    return name not in NON_FEATURE_COLUMNS and name not in target_columns


def encode_raw_features(raw: pd.DataFrame, spec: ExtractorSpec) -> pd.DataFrame:
    """Maps the sentinel and unrepresentable values to NaN, then one-hot encodes the categoricals."""
    encoded = raw.copy()

    numeric_columns = [name for name in encoded.columns if name != "instance"]
    for name in numeric_columns:
        encoded[name] = pd.to_numeric(encoded[name], errors="coerce")

    # sentinel to NaN
    if spec.missing_sentinel is not None:
        encoded[numeric_columns] = encoded[numeric_columns].replace(spec.missing_sentinel, np.nan)

    # values beyond float32 to NaN
    numeric = encoded[numeric_columns]
    encoded[numeric_columns] = numeric.where(np.isfinite(numeric) & (numeric.abs() <= FLOAT32_MAX), np.nan)

    # one-hot the categoricals
    for column in sorted(spec.categorical_columns):
        if column not in encoded.columns:
            continue
        codes = encoded.pop(column).astype("Int64")
        dummies = pd.get_dummies(codes, prefix=column, dtype=float)
        encoded = pd.concat([encoded, dummies], axis=1)

    return encoded


def count_unrepresentable(raw: pd.DataFrame) -> dict[str, int]:
    """Returns per column how many values `encode_raw_features` drops because float32 cannot hold them."""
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
    """One instance's row in the model's columns, with alignment problems."""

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
    """Aligns one raw row to the model's columns `feature_names`."""
    candidate = {name: value for name, value in raw_row.items() if name not in NON_FEATURE_COLUMNS}

    encoded = encode_raw_features(pd.DataFrame([candidate]), spec)

    # the model's other levels are zeros, not missing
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

    # dummies are neither uncomputed nor unknown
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
