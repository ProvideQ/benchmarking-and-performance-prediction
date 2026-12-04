"""The prediction task protocol.

A task turns solver runs into targets, fits a model and reports on it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from bench.core.solvers import Observation

if TYPE_CHECKING:
    import optuna

# steps each trace observed: the curve's trained range, recorded by bundle export
OBSERVED_STEPS_COLUMN = "observed_steps"

# required keys of every [[tasks]] table
TRAINING_PARAMETERS = frozenset(
    {
        "seed",
        "test_fraction",
        "cv_folds",
        "optuna_trials",
        "max_boost_rounds",
        "early_stopping_rounds",
        "bootstrap_samples",
    }
)


@runtime_checkable
class Prediction(Protocol):
    """A model's output for the rows it was given."""

    def columns(self, params: dict[str, Any]) -> dict[str, Any]:
        """Returns the prediction as named arrays for `predictions.csv`; a scalar applies to every row."""
        ...

    def summary(self) -> dict[str, Any]:
        """Returns one instance's prediction as flat scalars; raises for more than one."""
        ...


@runtime_checkable
class FittedModel(Protocol):
    """A trained model."""

    def save(self, directory: Path) -> list[str]:
        """Writes the files needed to reload this model and returns their names for model.json."""
        ...

    @classmethod
    def load(cls, directory: Path) -> FittedModel:
        """Rebuilds the model from what `save` wrote, without the training pipeline."""
        ...

    def predict(self, features: pd.DataFrame) -> Prediction: ...


@runtime_checkable
class PredictionTask(Protocol):
    """A quantity predicted from an instance's features."""

    # Must equal the name it is registered under.
    name: str
    # observation a solver must produce for this task; checked at config load
    requires: Observation
    # [[tasks]] keys beyond `TRAINING_PARAMETERS`; any other key is refused at config load
    required_parameters: frozenset[str]
    optional_parameters: frozenset[str]

    def build_targets(self, runs: pd.DataFrame, run_dir: Path, params: dict[str, Any]) -> pd.DataFrame:
        """Turns solver runs into the target columns plus `instance`, and optionally diagnostic columns."""
        ...

    def target_columns(self) -> list[str]:
        """Returns the target columns; every other column is a feature."""
        ...

    def stratification_labels(self, targets: pd.DataFrame) -> np.ndarray:
        """Returns each instance's class for stratifying the hold-out split and the tuning folds."""
        ...

    def search_space(self, trial: optuna.Trial, params: dict[str, Any]) -> dict[str, Any]:
        """Returns one Optuna trial's hyperparameters."""
        ...

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
        output_dir: Path,
    ) -> FittedModel:
        """Fits on these instances and writes the search to `output_dir`."""
        ...

    def load_model(self, directory: Path) -> FittedModel:
        """Reloads what `FittedModel.save` wrote."""
        ...

    def prediction_row(self, prediction: Prediction, params: dict[str, Any]) -> dict[str, Any]:
        """Returns one instance's prediction as a flat row."""
        ...

    def render_prediction(self, row: dict[str, Any]) -> list[str]:
        """Returns the lines `predict` prints."""
        ...

    def evaluate(
        self,
        model: FittedModel,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
    ) -> dict[str, float]:
        """Scores a model using only these rows, since the bootstrap calls it on resamples."""
        ...

    # reporting: the `evaluate` stage reads the CSVs `train` wrote, never the model

    def reported_metrics(self) -> list[tuple[str, str]]:
        """Returns (metric name, label) pairs in display order."""
        ...

    def overfitting_check(self) -> list[str]:
        """Returns the metrics to show train against test."""
        ...

    def commentary(self, test_metrics: dict[str, float]) -> list[str]:
        """Returns findings to flag to the reader, usually none."""
        ...

    def plots(
        self,
        predictions: pd.DataFrame,
        test_metrics: dict[str, float],
        bootstrap: dict[str, dict[str, float]],
        params: dict[str, Any],
        output_dir: Path,
    ) -> None:
        """Draws this task's figures from the held-out predictions."""
        ...
