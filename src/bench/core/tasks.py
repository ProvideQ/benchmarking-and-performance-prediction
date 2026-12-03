"""What is being predicted: a task turns solver runs into targets, fits a model and reports on it."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from bench.core.solvers import Observation

if TYPE_CHECKING:
    import optuna

# The targets of a task over traces carry how many steps each trace observed: the curve's
# trained range, which bundle export records.
OBSERVED_STEPS_COLUMN = "observed_steps"

# What `train` and the tuning read from every [[tasks]] table; each is required.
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
    """What a model says about the rows it was given."""

    def columns(self, params: dict[str, Any]) -> dict[str, Any]:
        """The prediction as named arrays, for `predictions.csv`; a scalar goes to every row.

        Takes the task's parameters because some outputs depend on them (e.g. `runtime_aft`'s
        interval width), not only on the booster.
        """
        ...

    def summary(self) -> dict[str, Any]:
        """One instance's prediction as flat scalars. Raises if given more."""
        ...


@runtime_checkable
class FittedModel(Protocol):
    """A trained model."""

    def save(self, directory: Path) -> list[str]:
        """Write the files needed to reload this; return their names, which model.json records."""
        ...

    @classmethod
    def load(cls, directory: Path) -> FittedModel:
        """Rebuild from what `save` wrote, without the pipeline that trained it."""
        ...

    def predict(self, features: pd.DataFrame) -> Prediction: ...


@runtime_checkable
class PredictionTask(Protocol):
    """One thing that can be predicted from an instance's features."""

    # Must equal the name it is registered under.
    name: str
    # What a solver must produce for this task to learn from. Checked against the
    # solvers' `produces` when the config loads.
    requires: Observation
    # The keys its [[tasks]] table may set beyond `TRAINING_PARAMETERS`. Anything else is
    # refused when the config loads, so a misspelt key cannot silently fall back to a default.
    required_parameters: frozenset[str]
    optional_parameters: frozenset[str]

    def build_targets(self, runs: pd.DataFrame, run_dir: Path, params: dict[str, Any]) -> pd.DataFrame:
        """Turn solver runs into the columns to fit, plus `instance`.

        Takes `run_dir` so a task can open traces. May add diagnostic columns beyond
        `target_columns()`, such as how well a curve fitted.
        """
        ...

    def target_columns(self) -> list[str]:
        """The columns `build_targets` adds. Everything else is a feature."""
        ...

    def stratification_labels(self, targets: pd.DataFrame) -> np.ndarray:
        """The class of each instance, to stratify the hold-out and the tuning folds on.

        Not `xgb.cv(stratified=True)`: that stratifies on the label, and e.g. an AFT label is
        an interval, not a class.
        """
        ...

    def search_space(self, trial: optuna.Trial, params: dict[str, Any]) -> dict[str, Any]:
        """One Optuna trial's hyperparameters."""
        ...

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
        output_dir: Path,
    ) -> FittedModel:
        """Fit on these instances, and write search to `output_dir`."""
        ...

    def load_model(self, directory: Path) -> FittedModel:
        """Reload what `FittedModel.save` wrote."""
        ...

    def prediction_row(self, prediction: Prediction, params: dict[str, Any]) -> dict[str, Any]:
        """One instance's prediction as a flat row."""
        ...

    def render_prediction(self, row: dict[str, Any]) -> list[str]:
        """The lines `predict` prints."""
        ...

    def evaluate(
        self,
        model: FittedModel,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
    ) -> dict[str, float]:
        """Score a model on these rows.

        Must depend only on the rows given: the bootstrap resamples them and
        calls this again.
        """
        ...

    # Reporting: `evaluate` reads the CSVs `train` wrote, never the model, so figures can be
    # redrawn without refitting.

    def reported_metrics(self) -> list[tuple[str, str]]:
        """(metric name, label) pairs, in the order to show them."""
        ...

    def overfitting_check(self) -> list[str]:
        """The metrics worth showing train against test."""
        ...

    def commentary(self, test_metrics: dict[str, float]) -> list[str]:
        """Findings worth flagging to the reader. Usually empty."""
        ...

    def plots(
        self,
        predictions: pd.DataFrame,
        test_metrics: dict[str, float],
        bootstrap: dict[str, dict[str, float]],
        params: dict[str, Any],
        output_dir: Path,
    ) -> None:
        """Draw this task's figures from the held-out predictions."""
        ...
