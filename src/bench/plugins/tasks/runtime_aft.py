"""Predicts censored runtime with an XGBoost AFT model.

A censored run is the interval [runtime, inf). The output is the distribution log T = f(x) + sigma * Z.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.model_selection import StratifiedKFold

from bench.core.registry import TASKS
from bench.core.solvers import Observation
from bench.evaluation.metrics import evaluate_predictions

if TYPE_CHECKING:
    import optuna

logger = logging.getLogger("runtime_aft")

# XGBoost's AFT noise distributions for Z; 'extreme' is Gumbel-min, CDF 1 - exp(-exp(z)).
BASE_DISTRIBUTIONS = {
    "normal": stats.norm,
    "logistic": stats.logistic,
    "extreme": stats.gumbel_l,
}

# Fixed in every trial.
FIXED_PARAMETERS: dict[str, Any] = {
    "objective": "survival:aft",
    "eval_metric": "aft-nloglik",
    "tree_method": "hist",
    "gamma": 0,
}

BOOSTER_ARTIFACT = "booster.json"

# Default two-sided interval; 0.80 reports the 10th and 90th percentiles.
DEFAULT_INTERVAL = 0.80


class RuntimeDistribution:
    """A runtime distribution given by a location and a spread.

    `location_sec` is exp(f(x)), the median only when the distribution is symmetric.
    """

    def __init__(self, location_sec: np.ndarray, sigma: float, distribution: str) -> None:
        if distribution not in BASE_DISTRIBUTIONS:
            raise ValueError(
                f"unknown AFT loss distribution '{distribution}'; expected one of "
                f"{', '.join(sorted(BASE_DISTRIBUTIONS))}"
            )
        self.location_sec = np.asarray(location_sec, dtype=float)
        self.sigma = float(sigma)
        self.distribution = distribution

    @property
    def _base(self):
        return BASE_DISTRIBUTIONS[self.distribution]

    def quantile(self, q: float) -> np.ndarray:
        """Returns the q-th quantile of T in seconds, location * exp(sigma * z_q)."""
        return self.location_sec * np.exp(self.sigma * self._base.ppf(q))

    def probability_exceeds(self, budget_sec: float) -> np.ndarray:
        """Returns P(T > budget), the base survival function at (log b - log location) / sigma."""
        with np.errstate(divide="ignore"):
            z = (np.log(budget_sec) - np.log(self.location_sec)) / self.sigma
        return self._base.sf(z)

    def columns(self, params: dict[str, Any]) -> dict[str, Any]:
        """Returns the location, the interval around it, and the risk of exceeding the budget."""
        interval_width = float(params.get("interval", DEFAULT_INTERVAL))
        budget = float(params["time_budget_sec"])
        tail = (1.0 - interval_width) / 2.0

        return {
            "predicted_runtime_sec": self.location_sec,
            "interval": interval_width,
            "interval_lower_sec": self.quantile(tail),
            "interval_upper_sec": self.quantile(1.0 - tail),
            "time_budget_sec": budget,
            "probability_exceeds_budget": self.probability_exceeds(budget),
        }

    def summary(self) -> dict[str, Any]:
        if len(self.location_sec) != 1:
            raise ValueError(f"summary() describes one instance, but this prediction covers {len(self.location_sec)}")
        return {
            "predicted_runtime_sec": float(self.location_sec[0]),
            "aft_loss_distribution": self.distribution,
            "aft_loss_distribution_scale": self.sigma,
        }


class AftModel:
    """The fitted booster."""

    def __init__(self, booster: xgb.Booster) -> None:
        self.booster = booster

    @staticmethod
    def _loss_parameters(booster: xgb.Booster) -> tuple[str, float]:
        """Returns the loss distribution and scale, read off the booster itself."""
        configuration = json.loads(booster.save_config())
        loss = configuration["learner"]["objective"]["aft_loss_param"]
        return (
            str(loss["aft_loss_distribution"]),
            float(loss["aft_loss_distribution_scale"]),
        )

    def save(self, directory: Path) -> list[str]:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / BOOSTER_ARTIFACT)
        return [BOOSTER_ARTIFACT]

    @classmethod
    def load(cls, directory: Path) -> AftModel:
        booster = xgb.Booster()
        booster.load_model(directory / BOOSTER_ARTIFACT)
        return cls(booster)

    def predict(self, features: pd.DataFrame) -> RuntimeDistribution:
        location = self.booster.predict(xgb.DMatrix(features))
        distribution, sigma = self._loss_parameters(self.booster)
        return RuntimeDistribution(location, sigma, distribution)


def build_dmatrix(features: pd.DataFrame, lower_bounds: np.ndarray, upper_bounds: np.ndarray) -> xgb.DMatrix:
    matrix = xgb.DMatrix(features)
    matrix.set_float_info("label_lower_bound", lower_bounds)
    matrix.set_float_info("label_upper_bound", upper_bounds)
    return matrix


@TASKS.register
class RuntimeAftTask:
    """Censored runtime, modelled as an accelerated failure time."""

    name = "runtime_aft"
    requires = Observation.TERMINAL
    required_parameters = frozenset({"runtime_floor_sec"})
    optional_parameters = frozenset({"runtime_column", "interval"})

    def target_columns(self) -> list[str]:
        return ["runtime_sec", "censored", "status", "y_lower", "y_upper"]

    def build_targets(self, runs: pd.DataFrame, run_dir: Path, params: dict[str, Any]) -> pd.DataFrame:
        """Turns terminal runs into AFT censoring intervals, flooring the runtime first."""
        runtime_column = params.get("runtime_column", "wall_runtime_sec")
        floor = float(params["runtime_floor_sec"])

        runtime = runs[runtime_column].astype(float).clip(lower=floor)
        censored = runs["censored"].astype(bool)

        targets = pd.DataFrame(
            {
                "instance": runs["instance"],
                "runtime_sec": runtime,
                "censored": censored,
                "status": runs["status"],
                "y_lower": runtime,
                "y_upper": np.where(censored, np.inf, runtime),
            }
        )

        if censored.sum() == 0:
            logger.warning("Nothing is censored. An AFT model is pointless here; the time budget was never binding.")
        if censored.all():
            raise ValueError(
                "Every instance is censored. There is no signal to fit: the model "
                "would be shown a lower bound and never an answer."
            )
        return targets

    def stratification_labels(self, targets: pd.DataFrame) -> np.ndarray:
        """Returns the censoring flag, so the share of censored instances does not drift."""
        return targets["censored"].to_numpy(dtype=bool).astype(int)

    def search_space(self, trial: optuna.Trial, params: dict[str, Any]) -> dict[str, Any]:
        """Returns one trial's parameters; early stopping decides the rounds."""
        seed = int(params["seed"])
        return {
            **FIXED_PARAMETERS,
            "seed": seed,
            "aft_loss_distribution": trial.suggest_categorical("aft_loss_distribution", list(BASE_DISTRIBUTIONS)),
            "aft_loss_distribution_scale": trial.suggest_float("aft_loss_distribution_scale", 0.1, 10.0, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
        }

    def _make_cv_folds(
        self, event_observed: np.ndarray, cv_folds: int, seed: int
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Returns folds stratified on censoring, as index pairs for `xgb.cv`."""
        splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        placeholder = np.zeros(len(event_observed))
        return [
            (train_index, validation_index)
            for train_index, validation_index in splitter.split(placeholder, event_observed.astype(int))
        ]

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
        output_dir: Path,
    ) -> AftModel:
        """Tunes with a stratified CV, then refits on everything given."""
        seed = int(params["seed"])
        cv_folds = int(params["cv_folds"])

        lower_bounds = targets["y_lower"].to_numpy(dtype=float)
        upper_bounds = targets["y_upper"].to_numpy(dtype=float)
        # observed event exactly when the AFT interval is a point
        event_observed = np.isfinite(upper_bounds)

        folds = self._make_cv_folds(event_observed, cv_folds, seed)
        matrix = build_dmatrix(features, lower_bounds, upper_bounds)
        # Imported here: training-only, and the prediction service loads this module.
        from bench.core.tuning import tune_and_refit

        booster = tune_and_refit(
            matrix,
            folds,
            lambda trial: self.search_space(trial, params),
            FIXED_PARAMETERS,
            "aft-nloglik",
            params,
            output_dir,
        )
        return AftModel(booster)

    def load_model(self, directory: Path) -> AftModel:
        return AftModel.load(directory)

    def evaluate(
        self,
        model: AftModel,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
    ) -> dict[str, float]:
        prediction = model.predict(features)
        return evaluate_predictions(
            predicted_durations=prediction.location_sec,
            lower_bounds=targets["y_lower"].to_numpy(dtype=float),
            upper_bounds=targets["y_upper"].to_numpy(dtype=float),
            time_budget_sec=float(params["time_budget_sec"]),
            runtime_floor_sec=float(params["runtime_floor_sec"]),
        )

    def reported_metrics(self) -> list[tuple[str, str]]:
        return [
            ("share_of_censored_predicted_below_bound", "censored predicted below their own bound"),
            ("timeout_ranking_auc", "timeout ranking AUC"),
            ("timeout_recall", "timeout recall"),
            ("timeout_precision", "timeout precision"),
            ("concordance_all", "C-index (all instances)"),
            ("concordance_solved", "C-index (solved only)"),
            ("spearman_solved", "Spearman (solved only)"),
            ("rmse_log10_solved", "log10-RMSE (solved only)"),
        ]

    def overfitting_check(self) -> list[str]:
        return [
            "concordance_all",
            "rmse_log10_solved",
            "share_of_censored_predicted_below_bound",
        ]

    def commentary(self, test_metrics: dict[str, float]) -> list[str]:
        notes: list[str] = []

        share_below = float(test_metrics.get("share_of_censored_predicted_below_bound", np.nan))
        if np.isfinite(share_below) and share_below > 0.5:
            notes.append(
                f"  NOTE: {share_below:.0%} of censored instances are predicted to "
                f"finish below their own\n"
                f"        lower bound. The model under-predicts the hard cases."
            )

        ranking_auc = float(test_metrics.get("timeout_ranking_auc", np.nan))
        timeout_recall = float(test_metrics.get("timeout_recall", np.nan))
        if np.isfinite(ranking_auc) and np.isfinite(timeout_recall) and ranking_auc > 0.75 and timeout_recall < 0.5:
            notes.append(
                f"  NOTE: the model ranks the hard instances well (AUC {ranking_auc:.2f}) "
                f"but does not say\n"
                f"        so at the budget (recall {timeout_recall:.2f}). That is a "
                f"calibration failure, not\n"
                f"        an ignorance one: the ordering is there and the predicted "
                f"durations are\n"
                f"        systematically too short. A decision threshold below the "
                f"budget, or a\n"
                f"        different AFT loss distribution, would recover it -- more "
                f"features would not."
            )
        return notes

    def plots(
        self,
        predictions: pd.DataFrame,
        test_metrics: dict[str, float],
        bootstrap: dict[str, dict[str, float]],
        params: dict[str, Any],
        output_dir: Path,
    ) -> None:
        from bench.evaluation.plots import plot_calibration, plot_metric_intervals

        output_dir.mkdir(parents=True, exist_ok=True)
        plot_calibration(
            predicted_durations=predictions["predicted_runtime_sec"].to_numpy(dtype=float),
            true_durations=predictions["y_lower"].to_numpy(dtype=float),
            censored=predictions["censored"].to_numpy(dtype=bool),
            time_budget_sec=float(params["time_budget_sec"]),
            output_path=output_dir / "calibration_test.png",
        )
        plot_metric_intervals(
            test_metrics=test_metrics,
            bootstrap=bootstrap,
            output_path=output_dir / "metric_intervals.png",
            shown=self.reported_metrics(),
        )

    def prediction_row(self, prediction: RuntimeDistribution, params: dict[str, Any]) -> dict[str, Any]:
        """Returns one instance's prediction as scalars, taken from `columns()` to match predictions.csv."""
        reported = prediction.columns(params)

        def scalar(value: Any) -> Any:
            return float(np.asarray(value).reshape(-1)[0]) if np.ndim(value) else value

        return {
            **prediction.summary(),
            **{name: scalar(value) for name, value in reported.items() if name != "predicted_runtime_sec"},
        }

    def render_prediction(self, row: dict[str, Any]) -> list[str]:
        interval_percent = round(100 * float(row["interval"]))
        return [
            f"predicted  : {render_duration(row['predicted_runtime_sec'])}",
            f"{interval_percent}% range  : "
            f"{render_duration(row['interval_lower_sec'])} - "
            f"{render_duration(row['interval_upper_sec'])}",
            f"budget     : {render_duration(row['time_budget_sec'])} -> "
            f"P(exceeds) = {row['probability_exceeds_budget']:.2f}",
        ]


def render_duration(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "n/a"
    if seconds >= 100:
        return f"{seconds:.0f} s"
    if seconds >= 1:
        return f"{seconds:.1f} s"
    return f"{seconds:.3g} s"
