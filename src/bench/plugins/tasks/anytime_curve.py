"""Predict the shape of a solver's anytime curve from an instance's features.

Each solver trace -- quality against step -- is fitted with the power law in
`bench.plugins.tasks.curve_fitting`:

    q(s) = quality_ceiling − gap_amplitude · s^(−decay_exponent)

and the three fitted parameters become the instance's targets. One multi-output
XGBoost booster predicts all three, tuned by one Optuna study. The targets are
standardized with the training set's mean and deviation first, because the booster's
eval metric averages the outputs' errors and would otherwise be dominated by whichever
parameter has the widest range.

Generic over TRACE solvers, with one requirement on them: quality lies in [0, 1]. The
fit's bounds assume it, so a trace outside that range is a wiring error and raises.

Which runs yield no target, and why, is recorded per instance in `fit_status`:

    ok                 fitted; the only status with targets
    fit_failed         the least-squares fit did not converge
    too_few_points     fewer points than the power law needs to be identified
    quality_undefined  the solver wrote no quality for this run
    time_limit         cut off by the wall-clock budget, so the trace is a prefix of a
                       different length than every other instance's
    solver_error       the run failed; `build_model_matrix` drops these anyway
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold

from bench.core.registry import TASKS
from bench.core.solvers import Observation, SolverStatus, read_trace
from bench.core.tasks import OBSERVED_STEPS_COLUMN
from bench.evaluation.curve_metrics import evaluate_curve_predictions
from bench.plugins.tasks.curve_fitting import (
    LOWER_BOUNDS,
    MINIMUM_POINTS,
    PARAMETER_NAMES,
    UPPER_BOUNDS,
    fit_power_law,
    power_law,
    steps_to_reach_share_of_ceiling,
)

if TYPE_CHECKING:
    import optuna

logger = logging.getLogger("anytime_curve")


# The same in every trial, because they define the problem rather than tune it.
FIXED_PARAMETERS: dict[str, Any] = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "multi_strategy": "one_output_per_tree",
}

BOOSTER_ARTIFACT = "booster.json"
TARGET_SCALING_ARTIFACT = "target_scaling.json"

# How much a quality slightly outside [0, 1] is forgiven, for floating-point round-off.
QUALITY_RANGE_TOLERANCE = 1e-9

# What `predict` and the service report. Presentation only: nothing is fitted or scored on these.
REPORTED_STEPS = (1, 5, 10, 25, 50)
REPORTED_SHARE_OF_CEILING = 0.9
# A saturation step beyond this many times the curve's range is read off the power law far
# outside any trace it was fitted to (a ceiling at its bound can put it at millions), so it
# is reported as not reached instead of as a number.
EXTRAPOLATION_FACTOR = 10
EXTRAPOLATION_LIMIT_STEPS = EXTRAPOLATION_FACTOR * max(REPORTED_STEPS)

# Below this spread the quality ceiling is effectively a constant, and an R² over it
# says nothing.
NEAR_CONSTANT_STANDARD_DEVIATION = 0.02


class FitStatus(str, Enum):
    """Why an instance does or does not have targets. See the module docstring."""

    OK = "ok"
    FIT_FAILED = "fit_failed"
    TOO_FEW_POINTS = "too_few_points"
    QUALITY_UNDEFINED = "quality_undefined"
    TIME_LIMIT = "time_limit"
    SOLVER_ERROR = "solver_error"


def predicted_column(parameter_name: str) -> str:
    return f"predicted_{parameter_name}"


@dataclass(frozen=True)
class TargetScaling:
    """The training set's mean and deviation per target, to undo the standardization."""

    means: np.ndarray
    standard_deviations: np.ndarray

    @classmethod
    def from_training(cls, targets: np.ndarray) -> TargetScaling:
        deviations = targets.std(axis=0)
        # A target that does not vary standardizes to zero rather than to a division by
        # zero; the booster then predicts its mean.
        deviations = np.where(deviations > 0.0, deviations, 1.0)
        return cls(means=targets.mean(axis=0), standard_deviations=deviations)

    def standardize(self, targets: np.ndarray) -> np.ndarray:
        return (targets - self.means) / self.standard_deviations

    def restore(self, standardized: np.ndarray) -> np.ndarray:
        return standardized * self.standard_deviations + self.means

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    "parameter_names": list(PARAMETER_NAMES),
                    "means": self.means.tolist(),
                    "standard_deviations": self.standard_deviations.tolist(),
                },
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def from_json(cls, text: str) -> TargetScaling:
        payload = json.loads(text)
        if tuple(payload["parameter_names"]) != PARAMETER_NAMES:
            raise ValueError(
                f"this model was scaled for parameters {payload['parameter_names']}, "
                f"but the curve form now has {list(PARAMETER_NAMES)}"
            )
        return cls(
            means=np.asarray(payload["means"], dtype=float),
            standard_deviations=np.asarray(payload["standard_deviations"], dtype=float),
        )


class CurvePrediction:
    """Predicted curve parameters, one row per instance, in `PARAMETER_NAMES` order."""

    def __init__(self, parameters: np.ndarray) -> None:
        self.parameters = np.asarray(parameters, dtype=float).reshape(-1, len(PARAMETER_NAMES))

    def columns(self, params: dict[str, Any]) -> dict[str, Any]:
        """The fitted parameters. Nothing here depends on the task's params."""
        return {predicted_column(name): self.parameters[:, index] for index, name in enumerate(PARAMETER_NAMES)}

    def summary(self) -> dict[str, Any]:
        if len(self.parameters) != 1:
            raise ValueError(f"summary() describes one instance, but this prediction covers {len(self.parameters)}")
        return {predicted_column(name): float(self.parameters[0, index]) for index, name in enumerate(PARAMETER_NAMES)}


class CurveModel:
    """The fitted booster, and the scaling its outputs are undone with."""

    def __init__(self, booster: xgb.Booster, scaling: TargetScaling) -> None:
        self.booster = booster
        self.scaling = scaling

    def save(self, directory: Path) -> list[str]:
        directory.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(directory / BOOSTER_ARTIFACT)
        (directory / TARGET_SCALING_ARTIFACT).write_text(self.scaling.to_json())
        return [BOOSTER_ARTIFACT, TARGET_SCALING_ARTIFACT]

    @classmethod
    def load(cls, directory: Path) -> CurveModel:
        booster = xgb.Booster()
        booster.load_model(directory / BOOSTER_ARTIFACT)
        scaling = TargetScaling.from_json((directory / TARGET_SCALING_ARTIFACT).read_text())
        return cls(booster, scaling)

    def predict(self, features: pd.DataFrame) -> CurvePrediction:
        standardized = self.booster.predict(xgb.DMatrix(features)).reshape(-1, len(PARAMETER_NAMES))
        # Every fitted target lies inside the fit's bounds, so a prediction outside them
        # describes a curve no trace could have produced; it is clipped back.
        parameters = np.clip(self.scaling.restore(standardized), LOWER_BOUNDS, UPPER_BOUNDS)
        return CurvePrediction(parameters)


def fit_one_trace(trace: pd.DataFrame) -> dict[str, Any]:
    """One trace to its targets and fit diagnostics, as one targets.csv row (minus `instance`)."""
    finite = trace[np.isfinite(trace["quality"].astype(float))]
    row: dict[str, Any] = {name: np.nan for name in PARAMETER_NAMES}
    row[OBSERVED_STEPS_COLUMN] = float(trace["step"].max()) if len(trace) else np.nan
    row.update(fit_rmse=np.nan, fit_r_squared=np.nan, parameters_at_bound="")

    if finite.empty:
        row["fit_status"] = FitStatus.QUALITY_UNDEFINED.value
        return row
    if len(finite) < MINIMUM_POINTS:
        row["fit_status"] = FitStatus.TOO_FEW_POINTS.value
        return row

    fit = fit_power_law(finite["step"].to_numpy(float), finite["quality"].to_numpy(float))
    if not fit.converged:
        row["fit_status"] = FitStatus.FIT_FAILED.value
        return row

    row.update(fit.parameters)
    row.update(
        fit_status=FitStatus.OK.value,
        fit_rmse=fit.rmse,
        fit_r_squared=fit.r_squared,
        parameters_at_bound=";".join(fit.parameters_at_bound),
    )
    return row


@TASKS.register
class AnytimeCurveTask:
    """The anytime curve's power-law parameters, predicted by one multi-output booster."""

    name = "anytime_curve"
    requires = Observation.TRACE
    required_parameters: frozenset[str] = frozenset()
    optional_parameters: frozenset[str] = frozenset()

    def target_columns(self) -> list[str]:
        return [*PARAMETER_NAMES, OBSERVED_STEPS_COLUMN]

    def build_targets(self, runs: pd.DataFrame, run_dir: Path, params: dict[str, Any]) -> pd.DataFrame:
        """One row per run: the fitted parameters, or why there are none.

        Takes `censored` as the solver set it, from its status, like every task.
        """
        rows = []
        for run in runs.itertuples(index=False):
            if run.status == SolverStatus.ERROR.value:
                row = {"fit_status": FitStatus.SOLVER_ERROR.value}
            elif bool(run.censored):
                row = {"fit_status": FitStatus.TIME_LIMIT.value}
            else:
                trace = read_trace(run_dir / str(run.trace_path))
                self._require_quality_in_range(trace, run)
                row = fit_one_trace(trace)
            rows.append({"instance": run.instance, **row})

        columns = [
            "instance",
            *self.target_columns(),
            "fit_status",
            "fit_rmse",
            "fit_r_squared",
            "parameters_at_bound",
        ]
        targets = pd.DataFrame(rows).reindex(columns=columns)

        counts = targets["fit_status"].value_counts().to_dict()
        logger.info("curve fits: %s", counts)
        if counts.get(FitStatus.OK.value, 0) == 0:
            raise ValueError(f"No trace could be fitted ({counts}). There is no curve to learn.")
        return targets

    @staticmethod
    def _require_quality_in_range(trace: pd.DataFrame, run: Any) -> None:
        quality = trace["quality"].astype(float)
        finite = quality[np.isfinite(quality)]
        if ((finite < -QUALITY_RANGE_TOLERANCE) | (finite > 1.0 + QUALITY_RANGE_TOLERANCE)).any():
            raise ValueError(
                f"solver {run.solver!r} wrote quality outside [0, 1] for {run.instance} "
                f"({finite.min():.4g} .. {finite.max():.4g}). The curve fit's bounds assume "
                f"that range, so this solver's traces cannot be used by {AnytimeCurveTask.name!r}."
            )

    def stratification_labels(self, targets: pd.DataFrame) -> np.ndarray:
        """No strata: a plain random split.

        A regression target has no minority class whose share could drift between the
        splits, and the synthetic instances are independent of one another.
        """
        return np.zeros(len(targets), dtype=int)

    def search_space(self, trial: optuna.Trial, params: dict[str, Any]) -> dict[str, Any]:
        """One trial's parameters. Rounds come from early stopping."""
        return {
            **FIXED_PARAMETERS,
            "seed": int(params["seed"]),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 100, log=True),
        }

    def fit(
        self,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
        output_dir: Path,
    ) -> CurveModel:
        """Tune with a CV on standardized targets, then refit on everything given."""
        target_matrix = targets[list(PARAMETER_NAMES)].to_numpy(dtype=float)
        scaling = TargetScaling.from_training(target_matrix)
        matrix = xgb.DMatrix(features, label=scaling.standardize(target_matrix))

        splitter = KFold(n_splits=int(params["cv_folds"]), shuffle=True, random_state=int(params["seed"]))
        folds = list(splitter.split(np.zeros(len(features))))

        # Imported here: training-only, and the prediction service loads this module.
        from bench.core.tuning import tune_and_refit

        booster = tune_and_refit(
            matrix,
            folds,
            lambda trial: self.search_space(trial, params),
            FIXED_PARAMETERS,
            "rmse",
            params,
            output_dir,
        )
        return CurveModel(booster, scaling)

    def load_model(self, directory: Path) -> CurveModel:
        return CurveModel.load(directory)

    def evaluate(
        self,
        model: CurveModel,
        features: pd.DataFrame,
        targets: pd.DataFrame,
        params: dict[str, Any],
    ) -> dict[str, float]:
        return evaluate_curve_predictions(
            curve=power_law,
            parameter_names=PARAMETER_NAMES,
            true_parameters=targets[list(PARAMETER_NAMES)].to_numpy(dtype=float),
            predicted_parameters=model.predict(features).parameters,
            observed_steps=targets[OBSERVED_STEPS_COLUMN].to_numpy(dtype=float),
        )

    def reported_metrics(self) -> list[tuple[str, str]]:
        return [
            ("curve_mean_absolute_error", "curve MAE"),
            ("curve_mean_absolute_error_constant_baseline", "curve MAE, predicting the mean"),
            *((f"{name}_r_squared", f"{name} R²") for name in PARAMETER_NAMES),
            *((f"{name}_mean_absolute_error", f"{name} MAE") for name in PARAMETER_NAMES),
        ]

    def overfitting_check(self) -> list[str]:
        return [
            "curve_mean_absolute_error",
            "gap_amplitude_r_squared",
            "decay_exponent_r_squared",
        ]

    def commentary(self, test_metrics: dict[str, float]) -> list[str]:
        notes: list[str] = []

        model_error = float(test_metrics.get("curve_mean_absolute_error", np.nan))
        baseline_error = float(test_metrics.get("curve_mean_absolute_error_constant_baseline", np.nan))
        if np.isfinite(model_error) and np.isfinite(baseline_error) and model_error >= baseline_error:
            notes.append(
                f"  NOTE: the model's curve error ({model_error:.4f}) does not beat predicting\n"
                f"        the mean curve for every instance ({baseline_error:.4f}). It has not\n"
                f"        learned anything from the features that the average does not know."
            )

        ceiling_spread = float(test_metrics.get("quality_ceiling_standard_deviation", np.nan))
        if np.isfinite(ceiling_spread) and ceiling_spread < NEAR_CONSTANT_STANDARD_DEVIATION:
            notes.append(
                f"  NOTE: the fitted quality ceiling barely varies (std {ceiling_spread:.4f}), so\n"
                f"        its R² is not meaningful; the signal is in the other two parameters."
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
        from bench.evaluation.curve_plots import plot_example_curves, plot_parameter_scatter
        from bench.evaluation.plots import plot_metric_intervals

        output_dir.mkdir(parents=True, exist_ok=True)
        true_parameters = predictions[list(PARAMETER_NAMES)].to_numpy(dtype=float)
        predicted_parameters = predictions[[predicted_column(name) for name in PARAMETER_NAMES]].to_numpy(dtype=float)

        plot_parameter_scatter(
            PARAMETER_NAMES,
            true_parameters,
            predicted_parameters,
            output_dir / "parameters_test.png",
        )
        plot_example_curves(
            power_law,
            predictions["instance"].astype(str).tolist(),
            true_parameters,
            predicted_parameters,
            predictions[OBSERVED_STEPS_COLUMN].to_numpy(dtype=float),
            output_dir / "example_curves_test.png",
        )
        plot_metric_intervals(
            test_metrics=test_metrics,
            bootstrap=bootstrap,
            output_path=output_dir / "metric_intervals.png",
            shown=self.reported_metrics(),
        )

    def prediction_row(self, prediction: CurvePrediction, params: dict[str, Any]) -> dict[str, Any]:
        """The predicted parameters, the curve read off at a few steps, and when it saturates."""
        summary = prediction.summary()
        parameters = [summary[predicted_column(name)] for name in PARAMETER_NAMES]

        row: dict[str, Any] = dict(summary)
        for step in REPORTED_STEPS:
            row[f"quality_at_step_{step}"] = float(power_law(float(step), *parameters))
        row["steps_to_reach_share_of_ceiling"] = steps_to_reach_share_of_ceiling(
            *parameters, share=REPORTED_SHARE_OF_CEILING
        )
        row["share_of_ceiling"] = REPORTED_SHARE_OF_CEILING
        return row

    def render_prediction(self, row: dict[str, Any]) -> list[str]:
        ceiling, amplitude, exponent = (row[predicted_column(name)] for name in PARAMETER_NAMES)
        steps_needed = float(row["steps_to_reach_share_of_ceiling"])
        share_percent = round(100 * float(row["share_of_ceiling"]))
        if steps_needed <= EXTRAPOLATION_LIMIT_STEPS:
            saturation = f"{share_percent}% of the ceiling after ~{steps_needed:.0f} steps"
        else:
            saturation = (
                f"{share_percent}% of the ceiling not reached within "
                f"{EXTRAPOLATION_LIMIT_STEPS} steps; the ceiling is an extrapolation"
            )
        return [
            f"curve      : q(s) = {ceiling:.3f} - {amplitude:.3f} * s^(-{exponent:.3f})",
            "quality    : "
            + " | ".join(f"step {step}: {row[f'quality_at_step_{step}']:.3f}" for step in REPORTED_STEPS),
            f"saturation : {saturation}",
        ]
