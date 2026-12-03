"""Hyperparameter search for an XGBoost booster, shared by the tasks that train one."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from bench.core.layout import ModelLayout

logger = logging.getLogger("tuning")

Folds = list[tuple[np.ndarray, np.ndarray]]


def tune_and_refit(
    matrix: xgb.DMatrix,
    folds: Folds,
    search_space: Callable[[optuna.Trial], dict[str, Any]],
    fixed_parameters: dict[str, Any],
    metric: str,
    params: dict[str, Any],
    output_dir: Path,
) -> xgb.Booster:
    """Search by an `xgb.cv` over `folds`, then refit on all of `matrix`.

    The refit's round count comes from the best trial's CV, so the hyperparameters and the
    rounds come from one criterion. `params` needs seed, max_boost_rounds,
    early_stopping_rounds and optuna_trials. Writes optuna/trials.csv and best_params.json.
    """
    seed = int(params["seed"])
    max_boost_rounds = int(params["max_boost_rounds"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        cv_results = xgb.cv(
            params=search_space(trial),
            dtrain=matrix,
            num_boost_round=max_boost_rounds,
            folds=folds,
            early_stopping_rounds=int(params["early_stopping_rounds"]),
            metrics=metric,
            seed=seed,
        )
        scores = cv_results[f"test-{metric}-mean"]
        best_score = float(scores.min())
        if not np.isfinite(best_score):
            raise optuna.TrialPruned(f"{metric} is not finite")
        trial.set_user_attr("best_iteration", int(scores.idxmin()))
        return best_score

    # No pruner: a pruner needs intermediate values, and the objective reports one at the end.
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(
        objective,
        n_trials=int(params["optuna_trials"]),
        show_progress_bar=False,
        catch=(xgb.core.XGBoostError,),
    )

    trial_states = pd.Series([trial.state.name for trial in study.trials]).value_counts().to_dict()
    if not any(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials):
        raise RuntimeError(
            f"No trial completed ({trial_states}): every draw failed to fit or scored a "
            f"non-finite {metric}. See optuna/trials.csv."
        )

    best_parameters = {**fixed_parameters, "seed": seed, **study.best_params}
    cv_best_iteration = int(study.best_trial.user_attrs["best_iteration"])
    logger.info("trials: %s", trial_states)
    logger.info("best: %s %.4f at CV round %d | %s", metric, study.best_value, cv_best_iteration, study.best_params)
    if cv_best_iteration + 1 >= max_boost_rounds:
        logger.warning(
            "The best trial used all %d rounds it was allowed: early stopping never fired, "
            "so the round count is a ceiling, not a choice.",
            max_boost_rounds,
        )

    # Each CV model saw (k-1)/k of the data and the refit sees all of it, so it takes
    # proportionally more rounds to overfit.
    rounds = max(1, round((cv_best_iteration + 1) * len(folds) / (len(folds) - 1)))
    booster = xgb.train(params=best_parameters, dtrain=matrix, num_boost_round=rounds, verbose_eval=False)
    logger.info("refit on all %d training instances for %d rounds", matrix.num_row(), rounds)

    optuna_dir = ModelLayout(output_dir).optuna_dir
    optuna_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(optuna_dir / "trials.csv", index=False)
    summary = {
        "parameters": best_parameters,
        "cv_best_iteration": cv_best_iteration,
        "refit_rounds": rounds,
        "metric": metric,
        "cv_score": float(study.best_value),
        "trial_states": trial_states,
    }
    (optuna_dir / "best_params.json").write_text(json.dumps(summary, indent=2) + "\n")
    return booster
