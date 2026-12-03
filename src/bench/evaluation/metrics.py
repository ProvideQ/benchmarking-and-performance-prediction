"""How a runtime model is scored.

A censored instance has no runtime, only a lower bound, so an error on the label
cannot score everything. The metrics:

* every instance, by ordering only: the concordance index.
* solved instances, where a runtime exists and an error can be measured:
  Spearman, log10-RMSE.
* the censored instances

`share_of_censored_predicted_below_bound` covers that last case. A censored
instance takes at least its bound, so a shorter prediction contradicts the data.

A model that ranks perfectly but predicts every runtime three times too short
scores 1.0 on the first and near 0 on the second.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def concordance(
    true_durations: np.ndarray,
    predicted_durations: np.ndarray,
    event_observed: np.ndarray,
) -> float:
    """Concordance index over all instances, censored included; NaN when no pair is comparable.

    lifelines: bigger means longer. An AFT model predicts the duration, so predictions go in unchanged.
    """
    # Imported here: training-only, and the prediction service loads the task modules.
    from lifelines.utils import concordance_index

    try:
        return float(concordance_index(true_durations, predicted_durations, event_observed=event_observed))
    except ZeroDivisionError:
        # lifelines' "No admissable pairs": e.g. every instance censored.
        return float("nan")


def solved_only_metrics(
    true_durations: np.ndarray,
    predicted_durations: np.ndarray,
    event_observed: np.ndarray,
    runtime_floor_sec: float,
) -> dict[str, float]:
    """Errors on the instances whose runtime is actually known."""
    solved = event_observed.astype(bool)
    if solved.sum() < 2:
        return {
            "concordance_solved": float("nan"),
            "spearman_solved": float("nan"),
            "rmse_log10_solved": float("nan"),
        }

    true_solved = true_durations[solved]
    predicted_solved = predicted_durations[solved]

    # Runtimes span orders of magnitude, so the error is relative: 10x out on a
    # 1s instance is the same miss as 10x out on a 100s one.
    log_true = np.log10(np.clip(true_solved, runtime_floor_sec, None))
    log_predicted = np.log10(np.clip(predicted_solved, runtime_floor_sec, None))

    correlation, _ = spearmanr(true_solved, predicted_solved)

    return {
        "concordance_solved": float(concordance(true_solved, predicted_solved, np.ones(solved.sum()))),
        "spearman_solved": float(correlation),
        "rmse_log10_solved": float(np.sqrt(np.mean((log_predicted - log_true) ** 2))),
    }


def censoring_metrics(
    predicted_durations: np.ndarray,
    lower_bounds: np.ndarray,
    event_observed: np.ndarray,
    time_budget_sec: float,
) -> dict[str, float]:
    censored = ~event_observed.astype(bool)

    if censored.sum() == 0:
        share_below = float("nan")
    else:
        # A censored instance takes at least its lower bound, so a shorter
        # prediction contradicts the data.
        share_below = float((predicted_durations[censored] < lower_bounds[censored]).mean())

    # Does the model rank the censored instances above the rest? Reads only the order, so it
    # separates what the model knows from whether it is calibrated.
    if censored.all() or not censored.any():
        ranking_auc = float("nan")
    else:
        ranking_auc = float(roc_auc_score(censored, predicted_durations))

    predicted_timeout = predicted_durations >= time_budget_sec
    actual_timeout = censored

    true_positive = float(np.sum(predicted_timeout & actual_timeout))
    false_positive = float(np.sum(predicted_timeout & ~actual_timeout))
    false_negative = float(np.sum(~predicted_timeout & actual_timeout))

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else float("nan")
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else float("nan")

    return {
        "share_of_censored_predicted_below_bound": share_below,
        "timeout_ranking_auc": ranking_auc,
        "timeout_precision": precision,
        "timeout_recall": recall,
    }


def evaluate_predictions(
    predicted_durations: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    time_budget_sec: float,
    runtime_floor_sec: float,
) -> dict[str, float]:
    """Score predictions against their censoring interval.

    Takes the AFT bounds. An instance is an observed event when its interval is a
    point, meaning when the upper bound is finite.
    """
    event_observed = np.isfinite(upper_bounds)

    metrics = {
        "concordance_all": concordance(lower_bounds, predicted_durations, event_observed),
    }
    metrics.update(solved_only_metrics(lower_bounds, predicted_durations, event_observed, runtime_floor_sec))
    metrics.update(censoring_metrics(predicted_durations, lower_bounds, event_observed, time_budget_sec))
    metrics["censored_fraction"] = float((~event_observed).mean())
    return metrics
