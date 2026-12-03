"""Fit one task's model for one solver, and score it on a stratified held-out split."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from bench.core import tracking
from bench.core.config import ExperimentConfig
from bench.core.dataset import INSTANCE_COLUMN
from bench.core.layout import RunLayout
from bench.core.manifest import describe_code, model_stage_key, read_parameter, update_manifest
from bench.core.stage import plugin_record, stage_parser, start_stage
from bench.core.tasks import FittedModel, PredictionTask
from bench.evaluation.slices import slice_labels, slice_metrics

logger = logging.getLogger("train")


def split_train_test(stratify_on: np.ndarray, test_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a test set.

    Stratifies on labels the task supplies.
    For `runtime_aft` those are the censoring indicator.
    """
    indices = np.arange(len(stratify_on))
    return train_test_split(
        indices,
        test_size=test_fraction,
        random_state=seed,
        stratify=stratify_on,
    )


def bootstrap_metrics(
    task: PredictionTask,
    model: FittedModel,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    params: dict[str, Any],
    samples: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, dict[str, float]]:
    """A percentile interval for every metric, by resampling the test set.

    Resamples rows and re-scores through `task.evaluate`.
    """
    rng = np.random.default_rng(seed)
    count = len(features)

    # Seeded from the full sample so every metric has an entry even if no resample
    # could define it.
    collected: dict[str, list[float]] = {name: [] for name in task.evaluate(model, features, targets, params)}

    for _ in range(samples):
        resample = rng.integers(0, count, size=count)
        metrics = task.evaluate(model, features.iloc[resample], targets.iloc[resample], params)
        for name, value in metrics.items():
            if np.isfinite(value):
                collected.setdefault(name, []).append(float(value))

    tail = (1.0 - confidence) / 2.0
    summary: dict[str, dict[str, float]] = {}
    for name, values in collected.items():
        if not values:
            summary[name] = {
                "mean": float("nan"),
                "low": float("nan"),
                "high": float("nan"),
                "defined_samples": 0,
            }
            continue
        array = np.asarray(values, dtype=float)
        summary[name] = {
            "mean": float(array.mean()),
            "low": float(np.quantile(array, tail)),
            "high": float(np.quantile(array, 1.0 - tail)),
            "defined_samples": int(array.size),
        }
    return summary


def metric_rows(
    test_metrics: dict[str, float], interval: dict[str, dict[str, float]], train_metrics: dict[str, float]
) -> pd.DataFrame:
    """test_metrics.csv: the held-out metrics with their bootstrap interval, and the in-sample ones."""
    rows = [
        {
            "metric": name,
            "split": "test",
            "value": value,
            "interval_low": interval[name]["low"],
            "interval_high": interval[name]["high"],
            "bootstrap_samples": interval[name]["defined_samples"],
        }
        for name, value in test_metrics.items()
    ]
    rows += [
        {
            "metric": name,
            "split": "train_in_sample",
            "value": value,
            "interval_low": np.nan,
            "interval_high": np.nan,
            "bootstrap_samples": 0,
        }
        for name, value in train_metrics.items()
    ]
    return pd.DataFrame(rows)


def split_shares(stratify_on: np.ndarray, train_index: np.ndarray, test_index: np.ndarray) -> pd.DataFrame:
    """dataset_split.csv: the stratum's share on each side, to check the split kept it."""
    return pd.DataFrame(
        [
            {"split": split, "instances": len(index), "stratum_share": float(np.mean(stratify_on[index]))}
            for split, index in (("train", train_index), ("test", test_index))
        ]
    )


def model_manifest(
    config: ExperimentConfig,
    task: str,
    solver: str,
    params: dict[str, Any],
    feature_names: list[str],
    artifacts: list[str],
    layout: RunLayout,
) -> dict[str, Any]:
    """model.json: what makes a trained model self-describing."""
    extractor = config.extractor
    return {
        "task": task,
        "solver": solver,
        # How the labels were produced. A prediction means nothing without them.
        "solver_params": config.solver_params[solver],
        "problem_type": config.problem_type,
        "feature_extractor": plugin_record(extractor, extractor.parameters()),
        "feature_names": feature_names,
        "task_params": params,
        "artifacts": artifacts,
        "trained_from_run": layout.run_id,
        "host": read_parameter(layout.manifest, "host"),
    }


def main() -> None:
    stage = start_stage(stage_parser(__doc__, solver=True, task=True))
    config, layout, arguments = stage.config, stage.layout, stage.arguments
    task = config.tasks[arguments.task]
    params = {**config.task_params[arguments.task], "time_budget_sec": stage.recorded_time_budget()}
    model_layout = layout.model(arguments.task, arguments.solver)
    for directory in (
        model_layout.artifacts_dir,
        model_layout.test_metrics.parent,
        model_layout.predictions.parent,
        model_layout.train_log.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(model_layout.train_log), logging.StreamHandler()],
    )

    table = pd.read_csv(model_layout.model_matrix)
    target_columns = task.target_columns()
    targets = table[target_columns]
    features = table.drop(columns=[INSTANCE_COLUMN, *target_columns])
    logger.info(
        "%d instances, %d features, task '%s', solver '%s'",
        len(table),
        features.shape[1],
        arguments.task,
        arguments.solver,
    )

    stratify_on = task.stratification_labels(targets)
    train_index, test_index = split_train_test(stratify_on, float(params["test_fraction"]), int(params["seed"]))
    logger.info("split: %d train | %d test", len(train_index), len(test_index))
    train_features, test_features = features.iloc[train_index], features.iloc[test_index]
    train_targets, test_targets = targets.iloc[train_index], targets.iloc[test_index]

    model = task.fit(train_features, train_targets, params, model_layout.model_dir)
    test_metrics = task.evaluate(model, test_features, test_targets, params)
    interval = bootstrap_metrics(
        task,
        model,
        test_features,
        test_targets,
        params,
        samples=int(params["bootstrap_samples"]),
        seed=int(params["seed"]),
    )
    # In-sample, and not a result: only the gap to the test column means something.
    train_metrics = task.evaluate(model, train_features, train_targets, params)
    metric_rows(test_metrics, interval, train_metrics).to_csv(model_layout.test_metrics, index=False)
    split_shares(stratify_on, train_index, test_index).to_csv(model_layout.dataset_split, index=False)
    labels = slice_labels(config.dataset, layout.instances, table[INSTANCE_COLUMN].iloc[test_index])
    slices = slice_metrics(task, model, test_features, test_targets, params, labels)
    slices.to_csv(model_layout.slice_metrics, index=False)

    predictions = pd.DataFrame({INSTANCE_COLUMN: table[INSTANCE_COLUMN], "split": ""})
    predictions.loc[train_index, "split"] = "train"
    predictions.loc[test_index, "split"] = "test"
    for column, values in model.predict(features).columns(params).items():
        predictions[column] = values
    for column in target_columns:
        predictions[column] = targets[column].to_numpy()
    predictions.to_csv(model_layout.predictions, index=False)

    artifacts = model.save(model_layout.artifacts_dir)
    feature_names = list(features.columns)
    model_layout.feature_names.write_text(json.dumps(feature_names, indent=2) + "\n")
    manifest = model_manifest(config, arguments.task, arguments.solver, params, feature_names, artifacts, layout)
    model_layout.manifest.write_text(json.dumps(manifest, indent=2) + "\n")

    update_manifest(
        layout.manifest,
        model_stage_key(arguments.task, arguments.solver),
        {
            "task": arguments.task,
            "solver": arguments.solver,
            "params": config.task_params[arguments.task],
            "time_budget_sec": params["time_budget_sec"],
            "train_instances": len(train_index),
            "test_instances": len(test_index),
        },
    )

    tracking.log_training(
        experiment=config.name,
        run_id=layout.run_id,
        task=arguments.task,
        solver=arguments.solver,
        params=params,
        plugins={
            "dataset": {"name": config.dataset.name, **config.dataset_selection},
            "features": {"name": config.extractor.name, **config.extractor.parameters()},
            "solver": {"name": arguments.solver, **config.solver_params[arguments.solver]},
        },
        metric_table=pd.read_csv(model_layout.test_metrics),
        slice_table=slices,
        provenance=describe_code(),
        artifacts=[
            model_layout.manifest,
            model_layout.test_metrics,
            model_layout.dataset_split,
            model_layout.slice_metrics,
            model_layout.optuna_dir / "best_params.json",
            model_layout.train_log,
        ],
        optuna_dir=model_layout.optuna_dir,
    )

    logger.info("\nheld-out test set (%d instances), bootstrap 95%% interval:", len(test_index))
    for name, value in test_metrics.items():
        logger.info("  %-42s %.4f  [%.4f, %.4f]", name, value, interval[name]["low"], interval[name]["high"])


if __name__ == "__main__":
    main()
