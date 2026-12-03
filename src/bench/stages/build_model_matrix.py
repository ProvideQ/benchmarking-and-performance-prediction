"""Join the features to the task's targets: which instances and columns the model is trained on.

Everything left out is named, with the reason, in exclusions.csv.
"""

from __future__ import annotations

import pandas as pd

from bench.core.dataset import INSTANCE_COLUMN
from bench.core.features import ExtractorSpec, spec_of
from bench.core.manifest import update_manifest
from bench.core.solvers import SolverStatus
from bench.core.stage import stage_parser, start_stage
from bench.features.encoding import count_unrepresentable, encode_raw_features, is_feature_column

# Every kind of exclusion: why it happens, and how the printed summary names a count of it.
EXCLUSION_KINDS: dict[str, tuple[str, str]] = {
    "dropped_error_row": (
        "the solver run errored, so it describes the harness, not the instance",
        "rows whose solver run errored",
    ),
    "no_target": (
        "the task derived no target from this run; targets.csv says why",
        "runs the task derived no target from",
    ),
    "features_without_run": ("has features but was never given a solver run", "instances with no run"),
    "runs_without_features": ("was solved but the extractor could not describe it", "instances with no features"),
    "dropped_column_all_missing": ("entirely missing: the extractor never computed it", "never-computed columns"),
    "dropped_column_constant": ("computed, but does not vary across these instances", "constant columns"),
}
EXCLUSION_COLUMNS = ["kind", "name", "reason"]


def build_model_matrix(
    features: pd.DataFrame,
    runs: pd.DataFrame,
    targets: pd.DataFrame,
    target_columns: list[str],
    spec: ExtractorSpec,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """The model matrix (instances with features, a usable run and a target), what was
    excluded and why, and warnings."""
    exclusions: list[tuple[str, str]] = []
    warnings: list[str] = []

    errored = runs["status"] == SolverStatus.ERROR.value
    exclusions += [("dropped_error_row", name) for name in sorted(runs.loc[errored, INSTANCE_COLUMN])]
    featured = set(features[INSTANCE_COLUMN])
    observed = set(runs.loc[~errored, INSTANCE_COLUMN])
    exclusions += [("features_without_run", name) for name in sorted(featured - set(runs[INSTANCE_COLUMN]))]
    exclusions += [("runs_without_features", name) for name in sorted(observed - featured)]

    # Only the target columns are joined: anything else the task returned is a diagnostic,
    # and a diagnostic joined here would be trained on as a feature.
    observed_targets = targets[targets[INSTANCE_COLUMN].isin(observed)]
    target_missing = observed_targets[target_columns].isna().any(axis=1)
    no_target = set(observed_targets.loc[target_missing, INSTANCE_COLUMN]) | (observed - set(targets[INSTANCE_COLUMN]))
    exclusions += [("no_target", name) for name in sorted(no_target)]
    usable_targets = observed_targets.loc[~target_missing, [INSTANCE_COLUMN, *target_columns]]

    unrepresentable = count_unrepresentable(features)
    if unrepresentable:
        affected = ", ".join(f"{name} ({count})" for name, count in sorted(unrepresentable.items()))
        warnings.append(
            f"{sum(unrepresentable.values())} value(s) in {len(unrepresentable)} column(s) were outside "
            f"what the model can represent and are treated as missing, like the sentinel: {affected}"
        )
    combined = encode_raw_features(features, spec).merge(usable_targets, on=INSTANCE_COLUMN, how="inner")
    if combined.empty:
        raise ValueError(
            "No instance has features, a usable solver run and a target. The stages disagree "
            "about which instances they ran on, or every run failed."
        )

    feature_names = [column for column in combined.columns if is_feature_column(column, frozenset(target_columns))]
    varying = [name for name in feature_names if combined[name].nunique(dropna=True) > 1]
    # Both are dropped, but they are different findings: entirely missing means never computed.
    dropped = set(feature_names) - set(varying)
    all_missing = sorted(name for name in dropped if combined[name].isna().all())
    exclusions += [("dropped_column_all_missing", name) for name in all_missing]
    exclusions += [("dropped_column_constant", name) for name in sorted(dropped - set(all_missing))]

    model_matrix = combined[[INSTANCE_COLUMN, *varying, *target_columns]].copy()
    table = pd.DataFrame(
        [(kind, name, EXCLUSION_KINDS[kind][0]) for kind, name in exclusions], columns=EXCLUSION_COLUMNS
    )
    return model_matrix, table, warnings


def print_report(
    features: pd.DataFrame, runs: pd.DataFrame, exclusions: pd.DataFrame, feature_count: int, warnings: list[str]
) -> None:
    print(f"features : {len(features)} instances")
    print(f"runs     : {len(runs)} instances")
    for kind, (_, label) in EXCLUSION_KINDS.items():
        names = exclusions.loc[exclusions["kind"] == kind, "name"].tolist()
        if names:
            listed = f": {names}" if kind.startswith("dropped_column") else ""
            print(f"  dropped {len(names)} {label}{listed}")
    print(f"\nmodel matrix: {feature_count} features")
    for warning in warnings:
        print(f"  WARNING: {warning}")


def main() -> None:
    stage = start_stage(stage_parser(__doc__, solver=True, task=True))
    config, layout, arguments = stage.config, stage.layout, stage.arguments
    task = config.tasks[arguments.task]
    model = layout.model(arguments.task, arguments.solver)

    features = pd.read_csv(layout.features(config.extractor.name))
    runs = pd.read_csv(layout.runs(arguments.solver))
    targets = task.build_targets(runs, arguments.run_dir, config.task_params[arguments.task])
    # In full, diagnostics included.
    model.targets.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(model.targets, index=False)

    target_columns = task.target_columns()
    model_matrix, exclusions, warnings = build_model_matrix(
        features, runs, targets, target_columns, spec_of(config.extractor)
    )
    model_matrix.to_csv(model.model_matrix, index=False)
    exclusions.to_csv(model.exclusions, index=False)
    feature_count = model_matrix.shape[1] - 1 - len(target_columns)
    print_report(features, runs, exclusions, feature_count, warnings)

    update_manifest(
        layout.manifest,
        f"model_matrix_{arguments.task}_{arguments.solver}",
        {
            "task": arguments.task,
            "solver": arguments.solver,
            "extractor": config.extractor.name,
            "instances": len(model_matrix),
            "features": feature_count,
        },
    )


if __name__ == "__main__":
    main()
