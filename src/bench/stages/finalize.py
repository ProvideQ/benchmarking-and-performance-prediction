"""Close out a sharded stage: merge the parts, summarize, record the manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from bench.core.config import ExperimentConfig
from bench.core.dataset import INSTANCE_COLUMN
from bench.core.layout import RunLayout
from bench.core.manifest import solver_stage_key, update_manifest
from bench.core.sharding import shard_output_path
from bench.core.stage import plugin_record, stage_parser, start_stage


def merge_shard_files(
    shard_paths: list[Path],
    output_path: Path,
    allow_empty: bool,
) -> int:
    """Concatenate shard CSVs into one file. Returns the number of rows written."""
    frames = []
    header: list[str] | None = None

    for shard_path in sorted(shard_paths):
        # A shard whose instances all failed leaves a zero-byte file.
        if shard_path.stat().st_size == 0:
            continue
        frame = pd.read_csv(shard_path)
        if header is None:
            header = list(frame.columns)
        if not frame.empty:
            frames.append(frame)

    if frames:
        merged = pd.concat(frames, ignore_index=True)
        duplicated = merged[INSTANCE_COLUMN].duplicated() if INSTANCE_COLUMN in merged else pd.Series(dtype=bool)
        if duplicated.any():
            raise SystemExit(
                f"ERROR: {int(duplicated.sum())} instance(s) appear in more than one shard part, e.g. "
                f"{merged.loc[duplicated, INSTANCE_COLUMN].iloc[0]}. Parts left by an earlier attempt with "
                f"another shard count? Delete {output_path.parent}/*.part-* and re-run the stage."
            )
    elif allow_empty and header is not None:
        # Legitimately empty: a failures file with no failures is good.
        merged = pd.DataFrame(columns=header)
    else:
        raise SystemExit(
            f"ERROR: {len(shard_paths)} shard files matched but none contained any "
            "rows. The stage ran and produced nothing."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return len(merged)


def merge(final_path: Path, allow_empty: bool) -> int:
    """Concatenate a stage's shard parts into its final output, then remove them."""
    pattern = shard_output_path(final_path, 0).name.replace("part-0000", "part-*")
    parts = sorted(final_path.parent.glob(pattern))
    if not parts:
        raise SystemExit(
            f"ERROR: no shard parts matched {final_path.parent / pattern}. The stage produced no output at all."
        )
    rows = merge_shard_files(parts, final_path, allow_empty)
    for part in parts:
        part.unlink()
    return rows


def finalize_features(config: ExperimentConfig, layout: RunLayout) -> None:
    extractor = config.extractor
    features_path = layout.features(extractor.name)

    feature_rows = merge(features_path, allow_empty=False)
    failure_rows = merge(layout.feature_failures(extractor.name), allow_empty=True)

    features = pd.read_csv(features_path)

    sentinel_counts: dict[str, int] = {}
    if extractor.missing_sentinel is not None:
        for column in features.columns:
            if column == INSTANCE_COLUMN:
                continue
            numeric = pd.to_numeric(features[column], errors="coerce")
            count = int((numeric == extractor.missing_sentinel).sum())
            if count:
                sentinel_counts[column] = count

    summary = {
        "extractor": extractor.name,
        "instances": feature_rows,
        "failures": failure_rows,
        "columns": len(features.columns),
        "missing_sentinel": extractor.missing_sentinel,
        "sentinel_counts": sentinel_counts,
    }
    layout.features_summary(extractor.name).write_text(json.dumps(summary, indent=2) + "\n")

    update_manifest(
        layout.manifest,
        "features",
        {
            "plugin": plugin_record(extractor, extractor.parameters()),
            "instances": feature_rows,
            "failures": failure_rows,
            "num_shards": config.run.num_shards,
            "max_parallel": config.run.max_parallel,
        },
    )

    print(f"features : {feature_rows} instances, {len(features.columns)} columns")
    print(f"failures : {failure_rows} instances")
    if sentinel_counts:
        uniformly_missing = [name for name, count in sentinel_counts.items() if count == feature_rows]
        if uniformly_missing:
            print(
                f"  WARNING: {len(uniformly_missing)} column(s) are the sentinel for "
                f"every instance -- the extractor never computed them: "
                f"{', '.join(sorted(uniformly_missing))}"
            )


def finalize_solver(config: ExperimentConfig, layout: RunLayout, solver_name: str) -> None:
    solver = config.solvers[solver_name]

    row_count = merge(layout.runs(solver_name), allow_empty=False)
    runs = pd.read_csv(layout.runs(solver_name))

    update_manifest(
        layout.manifest,
        solver_stage_key(solver_name),
        {
            "plugin": plugin_record(solver, config.solver_params[solver_name]),
            "time_budget_sec": config.time_budget_sec(solver_name),
            "threads_per_solve": config.threads(solver_name),
            "produces": solver.produces.value,
            "num_shards": config.run.num_shards,
            "max_parallel": config.run.max_parallel,
            "instances": row_count,
        },
    )

    print(f"{solver_name}: {row_count} runs")
    counts = runs["status"].value_counts().to_dict()
    for status, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {status:20s} {count:5d}")
    censored = int(runs["censored"].sum())
    print(f"  {'-> censored':20s} {censored:5d} of {row_count} ({censored / max(row_count, 1):.0%})")


def main() -> None:
    parser = stage_parser(__doc__)
    parser.add_argument("--stage", required=True, choices=["features", "solver"])
    parser.add_argument("--solver", help="Required when --stage solver.")
    stage = start_stage(parser)
    if stage.arguments.stage == "features":
        finalize_features(stage.config, stage.layout)
    elif stage.arguments.solver is None:
        parser.error("--solver is required when --stage solver")
    else:
        finalize_solver(stage.config, stage.layout, stage.arguments.solver)


if __name__ == "__main__":
    main()
