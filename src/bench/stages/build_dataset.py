"""Record which instances this experiment is about: the work list every later stage reads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from bench.core.dataset import INSTANCE_COLUMN
from bench.core.manifest import update_manifest
from bench.core.stage import plugin_record, stage_parser, start_stage


def config_source(path: Path) -> str:
    """The config's path relative to the working directory, or only its name: run records, and the
    training archives published with bundles, must not carry where this host keeps its files."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def main() -> None:
    stage = start_stage(stage_parser(__doc__))
    config, layout = stage.config, stage.layout

    instances = config.dataset.instances(**config.dataset_selection)

    if INSTANCE_COLUMN not in instances.columns:
        sys.exit(
            f"ERROR: dataset '{config.dataset.name}' produced no '{INSTANCE_COLUMN}' "
            f"column. It is the one column the pipeline requires."
        )
    if instances.empty:
        sys.exit("ERROR: instance selection is empty; nothing downstream could run.")

    layout.dataset_dir.mkdir(parents=True, exist_ok=True)
    instances.to_csv(layout.instances, index=False)

    layout.config.write_text(config.resolved_toml)

    summary = {
        "instances": len(instances),
        "columns": list(instances.columns),
    }
    layout.dataset_summary.write_text(json.dumps(summary, indent=2) + "\n")

    update_manifest(
        layout.manifest,
        "dataset",
        {
            "experiment": config.name,
            "problem_type": config.problem_type,
            "config_source": config_source(config.source_path),
            "plugin": plugin_record(config.dataset, config.dataset_selection),
            "instances": len(instances),
        },
    )

    print(f"Wrote {len(instances)} instances to {layout.instances}")


if __name__ == "__main__":
    main()
