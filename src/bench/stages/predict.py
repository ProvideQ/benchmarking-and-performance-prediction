"""Predict for one new instance with a trained model.

Takes a model directory, not a run or a config: the extractor and everything else come from
its `model.json`.
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
from pathlib import Path

import bench.plugins  # noqa: F401  -- fills the registries
from bench.core.features import spec_of
from bench.core.inference import DescriptionFailed, extract_raw_row, load_model_manifest, rebuild_extractor
from bench.core.layout import ModelLayout
from bench.core.registry import TASKS
from bench.features.encoding import align_to_model


def warn_on_host_mismatch(recorded: dict) -> None:
    """Say so when the model was trained on another machine type, but do not refuse: anything
    measured in time, a feature or a runtime label, is that machine's."""
    trained_on = recorded.get("host", {}).get("machine")
    current = platform.machine()
    if trained_on and trained_on != current:
        print(
            f"WARNING: this model was trained on {trained_on}, but you are on {current}.\n"
            f"         Features or labels measured in time are machine-dependent; a\n"
            f"         predicted runtime is one on {trained_on}.\n",
            file=sys.stderr,
        )


def describe_for_model(extractor, instance_path: Path, feature_names: list[str]):
    """One instance as the frame the model was fitted on. Raises DescriptionFailed."""
    return align_to_model(extract_raw_row(extractor, instance_path), spec_of(extractor), feature_names)


def write_prediction_csv(output_path: Path, row: dict[str, object]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True, type=Path, help="The instance to predict on.")
    parser.add_argument(
        "--model-dir", required=True, type=Path, help="A trained model: results/<RUN_ID>/models/<task>/<solver>."
    )
    parser.add_argument(
        "--timeout",
        required=True,
        type=float,
        help="Seconds before the feature extraction is abandoned.",
    )
    parser.add_argument("--output", type=Path, help="Optional: write the prediction as a one-row CSV here.")
    arguments = parser.parse_args()

    if not arguments.instance.is_file():
        sys.exit(f"ERROR: no such instance: {arguments.instance}")

    try:
        recorded = load_model_manifest(arguments.model_dir)
    except FileNotFoundError as error:
        sys.exit(f"ERROR: {error}")
    warn_on_host_mismatch(recorded)

    extractor_record = recorded["feature_extractor"]
    extractor = rebuild_extractor(recorded, arguments.timeout)
    extractor.precheck()

    task = TASKS.create(recorded["task"], {})
    params = recorded["task_params"]

    print(f"instance   : {arguments.instance.name}")
    print(f"model      : {arguments.model_dir}")
    print(f"task       : {recorded['task']} / {recorded['solver']}")
    if "solver_params" in recorded:
        print(f"labels     : {recorded['solver']} {recorded['solver_params']}")
    print(f"extractor  : {extractor_record['name']} {extractor_record['params']} (inherited from the training run)")

    try:
        aligned = describe_for_model(extractor, arguments.instance, recorded["feature_names"])
    except DescriptionFailed as error:
        sys.exit(f"ERROR: {error}")
    for concern in aligned.concerns:
        print(f"WARNING: {concern}", file=sys.stderr)

    model = task.load_model(ModelLayout(arguments.model_dir).artifacts_dir)
    prediction = model.predict(aligned.frame)

    row = task.prediction_row(prediction, params)

    print()
    for line in task.render_prediction(row):
        print(line)

    if arguments.output:
        write_prediction_csv(
            arguments.output,
            {
                "instance": arguments.instance.name,
                "model_dir": str(arguments.model_dir),
                "task": recorded["task"],
                "solver": recorded["solver"],
                **row,
            },
        )
        print(f"written    : {arguments.output}")


if __name__ == "__main__":
    main()
