"""Package a trained model as a versioned bundle the prediction service can serve.

A model directory already holds what predicting needs (`model/`). The bundle adds what it is
for outside this repository:

* `bundle`    a stable id and a semantic version, so a service can pin it, and the files
              the extractor needs (`assets/`).
* `provideq`  the ProvideQ problem type and solver it predicts, the solver code its labels
              came from, the curve's x-axis and quality, and each feature's range over the
              training split, so a service can flag instances outside it.
* `checksums.sha256` over every file, so an altered bundle is refused.

Beside the bundle goes the training run it came from, `<id>-<version>-training.tar.gz` with a
`.sha256` file, recorded under `bundle.training_archive`: the resolved config, the run
manifest, the instance list, the features, the solver's records and traces (not its logs),
and the model directory with its split, metrics and Optuna trials. Its top directory is the
run id, so unpacked into `results/` it is a run again: published models stay reproducible.

The binding is read from the run's resolved config, keyed by this repository's solver name:

    [provideq.provideq_qrisp_qubo]
    problem_type = "QUBO"
    solver_id = "QrispQuboSolver"
    input_formats = ["lp"]
    x_axis_unit = "circuit_evaluations"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

import bench.plugins  # noqa: F401  -- fills the registries
from bench.core.bundle import BUNDLE_FORMAT_VERSION, copy_extractor_assets, write_checksums
from bench.core.dataset import INSTANCE_COLUMN
from bench.core.inference import load_model_manifest, rebuild_extractor
from bench.core.layout import ModelLayout, RunLayout
from bench.core.manifest import repository_commit, solver_stage_key
from bench.core.registry import SOLVERS
from bench.core.tasks import OBSERVED_STEPS_COLUMN

SEMANTIC_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
BUNDLE_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
BINDING_KEYS = ("problem_type", "solver_id", "input_formats", "x_axis_unit")
NO_QUALITY_DESCRIPTION = {"normalization": None, "description": ""}


def training_domain(model: ModelLayout, train_instances: set[str], feature_names: list[str]) -> dict[str, list[float]]:
    """Each feature's [min, max] over the instances the booster was fitted on."""
    matrix = pd.read_csv(model.model_matrix)
    train = matrix[matrix[INSTANCE_COLUMN].isin(train_instances)]
    domain = {}
    for name in feature_names:
        if name in train.columns:
            values = pd.to_numeric(train[name], errors="coerce").dropna()
            if not values.empty:
                domain[name] = [float(values.min()), float(values.max())]
    return domain


def test_metrics(model: ModelLayout) -> dict[str, dict[str, float]]:
    if not model.test_metrics.is_file():
        return {}
    return {
        f"{row.metric}/{row.split}": {
            "value": float(row.value),
            "interval_low": float(row.interval_low),
            "interval_high": float(row.interval_high),
        }
        for row in pd.read_csv(model.test_metrics).itertuples(index=False)
    }


def maximum_trained_step(model: ModelLayout, train_instances: set[str]) -> float | None:
    """The longest trace among the training instances, for tasks over traces."""
    if not model.targets.is_file():
        return None
    targets = pd.read_csv(model.targets)
    if OBSERVED_STEPS_COLUMN not in targets.columns:
        return None
    steps = targets.loc[targets[INSTANCE_COLUMN].isin(train_instances), OBSERVED_STEPS_COLUMN].dropna()
    return float(steps.max()) if not steps.empty else None


def provideq_binding(run: RunLayout, solver: str) -> dict[str, Any]:
    binding = tomllib.loads(run.config.read_text()).get("provideq", {}).get(solver)
    if binding is None:
        raise SystemExit(
            f"ERROR: the run's config has no [provideq.{solver}] table saying which ProvideQ solver "
            f"this model predicts. Add it to the experiment and re-run, or to {run.config}."
        )
    missing = [key for key in BINDING_KEYS if key not in binding]
    if missing:
        raise SystemExit(f"ERROR: [provideq.{solver}] has no {missing}")
    return binding


def write_training_archive(run: RunLayout, model: ModelLayout, solver: str, archive_path: Path) -> dict[str, str]:
    """Archive what produced the model, plus a sha256sum-style hash file beside it."""
    solver_logs = run.solver_logs_dir(solver).resolve()

    def without_solver_logs(member: tarfile.TarInfo) -> tarfile.TarInfo | None:
        source = run.run_dir.resolve() / Path(member.name).relative_to(run.run_id)
        return None if source == solver_logs or solver_logs in source.parents else member

    members = [run.config, run.manifest, run.instances, run.run_dir / "features", run.runs_dir(solver), model.model_dir]
    with tarfile.open(archive_path, "w:gz") as archive:
        for member in members:
            if member.exists():
                arcname = Path(run.run_id) / member.resolve().relative_to(run.run_dir.resolve())
                archive.add(member, arcname=arcname.as_posix(), filter=without_solver_logs)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    archive_path.with_name(archive_path.name + ".sha256").write_text(f"{digest}  {archive_path.name}\n")
    return {"file": archive_path.name, "sha256": digest, "run_id": run.run_id}


def export_bundle(model_dir: Path, bundle_id: str, version: str, output_dir: Path) -> Path:
    """Write `<output_dir>/<bundle_id>-<version>/` and its `.tar.gz`; return the directory."""
    if not BUNDLE_ID.match(bundle_id):
        raise SystemExit(f"ERROR: bundle id {bundle_id!r} must be lowercase letters, digits, '-'")
    if not SEMANTIC_VERSION.match(version):
        raise SystemExit(f"ERROR: version {version!r} is not MAJOR.MINOR.PATCH")
    model = ModelLayout(model_dir)
    run = RunLayout(model.run_dir)
    try:
        manifest = load_model_manifest(model_dir)
    except FileNotFoundError as error:
        raise SystemExit(f"ERROR: {error}") from error
    solver = manifest["solver"]
    binding = provideq_binding(run, solver)
    run_manifest = json.loads(run.manifest.read_text())
    solver_code = run_manifest.get("stages", {}).get(solver_stage_key(solver), {}).get("plugin", {}).get("version", {})
    splits = pd.read_csv(model.predictions, usecols=[INSTANCE_COLUMN, "split"])
    train_instances = set(splits.loc[splits["split"] == "train", INSTANCE_COLUMN])
    if not train_instances:
        raise SystemExit(f"ERROR: no training instances found for {model_dir}")

    bundle_dir = output_dir / f"{bundle_id}-{version}"
    if bundle_dir.exists():
        raise SystemExit(f"ERROR: {bundle_dir} exists; a published version is immutable")
    training_archive_path = output_dir / f"{bundle_dir.name}-training.tar.gz"
    if training_archive_path.exists():
        raise SystemExit(f"ERROR: {training_archive_path} exists; a published version is immutable")
    shutil.copytree(model.artifacts_dir, bundle_dir)

    manifest["bundle"] = {
        "format": BUNDLE_FORMAT_VERSION,
        "id": bundle_id,
        "version": version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "source_commit": repository_commit(),
        "assets": copy_extractor_assets(rebuild_extractor(manifest), bundle_dir),
        "training_archive": write_training_archive(run, model, solver, training_archive_path),
    }
    manifest["provideq"] = {
        "problem_type": binding["problem_type"],
        "solver_id": binding["solver_id"],
        "solver_code": solver_code,
        "input_formats": list(binding["input_formats"]),
        "x_axis": {"unit": binding["x_axis_unit"], "max_trained": maximum_trained_step(model, train_instances)},
        "quality": dict(getattr(SOLVERS.plugin_class(solver), "quality", NO_QUALITY_DESCRIPTION)),
        "training_domain": training_domain(model, train_instances, manifest["feature_names"]),
        "training_instances": len(train_instances),
        "metrics": test_metrics(model),
    }
    (bundle_dir / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_checksums(bundle_dir)

    with tarfile.open(output_dir / f"{bundle_dir.name}.tar.gz", "w:gz") as archive:
        archive.add(bundle_dir, arcname=bundle_dir.name)
    return bundle_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model-dir", required=True, type=Path, help="A trained model: results/<RUN_ID>/models/<task>/<solver>."
    )
    parser.add_argument("--bundle-id", required=True, help="Stable name, e.g. qrisp-qubo-curve.")
    parser.add_argument("--version", required=True, help="Semantic version, e.g. 1.0.0.")
    parser.add_argument("--output-dir", required=True, type=Path)
    arguments = parser.parse_args()

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = export_bundle(
        arguments.model_dir.resolve(), arguments.bundle_id, arguments.version, arguments.output_dir
    )
    print(f"bundle     : {bundle_dir}")
    print(f"archive    : {bundle_dir}.tar.gz")
    print(f"training   : {bundle_dir}-training.tar.gz (+ .sha256)")


if __name__ == "__main__":
    main()
