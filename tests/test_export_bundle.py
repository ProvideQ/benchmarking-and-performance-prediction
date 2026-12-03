"""export-bundle: a trained model becomes a versioned, checksummed bundle bound to a ProvideQ solver."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from bench.core.bundle import CHECKSUMS_FILE
from bench.stages.export_bundle import export_bundle


def test_the_bundle_declares_its_provideq_binding(toy_curve_bundle: Path):
    manifest = json.loads((toy_curve_bundle / "model.json").read_text())

    assert manifest["bundle"]["id"] == "toy-curve"
    assert manifest["bundle"]["version"] == "1.0.0"
    binding = manifest["provideq"]
    assert binding["problem_type"] == "TOY"
    assert binding["solver_id"] == "ToyAnytimeSolver"
    assert binding["x_axis"]["unit"] == "steps"
    assert binding["x_axis"]["max_trained"] > 0
    assert binding["training_instances"] > 0
    assert binding["metrics"], "the held-out scores travel with the model"


def test_the_training_domain_covers_only_the_training_split(toy_curve_bundle: Path):
    manifest = json.loads((toy_curve_bundle / "model.json").read_text())
    domain = manifest["provideq"]["training_domain"]

    assert set(domain) <= set(manifest["feature_names"])
    for low, high in domain.values():
        assert low <= high


def test_every_file_is_checksummed_and_the_archive_matches(toy_curve_bundle: Path):
    listed = {}
    for line in (toy_curve_bundle / CHECKSUMS_FILE).read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest

    files = {
        path.relative_to(toy_curve_bundle).as_posix()
        for path in toy_curve_bundle.rglob("*")
        if path.is_file() and path.name != CHECKSUMS_FILE
    }
    assert set(listed) == files
    for name, digest in listed.items():
        assert hashlib.sha256((toy_curve_bundle / name).read_bytes()).hexdigest() == digest

    with tarfile.open(f"{toy_curve_bundle}.tar.gz") as archive:
        assert f"{toy_curve_bundle.name}/model.json" in archive.getnames()


def test_a_published_version_is_never_overwritten(toy_curve_bundle: Path):
    manifest = json.loads((toy_curve_bundle / "model.json").read_text())
    run_dir = toy_curve_bundle.parents[1] / manifest["trained_from_run"]
    model_dir = run_dir / "models" / "anytime_curve" / manifest["solver"]

    with pytest.raises(SystemExit, match="immutable"):
        export_bundle(model_dir, "toy-curve", "1.0.0", toy_curve_bundle.parent)
    with pytest.raises(SystemExit, match="MAJOR.MINOR.PATCH"):
        export_bundle(model_dir, "toy-curve", "1.0", toy_curve_bundle.parent)


def test_the_training_run_is_archived_beside_the_bundle(toy_curve_bundle: Path):
    record = json.loads((toy_curve_bundle / "model.json").read_text())["bundle"]["training_archive"]
    archive_path = toy_curve_bundle.parent / record["file"]
    assert archive_path.name == f"{toy_curve_bundle.name}-training.tar.gz"

    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    assert record["sha256"] == digest
    hash_file = archive_path.with_name(archive_path.name + ".sha256")
    assert hash_file.read_text() == f"{digest}  {archive_path.name}\n"

    run_id = record["run_id"]
    solver = json.loads((toy_curve_bundle / "model.json").read_text())["solver"]
    with tarfile.open(archive_path) as archive:
        names = set(archive.getnames())
    for expected in ("config.toml", "manifest.json", "dataset/instances.csv", f"runs/{solver}/runs.csv"):
        assert f"{run_id}/{expected}" in names
    assert f"{run_id}/models/anytime_curve/{solver}/metrics/test_metrics.csv" in names
    assert not any(name.startswith(f"{run_id}/runs/{solver}/logs") for name in names)
