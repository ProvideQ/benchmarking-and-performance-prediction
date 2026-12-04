"""Loads and verifies model bundles for serving; a bundle that fails a check is rejected."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.core.bundle import asset_overrides, verify_checksums
from bench.core.inference import rebuild_extractor
from bench.core.registry import SOLVERS, TASKS
from bench.core.solvers import constructor_params
from bench.serving.responses import RESPONSE_BUILDERS

logger = logging.getLogger("bench.serving.bundles")


class BundleRejected(Exception):
    """Raised when a bundle directory must not be served."""


@dataclass
class LoadedBundle:
    """A servable model with its manifest, rebuilt extractor and solver."""

    directory: Path
    manifest: dict[str, Any]
    extractor: Any
    task: Any
    model: Any
    # never run, only asked for its refusal
    solver: Any
    # equal fingerprints share one extraction
    extractor_fingerprint: str = field(default="")

    @property
    def bundle_id(self) -> str:
        return self.manifest["bundle"]["id"]

    @property
    def version(self) -> str:
        return self.manifest["bundle"]["version"]

    @property
    def binding(self) -> dict[str, Any]:
        return self.manifest["provideq"]

    @property
    def problem_type(self) -> str:
        return self.binding["problem_type"]

    @property
    def solver_id(self) -> str:
        return self.binding["solver_id"]

    @property
    def x_axis(self) -> dict[str, Any]:
        return {"unit": self.binding["x_axis"]["unit"], "maxTrained": self.binding["x_axis"]["max_trained"]}

    def describe(self) -> dict[str, Any]:
        """Returns the bundle's entry in GET /v1/models."""
        binding = self.binding
        return {
            "modelId": self.bundle_id,
            "version": self.version,
            "problemType": self.problem_type,
            "solverId": self.solver_id,
            "task": self.manifest["task"],
            "inputFormats": binding["input_formats"],
            "xAxis": self.x_axis,
            "quality": binding["quality"],
            "extractor": self.manifest["feature_extractor"]["name"],
            "solverCode": binding.get("solver_code", {}),
            "trainingInstances": binding.get("training_instances"),
        }


def extractor_fingerprint(manifest: dict[str, Any]) -> str:
    record = manifest["feature_extractor"]
    return json.dumps(
        {"name": record["name"], "params": record["params"], "version": record.get("version", {})},
        sort_keys=True,
    )


def load_bundle(directory: Path, extraction_timeout_sec: float) -> LoadedBundle:
    """Loads one bundle directory or raises `BundleRejected`."""
    try:
        verify_checksums(directory)
        manifest = json.loads((directory / "model.json").read_text())
        for section in ("bundle", "provideq"):
            if section not in manifest:
                raise ValueError(f"model.json has no `{section}` section; export it with export_bundle")
        if manifest["task"] not in RESPONSE_BUILDERS:
            raise ValueError(f"task {manifest['task']!r} is not one this service can serve")
        overrides = asset_overrides(manifest["bundle"].get("assets", {}), directory)
    except ValueError as error:
        raise BundleRejected(str(error)) from error

    extractor_record = manifest["feature_extractor"]
    extractor = rebuild_extractor(manifest, extraction_timeout_sec, overrides)
    extractor.precheck()
    # the encoder weights must match training
    recorded_version = extractor_record.get("version", {})
    current_version = extractor.describe_version()
    for key in ("weights_sha256", "architecture"):
        if key in recorded_version and recorded_version[key] != current_version.get(key):
            raise BundleRejected(
                f"extractor {key} differs from training: {current_version.get(key)} vs {recorded_version[key]}"
            )

    task = TASKS.create(manifest["task"], {})
    model = task.load_model(directory)
    try:
        solver = SOLVERS.create(manifest["solver"], constructor_params(manifest["solver_params"]))
    except (KeyError, TypeError, ValueError) as error:
        raise BundleRejected(f"cannot rebuild solver {manifest.get('solver')!r}: {error}") from error
    return LoadedBundle(
        directory=directory,
        manifest=manifest,
        extractor=extractor,
        task=task,
        model=model,
        solver=solver,
        extractor_fingerprint=extractor_fingerprint(manifest),
    )


@dataclass
class BundleRegistry:
    """The accepted bundles of a directory, by (problem type, solver id)."""

    bundles: dict[tuple[str, str], LoadedBundle]
    rejected: dict[str, str]

    @classmethod
    def load(cls, model_dir: Path, extraction_timeout_sec: float) -> BundleRegistry:
        bundles: dict[tuple[str, str], LoadedBundle] = {}
        rejected: dict[str, str] = {}
        directories = sorted(path for path in model_dir.iterdir() if path.is_dir()) if model_dir.is_dir() else []
        for directory in directories:
            try:
                bundle = load_bundle(directory, extraction_timeout_sec)
            except BundleRejected as error:
                rejected[directory.name] = str(error)
                logger.error("bundle %s rejected: %s", directory.name, error)
                continue
            key = (bundle.problem_type, bundle.solver_id)
            if key in bundles:
                # at most one bundle per solver
                rejected[directory.name] = f"another bundle already serves {key}: {bundles[key].directory.name}"
                logger.error("bundle %s rejected: duplicate binding %s", directory.name, key)
                continue
            bundles[key] = bundle
            logger.info("serving %s %s for %s/%s", bundle.bundle_id, bundle.version, *key)
        return cls(bundles, rejected)

    def for_problem_type(self, problem_type: str) -> list[LoadedBundle]:
        return [bundle for (bundle_problem, _), bundle in self.bundles.items() if bundle_problem == problem_type]
