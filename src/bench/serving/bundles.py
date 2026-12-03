"""Model bundles, as `export-bundle` writes them, loaded and checked for serving.

A bundle that fails any check (a file altered after export, encoder weights other than the
ones its features were computed with) is refused rather than served with a warning: its
curves would look plausible and mean nothing.
"""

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
    """A bundle directory that must not be served, and why."""


@dataclass
class LoadedBundle:
    """One servable model: its manifest, the extractor rebuilt from it, and the model."""

    directory: Path
    manifest: dict[str, Any]
    extractor: Any
    task: Any
    model: Any
    # Built, never run: the service only asks it whether it can run an instance.
    solver: Any
    # Bundles whose extractors share this fingerprint describe an instance identically, so
    # one extraction serves all of them.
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
        """What GET /v1/models says about this bundle."""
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
    """Load one bundle directory. Raises BundleRejected with the reason."""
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
    # The weights decide what the features mean; the recorded hash says which they were.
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
    """Every bundle under a directory that passed its checks, by (problem type, solver id)."""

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
                # Two models for one solver: refuse to guess which one the user meant.
                rejected[directory.name] = f"another bundle already serves {key}: {bundles[key].directory.name}"
                logger.error("bundle %s rejected: duplicate binding %s", directory.name, key)
                continue
            bundles[key] = bundle
            logger.info("serving %s %s for %s/%s", bundle.bundle_id, bundle.version, *key)
        return cls(bundles, rejected)

    def for_problem_type(self, problem_type: str) -> list[LoadedBundle]:
        return [bundle for (bundle_problem, _), bundle in self.bundles.items() if bundle_problem == problem_type]
