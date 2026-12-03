"""Record what a run did, so its numbers can be read later: ``results/<RUN_ID>/manifest.json``.

Each stage merges its parameters in. Per plugin it records ``describe_version()`` under
``stages.<stage>.plugin.version``; per run, the host (runtimes and some features are
machine-dependent), the code revision (``code``) and the library versions (``packages``).
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def describe_host() -> dict[str, Any]:
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


# The libraries a run's numbers depend on: features, boosters, tuning and the QAOA solver.
TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "torch", "optuna", "qrisp")


def _git(*arguments: str) -> str | None:
    """Git in this package's own checkout, wherever the stage runs from."""
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=Path(__file__).resolve().parent, capture_output=True, text=True, check=False
        )
    except OSError:
        return None
    return completed.stdout.strip() if completed.returncode == 0 else None


def repository_commit() -> str | None:
    """The pipeline's git commit: from the checkout, or from `BENCH_GIT_SHA` in an image (no .git there)."""
    return _git("rev-parse", "HEAD") or os.environ.get("BENCH_GIT_SHA") or None


def describe_code() -> dict[str, Any]:
    """Which revision of this repository produced a run, and whether it had local changes."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": repository_commit(), "dirty": None if status is None else bool(status)}


def describe_packages() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def update_manifest(manifest_path: Path, stage_name: str, parameters: dict[str, Any]) -> None:
    """Merge one stage's parameters into the run manifest."""
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {
            "run_id": manifest_path.parent.name,
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "host": describe_host(),
            "code": describe_code(),
            "packages": describe_packages(),
            "stages": {},
        }

    manifest.setdefault("stages", {})[stage_name] = {
        "recorded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **parameters,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def solver_stage_key(solver: str) -> str:
    return f"solvers_{solver}"


def model_stage_key(task: str, solver: str) -> str:
    return f"model_{task}_{solver}"


def read_parameter(manifest_path: Path, dotted_key: str) -> Any:
    """Look one value up by path, e.g. 'stages.solvers_qrisp_qaoa.time_budget_sec'.

    A later stage sometimes needs a parameter an earlier one chose.
    """
    value: Any = json.loads(manifest_path.read_text())
    for part in dotted_key.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(f"{manifest_path} has no '{dotted_key}'")
        value = value[part]
    return value


def require_agreement(manifest_path: Path, dotted_key: str, value: Any, parameter_name: str) -> Any:
    """Check a config parameter against the manifest, and raise if they differ.

    The manifest has precedence: it holds what was enforced when the data was collected.
    """
    recorded = read_parameter(manifest_path, dotted_key)
    if recorded != value:
        raise ValueError(
            f"{parameter_name} disagrees with the run that produced these results: "
            f"the config says {value!r}, but {manifest_path} recorded {recorded!r} "
            f"at '{dotted_key}'.\n"
            f"The manifest is what was actually enforced. Either point this stage at "
            f"the config the run was made with, or make a new run."
        )
    return recorded
