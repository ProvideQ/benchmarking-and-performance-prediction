"""The common start of every pipeline stage: its arguments, the experiment and the run layout."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.core.config import ExperimentConfig, load_experiment
from bench.core.layout import RunLayout
from bench.core.manifest import require_agreement, solver_stage_key


def stage_parser(description: str | None, *, solver: bool = False, task: bool = False, shard: bool = False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    if solver:
        parser.add_argument("--solver", required=True)
    if task:
        parser.add_argument("--task", required=True)
    if shard:
        parser.add_argument("--shard-id", required=True, type=int)
        parser.add_argument("--num-shards", required=True, type=int)
    return parser


@dataclass(frozen=True)
class Stage:
    arguments: argparse.Namespace
    config: ExperimentConfig
    layout: RunLayout

    def recorded_time_budget(self) -> float:
        """Returns the solver's time budget as recorded by the run that enforced it."""
        solver = self.arguments.solver
        return require_agreement(
            self.layout.manifest,
            f"stages.{solver_stage_key(solver)}.time_budget_sec",
            self.config.time_budget_sec(solver),
            "time_budget_sec",
        )


def start_stage(parser: argparse.ArgumentParser) -> Stage:
    """Parses the arguments and loads the experiment, rejecting an undeclared --solver or --task."""
    arguments = parser.parse_args()
    config = load_experiment(arguments.config)
    for kind, declared in (("solver", config.solvers), ("task", config.tasks)):
        name = getattr(arguments, kind, None)
        if name is not None and name not in declared:
            parser.error(f"{kind} {name!r} is not declared by {config.source_path}; it declares {sorted(declared)}")
    return Stage(arguments, config, RunLayout(arguments.run_dir))


def plugin_record(plugin: Any, params: dict[str, Any]) -> dict[str, Any]:
    """Returns the manifest record of the plugin behind a stage's output."""
    return {"name": plugin.name, "params": params, "version": plugin.describe_version()}
