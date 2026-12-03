"""Runs pipeline stages for one experiment: resolves the run, fans out the shards, loops over
the experiment's solvers and tasks. The `bench` command line (`bench.cli`) calls it.

Every stage runs as its own process (`python -m bench.stages.<stage>`). Paths are relative to
the working directory, which is the repository root (or /app in the image).

`dataset` mints the run id and records it in results/.current_run, which later stages use
unless a run id is given.
"""

from __future__ import annotations

import re
import secrets
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from bench.core.config import load_toml
from bench.core.layout import RunLayout

RESULTS_DIR = Path("results")
CURRENT_RUN = RESULTS_DIR / ".current_run"
PIPELINE = ("dataset", "features", "runtimes", "ml", "evaluate")


def run_stage(script: str, *arguments: str) -> None:
    """One stage script in its own process; exits if it fails."""
    completed = subprocess.run([sys.executable, "-m", f"bench.stages.{script}", *arguments])
    if completed.returncode != 0:
        sys.exit(f"ERROR: {script} failed with exit code {completed.returncode}")


def run_sharded(script: str, arguments: list[str], num_shards: int, max_parallel: int) -> None:
    """Every shard of a stage, `max_parallel` at a time. Shards do not coordinate."""

    def shard(index: int) -> None:
        run_stage(script, *arguments, "--shard-id", str(index), "--num-shards", str(num_shards))

    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        for future in [pool.submit(shard, index) for index in range(num_shards)]:
            future.result()


class Experiment:
    """The parts of a config the runner needs: which solvers and tasks, how many shards."""

    def __init__(self, path: Path, run_id: str | None, solver: str | None, task: str | None) -> None:
        self.path = path
        if not self.path.is_file():
            sys.exit(f"ERROR: no such experiment config: {path}")
        document = load_toml(self.path)
        run = document.get("run", {})
        self.num_shards = int(run.get("num_shards", 8))
        self.max_parallel = int(run.get("max_parallel", 4))
        self.solvers = [solver] if solver else [section["plugin"] for section in document.get("solvers", [])]
        self.tasks = [task] if task else [section["plugin"] for section in document.get("tasks", [])]
        self.run_id = run_id

    @property
    def run_dir(self) -> Path:
        if self.run_id is None:
            if not CURRENT_RUN.is_file():
                sys.exit("ERROR: no run id given and results/.current_run is missing; run the dataset stage first")
            self.run_id = CURRENT_RUN.read_text().strip()
        run_dir = RESULTS_DIR / self.run_id
        if not run_dir.is_dir():
            sys.exit(f"ERROR: {run_dir} does not exist")
        return run_dir

    def common(self) -> list[str]:
        return ["--config", str(self.path), "--run-dir", str(self.run_dir)]


def dataset(experiment: Experiment) -> None:
    experiment.run_id = experiment.run_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    run_dir = RESULTS_DIR / experiment.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_stage("build_dataset", *experiment.common())
    except SystemExit:
        # A config refused before anything was written leaves no empty run behind.
        if not any(run_dir.iterdir()):
            run_dir.rmdir()
        raise
    CURRENT_RUN.write_text(experiment.run_id + "\n")
    print(f"run id: {experiment.run_id}")


def features(experiment: Experiment) -> None:
    run_sharded("extract_features", experiment.common(), experiment.num_shards, experiment.max_parallel)
    run_stage("finalize", *experiment.common(), "--stage", "features")


def runtimes(experiment: Experiment) -> None:
    for solver in experiment.solvers:
        arguments = [*experiment.common(), "--solver", solver]
        run_sharded("run_solver", arguments, experiment.num_shards, experiment.max_parallel)
        run_stage("finalize", *arguments, "--stage", "solver")


def ml(experiment: Experiment) -> None:
    for task in experiment.tasks:
        for solver in experiment.solvers:
            arguments = [*experiment.common(), "--solver", solver, "--task", task]
            run_stage("build_model_matrix", *arguments)
            run_stage("train", *arguments)


def evaluate(experiment: Experiment) -> None:
    for task in experiment.tasks:
        for solver in experiment.solvers:
            run_stage("evaluate", *experiment.common(), "--solver", solver, "--task", task)


def predict(
    experiment_path: Path,
    instance: Path,
    model: Path | None,
    run_id: str | None,
    solver: str | None,
    task: str | None,
    timeout: float,
    output: Path | None,
) -> None:
    if model is None:
        experiment = Experiment(experiment_path, run_id, solver, task)
        if len(experiment.tasks) != 1 or len(experiment.solvers) != 1:
            sys.exit("ERROR: the experiment has several models; name one with --model, or --task and --solver")
        model = RunLayout(experiment.run_dir).model(experiment.tasks[0], experiment.solvers[0]).model_dir
    command = ["--instance", str(instance), "--model-dir", str(model), "--timeout", str(timeout)]
    if output:
        command += ["--output", str(output)]
    run_stage("predict", *command)


def list_runs() -> list[str]:
    """Run ids under results/, newest first."""
    if not RESULTS_DIR.is_dir():
        return []
    pattern = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
    return sorted((path.name for path in RESULTS_DIR.iterdir() if pattern.match(path.name)), reverse=True)


def use_current(run_id: str) -> None:
    """Point the follow-up stages at an earlier run."""
    if not (RESULTS_DIR / run_id).is_dir():
        sys.exit(f"ERROR: {RESULTS_DIR / run_id} does not exist")
    CURRENT_RUN.write_text(run_id + "\n")


def current_run() -> str | None:
    return CURRENT_RUN.read_text().strip() if CURRENT_RUN.is_file() else None


STAGES = {"dataset": dataset, "features": features, "runtimes": runtimes, "ml": ml, "evaluate": evaluate}
