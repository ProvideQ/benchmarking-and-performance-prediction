"""Shared fixtures: whole pipeline runs, trained once per session by the real stages."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# The stages track to MLflow by default; the suite must not write mlruns/ into the checkout.
# test_tracking turns it on against a temporary store.
os.environ["BENCH_TRACKING"] = "off"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = PROJECT_ROOT / "experiments"

TOY_CURVE_SOLVER = "toy_anytime_solver"


def stage_command(stage: str, *arguments: str) -> list[str]:
    return [sys.executable, "-m", f"bench.stages.{stage}", *arguments]


def run_stage(stage: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(stage_command(stage, *arguments), capture_output=True, text=True, cwd=PROJECT_ROOT)
    if completed.returncode != 0:
        raise AssertionError(f"stage {stage} failed ({completed.returncode}):\n{completed.stdout}\n{completed.stderr}")
    return completed


def experiment_config(directory: Path, base: str, dataset: str = "", extra: str = "") -> Path:
    """A config extending experiments/<base> whose instances are generated under `directory`."""
    path = directory / "experiment.toml"
    path.write_text(
        f'extends = "{(EXPERIMENTS / base).as_posix()}"\n\n'
        f'[dataset]\nroot = "{(directory / "instances").as_posix()}"\n{dataset}\n\n{extra}'
    )
    return path


def run_pipeline(
    config: Path, run_dir: Path, solver: str, task: str, num_shards: int = 2, evaluate: bool = True
) -> Path:
    """Every stage of one experiment, the shards of each sharded stage in parallel."""
    common = ["--config", str(config), "--run-dir", str(run_dir)]

    def sharded(stage: str, *arguments: str) -> None:
        shards = [
            subprocess.Popen(
                stage_command(stage, *common, *arguments, "--shard-id", str(shard), "--num-shards", str(num_shards)),
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for shard in range(num_shards)
        ]
        for shard in shards:
            output, _ = shard.communicate()
            if shard.returncode != 0:
                raise AssertionError(f"{stage} failed ({shard.returncode}):\n{output}")

    run_stage("build_dataset", *common)
    sharded("extract_features")
    run_stage("finalize", *common, "--stage", "features")
    sharded("run_solver", "--solver", solver)
    run_stage("finalize", *common, "--stage", "solver", "--solver", solver)
    model_arguments = ["--solver", solver, "--task", task]
    run_stage("build_model_matrix", *common, *model_arguments)
    run_stage("train", *common, *model_arguments)
    if evaluate:
        run_stage("evaluate", *common, *model_arguments)
    return run_dir


def export(run_dir: Path, task: str, solver: str, bundle_id: str) -> Path:
    output_dir = run_dir.parent / "bundles"
    run_stage(
        "export_bundle",
        "--model-dir",
        str(run_dir / "models" / task / solver),
        "--bundle-id",
        bundle_id,
        "--version",
        "1.0.0",
        "--output-dir",
        str(output_dir),
    )
    return output_dir / f"{bundle_id}-1.0.0"


@pytest.fixture(scope="session")
def toy_run(tmp_path_factory) -> Path:
    """The toy runtime experiment, every stage."""
    root = tmp_path_factory.mktemp("toy")
    return run_pipeline(
        experiment_config(root, "toy.toml"), root / "20260716-000000-toytoy", "toy_solver", "runtime_aft"
    )


@pytest.fixture(scope="session")
def toy_curve_run(tmp_path_factory) -> Path:
    """The toy anytime-curve experiment, every stage, bound to a made-up ProvideQ solver."""
    root = tmp_path_factory.mktemp("toy_curve")
    config = experiment_config(
        root,
        "toy-curve.toml",
        extra=(
            f"[provideq.{TOY_CURVE_SOLVER}]\n"
            'problem_type = "TOY"\nsolver_id = "ToyAnytimeSolver"\ninput_formats = ["json"]\nx_axis_unit = "steps"\n'
        ),
    )
    return run_pipeline(config, root / "20260915-000000-curvey", TOY_CURVE_SOLVER, "anytime_curve")


@pytest.fixture(scope="session")
def toy_curve_bundle(toy_curve_run: Path) -> Path:
    return export(toy_curve_run, "anytime_curve", TOY_CURVE_SOLVER, "toy-curve")


@pytest.fixture(scope="session")
def qubo_curve_bundle(tmp_path_factory) -> Path:
    """A small Qrisp QAOA curve model on Volpe features that reads ProvideQ's LP instances."""
    root = tmp_path_factory.mktemp("qubo_curve")
    config = experiment_config(
        root,
        "qubo-qrisp-curve.toml",
        dataset="sizes = [4, 5]\ninstances_per_size = 4",
        extra=(
            '[[solvers]]\nplugin = "qrisp_qaoa"\ntime_budget_sec = 120\nmax_iterations = 8\nshots = 64\n\n'
            '[[tasks]]\nplugin = "anytime_curve"\ntest_fraction = 0.25\ncv_folds = 2\noptuna_trials = 2\n'
            "max_boost_rounds = 50\nearly_stopping_rounds = 5\nbootstrap_samples = 20\n\n"
            '[provideq.qrisp_qaoa]\nproblem_type = "QUBO"\nsolver_id = "QrispQuboSolver"\n'
            'input_formats = ["lp"]\nx_axis_unit = "circuit_evaluations"\n'
        ),
    )
    run_dir = run_pipeline(
        config, root / "20260915-000000-qubo", "qrisp_qaoa", "anytime_curve", num_shards=4, evaluate=False
    )
    return export(run_dir, "anytime_curve", "qrisp_qaoa", "qubo-curve")
