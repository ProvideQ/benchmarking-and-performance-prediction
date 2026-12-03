"""The `bench` command line: one subcommand per workload.

    bench all --experiment experiments/toy.toml        # every stage, a new run
    bench train --experiment ... [--run-id ID] [--solver S] [--task T]
    bench predict --instance foo.lp [--model results/<RUN_ID>/models/<task>/<solver>]
    bench export-bundle --model ... --bundle-id qrisp-qubo-curve --version 1.0.0

Run it from the repository root (or /app in the image): experiments, data and results are
found relative to the working directory. `bench <command> --help` lists a command's options.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from bench import runner

HELP = """Benchmark solvers and train models that predict their performance.

\b
  bench all --experiment experiments/toy.toml     every stage, a new run
  bench train --experiment ... [--run-id ID]      one stage, an existing run
  bench predict --instance foo.lp                 predict with the current run's model

Run it from the repository root (or /app in the image).
"""

app = typer.Typer(help=HELP, no_args_is_help=True, rich_markup_mode=None, pretty_exceptions_enable=False)

DEFAULT_EXPERIMENT = Path("experiments/qubo-qrisp-curve.toml")

ExperimentOption = Annotated[Path, typer.Option("--experiment", "-e", help="The experiment config (TOML).")]
RunIdOption = Annotated[
    str | None, typer.Option("--run-id", help="The run to work on; default: the one in results/.current_run.")
]
SolverOption = Annotated[
    str | None, typer.Option("--solver", help="Only this solver; default: every one the experiment declares.")
]
TaskOption = Annotated[str | None, typer.Option("--task", help="Only this task; default: every one it declares.")]


def _experiment(path: Path, run_id: str | None, solver: str | None, task: str | None) -> runner.Experiment:
    return runner.Experiment(path, run_id, solver, task)


@app.command()
def dataset(experiment: ExperimentOption = DEFAULT_EXPERIMENT, run_id: RunIdOption = None) -> None:
    """Mint a run id, validate the experiment and record its instances."""
    runner.dataset(_experiment(experiment, run_id, None, None))


@app.command()
def features(experiment: ExperimentOption = DEFAULT_EXPERIMENT, run_id: RunIdOption = None) -> None:
    """Compute the instance features, sharded."""
    runner.features(_experiment(experiment, run_id, None, None))


@app.command()
def runs(
    experiment: ExperimentOption = DEFAULT_EXPERIMENT,
    run_id: RunIdOption = None,
    solver: SolverOption = None,
) -> None:
    """Run the solvers on every instance, sharded: the runs the labels come from."""
    runner.runtimes(_experiment(experiment, run_id, solver, None))


@app.command()
def train(
    experiment: ExperimentOption = DEFAULT_EXPERIMENT,
    run_id: RunIdOption = None,
    solver: SolverOption = None,
    task: TaskOption = None,
) -> None:
    """Build the model matrix, tune and train one model per (task, solver)."""
    runner.ml(_experiment(experiment, run_id, solver, task))


@app.command()
def evaluate(
    experiment: ExperimentOption = DEFAULT_EXPERIMENT,
    run_id: RunIdOption = None,
    solver: SolverOption = None,
    task: TaskOption = None,
) -> None:
    """Print the held-out metrics and draw the figures."""
    runner.evaluate(_experiment(experiment, run_id, solver, task))


@app.command(name="all")
def all_stages(
    experiment: ExperimentOption = DEFAULT_EXPERIMENT,
    solver: SolverOption = None,
    task: TaskOption = None,
) -> None:
    """dataset, features, runs, train and evaluate under one new run id."""
    run = _experiment(experiment, None, solver, task)
    for stage in runner.PIPELINE:
        runner.STAGES[stage](run)


@app.command()
def predict(
    instance: Annotated[Path, typer.Option("--instance", "-i", help="The instance to predict for.", exists=True)],
    model: Annotated[
        Path | None, typer.Option("--model", help="A model directory; default: the current run's only model.")
    ] = None,
    experiment: ExperimentOption = DEFAULT_EXPERIMENT,
    run_id: RunIdOption = None,
    solver: SolverOption = None,
    task: TaskOption = None,
    timeout: Annotated[float, typer.Option(help="Seconds the feature extraction may take.")] = 120.0,
    output: Annotated[Path | None, typer.Option(help="Also write the prediction as a one-row CSV.")] = None,
) -> None:
    """Predict for one new instance with a trained model."""
    runner.predict(experiment, instance, model, run_id, solver, task, timeout, output)


@app.command(name="export-bundle")
def export_bundle(
    model: Annotated[Path, typer.Option(help="results/<RUN_ID>/models/<task>/<solver>", exists=True)],
    bundle_id: Annotated[str, typer.Option(help="Stable name, e.g. qrisp-qubo-curve.")],
    version: Annotated[str, typer.Option(help="Semantic version, e.g. 1.0.0.")],
    output_dir: Annotated[Path, typer.Option(help="Where the bundle and its archive go.")] = Path("bundles"),
) -> None:
    """Package a trained model as a versioned bundle for the prediction service."""
    runner.run_stage(
        "export_bundle",
        "--model-dir",
        str(model),
        "--bundle-id",
        bundle_id,
        "--version",
        version,
        "--output-dir",
        str(output_dir),
    )


@app.command(name="list-runs")
def list_runs() -> None:
    """List past runs, newest first."""
    for run_id in runner.list_runs():
        typer.echo(run_id)


@app.command(name="use-current")
def use_current(run_id: Annotated[str, typer.Argument(help="The run the follow-up stages should use.")]) -> None:
    """Point the follow-up stages at an earlier run."""
    runner.use_current(run_id)
    typer.echo(f"current run: {run_id}")


@app.command(name="show-current")
def show_current() -> None:
    """Print the run the follow-up stages use by default."""
    typer.echo(runner.current_run() or "(results/.current_run not set)")


if __name__ == "__main__":
    app()
