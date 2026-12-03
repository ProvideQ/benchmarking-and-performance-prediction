"""Print the held-out metrics `train` wrote and draw the figures, without refitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bench.core import tracking
from bench.core.stage import stage_parser, start_stage
from bench.evaluation.slices import plot_slices, print_slice_table


def render(value: float) -> str:
    return "--" if not np.isfinite(value) else f"{value:.4f}"


def render_interval(low: float, high: float) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return "--"
    return f"[{low:.4f}, {high:.4f}]"


def main() -> None:
    stage = start_stage(stage_parser(__doc__, solver=True, task=True))
    config, arguments = stage.config, stage.arguments
    task = config.tasks[arguments.task]
    params = {**config.task_params[arguments.task], "time_budget_sec": stage.recorded_time_budget()}
    model = stage.layout.model(arguments.task, arguments.solver)
    if not model.predictions.is_file():
        raise SystemExit(f"ERROR: no predictions in {model.model_dir}. Run the training stage first.")

    predictions = pd.read_csv(model.predictions)
    metrics = pd.read_csv(model.test_metrics)

    test = predictions[predictions["split"] == "test"]
    if test.empty:
        raise SystemExit("No test rows in predictions.csv. Training wrote no held-out split.")

    by_split = {split: rows.set_index("metric") for split, rows in metrics.groupby("split")}
    test_metrics = by_split["test"]["value"].to_dict()
    bootstrap = {
        name: {"low": row["interval_low"], "high": row["interval_high"]} for name, row in by_split["test"].iterrows()
    }
    train_metrics = by_split["train_in_sample"]["value"].to_dict() if "train_in_sample" in by_split else {}

    figures_dir = model.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    task.plots(test, test_metrics, bootstrap, params, figures_dir)
    slices = pd.read_csv(model.slice_metrics) if model.slice_metrics.is_file() else pd.DataFrame()
    plot_slices(task, slices, figures_dir)

    print(f"{arguments.task} / {arguments.solver}: {len(test)} held-out instances")
    print()
    print(f"  {'metric':<42} {'test':>8}  95% interval")
    for name, label in task.reported_metrics():
        value = float(test_metrics.get(name, np.nan))
        interval = bootstrap.get(name, {})
        print(
            f"  {label:<42} {render(value):>8}  "
            f"{render_interval(interval.get('low', np.nan), interval.get('high', np.nan))}"
        )

    if train_metrics:
        print()
        print("  overfitting check -- the training column is in-sample, so it is not a")
        print("  result. The gap between the two columns is the point.")
        print()
        print(f"  {'metric':<42} {'train':>8} {'test':>8}")
        for name in task.overfitting_check():
            print(
                f"  {name:<42} {render(float(train_metrics.get(name, np.nan))):>8} "
                f"{render(float(test_metrics.get(name, np.nan))):>8}"
            )

    print_slice_table(task, slices)

    for note in task.commentary(test_metrics):
        print()
        print(note)

    tracking.log_figures(
        config.name, stage.layout.run_id, arguments.task, arguments.solver, sorted(figures_dir.glob("*.png"))
    )

    print()
    for figure in sorted(figures_dir.glob("*.png")):
        print(f"figure: {figure}")


if __name__ == "__main__":
    main()
