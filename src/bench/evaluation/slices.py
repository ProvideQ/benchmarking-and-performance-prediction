"""Held-out metrics per slice of the instances: where a model is good and where it is weak.

A dataset names the columns of its `instances.csv` worth slicing by in an optional
`slice_columns` attribute (`qubo_synthetic`: the family and the number of variables). For
each column and each of its values, the task's own `evaluate` scores the held-out rows in
that slice. The result is `metrics/slice_metrics.csv`, one row per (slice, value, metric):

    slice, slice_value, metric, value, instances

Slices are small, so there are no bootstrap intervals; `instances` says how much a number
rests on. Slices with fewer than `MIN_SLICE_INSTANCES` held-out instances are left out.

A baseline a task computes from the rows it is given (the curve task's constant baseline
predicts the mean of those rows) is, per slice, the slice's own mean: an easier baseline
to beat on the whole test set, a harder one here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bench.core.dataset import INSTANCE_COLUMN

MIN_SLICE_INSTANCES = 2
COLUMNS = ["slice", "slice_value", "metric", "value", "instances"]


def slice_labels(dataset: Any, instances_csv: Path, instances: pd.Series) -> pd.DataFrame:
    """The slice columns for `instances`, in their order; empty if the dataset declares none."""
    columns = [column for column in getattr(dataset, "slice_columns", ()) if column]
    if not columns or not instances_csv.is_file():
        return pd.DataFrame(index=range(len(instances)))
    recorded = pd.read_csv(instances_csv)
    columns = [column for column in columns if column in recorded.columns]
    labels = pd.DataFrame({INSTANCE_COLUMN: instances.to_numpy()}).merge(
        recorded[[INSTANCE_COLUMN, *columns]], on=INSTANCE_COLUMN, how="left"
    )
    return labels.drop(columns=INSTANCE_COLUMN)


def slice_metrics(
    task: Any,
    model: Any,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    params: dict[str, Any],
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """The task's metrics on each slice of these rows; `labels` is aligned with them by position."""
    rows = []
    for column in labels.columns:
        values = labels[column].to_numpy()
        for value in sorted(pd.unique(values[pd.notna(values)])):
            positions = np.flatnonzero(values == value)
            if len(positions) < MIN_SLICE_INSTANCES:
                continue
            metrics = task.evaluate(model, features.iloc[positions], targets.iloc[positions], params)
            rows += [
                {"slice": column, "slice_value": value, "metric": name, "value": score, "instances": len(positions)}
                for name, score in metrics.items()
            ]
    return pd.DataFrame(rows, columns=COLUMNS)


def headline_metrics(task: Any, table: pd.DataFrame, count: int = 2) -> list[tuple[str, str]]:
    """The task's first reported metrics that the slice table holds."""
    present = set(table["metric"])
    return [(name, label) for name, label in task.reported_metrics() if name in present][:count]


def print_slice_table(task: Any, table: pd.DataFrame) -> None:
    headline = headline_metrics(task, table)
    if table.empty or not headline:
        return
    print()
    print("  per slice of the held-out set (no intervals; n is the slice size)")
    print()
    widths = [max(len(label), 8) for _, label in headline]
    header = "".join(f"  {label:>{width}}" for (_, label), width in zip(headline, widths, strict=True))
    print(f"  {'slice':<24} {'n':>4}{header}")
    for (column, value), rows in table.groupby(["slice", "slice_value"], sort=False):
        scores = rows.set_index("metric")["value"]
        pairs = zip(headline, widths, strict=True)
        cells = "".join(f"  {float(scores.get(name, np.nan)):>{width}.4f}" for (name, _), width in pairs)
        print(f"  {f'{column}={value}':<24} {int(rows['instances'].iloc[0]):>4}{cells}")


def plot_slices(task: Any, table: pd.DataFrame, figures_dir: Path) -> Path | None:
    """One panel per slice column: the headline metrics per value, side by side."""
    headline = headline_metrics(task, table)
    if table.empty or not headline:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = list(dict.fromkeys(table["slice"]))
    figure, axes_row = plt.subplots(1, len(columns), figsize=(5 * len(columns), 3.8), squeeze=False)
    width = 0.8 / len(headline)
    for axes, column in zip(axes_row[0], columns, strict=True):
        rows = table[table["slice"] == column]
        values = list(dict.fromkeys(rows["slice_value"]))
        positions = np.arange(len(values))
        for offset, (name, label) in enumerate(headline):
            scores = rows[rows["metric"] == name].set_index("slice_value")["value"]
            axes.bar(positions + offset * width, [scores.get(value, np.nan) for value in values], width, label=label)
        counts = rows.drop_duplicates("slice_value").set_index("slice_value")["instances"]
        axes.set_xticks(positions + width * (len(headline) - 1) / 2)
        axes.set_xticklabels([f"{value}\nn={counts[value]}" for value in values])
        axes.set_title(column)
    axes_row[0][0].legend(fontsize="small")
    figure.tight_layout()
    path = figures_dir / "slice_metrics.png"
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path
