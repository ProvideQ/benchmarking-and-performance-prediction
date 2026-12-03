"""Figures for an anytime-curve model, drawn from the held-out test set.

Generic over the parametric form, like `bench.evaluation.curve_metrics`: the task passes its
curve function and parameter names in.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from bench.evaluation.curve_metrics import CurveFunction, instance_curve_gap

EXAMPLE_CURVE_COUNT = 6


def plot_parameter_scatter(
    parameter_names: tuple[str, ...],
    true_parameters: np.ndarray,
    predicted_parameters: np.ndarray,
    output_path: Path,
) -> None:
    """Predicted against fitted value, one panel per curve parameter.

    A panel whose fitted values barely spread says little either way.
    """
    figure, axes_row = plt.subplots(1, len(parameter_names), figsize=(5 * len(parameter_names), 5), squeeze=False)

    for index, (axes, name) in enumerate(zip(axes_row[0], parameter_names, strict=True)):
        true_column = true_parameters[:, index]
        predicted_column = predicted_parameters[:, index]
        axes.scatter(true_column, predicted_column, s=18, alpha=0.6)

        low = float(min(true_column.min(), predicted_column.min()))
        high = float(max(true_column.max(), predicted_column.max()))
        axes.plot([low, high], [low, high], "--", color="crimson", linewidth=1, label="perfect")

        axes.set_xlabel(f"fitted {name}")
        axes.set_ylabel(f"predicted {name}")
        axes.set_title(name)
        axes.legend(loc="upper left", fontsize=9)
        axes.grid(alpha=0.3)

    figure.suptitle("Curve parameters (held-out test set)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_example_curves(
    curve: CurveFunction,
    instance_names: list[str],
    true_parameters: np.ndarray,
    predicted_parameters: np.ndarray,
    observed_steps: np.ndarray,
    output_path: Path,
) -> None:
    """The fitted and the predicted curve for a few test instances.

    Chosen evenly across the instances sorted by curve error, so the figure shows a
    good, a typical and a bad prediction rather than whichever came first.
    """
    errors = np.array(
        [
            float(np.mean(np.abs(instance_curve_gap(curve, true_row, predicted_row, step_count))))
            for true_row, predicted_row, step_count in zip(
                true_parameters, predicted_parameters, observed_steps, strict=True
            )
        ]
    )
    order = np.argsort(errors)
    example_count = min(EXAMPLE_CURVE_COUNT, len(order))
    chosen = order[np.linspace(0, len(order) - 1, example_count).astype(int)]

    columns = 3
    rows = int(np.ceil(example_count / columns))
    figure, axes_grid = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows), squeeze=False)
    for axes in axes_grid.flat[example_count:]:
        axes.set_visible(False)

    # Not strict: the grid may have more axes than chosen curves; the spare ones are hidden above.
    for axes, index in zip(axes_grid.flat, chosen, strict=False):
        steps = np.arange(1, int(observed_steps[index]) + 1, dtype=float)
        axes.plot(steps, curve(steps, *true_parameters[index]), label="fitted to trace")
        axes.plot(steps, curve(steps, *predicted_parameters[index]), "--", label="predicted")
        axes.set_title(f"{instance_names[index]}  (MAE {errors[index]:.3f})", fontsize=9)
        axes.set_xlabel("step")
        axes.set_ylabel("quality")
        axes.grid(alpha=0.3)
        axes.legend(fontsize=8, loc="lower right")

    figure.suptitle("Fitted against predicted curves (held-out test set)")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
