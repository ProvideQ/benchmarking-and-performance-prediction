"""Draws the held-out figures of the runtime model."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

AXIS_LIMITS = (1e-4, 1e4)


def plot_calibration(
    predicted_durations: np.ndarray,
    true_durations: np.ndarray,
    censored: np.ndarray,
    time_budget_sec: float,
    output_path: Path,
) -> None:
    """Plots predicted against true runtime on log-log axes, censored instances marked separately."""
    figure, axes = plt.subplots(figsize=(7, 7))

    solved = ~censored
    axes.scatter(
        true_durations[solved],
        predicted_durations[solved],
        s=18,
        alpha=0.6,
        label=f"solved (n={int(solved.sum())})",
    )
    if censored.any():
        axes.scatter(
            true_durations[censored],
            predicted_durations[censored],
            s=26,
            alpha=0.7,
            marker="x",
            label=f"censored, true runtime $\\geq$ x (n={int(censored.sum())})",
        )

    axes.plot(AXIS_LIMITS, AXIS_LIMITS, "--", color="crimson", linewidth=1, label="perfect")
    axes.axhline(time_budget_sec, color="grey", linestyle=":", linewidth=1, label=f"budget ({time_budget_sec:.0f}s)")

    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlim(*AXIS_LIMITS)
    axes.set_ylim(*AXIS_LIMITS)
    axes.set_xlabel("true runtime [s]")
    axes.set_ylabel("predicted runtime [s]")
    axes.set_title("Runtime calibration (held-out test set)")
    axes.legend(loc="upper left", fontsize=9)
    axes.grid(alpha=0.3, which="both")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_metric_intervals(
    test_metrics: dict[str, float],
    bootstrap: dict[str, dict[str, float]],
    output_path: Path,
    shown: list[tuple[str, str]],
) -> None:
    """Plots each metric of `shown`, (metric, label) pairs, with its bootstrap interval on the test set."""
    figure, axes = plt.subplots(figsize=(9, 5))

    for position, (key, _) in enumerate(shown):
        value = float(test_metrics.get(key, np.nan))
        interval = bootstrap.get(key, {})
        low = float(interval.get("low", np.nan))
        high = float(interval.get("high", np.nan))

        if not np.isfinite(value):
            continue

        if np.isfinite(low) and np.isfinite(high):
            axes.vlines(position, low, high, color="tab:blue", linewidth=2, alpha=0.5)
        axes.scatter(position, value, s=40, color="crimson", zorder=3)

    axes.set_xticks(np.arange(len(shown)))
    axes.set_xticklabels([label for _, label in shown], rotation=25, ha="right")
    axes.set_ylabel("value")
    axes.set_title("Held-out test metrics (bar = bootstrap 95% interval)")
    axes.grid(alpha=0.3, axis="y")

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
