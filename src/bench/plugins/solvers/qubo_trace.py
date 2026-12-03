"""From a QUBO solver's raw per-step energies to a quality trace, the same for every QUBO solver."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bench.core.solvers import RunRecorder, SolverRun, SolverStatus, TracePoint, write_trace
from bench.plugins.problems.qubo import anytime_quality, exact_minimum_energy, uniform_expected_energy

# What the quality of every QUBO solver's trace means. See `bench.plugins.problems.qubo`.
QUBO_QUALITY = {
    "normalization": "expectation_vs_optimum",
    "description": (
        "Best expected energy so far, scaled between uniform random guessing (0) and the exact optimum (1)."
    ),
}

# What a QUBO solver logs per step, before any normalization.
RAW_TRACE_COLUMNS = ("step", "elapsed_sec", "best_in_batch_energy", "expected_energy")

# The quality's reference energies, and the best energy any measured bitstring had.
QUBO_TRACE_METRIC_NAMES = (
    "best_energy",
    "uniform_expected_energy",
    "optimum_energy",
    "evaluations",
)


def read_raw_trace(raw_trace_path: Path) -> pd.DataFrame:
    """The raw per-step energies a solver flushed, or an empty frame if it flushed none."""
    if raw_trace_path.is_file() and raw_trace_path.stat().st_size > 0:
        return pd.read_csv(raw_trace_path)
    return pd.DataFrame(columns=list(RAW_TRACE_COLUMNS))


def write_quality_trace(
    trace_path: Path, raw_trace: pd.DataFrame, qubo_matrix: np.ndarray
) -> tuple[dict[str, float], np.ndarray]:
    """Write the trace file; return the run's reference-energy metrics and its quality.

    `qubo_matrix` must be the matrix whose energies the raw trace holds.
    """
    best_in_batch = raw_trace["best_in_batch_energy"].to_numpy(dtype=float)
    expected_energy = raw_trace["expected_energy"].to_numpy(dtype=float)
    uniform_energy = uniform_expected_energy(qubo_matrix)
    # After the solve, outside the traced steps: the brute force is exponential in n.
    optimum_energy = exact_minimum_energy(qubo_matrix)
    quality = anytime_quality(expected_energy, uniform_energy, optimum_energy)

    write_trace(
        trace_path,
        [
            TracePoint(step=int(step), elapsed_sec=float(elapsed), quality=float(value))
            for step, elapsed, value in zip(raw_trace["step"], raw_trace["elapsed_sec"], quality, strict=True)
        ],
        extra_columns={
            "best_in_batch_energy": best_in_batch.tolist(),
            "expected_energy": expected_energy.tolist(),
        },
    )

    metrics = {
        "uniform_expected_energy": uniform_energy,
        "optimum_energy": optimum_energy,
        "evaluations": float(len(raw_trace)),
    }
    if np.isfinite(best_in_batch).any():
        metrics["best_energy"] = float(np.nanmin(best_in_batch))
    return metrics, quality


def describe_quality(metrics: dict[str, float], quality: np.ndarray) -> str:
    """One log line: the reference energies, and whether the quality was defined at all."""
    best = metrics.get("best_energy", float("nan"))
    return (
        f"E_best={best:.6g} E_uniform={metrics['uniform_expected_energy']:.6g} "
        f"E_opt={metrics['optimum_energy']:.6g}"
        + ("" if np.isfinite(quality).any() else " | quality undefined: every assignment has the same energy")
    )


def finish_qubo_run(
    recorder: RunRecorder,
    status: SolverStatus,
    raw_trace_path: Path,
    trace_path: Path,
    qubo_matrix: np.ndarray,
) -> SolverRun:
    """Turn the raw energies a QUBO solver flushed into its trace and run record."""
    if status is SolverStatus.ERROR:
        raw_trace_path.unlink(missing_ok=True)
        return recorder.run(SolverStatus.ERROR)
    raw_trace = read_raw_trace(raw_trace_path)
    raw_trace_path.unlink(missing_ok=True)
    metrics, quality = write_quality_trace(trace_path, raw_trace, qubo_matrix)
    recorder.note(f"stopped: {status.value} after {len(raw_trace)} evaluations | " + describe_quality(metrics, quality))
    elapsed_sec = float(raw_trace["elapsed_sec"].iloc[-1]) if len(raw_trace) else None
    return recorder.run(status, metrics, trace_path, elapsed_sec)
