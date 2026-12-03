"""What a solver must report. Censoring comes from the termination status; wall-clock time
includes startup and reading the instance."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd


class Observation(str, Enum):
    """What a solver run yields. A task declares which kind it needs."""

    # One end-state: a runtime and why the solver stopped.
    TERMINAL = "terminal"
    # A quality-vs-budget trajectory, written to its own file.
    TRACE = "trace"


class SolverStatus(str, Enum):
    """Why the solver stopped."""

    OPTIMAL = "optimal"
    # Stopped at its own limit, e.g. an iteration budget. Not censored. Only the wall-clock budget censors.
    COMPLETED = "completed"
    TIME_LIMIT = "time_limit"
    ERROR = "error"

    @property
    def is_censored(self) -> bool:
        """True when the run was cut short, so the runtime is only a lower bound.

        A run that died for another reason says the execution broke, not that the
        instance is censored.
        """
        return self is SolverStatus.TIME_LIMIT


@dataclass(frozen=True)
class TracePoint:
    """One point on a solver's quality-vs-budget trajectory.

    `step` counts the solver's own units of work (for QAOA, one circuit evaluation)
    and starts at 1. `quality` is the best found so far, so it never decreases, and
    higher is better; its scale is the solver's own. It may be missing (NaN) when
    the solver could not define it for this run.
    """

    step: int
    elapsed_sec: float
    quality: float


# A trace file is a CSV whose first columns are these, one row per step. A solver may
# append raw columns of its own after them, so what the quality was computed from
# stays next to it.
TRACE_COLUMNS: tuple[str, ...] = ("step", "elapsed_sec", "quality")


def write_trace(
    trace_path: Path,
    points: list[TracePoint],
    extra_columns: dict[str, list[float]] | None = None,
) -> None:
    """Write one trace file: `TRACE_COLUMNS` first, then the solver's own raw columns.

    A missing quality is written as an empty cell.
    """
    trace = pd.DataFrame([asdict(point) for point in points], columns=list(TRACE_COLUMNS))
    for name, values in (extra_columns or {}).items():
        if name in TRACE_COLUMNS:
            raise ValueError(f"extra trace column {name!r} would shadow a required one")
        if len(values) != len(points):
            raise ValueError(f"extra trace column {name!r} has {len(values)} values for {len(points)} points")
        trace[name] = values
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace.to_csv(trace_path, index=False)


def read_trace(trace_path: Path) -> pd.DataFrame:
    """Load one trace file, and check it carries the columns every task may rely on."""
    trace = pd.read_csv(trace_path)
    missing = [column for column in TRACE_COLUMNS if column not in trace.columns]
    if missing:
        raise ValueError(f"{trace_path} is not a trace: it has no {', '.join(missing)} column(s)")
    return trace


@dataclass(frozen=True)
class SolverRun:
    """One solver's attempt at one instance."""

    instance: str
    solver: str
    status: SolverStatus
    censored: bool
    wall_runtime_sec: float
    time_budget_sec: float
    # What the solver claims it spent, excluding startup and model reading.
    solver_reported_time_sec: float | None
    # Solver-specific scalars, e.g. a final energy for a QUBO solver.
    # The keys allowed are the solver's `metric_names`.
    metrics: dict[str, float]
    # None for a TERMINAL solver. A trace is variable-length, so it goes in its
    # own file rather than a CSV cell.
    trace_path: str | None
    # A plugin sets these to the path it was handed. The stage rewrites them
    # relative to the run directory, so a finished run can move between machines.
    log_path: str

    def to_row(self, metric_names: tuple[str, ...]) -> dict[str, object]:
        """One CSV row, with a `metric_<name>` column per declared metric.

        Takes `metric_names` rather than reading `self.metrics`, because shards
        write separate files.
        """
        row = asdict(self)
        row["status"] = self.status.value
        measured = row.pop("metrics")
        for name in metric_names:
            row[f"metric_{name}"] = measured.get(name)
        return row


def run_columns(metric_names: tuple[str, ...]) -> list[str]:
    """The runs.csv header for a solver that declares `metric_names`."""
    return [
        "instance",
        "solver",
        "status",
        "censored",
        "wall_runtime_sec",
        "time_budget_sec",
        "solver_reported_time_sec",
        "trace_path",
        "log_path",
        *(f"metric_{name}" for name in metric_names),
    ]


@runtime_checkable
class SolverRunner(Protocol):
    """Run one instance under a time budget and report what happened. Never raises: a failed
    solve is an ERROR row."""

    name: str
    # Checked against the dataset's problem type when the config loads.
    problem_types: frozenset[str]
    produces: Observation
    # The keys `metrics` may carry. Fixes the CSV header across shards.
    metric_names: tuple[str, ...]

    def precheck(self) -> None:
        """Raise if this solver cannot run here. Called when the config loads, before any output exists."""
        ...

    def describe_version(self) -> dict[str, str]:
        """What identifies the build that produced these runs."""
        ...

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun: ...

    # Optional:
    #   refusal(instance_path) -> str | None   why the solver cannot run an instance; the
    #                                          prediction service asks before predicting.
    #   quality: {"normalization", "description"}   what a TRACE solver's quality means,
    #                                          copied into exported model bundles.


class RunRecorder:
    """One solve's log and wall clock, and the SolverRun it ends in."""

    def __init__(self, solver: str, instance_path: Path, time_budget_sec: float, log_path: Path) -> None:
        self.solver = solver
        self.instance_path = instance_path
        self.time_budget_sec = time_budget_sec
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("")
        self.start = time.perf_counter()

    def note(self, message: str) -> None:
        with self.log_path.open("a") as handle:
            handle.write(f"[{self.solver}] {message}\n")

    def run(
        self,
        status: SolverStatus,
        metrics: dict[str, float] | None = None,
        trace_path: Path | None = None,
        solver_reported_time_sec: float | None = None,
    ) -> SolverRun:
        return SolverRun(
            instance=self.instance_path.name,
            solver=self.solver,
            status=status,
            censored=status.is_censored,
            wall_runtime_sec=time.perf_counter() - self.start,
            time_budget_sec=self.time_budget_sec,
            solver_reported_time_sec=solver_reported_time_sec,
            metrics=metrics or {},
            trace_path=str(trace_path) if trace_path else None,
            log_path=str(self.log_path),
        )


# Per-run settings in a [[solvers]] section; everything else goes to the constructor.
RUN_PARAMETERS = frozenset({"time_budget_sec", "threads"})


def constructor_params(params: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if key not in RUN_PARAMETERS}
