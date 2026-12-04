"""The solver runner protocol and the run records it reports."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import pandas as pd


class Observation(str, Enum):
    """What a solver run yields; a task declares which kind it needs."""

    # one end state: a runtime and a status
    TERMINAL = "terminal"
    # a quality-vs-budget trajectory in its own file
    TRACE = "trace"


class SolverStatus(str, Enum):
    """Why the solver stopped."""

    OPTIMAL = "optimal"
    # stopped at its own limit, e.g. an iteration budget; not censored
    COMPLETED = "completed"
    TIME_LIMIT = "time_limit"
    ERROR = "error"

    @property
    def is_censored(self) -> bool:
        """Returns True when the run hit the time limit, so its runtime is only a lower bound."""
        return self is SolverStatus.TIME_LIMIT


@dataclass(frozen=True)
class TracePoint:
    """One point on a solver's quality-vs-budget trajectory.

    `step` counts solver work units from 1 (QAOA: one circuit evaluation). `quality` is the best
    so far (non-decreasing, higher is better, solver's own scale), NaN if undefined.
    """

    step: int
    elapsed_sec: float
    quality: float


# leading columns of a trace CSV, one row per step; a solver may append raw columns
TRACE_COLUMNS: tuple[str, ...] = ("step", "elapsed_sec", "quality")


def write_trace(
    trace_path: Path,
    points: list[TracePoint],
    extra_columns: dict[str, list[float]] | None = None,
) -> None:
    """Writes one trace file: `TRACE_COLUMNS` first, then the solver's own raw columns."""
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
    """Loads one trace file and checks it has `TRACE_COLUMNS`."""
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
    # solver's own time, excluding startup and model reading
    solver_reported_time_sec: float | None
    # solver-specific scalars keyed by the solver's `metric_names`
    metrics: dict[str, float]
    # None for a TERMINAL solver
    trace_path: str | None
    # the plugin sets the path it was handed; the stage makes it run-relative
    log_path: str

    def to_row(self, metric_names: tuple[str, ...]) -> dict[str, object]:
        """Returns one CSV row with a `metric_<name>` column per declared metric."""
        row = asdict(self)
        row["status"] = self.status.value
        measured = row.pop("metrics")
        for name in metric_names:
            row[f"metric_{name}"] = measured.get(name)
        return row


def run_columns(metric_names: tuple[str, ...]) -> list[str]:
    """Returns the runs.csv header for a solver that declares `metric_names`."""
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
    """Runs one instance under a time budget and reports what happened.

    Never raises: a failed solve is an ERROR row.
    """

    name: str
    # checked against the dataset's problem type at config load
    problem_types: frozenset[str]
    produces: Observation
    # keys `metrics` may carry; fixes the CSV header across shards
    metric_names: tuple[str, ...]

    def precheck(self) -> None:
        """Raises if this solver cannot run here; called at config load."""
        ...

    def describe_version(self) -> dict[str, str]:
        """Returns what identifies the build that produced these runs."""
        ...

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun: ...

    # optional: refusal(instance_path) -> str | None, why an instance cannot be run
    # optional: quality = {"normalization", "description"} for a TRACE solver, copied into bundles


class RunRecorder:
    """Records one solve's log and wall clock and builds its SolverRun."""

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


# per-run [[solvers]] keys; the rest go to the constructor
RUN_PARAMETERS = frozenset({"time_budget_sec", "threads"})


def constructor_params(params: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if key not in RUN_PARAMETERS}
