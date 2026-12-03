"""A solver that sleeps for a time it computes, and censors past the budget."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from bench.core.registry import SOLVERS
from bench.core.solvers import Observation, RunRecorder, SolverRun, SolverStatus


@SOLVERS.register
class ToySolverRunner:
    """Sleep for a deterministic time derived from the instance."""

    name = "toy_solver"
    problem_types = frozenset({"toy"})
    produces = Observation.TERMINAL
    metric_names = ("difficulty_score", "iterations")

    def __init__(self, time_scale: float = 0.01) -> None:
        self.time_scale = time_scale

    def precheck(self) -> None:
        """Nothing to check: this solver is pure Python and always available."""

    def describe_version(self) -> dict[str, str]:
        return {"toy_solver": "1"}

    def _intended_runtime_sec(self, payload: dict) -> float:
        """What this instance takes.

        Learnable by construction: runtime rises with size and hardness. The jitter is
        seeded from the instance name, so it is noise across instances but reproducible
        across runs.
        """
        digest = hashlib.sha256(payload["name"].encode()).digest()
        jitter = 0.9 + 0.2 * (digest[3] / 255.0)
        return payload["size"] * (1.0 + 8.0 * payload["hardness"]) * self.time_scale * jitter

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path | None,
    ) -> SolverRun:
        recorder = RunRecorder(self.name, instance_path, time_budget_sec, log_path)
        try:
            payload = json.loads(instance_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            recorder.note(f"could not read the instance: {error}")
            return recorder.run(SolverStatus.ERROR)

        intended = self._intended_runtime_sec(payload)
        # Stops at the budget and reports why, as a real solver does.
        if intended >= time_budget_sec:
            time.sleep(time_budget_sec)
            status = SolverStatus.TIME_LIMIT
        else:
            time.sleep(intended)
            status = SolverStatus.OPTIMAL

        recorder.note(
            f"instance={payload['name']} size={payload['size']} hardness={payload['hardness']:.3f} "
            f"budget={time_budget_sec:g}s threads={threads}"
        )
        recorder.note(f"stopped: {status.value}")
        metrics = {"difficulty_score": payload["hardness"], "iterations": float(payload["size"])}
        return recorder.run(status, metrics, solver_reported_time_sec=min(intended, time_budget_sec))
