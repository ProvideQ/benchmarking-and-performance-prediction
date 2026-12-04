"""A toy solver that writes a computed anytime trace, to run the anytime-curve task in seconds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from bench.core.registry import SOLVERS
from bench.core.solvers import Observation, RunRecorder, SolverRun, SolverStatus, TracePoint, write_trace


@SOLVERS.register
class ToyAnytimeSolverRunner:
    """Traces a noisy power law whose shape is derived from the instance."""

    name = "toy_anytime_solver"
    problem_types = frozenset({"toy"})
    produces = Observation.TRACE
    metric_names = ("final_quality",)

    def __init__(self, steps: int = 30) -> None:
        self.steps = steps

    def precheck(self) -> None:
        """Always available."""

    def describe_version(self) -> dict[str, str]:
        return {"toy_anytime_solver": "1"}

    def _quality_series(self, payload: dict) -> np.ndarray | None:
        """Returns the best-so-far quality per step, or None for about one instance in ten."""
        digest = hashlib.sha256(payload["name"].encode()).digest()
        if digest[4] % 10 == 0:
            return None

        ceiling = 1.0 - 0.6 * payload["hardness"]
        decay_exponent = 0.3 + 1.5 * (1.0 - (payload["size"] - 10) / 90.0)
        gap_amplitude = 0.9 * ceiling

        steps = np.arange(1, self.steps + 1, dtype=float)
        noise = np.random.default_rng(int.from_bytes(digest[:8], "big")).normal(0.0, 0.01, size=self.steps)
        raw = ceiling - gap_amplitude * steps ** (-decay_exponent) + noise
        return np.maximum.accumulate(np.clip(raw, 0.0, 1.0))

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path,
    ) -> SolverRun:
        recorder = RunRecorder(self.name, instance_path, time_budget_sec, log_path)
        try:
            payload = json.loads(instance_path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            recorder.note(f"could not read the instance: {error}")
            return recorder.run(SolverStatus.ERROR)

        quality = self._quality_series(payload)
        if quality is None:
            quality = np.full(self.steps, np.nan)
        write_trace(
            trace_path,
            [
                TracePoint(step=step, elapsed_sec=0.0, quality=float(value))
                for step, value in enumerate(quality, start=1)
            ],
        )
        recorder.note(
            f"instance={payload['name']} size={payload['size']} hardness={payload['hardness']:.3f} steps={self.steps}"
        )
        recorder.note(f"stopped: {SolverStatus.COMPLETED.value}")
        metrics = {"final_quality": float(quality[-1])} if np.isfinite(quality[-1]) else {}
        # a used-up step budget is completion, not censoring
        return recorder.run(SolverStatus.COMPLETED, metrics, trace_path)
