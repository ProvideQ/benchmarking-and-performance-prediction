"""QAOA on a QUBO with Qrisp's simulator, one trace step per circuit evaluation.

COBYLA optimizes the angles in a spawned child, which is terminated at the time budget.
"""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import multiprocessing
import os
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

from bench.core.registry import SOLVERS
from bench.core.solvers import Observation, RunRecorder, SolverRun, SolverStatus
from bench.plugins.problems.qubo import energies, load_qubo_matrix
from bench.plugins.solvers.qubo_trace import (
    QUBO_QUALITY,
    QUBO_TRACE_METRIC_NAMES,
    RAW_TRACE_COLUMNS,
    finish_qubo_run,
)

# Seconds a terminated child gets before it is killed.
TERMINATE_GRACE_SEC = 10.0


def run_qaoa_in_child(
    instance_path: str,
    partial_trace_path: str,
    log_path: str,
    depth: int,
    max_iterations: int,
    shots: int,
    seed: int,
) -> None:
    """Runs the variational loop in the child process, logging to `log_path`."""
    log_descriptor = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.dup2(log_descriptor, 1)
    os.dup2(log_descriptor, 2)

    # before any simulation: Numba's OpenMP layer segfaults Qrisp beside xgboost's OpenMP
    import numba

    numba.config.THREADING_LAYER = "workqueue"

    # silence spurious floating-point flags of numpy 2 matmul on Apple's Accelerate
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

    from qrisp import QuantumArray, QuantumVariable, h
    from qrisp.qaoa import RX_mixer, create_QUBO_cl_cost_function, create_QUBO_cost_operator
    from scipy.optimize import minimize

    qubo_matrix = load_qubo_matrix(Path(instance_path))
    num_variables = qubo_matrix.shape[0]
    qrisp_cost_function = create_QUBO_cl_cost_function(qubo_matrix)
    cost_operator = create_QUBO_cost_operator(qubo_matrix)

    # Qrisp samples from numpy's global generator, so this seeds the whole run
    np.random.seed(seed)

    with open(partial_trace_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RAW_TRACE_COLUMNS)
        start = time.perf_counter()
        step = 0

        def evaluate_angles(angles: np.ndarray) -> float:
            """Prepares the QAOA state at these angles, measures it and logs one step."""
            nonlocal step
            step += 1

            quantum_argument = QuantumArray(qtype=QuantumVariable(1), shape=num_variables)
            h(quantum_argument)
            # angles = [gamma_0 .. gamma_{depth-1}, beta_0 .. beta_{depth-1}], Qrisp's order.
            for layer in range(depth):
                cost_operator(quantum_argument, angles[layer])
                RX_mixer(quantum_argument, angles[layer + depth])
            counts = quantum_argument.get_measurement(shots=shots)

            # the i-th entry of an outcome is x_i, as in Qrisp's cost function
            bitstrings = np.array([[int(bit) for bit in outcome] for outcome in counts])
            best_in_batch = float(energies(bitstrings, qubo_matrix).min())
            expected_energy = float(qrisp_cost_function(counts))
            writer.writerow([step, time.perf_counter() - start, best_in_batch, expected_energy])
            handle.flush()
            return expected_energy

        # uniform on [0, pi/2], as QAOAProblem.run with init_type="random"
        initial_angles = np.random.rand(2 * depth) * np.pi / 2
        minimize(
            evaluate_angles,
            initial_angles,
            method="COBYLA",
            options={"maxiter": max_iterations},
        )


@SOLVERS.register
class QrispQaoaRunner:
    """QAOA through Qrisp's simulator, one child process per instance."""

    name = "qrisp_qaoa"
    problem_types = frozenset({"qubo"})
    produces = Observation.TRACE
    metric_names = QUBO_TRACE_METRIC_NAMES
    quality = QUBO_QUALITY

    def __init__(
        self,
        depth: int = 1,
        max_iterations: int = 50,
        shots: int = 5000,
        seed: int = 1234,
    ) -> None:
        self.depth = depth
        self.max_iterations = max_iterations
        self.shots = shots
        self.seed = seed

    def precheck(self) -> None:
        # not imported: importing Qrisp takes seconds
        if importlib.util.find_spec("qrisp") is None:
            raise ModuleNotFoundError("Qrisp is not installed in this environment. `uv sync --extra train`.")

    def describe_version(self) -> dict[str, str]:
        try:
            return {"qrisp": importlib.metadata.version("qrisp")}
        except importlib.metadata.PackageNotFoundError:
            return {}

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path,
    ) -> SolverRun:
        """Solves one instance, returning an ERROR run instead of raising."""
        recorder = RunRecorder(self.name, instance_path, time_budget_sec, log_path)
        recorder.note(
            f"instance={instance_path.name} depth={self.depth} max_iterations={self.max_iterations} "
            f"shots={self.shots} seed={self.seed} time_budget_sec={time_budget_sec:g}"
        )
        try:
            qubo_matrix = load_qubo_matrix(instance_path)
        except (OSError, ValueError) as error:
            recorder.note(f"could not read the instance: {error}")
            return recorder.run(SolverStatus.ERROR)

        trace_path.parent.mkdir(parents=True, exist_ok=True)
        raw_trace_path = trace_path.with_name(trace_path.name + ".partial")
        raw_trace_path.unlink(missing_ok=True)
        status = self._run_child(instance_path, raw_trace_path, log_path, time_budget_sec, recorder.note)
        return finish_qubo_run(recorder, status, raw_trace_path, trace_path, qubo_matrix)

    def _run_child(
        self,
        instance_path: Path,
        partial_trace_path: Path,
        log_path: Path,
        time_budget_sec: float,
        note: Callable[[str], None],
    ) -> SolverStatus:
        """Runs the loop in a spawned child under the budget and returns how it ended."""
        context = multiprocessing.get_context("spawn")
        child = context.Process(
            target=run_qaoa_in_child,
            name=f"qrisp_qaoa[{instance_path.name}]",
            args=(
                str(instance_path),
                str(partial_trace_path),
                str(log_path),
                self.depth,
                self.max_iterations,
                self.shots,
                self.seed,
            ),
        )
        child.start()
        child.join(timeout=time_budget_sec)

        if child.is_alive():
            child.terminate()
            child.join(timeout=TERMINATE_GRACE_SEC)
            if child.is_alive():
                child.kill()
                child.join()
            note(f"terminated at the {time_budget_sec:g}s time budget")
            return SolverStatus.TIME_LIMIT

        if child.exitcode != 0:
            note(f"the QAOA child process failed with exit code {child.exitcode}")
            return SolverStatus.ERROR
        return SolverStatus.COMPLETED
