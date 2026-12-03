"""QAOA on a QUBO with Qrisp's simulator, one trace step per circuit evaluation.

COBYLA optimizes the angles from uniformly random ones. Each step logs the best energy among
its measured bitstrings and the expected energy, which is what COBYLA minimizes; the quality
per step is `bench.plugins.problems.qubo.anytime_quality`. The x-axis is the step, not the wall
clock, so traces are valid on any machine.

The QAOA loop is written out instead of calling `QAOAProblem.run`: on some instances Qrisp
0.9.8's compiler hides the symbolic angle inside a composite gate that parameter binding
skips, and every evaluation fails. The loop builds the circuit with numeric angles at each
step and otherwise does what `run` does for `init_type="random"`.

The solve runs in a spawned child, because an exception inside COBYLA's Fortran callback
aborts the interpreter instead of propagating. The parent enforces the time budget by
terminating the child and keeps the steps it flushed.

    COMPLETED   the optimizer converged or used its iteration budget (not censored)
    TIME_LIMIT  terminated at time_budget_sec; the partial trace is kept
    ERROR       the instance would not load, or the child failed; see the log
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

# Seconds a terminated child gets to exit before it is killed outright.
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
    """The variational loop, run in the child process. Module-level so spawn can import it.

    Sends the child's stdout and stderr to the instance's log at the file-descriptor
    level, so Qrisp's progress output and a fatal-error dump both land there rather
    than in the shard's console.
    """
    log_descriptor = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.dup2(log_descriptor, 1)
    os.dup2(log_descriptor, 2)

    # Must happen before Qrisp simulates anything. Importing `plugins` imports xgboost,
    # which loads its own OpenMP runtime. Numba, which runs Qrisp's parallel measurement
    # kernels, then picks its OpenMP threading layer. From about 12 qubits up, the two
    # corrupt each other's memory and the child segfaults inside Qrisp's simulator,
    # deterministically. Numba's own workqueue layer shares nothing with OpenMP.
    import numba

    numba.config.THREADING_LAYER = "workqueue"

    # numpy 2 on Apple's Accelerate raises spurious floating-point flags inside matmul (the
    # probabilities match an independent state-vector simulation to 5e-8). Left in, they bury
    # each instance's log.
    warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

    from qrisp import QuantumArray, QuantumVariable, h
    from qrisp.qaoa import RX_mixer, create_QUBO_cl_cost_function, create_QUBO_cost_operator
    from scipy.optimize import minimize

    qubo_matrix = load_qubo_matrix(Path(instance_path))
    num_variables = qubo_matrix.shape[0]
    qrisp_cost_function = create_QUBO_cl_cost_function(qubo_matrix)
    cost_operator = create_QUBO_cost_operator(qubo_matrix)

    # Qrisp draws its measurement samples from numpy's global generator, and the initial
    # angles below come from it too, so this seeds the whole run.
    np.random.seed(seed)

    with open(partial_trace_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(RAW_TRACE_COLUMNS)
        start = time.perf_counter()
        step = 0

        def evaluate_angles(angles: np.ndarray) -> float:
            """One circuit evaluation: prepare the QAOA state at these angles, measure, log."""
            nonlocal step
            step += 1

            quantum_argument = QuantumArray(qtype=QuantumVariable(1), shape=num_variables)
            h(quantum_argument)
            # angles = [gamma_0 .. gamma_{depth-1}, beta_0 .. beta_{depth-1}], Qrisp's order.
            for layer in range(depth):
                cost_operator(quantum_argument, angles[layer])
                RX_mixer(quantum_argument, angles[layer + depth])
            counts = quantum_argument.get_measurement(shots=shots)

            # Keys are Qrisp outcome arrays of '0'/'1', with the i-th entry as x_i --
            # the order Qrisp's own cost function reads them in.
            bitstrings = np.array([[int(bit) for bit in outcome] for outcome in counts])
            best_in_batch = float(energies(bitstrings, qubo_matrix).min())
            expected_energy = float(qrisp_cost_function(counts))
            writer.writerow([step, time.perf_counter() - start, best_in_batch, expected_energy])
            handle.flush()
            return expected_energy

        # As QAOAProblem.run with init_type="random": uniform on [0, pi/2] per angle.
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
        # Looked up rather than imported: importing Qrisp takes seconds, and every stage
        # loads the experiment.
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
        """Never raises: a failed solve is an ERROR row.

        `threads` is not enforced. The label is counted in steps, so contention between
        concurrent solves slows the run down without changing what it measures.
        """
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
        """Run the loop in a spawned child under the budget; say how it ended."""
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
