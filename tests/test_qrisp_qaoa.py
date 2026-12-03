"""The Qrisp QAOA solver, on instances small enough to simulate in a few seconds.

Skipped when Qrisp is not installed; it needs no licence, so `make test` should run it.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qrisp")

from bench.core.solvers import TRACE_COLUMNS, SolverStatus
from bench.plugins.datasets.qubo_synthetic import generate_instance
from bench.plugins.problems.qubo import energies
from bench.plugins.solvers.qrisp_qaoa import QrispQaoaRunner


@pytest.fixture
def instance_path(tmp_path):
    # 12 qubits, not fewer: that is where Qrisp's simulator switches to its parallel
    # kernels, which segfaulted beside xgboost's OpenMP until the solver pinned Numba's
    # threading layer. A smaller instance would not notice a regression.
    path = tmp_path / "maxcut_n12_000.npy"
    np.save(path, generate_instance(path.name))
    return path


def test_qrisp_evaluates_exactly_x_transpose_q_x():
    from qrisp.qaoa import create_QUBO_cl_cost_function

    matrix = generate_instance("random_n04_001.npy")
    qrisp_cost_function = create_QUBO_cl_cost_function(matrix)

    for bits in itertools.product("01", repeat=4):
        bitstring = "".join(bits)
        vector = np.array([[int(bit) for bit in bitstring]])
        assert qrisp_cost_function({bitstring: 1.0}) == pytest.approx(energies(vector, matrix)[0])


def solve_completed(instance_path, tmp_path):
    runner = QrispQaoaRunner(depth=1, max_iterations=6, shots=128, seed=7)
    trace_path = tmp_path / "traces" / f"{instance_path.name}.csv"
    log_path = tmp_path / "logs" / f"{instance_path.name}.log"

    run = runner.solve(
        instance_path=instance_path,
        time_budget_sec=300,
        threads=1,
        log_path=log_path,
        trace_path=trace_path,
    )
    assert run.status is SolverStatus.COMPLETED, log_path.read_text()
    return run, pd.read_csv(trace_path), trace_path


def test_a_completed_solve_writes_a_trace_of_its_evaluations(instance_path, tmp_path):
    run, trace, trace_path = solve_completed(instance_path, tmp_path)

    assert not run.censored
    assert list(trace.columns) == [*TRACE_COLUMNS, "best_in_batch_energy", "expected_energy"]
    assert 1 <= len(trace) <= 6
    assert trace["step"].tolist() == list(range(1, len(trace) + 1))
    assert run.metrics["evaluations"] == len(trace)
    assert run.metrics["optimum_energy"] <= run.metrics["best_energy"]
    assert not trace_path.with_name(trace_path.name + ".partial").exists()

    quality = trace["quality"].to_numpy(dtype=float)
    if np.isfinite(quality).any():
        assert np.all(np.diff(quality) >= 0)
        assert 0.0 <= quality.min() and quality.max() <= 1.0 + 1e-9


def test_the_expectation_quality_is_measured_against_the_exact_optimum(instance_path, tmp_path):
    run, trace, _ = solve_completed(instance_path, tmp_path)

    matrix = generate_instance(instance_path.name)
    optimum = energies(np.array(list(itertools.product((0, 1), repeat=12))), matrix).min()
    assert run.metrics["optimum_energy"] == pytest.approx(optimum)
    assert run.metrics["optimum_energy"] <= run.metrics["best_energy"]

    # Recomputed from the raw column the trace keeps.
    uniform = run.metrics["uniform_expected_energy"]
    best_expected = np.minimum.accumulate(np.minimum(trace["expected_energy"].to_numpy(), uniform))
    assert np.allclose(trace["quality"], (uniform - best_expected) / (uniform - optimum))


def test_an_instance_that_broke_qrisps_parameter_binding_solves(tmp_path):
    # QAOAProblem.run fails on this instance at its first evaluation: Qrisp's compiler
    # hides the symbolic angle inside a composite gate that binding skips. The solver's
    # own loop builds numeric circuits and must not be affected.
    path = tmp_path / "random_n08_002.npy"
    np.save(path, generate_instance(path.name))

    run = QrispQaoaRunner(max_iterations=5, shots=32).solve(
        instance_path=path,
        time_budget_sec=300,
        threads=1,
        log_path=tmp_path / "binding.log",
        trace_path=tmp_path / "binding.csv",
    )

    assert run.status is SolverStatus.COMPLETED, (tmp_path / "binding.log").read_text()
    assert run.metrics["evaluations"] == 5


def test_the_time_budget_terminates_the_child_and_censors(instance_path, tmp_path):
    runner = QrispQaoaRunner(max_iterations=10_000, shots=64)

    run = runner.solve(
        instance_path=instance_path,
        # Shorter than it takes the child to import Qrisp.
        time_budget_sec=0.5,
        threads=1,
        log_path=tmp_path / "budget.log",
        trace_path=tmp_path / "budget.csv",
    )

    assert run.status is SolverStatus.TIME_LIMIT
    assert run.censored
    assert (tmp_path / "budget.csv").is_file()


def test_an_unreadable_instance_is_an_error_row_not_an_exception(tmp_path):
    broken = tmp_path / "broken.npy"
    broken.write_text("not a matrix")

    run = QrispQaoaRunner().solve(
        instance_path=broken,
        time_budget_sec=10,
        threads=1,
        log_path=tmp_path / "broken.log",
        trace_path=tmp_path / "broken.csv",
    )

    assert run.status is SolverStatus.ERROR
