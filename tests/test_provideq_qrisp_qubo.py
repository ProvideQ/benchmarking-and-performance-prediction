"""The ProvideQ Qrisp solver plugin: what it refuses, and -- where a toolbox-server
checkout with its Qrisp venv is available -- a real run of ProvideQ's script.

The real run is skipped unless PROVIDEQ_TOOLBOX_SERVER_DIR points at a checkout whose
solvers/qrisp/qubo/qaoa.py (under toolbox/ in multi-module checkouts) accepts --trace-file.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from bench.core.solvers import SolverStatus, read_trace
from bench.plugins.solvers.provideq_qrisp_qubo import (
    QRISP_PYTHON_VARIABLE,
    TOOLBOX_SERVER_DIR_VARIABLE,
    ProvideqQrispQuboRunner,
    provideq_script,
    qrisp_python,
)

PROVIDEQ_EXAMPLE = Path(__file__).parent / "data" / "provideq_qubo.lp"


def solve(tmp_path: Path, instance_path: Path, runner=None):
    runner = runner or ProvideqQrispQuboRunner(size_gate=4)
    return runner.solve(
        instance_path,
        time_budget_sec=300.0,
        threads=1,
        log_path=tmp_path / "logs" / f"{instance_path.name}.log",
        trace_path=tmp_path / "traces" / f"{instance_path.name}.csv",
    )


@pytest.fixture
def toolbox_checkout(monkeypatch, tmp_path):
    """A fake checkout, enough to get past the environment checks."""
    monkeypatch.setenv(TOOLBOX_SERVER_DIR_VARIABLE, str(tmp_path / "toolbox-server"))


def test_a_non_square_variable_count_is_an_error_row(tmp_path, toolbox_checkout):
    instance = tmp_path / "five.npy"
    np.save(instance, np.eye(5))

    run = solve(tmp_path, instance)

    assert run.status is SolverStatus.ERROR
    assert "not a square" in Path(run.log_path).read_text()


def test_more_cities_than_the_size_gate_is_an_error_row(tmp_path, toolbox_checkout):
    instance = tmp_path / "nine.npy"
    np.save(instance, np.eye(9))

    run = solve(tmp_path, instance, ProvideqQrispQuboRunner(size_gate=2))

    assert run.status is SolverStatus.ERROR
    assert "size gate" in Path(run.log_path).read_text()


def test_linear_terms_the_script_cannot_see_are_refused(tmp_path, toolbox_checkout):
    instance = tmp_path / "linear.lp"
    instance.write_text("Minimize\n obj: 3 x1 + [ x1 * x2 + x3 * x4 ] / 2\nSubject To\nBinary\nx1 x2 x3 x4\nEnd\n")

    run = solve(tmp_path, instance)

    assert run.status is SolverStatus.ERROR
    assert "outside the quadratic bracket" in Path(run.log_path).read_text()


@pytest.mark.parametrize("module", ["toolbox", "."], ids=["toolbox-module", "flat-checkout"])
def test_the_script_and_venv_are_found_in_either_checkout_layout(tmp_path, monkeypatch, module):
    checkout = tmp_path / "toolbox-server"
    module_dir = checkout / module
    script = module_dir / "solvers" / "qrisp" / "qubo" / "qaoa.py"
    python = module_dir / "venv" / "solvers_qrisp_qubo" / "bin" / "python"
    for path in (script, python):
        path.parent.mkdir(parents=True)
        path.write_text("")
    monkeypatch.setenv(TOOLBOX_SERVER_DIR_VARIABLE, str(checkout))
    monkeypatch.delenv(QRISP_PYTHON_VARIABLE, raising=False)

    assert provideq_script(checkout).resolve() == script.resolve()
    assert qrisp_python(checkout).resolve() == python.resolve()
    ProvideqQrispQuboRunner().precheck()
    assert "provideq_qrisp_script_sha256" in ProvideqQrispQuboRunner().describe_version()


def test_refusal_names_what_the_script_cannot_run(tmp_path):
    runner = ProvideqQrispQuboRunner(size_gate=4)
    non_square = tmp_path / "three.lp"
    non_square.write_text("Minimize\n obj: [ x1 * x2 + x2 * x3 ] / 2\nSubject To\nBinary\n x1 x2 x3\nEnd\n")

    assert runner.refusal(PROVIDEQ_EXAMPLE) is None
    assert "not a square" in runner.refusal(non_square)


def test_without_a_checkout_it_reports_rather_than_raises(tmp_path, monkeypatch):
    monkeypatch.delenv(TOOLBOX_SERVER_DIR_VARIABLE, raising=False)

    run = solve(tmp_path, PROVIDEQ_EXAMPLE)

    assert run.status is SolverStatus.ERROR
    with pytest.raises(RuntimeError):
        ProvideqQrispQuboRunner().precheck()


@pytest.mark.skipif(
    not os.environ.get(TOOLBOX_SERVER_DIR_VARIABLE)
    or not qrisp_python(Path(os.environ.get(TOOLBOX_SERVER_DIR_VARIABLE, "."))).is_file(),
    reason=f"{TOOLBOX_SERVER_DIR_VARIABLE} does not point at a toolbox-server with its Qrisp venv",
)
def test_a_real_run_of_the_provideq_script_yields_a_quality_trace(tmp_path):
    runner = ProvideqQrispQuboRunner(size_gate=4)
    runner.precheck()
    assert "provideq_qrisp_script_sha256" in runner.describe_version()

    run = solve(tmp_path, PROVIDEQ_EXAMPLE, runner)

    assert run.status is SolverStatus.COMPLETED, Path(run.log_path).read_text()
    trace = read_trace(Path(run.trace_path))
    assert len(trace) == run.metrics["evaluations"] > 0
    quality = trace["quality"].to_numpy(dtype=float)
    assert np.all((quality >= -1e-9) & (quality <= 1 + 1e-9))
    assert np.all(np.diff(quality) >= -1e-12), "quality is the best so far"
    # The script's energies are the matrix's: the best it sampled cannot beat the optimum.
    assert run.metrics["best_energy"] >= run.metrics["optimum_energy"] - 1e-9
