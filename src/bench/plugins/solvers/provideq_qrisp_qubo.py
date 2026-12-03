"""ProvideQ's own Qrisp QAOA solver, run as toolbox-server runs it.

A model predicts only the solver it was trained on, and ProvideQ's QrispQuboSolver is a
different program from `qrisp_qaoa`. This plugin runs its script, `solvers/qrisp/qubo/qaoa.py`
of a toolbox-server checkout (under `toolbox/` in multi-module checkouts), in the toolbox's
venv with `--trace-file`. The script's SHA-256 and the checkout's commit identify the solver.

    PROVIDEQ_TOOLBOX_SERVER_DIR   the toolbox-server checkout
    PROVIDEQ_QRISP_PYTHON         its interpreter; default <module>/venv/solvers_qrisp_qubo/bin/python

The script needs n = k² with k <= size_gate (it starts from a superposition of k-city
permutations) and reads only the LP's quadratic bracket, so `refusal()` rejects other
instances. It takes no seed, and its COBYLA can restart mid-trace; the quality is the best
so far either way.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

from bench.core.registry import SOLVERS
from bench.core.solvers import Observation, RunRecorder, SolverRun, SolverStatus
from bench.plugins.problems.qubo import load_qubo_matrix
from bench.plugins.problems.qubo_lp import LpQubo, parse_qubo_lp, write_qubo_lp
from bench.plugins.solvers.qubo_trace import (
    QUBO_QUALITY,
    QUBO_TRACE_METRIC_NAMES,
    finish_qubo_run,
)

TOOLBOX_SERVER_DIR_VARIABLE = "PROVIDEQ_TOOLBOX_SERVER_DIR"
QRISP_PYTHON_VARIABLE = "PROVIDEQ_QRISP_PYTHON"
# Relative to the server module, as its application.properties and install script name them.
SCRIPT_RELATIVE_PATH = Path("solvers/qrisp/qubo/qaoa.py")
DEFAULT_VENV_PYTHON = Path("venv/solvers_qrisp_qubo/bin/python")
# The server module of a multi-module checkout; older checkouts are the module themselves.
SERVER_MODULE_DIR = Path("toolbox")


def toolbox_server_dir() -> Path | None:
    configured = os.environ.get(TOOLBOX_SERVER_DIR_VARIABLE)
    return Path(configured) if configured else None


def server_module_dir(checkout: Path) -> Path:
    """Where the solvers and their venvs live: `toolbox/` if the checkout has one."""
    module = checkout / SERVER_MODULE_DIR
    return module if module.is_dir() else checkout


def provideq_script(checkout: Path) -> Path:
    return server_module_dir(checkout) / SCRIPT_RELATIVE_PATH


def lp_text_of(instance_path: Path) -> str:
    """The instance as the LP text ProvideQ's script reads; `.npy` matrices are written out."""
    if instance_path.suffix.lower() == ".lp":
        return instance_path.read_text()
    return write_qubo_lp(load_qubo_matrix(instance_path))


def qrisp_python(checkout: Path) -> Path:
    configured = os.environ.get(QRISP_PYTHON_VARIABLE)
    return Path(configured) if configured else server_module_dir(checkout) / DEFAULT_VENV_PYTHON


@SOLVERS.register
class ProvideqQrispQuboRunner:
    """ProvideQ's `QrispQuboSolver` script, one subprocess per instance."""

    name = "provideq_qrisp_qubo"
    problem_types = frozenset({"qubo"})
    produces = Observation.TRACE
    metric_names = QUBO_TRACE_METRIC_NAMES
    quality = QUBO_QUALITY

    def __init__(self, size_gate: int = 4) -> None:
        # ProvideQ's "Max Number of Variables" setting: the largest k for n = k².
        self.size_gate = size_gate

    def precheck(self) -> None:
        checkout = toolbox_server_dir()
        if checkout is None:
            raise RuntimeError(f"{TOOLBOX_SERVER_DIR_VARIABLE} is not set; point it at a toolbox-server checkout.")
        if not provideq_script(checkout).is_file():
            raise FileNotFoundError(f"no ProvideQ Qrisp solver at {provideq_script(checkout)}")
        if not qrisp_python(checkout).is_file():
            raise FileNotFoundError(
                f"no interpreter at {qrisp_python(checkout)}; run toolbox-server's "
                f"scripts/install-python-dependencies.py or set {QRISP_PYTHON_VARIABLE}."
            )

    def describe_version(self) -> dict[str, str]:
        checkout = toolbox_server_dir()
        if checkout is None or not provideq_script(checkout).is_file():
            return {}
        version = {
            "provideq_qrisp_script_sha256": hashlib.sha256(provideq_script(checkout).read_bytes()).hexdigest(),
        }
        commit = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if commit.returncode == 0:
            version["toolbox_server_commit"] = commit.stdout.strip()
        return version

    def solve(
        self,
        instance_path: Path,
        time_budget_sec: float,
        threads: int,
        log_path: Path,
        trace_path: Path,
    ) -> SolverRun:
        """Never raises: a failed solve is an ERROR row. `threads` is not enforced."""
        recorder = RunRecorder(self.name, instance_path, time_budget_sec, log_path)
        recorder.note(f"instance={instance_path.name} size_gate={self.size_gate} time_budget_sec={time_budget_sec:g}")
        checkout = toolbox_server_dir()
        if checkout is None:
            recorder.note(f"{TOOLBOX_SERVER_DIR_VARIABLE} is not set")
            return recorder.run(SolverStatus.ERROR)

        try:
            lp_text = lp_text_of(instance_path)
            parsed = parse_qubo_lp(lp_text)
        except (OSError, ValueError) as error:
            recorder.note(f"could not read the instance: {error}")
            return recorder.run(SolverStatus.ERROR)
        refusal = self._refusal(parsed)
        if refusal:
            recorder.note(refusal)
            return recorder.run(SolverStatus.ERROR)

        trace_path.parent.mkdir(parents=True, exist_ok=True)
        lp_path = trace_path.with_name(trace_path.name + ".lp")
        raw_trace_path = trace_path.with_name(trace_path.name + ".partial")
        output_path = trace_path.with_name(trace_path.name + ".bin")
        lp_path.write_text(lp_text)
        raw_trace_path.unlink(missing_ok=True)
        status = self._run_script(
            checkout, lp_path, output_path, raw_trace_path, log_path, time_budget_sec, recorder.note
        )
        lp_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)
        return finish_qubo_run(recorder, status, raw_trace_path, trace_path, parsed.matrix)

    def refusal(self, instance_path: Path) -> str | None:
        """Why ProvideQ's script cannot run this instance, or None. Raises ValueError if unreadable."""
        return self._refusal(parse_qubo_lp(lp_text_of(instance_path)))

    def _refusal(self, parsed: LpQubo) -> str | None:
        num_variables = parsed.matrix.shape[0]
        linear_terms_outside_bracket = parsed.linear_terms_outside_bracket
        cities = math.isqrt(num_variables)
        if cities * cities != num_variables:
            return (
                f"{num_variables} variables is not a square; the ProvideQ Qrisp solver "
                f"only runs on k-city permutation QUBOs (n = k²)"
            )
        if cities > self.size_gate:
            return f"k = {cities} exceeds the size gate {self.size_gate}"
        if linear_terms_outside_bracket:
            return (
                f"{linear_terms_outside_bracket} linear terms outside the quadratic bracket; "
                f"the ProvideQ script ignores them, so its energies would not be this matrix's"
            )
        return None

    def _run_script(
        self,
        checkout: Path,
        lp_path: Path,
        output_path: Path,
        raw_trace_path: Path,
        log_path: Path,
        time_budget_sec: float,
        note: Callable[[str], None],
    ) -> SolverStatus:
        """Run ProvideQ's script under the budget, as its ProcessRunner would; say how it ended."""
        command = [
            str(qrisp_python(checkout)),
            str(provideq_script(checkout)),
            str(lp_path),
            "--output-file",
            str(output_path),
            "--size-gate",
            str(self.size_gate),
            "--trace-file",
            str(raw_trace_path),
        ]
        with log_path.open("a") as log_handle:
            try:
                completed = subprocess.run(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=time_budget_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                # subprocess.run kills the child; the trace rows it flushed are kept.
                note(f"terminated at the {time_budget_sec:g}s time budget")
                return SolverStatus.TIME_LIMIT
            except OSError as error:
                note(f"could not start the ProvideQ script: {error}")
                return SolverStatus.ERROR
        if completed.returncode != 0:
            note(f"the ProvideQ script failed with exit code {completed.returncode}")
            return SolverStatus.ERROR
        return SolverStatus.COMPLETED
