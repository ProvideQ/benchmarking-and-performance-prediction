"""The resolved config a run records must read back as the same document."""

from __future__ import annotations

import tomllib

from bench.core.toml_writer import dump_toml


def test_a_document_reads_back_unchanged():
    document = {
        "extends_note": "top-level scalar",
        "experiment": {"name": "toy", "problem_type": "toy"},
        "dataset": {"plugin": "toy_synthetic", "sizes": [4, 5], "nested": {"seed": 0, "ratio": 0.5}},
        "solvers": [{"plugin": "a", "time_budget_sec": 1.5}, {"plugin": "b", "enabled": False}],
    }

    assert tomllib.loads(dump_toml(document)) == document


def test_strings_with_quotes_backslashes_and_control_characters_survive():
    value = 'line one\nline two\t"quoted" C:\\path ü \x7f \x01'

    assert tomllib.loads(dump_toml({"table": {"value": value}})) == {"table": {"value": value}}


def test_non_finite_floats_survive():
    written = tomllib.loads(dump_toml({"table": {"high": float("inf"), "low": float("-inf")}}))

    assert written == {"table": {"high": float("inf"), "low": float("-inf")}}
