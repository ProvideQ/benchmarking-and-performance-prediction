"""The `bench` command line: its commands exist and the run bookkeeping works."""

from __future__ import annotations

import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner  # noqa: E402

from bench.cli import app  # noqa: E402

RUNNER = CliRunner()


def test_every_workload_is_a_command():
    result = RUNNER.invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in ("dataset", "features", "runs", "train", "evaluate", "all", "predict", "export-bundle"):
        assert command in result.output


def test_runs_are_listed_newest_first_and_can_be_made_current(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for run_id in ("20260101-000000-aaaaaa", "20260102-000000-bbbbbb"):
        (tmp_path / "results" / run_id).mkdir(parents=True)
    (tmp_path / "results" / "_comparison").mkdir()

    listed = RUNNER.invoke(app, ["list-runs"])
    assert listed.output.split() == ["20260102-000000-bbbbbb", "20260101-000000-aaaaaa"]

    assert RUNNER.invoke(app, ["use-current", "20260101-000000-aaaaaa"]).exit_code == 0
    assert RUNNER.invoke(app, ["show-current"]).output.strip() == "20260101-000000-aaaaaa"


def test_an_unknown_run_cannot_be_made_current(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()

    result = RUNNER.invoke(app, ["use-current", "20990101-000000-cccccc"])

    assert result.exit_code != 0
    assert not (tmp_path / "results" / ".current_run").exists()
