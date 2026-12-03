"""Every experiment config resolves, and its dataset, solvers and tasks accept their parameters."""

from __future__ import annotations

from pathlib import Path

import pytest

import bench.plugins  # noqa: F401  -- fills the registries
from bench.core.config import _build_dataset, _check_task_parameters, _split_plugin, load_toml
from bench.core.registry import SOLVERS, TASKS
from bench.core.solvers import constructor_params

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


@pytest.mark.parametrize("config", sorted(EXPERIMENTS.glob("*.toml")), ids=lambda path: path.name)
def test_every_config_resolves_and_its_plugins_accept_their_parameters(config):
    document = load_toml(config)
    # Raises for a key the dataset neither is located by nor selects with.
    _build_dataset(_split_plugin(document["dataset"], "dataset"))

    for section in document["solvers"]:
        parameters = {key: value for key, value in section.items() if key != "plugin"}
        # Builds the plugin, so a misspelt parameter fails here.
        SOLVERS.create(section["plugin"], constructor_params(parameters))

    for section in document["tasks"]:
        parameters = {key: value for key, value in section.items() if key != "plugin"}
        _check_task_parameters(TASKS.create(section["plugin"], {}), parameters)


def test_a_replaced_section_overrides_the_parent_instead_of_merging():
    document = load_toml(EXPERIMENTS / "provideq-qrisp-curve.toml")

    assert [section["plugin"] for section in document["solvers"]] == ["provideq_qrisp_qubo"]
    assert document["tasks"] == load_toml(EXPERIMENTS / "qubo-qrisp-curve.toml")["tasks"]
    assert "replace" not in document


def test_replace_must_name_a_section_the_config_defines(tmp_path):
    (tmp_path / "base.toml").write_text('[[solvers]]\nplugin = "a"\n')
    (tmp_path / "child.toml").write_text('extends = "base.toml"\nreplace = ["solvers"]\n')

    with pytest.raises(ValueError, match="does not define"):
        load_toml(tmp_path / "child.toml")


TRAINING = {
    "seed": 0,
    "test_fraction": 0.2,
    "cv_folds": 3,
    "optuna_trials": 2,
    "max_boost_rounds": 10,
    "early_stopping_rounds": 5,
    "bootstrap_samples": 10,
}


def test_a_misspelt_task_key_is_refused_with_a_suggestion():
    task = TASKS.create("runtime_aft", {})

    with pytest.raises(ValueError, match="'intervall' \\(did you mean 'interval'\\?\\)"):
        _check_task_parameters(task, {**TRAINING, "runtime_floor_sec": 0.01, "intervall": 0.9})


def test_a_missing_task_key_is_refused_before_training():
    task = TASKS.create("runtime_aft", {})

    with pytest.raises(ValueError, match="needs \\['optuna_trials', 'runtime_floor_sec'\\]"):
        _check_task_parameters(task, {key: value for key, value in TRAINING.items() if key != "optuna_trials"})


def test_the_solver_budget_is_not_a_task_key():
    with pytest.raises(ValueError, match="takes no 'time_budget_sec'"):
        _check_task_parameters(TASKS.create("anytime_curve", {}), {**TRAINING, "time_budget_sec": 5.0})
