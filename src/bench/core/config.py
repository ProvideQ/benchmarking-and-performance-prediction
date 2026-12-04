"""Loads a TOML experiment config into a validated experiment with every plugin built.

Everything is checked before any results directory exists, including each plugin's `precheck()`.
"""

from __future__ import annotations

import difflib
import inspect
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.core.dataset import Dataset
from bench.core.features import FeatureExtractor
from bench.core.problem import validate_problem_type
from bench.core.registry import DATASETS, EXTRACTORS, SOLVERS, TASKS
from bench.core.solvers import SolverRunner, constructor_params
from bench.core.tasks import TRAINING_PARAMETERS, PredictionTask
from bench.core.toml_writer import dump_toml

# the key naming a section's plugin; its other keys are parameters
PLUGIN_KEY = "plugin"


@dataclass(frozen=True)
class PluginConfig:
    """One plugin, named and parameterized."""

    plugin: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunConfig:
    """Machine settings, recorded but not part of the experiment."""

    num_shards: int = 8
    max_parallel: int = 4


@dataclass(frozen=True)
class ExperimentConfig:
    """A validated experiment, with every plugin already constructed."""

    name: str
    problem_type: str
    source_path: Path
    # merged document, after `extends`
    document: dict[str, Any]

    dataset: Dataset
    dataset_selection: dict[str, Any]
    extractor: FeatureExtractor
    solvers: dict[str, SolverRunner]
    solver_params: dict[str, dict[str, Any]]
    tasks: dict[str, PredictionTask]
    task_params: dict[str, dict[str, Any]]
    run: RunConfig

    @property
    def resolved_toml(self) -> str:
        """Returns the resolved config as copied into the run directory."""
        return dump_toml(self.document)

    def time_budget_sec(self, solver: str) -> float:
        """Returns the time budget declared for a solver."""
        return float(self.solver_params[solver]["time_budget_sec"])

    def threads(self, solver: str) -> int:
        return int(self.solver_params[solver].get("threads", 1))


def _merge_section(base: Any, override: Any) -> Any:
    """Merges for `extends`: tables by key, arrays of tables by plugin name, anything else replaced."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _merge_section(base.get(key), value) if key in base else value
        return merged

    if (
        isinstance(base, list)
        and isinstance(override, list)
        and all(isinstance(item, dict) and PLUGIN_KEY in item for item in base + override)
    ):
        by_name = {item[PLUGIN_KEY]: dict(item) for item in base}
        for item in override:
            name = item[PLUGIN_KEY]
            by_name[name] = _merge_section(by_name.get(name, {}), item)
        return list(by_name.values())

    return override


def load_toml(path: Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Reads a config, resolving `extends` against the file's own directory."""
    path = path.resolve()
    if path in _seen:
        chain = " -> ".join(p.name for p in (*_seen, path))
        raise ValueError(f"`extends` forms a cycle: {chain}")
    if not path.is_file():
        raise FileNotFoundError(f"no such experiment config: {path}")

    document = tomllib.loads(path.read_text())

    parent_name = document.pop("extends", None)
    # sections that replace the parent's instead of merging, e.g. a swapped [[solvers]]
    replaced = document.pop("replace", [])
    if parent_name is None:
        return document

    parent = load_toml(path.parent / parent_name, (*_seen, path))
    merged = _merge_section(parent, document)
    for section in replaced:
        if section not in document:
            raise ValueError(f"{path.name}: `replace` names [{section}], which this config does not define")
        merged[section] = document[section]
    return merged


def _split_plugin(section: dict[str, Any], where: str) -> PluginConfig:
    if PLUGIN_KEY not in section:
        raise ValueError(f"[{where}] has no `plugin` key naming which plugin to use")
    params = {key: value for key, value in section.items() if key != PLUGIN_KEY}
    return PluginConfig(plugin=section[PLUGIN_KEY], params=params)


def _with_suggestion(key: str, accepted: frozenset[str]) -> str:
    close = difflib.get_close_matches(key, accepted, n=1)
    return f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key)


def _check_task_parameters(task: PredictionTask, params: dict[str, Any]) -> None:
    required = TRAINING_PARAMETERS | task.required_parameters
    accepted = required | task.optional_parameters
    unknown = sorted(set(params) - accepted)
    if unknown:
        hints = ", ".join(_with_suggestion(key, accepted) for key in unknown)
        raise ValueError(f"[[tasks]] {task.name!r} takes no {hints}; it accepts {sorted(accepted)}")
    missing = sorted(required - set(params))
    if missing:
        raise ValueError(f"[[tasks]] {task.name!r} needs {missing}")


def _check_problem_type(problem_type: str, plugin: Any, kind: str) -> None:
    declared = plugin.problem_types
    if problem_type not in declared:
        raise ValueError(
            f"{kind} {plugin.name!r} handles {', '.join(sorted(declared))}, but this "
            f"experiment's problem type is {problem_type!r}. Nothing it produced "
            f"would describe these instances."
        )


def _build_dataset(config: PluginConfig) -> tuple[Dataset, dict[str, Any]]:
    """Builds the dataset from its constructor keys and returns the other keys as its instance selection."""
    dataset_class = DATASETS.plugin_class(config.plugin)
    location_keys = set(inspect.signature(dataset_class).parameters)
    dataset = dataset_class(**{key: value for key, value in config.params.items() if key in location_keys})
    selection = {key: value for key, value in config.params.items() if key not in location_keys}
    unknown = set(selection) - set(inspect.signature(dataset.instances).parameters)
    if unknown:
        raise ValueError(f"[dataset] {config.plugin!r} takes no {sorted(unknown)}")
    return dataset, selection


def load_experiment(path: Path) -> ExperimentConfig:
    """Loads, resolves and validates an experiment config."""
    # fills the registries; local so core does not depend on plugins
    import bench.plugins  # noqa: F401

    path = Path(path).resolve()
    document = load_toml(path)

    experiment = document.get("experiment", {})
    if "name" not in experiment:
        raise ValueError("[experiment] has no `name`")
    problem_type = validate_problem_type(experiment.get("problem_type", ""))

    dataset_config = _split_plugin(document.get("dataset", {}), "dataset")
    dataset, dataset_selection = _build_dataset(dataset_config)
    if dataset.problem_type != problem_type:
        raise ValueError(
            f"dataset {dataset.name!r} holds {dataset.problem_type!r} instances, but "
            f"this experiment declares problem_type = {problem_type!r}."
        )

    extractor_config = _split_plugin(document.get("features", {}), "features")
    extractor = EXTRACTORS.create(extractor_config.plugin, extractor_config.params)
    _check_problem_type(problem_type, extractor, "feature extractor")

    solver_sections = document.get("solvers", [])
    if not solver_sections:
        raise ValueError("no [[solvers]] declared; there would be no label to predict")

    solvers: dict[str, SolverRunner] = {}
    solver_params: dict[str, dict[str, Any]] = {}
    for section in solver_sections:
        config = _split_plugin(section, "solvers")
        if "time_budget_sec" not in config.params:
            raise ValueError(
                f"[[solvers]] {config.plugin!r} declares no `time_budget_sec`. It is "
                f"the uniform cut-off that censors, so a run without one has no "
                f"defined censoring."
            )
        solver = SOLVERS.create(config.plugin, constructor_params(config.params))
        _check_problem_type(problem_type, solver, "solver")
        solvers[config.plugin] = solver
        solver_params[config.plugin] = config.params

    task_sections = document.get("tasks", [])
    if not task_sections:
        raise ValueError("no [[tasks]] declared; there would be nothing to predict")

    produced = {solver.produces for solver in solvers.values()}
    tasks: dict[str, PredictionTask] = {}
    task_params: dict[str, dict[str, Any]] = {}
    for section in task_sections:
        config = _split_plugin(section, "tasks")
        task = TASKS.create(config.plugin, {})
        if task.requires not in produced:
            raise ValueError(
                f"task {task.name!r} consumes {task.requires.value} observations, but "
                f"the declared solvers produce "
                f"{', '.join(sorted(observation.value for observation in produced))}. "
                f"There would be nothing for it to learn from."
            )
        _check_task_parameters(task, config.params)
        tasks[config.plugin] = task
        task_params[config.plugin] = config.params

    # slow checks last
    dataset.ensure_available()
    for plugin in (extractor, *solvers.values()):
        plugin.precheck()

    run_section = document.get("run", {})
    return ExperimentConfig(
        name=experiment["name"],
        problem_type=problem_type,
        source_path=path,
        document=document,
        dataset=dataset,
        dataset_selection=dataset_selection,
        extractor=extractor,
        solvers=solvers,
        solver_params=solver_params,
        tasks=tasks,
        task_params=task_params,
        run=RunConfig(
            num_shards=int(run_section.get("num_shards", RunConfig.num_shards)),
            max_parallel=int(run_section.get("max_parallel", RunConfig.max_parallel)),
        ),
    )
