"""Name to plugin, for each of the four kinds.

Registration is a decorator, so adding a plugin does not mean editing a table
here. `plugins/__init__.py` imports every module, and that import is what
registers them.
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from bench.core.dataset import Dataset
from bench.core.features import FeatureExtractor
from bench.core.solvers import SolverRunner
from bench.core.tasks import PredictionTask

T = TypeVar("T")


class Registry(Generic[T]):
    """The plugins of one kind that the pipeline knows about."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._plugins: dict[str, type[T]] = {}

    def register(self, plugin: type[T]) -> type[T]:
        """Class decorator: add a plugin under its own `name` attribute."""
        name = plugin.name
        if name in self._plugins:
            raise ValueError(f"{self.kind} {name!r} is already registered to {self._plugins[name].__name__}")
        self._plugins[name] = plugin
        return plugin

    def create(self, name: str, params: dict[str, Any] | None = None) -> T:
        """Construct the named plugin with its configured parameters."""
        return self.plugin_class(name)(**(params or {}))

    def plugin_class(self, name: str) -> type[T]:
        """The registered class, without constructing it."""
        if name not in self._plugins:
            raise KeyError(
                f"unknown {self.kind} {name!r}; registered {self.kind}s are "
                f"{', '.join(sorted(self._plugins)) or '(none)'}"
            )
        return self._plugins[name]

    def names(self) -> list[str]:
        return sorted(self._plugins)

    def items(self) -> list[tuple[str, type[T]]]:
        """Every registration, for the conformance test to parameterize over."""
        return sorted(self._plugins.items())


DATASETS: Registry[Dataset] = Registry("dataset")
EXTRACTORS: Registry[FeatureExtractor] = Registry("feature extractor")
SOLVERS: Registry[SolverRunner] = Registry("solver")
TASKS: Registry[PredictionTask] = Registry("prediction task")
