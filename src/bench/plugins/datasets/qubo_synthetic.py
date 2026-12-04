"""Synthetic QUBO instances of the families `random` and `maxcut`, generated in-process.

An instance's name (`maxcut_n14_007.npy`) fixes its matrix: the generator is seeded by a hash of the name.
Matrices follow the convention in `bench.plugins.problems.qubo`.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bench.core.registry import DATASETS

DEFAULT_ROOT = Path("data/qubo_synthetic")
FAMILIES = ("random", "maxcut")
INSTANCE_NAME_PATTERN = re.compile(r"^(?P<family>[a-z]+)_n(?P<num_variables>\d+)_(?P<index>\d+)\.npy$")


def instance_name(family: str, num_variables: int, index: int) -> str:
    return f"{family}_n{num_variables:02d}_{index:03d}.npy"


def _random_generator_for(name: str) -> np.random.Generator:
    """Returns a generator seeded from the name alone."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big"))


def _random_qubo(num_variables: int, random_generator: np.random.Generator) -> np.ndarray:
    linear_density = random_generator.uniform(0.5, 1.0)
    quadratic_density = random_generator.uniform(0.2, 1.0)

    linear = random_generator.uniform(-1.0, 1.0, size=num_variables)
    linear[random_generator.random(num_variables) >= linear_density] = 0.0

    quadratic = random_generator.uniform(-1.0, 1.0, size=(num_variables, num_variables))
    quadratic[random_generator.random((num_variables, num_variables)) >= quadratic_density] = 0.0
    quadratic = np.triu(quadratic, k=1)

    # split b_ij evenly across Q_ij and Q_ji
    matrix = (quadratic + quadratic.T) / 2.0
    np.fill_diagonal(matrix, linear)
    return matrix


def _maxcut_qubo(num_variables: int, random_generator: np.random.Generator) -> np.ndarray:
    edge_probability = random_generator.uniform(0.2, 0.9)

    weights = random_generator.uniform(0.1, 1.0, size=(num_variables, num_variables))
    weights[random_generator.random((num_variables, num_variables)) >= edge_probability] = 0.0
    weights = np.triu(weights, k=1)
    if not weights.any():
        # an edgeless graph has no cut
        weights[0, 1] = 1.0
    weights = weights + weights.T

    # −cut(x): Q_ii = −deg(i), Q_ij = Q_ji = w_ij
    matrix = weights.copy()
    np.fill_diagonal(matrix, -weights.sum(axis=1))
    return matrix


GENERATORS = {"random": _random_qubo, "maxcut": _maxcut_qubo}


def generate_instance(name: str) -> np.ndarray:
    """Returns the matrix a name stands for."""
    match = INSTANCE_NAME_PATTERN.match(name)
    if match is None or match["family"] not in GENERATORS:
        raise ValueError(
            f"{name!r} is not a qubo_synthetic instance name "
            f"(<family>_n<variables>_<index>.npy, family one of {', '.join(FAMILIES)})"
        )
    return GENERATORS[match["family"]](int(match["num_variables"]), _random_generator_for(name))


@DATASETS.register
class QuboSyntheticDataset:
    """A grid of families × sizes × indices of synthetic QUBOs."""

    name = "qubo_synthetic"
    problem_type = "qubo"
    slice_columns = ("family", "num_variables")

    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    def ensure_available(self) -> None:
        """Creates the data directory."""
        self.root.mkdir(parents=True, exist_ok=True)

    def describe_version(self) -> dict[str, str]:
        return {"generator": "qubo_synthetic/1"}

    def instances(
        self,
        families: tuple[str, ...] | list[str] = FAMILIES,
        sizes: tuple[int, ...] | list[int] = (14, 16, 18, 20),
        instances_per_size: int = 25,
    ) -> pd.DataFrame:
        """Writes every (family, size, index) in the grid to disk."""
        unknown = set(families) - set(FAMILIES)
        if unknown:
            raise ValueError(f"unknown families {sorted(unknown)}; qubo_synthetic's are {', '.join(FAMILIES)}")
        self.ensure_available()

        records = []
        for family in families:
            for num_variables in sizes:
                for index in range(instances_per_size):
                    name = instance_name(family, int(num_variables), index)
                    np.save(self.root / name, generate_instance(name))
                    records.append({"instance": name, "family": family, "num_variables": int(num_variables)})
        return pd.DataFrame.from_records(records)

    def instance_path(self, instance: str) -> Path:
        return self.root / instance
