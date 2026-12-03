"""A synthetic toy dataset, so the whole pipeline runs in seconds (tests, CI, the quickstart).

An instance is a JSON file holding a size, a hardness and a family.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from bench.core.registry import DATASETS

DEFAULT_ROOT = Path("data/toy")


@DATASETS.register
class ToySyntheticDataset:
    """Instances generated in-process, deterministically, from their own index."""

    name = "toy_synthetic"
    problem_type = "toy"
    slice_columns = ("family",)

    def __init__(self, root: str | Path = DEFAULT_ROOT) -> None:
        self.root = Path(root)

    def ensure_available(self) -> None:
        """Makes the data rather than explaining how to obtain it: it is synthetic."""
        self.root.mkdir(parents=True, exist_ok=True)

    def describe_version(self) -> dict[str, str]:
        return {"generator": "toy_synthetic/1"}

    def _write(self, index: int) -> Path:
        """One instance file, its values hashed from its name."""
        name = f"toy_{index:04d}"
        digest = hashlib.sha256(name.encode()).digest()

        path = self.root / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "name": name,
                    # What the toy extractor describes and the toy solver's runtime is
                    # derived from.
                    "size": 10 + digest[0] % 90,
                    "hardness": digest[1] / 255.0,
                    "family": digest[2] % 3,
                }
            )
        )
        return path

    def instances(self, limit: int = 40) -> pd.DataFrame:
        self.ensure_available()

        records = []
        for index in range(limit):
            path = self._write(index)
            payload = json.loads(path.read_text())
            records.append(
                {
                    "instance": path.name,
                    "family": payload["family"],
                    "size_bytes": path.stat().st_size,
                }
            )
        return pd.DataFrame.from_records(records)

    def instance_path(self, instance: str) -> Path:
        return self.root / instance
