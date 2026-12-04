"""The dataset protocol: where instances come from and which ones an experiment selected."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

INSTANCE_COLUMN = "instance"


@runtime_checkable
class Dataset(Protocol):
    """A collection of instances an experiment can be run over."""

    # Must equal the key this class is registered under.
    name: str
    # one kind per dataset
    problem_type: str

    # optional, not protocol-checked: slice_columns: tuple[str, ...], `instances()` columns to slice metrics by

    def ensure_available(self) -> None:
        """Raises if the instances are not on disk, saying how to get them."""
        ...

    def describe_version(self) -> dict[str, str]:
        """Returns what identifies the snapshot these instances came from."""
        ...

    def instances(self, **selection: object) -> pd.DataFrame:
        """Returns the instances the `[dataset]` selection keys pick, with at least an `instance` column."""
        ...

    def instance_path(self, instance: str) -> Path:
        """Returns the path of the named instance's file."""
        ...
