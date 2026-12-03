"""Where instances come from: whether they are on disk, which ones an experiment selected,
and the path behind a name.

`instances()` must return an `instance` column. A dataset may add descriptive columns of its
own (a generator's parameters); stages use them only where `slice_columns` names them.
"""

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
    # One kind per dataset, unlike a solver, which may read several formats.
    problem_type: str

    # Optional, not part of the protocol check: columns of `instances()` to report held-out
    # metrics by, e.g. ("family", "num_variables").
    #   slice_columns: tuple[str, ...]

    def ensure_available(self) -> None:
        """Raise if the instances are not on disk, saying how to get them (or download them)."""
        ...

    def describe_version(self) -> dict[str, str]:
        """What identifies the snapshot these instances came from."""
        ...

    def instances(self, **selection: object) -> pd.DataFrame:
        """The selected instances, with at least an `instance` column.

        Takes `selection` from the config's `[dataset]` section, so each dataset
        defines its own selectors.
        """
        ...

    def instance_path(self, instance: str) -> Path:
        """Where the named instance's file lives."""
        ...
