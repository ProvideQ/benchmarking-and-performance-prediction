"""Sharding: every instance is worked on exactly once, and merging refuses double work."""

from __future__ import annotations

import pandas as pd
import pytest

from bench.core.sharding import select_shard, shard_output_path
from bench.stages.finalize import merge_shard_files

INSTANCES = [f"random_n{size:02d}_{index:03d}.npy" for size in (14, 16, 18) for index in range(40)]


@pytest.mark.parametrize("number_of_shards", [1, 3, 8])
def test_every_instance_is_in_exactly_one_shard(number_of_shards):
    shards = [select_shard(INSTANCES, index, number_of_shards) for index in range(number_of_shards)]

    assert sorted(name for shard in shards for name in shard) == sorted(INSTANCES)


def test_shard_parts_are_named_beside_the_final_file(tmp_path):
    assert shard_output_path(tmp_path / "features.csv", 3) == tmp_path / "features.part-0003.csv"


def test_merging_refuses_an_instance_from_two_parts(tmp_path):
    for index, names in enumerate((["a", "b"], ["b", "c"])):
        pd.DataFrame({"instance": names, "x": 1}).to_csv(tmp_path / f"runs.part-{index:04d}.csv", index=False)

    with pytest.raises(SystemExit, match="more than one shard part"):
        merge_shard_files(sorted(tmp_path.glob("runs.part-*.csv")), tmp_path / "runs.csv", allow_empty=False)
