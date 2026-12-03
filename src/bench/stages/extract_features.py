"""Compute the features for one shard of the instances.

Writes two parts: the feature rows, and the instances that produced none, with the reason.
"""

from __future__ import annotations

import csv
import sys

from bench.core.dataset import INSTANCE_COLUMN
from bench.core.features import ExtractionFailure
from bench.core.sharding import instances_of_shard, shard_output_path
from bench.core.stage import stage_parser, start_stage


def main() -> None:
    stage = start_stage(stage_parser(__doc__, shard=True))
    config, layout, arguments = stage.config, stage.layout, stage.arguments
    extractor = config.extractor
    shard_instances = instances_of_shard(layout.instances, arguments.shard_id, arguments.num_shards)

    feature_rows: list[dict[str, str]] = []
    failures: list[ExtractionFailure] = []

    for instance_name in shard_instances:
        result = extractor.extract(config.dataset.instance_path(instance_name))
        if isinstance(result, ExtractionFailure):
            failures.append(result)
            print(
                f"[{result.reason.value}] {instance_name}: {result.detail}",
                file=sys.stderr,
            )
        else:
            feature_rows.append(result)

    features_part = shard_output_path(layout.features(extractor.name), arguments.shard_id)
    failures_part = shard_output_path(layout.feature_failures(extractor.name), arguments.shard_id)
    features_part.parent.mkdir(parents=True, exist_ok=True)

    if feature_rows:
        with features_part.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(feature_rows[0].keys()))
            writer.writeheader()
            writer.writerows(feature_rows)
    else:
        features_part.write_text("")

    with failures_part.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([INSTANCE_COLUMN, "reason", "detail"])
        for failure in failures:
            writer.writerow([failure.instance, failure.reason.value, failure.detail])

    print(
        f"shard {arguments.shard_id}/{arguments.num_shards}: "
        f"{len(feature_rows)} extracted, {len(failures)} failed "
        f"({len(shard_instances)} assigned)"
    )


if __name__ == "__main__":
    main()
