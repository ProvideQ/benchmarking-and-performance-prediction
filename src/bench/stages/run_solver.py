"""Run one solver on one shard of the instances: the runs (and traces) the labels come from.

The measurement conditions are part of the result: each solve gets a fixed thread count (one
by default), a shard's instances run one after another, and a failed run is recorded with the
status that explains it.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import replace
from pathlib import Path

from bench.core.sharding import instances_of_shard, shard_output_path
from bench.core.solvers import Observation, run_columns
from bench.core.stage import stage_parser, start_stage


def main() -> None:
    stage = start_stage(stage_parser(__doc__, solver=True, shard=True))
    config, layout, arguments = stage.config, stage.layout, stage.arguments
    solver = config.solvers[arguments.solver]
    time_budget_sec = config.time_budget_sec(arguments.solver)
    threads = config.threads(arguments.solver)
    shard_instances = instances_of_shard(layout.instances, arguments.shard_id, arguments.num_shards)

    logs_dir = layout.solver_logs_dir(solver.name)
    logs_dir.mkdir(parents=True, exist_ok=True)
    traces_dir = layout.solver_traces_dir(solver.name)
    if solver.produces is Observation.TRACE:
        traces_dir.mkdir(parents=True, exist_ok=True)

    output_part = shard_output_path(layout.runs(solver.name), arguments.shard_id)
    output_part.parent.mkdir(parents=True, exist_ok=True)

    # From the solver's declaration, not from the keys the first row carried.
    columns = run_columns(solver.metric_names)

    with output_part.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for position, instance_name in enumerate(shard_instances, start=1):
            run = solver.solve(
                instance_path=config.dataset.instance_path(instance_name),
                time_budget_sec=time_budget_sec,
                threads=threads,
                log_path=logs_dir / f"{instance_name}.log",
                trace_path=(traces_dir / f"{instance_name}.csv" if solver.produces is Observation.TRACE else None),
            )
            run = replace(
                run,
                log_path=layout.relative_to_run(Path(run.log_path)),
                trace_path=(layout.relative_to_run(Path(run.trace_path)) if run.trace_path else None),
            )

            writer.writerow(run.to_row(solver.metric_names))
            handle.flush()

            print(
                f"shard {arguments.shard_id} "
                f"[{position}/{len(shard_instances)}] {instance_name}: "
                f"{run.status.value} in {run.wall_runtime_sec:.1f}s"
                f"{' (censored)' if run.censored else ''}",
                file=sys.stderr,
            )

    print(
        f"shard {arguments.shard_id}/{arguments.num_shards}: {len(shard_instances)} instances solved with {solver.name}"
    )


if __name__ == "__main__":
    main()
