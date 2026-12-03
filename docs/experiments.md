# Experiments

Experiments live in `experiments/`, one TOML file each. Every parameter that changes what an experiment measures is
here: instances, features, solvers and their budgets, how the model is fitted. Pick one
with `EXPERIMENT=` (`make`) or `--experiment` (`bench`).

| Config | |
|---|---|
| `toy.toml` | Synthetic instances and a fake solver; the runtime task in seconds |
| `toy-curve.toml` | The same for the anytime-curve task, with synthetic traces |
| `qubo-qrisp-curve.toml` | QAOA anytime curves on 200 synthetic QUBOs, Volpe features |
| `qubo-qrisp-curve-smoke.toml` | The same on tiny instances, about a minute |
| `qubo-qrisp-curve-gnn.toml` | `qubo-qrisp-curve` with the pretrained graph encoder |
| `qubo-qrisp-curve-gnn-smoke.toml` | The same on the smoke instances |
| `qubo-qrisp-curve-gnn-random.toml` | The encoder with untrained weights, the control |
| `provideq-qrisp-curve.toml` | ProvideQ's Qrisp solver; needs `PROVIDEQ_TOOLBOX_SERVER_DIR` |

## Sections

| Section | |
|---|---|
| `[experiment]` | `name`, and the `problem_type` every plugin must handle |
| `[dataset]` | Where the instances are and which to use |
| `[features]` | The feature extractor |
| `[[solvers]]` | Solvers, each with its `time_budget_sec` |
| `[[tasks]]` | What to predict, and how the model is tuned and scored |
| `[run]` | `num_shards`, `max_parallel` |
| `[provideq.<solver>]` | Which ProvideQ problem type and solver a bundle of this model predicts |

`plugin = "..."` names the plugin; the other keys are its parameters (see
[Plugins](plugins.md)).

## `extends` and `replace`

`extends` starts from another config and overrides it section by section; arrays of tables
merge by `plugin`, so one key of one solver can be changed. `replace` lists sections that
override the parent's instead of merging:

```toml
extends = "qubo-qrisp-curve.toml"
replace = ["solvers"]           # this solver instead of the parent's, not beside it

[[solvers]]
plugin = "provideq_qrisp_qubo"
time_budget_sec = 1800
```

`bench.core.config` validates a config before a run directory is created. A run records
the resolved config in `results/<RUN_ID>/config.toml`.

## The QUBO curve experiments

| Config | Features |
|---|---|
| `qubo-qrisp-curve.toml` | Volpe's nine statistics |
| `qubo-qrisp-curve-gnn.toml` | those nine and 50 from the pretrained graph encoder |
| `qubo-qrisp-curve-gnn-random.toml` | the same columns from untrained weights (the control) |
| `provideq-qrisp-curve.toml` | Volpe, labels from ProvideQ's own Qrisp solver |

All but the last share instances and QAOA runs, so their scores differ only in the features.
After a GNN run, check `dataset/exclusions.csv`. A dropped `gnn_std_*` block means the
encoder collapsed. The encoder and its training script are in `tools/qubo-gnn-pretrain/`
(`make gnn-pretrain`).
