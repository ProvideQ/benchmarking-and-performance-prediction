# Pipeline

An experiment runs as a sequence of stages. Each stage is its own process
(`python -m bench.stages.<stage>`) that reads the previous stages' files from the run
directory and writes its own. The `bench` command starts them: it resolves the run, splits
the sharded stages into shards, and loops over the experiment's solvers and tasks.

| Stage | `bench` command / `make` target | Output under `results/<RUN_ID>/` |
|---|---|---|
| 1 | `dataset` | `dataset/instances.csv`; mints the run id, recorded in `results/.current_run` |
| 2 | `features` | `features/<extractor>/` (sharded) |
| 3 | `runs` | `runs/<solver>/`, with logs and traces (sharded) |
| 4 | `train` | `models/<task>/<solver>/`: model matrix, model, held-out and slice metrics |
| 5 | `evaluate` | `models/<task>/<solver>/figs/`, and the metrics printed |
| 6 | `predict` | stdout; `--instance ... [--model ...]` |
| 7 | `export-bundle` | `bundles/<id>-<version>/` and its archives; `--model ... --bundle-id ... --version ...` |

`bench all` runs stages 1 to 5 under one new run id.

## Choosing the run

`dataset` mints a run id (`YYYYMMDD-HHMMSS-xxxxxx`) and records it in `results/.current_run`.
Later stages use that run unless `--run-id` (`RUN_ID=` for `make`) names another, so one
stage can be repeated against an earlier run:

```bash
bench list-runs
bench use-current 20260915-120000-ab12cd
bench train --solver qrisp_qaoa          # only this solver; --task restricts the task
```

## The run directory

```
results/<RUN_ID>/
  config.toml                 the resolved experiment config
  manifest.json               host, code revision, library versions, each stage's parameters
  dataset/instances.csv       the instances, with the dataset's descriptive columns
  features/<extractor>/       features.csv, failures, summary
  runs/<solver>/              runs.csv, logs/, traces/
  models/<task>/<solver>/
    dataset/                  model matrix, targets, exclusions
    model/                    what predicting needs: model.json, the booster, feature names
    optuna/                   trials.csv, best_params.json
    metrics/                  test_metrics.csv, slice_metrics.csv, dataset_split.csv
    predictions/              predictions.csv, train and test rows
    figs/                     the evaluation figures
    logs/train.log
```

`bench.core.layout` (`RunLayout`, `ModelLayout`) owns every one of these paths. The run
directory, not MLflow, is the record of a run. MLflow is a searchable view of it (see
[Tracking and evaluation](tracking.md)).

## Training and tuning

`train` splits the instances into a training and a held-out set, stratified by the task.
Hyperparameters are searched with Optuna (TPE) over `xgb.cv` with early stopping on the
training set only. The best parameters are then refit, and the model is scored once on the
held-out set, with a bootstrap 95% interval per metric. In-sample metrics are written next
to the held-out ones, as an overfitting check only.
