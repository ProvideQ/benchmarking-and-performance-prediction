# Tracking and evaluation

## What a run records

The run directory is the record of a run. Its `manifest.json` holds:

- the host;
- the code revision: `code.commit`, plus `code.dirty` if the checkout had local changes. In
  the image, `make build` passes the commit as `BENCH_GIT_SHA`;
- the versions of the libraries a model depends on (`packages`);
- each stage's parameters and each plugin's version.

A run can therefore be read, and compared, long after it was made.

## MLflow

Every training is also logged to MLflow, as a searchable view across runs. There is one
MLflow run per trained model, in the MLflow experiment named after the config's
`[experiment] name`:

| | |
|---|---|
| params | the task's parameters (`task.*`) and the plugins with theirs (`plugin.dataset.*`, `plugin.features.*`, `plugin.solver.*`) |
| metrics | `test.<metric>` with its bootstrap bounds (`.low`, `.high`), `train_in_sample.<metric>`, `cv_score`, `slice.<column>=<value>.<metric>` |
| tags | `bench.run_id`, `bench.task`, `bench.solver`, `bench.code.commit`, `bench.code.dirty` |
| artifacts | `model.json`, the metric tables, the Optuna summary, the training log, and the figures under `figs/` |
| nested runs | one per Optuna trial, with its parameters and CV score |

The `evaluate` stage attaches its figures to the training's MLflow run, found by those tags.

The store is local: `mlruns/` in the working directory, which git ignores.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # http://127.0.0.1:5000
```

In the UI, the nested trial runs of one training can be compared in the chart and
parallel-coordinates views. The parent runs can be compared across feature sets or
experiments.

| Variable | Default | |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlruns/mlflow.db` | any MLflow tracking URI, such as a shared server |
| `BENCH_TRACKING` | `on` | `off` skips tracking; the tests do this |

Tracking never fails a stage: an MLflow error is logged as a warning and the stage goes on.
It is skipped when MLflow is not installed, as in the prediction service's image.

## Held-out metrics

`train` scores the model once on the held-out set, with a bootstrap 95% interval per metric
(`metrics/test_metrics.csv`). `evaluate` prints them with an overfitting check against the
in-sample values, and draws the task's figures. The curve task also reports a constant
baseline: the error of predicting the mean curve for every instance. A model that does not
beat it has learned nothing from the features.

## Metrics per slice

One number for the whole test set can hide where a model is weak. A dataset names the
columns of its `instances.csv` worth slicing by in `slice_columns`. For `qubo_synthetic`,
these are the family (`random`, `maxcut`) and the number of variables. For each column and
value, `train` scores the held-out instances in that slice with the task's own metrics:

```
metrics/slice_metrics.csv     slice, slice_value, metric, value, instances
figs/slice_metrics.png        the headline metrics per slice, side by side
```

`evaluate` prints the table, and the values are also logged to MLflow. Slices are small, so
they carry their size instead of a bootstrap interval, and slices with fewer than two
held-out instances are left out. A baseline computed from the scored rows, like the curve
task's mean curve, is the slice's own mean within a slice. That makes it harder to beat than
on the whole set.
