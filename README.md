[![Tests](https://img.shields.io/github/actions/workflow/status/ProvideQ/benchmarking-and-performance-prediction/tests.yml?branch=main&style=for-the-badge)](https://github.com/ProvideQ/benchmarking-and-performance-prediction/actions/workflows/tests.yml)

# Benchmarking and performance prediction for optimization solvers

Runs solvers on a set of problem instances, records how they performed, and trains a model
that predicts what a solver will do on an instance it has not seen, from features computed
before solving. The trained models predict QAOA anytime curves on QUBOs and are served to
ProvideQ's toolbox-server.

```bash
uv sync --all-extras
uv run bench all --experiment experiments/toy.toml
uv run --group docs mkdocs serve        # the documentation, at http://127.0.0.1:8000
```

## Documentation

The documentation is published at
<https://provideq.github.io/benchmarking-and-performance-prediction/>. Its sources are in
[`docs/`](docs/index.md), and the site includes an API reference generated from the docstrings:

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, run, test, Docker |
| [Pipeline](docs/pipeline.md) | The stages and the run directory |
| [Experiments](docs/experiments.md) | The configs |
| [Plugins](docs/plugins.md) | Datasets, extractors, solvers, tasks, and adding one |
| [Tracking and evaluation](docs/tracking.md) | MLflow, run provenance, per-slice metrics |
| [Prediction service](docs/serving.md) | Bundles, releases, the HTTP API |

## Repository

| Path | |
|---|---|
| `src/bench/` | The package: `cli` and `runner` (the `bench` command), `core`, `plugins`, `stages`, `evaluation`, `features`, `serving` |
| `experiments/` | One config per experiment |
| `serving/models.lock` | The model bundles the prediction service image serves |
| `tools/` | The QUBO graph encoder and its training script |
| `docs/`, `mkdocs.yml` | The documentation site |
| `Dockerfile`, `Dockerfile.predictor` | The pipeline image and the prediction service image |
| `data/`, `results/`, `mlruns/`, `bundles/` | Instances, runs, the MLflow store, exported bundles. Not in git. |
