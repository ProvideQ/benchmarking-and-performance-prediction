# Getting started

## Setup

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). The dependencies are locked in
`uv.lock`, and the images and CI install exactly those versions.

```bash
uv sync --all-extras    # .venv with the package, the pipeline, the service and the tests
uv run bench --help
```

The code is one installable package, `bench` (in `src/bench/`). Its optional parts are:

| Extra / group | For | |
|---|---|---|
| `train` (extra) | the pipeline | optuna, lifelines, matplotlib, qrisp, typer, mlflow |
| `serving` (extra) | the prediction service | fastapi, uvicorn |
| `dev` (group, installed by default) | tests and lint | pytest, httpx, ruff |
| `docs` (group) | this site | mkdocs-material, mkdocstrings |

To change a dependency, edit `pyproject.toml` and run `uv lock`.

## A first run

```bash
uv run bench all --experiment experiments/toy.toml        # every stage, a new run
uv run bench evaluate                                     # again, for the current run
uv run bench list-runs
```

The toy experiment generates its instances and runs a fake solver, so it finishes in a few
seconds. The outputs go to `results/<RUN_ID>/` (see [Pipeline](pipeline.md)), and the
training is logged to MLflow (see [Tracking and evaluation](tracking.md)).

## In Docker

```bash
make build                                   # the pipeline image
make all EXPERIMENT=experiments/toy.toml     # the same stages, in the image
make list-runs
```

The Makefile targets run `bench` in the container, with `data/` and `results/` mounted. The
image is built for `linux/amd64` by default (`PLATFORM=`). Emulated runtimes are not valid
duration measurements. QUBO curves are counted in steps, so they are unaffected.

The sharded stages run `max_parallel` processes (set in the config's `[run]` section).
`SHARDED_THREADS` and `SOLO_THREADS` cap the BLAS/OpenMP threads per process. Leave them
off for experiments whose label is a duration.

## Tests, lint, docs

```bash
uv run pytest -q                                    # about a minute
PROVIDEQ_TOOLBOX_SERVER_DIR=../toolbox-server uv run pytest -q   # also ProvideQ's real QAOA script
uv run ruff check && uv run ruff format --check     # what CI runs, with the tests,
                                                    # the docs build and the predictor image
uv run --group docs mkdocs serve                    # this site, at http://127.0.0.1:8000
```
