# Benchmarking and performance prediction

This repository runs solvers on a set of problem instances, records how they performed, and
trains a model that predicts what a solver will do on an instance it has not seen. The
prediction uses features computed before solving. Datasets, feature extractors, solvers and
prediction tasks are plugins, and an experiment is a config that names them.

The experiments set up here are **QUBO anytime curves**. QAOA (Qrisp) runs on synthetic
QUBOs. Each instance is described by Volpe or graph-encoder features. A power law is fitted
to each quality-vs-step trace, and a model learns to predict its parameters
(`anytime_curve`). The trained models are served to ProvideQ's toolbox-server by the
[prediction service](serving.md). For solvers whose label is a duration, there is also a
censored-runtime task (`runtime_aft`, XGBoost AFT).

```
dataset -> features -> runs -> train -> evaluate
                                 |-> predict         one new instance
                                 '-> export-bundle   a versioned model for the prediction service
```

## How it fits into ProvideQ

```
toolbox-web ──REST──▶ toolbox-server ──HTTP (internal)──▶ prediction service (bench.serving)
                                                                 ▲
                                    model bundles, pinned in serving/models.lock
                                                                 │
                         this pipeline: benchmark → train → export-bundle
```

A model predicts only the solver it was trained on. Models for ProvideQ are therefore
trained with ProvideQ's own solver scripts (`provideq_qrisp_qubo`), not with a
re-implementation.

## Where to go next

| Page | |
|---|---|
| [Getting started](getting-started.md) | Install, run the toy experiment, the tests and the images |
| [Pipeline](pipeline.md) | The stages, the run directory and how runs are chosen |
| [Experiments](experiments.md) | The configs and how they extend each other |
| [Plugins](plugins.md) | The plugin kinds and how to add one |
| [Tracking and evaluation](tracking.md) | MLflow, run provenance, per-slice metrics |
| [Prediction service](serving.md) | Bundles, releases, the HTTP API |
| [API reference](reference/index.md) | Generated from the docstrings |
