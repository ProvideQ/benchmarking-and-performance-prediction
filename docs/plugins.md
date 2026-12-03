# Plugins

Everything specific to a dataset, extractor, solver or prediction target. The stages call
them through the protocols in `bench.core` (see the [API reference](reference/core.md)).

| Kind | Directory | Protocol | Does |
|---|---|---|---|
| Dataset | `bench/plugins/datasets/` | `bench.core.dataset` | Lists instances and finds their files |
| Feature extractor | `bench/plugins/features/` | `bench.core.features` | Describes one instance |
| Solver | `bench/plugins/solvers/` | `bench.core.solvers` | Runs one instance under a time budget |
| Prediction task | `bench/plugins/tasks/` | `bench.core.tasks` | Derives targets, fits and scores a model |

| Plugin | Kind | |
|---|---|---|
| `qubo_synthetic` | dataset | Random and MaxCut QUBOs, each generated from its name |
| `toy_synthetic` | dataset | Generated instances, for tests |
| `qubo_volpe` | features | Volpe et al.'s nine statistical QUBO descriptors |
| `qubo_gnn` | features | Pooled embeddings of a frozen graph encoder, and Volpe's nine |
| `toy_features` | features | A few numbers read from a toy instance |
| `qrisp_qaoa` | solver | QAOA on Qrisp's simulator; one trace step per circuit evaluation |
| `provideq_qrisp_qubo` | solver | ProvideQ's own Qrisp QAOA script, run from a toolbox-server checkout |
| `toy_anytime_solver` | solver | Writes a power-law trace computed from the instance |
| `toy_solver` | solver | Sleeps for a time computed from the instance |
| `runtime_aft` | task | Censored runtime, as an XGBoost AFT model |
| `anytime_curve` | task | A trace's power-law parameters, from one multi-output booster |

Not plugins: `problems/qubo.py` and `problems/qubo_lp.py` (the QUBO instance, energies,
quality, and ProvideQ's LP format), `features/qubo_gnn_model.py` (the encoder, shared with
its training script), `solvers/qubo_trace.py` (energies to a quality trace, for both Qrisp
solvers).

## Adding one

1. Write the class in the directory for its kind and register it:

   ```python
   from bench.core.registry import SOLVERS
   from bench.core.solvers import Observation, RunRecorder, SolverRun, SolverStatus


   @SOLVERS.register
   class MySolverRunner:
       name = "my_solver"
       problem_types = frozenset({"qubo"})
       produces = Observation.TERMINAL
       metric_names = ("final_energy",)

       def precheck(self) -> None: ...  # raise if it cannot run here
       def describe_version(self) -> dict[str, str]: ...
       def solve(self, instance_path, time_budget_sec, threads, log_path, trace_path) -> SolverRun: ...
   ```

2. Import it in `src/bench/plugins/__init__.py`.
3. Name it in a config: `[[solvers]]` with `plugin = "my_solver"` and a `time_budget_sec`.

`tests/test_conformance.py` checks every registered plugin against its protocol.

Optional hooks, which the protocol check does not require:

| Kind | Hook | |
|---|---|---|
| Dataset | `slice_columns` | columns of its instances to report held-out metrics by ([Tracking and evaluation](tracking.md)) |
| Solver | `refusal(instance_path)` | the prediction service answers UNSUPPORTED for instances it cannot run |
| Solver | `quality` | what its trace's quality means, copied into bundles |
| Extractor | `assets()` | files its features depend on, copied into bundles |

## Parameters

The keys next to `plugin` in a config section:

| Section | Go to |
|---|---|
| `[dataset]` | the constructor if it takes them (where the instances live), otherwise `instances()` (which ones) |
| `[features]` | the constructor |
| `[[solvers]]` | the constructor, except `time_budget_sec` and `threads`, which go to `solve()` |
| `[[tasks]]` | the task's methods, as `params` |

A key a plugin does not take is refused when the config loads. For tasks, that is every key
outside the shared training keys (`seed`, `test_fraction`, `cv_folds`, `optuna_trials`,
`max_boost_rounds`, `early_stopping_rounds`, `bootstrap_samples`, all required) and the task's
own `required_parameters` and `optional_parameters`, which a new task declares.
