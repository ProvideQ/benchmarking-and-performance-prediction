"""Every path under `results/<RUN_ID>/`, in one place: stages take `--run-dir` and get the rest here.

Paths are keyed by plugin (`features/<extractor>/`, `runs/<solver>/`, `models/<task>/<solver>/`),
so one run can cover several solvers and tasks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunLayout:
    """The directory one experiment run writes into."""

    run_dir: Path

    @property
    def run_id(self) -> str:
        return self.run_dir.name

    @property
    def manifest(self) -> Path:
        return self.run_dir / "manifest.json"

    @property
    def config(self) -> Path:
        """The resolved experiment config, copied verbatim into the run."""
        return self.run_dir / "config.toml"

    @property
    def dataset_dir(self) -> Path:
        return self.run_dir / "dataset"

    @property
    def instances(self) -> Path:
        return self.dataset_dir / "instances.csv"

    @property
    def dataset_summary(self) -> Path:
        return self.dataset_dir / "summary.json"

    def features_dir(self, extractor: str) -> Path:
        return self.run_dir / "features" / extractor

    def features(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "features.csv"

    def feature_failures(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "failures.csv"

    def features_summary(self, extractor: str) -> Path:
        return self.features_dir(extractor) / "summary.json"

    def runs_dir(self, solver: str) -> Path:
        return self.run_dir / "runs" / solver

    def runs(self, solver: str) -> Path:
        return self.runs_dir(solver) / "runs.csv"

    def solver_logs_dir(self, solver: str) -> Path:
        return self.runs_dir(solver) / "logs"

    def solver_traces_dir(self, solver: str) -> Path:
        """Only written by a solver whose `produces` is TRACE."""
        return self.runs_dir(solver) / "traces"

    def model(self, task: str, solver: str) -> ModelLayout:
        return ModelLayout(self.run_dir / "models" / task / solver)

    def relative_to_run(self, path: Path) -> str:
        """A path inside the run, recorded relative to it."""
        return str(path.resolve().relative_to(self.run_dir.resolve()))


@dataclass(frozen=True)
class ModelLayout:
    """One trained model's directory, `models/<task>/<solver>/` inside a run.

    `predict` and `export-bundle` are handed this directory alone, so it also knows its run.
    """

    model_dir: Path

    @property
    def run_dir(self) -> Path:
        return self.model_dir.parents[2]

    @property
    def model_matrix(self) -> Path:
        return self.model_dir / "dataset" / "model_matrix.csv"

    @property
    def exclusions(self) -> Path:
        return self.model_dir / "dataset" / "exclusions.csv"

    @property
    def targets(self) -> Path:
        """Every target the task derived, one row per run, with its diagnostics."""
        return self.model_dir / "dataset" / "targets.csv"

    @property
    def artifacts_dir(self) -> Path:
        """What a model needs to predict: its manifest, the task's artifacts, the feature names."""
        return self.model_dir / "model"

    @property
    def manifest(self) -> Path:
        return self.artifacts_dir / "model.json"

    @property
    def feature_names(self) -> Path:
        return self.artifacts_dir / "feature_names.json"

    @property
    def optuna_dir(self) -> Path:
        return self.model_dir / "optuna"

    @property
    def test_metrics(self) -> Path:
        return self.model_dir / "metrics" / "test_metrics.csv"

    @property
    def slice_metrics(self) -> Path:
        """Held-out metrics per slice of the instances (bench.evaluation.slices)."""
        return self.model_dir / "metrics" / "slice_metrics.csv"

    @property
    def dataset_split(self) -> Path:
        return self.model_dir / "metrics" / "dataset_split.csv"

    @property
    def predictions(self) -> Path:
        return self.model_dir / "predictions" / "predictions.csv"

    @property
    def figures_dir(self) -> Path:
        return self.model_dir / "figs"

    @property
    def train_log(self) -> Path:
        return self.model_dir / "logs" / "train.log"
