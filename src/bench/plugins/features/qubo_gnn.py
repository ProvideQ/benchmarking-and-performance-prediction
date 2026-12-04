"""QUBO features from a frozen graph encoder, plus scale hints and Volpe's nine.

Two runs' `gnn_*` columns are comparable only when the weights hash in `describe_version()` agrees.
`random_seed` swaps in seeded random weights as a control.
"""

from __future__ import annotations

import importlib.util
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

from bench.core.features import ExtractionFailure, FailureReason
from bench.core.registry import EXTRACTORS
from bench.plugins.features.qubo_gnn_model import (
    EMBEDDING_DIM,
    NUM_LAYERS,
    WEIGHT_NAMES,
    diffusion_operator,
    forward,
    initial_weights,
    node_inputs,
    normalize,
    pool,
)
from bench.plugins.features.qubo_volpe import FEATURE_NAMES as VOLPE_FEATURE_NAMES
from bench.plugins.features.qubo_volpe import compute_volpe_features
from bench.plugins.problems.qubo import load_qubo_matrix

# written by `make gnn-pretrain`
DEFAULT_CHECKPOINT = Path("tools/qubo_gnn.npz")

# in `qubo_gnn_model.pool`'s order
EMBEDDING_COLUMNS: tuple[str, ...] = tuple(
    f"gnn_{statistic}_{dimension:02d}" for statistic in ("mean", "max", "std") for dimension in range(EMBEDDING_DIM)
)
SCALE_HINT_COLUMNS: tuple[str, ...] = ("log_num_variables", "log_max_abs_coefficient")

ARCHITECTURE = f"d{EMBEDDING_DIM}-L{NUM_LAYERS}"


def load_weights(checkpoint_path: Path) -> dict[str, np.ndarray]:
    """Loads the pretrained weights and checks their shapes against the architecture."""
    expected = initial_weights(0)
    with np.load(checkpoint_path, allow_pickle=False) as bundle:
        stored = {name: bundle[name] for name in bundle.files}

    missing = sorted(set(expected) - set(stored))
    unexpected = sorted(set(stored) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"{checkpoint_path} does not hold the {ARCHITECTURE} weights: missing {missing}, unexpected {unexpected}"
        )
    for name, reference in expected.items():
        if stored[name].shape != reference.shape:
            raise ValueError(
                f"{checkpoint_path}: {name} has shape {stored[name].shape}, but {ARCHITECTURE} needs {reference.shape}"
            )
    return {name: stored[name].astype(np.float32) for name in WEIGHT_NAMES}


@EXTRACTORS.register
class QuboGnnFeatureExtractor:
    """A feature extractor that pools a frozen GNN's node embeddings."""

    name = "qubo_gnn"
    problem_types = frozenset({"qubo"})
    # any real is a valid activation
    missing_sentinel = None
    categorical_columns = frozenset()

    def __init__(
        self,
        random_seed: int | None = None,
        timeout_sec: float = 60.0,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
    ) -> None:
        # None: the pretrained weights at `checkpoint`.
        self.random_seed = None if random_seed is None else int(random_seed)
        # accepted for a uniform interface, not enforced
        self.timeout_sec = float(timeout_sec)
        self.checkpoint = Path(checkpoint).resolve()
        self._weights: dict | None = None

    @property
    def pretrained(self) -> bool:
        return self.random_seed is None

    def feature_names(self) -> tuple[str, ...]:
        """Returns every column in emission order."""
        return EMBEDDING_COLUMNS + SCALE_HINT_COLUMNS + VOLPE_FEATURE_NAMES

    def precheck(self) -> None:
        if importlib.util.find_spec("torch") is None:
            raise ModuleNotFoundError("qubo_gnn needs PyTorch, which is not installed.\n  uv sync")
        if not self.pretrained:
            return
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"Pretrained QUBO-GNN weights not found at {self.checkpoint}.\n"
                f"  Produce them with 'make gnn-pretrain';"
                f" see tools/qubo-gnn-pretrain/README.md."
            )
        # fail on a stale checkpoint here, not in every shard
        load_weights(self.checkpoint)

    def describe_version(self) -> dict[str, str]:
        """Returns the architecture and weights identity. Tolerates a missing checkpoint."""
        version = {"qubo_gnn": "1", "architecture": ARCHITECTURE}
        if self.pretrained:
            if self.checkpoint.is_file():
                version["weights_sha256"] = sha256(self.checkpoint.read_bytes()).hexdigest()
        else:
            version["weights"] = f"untrained/seed-{self.random_seed}"
        if importlib.util.find_spec("torch") is not None:
            import torch

            version["torch"] = torch.__version__
        return version

    def parameters(self) -> dict[str, object]:
        """Returns what inference needs to rebuild this extractor; excludes the host-specific checkpoint path."""
        return {
            "random_seed": self.random_seed,
            "timeout_sec": self.timeout_sec,
        }

    def assets(self) -> dict[str, Path]:
        """Returns the weights file a model bundle must carry."""
        return {"checkpoint": self.checkpoint} if self.pretrained else {}

    def _torch_weights(self) -> dict:
        """Returns the weights as torch tensors, loaded once per process."""
        if self._weights is None:
            import torch

            # shards run as parallel processes
            torch.set_num_threads(1)
            arrays = load_weights(self.checkpoint) if self.pretrained else initial_weights(self.random_seed)
            self._weights = {name: torch.from_numpy(array) for name, array in arrays.items()}
        return self._weights

    def _embed(self, normalized_matrix: np.ndarray) -> np.ndarray:
        import torch

        node_features = torch.from_numpy(node_inputs(normalized_matrix).astype(np.float32))
        operator = torch.from_numpy(diffusion_operator(normalized_matrix).astype(np.float32))
        with torch.no_grad():
            _probabilities, penultimate_embedding = forward(self._torch_weights(), node_features, operator)
        return pool(penultimate_embedding.numpy())

    def extract(self, instance_path: Path) -> dict[str, str] | ExtractionFailure:
        try:
            qubo_matrix = load_qubo_matrix(instance_path)
            normalized_matrix, max_absolute_coefficient = normalize(qubo_matrix)
        except Exception as error:
            # an escaping exception kills the whole shard
            return ExtractionFailure(
                instance_path.name,
                FailureReason.PARSE_ERROR,
                f"{type(error).__name__}: {error}",
            )

        try:
            embedding = self._embed(normalized_matrix)
        except Exception as error:
            return ExtractionFailure(
                instance_path.name,
                FailureReason.MODEL_FAILED,
                f"{type(error).__name__}: {error}",
            )

        features: dict[str, float] = dict(zip(EMBEDDING_COLUMNS, embedding.tolist(), strict=True))
        features["log_num_variables"] = math.log(qubo_matrix.shape[0])
        features["log_max_abs_coefficient"] = math.log(max_absolute_coefficient)
        features.update(compute_volpe_features(qubo_matrix))

        return {
            "instance": instance_path.name,
            # same columns and order in every shard
            **{name: ("" if math.isnan(features[name]) else repr(features[name])) for name in self.feature_names()},
        }
