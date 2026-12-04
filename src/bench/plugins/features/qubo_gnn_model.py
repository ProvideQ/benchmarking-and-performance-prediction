"""QUBO graph encoder shared by the qubo_gnn extractor and its training script.

    h^(0)   = X W_enc + b_enc
    h^(l+1) = h^(l) + relu(h^(l) W_self + A_hat h^(l) W_neigh + b)
    p       = sigmoid(h^(L) W_dec + b_dec)

A_hat is the symmetric-normalized absolute-coupling operator; the embedding is h^(L-1).
"""

from __future__ import annotations

import numpy as np

# per-node width; pooling triples it
EMBEDDING_DIM = 16
NUM_LAYERS = 4
# [Q_ii, mean |Q_ij| over j != i, fraction of the other variables i couples to].
NODE_INPUT_DIM = 3

# guards the zero degree of an isolated variable
DEGREE_FLOOR = 1e-12

# recorded in checkpoints by the pretrainer
ARCHITECTURE_SIZES = {
    "embedding_dim": EMBEDDING_DIM,
    "num_layers": NUM_LAYERS,
    "node_input_dim": NODE_INPUT_DIM,
}


def normalize(qubo_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Returns the matrix rescaled to `max|Q_ij| = 1` and the scale divided out."""
    max_absolute_coefficient = float(np.abs(qubo_matrix).max())
    if max_absolute_coefficient == 0.0:
        raise ValueError("every coefficient is zero: the matrix describes no problem")
    return qubo_matrix / max_absolute_coefficient, max_absolute_coefficient


def _off_diagonal_absolute(normalized_matrix: np.ndarray) -> np.ndarray:
    couplings = np.abs(normalized_matrix).copy()
    np.fill_diagonal(couplings, 0.0)
    return couplings


def node_inputs(normalized_matrix: np.ndarray) -> np.ndarray:
    """Returns one row of shape (3,) per variable."""
    num_variables = normalized_matrix.shape[0]
    couplings = _off_diagonal_absolute(normalized_matrix)

    linear_coefficient = np.diag(normalized_matrix)
    if num_variables > 1:
        mean_absolute_coupling = couplings.sum(axis=1) / (num_variables - 1)
        coupled_fraction = np.count_nonzero(couplings, axis=1) / (num_variables - 1)
    else:
        # a single variable couples to nothing
        mean_absolute_coupling = np.zeros(1)
        coupled_fraction = np.zeros(1)

    return np.column_stack([linear_coefficient, mean_absolute_coupling, coupled_fraction])


def diffusion_operator(normalized_matrix: np.ndarray) -> np.ndarray:
    """Returns `D^(-1/2) |Q| D^(-1/2)` over the off-diagonal couplings."""
    couplings = _off_diagonal_absolute(normalized_matrix)
    weighted_degree = couplings.sum(axis=1)
    inverse_square_root = np.where(weighted_degree > 0.0, 1.0 / np.sqrt(np.maximum(weighted_degree, DEGREE_FLOOR)), 0.0)
    return inverse_square_root[:, None] * couplings * inverse_square_root[None, :]


def initial_weights(seed: int) -> dict[str, np.ndarray]:
    """Returns Glorot-uniform parameters seeded from `seed` alone."""
    random_generator = np.random.default_rng(seed)

    def glorot(fan_in: int, fan_out: int) -> np.ndarray:
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return random_generator.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)

    weights: dict[str, np.ndarray] = {
        "encoder_weight": glorot(NODE_INPUT_DIM, EMBEDDING_DIM),
        "encoder_bias": np.zeros(EMBEDDING_DIM, dtype=np.float32),
    }
    for layer in range(NUM_LAYERS):
        weights[f"self_weight_{layer}"] = glorot(EMBEDDING_DIM, EMBEDDING_DIM)
        weights[f"neighbour_weight_{layer}"] = glorot(EMBEDDING_DIM, EMBEDDING_DIM)
        weights[f"layer_bias_{layer}"] = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    weights["decoder_weight"] = glorot(EMBEDDING_DIM, 1)
    weights["decoder_bias"] = np.zeros(1, dtype=np.float32)
    return weights


WEIGHT_NAMES: tuple[str, ...] = tuple(initial_weights(0))


def forward(weights, node_features, operator):
    """Returns `(probabilities, penultimate_embedding)` for one instance; all arguments are torch tensors."""
    import torch

    node_embeddings = node_features @ weights["encoder_weight"] + weights["encoder_bias"]

    penultimate_embedding = node_embeddings
    for layer in range(NUM_LAYERS):
        # h^(L-1) after the loop
        penultimate_embedding = node_embeddings
        neighbour_message = operator @ (node_embeddings @ weights[f"neighbour_weight_{layer}"])
        node_embeddings = node_embeddings + torch.relu(
            node_embeddings @ weights[f"self_weight_{layer}"] + neighbour_message + weights[f"layer_bias_{layer}"]
        )

    logits = node_embeddings @ weights["decoder_weight"] + weights["decoder_bias"]
    return torch.sigmoid(logits).squeeze(-1), penultimate_embedding


def relaxed_energy(probabilities, normalized_matrix):
    """Returns `p^T Q p`, the unsupervised loss of Schuetz et al."""
    return probabilities @ normalized_matrix @ probabilities


def pool(node_embeddings: np.ndarray) -> np.ndarray:
    """Pools `(n, d)` node embeddings to a `(3d,)` vector of per-dimension mean, max and population std."""
    if node_embeddings.ndim != 2 or node_embeddings.shape[0] == 0:
        raise ValueError(f"expected a non-empty (n, d) matrix, got {node_embeddings.shape}")
    return np.concatenate(
        [
            node_embeddings.mean(axis=0),
            node_embeddings.max(axis=0),
            node_embeddings.std(axis=0),
        ]
    )
