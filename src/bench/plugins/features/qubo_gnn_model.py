"""The QUBO graph encoder, shared by the qubo_gnn extractor and its training script, so
both run the same forward pass.

    h^(0)   = X W_enc + b_enc
    h^(l+1) = h^(l) + relu(h^(l) W_self + A_hat h^(l) W_neigh + b)
    p       = sigmoid(h^(L) W_dec + b_dec)

A_hat is the symmetric-normalized absolute-coupling operator (eigenvalues in [0, 2], so the
residual stack stays stable). p is the relaxed assignment the unsupervised loss scores; the
embedding is h^(L-1), before the loss-specific decoder.

The architecture is a constant, not a config key: the weights have its shape, and other
widths are a different feature set. Matrices are dense, which is fine to a few thousand
variables. The parameters are a dict of arrays: what the optimizer updates is what is saved.
"""

from __future__ import annotations

import numpy as np

# The embedding width per node. Pooling triples it: [mean, max, std].
EMBEDDING_DIM = 16
NUM_LAYERS = 4
# [Q_ii, mean |Q_ij| over j != i, fraction of the other variables i couples to].
NODE_INPUT_DIM = 3

# Guards a division by a degree that is zero for an isolated variable.
DEGREE_FLOOR = 1e-12

# Recorded by the pretrainer, so a checkpoint says which shape it was fitted to.
ARCHITECTURE_SIZES = {
    "embedding_dim": EMBEDDING_DIM,
    "num_layers": NUM_LAYERS,
    "node_input_dim": NODE_INPUT_DIM,
}


def normalize(qubo_matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """The matrix rescaled to `max|Q_ij| = 1`, and the scale that was divided out.

    Two QUBOs that differ only by a positive factor describe the same problem -- the
    same optimum, the same ordering of assignments -- so the encoder should not see a
    difference. It reads the normalized matrix, and the magnitude comes back as a
    feature of its own rather than being lost.
    """
    max_absolute_coefficient = float(np.abs(qubo_matrix).max())
    if max_absolute_coefficient == 0.0:
        raise ValueError("every coefficient is zero: the matrix describes no problem")
    return qubo_matrix / max_absolute_coefficient, max_absolute_coefficient


def _off_diagonal_absolute(normalized_matrix: np.ndarray) -> np.ndarray:
    couplings = np.abs(normalized_matrix).copy()
    np.fill_diagonal(couplings, 0.0)
    return couplings


def node_inputs(normalized_matrix: np.ndarray) -> np.ndarray:
    """One row of shape (3,) per variable.

    The linear coefficient, plus two local structural terms. The couplings are
    averaged rather than summed, and the neighbour count expressed as a fraction,
    so a variable in a dense n = 64 instance and one in a dense n = 8 instance
    present the same numbers -- the corpus spans a wide range of n, and an input
    that grew with n would make the two incomparable.
    """
    num_variables = normalized_matrix.shape[0]
    couplings = _off_diagonal_absolute(normalized_matrix)

    linear_coefficient = np.diag(normalized_matrix)
    if num_variables > 1:
        mean_absolute_coupling = couplings.sum(axis=1) / (num_variables - 1)
        coupled_fraction = np.count_nonzero(couplings, axis=1) / (num_variables - 1)
    else:
        # A single variable couples to nothing; there is no denominator to divide by.
        mean_absolute_coupling = np.zeros(1)
        coupled_fraction = np.zeros(1)

    return np.column_stack([linear_coefficient, mean_absolute_coupling, coupled_fraction])


def diffusion_operator(normalized_matrix: np.ndarray) -> np.ndarray:
    """`D^(-1/2) |Q| D^(-1/2)` over the off-diagonal couplings.

    The absolute value is deliberate: this is the operator that decides who mixes with
    whom, and two variables coupled by -0.9 are as strongly interacting as two coupled
    by +0.9. The sign is information about the objective, and it reaches the network
    through the node inputs and the loss, not through the mixing weights.
    """
    couplings = _off_diagonal_absolute(normalized_matrix)
    weighted_degree = couplings.sum(axis=1)
    inverse_square_root = np.where(weighted_degree > 0.0, 1.0 / np.sqrt(np.maximum(weighted_degree, DEGREE_FLOOR)), 0.0)
    return inverse_square_root[:, None] * couplings * inverse_square_root[None, :]


def initial_weights(seed: int) -> dict[str, np.ndarray]:
    """Glorot-uniform parameters, from the seed alone.

    Used twice: as the starting point for pretraining, and as the whole model when the
    extractor is asked for an untrained encoder. That second use is why this is seeded
    and reproducible rather than drawn from whatever global state is lying around.
    """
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
    """`(probabilities, penultimate_embedding)` for one instance.

    Every argument is a torch tensor: the trainer passes parameters that require a
    gradient, the extractor passes constants under `no_grad`, and the arithmetic is
    the same either way.
    """
    import torch

    node_embeddings = node_features @ weights["encoder_weight"] + weights["encoder_bias"]

    penultimate_embedding = node_embeddings
    for layer in range(NUM_LAYERS):
        # Captured before each update, so after the last one this holds the input to
        # the final layer -- h^(L-1), the layer the embedding is read from.
        penultimate_embedding = node_embeddings
        neighbour_message = operator @ (node_embeddings @ weights[f"neighbour_weight_{layer}"])
        node_embeddings = node_embeddings + torch.relu(
            node_embeddings @ weights[f"self_weight_{layer}"] + neighbour_message + weights[f"layer_bias_{layer}"]
        )

    logits = node_embeddings @ weights["decoder_weight"] + weights["decoder_bias"]
    return torch.sigmoid(logits).squeeze(-1), penultimate_embedding


def relaxed_energy(probabilities, normalized_matrix):
    """`p^T Q p`, the objective evaluated at a relaxed assignment.

    Schuetz et al.'s unsupervised loss: the network is scored on how good an assignment
    it proposes, so it never needs a label. The diagonal needs no special case --
    `Q_ii p_i p_i` is exactly the `p_i^2` relaxation of the linear term `Q_ii x_i`,
    which agrees with the binary objective wherever `p` saturates.
    """
    return probabilities @ normalized_matrix @ probabilities


def pool(node_embeddings: np.ndarray) -> np.ndarray:
    """`(n, d)` node embeddings to a fixed `(3d,)` vector.

    Per-dimension mean, max and standard deviation: the central tendency, the extreme,
    and the spread. Three summaries that survive any variable count, and all three are
    invariant to the order the variables happen to be listed in -- the embedding of a
    QUBO must not depend on how its rows were numbered.

    The standard deviation is the population one, so a single-variable instance yields
    zeros rather than NaN.
    """
    if node_embeddings.ndim != 2 or node_embeddings.shape[0] == 0:
        raise ValueError(f"expected a non-empty (n, d) matrix, got {node_embeddings.shape}")
    return np.concatenate(
        [
            node_embeddings.mean(axis=0),
            node_embeddings.max(axis=0),
            node_embeddings.std(axis=0),
        ]
    )
