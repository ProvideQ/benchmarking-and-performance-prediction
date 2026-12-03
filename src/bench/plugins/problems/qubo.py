"""What a QUBO instance is: its matrix convention, energies and quality. Not a plugin.

An instance is a square matrix Q (a `.npy` file, or ProvideQ's LP text, see `qubo_lp`) with

    E(x) = xᵀ Q x,    x ∈ {0, 1}ⁿ,

to be minimized. Linear coefficients sit on the diagonal (x² = x), and Q is symmetrized on
load, so a cross term b·x_i·x_j is Q_ij = Q_ji = b / 2. This is also what Qrisp's
`create_QUBO_cl_cost_function` evaluates, with the i-th bit of a bitstring as x_i.

A solver's trace scores the best state found so far between random guessing (0, the
expected energy of the uniform superposition) and the exact optimum (1):

    q(s) = (E_uniform − min_{s'≤s} ⟨H⟩(s')) / (E_uniform − E_opt)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench.plugins.problems.qubo_lp import parse_qubo_lp

# Two energies closer than this, relative to the reference's magnitude, are equal.
ENERGY_EQUALITY_TOLERANCE = 1e-9

# Assignments enumerated per batch by the brute-force optimum: 2^16 rows of n bits.
BRUTE_FORCE_CHUNK_BITS = 16


def load_qubo_matrix(instance_path: Path) -> np.ndarray:
    """The symmetrized matrix of a `.lp` or `.npy` instance. Raises ValueError if it is not a QUBO."""
    if Path(instance_path).suffix.lower() == ".lp":
        return parse_qubo_lp(Path(instance_path).read_text()).matrix
    matrix = np.load(instance_path, allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"expected a non-empty square matrix, got shape {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("the matrix holds non-finite coefficients")
    matrix = matrix.astype(np.float64)
    return (matrix + matrix.T) / 2.0


def energies(bitstrings: np.ndarray, qubo_matrix: np.ndarray) -> np.ndarray:
    """xᵀ Q x for every row of a (count, n) 0/1 array."""
    bitstrings = np.asarray(bitstrings, dtype=np.float64)
    return np.einsum("ki,ij,kj->k", bitstrings, qubo_matrix, bitstrings)


def uniform_expected_energy(qubo_matrix: np.ndarray) -> float:
    """E_uniform: the mean energy over all 2ⁿ assignments, in closed form.

    A uniformly random bit has E[x_i] = E[x_i²] = 1/2 and, for i ≠ j, E[x_i·x_j] = 1/4,
    so E[xᵀQx] = Σ_i Q_ii / 2 + Σ_{i≠j} Q_ij / 4. It is also the expected energy of QAOA's
    starting state, the uniform superposition, so it needs neither sampling nor a seed.
    """
    diagonal_sum = float(np.trace(qubo_matrix))
    off_diagonal_sum = float(qubo_matrix.sum()) - diagonal_sum
    return diagonal_sum / 2.0 + off_diagonal_sum / 4.0


def exact_minimum_energy(qubo_matrix: np.ndarray, chunk_bits: int = BRUTE_FORCE_CHUNK_BITS) -> float:
    """E_opt: the lowest energy of any assignment, by enumerating all 2ⁿ of them.

    Exponential by nature: fine to n ≈ 25, hopeless far beyond. Enumerated in batches,
    so memory stays bounded whatever n is.
    """
    num_variables = qubo_matrix.shape[0]
    assignment_count = 1 << num_variables
    bit_positions = np.arange(num_variables)
    chunk_size = 1 << chunk_bits

    minimum = np.inf
    for chunk_start in range(0, assignment_count, chunk_size):
        indices = np.arange(chunk_start, min(chunk_start + chunk_size, assignment_count))
        bitstrings = (indices[:, None] >> bit_positions) & 1
        minimum = min(minimum, float(energies(bitstrings, qubo_matrix).min()))
    return minimum


def _energies_are_equal(first: float, second: float) -> bool:
    return abs(first - second) <= ENERGY_EQUALITY_TOLERANCE * max(1.0, abs(first))


def anytime_quality(expected_energy: np.ndarray, uniform_energy: float, optimum_energy: float) -> np.ndarray:
    """q per step: the running minimum of ⟨H⟩, between E_uniform (0) and E_opt (1).

    A probe worse than the uniform start counts as no progress, not negative progress.
    q ≤ 1 holds even for shot estimates, since no measured energy lies below E_opt. All-NaN
    when every assignment has the same energy: there is nothing to optimize.
    """
    expected_energy = np.asarray(expected_energy, dtype=float)
    if _energies_are_equal(uniform_energy, optimum_energy):
        return np.full(expected_energy.shape, np.nan)

    # An evaluation that returned nothing is treated as no improvement.
    per_step = np.where(np.isfinite(expected_energy), expected_energy, uniform_energy)
    best_so_far = np.minimum.accumulate(np.minimum(per_step, uniform_energy))
    return (uniform_energy - best_so_far) / (uniform_energy - optimum_energy)
