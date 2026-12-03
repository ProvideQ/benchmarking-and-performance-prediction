"""The QUBO instance convention, the synthetic dataset, the Volpe features, and the quality."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from bench.plugins.datasets.qubo_synthetic import QuboSyntheticDataset, generate_instance
from bench.plugins.features.qubo_volpe import QuboVolpeFeatureExtractor, compute_volpe_features
from bench.plugins.problems.qubo import (
    anytime_quality,
    energies,
    exact_minimum_energy,
    load_qubo_matrix,
    uniform_expected_energy,
)


def all_bitstrings(num_variables: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=num_variables)))


def test_loading_symmetrizes_without_changing_any_energy(tmp_path):
    upper_triangular = np.array([[1.0, 4.0, 0.0], [0.0, -2.0, 6.0], [0.0, 0.0, 3.0]])
    path = tmp_path / "upper.npy"
    np.save(path, upper_triangular)

    loaded = load_qubo_matrix(path)

    assert np.allclose(loaded, loaded.T)
    bitstrings = all_bitstrings(3)
    assert np.allclose(energies(bitstrings, loaded), energies(bitstrings, upper_triangular))


def test_a_non_square_matrix_is_refused(tmp_path):
    path = tmp_path / "bad.npy"
    np.save(path, np.ones((2, 3)))

    with pytest.raises(ValueError):
        load_qubo_matrix(path)


def test_volpe_features_on_a_hand_computed_matrix():
    # H(x) = 2·x0 − 4·x2 + 6·x0·x1 − 2·x1·x2, stored with couplings split in half.
    matrix = np.array([[2.0, 3.0, 0.0], [3.0, 0.0, -1.0], [0.0, -1.0, -4.0]])

    features = compute_volpe_features(matrix)

    assert features["num_variables"] == 3
    assert features["num_nonzero_first_order_terms"] == 2
    assert features["num_nonzero_second_order_terms"] == 2
    assert features["mean_nonzero_first_order_terms"] == pytest.approx(-1.0)
    assert features["variance_nonzero_first_order_terms"] == pytest.approx(9.0)
    # b_ij = 2·Q_ij: the couplings are 6 and −2, not 3 and −1.
    assert features["mean_nonzero_second_order_terms"] == pytest.approx(2.0)
    assert features["variance_nonzero_second_order_terms"] == pytest.approx(16.0)
    # Over [2, −4, 6, −2]: mean 0.5, mean of squares 15, so variance 15 − 0.25.
    assert features["mean_all_nonzero_coefficients"] == pytest.approx(0.5)
    assert features["variance_all_nonzero_coefficients"] == pytest.approx(14.75)


def test_an_empty_category_is_missing_not_zero(tmp_path):
    no_linear_terms = np.array([[0.0, 1.0], [1.0, 0.0]])
    path = tmp_path / "coupling_only.npy"
    np.save(path, no_linear_terms)

    row = QuboVolpeFeatureExtractor().extract(path)

    assert row["mean_nonzero_first_order_terms"] == ""
    assert row["variance_nonzero_first_order_terms"] == ""
    assert float(row["mean_nonzero_second_order_terms"]) == pytest.approx(2.0)


def test_a_name_always_generates_the_same_matrix(tmp_path):
    first = QuboSyntheticDataset(root=tmp_path / "first")
    second = QuboSyntheticDataset(root=tmp_path / "second")

    first.instances(families=["random", "maxcut"], sizes=[6], instances_per_size=2)
    # A different selection that shares one instance.
    second.instances(families=["maxcut"], sizes=[6, 8], instances_per_size=1)

    shared = "maxcut_n06_000.npy"
    assert np.array_equal(np.load(first.instance_path(shared)), np.load(second.instance_path(shared)))
    assert not np.array_equal(generate_instance("random_n06_000.npy"), generate_instance("random_n06_001.npy"))


@pytest.mark.parametrize("name", ["random_n07_003.npy", "maxcut_n07_003.npy"])
def test_generated_matrices_follow_the_convention(name):
    matrix = generate_instance(name)

    assert matrix.shape == (7, 7)
    assert np.allclose(matrix, matrix.T)
    assert np.any(matrix[np.triu_indices(7, k=1)] != 0.0), "an instance with no coupling is not worth solving"


def test_maxcut_energy_is_minus_the_cut_weight():
    matrix = generate_instance("maxcut_n06_000.npy")
    weights = np.triu(matrix, k=1)

    for bits in all_bitstrings(6):
        cut = sum(weights[i, j] for i in range(6) for j in range(i + 1, 6) if bits[i] != bits[j])
        assert energies(bits[None, :], matrix)[0] == pytest.approx(-cut)


@pytest.mark.parametrize("name", ["random_n09_004.npy", "maxcut_n09_004.npy"])
def test_the_uniform_expected_energy_is_the_mean_over_every_assignment(name):
    matrix = generate_instance(name)

    assert uniform_expected_energy(matrix) == pytest.approx(energies(all_bitstrings(9), matrix).mean())


def test_the_exact_optimum_is_the_minimum_over_every_assignment_across_chunks():
    matrix = generate_instance("random_n09_005.npy")
    enumerated_minimum = energies(all_bitstrings(9), matrix).min()

    # Chunks of 8 assignments, so the enumeration crosses many chunk boundaries.
    assert exact_minimum_energy(matrix, chunk_bits=3) == pytest.approx(enumerated_minimum)
    assert exact_minimum_energy(matrix) == pytest.approx(enumerated_minimum)


def test_anytime_quality_runs_from_random_guessing_to_the_optimum():
    uniform, optimum = 0.0, -8.0
    # A probe worse than random guessing, progress, a relapse, then the optimum itself.
    expected_energy = np.array([1.0, -2.0, -1.0, -6.0, -8.0])

    quality = anytime_quality(expected_energy, uniform, optimum)

    assert np.allclose(quality, [0.0, 0.25, 0.25, 0.75, 1.0])


def test_anytime_quality_need_not_reach_one():
    quality = anytime_quality(np.array([-1.0, -3.0, -2.0]), 0.0, -10.0)

    assert np.allclose(quality, [0.1, 0.3, 0.3])


def test_anytime_quality_is_undefined_only_for_a_flat_energy():
    quality = anytime_quality(np.array([2.0, 2.0]), 2.0, 2.0)

    assert np.isnan(quality).all()
