"""Tests for the QUBO GNN feature extractor."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")

from bench.core.features import ExtractionFailure, FailureReason
from bench.plugins.features.qubo_gnn import (
    EMBEDDING_COLUMNS,
    SCALE_HINT_COLUMNS,
    QuboGnnFeatureExtractor,
    load_weights,
)
from bench.plugins.features.qubo_gnn_model import EMBEDDING_DIM, initial_weights, pool
from bench.plugins.features.qubo_volpe import FEATURE_NAMES as VOLPE_FEATURE_NAMES
from bench.plugins.features.qubo_volpe import compute_volpe_features


@pytest.fixture
def extractor() -> QuboGnnFeatureExtractor:
    """Returns an untrained encoder, so no checkpoint is needed."""
    return QuboGnnFeatureExtractor(random_seed=0)


def symmetric_qubo(num_variables: int, seed: int = 0) -> np.ndarray:
    random_generator = np.random.default_rng(seed)
    matrix = random_generator.uniform(-1.0, 1.0, size=(num_variables, num_variables))
    return (matrix + matrix.T) / 2.0


def write(tmp_path, matrix: np.ndarray, name: str = "instance"):
    path = tmp_path / f"{name}.npy"
    np.save(path, matrix)
    return path


def embedding_of(extractor, path) -> np.ndarray:
    row = extractor.extract(path)
    assert not isinstance(row, ExtractionFailure), row
    return np.array([float(row[column]) for column in EMBEDDING_COLUMNS])


def test_rescaling_the_matrix_moves_only_the_scale_hint(extractor, tmp_path):
    matrix = symmetric_qubo(15, seed=7)

    base = extractor.extract(write(tmp_path, matrix, "base"))
    scaled = extractor.extract(write(tmp_path, 10.0 * matrix, "scaled"))

    assert [base[column] for column in EMBEDDING_COLUMNS] == [scaled[column] for column in EMBEDDING_COLUMNS]
    assert float(scaled["log_max_abs_coefficient"]) - float(base["log_max_abs_coefficient"]) == pytest.approx(
        np.log(10.0)
    )


def test_renumbering_the_variables_does_not_change_the_embedding(extractor, tmp_path):
    matrix = symmetric_qubo(15, seed=11)
    permutation = np.random.default_rng(3).permutation(15)

    original = embedding_of(extractor, write(tmp_path, matrix, "original"))
    permuted = embedding_of(extractor, write(tmp_path, matrix[np.ix_(permutation, permutation)], "permuted"))

    # exact only to float32 precision
    assert permuted == pytest.approx(original, abs=1e-5)


def test_the_column_set_does_not_depend_on_the_instance(extractor, tmp_path):
    """Shards take their CSV header from the first row, so varying columns would corrupt the merge."""
    small = extractor.extract(write(tmp_path, symmetric_qubo(5), "small"))
    large = extractor.extract(write(tmp_path, symmetric_qubo(40), "large"))

    assert list(small) == list(large)
    assert list(small) == ["instance", *EMBEDDING_COLUMNS, *SCALE_HINT_COLUMNS, *VOLPE_FEATURE_NAMES]
    assert len(EMBEDDING_COLUMNS) == 3 * EMBEDDING_DIM


def test_one_variable_pools_to_zero_spread_rather_than_nan():
    """Uses the population std; NaN would be read downstream as 'not computed'."""
    pooled = pool(np.array([[1.0, 2.0]]))
    assert np.all(np.isfinite(pooled))
    assert pooled[4:] == pytest.approx([0.0, 0.0])


def test_extraction_is_deterministic(extractor, tmp_path):
    path = write(tmp_path, symmetric_qubo(12))
    assert extractor.extract(path) == extractor.extract(path)


def test_untrained_weights_come_from_the_seed(tmp_path):
    path = write(tmp_path, symmetric_qubo(12))
    same = [embedding_of(QuboGnnFeatureExtractor(random_seed=0), path) for _ in range(2)]
    other = embedding_of(
        QuboGnnFeatureExtractor(random_seed=1),
        path,
    )

    assert same[0] == pytest.approx(same[1])
    assert not np.allclose(same[0], other)


def test_volpe_columns_are_the_ones_qubo_volpe_would_have_produced(tmp_path):
    matrix = symmetric_qubo(14, seed=5)
    row = QuboGnnFeatureExtractor(random_seed=0).extract(write(tmp_path, matrix))
    expected = compute_volpe_features(matrix)

    for name in VOLPE_FEATURE_NAMES:
        assert float(row[name]) == pytest.approx(expected[name])


def test_an_all_zero_matrix_is_a_failure_not_a_row(extractor, tmp_path):
    failure = extractor.extract(write(tmp_path, np.zeros((6, 6))))
    assert isinstance(failure, ExtractionFailure)
    assert failure.reason is FailureReason.PARSE_ERROR


@pytest.mark.parametrize(
    ("name", "content"),
    [("not_square", np.zeros((3, 5))), ("not_a_matrix", np.arange(5.0))],
)
def test_a_matrix_that_is_not_a_qubo_is_a_failure(extractor, tmp_path, name, content):
    failure = extractor.extract(write(tmp_path, content, name))
    assert isinstance(failure, ExtractionFailure)
    assert failure.reason is FailureReason.PARSE_ERROR


def test_an_unreadable_instance_is_a_failure(extractor, tmp_path):
    path = tmp_path / "truncated.npy"
    path.write_bytes(b"not an npy file")
    failure = extractor.extract(path)
    assert isinstance(failure, ExtractionFailure)
    assert failure.reason is FailureReason.PARSE_ERROR


def test_precheck_rejects_a_checkpoint_of_the_wrong_shape(tmp_path):
    wrong = {name: array[..., :1] for name, array in initial_weights(0).items()}
    path = tmp_path / "wrong.npz"
    np.savez(path, **wrong)

    with pytest.raises(ValueError, match="needs"):
        load_weights(path)
    with pytest.raises(ValueError):
        QuboGnnFeatureExtractor(checkpoint=path).precheck()


def test_precheck_explains_a_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="gnn-pretrain"):
        QuboGnnFeatureExtractor(checkpoint=tmp_path / "absent.npz").precheck()


def test_untrained_needs_no_checkpoint(tmp_path):
    QuboGnnFeatureExtractor(random_seed=0, checkpoint=tmp_path / "absent.npz").precheck()


def test_the_version_pins_the_weights_that_produced_the_columns(tmp_path):
    path = tmp_path / "weights.npz"
    np.savez(path, **initial_weights(0))

    trained = QuboGnnFeatureExtractor(checkpoint=path).describe_version()
    untrained = QuboGnnFeatureExtractor(random_seed=4).describe_version()

    assert trained["architecture"] == untrained["architecture"]
    assert len(trained["weights_sha256"]) == 64
    assert untrained["weights"] == "untrained/seed-4"
    assert "weights_sha256" not in untrained


def test_version_survives_an_absent_checkpoint():
    """The conformance test describes every extractor, also on hosts without a checkpoint."""
    version = QuboGnnFeatureExtractor(checkpoint="does/not/exist.npz").describe_version()
    assert version["qubo_gnn"] == "1"
    assert "weights_sha256" not in version
