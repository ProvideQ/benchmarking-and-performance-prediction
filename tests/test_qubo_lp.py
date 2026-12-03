"""ProvideQ's LP format against this repository's QUBO matrix convention.

`tests/data/provideq_qubo.lp` is a verbatim copy of ProvideQ's example instance
(toolbox-server: toolbox/src/main/resources/edu/kit/provideq/toolbox/solvers/qubo/qubo.lp).
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from bench.plugins.features.qubo_volpe import QuboVolpeFeatureExtractor
from bench.plugins.problems.qubo import energies, load_qubo_matrix
from bench.plugins.problems.qubo_lp import parse_qubo_lp, write_qubo_lp

PROVIDEQ_EXAMPLE = Path(__file__).parent / "data" / "provideq_qubo.lp"


def all_bitstrings(num_variables: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=num_variables)))


def energy_from_terms(bits, linear, quadratic, constant):
    """The LP objective evaluated term by term, the way a reader of the file would."""
    value = constant
    for index, coefficient in linear.items():
        value += coefficient * bits[index]
    for (first, second), coefficient in quadratic.items():
        value += coefficient * bits[first] * bits[second]
    return value


def test_the_provideq_example_halves_the_bracket():
    parsed = parse_qubo_lp(PROVIDEQ_EXAMPLE.read_text())

    assert parsed.variable_names == ("x1", "x2", "x3", "x4")
    assert np.allclose(parsed.matrix, parsed.matrix.T)
    # "-32.98 x1 * x1" inside "[ ... ] / 2" is -16.49 on the diagonal, as gurobipy reads it.
    assert parsed.matrix[0, 0] == pytest.approx(-32.984845004941285 / 2)
    # "32.98 x1 * x2" inside the bracket is 16.49 in total, split over Q_12 and Q_21.
    assert parsed.matrix[0, 1] == pytest.approx(32.984845004941285 / 4)


def test_every_energy_matches_the_objective_term_by_term():
    text = """\\ a comment line
Minimize
 obj: 3.5 + 2 x + -1.5 y - z
   + [ 4 x * y - 6 y * z + 2 z ^ 2 + 1e1 x * x ] / 2
Subject To
Binary
 x y
 z
End
"""
    parsed = parse_qubo_lp(text)
    linear = {0: 2.0, 1: -1.5, 2: -1.0}
    quadratic = {(0, 1): 2.0, (1, 2): -3.0, (2, 2): 1.0, (0, 0): 5.0}

    bitstrings = all_bitstrings(3)
    expected = [energy_from_terms(bits, linear, quadratic, 0.0) for bits in bitstrings]
    assert np.allclose(energies(bitstrings, parsed.matrix), expected)


def test_sections_may_start_on_their_keyword_line_as_gurobipy_allows():
    compact = "Minimize obj: [ 4 x * y + 2 y ^ 2.0 ] / 2\nSubject To\nBinary x y\nEnd\n"
    spread = "Minimize\n obj: [ 4 x * y + 2 y ^ 2 ] / 2\nSubject To\nBinary\n x y\nEnd\n"

    assert np.array_equal(parse_qubo_lp(compact).matrix, parse_qubo_lp(spread).matrix)


def test_load_qubo_matrix_reads_lp_files_so_every_extractor_does(tmp_path):
    lp_path = tmp_path / "instance.lp"
    lp_path.write_text(PROVIDEQ_EXAMPLE.read_text())

    assert np.allclose(load_qubo_matrix(lp_path), parse_qubo_lp(lp_path.read_text()).matrix)
    features = QuboVolpeFeatureExtractor().extract(lp_path)
    assert float(features["num_variables"]) == 4.0
    assert float(features["num_nonzero_second_order_terms"]) == 6.0


@pytest.mark.parametrize(
    "text, complaint",
    [
        ("Maximize\n obj: x\nBinary\n x\nEnd\n", "minimize"),
        ("Minimize\n obj: x + y\nSubject To\n c1: x + y <= 1\nBinary\n x y\nEnd\n", "constraints"),
        ("Minimize\n obj: x + y\nBinary\n x\nEnd\n", "Binary"),
        ("Minimize\n obj: - [ x * y ] / 2\nBinary\n x y\nEnd\n", "bracket"),
    ],
)
def test_what_is_not_a_qubo_is_refused(text, complaint):
    with pytest.raises(ValueError, match=complaint):
        parse_qubo_lp(text)


def test_agrees_with_gurobipy_which_provideq_solvers_read_lp_with(tmp_path):
    gurobipy = pytest.importorskip("gurobipy")
    random_generator = np.random.default_rng(7)
    names = [f"x{index}" for index in range(1, 7)]
    linear = " ".join(f"{random_generator.normal():+.6f} {name}" for name in names[:3])
    quadratic = " ".join(
        f"{random_generator.normal():+.6f} {first} * {second}"
        for first, second in itertools.combinations_with_replacement(names, 2)
    )
    text = f"Minimize\n obj: {linear} + [ {quadratic} ] / 2\nSubject To\nBinary\n{' '.join(names)}\nEnd\n"
    lp_path = tmp_path / "random.lp"
    lp_path.write_text(text)

    model = gurobipy.read(str(lp_path))
    objective = model.getObjective()
    order = [variable.VarName for variable in model.getVars()]
    parsed = parse_qubo_lp(text)
    assert list(parsed.variable_names) == order

    for bits in all_bitstrings(len(names)):
        values = dict(zip(order, bits, strict=True))
        gurobi_energy = sum(
            objective.getCoeff(term) * values[objective.getVar1(term).VarName] * values[objective.getVar2(term).VarName]
            for term in range(objective.size())
        )
        linear_part = objective.getLinExpr()
        gurobi_energy += sum(
            linear_part.getCoeff(term) * values[linear_part.getVar(term).VarName] for term in range(linear_part.size())
        )
        assert float(energies(bits[None, :], parsed.matrix)[0]) == pytest.approx(gurobi_energy)


def test_write_qubo_lp_round_trips_exactly_even_with_zero_coefficients():
    matrix = np.random.default_rng(3).normal(size=(6, 6))
    matrix[0, 4] = matrix[4, 0] = 0.0
    matrix[2, 2] = 0.0

    parsed = parse_qubo_lp(write_qubo_lp(matrix))

    assert parsed.variable_names == tuple(f"x{index}" for index in range(1, 7))
    assert np.array_equal(parsed.matrix, (matrix + matrix.T) / 2.0)
    assert parsed.linear_terms_outside_bracket == 0
