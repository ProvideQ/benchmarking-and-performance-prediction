"""ProvideQ's QUBO instances as CPLEX LP text, read into and written from the matrix convention.

ProvideQ passes QUBOs between solvers as LP files, for example

    Minimize
      obj: 0 + [ -32.98 x1 * x1 + 32.98 x1 * x2 + ... ] / 2
    Subject To
    Binary
    x1 x2
    End

Its solvers read them with gurobipy, so this reader does what gurobipy does: the bracket's
"/ 2" halves every coefficient inside it, a bare number is a constant, and variables are
numbered in order of first appearance, objective first. Training and the prediction service
both use it, so a model always sees one conversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

LP_SECTION_KEYWORDS: dict[str, str] = {
    "minimize": "objective",
    "minimum": "objective",
    "min": "objective",
    "maximize": "maximize",
    "maximum": "maximize",
    "max": "maximize",
    "subject to": "constraints",
    "such that": "constraints",
    "st": "constraints",
    "s.t.": "constraints",
    "st.": "constraints",
    "bounds": "bounds",
    "bound": "bounds",
    "binary": "binary",
    "binaries": "binary",
    "bin": "binary",
    "general": "general",
    "generals": "general",
    "gen": "general",
    "end": "end",
}

LP_TOKEN_PATTERN = re.compile(
    r"\s*(?:"
    r"(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<operator>[-+*^\[\]/:])"
    r"|(?P<name>[A-Za-z_!\"#$%&(),.;?@'{}|~][^\s\-+*^\[\]/:<>=]*)"
    r")"
)

Token = tuple[str, str]
QuadraticTerm = tuple[str, str, float]


@dataclass(frozen=True)
class LpQubo:
    """A QUBO read from LP text."""

    matrix: np.ndarray
    # Index i of the matrix is variable_names[i].
    variable_names: tuple[str, ...]
    # Linear terms outside the quadratic bracket. They are part of the matrix, but a solver
    # that reads only the bracket (as ProvideQ's Qrisp QAOA does) never sees them.
    linear_terms_outside_bracket: int


def parse_qubo_lp(text: str) -> LpQubo:
    """The symmetric QUBO matrix of LP text. Raises ValueError for anything but an
    unconstrained minimization over binary variables.

    Linear and squared terms go on the diagonal (x² = x), and a cross term b·x_i·x_j is split
    as Q_ij = Q_ji = b / 2. A constant is accepted and dropped: it shifts every energy alike.
    """
    sections = _split_sections(text)
    if "maximize" in sections:
        raise ValueError("a QUBO instance must minimize; this LP maximizes")
    if "objective" not in sections:
        raise ValueError("the LP has no Minimize section")
    if sections.get("constraints", "").strip():
        raise ValueError("a QUBO has no constraints, but this LP's Subject To is not empty")

    variable_index: dict[str, int] = {}
    linear_terms, quadratic_terms = _ObjectiveReader(_tokenize(sections["objective"]), variable_index).read()
    binary_names = sections.get("binary", "").split()
    for name in binary_names:
        variable_index.setdefault(name, len(variable_index))
    non_binary = [name for name in variable_index if name not in set(binary_names)]
    if non_binary:
        raise ValueError(f"variables not declared Binary: {non_binary[:5]}")
    if not variable_index:
        raise ValueError("the LP declares no variables")

    matrix = np.zeros((len(variable_index), len(variable_index)), dtype=np.float64)
    for name, coefficient in linear_terms:
        matrix[variable_index[name], variable_index[name]] += coefficient
    for first_name, second_name, coefficient in quadratic_terms:
        first, second = variable_index[first_name], variable_index[second_name]
        if first == second:
            matrix[first, first] += coefficient
        else:
            matrix[first, second] += coefficient / 2.0
            matrix[second, first] += coefficient / 2.0
    if not np.all(np.isfinite(matrix)):
        raise ValueError("the LP holds non-finite coefficients")
    return LpQubo(matrix, tuple(variable_index), len(linear_terms))


def write_qubo_lp(qubo_matrix: np.ndarray) -> str:
    """LP text for a matrix, every term inside the quadratic bracket, variables x1..xn.

    `parse_qubo_lp` reads back the symmetrized matrix exactly. Every square is written first,
    zeros included, so that order of first appearance keeps x_i at index i-1.
    """
    symmetric = (qubo_matrix + qubo_matrix.T) / 2.0
    names = [f"x{index + 1}" for index in range(symmetric.shape[0])]
    # Coefficients are doubled to undo the bracket's "/ 2".
    terms = [f"{2.0 * symmetric[index, index]:+.17g} {name} * {name}" for index, name in enumerate(names)]
    for first in range(symmetric.shape[0]):
        for second in range(first + 1, symmetric.shape[0]):
            coefficient = 2.0 * symmetric[first, second]
            if coefficient != 0.0:
                terms.append(f"{2.0 * coefficient:+.17g} {names[first]} * {names[second]}")
    return f"Minimize\n  obj: [ {' '.join(terms)} ] / 2\n\nSubject To\n\nBinary\n{' '.join(names)}\n\nEnd\n"


def _split_sections(text: str) -> dict[str, str]:
    """Section name -> its text. Comments (a backslash to the line's end) are dropped."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("\\", 1)[0].strip()
        if not line:
            continue
        keyword, rest = _leading_keyword(line)
        if keyword == "end":
            break
        if keyword is not None:
            current = keyword
            sections.setdefault(current, [])
            if not rest:
                continue
            # A section may start on its keyword's line, as in "Minimize obj: ...".
            line = rest
        if current is None:
            raise ValueError(f"LP text before any section: {line!r}")
        sections[current].append(line)
    return {name: "\n".join(lines) for name, lines in sections.items()}


def _leading_keyword(line: str) -> tuple[str | None, str]:
    """The section a line opens, and what follows the keyword on that line."""
    words = line.split()
    # Two-word keywords first, so "subject to" wins over a variable named "subject".
    for length in (2, 1):
        keyword = LP_SECTION_KEYWORDS.get(" ".join(words[:length]).lower())
        if keyword is not None and len(words) >= length:
            return keyword, " ".join(words[length:])
    return None, line


def _tokenize(expression: str) -> list[Token]:
    tokens = []
    position = 0
    expression = expression.rstrip()
    while position < len(expression):
        match = LP_TOKEN_PATTERN.match(expression, position)
        if match is None or match.end() == position:
            raise ValueError(f"cannot read the LP objective at {expression[position : position + 20]!r}")
        tokens.append((match.lastgroup, match.group(match.lastgroup)))
        position = match.end()
    return tokens


class _ObjectiveReader:
    """Reads an objective's tokens into linear and quadratic terms, registering variables."""

    def __init__(self, tokens: list[Token], variable_index: dict[str, int]) -> None:
        self.tokens = tokens
        self.position = 0
        self.variable_index = variable_index

    def read(self) -> tuple[list[tuple[str, float]], list[QuadraticTerm]]:
        # An optional row label, "obj:".
        if len(self.tokens) >= 2 and self.tokens[0][0] == "name" and self.tokens[1] == ("operator", ":"):
            self.position = 2
        linear_terms: list[tuple[str, float]] = []
        quadratic_terms: list[QuadraticTerm] = []
        while not self._done():
            if self._at(("operator", "[")):
                quadratic_terms.extend(self._bracket())
                continue
            coefficient, had_number = self._signed_coefficient()
            if self._at(("operator", "[")):
                if had_number or coefficient != 1.0:
                    raise ValueError("a coefficient or minus sign in front of the quadratic bracket is not supported")
            elif self._kind() == "name":
                linear_terms.append((self._variable(), coefficient))
            elif not had_number and not self._done():
                raise ValueError(f"unexpected {self.tokens[self.position][1]!r} in the LP objective")
            # Otherwise a constant, which is dropped.
        return linear_terms, quadratic_terms

    def _bracket(self) -> list[QuadraticTerm]:
        """[ c x * y + c x ^ 2 ... ] optionally followed by / number."""
        self._expect(("operator", "["))
        terms = []
        while not self._done() and not self._at(("operator", "]")):
            coefficient, _ = self._signed_coefficient()
            first = self._variable()
            if self._at(("operator", "^")):
                self.position += 1
                if self._kind() != "number" or float(self._take()) != 2.0:
                    raise ValueError("only squares (^2) are allowed in the quadratic bracket")
                second = first
            else:
                self._expect(("operator", "*"))
                second = self._variable()
            terms.append((first, second, coefficient))
        self._expect(("operator", "]"))
        divisor = 1.0
        if self._at(("operator", "/")):
            self.position += 1
            if self._kind() != "number":
                raise ValueError("expected a number after '/' following the quadratic bracket")
            divisor = float(self._take())
        return [(first, second, coefficient / divisor) for first, second, coefficient in terms]

    def _signed_coefficient(self) -> tuple[float, bool]:
        """Any signs and an optional number; whether a number was present."""
        sign = 1.0
        while self._at(("operator", "+")) or self._at(("operator", "-")):
            if self._take() == "-":
                sign = -sign
        if self._kind() == "number":
            return sign * float(self._take()), True
        return sign, False

    def _variable(self) -> str:
        if self._kind() != "name":
            raise ValueError("expected a variable in the LP objective")
        name = self._take()
        self.variable_index.setdefault(name, len(self.variable_index))
        return name

    def _expect(self, token: Token) -> None:
        if not self._at(token):
            found = self.tokens[self.position][1] if not self._done() else "the end"
            raise ValueError(f"expected {token[1]!r} in the LP objective, found {found!r}")
        self.position += 1

    def _at(self, token: Token) -> bool:
        return not self._done() and self.tokens[self.position] == token

    def _kind(self) -> str | None:
        return None if self._done() else self.tokens[self.position][0]

    def _take(self) -> str:
        value = self.tokens[self.position][1]
        self.position += 1
        return value

    def _done(self) -> bool:
        return self.position >= len(self.tokens)
