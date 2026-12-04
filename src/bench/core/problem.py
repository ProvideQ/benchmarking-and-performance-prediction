"""Problem types, which plugins declare and `bench.core.config` checks for agreement."""

from __future__ import annotations

KNOWN_PROBLEM_TYPES: frozenset[str] = frozenset(
    {
        # toy reference type
        "toy",
        # Quadratic unconstrained binary optimization: minimize x^T Q x over x in {0,1}^n.
        "qubo",
    }
)


def validate_problem_type(problem_type: str) -> str:
    """Returns the problem type if it is known, else raises."""
    if problem_type not in KNOWN_PROBLEM_TYPES:
        raise ValueError(
            f"unknown problem type {problem_type!r}; known types are {', '.join(sorted(KNOWN_PROBLEM_TYPES))}"
        )
    return problem_type
