"""What kind of problem an instance is.

Plugins declare which types they handle, and `bench.core.config` checks they agree
before a run starts. A solver cannot tell a QUBO from a toy instance by its file path.
"""

from __future__ import annotations

KNOWN_PROBLEM_TYPES: frozenset[str] = frozenset(
    {
        # The toy reference type.
        "toy",
        # Quadratic unconstrained binary optimization: minimize x^T Q x over x in {0,1}^n.
        "qubo",
    }
)


def validate_problem_type(problem_type: str) -> str:
    """Return the problem type, or say what was expected instead."""
    if problem_type not in KNOWN_PROBLEM_TYPES:
        raise ValueError(
            f"unknown problem type {problem_type!r}; known types are {', '.join(sorted(KNOWN_PROBLEM_TYPES))}"
        )
    return problem_type
