"""Every plugin the pipeline knows about, imported so it registers itself.

Importing this module populates the registries in `bench.core.registry`. Discovery is
explicit, so a missing plugin is an ImportError at load.
"""

from __future__ import annotations

from bench.plugins.datasets import qubo_synthetic, toy_synthetic
from bench.plugins.features import qubo_gnn, qubo_volpe, toy_features
from bench.plugins.solvers import (
    provideq_qrisp_qubo,
    qrisp_qaoa,
    toy_anytime_solver,
    toy_solver,
)
from bench.plugins.tasks import anytime_curve, runtime_aft
