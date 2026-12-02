"""Metrics on contact solutions.

For now: the shared machinery of the stopping criterion (README, "Stopping
criterion"). Each model module (``lcp``, ``ccp``, ``ncp``, ``raisim``) defines
its own ``residual`` from a per-contact function with :func:`eps_abs`.
Physical diagnostics for the experiments (Signorini / MDP violation,
energy, internal forces) belong here as well.
"""

from collections.abc import Callable

import numpy as np

from signorini.problem import ContactProblem

# (lam_i, c_i, mu_i) -> max(eps_p, eps_d, eps_c) for one contact
ContactResidual = Callable[[np.ndarray, np.ndarray, float], float]


def eps_abs(problem: ContactProblem, lam: np.ndarray, contact_residual: ContactResidual) -> float:
    """``eps_abs = max_i contact_residual(lam_i, c_i, mu_i)`` with ``c = G_eff lam + g``."""
    c = problem.contact_velocity(lam)
    eps = 0.0
    for i in range(problem.nc):
        b = problem.block(i)
        eps = max(eps, contact_residual(lam[b], c[b], problem.mu[i]))
    return eps
