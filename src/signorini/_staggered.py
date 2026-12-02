"""Staggered projections (paper Alg. 7), shared by ``ncp.staggered`` and
``lcp.staggered``.

The contact problem is split into two interleaved QPs, solved alternately
until the outer stopping criterion is met::

    lam_N <- argmin_{lam_N >= 0}                1/2 lam_N^T G_NN lam_N + (g_N + G_NT lam_T)^T lam_N
    lam_T <- argmin_{lam_T,i in F(mu_i lam_N,i)} 1/2 lam_T^T G_TT lam_T + (g_T + G_TN lam_N)^T lam_T

where ``F(r)`` is the disk of radius ``r`` (NCP) or the box ``||.||_inf <= r``
(LCP). Both QPs are convex and solved with ADMM, as suggested in the paper;
each ADMM is warm started with the multipliers and ``rho`` of the previous
outer iteration.

Note: line 2 of Alg. 7 reads ``g_N <- g_T + G_NT lam_T``; ``g_T`` is a typo
for ``g_N``.
"""

import time
from collections.abc import Callable

import numpy as np

from signorini import _admm
from signorini.problem import ContactProblem, SolverInfo

INNER_EPS_FACTOR = 0.1  # default sub-problem tolerance: a tenth of the outer eps

Residual = Callable[[ContactProblem, np.ndarray], float]


def staggered(
    problem: ContactProblem,
    lam0: np.ndarray | None,
    eps: float,
    max_iter: int,
    *,
    project_tangent: Callable[[np.ndarray, float], np.ndarray],
    residual: Residual,
    inner_eps: float | None,
    inner_max_iter: int,
) -> tuple[np.ndarray, SolverInfo]:
    """Alternate normal and tangent QPs; see the module docstring."""
    start = time.perf_counter()
    G, g, mu, nc = problem.G_eff, problem.g, problem.mu, problem.nc
    N, T = problem.normal_idx, problem.tangent_idx
    G_NN, G_NT = G[np.ix_(N, N)], G[np.ix_(N, T)]
    G_TT, G_TN = G[np.ix_(T, T)], G[np.ix_(T, N)]
    lam = np.zeros(3 * nc) if lam0 is None else np.array(lam0, dtype=np.float64)
    inner_eps = INNER_EPS_FACTOR * eps if inner_eps is None else inner_eps
    gamma_n, gamma_t = np.zeros(nc), np.zeros(2 * nc)
    rho_n, rho_t = _admm.default_rho(G_NN), _admm.default_rho(G_TT)

    def project_tangents(x, radii):
        out = np.empty_like(x)
        for i in range(nc):
            out[2 * i : 2 * i + 2] = project_tangent(x[2 * i : 2 * i + 2], radii[i])
        return out

    residuals = []
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        g_n = g[N] + G_NT @ lam[T]
        state = _admm.solve_qp(
            G_NN, g_n, lambda x: np.maximum(x, 0.0), lam[N], gamma_n,
            rho=rho_n, eps=inner_eps, max_iter=inner_max_iter,
        )
        lam[N], gamma_n, rho_n = state.z, state.gamma, state.rho
        g_t = g[T] + G_TN @ lam[N]
        radii = mu * lam[N]
        state = _admm.solve_qp(
            G_TT, g_t, lambda x: project_tangents(x, radii), lam[T], gamma_t,
            rho=rho_t, eps=inner_eps, max_iter=inner_max_iter,
        )
        lam[T], gamma_t, rho_t = state.z, state.gamma, state.rho
        residuals.append(residual(problem, lam))
        if residuals[-1] <= eps:
            converged = True
            break

    info = SolverInfo(n_iter, converged, residuals, time.perf_counter() - start)
    return lam, info
