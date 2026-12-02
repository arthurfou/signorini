"""Generic per-contact (Gauss-Seidel) loop, shared by ``lcp.pgs``, ``ccp.pgs``,
``ncp.pgs`` and ``raisim.bisection``.

Every such solver sweeps over the contacts and, for contact ``i``, computes a
new block ``lam_i*`` from the diagonal block ``G_ii`` and the current contact
velocity ``c_i = (G lam + g)_i``; it then applies the relaxation of the paper
(eq. 25 and Alg. 5, line 12)::

    lam_i <- (1 - alpha) lam_i + alpha lam_i*

``alpha = 1`` is plain Gauss-Seidel, ``alpha > 1`` over-relaxation.
"""

import itertools
import time
from collections.abc import Callable, Iterator

import numpy as np

from signorini.problem import ContactProblem, SolverInfo

# (G_ii, lam_i, c_i, mu_i) -> new lam_i
LocalSolve = Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]
Residual = Callable[[ContactProblem, np.ndarray], float]


def gauss_seidel(
    problem: ContactProblem,
    lam0: np.ndarray | None,
    eps: float,
    max_iter: int,
    *,
    local_solve: LocalSolve,
    residual: Residual,
    relaxation: float | Iterator[float] = 1.0,
    fixpoint: bool = False,
    monitor: Residual | None = None,
) -> tuple[np.ndarray, SolverInfo]:
    """Run the per-contact loop until the stopping value is ``<= eps`` or
    ``max_iter`` sweeps.

    Args:
        local_solve: per-contact update, see :data:`LocalSolve`.
        residual: stopping criterion, evaluated after each sweep.
        relaxation: constant ``alpha``, or an iterator yielding one ``alpha``
            per contact update (RaiSim's decreasing schedule).
        fixpoint: stop on the fixed-point criterion ``||lam_k - lam_{k-1}||_inf``
            instead of ``residual`` (for models no residual can certify).
        monitor: optional criterion recorded after each sweep, without
            effect on the iterations, in ``info.extra["monitor"]``.
    """
    start = time.perf_counter()
    G, g, mu = problem.G_eff, problem.g, problem.mu
    lam = np.zeros(3 * problem.nc) if lam0 is None else np.array(lam0, dtype=np.float64)
    alphas = itertools.repeat(relaxation) if np.isscalar(relaxation) else relaxation

    residuals, monitored = [], []
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        lam_prev = lam.copy()
        for i in range(problem.nc):
            b = problem.block(i)
            c_i = G[b] @ lam + g[b]
            target = local_solve(G[b, b], lam[b], c_i, mu[i])
            alpha = next(alphas)
            lam[b] = (1.0 - alpha) * lam[b] + alpha * target
        if fixpoint:
            residuals.append(float(np.linalg.norm(lam - lam_prev, np.inf)))
        else:
            residuals.append(residual(problem, lam))
        if monitor is not None:
            monitored.append(monitor(problem, lam))
        if residuals[-1] <= eps:
            converged = True
            break

    info = SolverInfo(n_iter, converged, residuals, time.perf_counter() - start)
    if monitor is not None:
        info.extra["monitor"] = monitored
    return lam, info


def two_stage_update(
    project_tangent: Callable[[np.ndarray, float], np.ndarray],
) -> LocalSolve:
    """Local update of Alg. 1 (LCP) and Alg. 6 (NCP): normal step, then tangent step.

    1. ``lam_N -= c_N / G_NN``, then ``lam_N = max(0, lam_N)``;
    2. ``lam_T -= c_T / min(G_TxTx, G_TyTy)`` with ``c_T`` updated for the new
       ``lam_N``, then ``lam_T`` is projected onto the friction set of radius
       ``mu lam_N`` by ``project_tangent``.
    """

    def update(G_ii, lam_i, c_i, mu_i):
        out = np.empty(3)
        out[2] = max(0.0, lam_i[2] - c_i[2] / G_ii[2, 2])
        c_t = c_i[:2] + G_ii[:2, 2] * (out[2] - lam_i[2])
        step = min(G_ii[0, 0], G_ii[1, 1])
        out[:2] = project_tangent(lam_i[:2] - c_t / step, mu_i * out[2])
        return out

    return update
