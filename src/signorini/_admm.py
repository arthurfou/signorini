"""ADMM for ``min 1/2 x^T Q x + q^T x  s.t.  x in C`` (paper Alg. 3 and Sec. III-E).

Shared by ``ccp.admm`` (``Q = G``, ``C`` = product of Coulomb cones) and by
the staggered projections (normal and tangent sub-problems).

One iteration, with unscaled multiplier ``gamma`` and relaxation ``alpha``::

    x     <- -(Q + rho I)^{-1} (q - rho z + gamma)       (Alg. 3, line 3)
    x_hat <- alpha x + (1 - alpha) z                     (over-relaxation, eq. 25)
    z     <- proj_C(x_hat + gamma / rho)                 (line 4)
    gamma <- gamma + rho (x_hat - z)                     (line 5)

``Q + rho I`` is Cholesky-factorized once, and again only when ``rho`` changes.
At a solution, ``x = z`` and ``-gamma = Q z + q``.

Proximal parameter adaptation (Sec. III-E): when the primal residual
``||x - z||`` exceeds ``ratio`` times the dual residual ``rho ||z - z_prev||``,
``rho`` is multiplied by ``kappa^0.05`` (``kappa``: condition number of ``Q``),
and divided by the same factor in the opposite case.
"""

import itertools
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

RHO_RATIO = 10.0  # residual ratio triggering an update of rho (paper: typical value 10)
RHO_EXPONENT = 0.05  # rho is scaled by kappa ** RHO_EXPONENT (paper)
MIN_EIG_RATIO = 1e-12  # floor on lambda_min / lambda_max, for singular Q


@dataclass
class ADMMState:
    """State after one ADMM iteration."""

    x: np.ndarray
    z: np.ndarray
    gamma: np.ndarray
    rho: float
    primal_residual: float
    dual_residual: float


def spectrum(Q: np.ndarray) -> tuple[float, float]:
    """Extreme eigenvalues of the symmetric matrix ``Q``, the smallest floored.

    Deviation: the paper estimates them by power iteration; for the small
    matrices of this project an exact symmetric eigensolver is simpler.
    """
    eig = np.linalg.eigvalsh(Q)
    eig_max = max(eig[-1], np.finfo(float).tiny)
    return max(eig[0], MIN_EIG_RATIO * eig_max), eig_max


def default_rho(Q: np.ndarray) -> float:
    """``sqrt(lambda_min lambda_max)``, the classical optimal ADMM step for QPs.

    Deviation: the paper does not state its initial ``rho``.
    """
    eig_min, eig_max = spectrum(Q)
    return float(np.sqrt(eig_min * eig_max))


def iterate(
    Q: np.ndarray,
    q: np.ndarray,
    project: Callable[[np.ndarray], np.ndarray],
    z0: np.ndarray,
    gamma0: np.ndarray,
    *,
    rho: float,
    adaptive_rho: bool = True,
    over_relax: float = 1.0,
) -> Iterator[ADMMState]:
    """Infinite generator of ADMM iterates; the caller decides when to stop."""
    n = len(q)
    eig_min, eig_max = spectrum(Q)
    rho_factor = (eig_max / eig_min) ** RHO_EXPONENT
    factor = cho_factor(Q + rho * np.eye(n))
    z, gamma = z0.copy(), gamma0.copy()
    while True:
        x = cho_solve(factor, -(q - rho * z + gamma))
        x_hat = over_relax * x + (1.0 - over_relax) * z
        z_prev = z
        z = project(x_hat + gamma / rho)
        gamma = gamma + rho * (x_hat - z)
        r_p = float(np.linalg.norm(x - z, np.inf))
        r_d = float(rho * np.linalg.norm(z - z_prev, np.inf))
        yield ADMMState(x, z, gamma, rho, r_p, r_d)

        if adaptive_rho and rho_factor > 1.0:
            if r_p > RHO_RATIO * r_d:
                rho *= rho_factor
            elif r_d > RHO_RATIO * r_p:
                rho /= rho_factor
            else:
                continue
            factor = cho_factor(Q + rho * np.eye(n))


def solve_qp(
    Q: np.ndarray,
    q: np.ndarray,
    project: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    gamma0: np.ndarray,
    *,
    rho: float,
    eps: float,
    max_iter: int,
) -> ADMMState:
    """Solve the QP up to ``max(primal, dual residual) <= eps``.

    Returns the last state: ``z`` is the (feasible) solution, ``gamma`` and
    ``rho`` can warm start the next solve of a similar QP.
    """
    state = ADMMState(x0, x0, gamma0, rho, np.inf, np.inf)
    for state in itertools.islice(iterate(Q, q, project, x0, gamma0, rho=rho), max_iter):
        if max(state.primal_residual, state.dual_residual) <= eps:
            break
    return state
