"""Nonlinear complementarity problem (NCP): the exact contact laws, Signorini,
Coulomb and maximum dissipation (paper Sec. III-D, eq. 15)::

    K_mu ∋ lam  ⊥  c + Gamma(c) ∈ K_mu^*,     Gamma(c) = (0, 0, mu ||c_T||)

Solvers: :func:`pgs` (Alg. 6), :func:`staggered` (Alg. 7).
"""

import numpy as np

from signorini import _pgs, _staggered
from signorini.metrics import eps_abs
from signorini.problem import ContactProblem, SolverInfo
from signorini.projections import (
    desaxce_correction,
    project_cone,
    project_disk,
    project_dual_cone,
)


def _contact_residual(lam_i, c_i, mu_i):
    z_i = c_i + desaxce_correction(c_i, mu_i)
    eps_p = np.linalg.norm(lam_i - project_cone(lam_i, mu_i))
    eps_d = np.linalg.norm(z_i - project_dual_cone(z_i, mu_i))
    eps_c = abs(lam_i @ z_i)
    return max(eps_p, eps_d, eps_c)


def residual(problem: ContactProblem, lam: np.ndarray) -> float:
    """NCP criterion: ``lam`` in K_mu, ``c + Gamma(c)`` in K_mu^*, complementarity."""
    return eps_abs(problem, lam, _contact_residual)


def pgs(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    over_relax: float = 1.0,
) -> tuple[np.ndarray, SolverInfo]:
    """Projected Gauss-Seidel for the NCP (paper Alg. 6).

    Same as Alg. 1 with the tangential clamp replaced by the projection onto
    the disk ``||lam_T|| <= mu lam_N``.

    Args:
        over_relax: relaxation ``alpha`` of eq. 25 (``1``: none).
    """
    return _pgs.gauss_seidel(
        problem, lam0, eps, max_iter,
        local_solve=_pgs.two_stage_update(project_disk),
        residual=residual,
        relaxation=over_relax,
    )


def staggered(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    inner_eps: float | None = None,
    inner_max_iter: int = 10_000,
) -> tuple[np.ndarray, SolverInfo]:
    """Staggered projections for the NCP (paper Alg. 7).

    No convergence guarantee (paper); in practice a few outer iterations.

    Args:
        inner_eps, inner_max_iter: stopping rule of the ADMM sub-solvers;
            ``inner_eps=None`` uses ``eps / 10``.
    """
    return _staggered.staggered(
        problem, lam0, eps, max_iter,
        project_tangent=project_disk,
        residual=residual,
        inner_eps=inner_eps,
        inner_max_iter=inner_max_iter,
    )
