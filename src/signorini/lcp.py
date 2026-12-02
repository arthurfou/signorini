"""Linear complementarity problem (LCP): the Coulomb cone is replaced by the
4-facet pyramid ``||lam_T||_inf <= mu lam_N`` (paper Sec. III-A).

Every function takes a ``facets`` option (default 4, the paper's LCP): a
pyramid with more facets is closer to the cone, which reduces the bias of the
friction direction.

Solvers: :func:`pgs` (Alg. 1), :func:`staggered` (Alg. 7 with box constraints).
Lemke's and Dantzig's pivoting methods are deliberately not implemented.
"""

from functools import partial

import numpy as np

from signorini import _pgs, _staggered
from signorini.metrics import eps_abs
from signorini.problem import ContactProblem, SolverInfo
from signorini.projections import (
    polygon_vertices,
    project_box,
    project_polygon,
    project_pyramid,
)

FACETS = 4  # paper's LCP: ||lam_T||_inf <= mu lam_N


def _contact_residual(lam_i, c_i, mu_i, facets=FACETS):
    # The De Saxce-like term is (0, 0, mu h(-c_T)), with h the support function
    # of the unit friction polygon (||c_T||_1 for the box), and the dual
    # condition reduces to c_N >= 0, so eps_d = max(0, -c_N).
    # Deviation: not a Euclidean distance; the paper does not state the LCP
    # criterion explicitly.
    support = np.max(polygon_vertices(facets) @ -c_i[:2])
    z_i = c_i + np.array([0.0, 0.0, mu_i * support])
    eps_p = np.linalg.norm(lam_i - project_pyramid(lam_i, mu_i, facets))
    eps_d = max(0.0, -c_i[2])
    eps_c = abs(lam_i @ z_i)
    return max(eps_p, eps_d, eps_c)


def residual(problem: ContactProblem, lam: np.ndarray, facets: int = FACETS) -> float:
    """LCP criterion: ``lam`` in the pyramid, ``c_N >= 0``, complementarity."""
    return eps_abs(problem, lam, partial(_contact_residual, facets=facets))


def _tangent_projection(facets):
    return project_box if facets == 4 else partial(project_polygon, n_facets=facets)


def pgs(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    over_relax: float = 1.0,
    facets: int = FACETS,
) -> tuple[np.ndarray, SolverInfo]:
    """Projected Gauss-Seidel for the LCP (paper Alg. 1).

    Args:
        over_relax: relaxation ``alpha`` of eq. 25 (``1``: none).
        facets: number of facets of the friction pyramid (4: paper's LCP).
    """
    return _pgs.gauss_seidel(
        problem, lam0, eps, max_iter,
        local_solve=_pgs.two_stage_update(_tangent_projection(facets)),
        residual=partial(residual, facets=facets),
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
    facets: int = FACETS,
) -> tuple[np.ndarray, SolverInfo]:
    """Staggered projections for the LCP (paper Alg. 7, polygonal friction sets).

    Args:
        facets: number of facets of the friction pyramid (4: paper's LCP).
        inner_eps, inner_max_iter: stopping rule of the ADMM sub-solvers;
            ``inner_eps=None`` uses ``eps / 10``.
    """
    return _staggered.staggered(
        problem, lam0, eps, max_iter,
        project_tangent=_tangent_projection(facets),
        residual=partial(residual, facets=facets),
        inner_eps=inner_eps,
        inner_max_iter=inner_max_iter,
    )
