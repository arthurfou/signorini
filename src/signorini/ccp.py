"""Cone complementarity problem (CCP): the NCP without the De Saxce correction
(paper Sec. III-B, eq. 16)::

    K_mu ∋ lam  ⊥  c ∈ K_mu^*

It is the KKT system of the convex problem (eq. 20)::

    min_{lam in K_mu}  1/2 lam^T G lam + g^T lam

It keeps Coulomb's law and the MDP but relaxes Signorini when sliding
(``c_N = mu ||c_T|| > 0``). With a compliance ``R`` (``problem.R``), ``G`` is
replaced by ``G + R`` everywhere (MuJoCo, Drake).

Solvers: :func:`pgs` (Alg. 2), :func:`admm` (Alg. 3), :func:`newton` (Alg. 4).
"""

import itertools
import time

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from signorini import _admm, _pgs
from signorini.metrics import eps_abs
from signorini.problem import ContactProblem, SolverInfo
from signorini.projections import (
    apply_per_contact,
    project_cone,
    project_cone_jacobian,
    project_dual_cone,
)

ARMIJO_SLOPE = 1e-4  # sufficient decrease constant of the Armijo rule
ARMIJO_SHRINK = 0.5  # step reduction factor of the backtracking
ARMIJO_MAX_STEPS = 50  # maximum number of step reductions per Newton iteration


def _contact_residual(lam_i, c_i, mu_i):
    eps_p = np.linalg.norm(lam_i - project_cone(lam_i, mu_i))
    eps_d = np.linalg.norm(c_i - project_dual_cone(c_i, mu_i))
    eps_c = abs(lam_i @ c_i)
    return max(eps_p, eps_d, eps_c)


def residual(problem: ContactProblem, lam: np.ndarray) -> float:
    """CCP criterion: ``lam`` in K_mu, ``c`` in K_mu^*, complementarity.

    ``c = (G + R) lam + g``: the residual of the problem actually solved. To
    measure the bias introduced by a compliance, evaluate it on the hard
    problem, ``dataclasses.replace(problem, R=0.0)``.
    """
    return eps_abs(problem, lam, _contact_residual)


# --- PGS (Alg. 2) -------------------------------------------------------------


def _pgs_update(G_ii, lam_i, c_i, mu_i):
    # Alg. 2, lines 3-4: scalar step 3 / trace(G_ii), then projection on K_mu
    step = 3.0 / np.trace(G_ii)
    return project_cone(lam_i - step * c_i, mu_i)


def pgs(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    over_relax: float = 1.0,
) -> tuple[np.ndarray, SolverInfo]:
    """Projected Gauss-Seidel for the CCP (paper Alg. 2).

    Args:
        over_relax: relaxation ``alpha`` of eq. 25 (``1``: none).
    """
    return _pgs.gauss_seidel(
        problem, lam0, eps, max_iter,
        local_solve=_pgs_update,
        residual=residual,
        relaxation=over_relax,
    )


# --- ADMM (Alg. 3) ------------------------------------------------------------


def admm(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    rho: float | None = None,
    adaptive_rho: bool = True,
    over_relax: float = 1.0,
) -> tuple[np.ndarray, SolverInfo]:
    """ADMM on the dual CCP (paper Alg. 3, with the tricks of Sec. III-E).

    Returns the projected iterate ``z`` (always in the cone).

    Args:
        rho: initial proximal parameter; ``None`` uses
            ``sqrt(lambda_min lambda_max)`` of ``G``. To warm start, pass the
            previous ``info.extra["rho"]``.
        adaptive_rho: spectral update of ``rho`` (Sec. III-E).
        over_relax: relaxation ``alpha`` of eq. 25 (``1``: none).
    """
    start = time.perf_counter()
    G, g, mu = problem.G_eff, problem.g, problem.mu
    rho = _admm.default_rho(G) if rho is None else rho
    if lam0 is None:
        z0, gamma0 = np.zeros(3 * problem.nc), np.zeros(3 * problem.nc)
    else:
        # at a solution, -gamma = c in K_mu^*
        z0 = np.array(lam0, dtype=np.float64)
        gamma0 = -apply_per_contact(project_dual_cone, G @ z0 + g, mu)

    def project(x):
        return apply_per_contact(project_cone, x, mu)

    iterates = _admm.iterate(
        G, g, project, z0, gamma0,
        rho=rho, adaptive_rho=adaptive_rho, over_relax=over_relax,
    )
    residuals = []
    converged = False
    lam, n_iter = z0, 0
    for n_iter, state in enumerate(itertools.islice(iterates, max_iter), start=1):
        lam, rho = state.z, state.rho
        residuals.append(residual(problem, lam))
        if residuals[-1] <= eps:
            converged = True
            break

    info = SolverInfo(n_iter, converged, residuals, time.perf_counter() - start, {"rho": rho})
    return lam, info


# --- Newton on the primal (Alg. 4) --------------------------------------------
#
# Primal problem (eq. 22), on joint velocities v, with c = J v + bias and the
# compliance R = diag(r_t, r_t, r_n) per contact:
#
#     l(v) = 1/2 ||v - v_f||_M^2 + 1/2 ||P^R(y)||_R^2,    y = -R^{-1} c
#
# where P^R is the projection on K_mu in the metric of R. Its dual is the CCP
# with G + R. With the change of variables y' = R^{1/2} y, P^R becomes the
# Euclidean projection on the cone of friction mu' = mu sqrt(r_t / r_n):
#
#     lam(c) = P^R(y) = R^{-1/2} P'(y'),   1/2 ||P^R(y)||_R^2 = 1/2 ||P'(y')||^2
#
# Gradient and Hessian (Alg. 4, lines 2-3):
#
#     grad l = M (v - v_f) - J^T lam(J v)
#     H      = M + J^T D J,   D = R^{-1/2} dP'(y') R^{-1/2}   (block diagonal, PSD)


def _primal_contact_terms(problem, sqrt_r, mu_w, c):
    """Return ``lam(c)``, the contact part of ``l`` and the blocks of ``D``."""
    lam = np.empty_like(c)
    energy = 0.0
    blocks = []
    for i in range(problem.nc):
        b = problem.block(i)
        y = -c[b] / sqrt_r[b]
        p = project_cone(y, mu_w[i])
        lam[b] = p / sqrt_r[b]
        energy += 0.5 * p @ p
        blocks.append(project_cone_jacobian(y, mu_w[i]) / np.outer(sqrt_r[b], sqrt_r[b]))
    return lam, energy, blocks


def newton(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
) -> tuple[np.ndarray, SolverInfo]:
    """Newton's method on the primal CCP (paper Alg. 4), as in MuJoCo and Drake.

    Needs a problem built with :meth:`ContactProblem.from_dynamics` and a
    compliance ``R > 0`` with equal tangential entries per contact: the primal
    problem is not smooth for hard contacts.

    The step length follows an Armijo backtracking line search (as in the
    paper's own implementation; MuJoCo and Drake use an exact line search).
    Deviation: the Armijo constants are ours, the paper takes them from [35]
    without stating them.

    Returns ``lam(J v + bias)``; the joint velocity ``v`` is in ``info.extra["v"]``.
    """
    if not problem.has_dynamics:
        raise ValueError("ccp.newton needs M, J, v_f: build the problem with from_dynamics")
    R = problem.R.reshape(-1, 3)
    if np.any(R <= 0):
        raise ValueError("ccp.newton needs a compliance R > 0 (hard contacts are not smooth)")
    if not np.allclose(R[:, 0], R[:, 1]):
        raise ValueError("ccp.newton needs equal tangential compliances per contact")

    start = time.perf_counter()
    M, J, v_f = problem.M, problem.J, problem.v_f
    bias = problem.g - J @ v_f  # from_dynamics(..., bias=...): c = J v + bias
    sqrt_r = np.sqrt(problem.R)
    mu_w = problem.mu * np.sqrt(R[:, 0] / R[:, 2])

    def objective(v):
        dv = v - v_f
        _, energy, _ = _primal_contact_terms(problem, sqrt_r, mu_w, J @ v + bias)
        return 0.5 * dv @ M @ dv + energy

    v = v_f.copy() if lam0 is None else v_f + np.linalg.solve(M, J.T @ lam0)
    lam, energy, blocks = _primal_contact_terms(problem, sqrt_r, mu_w, J @ v + bias)
    residuals = []
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        grad = M @ (v - v_f) - J.T @ lam
        H = M + J.T @ block_diag(*blocks) @ J
        step = -cho_solve(cho_factor(H), grad)

        # Armijo backtracking
        dv = v - v_f
        value = 0.5 * dv @ M @ dv + energy
        slope = grad @ step
        alpha = 1.0
        for _ in range(ARMIJO_MAX_STEPS):
            if objective(v + alpha * step) <= value + ARMIJO_SLOPE * alpha * slope:
                break
            alpha *= ARMIJO_SHRINK
        v = v + alpha * step

        lam, energy, blocks = _primal_contact_terms(problem, sqrt_r, mu_w, J @ v + bias)
        residuals.append(residual(problem, lam))
        if residuals[-1] <= eps:
            converged = True
            break

    info = SolverInfo(n_iter, converged, residuals, time.perf_counter() - start, {"v": v})
    return lam, info
