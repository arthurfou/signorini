"""CCP solvers on random multi-contact problems (README, "Testing strategy" step 3).

- hard contacts: ``ccp.pgs`` and ``ccp.admm`` match the SOCP solved by cvxpy;
- with a compliance: ``ccp.newton`` (primal) matches the dual solvers.
"""

import dataclasses

import cvxpy as cp
import numpy as np
import pytest

from signorini import ContactProblem, ccp

SEEDS = [0, 1, 2]
NC, NV = 3, 12  # nv >= 3 nc: G is positive definite, the CCP solution unique
MU = 0.5
COMPLIANCE = 1e-2
EPS = 1e-12
TOL_CVXPY = 1e-4  # cvxpy (Clarabel) is less accurate than our solvers
TOL = 1e-8


def random_problem(seed, R=0.0, nc=NC, nv=NV, bias=False):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(nv, nv))
    M = A @ A.T + nv * np.eye(nv)
    J = rng.normal(size=(3 * nc, nv))
    v_f = rng.normal(size=nv)
    b = rng.normal(size=3 * nc) if bias else None
    return ContactProblem.from_dynamics(M, J, v_f, MU, R=R, bias=b)


def objective(problem, lam):
    return 0.5 * lam @ problem.G_eff @ lam + problem.g @ lam


def cvxpy_solution(problem):
    lam = cp.Variable(3 * problem.nc)
    cones = [
        cp.SOC(problem.mu[i] * lam[3 * i + 2], lam[3 * i : 3 * i + 2])
        for i in range(problem.nc)
    ]
    objective = 0.5 * cp.quad_form(lam, cp.psd_wrap(problem.G_eff)) + problem.g @ lam
    cp.Problem(cp.Minimize(objective), cones).solve(solver=cp.CLARABEL)
    return lam.value


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("solver", [ccp.pgs, ccp.admm])
def test_hard_contacts_match_cvxpy(solver, seed):
    problem = random_problem(seed)
    lam, info = solver(problem, eps=EPS)
    assert info.converged
    reference = cvxpy_solution(problem)
    # at least as good as cvxpy (strictly convex: the minimizer is unique)
    assert objective(problem, lam) <= objective(problem, reference) + 1e-10
    np.testing.assert_allclose(lam, reference, atol=TOL_CVXPY)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("seed", SEEDS)
def test_newton_matches_dual_solvers_with_compliance(seed, bias):
    problem = random_problem(seed, R=COMPLIANCE, bias=bias)
    lam_newton, info = ccp.newton(problem, eps=EPS)
    assert info.converged
    for solver in (ccp.pgs, ccp.admm):
        lam, _ = solver(problem, eps=EPS)
        np.testing.assert_allclose(lam_newton, lam, atol=TOL)
    # the joint velocity returned by Newton is consistent with the impulse
    v = info.extra["v"]
    np.testing.assert_allclose(
        v, problem.v_f + np.linalg.solve(problem.M, problem.J.T @ lam_newton), atol=TOL
    )


def test_compliance_biases_the_solution():
    soft = random_problem(1, R=COMPLIANCE)  # seed 1: all contacts active
    lam, _ = ccp.admm(soft, eps=EPS)
    assert np.all(lam[soft.normal_idx] > 0)
    hard = dataclasses.replace(soft, R=0.0)
    assert ccp.residual(soft, lam) <= EPS
    assert ccp.residual(hard, lam) > 1e-4


def test_newton_requires_dynamics_and_compliance():
    hard = random_problem(0)
    with pytest.raises(ValueError, match="compliance"):
        ccp.newton(hard)
    no_dynamics = ContactProblem(hard.G, hard.g, MU, NC, R=COMPLIANCE)
    with pytest.raises(ValueError, match="from_dynamics"):
        ccp.newton(no_dynamics)
    anisotropic = dataclasses.replace(hard, R=np.tile([1e-2, 2e-2, 1e-2], NC))
    with pytest.raises(ValueError, match="tangential"):
        ccp.newton(anisotropic)


def test_admm_warm_start():
    problem = random_problem(1)
    lam, info = ccp.admm(problem, eps=EPS)
    lam_ws, info_ws = ccp.admm(problem, lam0=lam, eps=1e-8, rho=info.extra["rho"])
    assert info_ws.n_iter <= 2
    np.testing.assert_allclose(lam_ws, lam, atol=1e-8)


@pytest.mark.parametrize("solver", [ccp.pgs, ccp.admm])
def test_over_relaxation_keeps_the_solution(solver):
    problem = random_problem(1)
    lam, _ = solver(problem, eps=EPS)
    lam_or, info = solver(problem, eps=EPS, over_relax=1.3)
    assert info.converged
    np.testing.assert_allclose(lam_or, lam, atol=TOL)


def test_admm_fixed_rho_converges():
    problem = random_problem(2)
    lam, info = ccp.admm(problem, eps=1e-8, adaptive_rho=False)
    assert info.converged
    np.testing.assert_allclose(lam, ccp.admm(problem, eps=EPS)[0], atol=1e-6)


def test_admm_handles_singular_delassus():
    # more contact components than dofs: G is singular (hyperstatic case)
    problem = random_problem(0, nc=4, nv=6)
    assert np.linalg.matrix_rank(problem.G) < 3 * problem.nc
    lam, info = ccp.admm(problem, eps=1e-8)
    assert info.converged
