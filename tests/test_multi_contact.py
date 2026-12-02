"""Every solver on random multi-contact problems: it converges, and its
solution satisfies its own model's criterion."""

import numpy as np
import pytest

from signorini import ccp, lcp, ncp, raisim
from signorini.solvers import NEEDS_DYNAMICS, SOLVERS
from test_ccp import COMPLIANCE, random_problem

SEEDS = [0, 1, 2]
EPS = 1e-8
RESIDUAL = {"lcp": lcp.residual, "ccp": ccp.residual, "ncp": ncp.residual}


CASES = [(name, R) for name in SOLVERS for R in (0.0, COMPLIANCE) if name not in NEEDS_DYNAMICS or R > 0]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("name", "R"), CASES)
def test_solver_converges(name, R, seed):
    # every solver works on G + R: hard contacts and with a compliance
    problem = random_problem(seed, R=R)
    lam, info = SOLVERS[name](problem, eps=EPS)
    assert info.converged
    assert len(info.residuals) == info.n_iter
    model = name.split(".")[0]
    if model in RESIDUAL:
        assert RESIDUAL[model](problem, lam) <= EPS
    else:  # RaiSim: stops at a fixed point, which satisfies Signorini
        c = problem.contact_velocity(lam)
        lam_n, c_n = lam[problem.normal_idx], c[problem.normal_idx]
        assert np.all(lam_n >= -EPS) and np.all(c_n >= -1e-6)
        np.testing.assert_allclose(lam_n * c_n, 0.0, atol=1e-6)
        assert raisim.residual(problem, lam) >= 0.0


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("R", [0.0, COMPLIANCE])
@pytest.mark.parametrize("model", [lcp, ncp])
def test_staggered_agrees_with_pgs(model, R, seed):
    problem = random_problem(seed, R=R)
    lam_pgs, _ = model.pgs(problem, eps=1e-10)
    lam_stag, info = model.staggered(problem, eps=1e-8)
    assert info.converged
    np.testing.assert_allclose(lam_stag, lam_pgs, atol=1e-6)


@pytest.mark.parametrize("name", SOLVERS)
def test_max_iter_is_respected(name):
    problem = random_problem(0, R=COMPLIANCE if name == "ccp.newton" else 0.0)
    _, info = SOLVERS[name](problem, eps=-1.0, max_iter=3)
    assert info.n_iter == 3 and not info.converged
