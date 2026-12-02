"""Single contact, analytical cases (README, "Testing strategy" step 2).

Point mass m: G = I / m. Every solver that works on (G, g) is tested;
``ccp.newton`` needs a compliance and is tested in ``test_ccp.py``.
"""

import numpy as np
import pytest

from signorini import ContactProblem
from signorini.projections import project_cone
from signorini.solvers import MODEL, NEEDS_DYNAMICS, SOLVERS

MASS = 2.0
MU = 0.5
EPS = 1e-12
TOL = 1e-8

NAMES = [name for name in SOLVERS if name not in NEEDS_DYNAMICS]
# models enforcing Signorini when sliding (c_N = 0)
SIGNORINI = [name for name in NAMES if MODEL[name] in ("lcp", "ncp", "raisim")]
CCP = [name for name in NAMES if MODEL[name] == "ccp"]
# models enforcing the maximum dissipation principle with an isotropic G
MDP = [name for name in NAMES if MODEL[name] in ("ncp", "ccp", "raisim")]


def point_mass_problem(g, G=None):
    G = np.eye(3) / MASS if G is None else G
    return ContactProblem(G, np.asarray(g, dtype=float), MU, nc=1)


def solve(name, problem):
    lam, info = SOLVERS[name](problem, eps=EPS)
    assert info.converged
    return lam, problem.contact_velocity(lam)


@pytest.mark.parametrize("name", NAMES)
def test_take_off(name):
    lam, c = solve(name, point_mass_problem([0.3, -0.2, 1.0]))  # moving away
    np.testing.assert_allclose(lam, 0.0, atol=TOL)
    assert c[2] > 0


@pytest.mark.parametrize("name", NAMES)
def test_stick(name):
    g = np.array([0.1, -0.05, -1.0])  # small push: inside cone and pyramid
    lam, c = solve(name, point_mass_problem(g))
    np.testing.assert_allclose(c, 0.0, atol=TOL)
    np.testing.assert_allclose(lam, -MASS * g, atol=TOL)


@pytest.mark.parametrize("name", SIGNORINI)
def test_slide_along_axis(name):
    # pushed along t1: cone and pyramid give the same answer
    lam, c = solve(name, point_mass_problem([2.0, 0.0, -1.0]))
    lam_n = MASS * 1.0
    np.testing.assert_allclose(lam, [-MU * lam_n, 0.0, lam_n], atol=TOL)
    assert abs(c[2]) < TOL  # Signorini holds when sliding
    assert c[0] > 0  # friction opposes sliding


@pytest.mark.parametrize("name", CCP)
def test_slide_ccp_levitates(name):
    # with G = I / m the CCP solution is the projection of -m g on the cone,
    # and the contact separates: c_N = mu ||c_T|| > 0 (paper eq. 19)
    g = np.array([2.0, 0.0, -1.0])
    lam, c = solve(name, point_mass_problem(g))
    np.testing.assert_allclose(lam, project_cone(-MASS * g, MU), atol=TOL)
    assert c[2] > 0
    np.testing.assert_allclose(c[2], MU * np.linalg.norm(c[:2]), atol=TOL)


@pytest.mark.parametrize("name", ["lcp.pgs", "lcp.staggered"])
def test_slide_diagonal_lcp_goes_to_corner(name):
    # LCP: tangential impulse stuck in the pyramid corner, not opposite to c_T
    lam, _ = solve(name, point_mass_problem([2.0, 1.0, -1.0]))
    lam_n = MASS * 1.0
    np.testing.assert_allclose(lam, [-MU * lam_n, -MU * lam_n, lam_n], atol=TOL)


@pytest.mark.parametrize("name", MDP)
def test_slide_diagonal_satisfies_mdp(name):
    lam, c = solve(name, point_mass_problem([2.0, 1.0, -1.0]))
    np.testing.assert_allclose(np.linalg.norm(lam[:2]), MU * lam[2], atol=TOL)
    # maximum dissipation: lam_T opposite to c_T
    np.testing.assert_allclose(lam[:2], -MU * lam[2] * c[:2] / np.linalg.norm(c[:2]), atol=TOL)


def test_raisim_keeps_signorini_but_breaks_mdp():
    # with a normal/tangent coupling in G, RaiSim stays on c_N = 0 but its
    # friction is no longer opposite to the sliding velocity (paper eq. 24)
    G = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.0], [0.3, 0.0, 1.0]])
    problem = point_mass_problem([1.0, 2.0, -1.0], G)
    lam, c = solve("raisim.bisection", problem)
    assert abs(c[2]) < TOL
    np.testing.assert_allclose(np.linalg.norm(lam[:2]), MU * lam[2], atol=TOL)
    mdp = -MU * lam[2] * c[:2] / np.linalg.norm(c[:2])
    assert np.linalg.norm(lam[:2] - mdp) > 1e-3
    lam_ncp, _ = solve("ncp.pgs", problem)
    np.testing.assert_allclose(lam_ncp[:2], -MU * lam_ncp[2] * _unit(problem, lam_ncp), atol=TOL)


def _unit(problem, lam):
    c_t = problem.contact_velocity(lam)[:2]
    return c_t / np.linalg.norm(c_t)


def test_more_facets_reduce_the_lcp_bias():
    # sliding at 30 degrees: the friction direction is biased towards the
    # nearest vertex of the polygon (45 deg with 4 facets, 22.5 deg with 8)
    from signorini import lcp

    g = np.array([2.0 * np.cos(np.pi / 6), 2.0 * np.sin(np.pi / 6), -1.0])
    problem = point_mass_problem(g)
    for facets, expected in [(4, 45.0), (8, 22.5)]:
        lam, info = lcp.pgs(problem, eps=EPS, facets=facets)
        assert info.converged
        angle = np.degrees(np.arctan2(-lam[1], -lam[0]))
        np.testing.assert_allclose(angle, expected, atol=1e-6)
        assert lcp.residual(problem, lam, facets=facets) <= EPS


def test_raisim_can_record_the_ncp_criterion():
    from signorini import ncp, raisim

    problem = point_mass_problem([2.0, 1.0, -1.0])
    lam, info = raisim.bisection(problem, eps=EPS, record_residual=True)
    assert len(info.extra["monitor"]) == info.n_iter
    np.testing.assert_allclose(info.extra["monitor"][-1], ncp.residual(problem, lam))
