import cvxpy as cp
import numpy as np
import pytest

from signorini.projections import (
    apply_per_contact,
    desaxce_correction,
    project_box,
    project_cone,
    project_cone_jacobian,
    project_disk,
    project_dual_cone,
    project_pyramid,
    pyramid_directions,
)

SEED = 0
N_RANDOM = 200
TOL = 1e-10
MUS = [0.0, 0.1, 0.5, 1.0, 3.0]


def random_points(n=N_RANDOM, seed=SEED):
    return np.random.default_rng(seed).normal(size=(n, 3)) * 2.0


def in_cone(x, mu, tol=TOL):
    return np.linalg.norm(x[:2]) <= mu * x[2] + tol


def in_dual_cone(x, mu, tol=TOL):
    return mu * np.linalg.norm(x[:2]) <= x[2] + tol


# --- Coulomb cone -------------------------------------------------------------


@pytest.mark.parametrize("mu", MUS)
def test_cone_projection_is_feasible_and_idempotent(mu):
    for x in random_points():
        p = project_cone(x, mu)
        assert in_cone(p, mu)
        np.testing.assert_allclose(project_cone(p, mu), p, atol=TOL)


@pytest.mark.parametrize("mu", MUS)
def test_cone_moreau_decomposition(mu):
    # x = P_K(x) + P_{K polar}(x), with K polar = -K^*, and the two parts are orthogonal
    for x in random_points():
        p = project_cone(x, mu)
        q = -project_dual_cone(-x, mu)
        np.testing.assert_allclose(p + q, x, atol=1e-9)
        assert abs(p @ q) < 1e-9


def test_cone_edge_cases():
    mu = 0.5
    inside = np.array([0.1, -0.2, 1.0])
    np.testing.assert_array_equal(project_cone(inside, mu), inside)
    polar = np.array([0.1, 0.0, -1.0])
    np.testing.assert_array_equal(project_cone(polar, mu), np.zeros(3))
    np.testing.assert_array_equal(project_cone(np.zeros(3), mu), np.zeros(3))
    # point on the boundary stays put
    boundary = np.array([mu * 0.6, mu * 0.8, 1.0])
    np.testing.assert_allclose(project_cone(boundary, mu), boundary, atol=TOL)
    # purely tangential point: projects onto the boundary, at 45 deg for mu = 1
    np.testing.assert_allclose(project_cone(np.array([2.0, 0.0, 0.0]), 1.0), [1.0, 0.0, 1.0])
    # mu = 0: projection onto the normal ray
    np.testing.assert_allclose(project_cone(np.array([3.0, 1.0, 2.0]), 0.0), [0.0, 0.0, 2.0])


@pytest.mark.parametrize("mu", [0.1, 0.5, 2.0])
def test_cone_matches_cvxpy(mu):
    for x in random_points(n=20, seed=1):
        y = cp.Variable(3)
        cp.Problem(cp.Minimize(cp.sum_squares(y - x)), [cp.SOC(mu * y[2], y[:2])]).solve(
            solver=cp.CLARABEL
        )
        np.testing.assert_allclose(project_cone(x, mu), y.value, atol=1e-6)


@pytest.mark.parametrize("mu", MUS)
def test_dual_cone_projection(mu):
    for x in random_points():
        p = project_dual_cone(x, mu)
        assert in_dual_cone(p, mu)
        np.testing.assert_allclose(project_dual_cone(p, mu), p, atol=TOL)


def test_desaxce_correction():
    c = np.array([3.0, 4.0, -1.0])
    np.testing.assert_allclose(desaxce_correction(c, 0.5), [0.0, 0.0, 2.5])
    # sliding with c_N = 0: corrected velocity lies on the dual cone boundary
    c = np.array([0.3, -0.4, 0.0])
    mu = 0.7
    cc = c + desaxce_correction(c, mu)
    np.testing.assert_allclose(cc[2], mu * np.linalg.norm(cc[:2]))


# --- Pyramid ------------------------------------------------------------------


def in_pyramid(x, mu, n_facets, tol=TOL):
    d = pyramid_directions(n_facets)
    return x[2] >= -tol and np.all(d @ x[:2] <= mu * x[2] + tol)


def test_four_facet_pyramid_is_infinity_norm_box():
    d = pyramid_directions(4)
    np.testing.assert_allclose(np.abs(d).max(axis=1), 1.0)
    rng = np.random.default_rng(SEED)
    for x in rng.normal(size=(N_RANDOM, 3)):
        assert in_pyramid(x, 0.5, 4) == (np.abs(x[:2]).max() <= 0.5 * x[2])


@pytest.mark.parametrize("n_facets", [4, 8])
@pytest.mark.parametrize("mu", [0.0, 0.5, 2.0])
def test_pyramid_projection_is_feasible_and_idempotent(mu, n_facets):
    for x in random_points():
        p = project_pyramid(x, mu, n_facets)
        assert in_pyramid(p, mu, n_facets)
        np.testing.assert_allclose(project_pyramid(p, mu, n_facets), p, atol=TOL)


@pytest.mark.parametrize("n_facets", [4, 8])
@pytest.mark.parametrize("mu", [0.2, 1.0])
def test_pyramid_matches_cvxpy(mu, n_facets):
    d = pyramid_directions(n_facets)
    for x in random_points(n=20, seed=2):
        y = cp.Variable(3)
        cons = [d @ y[:2] <= mu * y[2], y[2] >= 0]
        cp.Problem(cp.Minimize(cp.sum_squares(y - x)), cons).solve(solver=cp.CLARABEL)
        np.testing.assert_allclose(project_pyramid(x, mu, n_facets), y.value, atol=1e-6)


def test_pyramid_contains_cone():
    # circumscribed pyramid: cone projection is always inside the pyramid
    for x in random_points():
        for n_facets in (4, 8):
            assert in_pyramid(project_cone(x, 0.5), 0.5, n_facets)


# --- Stacking -----------------------------------------------------------------


def test_apply_per_contact():
    x = random_points(n=5).ravel()
    mu = np.array([0.0, 0.2, 0.5, 1.0, 2.0])
    out = apply_per_contact(project_cone, x, mu)
    for i in range(5):
        np.testing.assert_array_equal(out[3 * i : 3 * i + 3], project_cone(x[3 * i : 3 * i + 3], mu[i]))
    out = apply_per_contact(project_pyramid, x, mu, n_facets=8)
    np.testing.assert_array_equal(out[3:6], project_pyramid(x[3:6], mu[1], n_facets=8))


# --- Tangent sets and cone projection Jacobian ----------------------------------


def test_disk_and_box():
    x = np.array([3.0, 4.0])
    np.testing.assert_allclose(project_disk(x, 10.0), x)
    np.testing.assert_allclose(project_disk(x, 1.0), [0.6, 0.8])
    np.testing.assert_allclose(project_disk(x, 0.0), [0.0, 0.0])
    np.testing.assert_allclose(project_box(x, 3.5), [3.0, 3.5])


@pytest.mark.parametrize("mu", MUS)
def test_cone_jacobian_matches_finite_differences(mu):
    h = 1e-6
    for x in random_points(50):
        jac = project_cone_jacobian(x, mu)
        fd = np.column_stack([
            (project_cone(x + h * e, mu) - project_cone(x - h * e, mu)) / (2 * h)
            for e in np.eye(3)
        ])
        np.testing.assert_allclose(jac, fd, atol=1e-5)
        np.testing.assert_allclose(jac, jac.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(jac) >= -1e-12)  # projections are monotone


@pytest.mark.parametrize("n_facets", [3, 4, 6, 8])
def test_polygon_projection_matches_pyramid_slice(n_facets):
    # the polygon is the slice of the pyramid at lam_N = radius / mu
    from signorini.projections import project_polygon

    rng = np.random.default_rng(1)
    for x in rng.normal(size=(100, 2)) * 2.0:
        p = project_polygon(x, 0.7, n_facets)
        d = pyramid_directions(n_facets)
        assert np.all(d @ p <= 0.7 + 1e-12)
        np.testing.assert_allclose(project_polygon(p, 0.7, n_facets), p, atol=1e-12)
        ref = cp.Variable(2)
        cp.Problem(cp.Minimize(cp.sum_squares(ref - x)), [d @ ref <= 0.7]).solve()
        np.testing.assert_allclose(p, ref.value, atol=1e-6)
    if n_facets == 4:
        x = np.array([3.0, -0.2])
        np.testing.assert_allclose(project_polygon(x, 0.7, 4), project_box(x, 0.7))
