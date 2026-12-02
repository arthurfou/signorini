"""Simple scenes of contactsim: point mass (E1, E2) and four-corner cube (E3)."""

import numpy as np
import pinocchio as pin
import pytest

from contactsim.cube import contact_jacobian, corner_offsets, simulate_cube
from contactsim.pointmass import GRAVITY, simulate_point_mass, sliding_velocity
from signorini import SOLVERS

DT = 1e-3


@pytest.mark.parametrize("name", ["ncp.pgs", "raisim.bisection"])
def test_point_mass_slides_like_the_analytical_solution(name):
    # NCP (and RaiSim, identical with G = I/m): stays on the ground, v = v0 - mu g t
    traj = simulate_point_mass(SOLVERS[name], [2.0, 0.0, 0.0], 0.5, DT, 0.5)
    np.testing.assert_allclose(traj.p[:, 2], 0.0, atol=1e-9)
    np.testing.assert_allclose(traj.v[:, 0], sliding_velocity(traj.t, 2.0, 0.5), atol=1e-5)


def test_ccp_point_mass_takes_off_with_mu_ct():
    traj = simulate_point_mass(SOLVERS["ccp.pgs"], [2.0, 0.0, 0.0], 0.5, DT, 0.5)
    first = traj.c[0]
    np.testing.assert_allclose(first[2], 0.5 * np.linalg.norm(first[:2]), atol=1e-6)
    assert traj.p[:, 2].max() > 1e-2  # bounces


def test_point_mass_free_flight_is_ballistic():
    traj = simulate_point_mass(SOLVERS["ncp.pgs"], [0.0, 0.0, 1.0], 0.5, DT, 0.1, p0=(0, 0, 1.0))
    assert not traj.in_contact.any()
    np.testing.assert_allclose(traj.v[-1, 2], 1.0 - GRAVITY * 0.1, atol=1e-12)


def test_cube_jacobian_matches_rigid_motion():
    rng = np.random.default_rng(0)
    R = pin.exp3(rng.normal(size=3) * 0.2)
    v, omega = rng.normal(size=3), rng.normal(size=3)
    offsets = corner_offsets(0.2, R)
    J = contact_jacobian(offsets)
    h = 1e-7
    moved = corner_offsets(0.2, pin.exp3(h * omega) @ R) + h * v
    np.testing.assert_allclose(J @ np.concatenate([v, omega]), ((moved - offsets) / h).ravel(), atol=1e-5)


@pytest.mark.parametrize("name", ["ccp.pgs", "ncp.pgs", "raisim.bisection", "ccp.admm"])
def test_cube_at_rest(name):
    traj = simulate_cube(SOLVERS[name], lambda t: np.zeros(3), 0.4, DT, 0.2)
    assert traj.converged.all()
    np.testing.assert_allclose(traj.v, 0.0, atol=1e-5)  # solver accuracy eps = 1e-6
    np.testing.assert_allclose(traj.lam[:, :, 2].sum(axis=1), 9.81 * DT, atol=1e-5)


def test_dragged_cube_starts_sliding_at_mu_m_g():
    traj = simulate_cube(SOLVERS["ncp.pgs"], lambda t: np.array([20.0 * t, 0, 0]), 0.4, DT, 0.4)
    moving = traj.t[traj.v[:, 0] > 1e-4]
    np.testing.assert_allclose(moving[0], 0.4 * 9.81 / 20.0, atol=5e-3)


def test_launched_cube_ccp_lifts_off_ncp_does_not():
    ncp_traj = simulate_cube(SOLVERS["ncp.pgs"], None, 0.5, DT, 0.3, v0=[2.0, 0.0, 0.0])
    ccp_traj = simulate_cube(SOLVERS["ccp.pgs"], None, 0.5, DT, 0.3, v0=[2.0, 0.0, 0.0])
    assert ncp_traj.p[:, 2].max() - 0.1 < 1e-6
    assert ccp_traj.p[:, 2].max() - 0.1 > 1e-2
    np.testing.assert_allclose(ncp_traj.R[-1], np.eye(3), atol=1e-6)  # slides without tilting


def test_stack_holds_with_admm_and_sinks_with_pgs():
    from contactsim.stack import simulate_stack

    admm = simulate_stack(SOLVERS["ccp.admm"], 1e-3, 1e3, DT, 0.2)
    pgs = simulate_stack(SOLVERS["ncp.pgs"], 1e-3, 1e3, DT, 0.2)
    assert np.abs(admm.heavy[:, 2]).max() < 1e-4
    assert pgs.heavy[-1, 2] < -1e-2


def test_box_configurations():
    from contactsim.visualization import box_configurations

    qs = box_configurations([np.zeros((2, 3)), np.ones((2, 3))])
    assert len(qs) == 2 and qs[0].shape == (14,)
    np.testing.assert_allclose(qs[1][7:10], 1.0)
    np.testing.assert_allclose(qs[0][3:7], [0, 0, 0, 1])
