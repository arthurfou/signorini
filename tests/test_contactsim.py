"""Simulation layer: terrain, contact kinematics, and Solo-12 in closed loop."""

import numpy as np
import pinocchio as pin
import pytest

from contactsim.controllers import TrotController
from contactsim.scene import make_solo
from contactsim.simulate import detect_contacts, mass_matrix, rollout
from contactsim.terrain import BumpyTerrain, FlatTerrain
from signorini import SOLVERS
from signorini.solvers import NEEDS_DYNAMICS

DT = 1e-3
NAMES = [name for name in SOLVERS if name not in NEEDS_DYNAMICS]


@pytest.fixture(scope="module")
def solo():
    return make_solo()


def test_bumpy_terrain_gradient_matches_finite_differences():
    terrain = BumpyTerrain(seed=3)
    h = 1e-6
    for x, y in np.random.default_rng(0).uniform(-2.0, 2.0, size=(50, 2)):
        fd = [
            (terrain.height(x + h, y) - terrain.height(x - h, y)) / (2 * h),
            (terrain.height(x, y + h) - terrain.height(x, y - h)) / (2 * h),
        ]
        np.testing.assert_allclose(terrain.gradient(x, y), fd, atol=1e-6)
    assert terrain.height(0.1, 0.1) == 0.0  # flat start area


def test_solo_starts_with_four_feet_on_the_ground(solo):
    contacts = detect_contacts(solo, solo.q0)
    assert contacts.keys == [0, 1, 2, 3]
    np.testing.assert_allclose(contacts.distance, 0.0, atol=1e-3)
    np.testing.assert_allclose(contacts.frames[:, :, 2], [[0.0, 0.0, 1.0]] * 4)


def test_contact_jacobian_matches_finite_differences(solo):
    # J v is the velocity of the contact points, in the contact frames
    rng = np.random.default_rng(0)
    model = solo.model
    q = solo.q0.copy()
    v = rng.normal(size=model.nv) * 0.1
    contacts = detect_contacts(solo, q)
    h = 1e-7

    def points(qq):
        pin.framesForwardKinematics(model, solo.data, qq)
        centers = np.array([solo.data.oMf[fid].translation for fid in solo.frame_ids])
        return centers  # flat ground: the contact point is below the centre

    # the point of the sphere touching the ground moves like the centre plus
    # omega x (-r n); compare with the rigid motion of that material point
    p0 = points(q)
    rotations = [solo.data.oMf[fid].rotation.copy() for fid in solo.frame_ids]
    q1 = pin.integrate(model, q, v * h)
    p1 = points(q1)
    for i in range(4):
        R0, R1 = rotations[i], solo.data.oMf[solo.frame_ids[i]].rotation
        offset = np.array([0.0, 0.0, -solo.contact_radius])  # world offset at q
        material = R1 @ R0.T @ offset  # same material point at q1
        velocity = ((p1[i] + material) - (p0[i] + offset)) / h
        frame = contacts.frames[i]
        np.testing.assert_allclose(contacts.J[3 * i : 3 * i + 3] @ v, frame.T @ velocity, atol=1e-5)


def test_mass_matrix_is_symmetric(solo):
    M = mass_matrix(solo, solo.q0)
    np.testing.assert_allclose(M, M.T)
    assert np.all(np.linalg.eigvalsh(M) > 0)


@pytest.mark.parametrize("name", NAMES)
def test_solo_stands_with_every_solver(solo, name):
    q_ref = solo.q0[7:].copy()

    def hold(t, q, v):
        tau = np.zeros(solo.model.nv)
        tau[6:] = 5.0 * (q_ref - q[7:]) - 0.2 * v[6:]
        return tau

    traj = rollout(solo, hold, SOLVERS[name], DT, 1.0)  # time to settle
    assert traj.converged.all()
    assert abs(traj.q[-1][2] - solo.q0[2]) < 0.02
    assert np.abs(traj.v[-1]).max() < 1e-2


@pytest.mark.parametrize("terrain, mu", [(FlatTerrain(), 0.9), (BumpyTerrain(), 0.3)])
def test_solo_trots_forward(terrain, mu):
    scene = make_solo(terrain, mu=mu)
    traj = rollout(scene, TrotController(scene, v_target=0.3), SOLVERS["ncp.pgs"], DT, 2.0)
    assert traj.q[-1][2] > 0.18  # did not fall
    assert traj.q[-1][0] > 0.2  # moved forward
    assert np.all(traj.ncp_residual <= 1e-5)
