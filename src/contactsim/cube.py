"""A cube resting on the ground plane on its four bottom corners (experiment E3).

Rigid body with an isotropic inertia ``m a^2 / 6 I_3`` (exact for a cube), so
the inertia in the world frame does not depend on the orientation and there
is no gyroscopic term. State: centre position ``p``, orientation ``R``,
linear velocity ``v`` and angular velocity ``omega``, both in the world frame.

Contact ``i`` is the bottom corner ``r_i = R (+-a/2, +-a/2, -a/2)``; its
velocity is ``v + omega x r_i``, so its Jacobian rows (t1 = x, t2 = y, n = z)
are ``[I_3, -skew(r_i)]``. As for the point mass, a corner is an active
contact when its height is ``<= CONTACT_TOLERANCE`` (10 um) and the problem
has no position term.
"""

from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from signorini import ContactProblem, ncp

GRAVITY = 9.81
# A contact is active when its height is <= CONTACT_TOLERANCE (m) rather than <= 0:
# with an exact 0, round-off (a corner 1e-10 m above the ground) switches
# contacts off for one step and makes a resting body tilt.
CONTACT_TOLERANCE = 1e-5
CORNERS = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=float)  # (x, y) signs


def corner_offsets(a: float, R: np.ndarray) -> np.ndarray:
    """Bottom corners relative to the centre, in the world frame, shape ``(4, 3)``."""
    local = np.column_stack([0.5 * a * CORNERS, np.full(4, -0.5 * a)])
    return local @ R.T


def contact_jacobian(offsets: np.ndarray) -> np.ndarray:
    """Jacobian ``(3 nc, 6)`` of the corner velocities w.r.t. ``(v, omega)``."""
    return np.vstack([np.hstack([np.eye(3), -pin.skew(r)]) for r in offsets])


def mass_matrix(m: float, a: float) -> np.ndarray:
    return np.diag([m, m, m] + [m * a**2 / 6.0] * 3)


@dataclass
class CubeTrajectory:
    """One entry per time step, after the step.

    Attributes:
        t: times.
        p, v, omega: centre position, linear and angular velocity, ``(n, 3)``.
        R: orientation, ``(n, 3, 3)``.
        lam: impulse of each corner, ``(n, 4, 3)`` (zero when inactive).
        active: which corners are in contact, ``(n, 4)``.
        ncp_residual, n_iter, converged: solver diagnostics per step.
    """

    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    omega: np.ndarray
    R: np.ndarray
    lam: np.ndarray
    active: np.ndarray
    ncp_residual: np.ndarray
    n_iter: np.ndarray
    converged: np.ndarray


def simulate_cube(
    solver,
    force,
    mu: float,
    dt: float,
    duration: float,
    m: float = 1.0,
    a: float = 0.2,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    warm_start: bool = True,
    v0=(0.0, 0.0, 0.0),
) -> CubeTrajectory:
    """Simulate the cube, initially on the ground.

    Args:
        solver: a ``signorini`` solver.
        force: ``force(t) -> (3,)`` external force applied at the centre (N),
            or ``None`` for no force.
        v0: initial linear velocity (m/s), e.g. a launch along x.
        warm_start: start each solve from the previous impulses of the corners
            that stay in contact.
    """
    p = np.array([0.0, 0.0, 0.5 * a])
    R = np.eye(3)
    v, omega = np.array(v0, dtype=float), np.zeros(3)
    if force is None:
        force = lambda t: np.zeros(3)  # noqa: E731
    M = mass_matrix(m, a)
    n = int(round(duration / dt))
    log = dict(
        p=np.zeros((n, 3)), v=np.zeros((n, 3)), omega=np.zeros((n, 3)), R=np.zeros((n, 3, 3)),
        lam=np.zeros((n, 4, 3)), active=np.zeros((n, 4), dtype=bool),
        ncp_residual=np.zeros(n), n_iter=np.zeros(n, dtype=int), converged=np.ones(n, dtype=bool),
    )
    lam_prev = np.zeros((4, 3))
    for k in range(n):
        t = k * dt
        wrench = np.concatenate([np.asarray(force(t), dtype=float) + m * np.array([0.0, 0.0, -GRAVITY]), np.zeros(3)])
        nu_f = np.concatenate([v, omega]) + dt * np.linalg.solve(M, wrench)
        offsets = corner_offsets(a, R)
        active = (p + offsets)[:, 2] <= CONTACT_TOLERANCE
        lam = np.zeros((4, 3))
        nu = nu_f
        if active.any():
            J = contact_jacobian(offsets[active])
            problem = ContactProblem.from_dynamics(M, J, nu_f, mu)
            lam0 = lam_prev[active].ravel() if warm_start else None
            lam_active, info = solver(problem, lam0=lam0, eps=eps, max_iter=max_iter)
            lam[active] = lam_active.reshape(-1, 3)
            nu = nu_f + np.linalg.solve(M, J.T @ lam_active)
            log["ncp_residual"][k] = ncp.residual(problem, lam_active)
            log["n_iter"][k] = info.n_iter
            log["converged"][k] = info.converged
        v, omega = nu[:3], nu[3:]
        p = p + dt * v
        R = pin.exp3(dt * omega) @ R
        lam_prev = lam
        log["p"][k], log["v"][k], log["omega"][k], log["R"][k] = p, v, omega, R
        log["lam"][k], log["active"][k] = lam, active
    return CubeTrajectory(t=dt * np.arange(1, n + 1), **log)
