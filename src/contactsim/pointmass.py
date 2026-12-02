"""A point mass on the ground plane ``z = 0``: one contact, ``G = I / m``.

The simplest scene where the contact models differ (experiments E1, E2):
the contact frame is the world frame (t1 = x, t2 = y, n = z) and, at each step::

    v_f = v + dt (0, 0, -g0)                 free velocity
    contact active if z <= 10 um             (no position term in the problem)
    G = I / m,  g = v_f                      contact problem
    v+ = v_f + lam / m,  p+ = p + dt v+      semi-implicit Euler

Without a position term, a contact solution with ``c_N > 0`` (the CCP when
sliding) makes the mass take off with that velocity: it bounces, as the cube
of the paper's Fig. 10.
"""

from dataclasses import dataclass

import numpy as np

from signorini import ContactProblem, ncp

GRAVITY = 9.81
# A contact is active when its height is <= CONTACT_TOLERANCE (m) rather than <= 0:
# with an exact 0, round-off (a corner 1e-10 m above the ground) switches
# contacts off for one step and makes a resting body tilt.
CONTACT_TOLERANCE = 1e-5


@dataclass
class PointMassTrajectory:
    """One entry per time step, after the step (``t[k] = (k + 1) dt``).

    Attributes:
        t: times, shape ``(n,)``.
        p, v: position and velocity, shape ``(n, 3)``.
        lam: contact impulse (zero without contact), shape ``(n, 3)``.
        c: contact velocity ``G lam + g`` (NaN without contact), shape ``(n, 3)``.
        in_contact: whether the contact was active, shape ``(n,)``.
        ncp_residual: NCP criterion of the solution (0 without contact).
        n_iter: solver iterations (0 without contact).
        mass, dt: parameters.
    """

    t: np.ndarray
    p: np.ndarray
    v: np.ndarray
    lam: np.ndarray
    c: np.ndarray
    in_contact: np.ndarray
    ncp_residual: np.ndarray
    n_iter: np.ndarray
    mass: float
    dt: float

    @property
    def kinetic_energy(self) -> np.ndarray:
        return 0.5 * self.mass * np.sum(self.v**2, axis=1)

    @property
    def energy(self) -> np.ndarray:
        """Mechanical energy: kinetic + gravity potential (zero on the ground)."""
        return self.kinetic_energy + self.mass * GRAVITY * self.p[:, 2]


def simulate_point_mass(
    solver,
    v0,
    mu: float,
    dt: float,
    duration: float,
    mass: float = 1.0,
    p0=(0.0, 0.0, 0.0),
    eps: float = 1e-6,
    max_iter: int = 10_000,
) -> PointMassTrajectory:
    """Simulate the point mass with a ``signorini`` solver (see module docstring)."""
    p = np.array(p0, dtype=float)
    v = np.array(v0, dtype=float)
    G = np.eye(3) / mass
    gravity = np.array([0.0, 0.0, -GRAVITY])
    n = int(round(duration / dt))
    log = {key: np.zeros((n, 3)) for key in ("p", "v", "lam", "c")}
    in_contact = np.zeros(n, dtype=bool)
    residual = np.zeros(n)
    n_iter = np.zeros(n, dtype=int)
    lam_prev = None
    for k in range(n):
        v_f = v + dt * gravity
        lam = np.zeros(3)
        c = np.full(3, np.nan)
        if p[2] <= CONTACT_TOLERANCE:
            problem = ContactProblem(G, v_f, mu, nc=1)
            lam, info = solver(problem, lam0=lam_prev, eps=eps, max_iter=max_iter)
            c = problem.contact_velocity(lam)
            in_contact[k] = True
            residual[k] = ncp.residual(problem, lam)
            n_iter[k] = info.n_iter
            lam_prev = lam
        else:
            lam_prev = None
        v = v_f + lam / mass
        p = p + dt * v
        log["p"][k], log["v"][k], log["lam"][k], log["c"][k] = p, v, lam, c
    return PointMassTrajectory(
        t=dt * np.arange(1, n + 1),
        in_contact=in_contact,
        ncp_residual=residual,
        n_iter=n_iter,
        mass=mass,
        dt=dt,
        **log,
    )


def sliding_velocity(t: np.ndarray, v0: float, mu: float) -> np.ndarray:
    """Analytical speed of a mass sliding with Coulomb friction: ``max(v0 - mu g0 t, 0)``."""
    return np.maximum(v0 - mu * GRAVITY * t, 0.0)
