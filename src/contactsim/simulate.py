"""Time stepping with a contact solver of :mod:`signorini` (README, "Time step").

One step, semi-implicit Euler with time step ``dt``:

1. free velocity      ``v_f = v + dt M^{-1} (tau - b(q, v))``
2. contact detection  spheres of the scene against the terrain
3. contact problem    ``G = J M^{-1} J^T``, ``g = J v_f + d / dt`` (see below)
4. solve              ``lam, info = solver(problem, lam0)``
5. velocity update    ``v+ = v_f + M^{-1} J^T lam``
6. integration        ``q+ = q (+) dt v+``  (on the configuration manifold)

Position stabilization: a sphere within ``CONTACT_MARGIN`` of the ground is
an active contact, at signed distance ``d``. Its normal velocity is shifted
by ``d / dt`` (``STABILIZATION d / dt`` if ``d < 0``), so that the condition
``c_N >= 0`` means "no penetration at the next step": a gap is closed in one
step instead of making the foot hover, and a penetration is removed gradually.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from contactsim.scene import Scene
from signorini import ContactProblem, ncp

CONTACT_MARGIN = 5e-3  # m: larger than the distance travelled in one step
STABILIZATION = 0.2  # fraction of a penetration removed per step

Solver = Callable[..., tuple[np.ndarray, object]]
Controller = Callable[[float, np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Contacts:
    """Active contacts at one step.

    Attributes:
        keys: index (in ``scene.contact_frames``) of each active sphere.
        J: contact Jacobian, shape ``(3*nc, nv)``, rows (t1, t2, n) per contact.
        distance: signed distance of each sphere to the ground, shape ``(nc,)``.
        frames: contact frames ``[t1 t2 n]`` (columns), shape ``(nc, 3, 3)``.
        points: contact points in the world, shape ``(nc, 3)``.
    """

    keys: list[int]
    J: np.ndarray
    distance: np.ndarray
    frames: np.ndarray
    points: np.ndarray

    @property
    def nc(self) -> int:
        return len(self.keys)


def _contact_frame(n: np.ndarray) -> np.ndarray:
    """Right-handed orthonormal basis ``[t1 t2 n]``, ``t1`` close to world x."""
    t1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
    t1 /= np.linalg.norm(t1)
    return np.column_stack([t1, np.cross(n, t1), n])


def detect_contacts(scene: Scene, q: np.ndarray) -> Contacts:
    """Active contacts in configuration ``q`` (kinematics must not be computed)."""
    model, data, r = scene.model, scene.data, scene.contact_radius
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacements(model, data)
    keys, rows, dists, frames, points = [], [], [], [], []
    for k, fid in enumerate(scene.frame_ids):
        center = data.oMf[fid].translation
        n = scene.terrain.normal(center[0], center[1])
        d = (center[2] - scene.terrain.height(center[0], center[1])) * n[2] - r
        if d > CONTACT_MARGIN:
            continue
        point = center - r * n
        J6 = pin.getFrameJacobian(model, data, fid, pin.LOCAL_WORLD_ALIGNED)
        # velocity of the contact point of the sphere: v_center + omega x (point - center)
        J_point = J6[:3] - pin.skew(point - center) @ J6[3:]
        R = _contact_frame(n)
        keys.append(k)
        rows.append(R.T @ J_point)
        dists.append(d)
        frames.append(R)
        points.append(point)
    nv = model.nv
    return Contacts(
        keys,
        np.vstack(rows) if rows else np.zeros((0, nv)),
        np.array(dists),
        np.array(frames).reshape(-1, 3, 3),
        np.array(points).reshape(-1, 3),
    )


def mass_matrix(scene: Scene, q: np.ndarray) -> np.ndarray:
    """Full symmetric mass matrix (Pinocchio's ``crba`` fills the upper triangle)."""
    M = pin.crba(scene.model, scene.data, q)
    return np.triu(M) + np.triu(M, 1).T


@dataclass
class StepResult:
    """Outputs of one step, besides the new state."""

    contacts: Contacts
    problem: ContactProblem | None
    lam: np.ndarray  # impulses, shape (3*nc,)
    info: object | None  # SolverInfo, None without contact


def step(
    scene: Scene,
    q: np.ndarray,
    v: np.ndarray,
    tau: np.ndarray,
    solver: Solver,
    dt: float,
    lam_prev: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, StepResult]:
    """Advance the state ``(q, v)`` by one time step ``dt``.

    Args:
        tau: generalized forces, shape ``(nv,)`` (zero on the free flyer).
        solver: any ``signorini`` solver, e.g. ``signorini.ccp.admm``.
        lam_prev: impulse of each contact at the previous step, keyed by
            contact sphere; persisting contacts are warm started with it.
    """
    model, data = scene.model, scene.data
    M = mass_matrix(scene, q)
    b = pin.nonLinearEffects(model, data, q, v)
    v_f = v + dt * np.linalg.solve(M, tau - b)
    contacts = detect_contacts(scene, q)

    if contacts.nc == 0:
        v_next, problem, lam, info = v_f, None, np.zeros(0), None
    else:
        bias = np.zeros(3 * contacts.nc)
        d = contacts.distance
        bias[2::3] = np.where(d > 0.0, d, STABILIZATION * d) / dt
        problem = ContactProblem.from_dynamics(M, contacts.J, v_f, scene.mu, bias=bias)
        lam0 = None
        if lam_prev:
            lam0 = np.concatenate([lam_prev.get(k, np.zeros(3)) for k in contacts.keys])
        lam, info = solver(problem, lam0=lam0)
        v_next = v_f + np.linalg.solve(M, contacts.J.T @ lam)

    q_next = pin.integrate(model, q, v_next * dt)
    return q_next, v_next, StepResult(contacts, problem, lam, info)


@dataclass
class Trajectory:
    """Logged quantities, one entry per step (arrays after :meth:`finalize`)."""

    dt: float
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    v: list = field(default_factory=list)
    tau: list = field(default_factory=list)
    n_contacts: list = field(default_factory=list)
    ncp_residual: list = field(default_factory=list)  # NCP criterion of the solution
    solve_time: list = field(default_factory=list)  # s
    n_iter: list = field(default_factory=list)
    converged: list = field(default_factory=list)
    wall_time: float = 0.0

    def finalize(self) -> "Trajectory":
        for name in ("t", "q", "v", "tau", "n_contacts", "ncp_residual", "solve_time", "n_iter", "converged"):
            setattr(self, name, np.asarray(getattr(self, name)))
        return self

    @property
    def base_velocity(self) -> np.ndarray:
        """Linear velocity of the base in the world frame, shape ``(n, 3)``."""
        out = np.empty((len(self.t), 3))
        for i, (q, v) in enumerate(zip(self.q, self.v)):
            out[i] = pin.Quaternion(q[3:7]).toRotationMatrix() @ v[:3]
        return out


def rollout(
    scene: Scene,
    controller: Controller,
    solver: Solver,
    dt: float,
    duration: float,
    q0: np.ndarray | None = None,
    v0: np.ndarray | None = None,
    warm_start: bool = True,
    stop_if: Callable[[np.ndarray], bool] | None = None,
) -> Trajectory:
    """Simulate ``duration`` seconds in closed loop with ``controller``.

    The NCP criterion of every contact solution is logged whatever the solver,
    to compare all of them on the same physical laws (paper, Fig. 18-19).

    Args:
        controller: ``tau = controller(t, q, v)``; build a fresh one per rollout
            if it has an internal state.
        warm_start: initialize the solver with the previous impulses.
        stop_if: optional early stop on the configuration (e.g. a fall).
    """
    start = time.perf_counter()
    q = scene.q0.copy() if q0 is None else q0.copy()
    v = np.zeros(scene.model.nv) if v0 is None else v0.copy()
    traj = Trajectory(dt)
    lam_prev = None
    for k in range(int(round(duration / dt))):
        t = k * dt
        tau = controller(t, q, v)
        q, v, res = step(scene, q, v, tau, solver, dt, lam_prev if warm_start else None)
        lam_prev = {key: res.lam[3 * i : 3 * i + 3] for i, key in enumerate(res.contacts.keys)}

        traj.t.append(t + dt)
        traj.q.append(q)
        traj.v.append(v)
        traj.tau.append(tau)
        traj.n_contacts.append(res.contacts.nc)
        if res.info is None:
            traj.ncp_residual.append(0.0)
            traj.solve_time.append(0.0)
            traj.n_iter.append(0)
            traj.converged.append(True)
        else:
            traj.ncp_residual.append(ncp.residual(res.problem, res.lam))
            traj.solve_time.append(res.info.time)
            traj.n_iter.append(res.info.n_iter)
            traj.converged.append(res.info.converged)
        if stop_if is not None and stop_if(q):
            break
    traj.wall_time = time.perf_counter() - start
    return traj.finalize()
