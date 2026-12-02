"""Two point masses stacked on the ground, simulated over time (experiment E4).

A light mass ``m_light`` on the ground and a heavy one ``m_heavy`` on top; two
contacts (ground/light, light/heavy), velocity level, active when the gap is
``<= CONTACT_TOLERANCE``. Positions are displacements from the resting stack.
The Delassus matrix is that of :func:`experiments.e4_conditioning`: nearly
singular when ``m_heavy / m_light`` is large, which defeats per-contact solvers
with a limited iteration budget: the stack sinks.
"""

from dataclasses import dataclass

import numpy as np

from signorini import ContactProblem

GRAVITY = 9.81
CONTACT_TOLERANCE = 1e-5
# rows of the contact velocities: light (contact 1), heavy - light (contact 2)
STACK_JACOBIAN = np.block([[np.eye(3), np.zeros((3, 3))], [-np.eye(3), np.eye(3)]])


@dataclass
class StackTrajectory:
    """Displacements of the two masses from rest, one entry per step.

    Attributes:
        t: times.
        light, heavy: displacement of each mass, ``(n, 3)``.
        n_iter: solver iterations per step.
    """

    t: np.ndarray
    light: np.ndarray
    heavy: np.ndarray
    n_iter: np.ndarray


def simulate_stack(solver, m_light, m_heavy, dt, duration, mu=0.5, max_iter=100, eps=1e-6):
    """Simulate the stack, warm starting each step with the previous impulses."""
    M = np.diag([m_light] * 3 + [m_heavy] * 3)
    x, v = np.zeros(6), np.zeros(6)
    lam_prev = np.zeros(6)
    n = int(round(duration / dt))
    light, heavy, n_iter = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, dtype=int)
    for k in range(n):
        v_f = v + dt * np.tile([0.0, 0.0, -GRAVITY], 2)
        gaps = np.array([x[2], x[5] - x[2]])
        rows = np.concatenate([np.arange(3 * i, 3 * i + 3) for i in range(2) if gaps[i] <= CONTACT_TOLERANCE]
                              or [np.zeros(0, dtype=int)])
        lam = np.zeros(6)
        if len(rows):
            problem = ContactProblem.from_dynamics(M, STACK_JACOBIAN[rows], v_f, mu)
            lam[rows], info = solver(problem, lam0=lam_prev[rows], eps=eps, max_iter=max_iter)
            n_iter[k] = info.n_iter
        v = v_f + np.linalg.solve(M, STACK_JACOBIAN.T @ lam)
        x = x + dt * v
        lam_prev = lam
        light[k], heavy[k] = x[:3], x[3:]
    return StackTrajectory(dt * np.arange(1, n + 1), light, heavy, n_iter)
