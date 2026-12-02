"""E2 - Diagonal push: the pyramid biases friction (paper Fig. 9).

A point mass slides at 30 deg from the x axis. With the cone (NCP), friction is
opposite to the velocity and the mass stops on the initial line. With the
4-facet pyramid (LCP), the friction impulse sticks to a vertex of the pyramid
(45 deg, i.e. 15 deg off the velocity): the y velocity vanishes first and the
trajectory bends towards the x axis. With 8 facets the vertex is at 22.5 deg
and the bias is smaller.

Not launched along x nor at 45 deg: the pyramid is then symmetric about the
velocity and there is no bias. Simplification: a point mass, not a cube.
"""

from functools import partial

import numpy as np

from contactsim.cube import simulate_cube
from contactsim.pointmass import simulate_point_mass
from contactsim.visualization import add_line, box_configurations, boxes_viewer, look_at, set_animation
from experiments.common import COLORS, DT, EPS, G0, MAX_ITER, save
from signorini import SOLVERS, lcp

PARAMS = dict(
    mass=1.0,
    speed=2.0,
    theta_deg=30.0,
    mu=0.5,
    dt=DT,
    solvers=["ncp.pgs", "lcp.pgs", "lcp.pgs8"],
    eps=EPS,
    max_iter=MAX_ITER,
)

SOLVER_FUNCTIONS = {
    "ncp.pgs": SOLVERS["ncp.pgs"],
    "lcp.pgs": SOLVERS["lcp.pgs"],
    "lcp.pgs8": partial(lcp.pgs, facets=8),
}


def friction_angle(lam: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle (deg) between the tangential impulse and ``-c_T``; NaN when not sliding."""
    lam_t, c_t = lam[:, :2], c[:, :2]
    norms = np.linalg.norm(lam_t, axis=1) * np.linalg.norm(c_t, axis=1)
    cos = np.einsum("ij,ij->i", lam_t, -c_t) / np.where(norms > 1e-12, norms, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def run(**overrides) -> dict:
    """Planar trajectory and friction angle for each solver."""
    params = {**PARAMS, **overrides}
    theta = np.radians(params["theta_deg"])
    v0 = params["speed"] * np.array([np.cos(theta), np.sin(theta), 0.0])
    duration = 1.1 * params["speed"] / (params["mu"] * G0)  # until the mass stops
    data = {}
    for name in params["solvers"]:
        traj = simulate_point_mass(
            SOLVER_FUNCTIONS[name], v0, params["mu"], params["dt"], duration,
            mass=params["mass"], eps=params["eps"], max_iter=params["max_iter"],
        )
        data[name] = dict(t=traj.t, x=traj.p[:, 0], y=traj.p[:, 1],
                          angle=friction_angle(traj.lam, traj.c))
    data["initial_direction"] = v0[:2] / params["speed"]
    return data


def animate(side=0.1, spacing=0.6, slow_motion=4.0, **overrides):
    """Meshcat animation: one cube per solver, each in its lane along y with its
    initial direction drawn as a black line. Seen from above. Paused: press play."""
    params = {**PARAMS, **overrides}
    theta = np.radians(params["theta_deg"])
    direction = np.array([np.cos(theta), np.sin(theta), 0.0])
    duration = 1.1 * params["speed"] / (params["mu"] * G0)
    names = params["solvers"]
    cubes = [simulate_cube(SOLVER_FUNCTIONS[name], None, params["mu"], params["dt"], duration, a=side,
                           v0=params["speed"] * direction) for name in names]
    viz = boxes_viewer([side] * len(names), [COLORS[name] for name in names],
                       ground=(-0.2, 0.7, -0.2, spacing * len(names) + 0.1))
    for i in range(len(names)):
        origin = np.array([0.0, i * spacing, 0.001])
        add_line(viz, f"direction_{i}", [origin, origin + 0.55 * direction])
    shift = [np.array([0.0, i * spacing, 0.0]) for i in range(len(names))]
    qs = box_configurations([c.p + s for c, s in zip(cubes, shift)], [c.R for c in cubes])
    middle = 0.5 * spacing * (len(names) - 1) + 0.1
    look_at(viz, target=[0.25, middle, 0.0], eye=[0.25, middle - 0.5, 1.6])
    set_animation(viz, qs, params["dt"], slow_motion=slow_motion)
    return viz


def main():
    print("E2:", save("e2_diagonal", run(), PARAMS))


if __name__ == "__main__":
    main()
