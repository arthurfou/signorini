"""E3 - Internal forces of per-contact solvers (paper Fig. 12).

A 1 kg cube (side 0.2 m, mu = 0.4) rests on its 4 bottom corners and is
dragged along x by a force growing from 0 to 20 N in 1 s; it starts sliding
at ``F = mu m g0 ~ 3.9 N`` (t ~ 0.2 s). With 4 contacts for 6 degrees of
freedom, the contact problem is underdetermined (G singular): at stiction
many sets of tangential impulses give the same motion.

By symmetry the y component of every corner impulse should vanish. The
per-contact solvers (PGS, RaiSim) converge to some point of the solution set
that depends on the sweep order, with y components that cancel pairwise:
internal forces "stretching" the cube. ADMM, through its proximal term, picks
the solution without them.
"""

import numpy as np

from contactsim.cube import simulate_cube
from contactsim.visualization import add_arrows, box_configurations, boxes_viewer, look_at, set_animation
from experiments.common import COLORS, DT, EPS, MAX_ITER, save
from signorini import SOLVERS

PARAMS = dict(
    mass=1.0,
    side=0.2,
    mu=0.4,
    force_rate=20.0,  # N/s, along x
    dt=DT,
    duration=1.0,
    solvers=["ccp.pgs", "ncp.pgs", "raisim.bisection", "ccp.admm"],
    warm_start=True,
    eps=EPS,
    max_iter=MAX_ITER,
)


def run(**overrides) -> dict:
    """y impulse of each corner, x velocity and height of the cube, per solver."""
    params = {**PARAMS, **overrides}
    rate = params["force_rate"]
    data = {}
    for name in params["solvers"]:
        traj = simulate_cube(
            SOLVERS[name], lambda t: np.array([rate * t, 0.0, 0.0]), params["mu"], params["dt"],
            params["duration"], m=params["mass"], a=params["side"], eps=params["eps"],
            max_iter=params["max_iter"], warm_start=params["warm_start"],
        )
        data[name] = dict(t=traj.t, lam_y=traj.lam[:, :, 1], lam_x=traj.lam[:, :, 0],
                          vx=traj.v[:, 0], z=traj.p[:, 2], ncp_residual=traj.ncp_residual)
    data["sliding_onset"] = params["mu"] * params["mass"] * 9.81 / rate
    return data



ARROW_SCALE = 0.08  # m of arrow per N of internal force
ARROW_COLOR = "#D62728"
ARROW_MAX = 0.15  # m: the CCP impacts after the start of sliding would give 1 m arrows


def animate(duration=0.4, spacing=0.6, slow_motion=8.0, **overrides):
    """Meshcat animation: one cube per solver (lanes along y), with a red arrow
    per corner showing the y component of its friction force (the internal
    forces), ``ARROW_SCALE`` m per N, clipped to ``ARROW_MAX``. Paused: press play."""
    from contactsim.cube import CORNERS

    params = {**PARAMS, **overrides}
    names, a, rate = params["solvers"], params["side"], params["force_rate"]
    local_corners = np.column_stack([0.5 * a * CORNERS, np.full(4, -0.5 * a)])
    viz = boxes_viewer([a] * len(names), [COLORS[name] for name in names],
                       ground=(-0.3, 0.5, -0.3, spacing * len(names)))
    positions, rotations, arrows = [], [], []
    for i, name in enumerate(names):
        cube = simulate_cube(SOLVERS[name], lambda t: np.array([rate * t, 0.0, 0.0]), params["mu"],
                             params["dt"], duration, m=params["mass"], a=a, eps=params["eps"],
                             max_iter=params["max_iter"], warm_start=params["warm_start"])
        lane = np.array([0.0, i * spacing, 0.0])
        positions.append(cube.p + lane)
        rotations.append(cube.R)
        add_arrows(viz, name, 4, ARROW_COLOR)
        corners = cube.p[:, None, :] + np.einsum("nij,kj->nki", cube.R, local_corners) + lane + [0, 0, 0.005]
        vectors = np.zeros(corners.shape)
        force_y = cube.lam[:, :, 1] / params["dt"]  # impulse -> force (N)
        vectors[:, :, 1] = np.clip(ARROW_SCALE * force_y, -ARROW_MAX, ARROW_MAX)
        arrows.append(np.stack([corners, vectors], axis=2))  # (n, 4, 2, 3)
    qs = box_configurations(positions, rotations)
    middle = 0.5 * spacing * (len(names) - 1)
    look_at(viz, target=[0.0, middle, 0.0], eye=[-1.0, middle, 1.1])
    set_animation(viz, qs, params["dt"], slow_motion=slow_motion, arrows=np.concatenate(arrows, axis=1))
    return viz


def main():
    print("E3:", save("e3_internal_forces", run(), PARAMS))


if __name__ == "__main__":
    main()
