"""E1 - Sliding: the CCP violates Signorini (paper Fig. 10).

A 1 kg point mass is launched along x on the ground. The NCP keeps it on the
ground and matches the analytical deceleration ``v(t) = v0 - mu g0 t``. The CCP
returns a contact velocity ``c_N = mu ||c_T|| > 0`` when sliding: the mass
takes off and bounces, and its energy departs from the analytical one.

Levitation law (bonus X1). Anitescu's result is that the CCP separates the
bodies by ``dt mu ||c_T||`` *per contact step*: :func:`run_levitation_law`
measures that separation ``dt c_N`` against ``dt mu ||c_T||`` (slope 1), and
also the mean height during sliding. With a velocity-level contact, as here
(no position term, contact active if ``z <= 0``), the take-off velocity
``mu ||c_T||`` persists and the mass flies: the mean height scales like
``(mu v)^2 / g0`` and does not depend on ``dt``.

Simplification: a point mass instead of the paper's cube.
"""

import numpy as np

from contactsim.cube import simulate_cube
from contactsim.pointmass import simulate_point_mass, sliding_velocity
from contactsim.visualization import box_configurations, boxes_viewer, look_at, set_animation
from experiments.common import COLORS, DT, EPS, G0, MAX_ITER, save
from signorini import SOLVERS

PARAMS = dict(
    mass=1.0,
    v0=2.0,
    mu=0.5,
    dt=DT,
    duration=0.5,
    solvers=["ncp.pgs", "ccp.pgs", "raisim.bisection"],
    eps=EPS,
    max_iter=MAX_ITER,
)

LAW_PARAMS = dict(
    mass=1.0,
    mu=0.5,
    dts=[2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3],
    v0s=[0.5, 1.0, 2.0, 4.0],
    solver="ccp.pgs",
    eps=EPS,
    max_iter=MAX_ITER,
)


def run(**overrides) -> dict:
    """Height, velocity and energy over time for each solver, and the analytical solution."""
    params = {**PARAMS, **overrides}
    data = {}
    for name in params["solvers"]:
        traj = simulate_point_mass(
            SOLVERS[name], [params["v0"], 0.0, 0.0], params["mu"], params["dt"],
            params["duration"], mass=params["mass"], eps=params["eps"], max_iter=params["max_iter"],
        )
        data[name] = dict(
            t=traj.t, z=traj.p[:, 2], vx=traj.v[:, 0], vz=traj.v[:, 2],
            energy=traj.energy, kinetic=traj.kinetic_energy,
            in_contact=traj.in_contact, ncp_residual=traj.ncp_residual,
        )
    t = data[params["solvers"][0]]["t"]
    speed = sliding_velocity(t, params["v0"], params["mu"])
    data["analytic"] = dict(t=t, vx=speed, energy=0.5 * params["mass"] * speed**2,
                            t_stop=params["v0"] / (params["mu"] * G0))
    return data


def run_levitation_law(**overrides) -> dict:
    """For every ``(dt, v0)``: per-step separation and mean height of the CCP while sliding."""
    params = {**LAW_PARAMS, **overrides}
    shape = (len(params["dts"]), len(params["v0s"]))
    out = {key: np.zeros(shape) for key in ("separation", "predicted", "mean_height", "max_height")}
    for i, dt in enumerate(params["dts"]):
        for j, v0 in enumerate(params["v0s"]):
            t_stop = v0 / (params["mu"] * G0)
            traj = simulate_point_mass(
                SOLVERS[params["solver"]], [v0, 0.0, 0.0], params["mu"], dt, t_stop,
                mass=params["mass"], eps=params["eps"], max_iter=params["max_iter"],
            )
            contact = traj.in_contact & (np.linalg.norm(traj.c[:, :2], axis=1) > 1e-9)
            c = traj.c[contact]
            out["separation"][i, j] = np.mean(dt * c[:, 2])  # dt c_N
            out["predicted"][i, j] = np.mean(dt * params["mu"] * np.linalg.norm(c[:, :2], axis=1))
            out["mean_height"][i, j] = traj.p[:, 2].mean()
            out["max_height"][i, j] = traj.p[:, 2].max()
    out["dts"] = np.array(params["dts"])
    out["v0s"] = np.array(params["v0s"])
    out["mu"] = params["mu"]
    return out


def animate(solvers=("ncp.pgs", "ccp.pgs"), duration=0.6, side=0.2, spacing=0.5, slow_motion=4.0, **overrides):
    """Meshcat animation of a real cube (the paper's setup) launched with each solver.

    One lane per solver along y (first solver in front). Paused: press play in
    the viewer ("Open Controls" -> "Animations"). Returns the visualizer.
    """
    params = {**PARAMS, **overrides}
    cubes = [simulate_cube(SOLVERS[name], None, params["mu"], params["dt"], duration, a=side,
                           v0=[params["v0"], 0.0, 0.0]) for name in solvers]
    viz = boxes_viewer([side] * len(solvers), [COLORS[name] for name in solvers],
                       ground=(-0.3, 0.8, -0.3, spacing * len(solvers)))
    shift = [np.array([0.0, i * spacing, 0.0]) for i in range(len(solvers))]
    qs = box_configurations([c.p + s for c, s in zip(cubes, shift)], [c.R for c in cubes])
    look_at(viz, target=[0.2, 0.5 * spacing * (len(solvers) - 1), 0.1], eye=[0.2, -0.9, 0.2])
    set_animation(viz, qs, params["dt"], slow_motion=slow_motion)
    return viz


def main():
    print("E1:", save("e1_sliding", run(), PARAMS))
    print("E1 (levitation law):", save("e1_levitation_law", run_levitation_law(), LAW_PARAMS))


if __name__ == "__main__":
    main()
