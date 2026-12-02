"""E4 - Ill-conditioning: per-contact solvers fail, ADMM holds (paper Fig. 13).

Two stacked point masses at rest: a light one (``m1``) on the ground and a
heavy one (``m2``) on top; two contacts, ground/light and light/heavy. One
static contact problem, no simulation::

    G = [[ I/m1,          -I/m1     ],      g = (0, 0, -g0 dt,  0, 0, 0)
         [-I/m1,  (1/m1 + 1/m2) I   ]]

``G`` is nearly singular (condition number ~ 4 m2/m1): the per-contact
solvers only see the diagonal blocks and stall, ADMM factorizes the whole
``G + rho I`` and converges.

Plotted residual: the stopping criterion of each solver (CCP criterion for
CCP solvers, NCP for NCP solvers, both equal here since nothing slides) and,
for RaiSim, the NCP criterion (it stops on a fixed point).
Simplification: point masses, not the paper's cubes.
"""

import numpy as np

from contactsim.stack import simulate_stack
from contactsim.visualization import box_configurations, boxes_viewer, look_at, set_animation
from experiments.common import COLORS, DT, EPS, G0, MAX_ITER, save
from signorini import SOLVERS, ContactProblem, ncp

PARAMS = dict(
    m_light=1e-3,
    m_heavy=1e3,
    mu=0.5,
    dt=DT,
    solvers=["ncp.pgs", "ccp.pgs", "raisim.bisection", "ccp.admm", "ncp.staggered"],
    eps=EPS,
    max_iter=MAX_ITER,
)

SWEEP_PARAMS = dict(
    ratios=np.logspace(0, 6, 13).tolist(),  # m_heavy / m_light, geometric mean 1 kg
    mu=0.5,
    dt=DT,
    solvers=["ncp.pgs", "ccp.pgs", "raisim.bisection", "ccp.admm", "ncp.staggered"],
    eps=EPS,
    max_iter=MAX_ITER,
)


def stacked_masses_problem(m_light: float, m_heavy: float, mu: float, dt: float) -> ContactProblem:
    """Contact problem of the two stacked masses, built from the dynamics."""
    M = np.diag([m_light] * 3 + [m_heavy] * 3)
    # contact 1: velocity of the light mass; contact 2: heavy relative to light
    J = np.block([[np.eye(3), np.zeros((3, 3))], [-np.eye(3), np.eye(3)]])
    v_f = np.tile([0.0, 0.0, -G0 * dt], 2)
    return ContactProblem.from_dynamics(M, J, v_f, mu)


def _solve(name, problem, eps, max_iter):
    options = {"record_residual": True} if name == "raisim.bisection" else {}
    lam, info = SOLVERS[name](problem, eps=eps, max_iter=max_iter, **options)
    history = info.extra.get("monitor", info.residuals)
    return lam, info, np.asarray(history)


def run(**overrides) -> dict:
    """Residual against iterations, for each solver."""
    params = {**PARAMS, **overrides}
    problem = stacked_masses_problem(params["m_light"], params["m_heavy"], params["mu"], params["dt"])
    data = {"condition_number": np.linalg.cond(problem.G)}
    for name in params["solvers"]:
        lam, info, history = _solve(name, problem, params["eps"], params["max_iter"])
        data[name] = dict(residual=history, converged=info.converged, time=info.time,
                          lam_normal=lam[2::3], ncp_residual=ncp.residual(problem, lam))
    data["exact_lam_normal"] = G0 * params["dt"] * np.array(
        [params["m_light"] + params["m_heavy"], params["m_heavy"]]
    )
    return data


def run_mass_ratio_sweep(**overrides) -> dict:
    """Final NCP criterion and iterations against the mass ratio."""
    params = {**SWEEP_PARAMS, **overrides}
    ratios = np.array(params["ratios"])
    data = {"ratios": ratios}
    for name in params["solvers"]:
        final, iterations = [], []
        for r in ratios:
            problem = stacked_masses_problem(r**-0.5, r**0.5, params["mu"], params["dt"])
            lam, info, _ = _solve(name, problem, params["eps"], params["max_iter"])
            final.append(ncp.residual(problem, lam))
            iterations.append(info.n_iter)
        data[name] = dict(final_residual=np.array(final), n_iter=np.array(iterations))
    return data


def animate(solvers=("ncp.pgs", "raisim.bisection", "ccp.admm"), duration=0.5, iteration_budget=100,
            light_side=0.05, heavy_side=0.2, spacing=0.6, slow_motion=2.0, **overrides):
    """Meshcat animation of the stack simulated over time, one lane per solver.

    Every step gets at most ``iteration_budget`` solver iterations (the budget
    of a real-time simulator), warm started with the previous impulses. The
    per-contact solvers do not support the heavy cube: the stack sinks into the
    ground (and the heavy cube into the light one). Paused: press play.
    """
    params = {**PARAMS, **overrides}
    sizes, colors, positions = [], [], []
    for i, name in enumerate(solvers):
        traj = simulate_stack(SOLVERS[name], params["m_light"], params["m_heavy"], params["dt"], duration,
                              mu=params["mu"], max_iter=iteration_budget)
        lane = np.array([0.0, i * spacing, 0.0])
        positions.append(traj.light + lane + [0.0, 0.0, 0.5 * light_side])
        positions.append(traj.heavy + lane + [0.0, 0.0, light_side + 0.5 * heavy_side])
        sizes += [light_side, heavy_side]
        colors += [COLORS[name], COLORS[name]]
    viz = boxes_viewer(sizes, colors, ground=(-0.4, 0.4, -0.4, spacing * len(solvers)))
    qs = box_configurations(positions)
    middle = 0.5 * spacing * (len(solvers) - 1)
    look_at(viz, target=[0.0, middle, 0.08], eye=[-1.5, middle, 0.35])
    set_animation(viz, qs, params["dt"], slow_motion=slow_motion)
    return viz


def main():
    print("E4:", save("e4_conditioning", run(), PARAMS))
    print("E4 (mass ratio):", save("e4_mass_ratio", run_mass_ratio_sweep(), SWEEP_PARAMS))


if __name__ == "__main__":
    main()
