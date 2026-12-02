# signorini

Partial reimplementation and extension of **"Contact Models in Robotics: a Comparative Analysis"**
(Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, J. Carpentier — [arXiv:2304.06372](https://arxiv.org/abs/2304.06372)),
carried out as the article study of the MVA master's robotics class.

The project compares several **contact models** (NCP – Nonlinear Complementarity Problem, CCP – Cone Complementarity Problem, LCP – Linear Complementarity Problem) and several **solvers** (PGS, ADMM) on simple scenes, in order to measure what each approximation costs physically (violation of contact laws, energy) and numerically (convergence, robustness).

| Deadline | Date |
|---|---|
| Poster session (A1), Inria Paris | 3 December 2026, 09:00–12:00 |
| Report (5–8 pages, LaTeX template provided) | 18 December 2026 |

---

## Contents

- [signorini](#signorini)
  - [Contents](#contents)
  - [Installation](#installation)
  - [Theoretical background](#theoretical-background)
    - [Time step](#time-step)
    - [The three physical laws](#the-three-physical-laws)
    - [Models](#models)
    - [Selected solvers](#selected-solvers)
    - [Stopping criterion](#stopping-criterion)
  - [Conventions](#conventions)
  - [Code architecture](#code-architecture)
    - [Solver interface](#solver-interface)
    - [Simulation interface](#simulation-interface)
  - [Roadmap](#roadmap)
    - [Phase 1: poster (until 2 December)](#phase-1-poster-until-2-december)
    - [Phase 2: report (3 to 18 December)](#phase-2-report-3-to-18-december)
  - [Testing strategy](#testing-strategy)
  - [Experiments](#experiments)
  - [Extensions](#extensions)
  - [Development rules](#development-rules)
  - [Notes for the AI assistant](#notes-for-the-ai-assistant)
  - [References](#references)

---

## Installation

The project uses [Pixi](https://pixi.sh) (conda-forge packages + lock file).

```bash
git clone <repo-url> signorini
cd signorini
pixi install
pixi run python -c "import pinocchio, coal; print(pinocchio.__version__, coal.__version__)"
```

Main dependencies: `python=3.12`, `pinocchio`, `coal`, `numpy`, `scipy`, `matplotlib`, `pytest`, `cvxpy`, `example-robot-data` (Solo-12 model).

Available tasks (to be completed as the project progresses):

```bash
pixi run test          # run the test suite
pixi run experiments   # run E1-E4, save the data to results/ (or pixi run e1, e2, e3, e4)
pixi run figures       # draw poster/figures/*.svg from results/
```

---

## Theoretical background

### Time step

Semi-implicit Euler integration, time step $\Delta t$ (1 ms by default).

1. Free velocity: $M v_f = M v_t + (\tau - b)\,\Delta t$
2. Contact impulses: $M v_{t+1} = M v_f + J^\top \lambda$
3. Contact velocity: $c = J v_{t+1} = G\lambda + g$, with
   - $G = J M^{-1} J^\top$: the **Delassus matrix**
   - $g = J v_f$

The contact problem is to find $\lambda$ (one 3D impulse per contact) consistent with the laws below.
The difficulty comes from $G$: it couples the contacts, can be singular (underdetermined problem) and ill-conditioned (extreme mass ratios).

### The three physical laws

- **Signorini** (unilateral contact): $0 \le \lambda_N \perp c_N \ge 0$
- **Coulomb**: $\lambda \in K_\mu = \{\lambda : \|\lambda_T\|_2 \le \mu \lambda_N\}$
- **Maximum dissipation principle (MDP)**: when sliding, $\lambda_T = -\mu\lambda_N \, c_T / \|c_T\|$

Three regimes per contact:

| Regime | Impulse $\lambda$ | Velocity $c$ |
|---|---|---|
| Take-off | $\lambda = 0$ | $c_N > 0$ |
| Stick | inside the cone | $c = 0$ |
| Slide | on the cone boundary, opposite to $c_T$ | $c_N = 0$, $c_T \neq 0$ |

### Models

| Model | Formulation | What is lost | Used by |
|---|---|---|---|
| **NCP** – Nonlinear Complementarity Problem | $K_\mu \ni \lambda \perp c + \Gamma(c) \in K_\mu^*$, $\Gamma(c) = (0, 0, \mu\|c_T\|)$ | nothing (non-convex, non-smooth) | reference |
| **CCP** – Cone Complementarity Problem | $K_\mu \ni \lambda \perp c \in K_\mu^*$ ⇔ KKT of $\min_{\lambda\in K_\mu} \tfrac12\lambda^\top G\lambda + g^\top\lambda$ | Signorini when sliding: $c_N = \mu\|c_T\| > 0$, levitation $\approx \Delta t\,\mu\|c_T\|$ | MuJoCo, Drake |
| **LCP** – Linear Complementarity Problem | cone replaced by a pyramid $\|\lambda_T\|_\infty \le \mu\lambda_N$ | isotropy: the force gets stuck in the corners | ODE, Bullet |
| RaiSim | force restricted to the plane $c_N = 0$, per-contact heuristics | MDP | RaiSim |

Dual cone: $K_\mu^* = \{c : c_N \ge \mu\|c_T\|\}$. The term $\Gamma$ (De Saxcé correction) turns the dual condition into $c_N \ge 0$, i.e. Signorini.

**Compliance (MuJoCo)**: replacing $G$ with $G + R$ makes the problem strictly convex, but it is a numerical regularization with no physical justification: forces depend on $R$, and stiction disappears (an object slowly slides down a slope that should hold it).

### Selected solvers

Every algorithm of the paper is implemented:

| Call | Model | Paper algorithm |
|---|---|---|
| `lcp.pgs` | LCP – Linear Complementarity Problem | Alg. 1 |
| `lcp.staggered` | LCP – Linear Complementarity Problem | Alg. 7, box friction sets |
| `ccp.pgs` | CCP – Cone Complementarity Problem | Alg. 2 |
| `ccp.admm` | CCP – Cone Complementarity Problem | Alg. 3 (dual) |
| `ccp.newton` | CCP – Cone Complementarity Problem | Alg. 4 (primal, needs `R > 0`) |
| `ncp.pgs` | NCP – Nonlinear Complementarity Problem | Alg. 6 |
| `ncp.staggered` | NCP – Nonlinear Complementarity Problem | Alg. 7 |
| `raisim.bisection` | RaiSim | Alg. 5 |

Not implemented: Lemke and Dantzig (pivoting LCP methods, cited but not detailed in the paper), interior-point methods.

**PGS** loops over contacts: local update using the diagonal block $G_{ii}$, then projection. Only the projection differs between the NCP, CCP and LCP variants.

**ADMM** (dual CCP), with $\tilde G = G + \rho I$:

$$
\lambda \leftarrow -\tilde G^{-1}(g - \rho z + \gamma), \quad
z \leftarrow \mathrm{proj}_{K_\mu}(\lambda + \gamma/\rho), \quad
\gamma \leftarrow \gamma + \rho(\lambda - z)
$$

$\tilde G$ is Cholesky-factorized once per problem (or whenever $\rho$ changes).

### Stopping criterion

For each contact $i$:

- primal residual $\epsilon_p^{(i)}$: distance from $\lambda_i$ to $K_\mu$;
- dual residual $\epsilon_d^{(i)}$: distance from $c_i + \Gamma(c_i)$ to $K_\mu^*$ (without $\Gamma$ for the CCP);
- complementarity $\epsilon_c^{(i)}$: $|\lambda_i^\top (c_i + \Gamma(c_i))|$.

Stop when $\epsilon_{abs} = \max_i \max(\epsilon_p^{(i)}, \epsilon_d^{(i)}, \epsilon_c^{(i)}) \le 10^{-6}$, or after `max_iter` = 10,000 iterations.

Each model module exposes its criterion as `residual(problem, lam)`. RaiSim violates the MDP, so the NCP criterion does not vanish at its solutions: `raisim.bisection` stops on the fixed-point criterion $\|\lambda_k - \lambda_{k-1}\|_\infty \le \epsilon$, and `raisim.residual` (the NCP criterion) measures its distance to the true contact laws.
As in the paper, impulses are rescaled by $\Delta t$ so that the threshold does not depend on the time step.

---

## Conventions

> **Apply everywhere.** An inconsistency here is the most likely source of bugs in the project.

- **Component order**: each contact is a 3D vector **(t₁, t₂, n)**, normal last (paper's convention).
- **Stacking**: for `nc` contacts, `lam` and `c` are vectors of size `3 * nc`; contact `i` occupies `[3*i : 3*i + 3]`.
- **Impulses, not forces**: `lam` is an impulse (force × Δt).
- **Contact frame**: the normal points from the ground towards the object; `t1`, `t2` complete a right-handed orthonormal basis.
- **SI units** everywhere.
- **Types**: `numpy.ndarray` of `float64`, no `np.matrix`.

---

## Code architecture

```
signorini/
├── pixi.toml / pixi.lock
├── README.md
├── src/signorini/
│   ├── __init__.py       # exposes ContactProblem, SOLVERS and the model modules
│   ├── problem.py        # ContactProblem (G, g, mu, nc, R; from_dynamics), SolverInfo
│   ├── projections.py    # cone, dual cone, pyramid, disk, box, De Saxcé, cone Jacobian
│   ├── lcp.py            # Linear Complementarity Problem: residual, pgs (Alg. 1), staggered
│   ├── ccp.py            # Cone Complementarity Problem: residual, pgs (Alg. 2), admm (Alg. 3), newton (Alg. 4)
│   ├── ncp.py            # Nonlinear Complementarity Problem: residual, pgs (Alg. 6), staggered (Alg. 7)
│   ├── raisim.py         # residual (NCP), bisection (Alg. 5)
│   ├── _pgs.py           # shared per-contact Gauss-Seidel loop (+ relaxation)
│   ├── _admm.py          # shared ADMM for QPs over simple sets (rho adaptation)
│   ├── _staggered.py     # shared staggered projections (ADMM sub-solvers)
│   ├── solvers.py        # registry: SOLVERS = {"ccp.admm": ccp.admm, ...}
│   └── metrics.py        # eps_abs machinery; physical diagnostics (to come)
├── src/contactsim/       # simulation, built on Pinocchio (never imported by signorini)
│   ├── terrain.py        # FlatTerrain, BumpyTerrain: analytic height fields
│   ├── scene.py          # Scene (model, contact spheres, terrain, mu); make_solo()
│   ├── simulate.py       # detect_contacts, step(), rollout(), Trajectory
│   ├── controllers.py    # TrotController (stand-in for the MPC of the paper)
│   ├── pointmass.py      # point mass on the ground, one contact (E1, E2)
│   ├── cube.py           # cube on its 4 bottom corners, hand-written J (E3)
│   ├── contact_dyn.py    # cubes on a plane with Coal, from the MVA TP
│   └── visualization.py  # sub_sample, from the MVA TP
├── tests/
│   ├── test_projections.py
│   ├── test_problem.py
│   ├── test_single_contact.py   # analytical cases, every model
│   ├── test_ccp.py              # vs cvxpy; Newton vs dual solvers with compliance
│   ├── test_multi_contact.py    # every solver on random problems
│   ├── test_contactsim.py       # terrain, contact Jacobian, Solo standing and trotting
│   ├── test_pointmass_cube.py   # point mass and cube scenes
│   └── test_experiments.py      # short runs of E1-E4 and their figures
│   └── test_cube_at_rest.py     # (to come)
├── experiments/          # package: common.py, e1_sliding.py ... e4_conditioning.py, make_figures.py
├── notebooks/            # one per experiment (e1_sliding ... e4_conditioning), lcp, solo_trot
├── results/              # raw .npz data (git-ignored)
├── figures/              # final figures (report)
├── poster/               # poster sources; poster/figures/*.svg generated by make_figures
└── report/
```

### Solver interface

One module per contact model, one function per solver:

```python
from signorini import ContactProblem, ccp, ncp

problem = ContactProblem.from_dynamics(M, J, v_f, mu, R=0.0)   # or ContactProblem(G, g, mu, nc)
lam, info = ccp.admm(problem)
lam, info = ncp.pgs(problem, lam0=lam_prev, over_relax=1.3)
err = ncp.residual(problem, lam)          # NCP criterion of any solution
```

All solvers share the same signature; options specific to a solver are keyword-only:

```python
def solve(problem: ContactProblem,
          lam0: np.ndarray | None = None,   # warm start
          eps: float = 1e-6,
          max_iter: int = 10_000,
          *, **solver_options) -> tuple[np.ndarray, SolverInfo]:
    ...
```

`SolverInfo` contains `n_iter`, `converged`, `residuals` (history of the stopping value), `time`, and `extra` (e.g. final `rho` of ADMM, joint velocity `v` of Newton).

Implementation tricks of Sec. III-E are options: `over_relax` (PGS, ADMM), `rho` / `adaptive_rho` (ADMM, spectral rule), warm start through `lam0` (and `rho=info.extra["rho"]` for ADMM). `SOLVERS` maps `"<model>.<solver>"` to each function; register variants with `functools.partial`.

**Compliance.** `R` (diagonal, `0` = hard contacts) is part of the problem: every solver and residual uses $G + R$. `ccp.newton` works on joint velocities, so it needs a problem built with `from_dynamics` and `R > 0`. To measure the bias of a compliance, evaluate a residual on `dataclasses.replace(problem, R=0.0)`.

**Documented deviations from the paper** (see docstrings): LCP stopping criterion, initial ADMM `rho` ($\sqrt{\lambda_{min}\lambda_{max}}$), exact eigenvalues instead of power iteration, Armijo constants of Newton, RaiSim relaxation schedule and bisection bracket, RaiSim fixed-point stopping.

### Simulation interface

Two packages: `signorini` is a library of contact solvers (NumPy + SciPy only); `contactsim` simulates robots with
Pinocchio and takes any `signorini` solver as a plain function. The only interface between them is
`ContactProblem.from_dynamics(M, J, v_f, mu, bias=...)` in, `(lam, info)` out.

```python
from contactsim.scene import make_solo
from contactsim.terrain import BumpyTerrain
from contactsim.controllers import TrotController
from contactsim.simulate import rollout
from signorini import ncp

scene = make_solo(BumpyTerrain(), mu=0.3)
traj = rollout(scene, TrotController(scene, v_target=0.3), ncp.pgs, dt=1e-3, duration=5.0)
traj.base_velocity, traj.ncp_residual, traj.solve_time, traj.n_iter   # one entry per step
```

`q, v, res = step(scene, q, v, tau, solver, dt, lam_prev)` advances one step. Contacts are spheres on frames of the
model (Solo: the feet) against an analytic terrain; a sphere within 5 mm of the ground is an active contact and its
normal velocity is shifted by `distance / dt` (position stabilization). Persisting contacts are warm started with
their previous impulse. The NCP criterion of every solution is logged whatever the solver (paper, Fig. 18-19).

---

## Roadmap

### Phase 1: poster (until 2 December)

- [x] Pixi environment + GitHub repository
- [x] `problem.py`: `ContactProblem`
- [x] `projections.py` + `tests/test_projections.py`
- [x] `solvers/pgs.py` (NCP, LCP) + `tests/test_single_contact.py`
- [x] Every solver of the paper, one module per model (`lcp`, `ccp`, `ncp`, `raisim`) + tests
- [x] Split: `signorini` (solvers) / `contactsim` (simulation)
- [x] `contactsim`: Solo-12, terrains, `step` / `rollout`, trot controller + `notebooks/solo_trot.ipynb` (Fig. 18-19)
- [ ] `contactsim`: cube scenes on the same `step` / `rollout` + `tests/test_cube_at_rest.py`
- [x] PGS CCP and PGS LCP (change of projection)
- [x] ADMM + `tests/test_ccp.py` (vs cvxpy)
- [ ] `metrics.py`: physical diagnostics
- [x] Experiments E1-E4 (`experiments/`, one notebook each, `pixi run experiments`)
- [x] Poster figures (`pixi run figures` → `poster/figures/*.svg`)
- [ ] A1 poster (print on 2 December: 8 A4 sheets)

### Phase 2: report (3 to 18 December)

- [ ] Selected extensions (see [Extensions](#extensions))
- [ ] Remaining experiments
- [ ] LaTeX report (5–8 pages)
- [ ] Final README: how to reproduce each figure

---

## Testing strategy

Validation order: **do not plug a solver into the simulation before it has passed the single-contact tests.**

1. **Projections**: the result lies in the cone; projection is idempotent; edge cases (point inside the cone, point in the polar cone → 0, apex).
2. **Single contact, analytical cases** (point mass, $G$ and $g$ built by hand):
   - take-off: $g_N > 0$ ⇒ $\lambda = 0$;
   - stick: small tangential push ⇒ $c = 0$, $\lambda$ inside the cone;
   - slide: large push ⇒ $\lambda$ on the boundary, $\lambda_T$ opposite to $c_T$, $c_N = 0$ (NCP) or $c_N = \mu\|c_T\|$ (CCP).
3. **CCP vs cvxpy**: on random problems ($G$ symmetric positive definite), the PGS-CCP and ADMM solutions match the SOCP solution computed by cvxpy; with a compliance, `ccp.newton` matches them.
4. **Cube at rest**: zero velocities and constant energy over 1 s of simulation, for every solver.

---

## Experiments

| ID | Scene | Comparison | Measured quantities | Expected message |
|---|---|---|---|---|
| **E1** | cube thrown, sliding on a plane | NCP vs CCP | height, $c_N$, energy over time vs analytical solution | the CCP levitates (≈ Δt·μ‖c_T‖) and dissipates incorrectly |
| **E2** | cube pushed diagonally | NCP vs LCP (4 and 8 facets) | planar trajectory | the pyramid deflects the trajectory |
| **E3** | cube at rest, 4 contacts | PGS vs ADMM | tangential impulses (internal forces) | PGS can create internal forces |
| **E4** | 10³ kg cube on a 10⁻³ kg cube | PGS vs ADMM | residual vs iterations | PGS fails to converge, ADMM holds |
| **E5** | scenes E1 to E4 | all solvers, with and without warm start | accuracy reached vs time | PGS fast at low accuracy, ADMM better at high accuracy |

Default parameters: $\Delta t = 1$ ms, $\epsilon_{abs} = 10^{-6}$, `max_iter` = 10,000, μ = 0.5 (unless stated otherwise).

Each `experiments/eX_*.py` module:
1. defines its parameters (`PARAMS`) at the top of the file;
2. has a `run(**overrides)` that returns the data, without writing or plotting;
3. has a `main()` (`pixi run eX`) that saves data and parameters to `results/eX_*.npz`.

`experiments/make_figures.py` has one `plot_*` function per figure; `pixi run figures` draws them from `results/` to
`poster/figures/*.svg`, and the notebooks `notebooks/eX_*.ipynb` call `run()` and the same functions, so a notebook
shows exactly the poster figure. Constants ($\Delta t$, $g_0$, $\epsilon$, `max_iter`), colors and labels of the
solvers are in `experiments/common.py`.

Each module also has an `animate()` that shows the experiment in Meshcat through Pinocchio (one lane per solver, with
cubes, and for E3 the internal forces as red arrows; E4 simulates the stack over time with 100 iterations per step,
`contactsim/stack.py`). The animation does not start by itself: "Open Controls" → "Animations" → "play" in the viewer.
Helpers in `contactsim/visualization.py` (`boxes_viewer`, `look_at`, `set_animation`, ...).

E1, E2 and E4 use point masses instead of the paper's cubes (one line on the poster). Findings that differ from the
first expectations:

- **E1**: with a velocity-level contact (active if $z \le 0$, no position term), the CCP *bounces* (as in the paper's
  Fig. 10). The separation per contact step is exactly $\Delta t\,\mu\|c_T\|$, but the mean height scales like
  $(\mu v)^2/g_0$ and does not depend on $\Delta t$.
- **E2**: the LCP friction points to the pyramid vertex (45°), so the $y$ velocity vanishes first and the trajectory
  bends towards the $x$ axis (18° instead of 30°), not towards 45°.

---

## Extensions

Ordered from cheapest to most ambitious.

| ID | Idea | Estimated cost | Target |
|---|---|---|---|
| X1 | Check the CCP levitation law: measured height vs Δt·μ‖c_T‖, log-log | ½ day | poster |
| X2 | Compliance $G + R$ in ADMM: cube on an inclined plane, spurious sliding velocity as a function of $R$ | ½ day | poster |
| X3 | Warm start and over-relaxation: iteration count as a function of α | ½ day | report |
| X4 | Anderson / Nesterov acceleration for PGS and ADMM, on the ill-conditioned case | 1–2 days | report |
| X5 | Gradients through contact (finite differences): $\partial x_T / \partial v_0$ and $\partial x_T / \partial \mu$ under NCP, CCP, compliance | 2–3 days | report (left open by the authors) |
| X6 | Comparison with actual MuJoCo (`pip install mujoco`) on the same scenes | 1 day | report |

Current choice: X1 and X2 for the poster, X5 for the report (to be confirmed).

---

## Development rules

- Small commits, one per validated step ("projections + tests", "PGS NCP: single-contact tests pass", ...).
- Every new solver or projection comes with its tests.
- `pixi run test` must pass before each commit.
- No magic numbers: physical and numerical parameters are arguments or named constants.
- Random seeds are fixed and saved with the results.
- Code stays in pure NumPy (no JIT, no C++): readability first, and timings are compared between solvers written in the same style.

---

## Notes for the AI assistant

This README also serves as context when working with an assistant. Points to follow:

- **Language**: code, comments, docstrings and docs in English; discussion may happen in French.
- **Conventions**: always (t₁, t₂, n) with the normal last, impulses rather than forces (see [Conventions](#conventions)).
- **Follow the roadmap order** and tick the boxes as you go.
- **No solver in the simulation without single-contact tests** (see [Testing strategy](#testing-strategy)).
- **Stay faithful to the paper**: when in doubt about an algorithm, refer to Section III and Algorithms 1, 2, 3, 5 and 6 of the paper, and explicitly flag any deviation.
- **Scope**: do not add Lemke, Dantzig or interior-point solvers unless explicitly asked.
- **Tight schedule**: favour simple, tested, readable code over completeness.

---

## References

- Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, J. Carpentier. *Contact Models in Robotics: a Comparative Analysis.* [arXiv:2304.06372](https://arxiv.org/abs/2304.06372).
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio): rigid-body dynamics.
- [Coal](https://github.com/coal-library/coal) (formerly HPP-FCL): collision detection.