# signorini

Partial reimplementation and extension of **"Contact Models in Robotics: a Comparative Analysis"**
(Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, J. Carpentier — [arXiv:2304.06372](https://arxiv.org/abs/2304.06372)),
carried out as the article study of the MVA master's robotics class.

The project compares several **contact models** (NCP, CCP, LCP) and several **solvers** (PGS, ADMM) on simple scenes, in order to measure what each approximation costs physically (violation of contact laws, energy) and numerically (convergence, robustness).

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

Main dependencies: `python=3.12`, `pinocchio`, `coal`, `numpy`, `scipy`, `matplotlib`, `pytest`, `cvxpy`.

Available tasks (to be completed as the project progresses):

```bash
pixi run test        # run the test suite
pixi run sliding     # experiment E1 (sliding cube)
pixi run figures     # regenerate all figures from results/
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
| **NCP** | $K_\mu \ni \lambda \perp c + \Gamma(c) \in K_\mu^*$, $\Gamma(c) = (0, 0, \mu\|c_T\|)$ | nothing (non-convex, non-smooth) | reference |
| **CCP** | $K_\mu \ni \lambda \perp c \in K_\mu^*$ ⇔ KKT of $\min_{\lambda\in K_\mu} \tfrac12\lambda^\top G\lambda + g^\top\lambda$ | Signorini when sliding: $c_N = \mu\|c_T\| > 0$, levitation $\approx \Delta t\,\mu\|c_T\|$ | MuJoCo, Drake |
| **LCP** | cone replaced by a pyramid $\|\lambda_T\|_\infty \le \mu\lambda_N$ | isotropy: the force gets stuck in the corners | ODE, Bullet |
| RaiSim | force restricted to the plane $c_N = 0$, per-contact heuristics | MDP | RaiSim |

Dual cone: $K_\mu^* = \{c : c_N \ge \mu\|c_T\|\}$. The term $\Gamma$ (De Saxcé correction) turns the dual condition into $c_N \ge 0$, i.e. Signorini.

**Compliance (MuJoCo)**: replacing $G$ with $G + R$ makes the problem strictly convex, but it is a numerical regularization with no physical justification: forces depend on $R$, and stiction disappears (an object slowly slides down a slope that should hold it).

### Selected solvers

| Solver | Model | Paper algorithm | Status |
|---|---|---|---|
| PGS | NCP | Alg. 6 | required |
| PGS | CCP | Alg. 2 | required |
| ADMM (dual) | CCP | Alg. 3 | required |
| PGS | LCP | Alg. 1 | recommended |
| RaiSim bisection | RaiSim | Alg. 5 | optional |

Not selected: Lemke, Dantzig, Newton on the primal (Alg. 4), staggered projections (Alg. 7), interior-point methods.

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
│   ├── __init__.py
│   ├── problem.py        # dataclass ContactProblem(G, g, mu, nc)
│   ├── projections.py    # project_cone, project_pyramid, desaxce_correction, ...
│   ├── solvers/
│   │   ├── __init__.py   # solver registry: SOLVERS = {"pgs_ncp": ..., ...}
│   │   ├── pgs.py        # generic PGS, projection passed as a parameter
│   │   └── admm.py       # ADMM for the CCP
│   ├── metrics.py        # residuals, Signorini / MDP violation, energy
│   ├── scene.py          # scenes: cube on a plane, stacked cubes; M, J, contacts
│   └── simulate.py       # step() and rollout()
├── tests/
│   ├── test_projections.py
│   ├── test_single_contact.py
│   ├── test_ccp_vs_cvxpy.py
│   └── test_cube_at_rest.py
├── experiments/          # one script per experiment (E1, E2, ...)
├── results/              # raw .npz data (git-ignored)
├── figures/              # final figures (poster, report)
├── poster/
└── report/
```

### Solver interface

All solvers share the same signature:

```python
def solve(problem: ContactProblem,
          lam0: np.ndarray | None = None,   # warm start
          eps: float = 1e-6,
          max_iter: int = 10_000,
          **options) -> tuple[np.ndarray, SolverInfo]:
    ...
```

`SolverInfo` contains at least: `n_iter`, `converged`, `residuals` (history of $\epsilon_{abs}$), `time`.

### Simulation interface

```python
state = step(scene, state, solver, dt)               # one step
traj = rollout(scene, state0, solver, dt, n_steps)   # full trajectory
```

`traj` stores positions, velocities, impulses, iteration counts and metrics at each step.
Warm starting uses the previous step's impulse when the set of active contacts has not changed.

---

## Roadmap

### Phase 1: poster (until 2 December)

- [x] Pixi environment + GitHub repository
- [x] `problem.py`: `ContactProblem`
- [x] `projections.py` + `tests/test_projections.py`
- [ ] `solvers/pgs.py` (NCP) + `tests/test_single_contact.py`
- [ ] `scene.py`: cube on a plane (contacts = corners at height ≤ 0, detected by hand)
- [ ] `simulate.py` + `tests/test_cube_at_rest.py`
- [ ] PGS CCP and PGS LCP (change of projection)
- [ ] `solvers/admm.py` + `tests/test_ccp_vs_cvxpy.py`
- [ ] `metrics.py`
- [ ] Experiments E1, E2 (and E3 or E4 if time allows)
- [ ] Poster figures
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
3. **CCP vs cvxpy**: on random problems ($G$ symmetric positive definite), the PGS-CCP and ADMM solutions match the SOCP solution computed by cvxpy.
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

Each `experiments/eX_*.py` script:
1. defines its parameters at the top of the file;
2. saves raw data and parameters to `results/eX_*.npz`;
3. plots nothing: figures are produced by `experiments/make_figures.py`.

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
- **Scope**: do not add unselected solvers (Lemke, Dantzig, Newton, staggered projections, interior-point methods) unless explicitly asked.
- **Tight schedule**: favour simple, tested, readable code over completeness.

---

## References

- Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, J. Carpentier. *Contact Models in Robotics: a Comparative Analysis.* [arXiv:2304.06372](https://arxiv.org/abs/2304.06372).
- [Pinocchio](https://github.com/stack-of-tasks/pinocchio): rigid-body dynamics.
- [Coal](https://github.com/coal-library/coal) (formerly HPP-FCL): collision detection.