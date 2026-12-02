"""Registry of every solver, keyed ``"<model>.<solver>"``.

All entries share the signature
``solve(problem, lam0=None, eps=1e-6, max_iter=10_000) -> (lam, SolverInfo)``.
Variants with other options can be registered with :func:`functools.partial`.
"""

from signorini import ccp, lcp, ncp, raisim

SOLVERS = {
    "lcp.pgs": lcp.pgs,
    "lcp.staggered": lcp.staggered,
    "ccp.pgs": ccp.pgs,
    "ccp.admm": ccp.admm,
    "ccp.newton": ccp.newton,
    "ncp.pgs": ncp.pgs,
    "ncp.staggered": ncp.staggered,
    "raisim.bisection": raisim.bisection,
}

# Solvers that need a problem built with ContactProblem.from_dynamics and R > 0.
NEEDS_DYNAMICS = {"ccp.newton"}

# Contact model solved by each entry, e.g. to pick the matching residual.
MODEL = {name: name.split(".")[0] for name in SOLVERS}
