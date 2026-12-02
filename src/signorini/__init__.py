"""Contact models (LCP, CCP, NCP, RaiSim) and their solvers for rigid-body simulation.

Usage::

    from signorini import ccp, ncp
    lam, info = ccp.admm(problem)
    lam, info = ncp.pgs(problem, over_relax=1.3)

Conventions (see README): each contact is a 3D vector (t1, t2, n) with the normal
last; ``lam`` holds impulses (force x dt) stacked as ``[3*i : 3*i + 3]``.
"""

from signorini import ccp, lcp, ncp, raisim
from signorini.problem import ContactProblem, SolverInfo
from signorini.solvers import SOLVERS

__all__ = ["ContactProblem", "SolverInfo", "SOLVERS", "ccp", "lcp", "ncp", "raisim"]
