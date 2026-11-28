"""Contact models (NCP, CCP, LCP) and solvers (PGS, ADMM) for rigid-body simulation.

Conventions (see README): each contact is a 3D vector (t1, t2, n) with the normal
last; ``lam`` holds impulses (force x dt) stacked as ``[3*i : 3*i + 3]``.
"""
