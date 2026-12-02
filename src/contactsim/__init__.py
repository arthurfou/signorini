"""Rigid-body contact simulation built on Pinocchio and Coal.

Uses the solvers of :mod:`signorini` through a single interface: a solver is
any function ``solve(problem, lam0=None) -> (lam, SolverInfo)``, e.g.
``signorini.ccp.admm``. ``signorini`` never imports this package.
"""
