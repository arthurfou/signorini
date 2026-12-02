"""Contact problem data: find impulses ``lam`` such that ``c = G @ lam + g``
satisfies the contact laws (Signorini, Coulomb, maximum dissipation)."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class ContactProblem:
    """One contact problem at a given time step.

    Build it from the Delassus matrix directly (hand-made tests), or with
    :meth:`from_dynamics` (simulation), which also keeps ``M``, ``J``, ``v_f``
    for solvers working on joint velocities (``ccp.newton``).

    Attributes:
        G: Delassus matrix ``J M^{-1} J^T``, shape ``(3*nc, 3*nc)``.
        g: free contact velocity ``J v_f``, shape ``(3*nc,)``.
        mu: friction coefficient of each contact, shape ``(nc,)``.
            A scalar is broadcast to all contacts.
        nc: number of contacts.
        R: diagonal compliance, shape ``(3*nc,)`` (a scalar is broadcast).
            ``0`` means hard contacts. It is part of the problem, not of a
            solver: every solver and residual uses ``G_eff = G + diag(R)``.
        M, J, v_f: mass matrix, contact Jacobian and free joint velocity;
            only set by :meth:`from_dynamics`.
        G_eff: ``G + diag(R)``, computed.

    Each contact block is ordered (t1, t2, n), normal last.
    """

    G: np.ndarray
    g: np.ndarray
    mu: np.ndarray
    nc: int
    R: np.ndarray | float = 0.0
    M: np.ndarray | None = field(default=None, kw_only=True, repr=False)
    J: np.ndarray | None = field(default=None, kw_only=True, repr=False)
    v_f: np.ndarray | None = field(default=None, kw_only=True, repr=False)
    G_eff: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        n = 3 * self.nc
        G = np.asarray(self.G, dtype=np.float64)
        g = np.asarray(self.g, dtype=np.float64)
        mu = np.broadcast_to(np.asarray(self.mu, dtype=np.float64), (self.nc,)).copy()
        R = np.broadcast_to(np.asarray(self.R, dtype=np.float64), (n,)).copy()
        if G.shape != (n, n):
            raise ValueError(f"G must have shape {(n, n)}, got {G.shape}")
        if g.shape != (n,):
            raise ValueError(f"g must have shape {(n,)}, got {g.shape}")
        if np.any(mu < 0):
            raise ValueError("friction coefficients must be non-negative")
        if np.any(R < 0):
            raise ValueError("compliance R must be non-negative")
        dynamics = (self.M, self.J, self.v_f)
        if any(x is not None for x in dynamics) and any(x is None for x in dynamics):
            raise ValueError("M, J and v_f must be given together (use from_dynamics)")
        # frozen dataclass: bypass __setattr__ to store the normalized arrays
        object.__setattr__(self, "G", G)
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "R", R)
        object.__setattr__(self, "G_eff", G + np.diag(R))

    @classmethod
    def from_dynamics(cls, M, J, v_f, mu, R=0.0, bias=None) -> "ContactProblem":
        """Build the problem from the dynamics: ``G = J M^{-1} J^T``, ``g = J v_f + bias``.

        Args:
            M: mass matrix, shape ``(nv, nv)``, symmetric positive definite.
            J: contact Jacobian, shape ``(3*nc, nv)``, rows ordered (t1, t2, n).
            v_f: free joint velocity, shape ``(nv,)``.
            mu: friction coefficient(s).
            R: diagonal compliance (see class docstring).
            bias: optional offset of the contact velocity, shape ``(3*nc,)``,
                e.g. a position stabilization term ``distance / dt`` on the
                normal components. The contact velocity is then
                ``c = J v + bias``.
        """
        M = np.asarray(M, dtype=np.float64)
        J = np.asarray(J, dtype=np.float64)
        v_f = np.asarray(v_f, dtype=np.float64)
        if J.shape[0] % 3:
            raise ValueError("J must have 3*nc rows")
        G = J @ np.linalg.solve(M, J.T)
        G = 0.5 * (G + G.T)  # remove round-off asymmetry
        g = J @ v_f if bias is None else J @ v_f + np.asarray(bias, dtype=np.float64)
        return cls(G, g, mu, J.shape[0] // 3, R, M=M, J=J, v_f=v_f)

    @property
    def has_dynamics(self) -> bool:
        """Whether ``M``, ``J`` and ``v_f`` are available."""
        return self.M is not None

    def contact_velocity(self, lam: np.ndarray) -> np.ndarray:
        """Return ``c = G_eff @ lam + g``."""
        return self.G_eff @ lam + self.g

    def block(self, i: int) -> slice:
        """Slice of contact ``i`` in a stacked vector."""
        return slice(3 * i, 3 * i + 3)

    @property
    def normal_idx(self) -> np.ndarray:
        """Indices of the normal components in a stacked vector."""
        return 3 * np.arange(self.nc) + 2

    @property
    def tangent_idx(self) -> np.ndarray:
        """Indices of the tangent components (t1, t2 of each contact, in order)."""
        base = 3 * np.arange(self.nc)
        return np.stack([base, base + 1], axis=1).ravel()


@dataclass
class SolverInfo:
    """Diagnostics returned by every solver.

    Attributes:
        n_iter: number of iterations performed.
        converged: whether the stopping criterion was met.
        residuals: history of the stopping value, one per iteration:
            ``eps_abs`` of the model, or the fixed-point distance for RaiSim.
        time: wall-clock solve time, in seconds.
        extra: solver-specific outputs (e.g. final ``rho`` for ADMM, joint
            velocity ``v`` for Newton), useful for warm starting.
    """

    n_iter: int
    converged: bool
    residuals: list[float]
    time: float
    extra: dict = field(default_factory=dict)
