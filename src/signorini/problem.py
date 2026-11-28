"""Contact problem data: find impulses ``lam`` such that ``c = G @ lam + g``
satisfies the contact laws (Signorini, Coulomb, maximum dissipation)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ContactProblem:
    """One contact problem at a given time step.

    Attributes:
        G: Delassus matrix ``J M^{-1} J^T``, shape ``(3*nc, 3*nc)``.
        g: free contact velocity ``J v_f``, shape ``(3*nc,)``.
        mu: friction coefficient of each contact, shape ``(nc,)``.
            A scalar is broadcast to all contacts.
        nc: number of contacts.

    Each contact block is ordered (t1, t2, n), normal last.
    """

    G: np.ndarray
    g: np.ndarray
    mu: np.ndarray
    nc: int

    def __post_init__(self):
        G = np.asarray(self.G, dtype=np.float64)
        g = np.asarray(self.g, dtype=np.float64)
        mu = np.broadcast_to(np.asarray(self.mu, dtype=np.float64), (self.nc,)).copy()
        n = 3 * self.nc
        if G.shape != (n, n):
            raise ValueError(f"G must have shape {(n, n)}, got {G.shape}")
        if g.shape != (n,):
            raise ValueError(f"g must have shape {(n,)}, got {g.shape}")
        if np.any(mu < 0):
            raise ValueError("friction coefficients must be non-negative")
        # frozen dataclass: bypass __setattr__ to store the normalized arrays
        object.__setattr__(self, "G", G)
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "mu", mu)

    def contact_velocity(self, lam: np.ndarray) -> np.ndarray:
        """Return ``c = G @ lam + g``."""
        return self.G @ lam + self.g

    def block(self, i: int) -> slice:
        """Slice of contact ``i`` in a stacked vector."""
        return slice(3 * i, 3 * i + 3)
