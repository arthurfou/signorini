"""Static terrains given by a height function ``z = h(x, y)``.

Contacts are computed analytically from ``h`` and its gradient (exact for a
flat terrain, first order in the slope otherwise), which avoids relying on
mesh/heightfield collision routines.
"""

from dataclasses import dataclass, field

import numpy as np


class Terrain:
    """Base class: subclasses implement :meth:`height` and :meth:`gradient`."""

    def height(self, x: float, y: float) -> float:
        raise NotImplementedError

    def gradient(self, x: float, y: float) -> np.ndarray:
        raise NotImplementedError

    def normal(self, x: float, y: float) -> np.ndarray:
        """Unit normal pointing out of the ground, ``(-h_x, -h_y, 1) / norm``."""
        hx, hy = self.gradient(x, y)
        n = np.array([-hx, -hy, 1.0])
        return n / np.linalg.norm(n)

    def mesh(self, extent: float = 3.0, resolution: int = 121):
        """Grid ``(X, Y, Z)`` for plotting / visualization."""
        s = np.linspace(-extent, extent, resolution)
        X, Y = np.meshgrid(s, s)
        Z = np.vectorize(self.height)(X, Y)
        return X, Y, Z


class FlatTerrain(Terrain):
    """The plane ``z = 0``."""

    def height(self, x, y):
        return 0.0

    def gradient(self, x, y):
        return np.zeros(2)


@dataclass
class BumpyTerrain(Terrain):
    """Smooth random terrain: a sum of ``n_waves`` plane waves.

    ``h(x, y) = amplitude / sqrt(n_waves) * sum_k sin(k_k . (x, y) + phi_k)``,
    with random directions, wavelengths in ``[wavelength / 2, wavelength]``
    and phases; the standard deviation of ``h`` is ``amplitude / sqrt(2)``.

    The terrain is flat within ``flat_radius`` of the origin (smooth blend),
    so the robot can start standing.
    """

    amplitude: float = 0.02
    wavelength: float = 0.4
    n_waves: int = 16
    flat_radius: float = 0.3
    seed: int = 0
    _k: np.ndarray = field(init=False, repr=False)
    _phi: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        theta = rng.uniform(0.0, 2.0 * np.pi, self.n_waves)
        lengths = rng.uniform(self.wavelength / 2.0, self.wavelength, self.n_waves)
        self._k = (2.0 * np.pi / lengths)[:, None] * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        self._phi = rng.uniform(0.0, 2.0 * np.pi, self.n_waves)

    def _waves(self, x, y):
        arg = self._k @ np.array([x, y]) + self._phi
        scale = self.amplitude / np.sqrt(self.n_waves)
        return scale * np.sin(arg).sum(), scale * (np.cos(arg) @ self._k)

    def _blend(self, x, y):
        # 0 inside flat_radius, 1 beyond 2 * flat_radius, C1 in between
        r = np.hypot(x, y)
        s = np.clip((r - self.flat_radius) / self.flat_radius, 0.0, 1.0)
        w = s * s * (3.0 - 2.0 * s)
        dw_dr = 6.0 * s * (1.0 - s) / self.flat_radius if 0.0 < s < 1.0 else 0.0
        grad_r = np.array([x, y]) / r if r > 0.0 else np.zeros(2)
        return w, dw_dr * grad_r

    def height(self, x, y):
        h, _ = self._waves(x, y)
        w, _ = self._blend(x, y)
        return w * h

    def gradient(self, x, y):
        h, dh = self._waves(x, y)
        w, dw = self._blend(x, y)
        return w * dh + h * dw
