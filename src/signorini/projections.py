"""Projections onto friction cones and related operators, for one contact.

Every function takes a 3D vector ordered (t1, t2, n), normal last.
Use :func:`apply_per_contact` to apply them to stacked vectors of size ``3*nc``.
"""

from collections.abc import Callable

import numpy as np

DEFAULT_PYRAMID_FACETS = 4


def project_cone(x: np.ndarray, mu: float) -> np.ndarray:
    """Euclidean projection onto the Coulomb cone ``K_mu = {||x_T|| <= mu x_N}``."""
    xt, xn = x[:2], x[2]
    t = np.linalg.norm(xt)
    if t <= mu * xn:  # inside the cone
        return x.copy()
    if mu * t <= -xn:  # inside the polar cone
        return np.zeros(3)
    # project onto the boundary ray of direction (mu * xt / t, 1)
    s = (mu * t + xn) / (1.0 + mu**2)
    out = np.empty(3)
    out[:2] = mu * s * xt / t
    out[2] = s
    return out


def project_cone_jacobian(x: np.ndarray, mu: float) -> np.ndarray:
    """Jacobian of :func:`project_cone` at ``x``, a symmetric 3x3 matrix.

    Inside the cone it is the identity, inside the polar cone zero. On the
    remaining region the projection is ``s (mu u, 1)`` with ``u = x_T / ||x_T||``
    and ``s = (mu ||x_T|| + x_N) / (1 + mu^2)``, which is differentiated
    directly. At the kinks between regions, one of the one-sided Jacobians is
    returned (any element of the generalized Jacobian is fine for Newton).
    """
    xt, xn = x[:2], x[2]
    t = np.linalg.norm(xt)
    if t <= mu * xn:
        return np.eye(3)
    if mu * t <= -xn:
        return np.zeros((3, 3))
    u = xt / t  # t > 0 here
    s = (mu * t + xn) / (1.0 + mu**2)
    k = 1.0 / (1.0 + mu**2)
    jac = np.empty((3, 3))
    jac[:2, :2] = mu**2 * k * np.outer(u, u) + mu * s / t * (np.eye(2) - np.outer(u, u))
    jac[:2, 2] = jac[2, :2] = mu * k * u
    jac[2, 2] = k
    return jac


def project_dual_cone(x: np.ndarray, mu: float) -> np.ndarray:
    """Euclidean projection onto the dual cone ``K_mu^* = {x_N >= mu ||x_T||}``."""
    if mu == 0.0:  # half-space x_N >= 0
        out = x.copy()
        out[2] = max(out[2], 0.0)
        return out
    return project_cone(x, 1.0 / mu)


def project_disk(x_t: np.ndarray, radius: float) -> np.ndarray:
    """Projection of a tangent vector onto the disk ``||x_t|| <= radius`` (NCP)."""
    norm = np.linalg.norm(x_t)
    if norm <= radius:
        return x_t.copy()
    return x_t * (radius / norm)


def project_box(x_t: np.ndarray, radius: float) -> np.ndarray:
    """Projection of a tangent vector onto the box ``||x_t||_inf <= radius`` (LCP)."""
    return np.clip(x_t, -radius, radius)


def polygon_vertices(n_facets: int) -> np.ndarray:
    """Vertices of the friction polygon of inradius 1 (the pyramid at ``mu lam_N = 1``).

    Vertex ``k`` lies between the facets of normals ``d_k`` and ``d_{k+1}``
    (:func:`pyramid_directions`); with 4 facets they are ``(+-1, +-1)``.
    """
    half = np.pi / n_facets
    phi = 2.0 * np.pi * np.arange(n_facets) / n_facets + half
    return np.stack([np.cos(phi), np.sin(phi)], axis=1) / np.cos(half)


def project_polygon(x_t: np.ndarray, radius: float, n_facets: int) -> np.ndarray:
    """Projection of a tangent vector onto the regular polygon ``{d_k . x <= radius}``.

    It is the tangential friction set of the ``n_facets`` pyramid; with 4
    facets it is the box of :func:`project_box`. Exact: the closest point of
    every edge is computed and the nearest kept.
    """
    if radius <= 0.0:
        return np.zeros(2)
    d = pyramid_directions(n_facets)
    if np.all(d @ x_t <= radius):
        return x_t.copy()
    vertices = radius * polygon_vertices(n_facets)
    best, best_dist = None, np.inf
    for k in range(n_facets):
        a, b = vertices[k - 1], vertices[k]  # edge of facet k
        s = np.clip((x_t - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0)
        p = a + s * (b - a)
        dist = np.linalg.norm(x_t - p)
        if dist < best_dist:
            best, best_dist = p, dist
    return best


def desaxce_correction(c: np.ndarray, mu: float) -> np.ndarray:
    """De Saxce correction ``Gamma(c) = (0, 0, mu ||c_T||)``."""
    return np.array([0.0, 0.0, mu * np.linalg.norm(c[:2])])


def pyramid_directions(n_facets: int) -> np.ndarray:
    """Unit outward normals ``d_k`` (in the tangent plane) of the pyramid facets.

    The pyramid is ``{d_k . x_T <= mu x_N for all k}``; it circumscribes the
    cone. With 4 facets it is ``||x_T||_inf <= mu x_N`` (paper's LCP).
    """
    if n_facets < 3:
        raise ValueError("a pyramid needs at least 3 facets")
    theta = 2.0 * np.pi * np.arange(n_facets) / n_facets
    return np.stack([np.cos(theta), np.sin(theta)], axis=1)


def project_pyramid(
    x: np.ndarray, mu: float, n_facets: int = DEFAULT_PYRAMID_FACETS
) -> np.ndarray:
    """Euclidean projection onto the polyhedral friction pyramid.

    Exact: for a point outside, the projection lies on a facet, an edge or
    the apex; all candidates are enumerated and the closest feasible one kept.
    """
    d = pyramid_directions(n_facets)
    if _in_pyramid(x, mu, d):
        return x.copy()

    candidates = [np.zeros(3)]
    # facets: plane with normal a_k = (d_k, -mu) through the origin
    for dk in d:
        a = np.array([dk[0], dk[1], -mu])
        p = x - (a @ x) / (a @ a) * a
        if _in_pyramid(p, mu, d):
            candidates.append(p)
    # edges: rays between consecutive facets
    half = np.pi / n_facets
    r = mu / np.cos(half)
    for k in range(n_facets):
        phi = 2.0 * np.pi * k / n_facets + half
        e = np.array([r * np.cos(phi), r * np.sin(phi), 1.0])
        s = max(e @ x, 0.0) / (e @ e)
        candidates.append(s * e)

    dist = [np.linalg.norm(x - p) for p in candidates]
    return candidates[int(np.argmin(dist))]


def _in_pyramid(x: np.ndarray, mu: float, d: np.ndarray, tol: float = 1e-12) -> bool:
    scale = tol * max(1.0, np.linalg.norm(x))
    return bool(x[2] >= -scale and np.all(d @ x[:2] <= mu * x[2] + scale))


def apply_per_contact(
    f: Callable[..., np.ndarray], x: np.ndarray, mu: np.ndarray, **kwargs
) -> np.ndarray:
    """Apply a single-contact operator ``f(x_i, mu_i, **kwargs)`` to a stacked vector."""
    nc = len(mu)
    out = np.empty(3 * nc)
    for i in range(nc):
        out[3 * i : 3 * i + 3] = f(x[3 * i : 3 * i + 3], mu[i], **kwargs)
    return out
