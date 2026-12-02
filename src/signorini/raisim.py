"""RaiSim contact model (paper Sec. III-C): per contact, the CCP is solved on the
plane of zero normal velocity, which restores Signorini but loses the MDP.

Solver: :func:`bisection` (Alg. 5).

Because RaiSim violates the MDP, the NCP criterion does not vanish at its
solutions: :func:`residual` (the NCP criterion, as in the paper) measures how
far a RaiSim solution is from the true contact laws, while the solver stops on
the fixed-point criterion ``||lam_k - lam_{k-1}||_inf <= eps``, the other
option given by the paper.
"""

from collections.abc import Iterator

import numpy as np

from signorini import _pgs, ncp
from signorini.problem import ContactProblem, SolverInfo

residual = ncp.residual

N_ANGLE_SAMPLES = 64  # coarse sampling of the ellipse, to bracket the minimum
BISECTION_TOL = 1e-14  # stop the bisection on theta below this bracket width
BISECTION_MAX_ITER = 100


def _ellipse_point(theta, G_ii, g_t, mu):
    """Point of ``K_mu ∩ {(G_ii lam + g_t)_N = 0}`` at polar angle ``theta``.

    ``lam = lam_N(theta) (mu cos theta, mu sin theta, 1)``, and ``lam_N`` is
    set by the plane equation. Returns ``(lam, d lam / d theta)``, or
    ``(None, None)`` where the plane does not cut that generator.
    """
    e = np.array([np.cos(theta), np.sin(theta)])
    de = np.array([-np.sin(theta), np.cos(theta)])
    den = G_ii[2, 2] + mu * G_ii[2, :2] @ e
    if den <= 0.0:
        return None, None
    lam_n = -g_t[2] / den
    dlam_n = g_t[2] * mu * (G_ii[2, :2] @ de) / den**2
    d = np.array([mu * e[0], mu * e[1], 1.0])
    dd = np.array([mu * de[0], mu * de[1], 0.0])
    return lam_n * d, dlam_n * d + lam_n * dd


def _sliding_solve(G_ii, g_t, mu):
    """Solve eq. 23: ``min 1/2 lam^T G_ii lam + g_t^T lam`` on the ellipse.

    The ellipse is parametrized by the angle ``theta`` (Fig. 7) and the 1D
    problem solved by bisection on its derivative. Deviation: the initial
    bracket comes from a coarse sampling of ``theta``, not from RaiSim's
    original geometric construction.
    """
    if mu == 0.0:  # the cone is the normal ray
        return np.array([0.0, 0.0, -g_t[2] / G_ii[2, 2]])

    def objective(theta):
        lam, _ = _ellipse_point(theta, G_ii, g_t, mu)
        return np.inf if lam is None else 0.5 * lam @ G_ii @ lam + g_t @ lam

    def derivative(theta):
        lam, dlam = _ellipse_point(theta, G_ii, g_t, mu)
        return (G_ii @ lam + g_t) @ dlam

    thetas = 2.0 * np.pi * np.arange(N_ANGLE_SAMPLES) / N_ANGLE_SAMPLES
    k = int(np.argmin([objective(t) for t in thetas]))
    width = 2.0 * np.pi / N_ANGLE_SAMPLES
    lo, hi = thetas[k] - width, thetas[k] + width
    if np.isfinite(objective(lo)) and np.isfinite(objective(hi)):
        if derivative(lo) <= 0.0 <= derivative(hi):
            for _ in range(BISECTION_MAX_ITER):
                if hi - lo <= BISECTION_TOL:
                    break
                mid = 0.5 * (lo + hi)
                if derivative(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            lam, _ = _ellipse_point(0.5 * (lo + hi), G_ii, g_t, mu)
            return lam
    lam, _ = _ellipse_point(thetas[k], G_ii, g_t, mu)  # bracket failed: best sample
    return lam


def _local_update(G_ii, lam_i, c_i, mu_i):
    g_t = c_i - G_ii @ lam_i  # velocity of contact i as if it were free (line 3)
    if g_t[2] > 0.0:  # take-off (line 5)
        return np.zeros(3)
    lam_v0 = -np.linalg.solve(G_ii, g_t)  # zero contact velocity (line 4)
    if lam_v0[2] >= 0.0 and np.linalg.norm(lam_v0[:2]) <= mu_i * lam_v0[2]:  # stiction
        return lam_v0
    return _sliding_solve(G_ii, g_t, mu_i)  # sliding (line 10)


def _relaxation_schedule(alpha: float, alpha_min: float, decay: float) -> Iterator[float]:
    # Alg. 5, line 13: alpha <- decay * alpha + (1 - decay) * alpha_min
    while True:
        yield alpha
        alpha = decay * alpha + (1.0 - decay) * alpha_min


def bisection(
    problem: ContactProblem,
    lam0: np.ndarray | None = None,
    eps: float = 1e-6,
    max_iter: int = 10_000,
    *,
    alpha: float = 1.0,
    alpha_min: float = 0.7,
    decay: float = 0.99,
    record_residual: bool = False,
) -> tuple[np.ndarray, SolverInfo]:
    """Per-contact bisection algorithm of RaiSim (paper Alg. 5).

    Each contact guesses its mode from its free velocity: take-off, stiction
    (the impulse cancelling the velocity is in the cone), or sliding (eq. 23,
    solved by bisection). Stops on the fixed-point criterion (module
    docstring); ``info.residuals`` holds its history.

    Args:
        alpha, alpha_min, decay: relaxation schedule of Alg. 5 (lines 12-13),
            ``alpha <- decay alpha + (1 - decay) alpha_min`` after every contact
            update. Deviation: the paper does not state the values; ours.
        record_residual: also record the NCP criterion after each sweep, in
            ``info.extra["monitor"]`` (convergence plots).
    """
    return _pgs.gauss_seidel(
        problem, lam0, eps, max_iter,
        local_solve=_local_update,
        residual=residual,
        relaxation=_relaxation_schedule(alpha, alpha_min, decay),
        fixpoint=True,
        monitor=residual if record_residual else None,
    )
