"""Independent velocity-moment oracle for the Michie-King DF, and binned predictions.

The DF is f ∝ exp(-s^2 u_t^2/2) [exp(W - u^2/2) - 1] on u^2 < 2W, with u = v/sigma,
s = r/r_a and u_t the tangential speed (both components). The moments are computed
here in the (u_r, u_t) form, independent of the package's speed/direction-cosine
density (Dawson's function) and its Gauss-Legendre rule: the u_r integral is closed
in erf, and u_t -> a = sqrt(2W - u_t^2) makes the remaining integrand smooth for
adaptive quadrature (QUADPACK, relative tolerance 1e-12).

Shared by tests/validation/test_michie_physics.py and scripts/validate_michie.py.
"""

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import erf

_X, _WX = np.polynomial.legendre.leggauss(24)


def _j0(a):
    """int_{-a}^{a} [exp((a^2 - x^2)/2) - 1] dx.

    Closed form in erf; below a = 1/2 the closed form cancels (the result is O(a^3)),
    so there the integrand expm1(a^2 (1 - t^2)/2), x = a t, an entire function, is
    integrated by 24-point Gauss-Legendre (exact to rounding).
    """
    if a < 0.5:
        return a * np.sum(_WX * np.expm1(a * a * (1.0 - _X**2) / 2.0))
    return np.exp(a * a / 2) * np.sqrt(2 * np.pi) * erf(a / np.sqrt(2)) - 2 * a


def _j2(a):
    """int_{-a}^{a} x^2 [exp((a^2 - x^2)/2) - 1] dx (same split as _j0)."""
    if a < 0.5:
        return a**3 * np.sum(_WX * _X**2 * np.expm1(a * a * (1.0 - _X**2) / 2.0))
    return _j0(a) - 2 * a**3 / 3


def michie_velocity_moments(W, s):
    """(<u_r^2>, <u_t^2>) of the Michie-King DF at potential W and s = r/r_a.

    <u_t^2> is the sum of both tangential components, so beta = 1 - <u_t^2>/(2<u_r^2>).
    Returns (0, 0) where W <= 0 (no bound stars).
    """
    if W <= 0.0:
        return 0.0, 0.0
    A = np.sqrt(2.0 * W)

    def weight(a):
        return a * np.exp(-(s**2) * (2.0 * W - a * a) / 2.0)

    opts = dict(epsabs=0.0, epsrel=1e-12, limit=200)
    norm = quad(lambda a: weight(a) * _j0(a), 0.0, A, **opts)[0]
    m_r = quad(lambda a: weight(a) * _j2(a), 0.0, A, **opts)[0]
    m_t = quad(lambda a: weight(a) * (2.0 * W - a * a) * _j0(a), 0.0, A, **opts)[0]
    return m_r / norm, m_t / norm


def moment_splines(potential, r_t, r_a, n=300):
    """Cubic splines of <u_r^2>(r), <u_t^2>(r) on [0, r_t]; potential(r) -> W."""
    r = np.linspace(0.0, r_t, n)
    W = np.asarray(potential(r), dtype=float)
    mom = np.array(
        [michie_velocity_moments(float(w), float(x) / r_a) for w, x in zip(W, r)]
    )
    return CubicSpline(r, mom[:, 0]), CubicSpline(r, mom[:, 1])


def binned_comparison(radii, v_r, v_t, sigma2, splines, edges, min_count=200):
    """Measured and predicted <v_r^2>, <v_t^2>, beta per radial bin, with standard errors.

    The prediction is the mean of the per-star DF moments sigma^2 <u^2>(r_i) over the
    stars in the bin, so it is the expectation of the binned estimator given the
    sampled radii (no bin-centre approximation). Standard errors: sample variance of
    v^2 over sqrt(n); beta by the delta method with the v_r^2-v_t^2 covariance.
    """
    s_r, s_t = splines
    rows = []
    for lo, hi in edges:
        m = (radii >= lo) & (radii < hi)
        n = int(m.sum())
        if n < min_count:
            continue
        x, y = v_t[m] ** 2, v_r[m] ** 2
        A, B = x.mean(), y.mean()
        Ap, Bp = sigma2 * s_t(radii[m]).mean(), sigma2 * s_r(radii[m]).mean()
        cov = np.cov(x, y) / n
        dA, dB = -1.0 / (2.0 * B), A / (2.0 * B * B)
        beta_se = np.sqrt(
            dA * dA * cov[0, 0] + dB * dB * cov[1, 1] + 2 * dA * dB * cov[0, 1]
        )
        rows.append(
            dict(
                n=n,
                r=float(radii[m].mean()),
                vr2=B,
                vr2_pred=Bp,
                vr2_se=float(np.sqrt(cov[1, 1])),
                vt2=A,
                vt2_pred=Ap,
                vt2_se=float(np.sqrt(cov[0, 0])),
                beta=1.0 - A / (2.0 * B),
                beta_pred=1.0 - Ap / (2.0 * Bp),
                beta_se=float(beta_se),
            )
        )
    return rows
