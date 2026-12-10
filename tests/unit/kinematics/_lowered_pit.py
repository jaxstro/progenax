"""Independent (SciPy) probability integral transforms for lowered-DF velocity draws.

Speed law in u = v/s at potential W and p = r/r_a (p = 0 isotropic):
    u^2 E(W - u^2/2) T(p^2 u^2/2),   T(b) = 2 int_0^1 exp(-b(1-c^2)) dc = 2 F(sqrt b)/sqrt b,
E = e^y - 1 (King/Michie, g=None) or the lowered exponential e^y P(g, y);
the angle cos(theta)|u has weight exp(-(p^2 u^2/2)(1 - c^2)) on [-1, 1].
A correct sampler maps its draws to uniform PIT values.
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import dawsn, gammainc


def _E(g, y):
    y = max(y, 0.0)
    if g is None:
        return np.expm1(y)
    return np.exp(y) * (gammainc(g, y) if g > 0 else 1.0)


def _T(b):
    if b < 1e-12:
        return 2.0
    r = np.sqrt(b)
    return 2.0 * dawsn(r) / r


def speed_pit(u, W, g, p):
    """F(u) of the speed law above, by adaptive quadrature (rel. 1e-12)."""
    def f(t):
        return t * t * _E(g, W - t * t / 2.0) * _T(p * p * t * t / 2.0)

    top = np.sqrt(2.0 * W)
    num = quad(f, 0.0, min(u, top), epsabs=0.0, epsrel=1e-12, limit=200)[0]
    den = quad(f, 0.0, top, epsabs=0.0, epsrel=1e-12, limit=200)[0]
    return num / den


def angle_pit(c, u, p):
    """F(cos theta | u) for the weight exp(-(p^2 u^2/2)(1 - c^2)) on [-1, 1]."""
    beta = p * p * u * u / 2.0

    def f(t):
        return np.exp(-beta * (1.0 - t * t))

    num = quad(f, -1.0, c, epsabs=0.0, epsrel=1e-12)[0]
    den = quad(f, -1.0, 1.0, epsabs=0.0, epsrel=1e-12)[0]
    return num / den


def velocity_pits(pos, vel, W, s, r_a, g):
    """PIT values (speed, angle) for velocities in physical units with scale s."""
    pos = np.asarray(pos)
    vel = np.asarray(vel)
    r = np.linalg.norm(pos, axis=1)
    speed = np.linalg.norm(vel, axis=1)
    u = speed / s
    p = r / r_a if np.isfinite(r_a) else np.zeros_like(r)
    cos_t = np.sum(pos * vel, axis=1) / (r * speed)
    sp = np.array([speed_pit(ui, wi, g, pi) for ui, wi, pi in zip(u, W, p)])
    an = np.array([angle_pit(ci, ui, pi) for ci, ui, pi in zip(cos_t, u, p)])
    return sp, an
