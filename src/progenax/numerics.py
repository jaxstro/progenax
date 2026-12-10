"""Power-law integral helpers and constructor input checks.

The cumulative trapezoid and inverse-CDF draw that progenax uses come from
jaxstro directly: ``jaxstro.quad.cumulative_trapezoid`` (dx-outside ordering:
pairwise average, cumsum, one scalar dx multiply, leading zero) and
``jaxstro.numerics.sampling.inverse_cdf_draw`` (exact inversion of the tabulated
piecewise-linear density; NaN when the table admits no draw).
``tests/unit/test_numerics.py`` pins both.

The former dx-inside sites (``profiles/density_poisson.py``, ``profiles/api.py``,
``kinematics/eff_df.py``) multiplied dx inside the cumsum; against the dx-outside
form they agree only to ~1 ulp (measured: 124/257 elements differ, max rel. diff
8.9e-16), within their existing test budgets.
"""

import math

import jax.numpy as jnp
import numpy as np

__all__ = [
    "chebyshev_coefficients",
    "chebyshev_evaluate",
    "chebyshev_lobatto",
    "ln_mass_expectation",
    "power_integral_stable",
    "power_ppf_stable",
    "require_positive",
]

# Switch to the Taylor branch of phi/psi below this |argument|. At 1e-6 the
# 3-term Taylor truncation error (~x^3/24 for phi, ~y^3/4 for psi) is < 1e-18,
# below float64 eps, so value AND gradient are seamless across the switch.
_TAYLOR_THRESHOLD = 1e-6


def _phi(x):
    """expm1(x)/x, smooth (value 1, slope 1/2) through x=0.

    Double-where with a finite substitute in the masked branch so the VJP is
    finite at exactly x=0 (a bare where would backprop 0*NaN from d(1/x)).
    """
    small = jnp.abs(x) < _TAYLOR_THRESHOLD
    x_safe = jnp.where(small, 1.0, x)
    taylor = 1.0 + x / 2.0 + x * x / 6.0
    return jnp.where(small, taylor, jnp.expm1(x_safe) / x_safe)


def _psi(y):
    """log1p(y)/y, smooth (value 1, slope -1/2) through y=0. Same double-where
    pattern as _phi."""
    small = jnp.abs(y) < _TAYLOR_THRESHOLD
    y_safe = jnp.where(small, 1.0, y)
    taylor = 1.0 - y / 2.0 + y * y / 3.0
    return jnp.where(small, taylor, jnp.log1p(y_safe) / y_safe)


def power_integral_stable(lo, hi, e):
    """(hi**e - lo**e)/e with the CORRECT autodiff gradient through e=0.

    The power-law segment integral int_lo^hi m**(e-1) dm has a removable
    singularity at e=0 (value log(hi/lo)). The historical exp_safe double-where
    guarded the NaN but selected an e-INDEPENDENT log branch at exactly e=0,
    silently zeroing d/de (audit S4: AD=0 vs FD=-4.92e0-scale). This form,

        (hi**e - lo**e)/e = lo**e * D * phi(e*D),  D = log(hi) - log(lo),
        phi(x) = expm1(x)/x,

    is one smooth expression in e, so jax.grad is FD-exact everywhere,
    including exactly e=0 (its e=0 slope D*(log hi + log lo)/2 is the true
    derivative). Requires lo > 0, hi > 0.
    """
    delta = jnp.log(hi) - jnp.log(lo)
    return lo**e * delta * _phi(e * delta)


def power_ppf_stable(lo, t, e):
    """(lo**e + t*e)**(1/e) with the CORRECT autodiff gradient through e=0.

    The inverse of ``power_integral_stable``: solving (m**e - lo**e)/e = t for
    m. Computed as

        m = exp(log(lo) + s * psi(e*s)),  s = t * lo**(-e),  psi(y) = log1p(y)/y,

    one smooth expression in e whose e=0 limit lo*exp(t) is the alpha=1
    log-segment inverse. Requires lo > 0 and lo**e + t*e > 0 (i.e. t a valid
    partial integral for the segment).
    """
    s = t * lo ** (-e)
    return jnp.exp(jnp.log(lo) + s * _psi(e * s))


def require_positive(value, name: str) -> None:
    """Raise ``ValueError`` if a CONCRETE ``value`` is a finite, non-positive number.

    Eager input validation for constructors (audit S7): a *finite* negative/zero
    scale silently produces garbage (a negative Plummer scale radius flips
    positions; W0<=0 gives a degenerate King r_t). Non-finite (NaN/inf) input is
    deliberately NOT caught here — it propagates loudly (NaN outputs) and is
    handled by downstream realizability gates (e.g. Engine-B's non-finite-DF
    check); intercepting it here would mask those more specific messages.
    Skipped under tracing — ``float()`` raises on a tracer, so jit/grad see no
    host-side control flow.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return  # traced: cannot check at trace time
    if math.isfinite(v) and v <= 0.0:
        raise ValueError(f"{name} must be > 0 (got {v:g}).")


# provenance: numerical method; Gauss-Legendre nodes per ln m panel. Between the panel
# edges (uniform in ln m plus every break mass of the integrand) the integrand is
# smooth, so the rule converges exponentially; tests/unit/imf/test_mean_mass_exact.py
# measures the change under doubling of nodes and panels.
_LN_M_X, _LN_M_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(16))


def ln_mass_expectation(density, g, m_min, m_max, breaks=(), n_panels=16):
    """∫_{m_min}^{m_max} g(m) density(m) dm by Gauss-Legendre in ln m on panels.

    ``density`` and ``g`` map an array of masses to values of the same shape. The
    panel edges are ``n_panels`` uniform steps in ln m plus the logarithms of
    ``breaks`` (masses where the integrand has a kink or jump), clipped to the
    range; a break outside the range becomes a zero-width panel.
    """
    lo, hi = jnp.log(m_min), jnp.log(m_max)
    edges = lo + (hi - lo) * jnp.arange(n_panels + 1) / n_panels
    if len(breaks):
        edges = jnp.concatenate(
            [edges, jnp.clip(jnp.log(jnp.asarray(breaks, dtype=edges.dtype)), lo, hi)]
        )
    edges = jnp.sort(edges)
    a, b = edges[:-1, None], edges[1:, None]
    m = jnp.exp(a + 0.5 * (b - a) * (_LN_M_X[None] + 1.0))
    return jnp.sum(0.5 * (b - a) * _LN_M_W[None] * density(m) * m * g(m))


# =============================================================================
# Chebyshev interpolation on Chebyshev-Lobatto points
# =============================================================================


def chebyshev_lobatto(n: int) -> np.ndarray:
    """The ``n`` Chebyshev-Lobatto points ``cos(pi k/(n-1))`` on ``[-1, 1]``, from 1 down
    to -1. The odd-indexed points of the ``2n - 1`` set are the ``n`` set (nested)."""
    if n < 2:
        raise ValueError("chebyshev_lobatto needs n >= 2")
    return np.cos(np.pi * np.arange(n) / (n - 1))


def _chebyshev_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    C = np.cos(np.pi * np.outer(k, k) / (n - 1)) * (2.0 / (n - 1))
    C[:, 0] *= 0.5
    C[:, -1] *= 0.5
    C[0, :] *= 0.5
    C[-1, :] *= 0.5
    return C


def chebyshev_coefficients(values):
    """Coefficients ``c_k`` of the interpolant ``sum_k c_k T_k(x)`` through values at
    :func:`chebyshev_lobatto` points (trailing axis), by the discrete cosine transform."""
    values = jnp.asarray(values)
    C = jnp.asarray(_chebyshev_matrix(values.shape[-1]), dtype=values.dtype)
    return values @ C.T


def chebyshev_evaluate(coeffs, x):
    """``sum_k c_k T_k(x)`` by Clenshaw's recurrence (polynomial arithmetic only, so
    exact derivatives everywhere on ``[-1, 1]``, endpoints included).

    ``coeffs`` has the degree on its trailing axis; leading axes broadcast with ``x``.
    """
    coeffs = jnp.asarray(coeffs)
    x = jnp.asarray(x)
    b1 = jnp.zeros(jnp.broadcast_shapes(coeffs.shape[:-1], x.shape), coeffs.dtype)
    b2 = b1
    for k in range(coeffs.shape[-1] - 1, 0, -1):
        b1, b2 = 2.0 * x * b1 - b2 + coeffs[..., k], b1
    return x * b1 - b2 + coeffs[..., 0]
