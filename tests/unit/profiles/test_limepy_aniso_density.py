"""Anisotropic LIMEPY density and its second moment against a 30-digit integral.

The speed integrand carries E_gamma(g, W(1 - t^2)) ~ (1 - t)^g at the escape speed,
an algebraic endpoint singularity for non-integer g. The former 128-node
Gauss-Legendre rule reached only 4e-6 at g = 0.1 and 3.5e-7 at g = 0.5; the
tanh-sinh rule reaches rounding (<= 4e-15 measured 2026-12-10).
"""

import jax.numpy as jnp
import mpmath
import pytest

from progenax.profiles.limepy import _aniso_density_scalar
from progenax.profiles.limepy_multimass import _aniso_density_moments


def _reference(W, p, g, power):
    mpmath.mp.dps = 30
    W, p, g = mpmath.mpf(W), mpmath.mpf(p), mpmath.mpf(g)

    def E(x):
        if x <= 0:
            return mpmath.mpf(0)
        if g == 0:
            return mpmath.exp(x)
        return mpmath.exp(x) * mpmath.gammainc(g, 0, x, regularized=True)

    def T(b):
        return 2 * mpmath.quad(lambda c: mpmath.exp(-b * (1 - c * c)), [0, 1])

    return mpmath.quad(
        lambda u: u**power * E(W - u**2 / 2) * T(p**2 * u**2 / 2),
        [0, mpmath.sqrt(W), mpmath.sqrt(2 * W)],
    )


@pytest.mark.parametrize("g", [0.0, 0.1, 0.5, 1.5, 3.4])
@pytest.mark.parametrize("W, p", [(1e-4, 0.3), (1.0, 3.0), (14.0, 20.0)])
def test_aniso_density_and_second_moment_to_rounding(g, W, p):
    rho = float(_aniso_density_scalar(jnp.asarray(W), jnp.asarray(p), jnp.asarray(g)))
    m0, m2 = _aniso_density_moments(jnp.asarray(W), jnp.asarray(p), jnp.asarray(g))
    ref0 = float(_reference(W, p, g, 2))
    ref2 = float(_reference(W, p, g, 4))
    assert abs(rho / ref0 - 1) < 2e-14
    assert abs(float(m0) / ref0 - 1) < 2e-14
    assert abs(float(m2) / ref2 - 1) < 2e-14
