"""EFF mass CDF and potential against their closed forms.

The EFF enclosed mass ``int_0^x u^2 (1+u^2)^(-gamma/2) du`` has elementary closed forms
at integer slopes, and so does the outer-shell term ``int u (1+u^2)^(-gamma/2) du``:
these are the oracles for the error-controlled solve in ``EFFProfile`` (rtol 1e-10).
History: the CDF was once a first-order Riemann sum (audit M5, 6e-3 in total mass),
then a 1000-node trapezoid table, linearly interpolated (1e-3 in the core).
Measured 2026-12-10: CDF and potential 3e-10, d CDF / d gamma 2e-10.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

import progenax  # noqa: F401  (enables float64)
from progenax.profiles.eff import EFFProfile


def _mass(x, g):
    return {
        2.0: x - jnp.arctan(x),
        3.0: jnp.arcsinh(x) - x / jnp.sqrt(1.0 + x * x),
        4.0: 0.5 * (jnp.arctan(x) - x / (1.0 + x * x)),
        5.0: x**3 / (3.0 * (1.0 + x * x) ** 1.5),
    }[g]


def _shell(x, g):
    if g == 2.0:
        return 0.5 * jnp.log1p(x * x)
    return (1.0 - (1.0 + x * x) ** (1.0 - g / 2.0)) / (g - 2.0)


R = jnp.array([1e-3, 0.1, 0.5, 1.0, 3.0, 10.0, 29.9, 30.0, 45.0])


@pytest.mark.parametrize("gamma", [2.0, 3.0, 4.0, 5.0])
def test_eff_cdf_matches_closed_form(gamma):
    p = EFFProfile(a=1.0, gamma=gamma, r_t=30.0)
    ref = jnp.where(
        R < 30.0, _mass(jnp.minimum(R, 30.0), gamma) / _mass(30.0, gamma), 1.0
    )
    assert float(jnp.max(jnp.abs(p.cdf(R) / ref - 1.0))) < 2e-9


@pytest.mark.parametrize("gamma", [2.0, 3.0, 4.0, 5.0])
def test_eff_potential_matches_closed_form(gamma):
    """Phi = -G M/(I(X) a) [I(x)/x + J(X) - J(x)] inside, -G M/r outside (a = 1)."""
    p = EFFProfile(a=1.0, gamma=gamma, r_t=30.0)
    X = 30.0
    inside = -(_mass(R, gamma) / R + _shell(X, gamma) - _shell(R, gamma)) / _mass(
        X, gamma
    )
    ref = jnp.where(R < X, inside, -1.0 / R)
    assert float(jnp.max(jnp.abs(p.potential(R, 1.0, 1.0) / ref - 1.0))) < 2e-9
    centre = -_shell(X, gamma) / _mass(X, gamma)
    assert float(p.potential(0.0, 1.0, 1.0)) == pytest.approx(float(centre), rel=2e-9)


def test_eff_gauss_law():
    """-r^2 dPhi/dr / (G M) is the enclosed-mass fraction (Gauss), by autodiff."""
    p = EFFProfile(a=1.0, gamma=3.0, r_t=30.0)
    r = jnp.array([0.1, 1.0, 5.0, 20.0])
    dphi = jax.vmap(jax.grad(lambda rr: p.potential(rr, 1.0, 1.0)))(r)
    assert jnp.allclose(r**2 * dphi, p.cdf(r), rtol=2e-9, atol=0.0)


@pytest.mark.parametrize("gamma", [2.5, 3.0, 4.0])
def test_eff_cdf_gamma_derivative(gamma):
    """d CDF(3 a) / d gamma against nested quadrature of d rho / d gamma."""

    def integral(upper, k):
        return integrate.quad(
            lambda u: (
                u * u * (1 + u * u) ** (-gamma / 2) * (-0.5 * np.log1p(u * u)) ** k
            ),
            0.0,
            upper,
            epsabs=0.0,
            epsrel=1e-13,
            limit=200,
        )[0]

    i0, i0X, i1, i1X = (
        integral(3.0, 0),
        integral(30.0, 0),
        integral(3.0, 1),
        integral(30.0, 1),
    )
    ref = i1 / i0X - i0 * i1X / i0X**2
    d = jax.grad(lambda g: EFFProfile(a=1.0, gamma=g, r_t=30.0).cdf(3.0))(gamma)
    assert float(d) == pytest.approx(ref, rel=2e-9)


def test_eff_sampled_radii_invert_the_cdf():
    p = EFFProfile(a=1.0, gamma=3.0, r_t=30.0)
    key = jax.random.PRNGKey(0)
    r = p._sample_radii(key, 2000)
    u = jax.random.uniform(key, shape=(2000,))
    assert bool(jnp.all(jnp.isfinite(r)))
    assert float(jnp.max(jnp.abs(p.cdf(r) - u))) < 1e-14
