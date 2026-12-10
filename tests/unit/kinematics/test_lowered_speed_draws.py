"""Exact (isotropic) and certified (anisotropic) speed draws of the lowered DFs.

Speed density in x = v/v_esc at potential W: x^2 E_gamma(g, W(1-x^2)), times
T(p^2 W x^2) with p = r/r_a when anisotropic. References: 30-40 digit mpmath
integrals (the escape tail in s = 1 - t^2, which resolves the (1-t)^g end).
"""

import jax
import jax.numpy as jnp
import mpmath
import numpy as np
import pytest

from progenax.kinematics._speed_kernels import (
    _X_SPLIT,
    _aniso_piece,
    _aniso_speed_cdf,
    _iso_speed_cdf,
    sample_anisotropic_unit_speed,
    sample_isotropic_unit_speed,
)


def _ref_cdf(x, W, g, p):
    mpmath.mp.dps = 30
    W, g, p, x = (mpmath.mpf(v) for v in (W, g, p, x))

    def T(b):
        return 2 * mpmath.quad(lambda c: mpmath.exp(-b * (1 - c * c)), [0, 1])

    def head(t):
        return (t * t * (1 - t * t) ** g * mpmath.hyp1f1(1, g + 1, W * (1 - t * t))
                * T(p * p * W * t * t))

    def tail(s):
        return (s**g * mpmath.sqrt(1 - s) * mpmath.hyp1f1(1, g + 1, W * s)
                * T(p * p * W * (1 - s)) / 2)

    h = mpmath.quad(head, [0, x])
    t = mpmath.quad(tail, [0, (1 - x) * (1 + x)])
    return float(h / (h + t))


@pytest.mark.parametrize("g", [0.0, 0.5, 1.0, 2.2])
@pytest.mark.parametrize("W", [1e-6, 3.0, 20.0])
def test_isotropic_cdf_to_rounding(g, W):
    for x in (1e-4, 0.3, 0.7, 0.72, 0.95, 0.9999):
        ref = _ref_cdf(x, W, g, 0.0)
        assert abs(float(_iso_speed_cdf(x, W, g)) / ref - 1.0) < 2e-14


@pytest.mark.parametrize("g", [0.0, 1.0, 2.2])
@pytest.mark.parametrize("W, p", [(1e-4, 15.0), (3.0, 2.0), (20.0, 0.3)])
def test_anisotropic_cdf_to_rounding(g, W, p):
    norm = _aniso_piece(_X_SPLIT, True, W, g, p) + _aniso_piece(_X_SPLIT, False, W, g, p)
    for x in (1e-4, 0.3, 0.7, 0.72, 0.95, 0.9999):
        ref = _ref_cdf(x, W, g, p)
        assert abs(float(_aniso_speed_cdf(x, (W, g, p, norm))) / ref - 1.0) < 1e-14


U = jnp.asarray(np.concatenate([[1e-12, 1e-6], np.linspace(1e-3, 1 - 1e-3, 99), [1 - 1e-9]]))


@pytest.mark.parametrize("g", [0.0, 1.0, 2.2])
@pytest.mark.parametrize("W", [0.0, 1e-6, 3.0, 30.0])
def test_isotropic_draw_inverts_the_cdf(g, W):
    u_speed = jax.vmap(sample_isotropic_unit_speed, (0, None, None))(U, W, g)
    assert not bool(jnp.any(jnp.isnan(u_speed)))
    if W == 0.0:
        assert bool(jnp.all(u_speed == 0.0))
        return
    x = u_speed / jnp.sqrt(2.0 * W)
    F = jax.vmap(_iso_speed_cdf, (0, None, None))(x, W, g)
    assert float(jnp.max(jnp.abs(F - U))) < 1e-14


@pytest.mark.parametrize("g", [None, 0.0, 2.2])
@pytest.mark.parametrize("W, p", [(1e-6, 3.0), (3.0, 0.05), (14.0, 15.0)])
def test_anisotropic_draw_inverts_the_cdf(g, W, p):
    u_speed = jax.vmap(sample_anisotropic_unit_speed, (0, None, None, None))(U, W, g, p)
    assert not bool(jnp.any(jnp.isnan(u_speed)))
    x = u_speed / jnp.sqrt(2.0 * W)
    norm = _aniso_piece(_X_SPLIT, True, W, g, p) + _aniso_piece(_X_SPLIT, False, W, g, p)
    F = jax.vmap(lambda xx: _aniso_speed_cdf(xx, (W, g, p, norm)))(x)
    assert float(jnp.max(jnp.abs(F - U))) < 1e-14


def _fd_check(f, args, i, h):
    up = list(args)
    dn = list(args)
    up[i] = up[i] + h
    dn[i] = dn[i] - h
    return (f(*up) - f(*dn)) / (2.0 * h)


@pytest.mark.parametrize("u", [1e-3, 0.3, 0.8, 0.999])
def test_draw_gradients_match_finite_differences(u):
    u = jnp.asarray(u)
    iso = lambda W, g: sample_isotropic_unit_speed(u, W, g)  # noqa: E731
    aniso = lambda W, g, p: sample_anisotropic_unit_speed(u, W, g, p)  # noqa: E731
    for i, h in ((0, 5e-5), (1, 1e-5)):
        ad = jax.grad(iso, i)(7.0, 0.7)
        assert abs(float(ad / _fd_check(iso, (7.0, 0.7), i, h)) - 1.0) < 1e-7
    for i, h in ((0, 5e-5), (1, 1e-5), (2, 5e-5)):
        ad = jax.grad(aniso, i)(5.0, 1.3, 4.0)
        assert abs(float(ad / _fd_check(aniso, (5.0, 1.3, 4.0), i, h)) - 1.0) < 1e-6
