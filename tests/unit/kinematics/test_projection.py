"""Projected distributions of isotropic models (``progenax.kinematics.projection``).

Oracles:
- the fractional kernels ``K_alpha`` against direct numerical integrals of the DF;
- the Plummer sphere's closed-form surface density ``a^2/(pi (a^2 + R^2)^2)`` and
  projected dispersion ``sigma_los^2 = (3 pi / 64) G M / sqrt(a^2 + R^2)``;
- the independent Jeans projection (Binney & Mamon 1982) for King models;
- normalization identities (``int L dv = Sigma``, ``int 2 pi q D(q) dq = Sigma``,
  variance of the error-convolved LOSVD ``= sigma_los^2 + e^2``);
- Engine A's own component densities and mean-square speeds;
- reverse-mode derivatives against fourth-order central finite differences.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy import integrate, special

from progenax import KingProfile, PlummerProfile, project_dispersion
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.kinematics.projection import (
    LoweredKernel,
    PolytropeKernel,
    lowered_projection,
    multimass_projection,
    plummer_projection,
)

jax.config.update("jax_enable_x64", True)

G = 0.0044985  # pc^3 / (Msun Myr^2)
M = 1.0e5  # Msun


def _gl(lo, hi, n=256):
    x, w = leggauss(n)
    return 0.5 * (hi - lo) * x + 0.5 * (hi + lo), 0.5 * (hi - lo) * w


def _los_moments(P, R, error=None, pad=0.0):
    """``(int L dv, int v^2 L dv)`` over ``v >= 0``, doubled, by Gauss-Legendre in
    ``v = vmax sin(theta)`` (absorbs the square-root edge of the LOSVD)."""
    vmax = float(jnp.sqrt(2.0 * P.psi(R)))
    th, w = _gl(0.0, 0.5 * np.pi)
    v = (vmax + pad) * np.sin(th)
    jac = (vmax + pad) * np.cos(th)
    L = np.asarray(P.los_density(jnp.asarray(v), R, error=error))[:, 0]
    return 2.0 * np.sum(w * jac * L), 2.0 * np.sum(w * jac * v**2 * L)


# ----------------------------------------------------------------- kernels
@pytest.mark.parametrize("g", [0.0, 1.0, 1.5])
@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5])
def test_lowered_kernel_matches_fractional_integral(g, alpha):
    s2, X = 2.3, 4.1

    def f(eps):  # LIMEPY DF per unit amplitude: E_gamma(g, eps/s^2)
        x = eps / s2
        return np.exp(x) * (special.gammainc(g, x) if g > 0 else 1.0)

    ref, _ = integrate.quad(
        lambda e: f(e) * (X - e) ** (alpha - 1.0),
        0.0,
        X,
        epsabs=0,
        epsrel=1e-13,
        limit=200,
    )
    ref /= special.gamma(alpha)
    got = float(LoweredKernel(jnp.asarray(g), jnp.asarray(s2))(alpha, jnp.asarray(X)))
    assert got == pytest.approx(ref, rel=1e-11)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5])
def test_polytrope_kernel_matches_fractional_integral(alpha):
    n, X = 3.5, 0.7
    ref, _ = integrate.quad(
        lambda e: e**n * (X - e) ** (alpha - 1.0), 0.0, X, epsabs=0, epsrel=1e-13
    )
    ref /= special.gamma(alpha)
    got = float(PolytropeKernel(jnp.asarray(n))(alpha, jnp.asarray(X)))
    assert got == pytest.approx(ref, rel=1e-12)


# ----------------------------------------------------------------- Plummer
@pytest.fixture(scope="module")
def plummer():
    return plummer_projection(PlummerProfile(r_h=1.0), M, G)


def test_plummer_holds_its_stars(plummer):
    assert float(plummer.total_number()[0]) == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize("R", [0.0, 0.5, 3.0, 20.0])
def test_plummer_surface_density_and_dispersion_closed_forms(plummer, R):
    a = float(plummer.r_t)
    S = float(plummer.surface_density(R)[0])
    assert S == pytest.approx(a**2 / (np.pi * (a**2 + R**2) ** 2), rel=1e-12)
    norm, m2 = _los_moments(plummer, R)
    assert norm / S == pytest.approx(1.0, rel=1e-10)
    s2 = 3.0 * np.pi / 64.0 * G * M / np.sqrt(a**2 + R**2)
    assert m2 / S == pytest.approx(s2, rel=1e-10)


@pytest.mark.parametrize("R", [0.0, 3.0])
def test_plummer_proper_motion_density_normalization_and_moment(plummer, R):
    a = float(plummer.r_t)
    S = float(plummer.surface_density(R)[0])
    vmax = float(jnp.sqrt(2.0 * plummer.psi(R)))
    th, w = _gl(0.0, 0.5 * np.pi)
    q, jac = vmax * np.sin(th), vmax * np.cos(th)
    D = np.asarray(plummer.pm_density(jnp.asarray(q), R))[:, 0]
    assert np.sum(w * jac * 2 * np.pi * q * D) / S == pytest.approx(1.0, rel=1e-10)
    # <|v_pm|^2> = 2 sigma_1d^2 (isotropy)
    s2 = 3.0 * np.pi / 64.0 * G * M / np.sqrt(a**2 + R**2)
    m2 = np.sum(w * jac * 2 * np.pi * q**3 * D) / S
    assert m2 == pytest.approx(2.0 * s2, rel=1e-10)


# -------------------------------------------------------------------- King
@pytest.mark.parametrize("W0", [3.0, 7.0, 11.0])
def test_king_los_dispersion_matches_jeans_projection(W0):
    prof = KingProfile.from_W0_rc(W0=W0, r_c=1.0)
    P = lowered_projection(prof, M, G)
    r_t = float(P.r_t)
    R = np.array([0.05, 0.5, 0.95]) * r_t
    jeans = project_dispersion(prof, None, jnp.asarray(R), M, G)
    for i, Ri in enumerate(R):
        norm, m2 = _los_moments(P, Ri)
        assert np.sqrt(m2 / norm) == pytest.approx(float(jeans.sigma_los[i]), rel=1e-8)


def test_king_error_convolution_conserves_stars_and_adds_variance():
    P = lowered_projection(KingProfile.from_W0_rc(W0=7.0, r_c=1.0), M, G)
    R, e = 1.0, 0.5
    n0, m0 = _los_moments(P, R)
    n1, m1 = _los_moments(P, R, error=e, pad=10.0 * e)
    assert n1 / n0 == pytest.approx(1.0, rel=1e-9)
    assert m1 / n1 - m0 / n0 == pytest.approx(e**2, rel=1e-8)


def test_king_proper_motion_convolution_conserves_stars():
    P = lowered_projection(KingProfile.from_W0_rc(W0=7.0, r_c=1.0), M, G)
    R, e = 1.0, 0.7
    S = float(P.surface_density(R)[0])
    vmax = float(jnp.sqrt(2.0 * P.psi(R))) + 10.0 * e
    q, w = _gl(0.0, vmax)
    D = np.asarray(P.pm_density(jnp.asarray(q), R, error=e))[:, 0]
    assert np.sum(w * 2 * np.pi * q * D) / S == pytest.approx(1.0, rel=1e-9)


# --------------------------------------------------------------- multimass
def test_multimass_components_match_engine_a():
    c = MultiComponentCluster.from_components(
        jnp.array([0.5, 0.3, 0.2]),
        jnp.array([1.2, 1.0, 0.7]),
        jnp.array([0.4, 1.0, 3.0]),
        6.0,
        1.0,
        r_c=1.0,
    )
    P = multimass_projection(c, M, G, N=1.0)
    np.testing.assert_allclose(P.total_number(), c.N_frac_j, rtol=1e-10)
    xi = jnp.array([0.1, 1.0, 3.0, 0.8 * float(c.r_t)])
    ratio = np.asarray(P.number_density(xi)) / np.asarray(
        c.solution.density_components(xi)
    )
    np.testing.assert_allclose(
        ratio, np.broadcast_to(ratio[:1], ratio.shape), rtol=1e-12
    )
    s2 = G * M / (9.0 * float(c.r_c) * float(c.mu_tot))
    psi = P.psi(xi)
    v2 = np.stack(
        [3.0 * comp.kernel(2.5, psi) / comp.kernel(1.5, psi) for comp in P.components],
        axis=-1,
    )
    ref = (
        np.asarray(c.solution.mean_square_speed_components(xi))
        * s2
        * np.asarray(c.w_j) ** 2
    )
    np.testing.assert_allclose(v2, ref, rtol=1e-13)


# ------------------------------------------------------------- derivatives
@pytest.mark.parametrize("error", [None, 0.8])
def test_reverse_mode_matches_finite_differences(error):
    v = jnp.array([0.0, 2.0, 6.0])
    R = jnp.array([0.3, 2.0, 10.0])

    def obs(th):
        P = lowered_projection(KingProfile.from_W0_rc(W0=th[0], r_c=th[1]), M, G)
        S = P.surface_density(R)[:, 0]
        L = P.los_density(v, R, error=error)[:, 0]
        D = P.pm_density(v, R, error=error)[:, 0]
        return jnp.log(jnp.concatenate([S, L / S, D / S]))

    th = jnp.array([7.0, 1.0])
    J = jax.jacrev(obs)(th)
    h = 1e-3
    cols = []
    for i in range(2):
        e = jnp.zeros(2).at[i].set(h)
        d1 = (obs(th + e) - obs(th - e)) / (2 * h)
        d2 = (obs(th + 2 * e) - obs(th - 2 * e)) / (4 * h)
        cols.append((4 * d1 - d2) / 3)
    F = jnp.stack(cols, axis=-1)
    np.testing.assert_allclose(J, F, rtol=1e-7)


# -------------------------------------------------------------- front door
def test_sky_projection_dispatches_to_family():
    from progenax import LIMEPYProfile, sky_projection

    king = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
    R = jnp.array([0.2, 2.0])
    np.testing.assert_array_equal(
        sky_projection(king, M, G).surface_density(R),
        lowered_projection(king, M, G).surface_density(R),
    )
    plum = PlummerProfile(r_h=1.0)
    np.testing.assert_array_equal(
        sky_projection(plum, M, G).surface_density(R),
        plummer_projection(plum, M, G).surface_density(R),
    )
    with pytest.raises(NotImplementedError, match="anisotropic"):
        sky_projection(LIMEPYProfile.from_W0_rc(W0=5.0, g=1.0, r_c=1.0, r_a=3.0), M, G)
