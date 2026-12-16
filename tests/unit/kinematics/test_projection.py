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

from functools import partial

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy import integrate, special

import progenax.kinematics.projection as pj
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


# Derivatives of the projected densities (W0, r_c and M; Sigma, LOS and PM densities
# with the error convolution) are audited against finite differences by the
# gradient-audit registry: tests/validation/grad_audit/registry.py :: sky_projection.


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


# ------------------------------------------------ forward-mode convolved density
def _king_projection(theta):
    W0, r_c, lnM = theta
    return lowered_projection(
        KingProfile.from_W0_rc(
            W0=W0, r_c=r_c, adjoint=__import__("diffrax").ForwardMode()
        ),
        jnp.exp(lnM),
        G,
        N=1.0,
    )


@pytest.mark.slow  # ~3 min per kind, mostly compilation of both modes
@pytest.mark.parametrize("kind", ["los", "pm"])
def test_convolved_density_forward_and_reverse_derivatives_agree(kind):
    """The error-convolved densities have one derivative rule for both modes: the
    inner integral's gradient is integrated adaptively and applied linearly, and
    reverse mode is its transpose. So jacfwd and jacrev give the same Jacobian,
    to rounding, in the model parameters, the velocity, the radius and the error.
    (Agreement with finite differences: grad_audit registry, sky_projection.)"""
    theta = jnp.array([6.0, 1.0, jnp.log(M)])
    v = jnp.array([0.3, 7.0])
    R = jnp.array([0.2, 6.0])

    def density(th, vv, RR, ee, adjoint=None):
        # the King Poisson solve: forward-mode adjoint under jacfwd, its default
        # (reverse) adjoint under jacrev
        king = KingProfile.from_W0_rc(
            W0=th[0], r_c=th[1], **({} if adjoint is None else dict(adjoint=adjoint))
        )
        P = lowered_projection(king, jnp.exp(th[2]), G, N=1.0)
        f = P.los_density if kind == "los" else P.pm_density
        return f(vv, RR, error=ee)[:, 0]

    args = (theta, v, R, 1.0)
    val = np.asarray(density(*args))
    forward = partial(density, adjoint=diffrax.ForwardMode())
    for argnum in range(4):
        fwd = np.asarray(jax.jacfwd(forward, argnums=argnum)(*args))
        rev = np.asarray(jax.jacrev(density, argnums=argnum)(*args))
        scale = val[:, None] if fwd.ndim == 2 else val
        assert np.all(np.isfinite(fwd)), argnum
        assert np.max(np.abs(fwd - rev) / scale) < 1e-12, argnum


def test_derivatives_vanish_beyond_the_tidal_radius():
    """Outside the tidal radius every projected density is zero for all nearby
    parameters, so its derivative is exactly 0, not nan; inside, it is finite.
    (A fit whose trial r_t moved inside an observed annulus used to get nan.)"""
    theta = jnp.array([6.0, 1.0, jnp.log(M)])
    r_t = float(_king_projection(theta).r_t)
    R = jnp.array([0.5 * r_t, 0.999 * r_t, 1.001 * r_t, 1.5 * r_t])

    def dens(th):
        P = _king_projection(th)
        return jnp.stack(
            [
                P.surface_density(R)[:, 0],
                P.los_density(0.3, R, error=1.0)[:, 0],
                P.los_density(0.3, R)[:, 0],
            ]
        )

    J = np.asarray(jax.jacfwd(dens)(theta))
    assert np.all(np.isfinite(J))
    assert np.all(J[:, 2:] == 0.0)
    # inside: nonzero (the error-free LOSVD at 0.999 r_t ends below v = 0.3)
    assert np.all(np.abs(J[:, 0]).max(axis=-1) > 0.0)
    assert np.all(np.abs(J[:2, 1]).max(axis=-1) > 0.0)

    def total(th):  # reverse mode needs the default (reverse-capable) King adjoint
        P = lowered_projection(
            KingProfile.from_W0_rc(W0=th[0], r_c=th[1]), jnp.exp(th[2]), G, N=1.0
        )
        return P.surface_density(R)[:, 0].sum()

    g = np.asarray(jax.grad(total)(theta))
    assert np.all(np.isfinite(g))


# ------------------------------------------------------ quadrature capacity margin
_KMS = 1.0227121650537077  # pc/Myr per km/s


def _sweep_projection(family):
    if family == "plummer":
        P = plummer_projection(PlummerProfile(r_h=1.0), M, G)
        return P, jnp.array([0.01, 0.3, 1.0, 3.0, 10.0, 30.0])
    W0 = float(family[4:])
    P = lowered_projection(KingProfile.from_W0_rc(W0=W0, r_c=1.0), M, G, N=1.0)
    return P, float(P.r_t) * jnp.array([0.001, 0.05, 0.3, 0.7, 0.95, 0.999])


@pytest.mark.slow
@pytest.mark.parametrize("family", ["king3", "king7", "king11", "plummer"])
def test_region_capacity_has_a_factor_two_margin(family, monkeypatch):
    """Every adaptive integral reserves room for a fixed number of subintervals
    (``_MAX_REGIONS`` along the line of sight, ``_MAX_REGIONS_V`` for the inner
    velocity convolution); the replayed derivative evaluates all of them, so the
    room sets its cost. Overflow is not silent (non-convergence raises). With
    half of each room, every density must still converge across the sweep:
    surface density, error-free and error-convolved line-of-sight and
    proper-motion densities, from the centre to just inside r_t, at speeds from
    0 to past the local escape speed, with errors from 0.01 to 5 km/s
    (M = 1e5 Msun, r_c = 1 pc: central dispersions 2-6 km/s)."""
    monkeypatch.setattr(pj, "_MAX_REGIONS", pj._MAX_REGIONS // 2)
    monkeypatch.setattr(pj, "_MAX_REGIONS_V", pj._MAX_REGIONS_V // 2)
    P, R = _sweep_projection(family)
    vmax = jnp.sqrt(2.0 * P.psi(R))
    frac = jnp.array([0.0, 0.3, 0.7, 0.95, 1.0])
    for e_kms in (0.01, 0.1, 1.0, 5.0):
        e = e_kms * _KMS
        v = jnp.concatenate([vmax[:, None] * frac, vmax[:, None] + 5.0 * e], axis=1)
        RR = jnp.broadcast_to(R[:, None], v.shape)
        for density in (P.los_density, P.pm_density):
            out = np.asarray(density(v.ravel(), RR.ravel(), error=e))
            assert np.all(np.isfinite(out)) and np.all(out >= 0.0)
    v0 = vmax[:, None] * frac[:-1]
    assert np.all(np.isfinite(np.asarray(P.los_density(v0.ravel(), jnp.repeat(R, 4)))))
    assert np.all(np.isfinite(np.asarray(P.surface_density(R))))


@pytest.mark.parametrize("kind", ["los", "pm"])
def test_convolution_resolves_an_error_much_smaller_than_the_escape_speed(kind):
    """The inner convolution at e = 0.01 km/s, v_esc ~ 3-6 km/s, against SciPy's
    adaptive integral in the true speed with the error peak marked. In the
    previous variable (q = vmax y) the peak fell between the first rule's nodes
    and the integral returned 0 as converged (2026-12-16)."""
    P = lowered_projection(KingProfile.from_W0_rc(W0=3.0, r_c=1.0), M, G, N=1.0)
    k = 2 if kind == "los" else 1
    e = 0.01 * _KMS
    for psi in (0.2 * P.psi0, 0.53 * P.psi0, P.psi0):
        vmax = float(jnp.sqrt(2.0 * psi))
        for v in (0.3 * vmax, 0.7 * vmax):
            got = float(
                pj._convolution(k, kind, pj._EPSREL, P.components, psi, v, e)[0]
            )

            def F(q):
                return float(pj._component_sum(P.components, k, psi - 0.5 * q**2)[0])

            if kind == "los":
                Kn = lambda q: (
                    (  # noqa: E731
                        np.exp(-0.5 * ((v - q) / e) ** 2)
                        + np.exp(-0.5 * ((v + q) / e) ** 2)
                    )
                    / (np.sqrt(2.0 * np.pi) * e)
                )
            else:
                Kn = lambda q: (  # noqa: E731
                    q
                    / e**2
                    * np.exp(-0.5 * ((v - q) / e) ** 2)
                    * special.i0e(v * q / e**2)
                )
            ref, _ = integrate.quad(
                lambda q: Kn(q) * F(q),
                0.0,
                vmax,
                points=[v - 10 * e, v, v + 10 * e],
                epsrel=1e-12,
                epsabs=0.0,
                limit=500,
            )
            assert abs(got / ref - 1.0) < 1e-11
