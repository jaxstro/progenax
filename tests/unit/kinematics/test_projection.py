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
import equinox as eqx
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
from progenax.profiles.limepy import LIMEPYProfile, integer_order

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
    velocity convolution); the integral and its replayed derivative evaluate only
    the accepted ones. Overflow is not silent (non-convergence raises). With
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


# ------------------------------------- closed-form LOS convolution (integer g)
def _lowered_E(p, x):
    """``E_p(x) = e^x - sum_{k<p} x^k/k!`` without cancellation: the series
    ``x^p/p! 1F1(1; p + 1; x)`` below ``x = p``, the difference above."""
    x = np.asarray(x, dtype=float)
    k = np.arange(p)
    direct = np.exp(x) - np.sum(x[..., None] ** k / special.factorial(k), axis=-1)
    series = (
        x**p / special.factorial(p) * special.hyp1f1(1.0, p + 1.0, np.minimum(x, p))
    )
    return np.where(x < p, series, direct)


def _scipy_los_convolution(p, P, v, e, s2):
    """``int_{-w}^{w} N(u; v, e) E_p(x(u)) du`` by SciPy's adaptive rule in the
    distance ``d = w - |u|`` below the escape speed (both signs of ``u``
    together), with ``x`` from ``d`` and the error peak marked."""
    w = np.sqrt(2.0 * P)

    def f(d):
        E = _lowered_E(p, d * (2.0 * w - d) / (2.0 * s2))
        u = w - d
        gauss = np.exp(-0.5 * ((u - v) / e) ** 2) + np.exp(-0.5 * ((u + v) / e) ** 2)
        return gauss / (np.sqrt(2.0 * np.pi) * e) * E

    centre = w - min(abs(v), w)
    marks = centre + e * np.array([-12.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 12.0])
    marks = np.unique(marks[(marks > 0.0) & (marks < w)])
    return integrate.quad(
        f,
        0.0,
        w,
        points=marks if marks.size else None,
        epsabs=0.0,
        epsrel=1e-13,
        limit=400,
    )[0]


@pytest.mark.parametrize("g", [0, 1, 2])
def test_closed_form_los_convolution_matches_scipy(g):
    """The closed form of the error-convolved line-of-sight density (Woolley,
    King, Wilson) against an independent adaptive integral, from the outskirts
    (Psi = 1e-12 s^2) to deep in the core (40 s^2), on both sides of the energy
    x1 = g + 1 that divides the speed range, for errors from 0.003 to 300 times
    the velocity scale, at velocities from 0 to 3 times the escape speed.
    The tolerances are the reference's: measured 2026-12-16, the largest
    difference is 1.1e-13 (Psi = 40 s^2, e = 0.003 s, v = 0), where the closed
    form is within 1.2e-15 of a 90-digit integral and SciPy's, whose integrand
    takes the star's speed as a difference from the escape speed, within
    1.1e-13."""
    p = g + 1
    s2 = 1.7
    s = np.sqrt(s2)
    x_max = np.array(
        [
            1e-12,
            1e-6,
            1e-3,
            0.3,
            p * (1 - 1e-9),
            p * (1 + 1e-9),
            1.5 * p,
            7.0,
            11.0,
            40.0,
        ]
    )
    e_s = np.array([0.003, 0.1, 1.0, 5.0, 300.0])
    frac = np.array([0.0, 0.3, 0.7, 0.95, 1.0, 1.3, 3.0, -1.0])  # -1: w + 5 e
    X, E, F = np.meshgrid(x_max, e_s, frac, indexing="ij")
    P, e = X * s2, E * s
    w = np.sqrt(2.0 * P)
    v = np.where(F < 0.0, w + 5.0 * e, F * w)
    got = np.asarray(
        jax.jit(
            jax.vmap(
                lambda Pi, vi, ei: pj._lowered_los_convolution(g, 1.0, s2, Pi, vi, ei)
            )
        )(jnp.asarray(P.ravel()), jnp.asarray(v.ravel()), jnp.asarray(e.ravel()))
    ).reshape(P.shape) / (2.0 * np.pi * s2)
    ref = np.vectorize(lambda Pi, vi, ei: _scipy_los_convolution(p, Pi, vi, ei, s2))(
        P, v, e
    )
    peak = _lowered_E(p, X)
    assert np.all(np.isfinite(got)) and np.all(got >= 0.0)
    assert np.max(np.abs(got - ref) / peak) < 1e-12
    big = ref > 1e-6 * peak
    assert np.max(np.abs(got / ref - 1.0)[big]) < 1e-12


def test_closed_form_los_convolution_matches_the_adaptive_integral():
    """King W0 = 7: the closed form and the adaptive inner integral
    (``_convolution``) are the same quantity, and so are their derivatives in the
    potential, the velocity and the error. The model's kernel carries the
    static order that selects the closed form; a traced or non-integer g does
    not."""
    proj = lowered_projection(KingProfile.from_W0_rc(W0=7.0, r_c=1.0), M, G)
    c = proj.components[0]
    assert c.kernel.order == 1
    assert integer_order(jnp.asarray(2.0)) == 2 and integer_order(1) == 1
    assert integer_order(jnp.asarray(1.5)) is None and integer_order(3.0) is None
    assert jax.grad(lambda gg: gg * (integer_order(gg) is None))(1.0) == 1.0
    seen = []

    def traced(W0):  # a King model built inside jit keeps its static order
        P = lowered_projection(KingProfile.from_W0_rc(W0=W0, r_c=1.0), M, G)
        seen.append(P.components[0].kernel.order)
        return P.psi0

    jax.jit(traced)(7.0)
    assert seen == [1]
    numeric = (pj.Component(LoweredKernel(c.kernel.g, c.kernel.s2), c.amplitude),)

    def both(P, v, e):
        closed = pj._lowered_los_convolution(1, c.amplitude, c.kernel.s2, P, v, e)
        return closed, pj._convolution(2, "los", pj._EPSREL, numeric, P, v, e)[0]

    Ps = proj.psi0 * jnp.geomspace(1e-12, 1.0, 9)
    frac = jnp.array([0.0, 0.3, 0.7, 0.95, 1.0, 1.3, 3.0])
    es = _KMS * jnp.array([0.01, 0.1, 1.0, 5.0])
    Pg, fg, eg = (a.ravel() for a in jnp.meshgrid(Ps, frac, es, indexing="ij"))
    vg = fg * jnp.sqrt(2.0 * Pg)
    closed, adaptive = (np.asarray(a) for a in jax.jit(jax.vmap(both))(Pg, vg, eg))
    peak = np.asarray(pj._component_sum(numeric, 2, Pg))[:, 0]
    # the adaptive rule's own tolerance: 1e-10 relative, or 1e-10 of the local peak
    assert np.max(np.abs(closed - adaptive) / np.maximum(adaptive, peak)) < 1e-9

    x = jnp.array([0.4 * float(proj.psi0), 3.0, 0.8])
    jc, ja = (
        np.asarray(a) for a in jax.jit(jax.jacfwd(lambda x: jnp.stack(both(*x))))(x)
    )
    assert np.max(np.abs(jc / ja - 1.0)) < 1e-8


def test_integer_g_models_built_inside_jit_take_the_closed_form():
    """A LIMEPY profile and a multimass cluster keep the integer value of the
    ``g`` they were built from as a static fact, so their projections select
    the closed form when the model is built inside ``jit`` too (where the array
    ``g`` is traced). A ``g`` that is itself traced or differentiated, or is not
    an integer, selects the adaptive integral."""
    seen = {}

    def build(W0, g_traced):
        wilson = LIMEPYProfile.from_W0_rc(W0, 2.0, 1.0)
        seen["limepy"] = lowered_projection(wilson, M, G).components[0].kernel.order
        seen["limepy traced g"] = (
            lowered_projection(LIMEPYProfile.from_W0_rc(W0, g_traced, 1.0), M, G)
            .components[0]
            .kernel.order
        )
        seen["limepy g = 1.5"] = (
            lowered_projection(LIMEPYProfile.from_W0_rc(W0, 1.5, 1.0), M, G)
            .components[0]
            .kernel.order
        )
        alpha, w, m = (
            jnp.array([0.6, 0.4]),
            jnp.array([1.1, 0.8]),
            jnp.array([0.5, 2.0]),
        )
        cluster = MultiComponentCluster.from_components(alpha, w, m, W0, 1.0, r_c=1.0)
        seen["multimass"] = [
            c.kernel.order for c in multimass_projection(cluster, M, G).components
        ]
        traced = MultiComponentCluster.from_components(
            alpha, w, m, W0, g_traced, r_c=1.0
        )
        seen["multimass traced g"] = [
            c.kernel.order for c in multimass_projection(traced, M, G).components
        ]
        return wilson.r_t + cluster.r_t + traced.r_t

    jax.jit(build)(5.0, 1.0)
    assert seen == {
        "limepy": 2,
        "limepy traced g": None,
        "limepy g = 1.5": None,
        "multimass": [1, 1],
        "multimass traced g": [None, None],
    }
    # built outside jit from a concrete g: static too, on both classes
    assert LIMEPYProfile.from_W0_rc(5.0, 0.0, 1.0).order == 0
    assert LIMEPYProfile.from_W0_rc(5.0, jnp.asarray(2.0), 1.0).order == 2
    assert LIMEPYProfile.from_W0_rc(5.0, 2.5, 1.0).order is None


def test_closed_form_component_differentiates_g_through_the_adaptive_integral():
    """Wilson (g = 2) at three potentials: the closed-form component equals the
    adaptive integral, and its derivative in ``g``, which the closed form
    cannot give, is the adaptive integral's; the derivatives in the other
    arguments are the closed form's own. Forward and reverse."""
    s2, A, v, e = jnp.asarray(1.7), jnp.asarray(0.3), 1.1, 0.4
    P = s2 * jnp.array([0.2, 2.5, 6.0])

    def closed(g, s2, v):
        return pj._lowered_los_component(
            pj._EPSREL, LoweredKernel(g, s2, 2), A, P, v, e
        )

    def adaptive(g, s2, v):
        comps = (pj.Component(LoweredKernel(g, s2), A),)
        return jax.vmap(
            lambda Pi: pj._convolution(2, "los", pj._EPSREL, comps, Pi, v, e)[0]
        )(P)

    x = (jnp.asarray(2.0), s2, jnp.asarray(v))
    np.testing.assert_allclose(closed(*x), adaptive(*x), rtol=1e-9)
    jc = jax.jit(jax.jacfwd(closed, argnums=(0, 1, 2)))(*x)
    ja = jax.jit(jax.jacfwd(adaptive, argnums=(0, 1, 2)))(*x)
    for got, ref in zip(jc, ja):
        assert np.all(np.asarray(got) != 0.0)
        np.testing.assert_allclose(got, ref, rtol=1e-7)
    gc = jax.grad(lambda *a: jnp.sum(closed(*a)), argnums=(0, 1, 2))(*x)
    np.testing.assert_allclose(
        np.asarray(gc), [np.sum(np.asarray(j)) for j in ja], rtol=1e-7
    )


def test_wilson_projected_density_differentiates_g():
    """An integer-order model keeps ``g`` differentiable. Wilson (g = 2, W0 =
    5), error-convolved line-of-sight density at one (v, R):

    * at fixed potential (the ``g`` of the projection's kernel): the closed
      form's derivative, which comes from the adaptive integral, against a
      central difference of the adaptive density, forward and reverse;
    * the total derivative (the model built from a traced ``g``, order
      ``None``) against a central difference; and the two routes give the same
      density."""
    v, R, e = jnp.asarray(2.0), jnp.asarray(0.5), 1.0
    wilson = lowered_projection(LIMEPYProfile.from_W0_rc(5.0, 2.0, 1.0), M, G)
    assert wilson.components[0].kernel.order == 2

    def with_g(proj, g, order):
        kernel = LoweredKernel(g, proj.components[0].kernel.s2, order)
        return eqx.tree_at(lambda p: p.components[0].kernel, proj, kernel)

    def closed(g):
        return with_g(wilson, g, 2).los_density(v, R, error=e)[0]

    def adaptive(g):
        return with_g(wilson, g, None).los_density(v, R, error=e)[0]

    h = 1e-4
    fd = (float(adaptive(2.0 + h)) - float(adaptive(2.0 - h))) / (2 * h)
    value, slope = jax.value_and_grad(closed)(2.0)
    np.testing.assert_allclose(value, adaptive(2.0), rtol=1e-8)
    assert abs(fd) > 1e-3 * float(value)
    np.testing.assert_allclose(slope, fd, rtol=1e-5)
    np.testing.assert_allclose(jax.jacfwd(closed)(2.0), fd, rtol=1e-5)

    def total(g):
        proj = lowered_projection(LIMEPYProfile.from_W0_rc(5.0, g, 1.0), M, G)
        assert proj.components[0].kernel.order is None
        return proj.los_density(v, R, error=e)[0]

    value_t, slope_t = jax.value_and_grad(total)(2.0)
    np.testing.assert_allclose(value_t, value, rtol=1e-8)
    fd_t = (float(total(2.0 + h)) - float(total(2.0 - h))) / (2 * h)
    np.testing.assert_allclose(slope_t, fd_t, rtol=1e-5)


def _count_adaptive_evaluations(monkeypatch):
    """Record every run-time evaluation of the adaptive inner integral
    (``_convolution``) in the returned list. A callback inside the compiled
    computation: tracing a branch that is not executed records nothing."""
    calls = []
    original = pj._convolution

    def counted(*args, **kwargs):
        jax.debug.callback(lambda: calls.append(1))
        return original(*args, **kwargs)

    monkeypatch.setattr(pj, "_convolution", counted)
    return calls


def test_closed_form_does_not_run_the_adaptive_integral_unless_g_is_differentiated(
    monkeypatch,
):
    """Differentiating a King model's error-convolved line-of-sight density in
    (W0, r_c, ln M) must not evaluate the adaptive inner integral: ``g`` equals
    the order; it is not perturbed, its tangent stays a symbolic zero through
    the line-of-sight quadrature's derivative, and the closed form's rule
    computes nothing for it. Evaluations are counted at run time. Needs
    jaxstro's replay rule with ``symbolic_zeros``."""
    calls = _count_adaptive_evaluations(monkeypatch)

    def density(theta, adjoint=None):
        king = KingProfile.from_W0_rc(
            W0=theta[0],
            r_c=theta[1],
            **({} if adjoint is None else dict(adjoint=adjoint)),
        )
        proj = lowered_projection(king, jnp.exp(theta[2]), G)
        return proj.los_density(
            jnp.array([0.3, 7.0]), jnp.array([0.2, 6.0]), error=1.0
        )[:, 0]

    theta = jnp.array([6.0, 1.0, jnp.log(M)])
    forward = jax.jacfwd(partial(density, adjoint=diffrax.ForwardMode()))(theta)
    reverse = jax.jacrev(density)(theta)
    jax.effects_barrier()
    assert calls == []
    assert np.all(np.isfinite(forward)) and np.all(forward != 0.0)
    np.testing.assert_allclose(forward, reverse, rtol=1e-9)


@pytest.mark.parametrize("build", ["profile", "kernel"])
def test_a_replaced_g_gives_the_density_of_the_new_g(build, monkeypatch):
    """``g`` has one value. A King-order LIMEPY model (g = 1, static order 1)
    whose ``g`` leaf is replaced after it was built (``equinox.tree_at``; an
    optimiser's partition/combine does the same) gives the error-convolved
    line-of-sight density of the new ``g``, never the closed form of the old
    integer: 1.5 and 2 take the adaptive integral at that ``g``, and putting 1
    back takes the closed form again. Replaced on the profile before
    projecting, or on the projection's kernel; outside and inside ``jit`` (a
    traced ``g``, decided at run time). Reference: the same potential with a
    kernel that has no order (the adaptive integral at that ``g``)."""
    calls = _count_adaptive_evaluations(monkeypatch)
    v, R, e = jnp.array([0.5, 3.0]), jnp.array([0.3, 1.5]), 0.7
    profile = LIMEPYProfile.from_W0_rc(5.0, 1.0, 1.0)
    assert profile.order == 1

    def projection(g):
        if build == "profile":
            return lowered_projection(eqx.tree_at(lambda q: q.g, profile, g), M, G)
        proj = lowered_projection(profile, M, G)
        return eqx.tree_at(lambda q: q.components[0].kernel.g, proj, g)

    def density(g):
        return projection(g).los_density(v, R, error=e)[:, 0]

    def reference(g):
        proj = projection(g)
        kernel = proj.components[0].kernel
        assert kernel.order == 1
        plain = LoweredKernel(kernel.g, kernel.s2)
        proj = eqx.tree_at(lambda q: q.components[0].kernel, proj, plain)
        return proj.los_density(v, R, error=e)[:, 0]

    compiled = jax.jit(density)
    values = {}
    for g, runs_adaptive in ((1.5, True), (2.0, True), (1.0, False)):
        expected = np.asarray(reference(jnp.asarray(g)))
        jax.effects_barrier()
        del calls[:]
        values[g] = np.asarray(density(jnp.asarray(g)))
        jax.effects_barrier()
        assert bool(calls) == runs_adaptive
        del calls[:]
        traced = np.asarray(compiled(jnp.asarray(g)))
        jax.effects_barrier()
        assert bool(calls) == runs_adaptive
        assert np.all(expected > 0.0)
        np.testing.assert_allclose(values[g], expected, rtol=1e-8)
        np.testing.assert_allclose(traced, expected, rtol=1e-8)
    # the three densities differ by far more than the tolerance
    assert np.all(np.abs(values[1.5] / values[1.0] - 1.0) > 1e-3)
    assert np.all(np.abs(values[2.0] / values[1.5] - 1.0) > 1e-3)
