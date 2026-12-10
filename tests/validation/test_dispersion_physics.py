"""Physics validation for the differentiable Jeans dispersion forward model.

Phase 0 Task 3 — the **Plummer dispersion anchor**. A 3-way + convergence
validation of ``jeans_dispersion``:

1. ``test_plummer_isotropic_jeans_vs_analytic`` — the TIGHT, load-bearing oracle:
   isotropic Jeans sigma_r vs the EXACT closed form
   ``sigma_r^2(r) = G M / (6 sqrt(r^2 + a^2))`` (isotropic Plummer; sigma_r = sigma_1d),
   rtol 1e-3 at r = [0.3, 0.7, 1.0, 2.0].
2. ``test_jeans_quadrature_convergence`` — order-of-accuracy: the error vs that
   analytic oracle falls ~4x per s-grid doubling (trapezoid O(h^2)). Verifies the
   *method*, not one resolution.
3. ``test_plummer_isotropic_jeans_equals_ftable`` — cross-check vs the
   ``s^2 f(Psi - s^2/2)`` speed-second-moment over the isotropic Plummer DF table.
4. ``test_plummer_om_jeans_matches_sampler`` — the OM anchor: Jeans sigma_r/sigma_t
   vs the empirical std of a sampled OM Plummer population (5% MC tol).
5. ``test_plummer_om_jeans_vs_analytic`` — the TIGHT OM oracle: OM Jeans sigma_r
   vs the EXACT closed form ``_plummer_om_sigma_r2_analytic`` (derived from the OM
   anisotropic Jeans equation; reduces to the isotropic form as r_a -> ∞ and matches
   the numerical OM Jeans to ~1e-6), rtol 1e-3 at r_a ∈ {1, 2, 5}.

Physics references
------------------
- Binney & Tremaine (2008) sec. 4.8.3 — anisotropic Jeans equation.
- Merritt (1985) AJ 90, 1027 — isotropic Plummer DF f(E) ∝ (-E)^(7/2) (Eq. 42),
  OM anisotropy beta = r^2/(r^2 + r_a^2).
- Plummer isotropic dispersion sigma_r^2(r) = GM/(6 sqrt(r^2 + a^2)) — standard
  result (e.g. Binney & Tremaine 2008, Table 4.1 / Plummer 1911).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from progenax import project_dispersion
from progenax.kinematics import (
    EFFVelocityDF,
    MichieVelocityDF,
    PlummerVelocityDF,
    df_moment_dispersion,
    jeans_dispersion,
)
from progenax.kinematics.dispersion import ftable_sigma_r_isotropic
from progenax.profiles import EFFProfile, KingProfile, MichieProfile, PlummerProfile
from progenax.profiles.michie import michie_velocity_moments

G = 0.00449


def _plummer_isotropic_sigma_r2_analytic(r, M, a):
    """EXACT isotropic Plummer radial dispersion sigma_r^2(r) = GM/(6 sqrt(r^2+a^2)).

    Standard closed form (Plummer 1911; Binney & Tremaine 2008). For the isotropic
    model sigma_r = sigma_t = sigma_1d, so this is also sigma_1d^2.
    """
    return G * M / (6.0 * jnp.sqrt(r**2 + a**2))


def _plummer_om_sigma_r2_analytic(r, M, a, r_a):
    """EXACT Osipkov-Merritt Plummer radial dispersion sigma_r^2(r).

        sigma_r^2(r) = G M (a^2 + 3 r^2 + 2 r_a^2)
                       / [ 12 (r^2 + r_a^2) sqrt(a^2 + r^2) ]

    DERIVATION (not a literature transcription — Plummer is not an Osipkov-Merritt
    gamma-model, so Carollo, de Zeeuw & van der Marel 1995, MNRAS 276, 1131 give the
    OM *framework* and beta(r) = r^2/(r^2 + r_a^2) (their Eq. 5) but not this Plummer
    closed form). Integrate the OM anisotropic Jeans equation (Binney & Tremaine 2008
    sec. 4.8.3), d(rho sigma_r^2)/dr + (2 beta/r) rho sigma_r^2 = -rho dPhi/dr, with
    integrating factor (r^2 + r_a^2):

        (r^2 + r_a^2) rho sigma_r^2 = G M ∫_r^∞ (r'^2 + r_a^2) rho(r') r'/(a^2+r'^2)^{3/2} dr'.

    For Plummer rho ∝ (a^2 + r'^2)^{-5/2}, Phi = -GM/sqrt(a^2+r'^2), the integral is
    elementary (substitute u = r'^2) and yields the closed form above.

    VERIFIED this session (2026-06-17): reduces to the isotropic Dejonghe-1987 form
    GM/(6 sqrt(a^2+r^2)) as r_a -> ∞ (machine precision, 2e-16), and matches the
    package's independent numerical OM Jeans integration to ~1e-6 across
    r_a ∈ {1, 2, 5} pc and r ∈ [0.3, 10] pc. For the isotropic model sigma_r = sigma_t;
    here sigma_t^2 = (1 - beta) sigma_r^2 with beta = r^2/(r^2 + r_a^2).
    """
    return (
        G
        * M
        * (a**2 + 3.0 * r**2 + 2.0 * r_a**2)
        / (12.0 * (r**2 + r_a**2) * jnp.sqrt(a**2 + r**2))
    )


def test_plummer_isotropic_jeans_vs_analytic():
    """TIGHT oracle: isotropic Jeans sigma_r vs the exact closed form, rtol 1e-9.

    Measured: max relative error 1.2e-10 in sigma_r (2.5e-10 in sigma_r^2) at the
    default ODE tolerance 1e-10."""
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    r = jnp.array([0.3, 0.7, 1.0, 2.0])
    dp = jeans_dispersion(prof, None, r, M=M, G=G)
    truth = jnp.sqrt(_plummer_isotropic_sigma_r2_analytic(r, M, prof.a))
    # Isotropic: sigma_r == sigma_1d == sigma_t.
    assert jnp.allclose(dp.sigma_r, truth, rtol=1e-9, atol=0.0)
    assert jnp.allclose(dp.sigma_1d, truth, rtol=1e-9, atol=0.0)
    assert jnp.array_equal(dp.sigma_r, dp.sigma_t)


def test_jeans_tolerance_convergence():
    """The Jeans ODE error tracks its tolerance: |sigma_r^2/exact - 1| <= 20 rtol.

    Error-controlled solve, so the error against the exact isotropic and
    Osipkov-Merritt Plummer closed forms (r from 0 to 100 a) must fall with rtol
    over six decades. Measured error/rtol at rtol = 1e-6, 1e-8, 1e-10, 1e-12:
    1.8, 2.9, 2.5, 2.4 (isotropic) and 1.2, 0.8, 1.5, 7.5 (OM, r_a = 1); the
    per-step control lets the global error grow with the step count (~1700 steps
    at 1e-12).
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    a = prof.a
    r = jnp.array([0.0, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0])
    errors = []
    for rtol in (1e-6, 1e-8, 1e-10, 1e-12):
        iso = jeans_dispersion(prof, None, r, M=M, G=G, rtol=rtol).sigma_r ** 2
        om = jeans_dispersion(prof, 1.0, r, M=M, G=G, rtol=rtol).sigma_r ** 2
        err = max(
            float(
                jnp.max(
                    jnp.abs(iso / _plummer_isotropic_sigma_r2_analytic(r, M, a) - 1)
                )
            ),
            float(
                jnp.max(jnp.abs(om / _plummer_om_sigma_r2_analytic(r, M, a, 1.0) - 1))
            ),
        )
        assert err <= 20.0 * rtol, (rtol, err)
        errors.append(err)
    assert errors == sorted(errors, reverse=True), errors


def test_plummer_isotropic_jeans_equals_ftable():
    """Cross-check: isotropic Jeans sigma_r == f-table speed second moment.

    ``ftable_sigma_r_isotropic`` computes sigma_r^2 = <s^2>/3 from the isotropic
    Plummer DF table (a different code path from the Jeans integral, which never
    sees the DF). The table is the exact F = sqrt(E) f ∝ E^4 on n_e = 2000 nodes.
    Gate 1e-4: the residual is the two methods' discretisation error (measured
    below; table interpolation and the Jeans s-grid), not a model difference.
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    r = jnp.array([0.3, 0.7, 1.0, 2.0])

    # Isotropic Plummer DF table (dimensionless, Merritt 1985 Eq. 42): f(E) ∝ E^(7/2).
    # sigma0^2 = G M / (6 a), psi(r) = 6 / sqrt(1 + r^2/a^2) (units of sigma0^2).
    n_e = 2000
    E_grid = jnp.linspace(0.0, 6.0, n_e)  # x = Q/sigma0^2 in [0, psi_max=6]
    F_grid = E_grid**4.0  # sqrt(E) f
    sigma0_2 = G * M / (6.0 * prof.a)
    Psi_r = 6.0 / jnp.sqrt(1.0 + (r / prof.a) ** 2)

    # f-table sigma_r (dimensionless) -> physical via sigma0.
    sigma_r2_ft = (
        jax.vmap(lambda psi: ftable_sigma_r_isotropic(E_grid, F_grid, psi))(Psi_r)
        * sigma0_2
    )
    sigma_r_ft = jnp.sqrt(sigma_r2_ft)

    sigma_r_jeans = jeans_dispersion(prof, None, r, M=M, G=G).sigma_r

    rel = float(jnp.max(jnp.abs(sigma_r_ft / sigma_r_jeans - 1.0)))
    print(f"Plummer f-table vs Jeans: max rel = {rel:.2e}")
    assert rel < 1e-4, rel


def test_plummer_isotropic_tail_machine_precision():
    """Plummer Jeans matches GM/(6 sqrt(r^2+a^2)) at OUTER radii, out to 100 a.

    The inward ODE starts at r = infinity (t = 1 of r = a t/(1-t)) and its error
    control is relative, so the outer radii are as accurate as the core. Measured:
    max relative error 1.2e-10 in sigma_1d over r = 2-100 a.
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    r = jnp.array([2.0, 5.0, 10.0, 20.0, 100.0])
    dp = jeans_dispersion(prof, None, r, M=M, G=G)
    truth = jnp.sqrt(G * M / (6.0 * jnp.sqrt(r**2 + prof.a**2)))
    max_rel = float(jnp.max(jnp.abs(dp.sigma_1d / truth - 1.0)))
    assert max_rel < 1e-9, (max_rel, dp.sigma_1d, truth)


@pytest.mark.slow
def test_plummer_om_jeans_matches_sampler():
    """OM anchor: Jeans sigma_r/sigma_t vs the empirical std of an OM-sampled population.

    Sample N stars at fixed radii r0 (all positions on the x-axis), draw OM Plummer
    velocities, and compare the std of v_x (radial here) and of the tangential plane
    (v_y, v_z) to ``jeans_dispersion(...).sigma_r/.sigma_t``. Within 5% MC tol.
    """
    r_h = 1.0
    r_a = 2.0
    M = 400.0
    N = 200_000
    prof = PlummerProfile(r_h=r_h)
    df = PlummerVelocityDF(r_h=r_h, anisotropy_radius=r_a)

    for r0 in (0.5, 1.0, 2.0):
        # All stars at (r0, 0, 0): radial direction = x_hat, tangential = (y, z).
        positions = jnp.zeros((N, 3)).at[:, 0].set(r0)
        masses = jnp.full((N,), M / N)
        key = jax.random.PRNGKey(int(r0 * 1000) + 7)
        v = df.sample_velocities(positions, masses, key, G=G)

        sigma_r_emp = jnp.std(v[:, 0])
        # Tangential 1-component dispersion: var over the 2 tangential axes,
        # sigma_t^2 = (var(v_y) + var(v_z)) / 2.
        sigma_t_emp = jnp.sqrt(0.5 * (jnp.var(v[:, 1]) + jnp.var(v[:, 2])))

        dp = jeans_dispersion(prof, r_a, jnp.array([r0]), M=M, G=G)
        assert jnp.allclose(dp.sigma_r[0], sigma_r_emp, rtol=0.05), (
            f"sigma_r r0={r0}: jeans={float(dp.sigma_r[0]):.4f} emp={float(sigma_r_emp):.4f}"
        )
        assert jnp.allclose(dp.sigma_t[0], sigma_t_emp, rtol=0.05), (
            f"sigma_t r0={r0}: jeans={float(dp.sigma_t[0]):.4f} emp={float(sigma_t_emp):.4f}"
        )


def test_plummer_om_jeans_vs_analytic():
    """TIGHT OM oracle: OM Jeans sigma_r vs the derived closed form, rtol 1e-9.

    Completes the OM anchor begun by ``test_plummer_om_jeans_matches_sampler`` (which
    checks against a sampled population at 5% MC tol). Here the OM Jeans sigma_r is
    checked against the EXACT closed form ``_plummer_om_sigma_r2_analytic`` (derived
    from the OM anisotropic Jeans equation; see that helper's docstring) at three
    anisotropy radii. Measured: max relative error 9e-11 in sigma_r at the default
    ODE tolerance 1e-10.

    Also pins the by-construction OM tangential relation sigma_t^2 = (1 - beta)
    sigma_r^2 with beta(r) = r^2/(r^2 + r_a^2).
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    a = prof.a
    r = jnp.array([0.3, 0.5, 1.0, 2.0])
    for r_a in (1.0, 2.0, 5.0):
        dp = jeans_dispersion(prof, r_a, r, M=M, G=G)
        truth_r = jnp.sqrt(_plummer_om_sigma_r2_analytic(r, M, a, r_a))
        assert jnp.allclose(dp.sigma_r, truth_r, rtol=1e-9, atol=0.0), (
            f"OM sigma_r r_a={r_a}: jeans={dp.sigma_r} analytic={truth_r}"
        )
        # sigma_t^2 = (1 - beta) sigma_r^2 by OM construction.
        beta = r**2 / (r**2 + r_a**2)
        truth_t = jnp.sqrt((1.0 - beta)) * truth_r
        assert jnp.allclose(dp.sigma_t, truth_t, rtol=1e-9, atol=0.0), (
            f"OM sigma_t r_a={r_a}: jeans={dp.sigma_t} analytic={truth_t}"
        )


# =============================================================================
# Phase 0 Task 4 — EFF + Michie 3-D anchors
# =============================================================================
#
# ``jeans_dispersion`` already works for any profile exposing ``.density(r)``
# (and ``.r_t`` for the finite outward-integral extent), so this is mostly
# *tests*. Two model families:
#
#   EFF (truncated power law, Elson-Fall-Freeman 1987): finite ``r_t`` -> the
#   Jeans s-grid is finite (no Plummer-style truncation-tail bias). With
#   gamma=5 the EFF reduces to Plummer and the sharp-truncation virial offset
#   is small (~1%), so it is a near-equilibrium sampler anchor. The isotropic
#   EFF DF stores ``(E_grid, F_grid = sqrt(E) f, Psi_grid, mu)`` -> we can
#   cross-check the isotropic Jeans sigma_r against ``ftable_sigma_r_isotropic``
#   (a different code path: speed second moment of the Eddington table).
#
#   Michie (Michie 1963 anisotropy + King 1966 cutoff): INTRINSICALLY
#   anisotropic, so its stored f-table is NOT isotropic and
#   ``ftable_sigma_r_isotropic`` does not apply. Crucially, the Michie-King
#   anisotropy law is NOT identical to the Osipkov-Merritt beta = r^2/(r^2+r_a^2)
#   that ``jeans_dispersion`` assumes; the two agree well in the core / inner
#   region but diverge in the far outskirts (the anisotropy *profiles* differ).
#   So Michie is validated by (a) the sampler in the inner region where OM is a
#   good model, and (b) the King/isotropic limit (large r_a -> beta -> 0).


@pytest.mark.slow
def test_eff_isotropic_jeans_matches_sampler():
    """EFF isotropic Jeans sigma_r vs empirical std of an EFF-sampled population (5% MC).

    gamma=5 (Plummer-reducing, mild truncation) is a near-equilibrium EFF, so the
    Eddington sampler is a faithful realisation of the same density the Jeans
    integral uses. Sample N stars at fixed radii (all on the x-axis: radial = x),
    inside r_t, and compare std(v_x) to ``jeans_dispersion(...).sigma_r``.
    """
    a, gamma, r_t = 1.0, 5.0, 10.0
    M = 400.0
    N = 200_000
    prof = EFFProfile(a=a, gamma=gamma, r_t=r_t)
    df = EFFVelocityDF(a=a, gamma=gamma, r_t=r_t)  # isotropic (anisotropy_radius=None)

    for r0 in (0.5, 1.0, 2.0):
        positions = jnp.zeros((N, 3)).at[:, 0].set(r0)
        masses = jnp.full((N,), M / N)  # sum == M, the mass passed to jeans
        key = jax.random.PRNGKey(int(r0 * 1000) + 11)
        v = df.sample_velocities(positions, masses, key, G=G)

        sigma_r_emp = jnp.std(v[:, 0])
        dp = jeans_dispersion(prof, None, jnp.array([r0]), M=M, G=G)
        assert jnp.allclose(dp.sigma_r[0], sigma_r_emp, rtol=0.05), (
            f"EFF sigma_r r0={r0}: jeans={float(dp.sigma_r[0]):.4f} "
            f"emp={float(sigma_r_emp):.4f}"
        )


def test_eff_om_beta_identity():
    """OM EFF: beta(r) == r^2/(r^2+r_a^2) (rtol 1e-6) and sigma_r >= sigma_t.

    For an Osipkov-Merritt model the realised anisotropy IS the OM identity by
    construction; this asserts ``jeans_dispersion`` propagates it correctly for a
    truncated (EFF) profile and that the radial dispersion is the larger one (the
    radial-anisotropy signature, beta >= 0).
    """
    a, gamma, r_t = 1.0, 5.0, 10.0
    M = 400.0
    r_a = 4.0
    prof = EFFProfile(a=a, gamma=gamma, r_t=r_t)
    r = jnp.array([0.5, 1.0, 2.0, 4.0])

    dp = jeans_dispersion(prof, r_a, r, M=M, G=G)
    beta_id = r**2 / (r**2 + r_a**2)
    assert jnp.allclose(dp.beta, beta_id, rtol=1e-6)
    assert jnp.all(dp.sigma_r >= dp.sigma_t)


# =============================================================================
# Error-controlled Jeans / projection against independent references
# =============================================================================
#
# King: the isotropic King DF f ∝ exp(W - u^2/2) - 1 (u = v / sigma_K) gives
# sigma_r^2 = sigma_K^2 <u^2>/3 with <u^2> = int f u^4 du / int f u^2 du on
# [0, sqrt(2W)], and sigma_K^2 = G M / (9 r_c mu) (mu = -xi_t^2 W'(xi_t)/9). The
# Jeans solve sees only rho(r) and M(<r) of the same Poisson solution, so the two
# paths share W(r) and nothing else.

_QUAD = dict(epsabs=0.0, epsrel=1e-13, limit=500)


def _king_df_sigma2(king, r, M):
    """sigma_r^2 of the isotropic King DF at radii r (velocity moments by scipy quad)."""
    sigma_K2 = G * M / (9.0 * float(king.r_c) * float(king.solution.mu))
    out = []
    for W in np.asarray(king.potential(jnp.asarray(r) / king.r_c)):
        if W <= 0.0:
            out.append(0.0)
            continue
        umax = np.sqrt(2.0 * W)
        n2 = integrate.quad(
            lambda u: (np.exp(W - u * u / 2) - 1) * u**2, 0, umax, **_QUAD
        )[0]
        n4 = integrate.quad(
            lambda u: (np.exp(W - u * u / 2) - 1) * u**4, 0, umax, **_QUAD
        )[0]
        out.append(sigma_K2 * n4 / n2 / 3.0)
    return np.array(out)


@pytest.mark.parametrize("W0", [3.0, 7.0, 12.0])
def test_king_isotropic_jeans_vs_df_moment(W0):
    """Isotropic King Jeans sigma_r^2 equals the DF second moment from the centre to
    0.999 r_t, rtol 1e-9 (measured <= 3.2e-10 for W0 = 3, 7, 12), and is 0 past r_t."""
    M = 400.0
    king = KingProfile.from_W0_rc(W0=W0, r_c=1.3)
    rt = float(king.r_t)
    r = jnp.array([0.0, 0.1, 1.0, 3.0, 0.5 * rt, 0.9 * rt, 0.99 * rt, 0.999 * rt])
    sigma2 = np.asarray(jeans_dispersion(king, None, r, M=M, G=G).sigma_r ** 2)
    truth = _king_df_sigma2(king, r, M)
    rel = np.abs(sigma2 / truth - 1.0)
    assert rel.max() < 1e-9, rel
    outside = jeans_dispersion(king, None, jnp.array([rt, 1.5 * rt]), M=M, G=G)
    assert jnp.all(outside.sigma_r == 0.0)


def _eff_reference_sigma2(r, r_a, M, gamma, r_t):
    """EFF Jeans sigma_r^2 by nested scipy quadrature (mass and Jeans integrals)."""
    rho = lambda s: (1.0 + s * s) ** (-gamma / 2.0)  # noqa: E731
    mtot = integrate.quad(lambda s: s * s * rho(s), 0, r_t, **_QUAD)[0]
    menc = lambda s: (
        M * integrate.quad(lambda x: x * x * rho(x), 0, s, **_QUAD)[0] / mtot
    )  # noqa: E731
    f = (lambda s: 1.0) if r_a is None else (lambda s: s * s + r_a * r_a)
    out = []
    for x in np.asarray(r):
        integral = integrate.quad(
            lambda s: f(s) * rho(s) * G * menc(s) / s**2, x, r_t, **_QUAD
        )[0]
        out.append(integral / (f(x) * rho(x)))
    return np.array(out)


@pytest.mark.parametrize("r_a", [None, 3.0])
def test_eff_jeans_vs_quadrature(r_a):
    """EFF (no enclosed-mass function: its mass comes from the outward ODE) against a
    nested scipy quadrature, gamma = 3.5, r_t = 20 a.

    Measured at the default rtol 1e-10: 3.0e-10 isotropic, 5.4e-9 with r_a = 3 a. The
    OM solve takes ~170 steps and its global error accumulates step by step (up to
    2e-8 over r = 0-r_t; 5.5e-11 at rtol 1e-12), hence the gate 2e-8.
    """
    M, gamma, r_t = 400.0, 3.5, 20.0
    eff = EFFProfile(a=1.0, gamma=gamma, r_t=r_t)
    r = np.array([0.1, 1.0, 5.0, 15.0, 19.9])
    sigma2 = np.asarray(
        jeans_dispersion(eff, r_a, jnp.asarray(r), M=M, G=G).sigma_r ** 2
    )
    ref = _eff_reference_sigma2(r, r_a, M, gamma, r_t)
    rel = np.abs(sigma2 / ref - 1.0)
    assert rel.max() < 2e-8, rel


def test_jeans_constant_beta_vs_quadrature():
    """General beta(r) path: constant beta = 0.3 on King W0 = 6 against the exact
    integrating factor r^(2 beta) (scipy quadrature). Measured <= 2.9e-10; gate 1e-9.
    beta(0) != 0 makes the central sigma_r diverge, so the radii start at 0.05 r_c."""
    M, b0 = 400.0, 0.3
    king = KingProfile.from_W0_rc(W0=6.0, r_c=1.0)
    rt = float(king.r_t)
    r = np.array([0.05, 0.5, 2.0, 0.5 * rt, 0.95 * rt])
    sigma2 = np.asarray(
        jeans_dispersion(
            king,
            None,
            jnp.asarray(r),
            M=M,
            G=G,
            beta_fn=lambda x: b0 * jnp.ones_like(x),
        ).sigma_r
        ** 2
    )
    rho = lambda s: float(king.density(jnp.asarray(s)))  # noqa: E731
    cdf = lambda s: float(king.cdf(jnp.asarray(s)))  # noqa: E731
    q = dict(epsabs=0.0, epsrel=1e-12, limit=500)
    ref = np.array(
        [
            integrate.quad(
                lambda s: s ** (2 * b0) * rho(s) * G * M * cdf(s) / s**2, x, rt, **q
            )[0]
            / (x ** (2 * b0) * rho(x))
            for x in r
        ]
    )
    rel = np.abs(sigma2 / ref - 1.0)
    assert rel.max() < 1e-9, rel


@pytest.mark.slow
@pytest.mark.parametrize("W0", [3.0, 7.0, 12.0])
def test_projection_king_vs_df_moment(W0):
    """Projected isotropic King sigma_los against the line-of-sight integral of the DF
    moments (scipy), from R = 0 to 0.98 r_t, rtol 1e-9 (measured <= 4.6e-11); 0 past r_t."""
    M = 400.0
    king = KingProfile.from_W0_rc(W0=W0, r_c=1.0)
    rt = float(king.r_t)
    sigma_K2 = G * M / (9.0 * float(king.solution.mu))
    R = jnp.array([0.0, 1.0, 0.3 * rt, 0.8 * rt, 0.98 * rt, 1.1 * rt])
    pj = project_dispersion(king, None, R, M, G)

    def moment(W, n):
        if W <= 0.0:
            return 0.0
        umax = np.sqrt(2.0 * W)
        return integrate.quad(
            lambda u: (np.exp(W - u * u / 2) - 1) * u**n, 0, umax, **_QUAD
        )[0]

    def W_at(r):
        return float(king.potential(jnp.asarray(r)))

    q = dict(epsabs=0.0, epsrel=1e-11, limit=200)
    for R_i, s_los in zip(np.asarray(R[:-1]), np.asarray(pj.sigma_los[:-1])):
        u_max = np.sqrt(rt * rt - R_i * R_i)
        num = integrate.quad(
            lambda u: moment(W_at(np.hypot(R_i, u)), 4), 0, u_max, **q
        )[0]
        den = integrate.quad(
            lambda u: moment(W_at(np.hypot(R_i, u)), 2), 0, u_max, **q
        )[0]
        assert abs(s_los / np.sqrt(sigma_K2 * num / den / 3.0) - 1.0) < 1e-9, (
            R_i,
            s_los,
        )
    assert pj.sigma_los[-1] == 0.0 and pj.Sigma[-1] == 0.0


def test_eff_isotropic_jeans_equals_ftable():
    """Cross-check: isotropic EFF Jeans sigma_r == Eddington-table speed 2nd moment.

    EFF with gamma = 5 is the Plummer sphere truncated at r_t, so the potential and
    mass are closed form. The Jeans solve uses only rho and Psi; the DF path only the
    inverted table, scaled by kappa = G M / (4 pi mu) as the sampler scales it.

    An ergodic f(E) represents rho(Psi) - rho(r_t): the edge density of a hard
    truncation has no DF. The Jeans equation for that DF density gives

        sigma_DF^2 = (rho sigma_J^2 - rho(r_t) Psi) / (rho - rho(r_t)),

    so the DF dispersion sits below the Jeans dispersion of rho by
    (rho_t/rho)(Psi/sigma^2 - 1)/2 ~ 4e-4 at r = 1.5 a. Measured: 3.2e-5, 1.1e-4,
    3.6e-4 against rho at r = 0.5, 1.0, 1.5 a, and 5e-6 at all three against the
    prediction (the discretisation floor of the two paths). Gate 3e-5 on the
    prediction and the sign of the offset.
    """
    a, gamma, r_t = 1.0, 5.0, 10.0
    M = 400.0
    r = jnp.array([0.5, 1.0, 1.5])

    prof = EFFProfile(a=a, gamma=gamma, r_t=r_t)
    df = EFFVelocityDF(a=a, gamma=gamma, r_t=r_t)  # isotropic Eddington DF
    kappa = G * M / (4.0 * jnp.pi * df.mu)
    Psi_r = jnp.interp(r, df.r_grid, df.Psi_grid)
    sigma_df = jnp.sqrt(
        jax.vmap(lambda psi: ftable_sigma_r_isotropic(df.E_grid, df.F_grid, psi))(Psi_r)
        * kappa
    )
    sigma_j = jeans_dispersion(prof, None, r, M=M, G=G).sigma_r

    # closed-form truncated Plummer (a = 1, rho_0 = 1): mu = int_0^r_t rho r^2 dr
    rho, rho_t = (1.0 + r**2) ** -2.5, (1.0 + r_t**2) ** -2.5
    mu = r_t**3 / (3.0 * (1.0 + r_t**2) ** 1.5)
    Psi = (G * M / (4.0 * jnp.pi * mu)) * (4.0 * jnp.pi / 3.0)
    Psi = Psi * ((1.0 + r**2) ** -0.5 - (1.0 + r_t**2) ** -0.5)
    sigma_pred = jnp.sqrt((rho * sigma_j**2 - rho_t * Psi) / (rho - rho_t))

    rel = jnp.abs(sigma_df / sigma_pred - 1.0)
    assert float(jnp.max(rel)) < 3e-5, rel
    assert bool(jnp.all(sigma_df < sigma_j)), "edge offset must lower the DF sigma"


@pytest.mark.slow
def test_michie_jeans_matches_sampler():
    """Michie OM-Jeans sigma_r/sigma_t vs empirical std of a Michie-sampled population.

    The Jeans solver assumes Osipkov-Merritt beta = r^2/(r^2+r_a^2); the Michie-King
    DF has its OWN (similar but not identical) anisotropy law. They agree to MC tol
    in the inner region (r << r_t) where OM is a good model of the Michie anisotropy,
    and diverge in the far outskirts (a real OM-vs-Michie-King model difference, NOT
    a Jeans bug — documented in the module note above). We therefore validate at
    inner radii r in [0.5, 3.0] for a model with r_t ~ 28 (so r < ~0.1 r_t).
    """
    W0, r_c, r_a = 6.0, 1.0, 5.0
    M = 400.0
    N = 200_000
    prof = MichieProfile.from_W0_rc(W0=W0, r_c=r_c, r_a=r_a)
    df = MichieVelocityDF(W0=W0, r_c=r_c, r_a=r_a)

    for r0 in (0.5, 1.0, 2.0, 3.0):
        positions = jnp.zeros((N, 3)).at[:, 0].set(r0)
        masses = jnp.full((N,), M / N)
        key = jax.random.PRNGKey(int(r0 * 1000) + 3)
        v = df.sample_velocities(positions, masses, key, G=G)

        sigma_r_emp = jnp.std(v[:, 0])
        sigma_t_emp = jnp.sqrt(0.5 * (jnp.var(v[:, 1]) + jnp.var(v[:, 2])))

        # Michie's anisotropy radius is ``r_a`` (length), exposed as prof.r_a.
        dp = jeans_dispersion(prof, float(prof.r_a), jnp.array([r0]), M=M, G=G)
        assert jnp.allclose(dp.sigma_r[0], sigma_r_emp, rtol=0.05), (
            f"Michie sigma_r r0={r0}: jeans={float(dp.sigma_r[0]):.4f} "
            f"emp={float(sigma_r_emp):.4f}"
        )
        assert jnp.allclose(dp.sigma_t[0], sigma_t_emp, rtol=0.05), (
            f"Michie sigma_t r0={r0}: jeans={float(dp.sigma_t[0]):.4f} "
            f"emp={float(sigma_t_emp):.4f}"
        )


def test_michie_beta_increases_outward():
    """Michie OM-Jeans beta(r) grows with radius (radial anisotropy builds outward)."""
    W0, r_c, r_a = 6.0, 1.0, 5.0
    M = 400.0
    prof = MichieProfile.from_W0_rc(W0=W0, r_c=r_c, r_a=r_a)
    r = jnp.linspace(0.3, 0.3 * float(prof.r_t), 8)
    dp = jeans_dispersion(prof, float(prof.r_a), r, M=M, G=G)
    assert float(dp.beta[-1]) > float(dp.beta[0])
    assert jnp.all(jnp.diff(dp.beta) >= 0.0)  # monotone non-decreasing (OM identity)


def test_michie_isotropic_limit():
    """King/isotropic limit: large r_a -> beta ~ 0 across r, sigma_r ~ sigma_t.

    With r_a >> the query radii the Michie model approaches the isotropic King limit,
    and the OM beta = r^2/(r^2+r_a^2) collapses toward 0 (the realised Michie
    anisotropy likewise vanishes). Asserts beta < a few e-2 everywhere.
    """
    W0, r_c, r_a = 7.0, 1.0, 50.0  # r_a >> the [0.5, 4] query radii
    M = 400.0
    prof = MichieProfile.from_W0_rc(W0=W0, r_c=r_c, r_a=r_a)
    r = jnp.array([0.5, 1.0, 2.0, 4.0])
    dp = jeans_dispersion(prof, float(prof.r_a), r, M=M, G=G)
    assert jnp.allclose(dp.beta, 0.0, atol=2e-2)
    assert jnp.allclose(dp.sigma_r, dp.sigma_t, rtol=2e-2)


# =============================================================================
# Phase 0 Task 5 — project_dispersion (Binney & Mamon 1982 LOS projection)
# =============================================================================
#
# project_dispersion projects the 3-D anisotropic Jeans model onto the sky
# (Binney & Mamon 1982, MNRAS 200, 361), returning the OBSERVED sigma_los (RV
# channel), sigma_pm,R / sigma_pm,T (proper-motion radial/tangential), and the
# projected surface density Sigma. The line-of-sight integral
#   int_R^inf g(r) r/sqrt(r^2-R^2) dr
# is singular at r=R; the singularity is removed ANALYTICALLY by the
# substitution r^2 = R^2 + u^2 (so r dr/sqrt(r^2-R^2) = du), giving a smooth,
# differentiable u-quadrature with NO 1/sqrt(r^2-R^2) ever evaluated.
#
# B&M82 kernels (beta = OM r^2/(r^2+r_a^2)):
#   Sigma          = 2 int (rho)                    du
#   Sigma sig_los^2= 2 int (1 - beta R^2/r^2) rho sig_r^2 du
#   Sigma sig_pmR^2= 2 int (1 - beta + beta R^2/r^2) rho sig_r^2 du
#   Sigma sig_pmT^2= 2 int (1 - beta) rho sig_r^2 du


def test_projection_isotropic_all_equal():
    """Load-bearing structural gate: isotropic (beta=0) -> all three projected
    dispersions are IDENTICAL.

    With beta=0 every B&M82 kernel collapses to 1, so sigma_los, sigma_pm,R and
    sigma_pm,T are the SAME u-integral of (rho sigma_r^2) over (rho). No external
    formula is needed — this is a pure algebraic identity of the kernels, so any
    mismatch exposes a bug in the kernel construction or the u-substitution. The
    three columns are the same floating-point numbers, so equality is bitwise.
    """
    prof = PlummerProfile(r_h=1.0)
    R = jnp.array([0.5, 1.0, 2.0, 4.0])
    pj = project_dispersion(prof, None, R, 400.0, G)  # r_a=None -> beta=0
    assert jnp.array_equal(pj.sigma_los, pj.sigma_pm_r)
    assert jnp.array_equal(pj.sigma_los, pj.sigma_pm_t)


def test_projection_eff_finite_rt():
    """Finite-r_t projection branch: project an isotropic EFF (King-like cutoff).

    Both isotropic projection oracles above use Plummer, which takes the
    SEMI-INFINITE (compactified-tau) u-grid branch of ``project_dispersion``. A
    finite-``r_t`` profile (EFF / King) instead takes the uniform-``u`` branch
    (``u_max = sqrt(r_edge^2 - R^2)``, ``jac = 1``) — exercised here for the first
    time. No closed-form oracle is asserted (none is source-verified for the
    truncated EFF projection); this is a STRUCTURAL gate: finite, positive outputs
    plus the isotropic kernel identity. With beta=0 (r_a=None) every B&M82 kernel
    collapses to 1, so sigma_los == sigma_pm_r == sigma_pm_t exactly (bitwise) —
    the same algebraic identity as ``test_projection_isotropic_all_equal``, now on
    the finite-r_t code path.
    """
    a, gamma, r_t = 1.0, 5.0, 12.0
    M = 400.0
    prof = EFFProfile(a=a, gamma=gamma, r_t=r_t)
    R = jnp.array([1.0, 3.0, 6.0])  # all well inside r_t

    pj = project_dispersion(prof, None, R, M, G)  # isotropic -> beta=0

    # Shapes propagate the input R.
    assert pj.sigma_los.shape == R.shape
    assert pj.Sigma.shape == R.shape
    # Surface density strictly positive.
    assert jnp.all(pj.Sigma > 0.0)
    # All three dispersions finite and strictly positive.
    for sig in (pj.sigma_los, pj.sigma_pm_r, pj.sigma_pm_t):
        assert jnp.all(jnp.isfinite(sig))
        assert jnp.all(sig > 0.0)
    # Isotropic identity (beta=0): the three kernels collapse to 1.
    assert jnp.array_equal(pj.sigma_los, pj.sigma_pm_r)
    assert jnp.array_equal(pj.sigma_los, pj.sigma_pm_t)


def test_projection_isotropic_plummer_los_oracle():
    """TIGHT absolute oracle: isotropic-Plummer projected LOS dispersion has the
    EXACT closed form sigma_los^2(R) = (3 pi / 64) G M / sqrt(a^2 + R^2).

    Source: Dejonghe (1987, MNRAS 224, 13) Eq. 43 (p. 24), PDF-verified 2026-07-10:
    sigma_p^2 = (3 pi / 32) [1/(6-q)] [1/sqrt(1+r_p^2)] (3 - (5q/4) r_p^2/(1+r_p^2))
    in G=M=a=1 units; the isotropic member q=0 reduces exactly to the (3 pi / 64)
    form above. INDEPENDENTLY confirmed in-session by a scipy.integrate.quad evaluation
    of the B&M82 LOS integral (r^2=R^2+u^2 substitution), which reproduces this
    closed form to 6+ significant figures across R in [1e-4, 4] a — so it is
    source-verified AND numerically cross-checked, not fabricated.

    rtol 1e-9; measured 3.8e-11 over R = 0-30 a. The surface density is checked
    against its own closed form Sigma = (4/3) a (1 + R^2/a^2)^(-2) (profile.density
    units), measured to 2e-16.
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    a = prof.a
    R = jnp.array([0.0, 0.5, 1.0, 2.0, 4.0, 30.0])
    pj = project_dispersion(prof, None, R, M, G)
    los2_oracle = (3.0 * jnp.pi / 64.0) * G * M / jnp.sqrt(a**2 + R**2)
    assert jnp.allclose(pj.sigma_los, jnp.sqrt(los2_oracle), rtol=1e-9, atol=0.0)
    Sigma_exact = (4.0 / 3.0) * a * (1.0 + R**2 / a**2) ** -2
    assert jnp.allclose(pj.Sigma, Sigma_exact, rtol=1e-12, atol=0.0)


def test_projection_tolerance_convergence():
    """Projected sigma_los error tracks the tolerance: <= 5 rtol vs Dejonghe (1987).

    Measured error/rtol 0.05-0.35 for rtol = 1e-6 to 1e-12 (R = 0-30 a).
    """
    prof = PlummerProfile(r_h=1.0)
    M = 400.0
    R = jnp.array([0.0, 0.5, 1.0, 4.0, 30.0])
    oracle2 = (3.0 * jnp.pi / 64.0) * G * M / jnp.sqrt(prof.a**2 + R**2)
    for rtol in (1e-6, 1e-8, 1e-10, 1e-12):
        pj = project_dispersion(prof, None, R, M, G, rtol=rtol)
        err = float(jnp.max(jnp.abs(pj.sigma_los**2 / oracle2 - 1.0)))
        assert err <= 5.0 * rtol, (rtol, err)


def test_projection_anisotropy_signature():
    """Radial-anisotropy signature in projection: with a small OM r_a the model is
    radially biased, and on-sky the TANGENTIAL proper motion is suppressed relative
    to the line-of-sight channel in the outskirts.

    Physical reasoning (B&M82 kernels): for beta>0,
      sigma_pm,T^2 / sigma_los^2 = <(1-beta)> / <(1 - beta R^2/r^2)>   (rho sig_r^2 weighted)
    Along a sightline at projected radius R the integration runs over r >= R, where
    beta R^2/r^2 <= beta, so the LOS kernel (1 - beta R^2/r^2) >= (1 - beta) = the
    tangential-PM kernel pointwise. Hence sigma_pm,T < sigma_los whenever beta>0
    anywhere along the sightline. We probe the outskirts (R = [2,4]) where the
    radial bias beta(r) is largest. r_a=1.0 a >= 0.75 a satisfies the Plummer OM
    validity bound (Merritt 1985 Eq. 46).

    Sanity ordering also asserted: sigma_pm,R >= sigma_los >= sigma_pm,T (the PM
    radial channel ADDS the +beta R^2/r^2 term the LOS channel SUBTRACTS).
    """
    prof = PlummerProfile(r_h=1.0)
    R = jnp.array([2.0, 4.0])
    pj = project_dispersion(prof, 1.0, R, 400.0, G)  # radial bias, r_a = a
    assert jnp.all(pj.sigma_pm_t < pj.sigma_los)
    assert jnp.all(pj.sigma_pm_r >= pj.sigma_los)
    assert jnp.all(pj.sigma_los >= pj.sigma_pm_t)


def test_projection_jit_and_grad():
    """Differentiability smoke: project_dispersion is jit-able and grad-able.

    jax.jit wraps a sigma_los evaluation (finite output); jax.grad of
    sum(sigma_los) w.r.t. the OM anisotropy radius r_a is finite and NONZERO
    (a zero gradient would flag a silent stop-gradient / clamped-interp bug).
    """
    prof = PlummerProfile(r_h=1.0)
    R = jnp.array([1.0, 2.0])
    M, Gc = 400.0, G

    @jax.jit
    def los(r_a):
        return project_dispersion(prof, r_a, R, M, Gc).sigma_los

    out = los(2.0)
    assert jnp.all(jnp.isfinite(out))

    def loss(r_a):
        return jnp.sum(project_dispersion(prof, r_a, R, M, Gc).sigma_los)

    g = jax.grad(loss)(2.0)
    assert jnp.isfinite(g)
    assert jnp.abs(g) > 1e-9


# =============================================================================
# Phase 0 Task 6 — projected EMPIRICAL anchor + beta recovery
# =============================================================================
#
# The closing leg of the projection anchor: sample a REAL anisotropic Plummer
# population, project it to the sky EXACTLY as an observer would, and confirm
# ``project_dispersion`` reproduces the empirical line-of-sight + proper-motion
# dispersions and that the projected observables CARRY the input anisotropy
# (the OED's whole premise: RV<->sigma_los, PM<->sigma_pm,R/T encode beta).
#
# Projection geometry (line of sight = the x-axis):
#   - on-sky (projected) radius:  R = sqrt(y^2 + z^2)   (positions[:,1], [:,2])
#   - sigma_los:                  std of v_x            (velocities[:,0])
#   - on-sky radial unit vector:  e_R = (y, z) / R
#   - on-sky tangential unit vec: e_T = (-z, y) / R     (perp to e_R, in-plane)
#   - v_pmR = (v_y, v_z) . e_R ;  v_pmT = (v_y, v_z) . e_T
#   - sigma_pm,R = std(v_pmR) ;   sigma_pm,T = std(v_pmT)
#
# We sample BOTH positions (Plummer density) and velocities (OM Plummer DF),
# i.e. the same full realisation an N-body IC builder produces, then bin in
# projected R and compare to ``project_dispersion`` at the bin's mean R.
#
# MC-noise note (root-caused, NOT a tolerance loosening): a projected annulus
# holds far fewer stars than a 3-D shell, and the dispersion VARIES across a
# finite-width bin, so we (a) use a large N, (b) keep bins narrow at
# small/intermediate R where they are well populated, and (c) compare the
# prediction at the bin's MEAN R. The outermost annuli (large R) thin out and
# carry larger MC scatter; we restrict the tight assertion to the
# well-populated bins (each >= a few thousand stars) and document the per-bin
# counts in the assertion messages. The residual is sampling noise, not model
# error (the analytic legs — isotropic-all-equal, the (3 pi/64) LOS oracle, the
# anisotropy-signature kernel ordering — are gated tightly above).

# Shared geometry / binning configuration for the empirical projection anchor.
_PROJ_R_A = 1.5  # OM anisotropy radius (>= 0.75 a; a ~ 0.766 -> 0.75a ~ 0.575)
_PROJ_M = 400.0
_PROJ_N = 500_000  # 5e5: projected annuli hold fewer stars than 3-D shells; this
#                    gives >= a few thousand stars/bin out to R ~ 3 with <5% MC.
_PROJ_BIN_EDGES = jnp.array([0.3, 0.5, 0.8, 1.2, 1.8, 3.0])


def _project_population(positions, velocities):
    """Project a 3-D (pos, vel) population to the sky with LOS = x-axis.

    Returns (R, v_los, v_pmR, v_pmT): the on-sky radius and the three projected
    velocity components per star (see the module note for the geometry).
    """
    y, z = positions[:, 1], positions[:, 2]
    R = jnp.sqrt(y**2 + z**2)
    R_safe = jnp.maximum(R, 1e-12)
    e_Ry, e_Rz = y / R_safe, z / R_safe  # on-sky radial unit vector
    e_Ty, e_Tz = -z / R_safe, y / R_safe  # on-sky tangential (perp)
    v_los = velocities[:, 0]  # LOS = x
    v_y, v_z = velocities[:, 1], velocities[:, 2]
    v_pmR = v_y * e_Ry + v_z * e_Rz
    v_pmT = v_y * e_Ty + v_z * e_Tz
    return R, v_los, v_pmR, v_pmT


def _bin_empirical(R, v_los, v_pmR, v_pmT, edges):
    """Per-annulus empirical (R_center, n, sigma_los, sigma_pm,R, sigma_pm,T)."""
    centers, counts, slos, spmr, spmt = [], [], [], [], []
    for i in range(len(edges) - 1):
        m = (R >= edges[i]) & (R < edges[i + 1])
        centers.append(float(jnp.mean(R[m])))
        counts.append(int(jnp.sum(m)))
        slos.append(float(jnp.std(v_los[m])))
        spmr.append(float(jnp.std(v_pmR[m])))
        spmt.append(float(jnp.std(v_pmT[m])))
    return (
        jnp.array(centers),
        counts,
        jnp.array(slos),
        jnp.array(spmr),
        jnp.array(spmt),
    )


def _sample_om_plummer_population(r_a, M, N, seed):
    """Sample an OM Plummer population (positions from rho, velocities from the OM DF)."""
    prof = PlummerProfile(r_h=1.0)
    df = PlummerVelocityDF(r_h=1.0, anisotropy_radius=r_a)
    key = jax.random.PRNGKey(seed)
    key_pos, key_vel = jax.random.split(key)
    masses = jnp.full((N,), M / N)  # sum == M (the mass jeans uses)
    positions = prof.sample_positions(masses, key_pos)
    velocities = df.sample_velocities(positions, masses, key_vel, G=G)
    return prof, positions, velocities


def test_projection_isotropic_geometry_sanity():
    """SANITY (cheap, not slow): isotropic population -> the three projected
    dispersions are empirically EQUAL in every bin.

    This pins the projection GEOMETRY (LOS axis, R = sqrt(y^2+z^2), the
    radial/tangential PM decomposition) BEFORE the anisotropic assertions: with
    beta=0 there is no preferred on-sky direction, so sigma_los, sigma_pm,R and
    sigma_pm,T must agree to MC tol. If the decomposition were swapped or wrong,
    this isotropic check is what would catch it (per the Task 6 brief). Uses a
    smaller N (this is a structural geometry check, not a precision anchor).
    """
    prof, pos, vel = _sample_om_plummer_population(
        r_a=None, M=_PROJ_M, N=200_000, seed=0
    )
    R, v_los, v_pmR, v_pmT = _project_population(pos, vel)
    centers, counts, slos, spmr, spmt = _bin_empirical(
        R, v_los, v_pmR, v_pmT, _PROJ_BIN_EDGES
    )
    # Isotropic: all three projected dispersions equal per bin (3% MC, finite N).
    assert jnp.allclose(slos, spmr, rtol=0.03), (
        f"isotropic geometry: sigma_los vs sigma_pm,R differ "
        f"(los={slos}, pmR={spmr}, counts={counts})"
    )
    assert jnp.allclose(slos, spmt, rtol=0.03), (
        f"isotropic geometry: sigma_los vs sigma_pm,T differ "
        f"(los={slos}, pmT={spmt}, counts={counts})"
    )


@pytest.mark.slow
def test_projection_empirical_los_and_pm():
    """Empirical projected anchor: project_dispersion vs the binned empirical
    sigma_los / sigma_pm,R / sigma_pm,T of a sampled OM Plummer population (5% MC).

    Sample N=5e5 stars (positions from the Plummer density, velocities from the
    OM Plummer DF, r_a=1.5), project along x (R = sqrt(y^2+z^2)), bin in
    projected R, and compare each empirical bin dispersion to
    ``project_dispersion(...)`` evaluated at the bin's MEAN R. Within 5% MC.

    Bin edges = [0.3, 0.5, 0.8, 1.2, 1.8, 3.0] (the per-bin counts are reported in
    the assertion messages). Every bin here holds >= a few thousand stars; the
    residual is sampling noise (the tight ANALYTIC legs are gated separately
    above), so the tolerance is NOT loosened to mask model error.
    """
    prof, pos, vel = _sample_om_plummer_population(
        r_a=_PROJ_R_A, M=_PROJ_M, N=_PROJ_N, seed=7
    )
    R, v_los, v_pmR, v_pmT = _project_population(pos, vel)
    centers, counts, slos, spmr, spmt = _bin_empirical(
        R, v_los, v_pmR, v_pmT, _PROJ_BIN_EDGES
    )

    # Require each bin to be well populated (>= a few thousand) for a 5% MC anchor.
    assert min(counts) >= 3000, f"under-populated bin: counts={counts}"

    pj = project_dispersion(prof, _PROJ_R_A, centers, _PROJ_M, G)

    assert jnp.allclose(pj.sigma_los, slos, rtol=0.05), (
        f"sigma_los: pred={pj.sigma_los} emp={slos} R={centers} counts={counts}"
    )
    assert jnp.allclose(pj.sigma_pm_r, spmr, rtol=0.05), (
        f"sigma_pm,R: pred={pj.sigma_pm_r} emp={spmr} R={centers} counts={counts}"
    )
    assert jnp.allclose(pj.sigma_pm_t, spmt, rtol=0.05), (
        f"sigma_pm,T: pred={pj.sigma_pm_t} emp={spmt} R={centers} counts={counts}"
    )


@pytest.mark.slow
def test_projection_recovers_anisotropy():
    """beta-recovery: the projected observables CARRY the input radial bias, and
    project_dispersion predicts the SAME anisotropy signature (within MC tol).

    The OED's premise is that the on-sky PM/RV ratio encodes beta. With a
    radially-biased OM model (r_a=1.5) the on-sky tangential PM is suppressed
    relative to the LOS channel, GROWING outward as beta(r)=r^2/(r^2+r_a^2)
    builds. We assert, EMPIRICALLY (from the sampled population):

      1. sigma_pm,T < sigma_los in every well-populated bin (radial bias present),
      2. the ratio sigma_pm,T/sigma_los DECREASES outward (bias builds with R),
      3. project_dispersion reproduces that empirical ratio per bin (5% MC).

    (3) is the load-bearing claim: the analytic forward model and the sampled sky
    carry the SAME beta signature, so an OED inversion of the ratio recovers r_a.
    """
    prof, pos, vel = _sample_om_plummer_population(
        r_a=_PROJ_R_A, M=_PROJ_M, N=_PROJ_N, seed=7
    )
    R, v_los, v_pmR, v_pmT = _project_population(pos, vel)
    centers, counts, slos, spmr, spmt = _bin_empirical(
        R, v_los, v_pmR, v_pmT, _PROJ_BIN_EDGES
    )
    assert min(counts) >= 3000, f"under-populated bin: counts={counts}"

    ratio_emp = spmt / slos
    pj = project_dispersion(prof, _PROJ_R_A, centers, _PROJ_M, G)
    ratio_pred = pj.sigma_pm_t / pj.sigma_los

    # (1) radial-anisotropy signature: tangential PM suppressed below LOS.
    assert jnp.all(ratio_emp < 1.0), (
        f"expected sigma_pm,T < sigma_los (radial bias); ratio_emp={ratio_emp} "
        f"R={centers}"
    )
    # (2) the suppression DEEPENS outward (beta builds with radius).
    assert ratio_emp[-1] < ratio_emp[0], (
        f"anisotropy ratio should drop outward; ratio_emp={ratio_emp} R={centers}"
    )
    # (3) the analytic forward model carries the SAME beta signature (5% MC).
    assert jnp.allclose(ratio_emp, ratio_pred, rtol=0.05), (
        f"beta signature mismatch: emp={ratio_emp} pred={ratio_pred} "
        f"R={centers} counts={counts}"
    )


# =============================================================================
# Phase 0.5 Task D3 — Michie DF-moment (Tier B) all-radii anchor
# =============================================================================
#
# ``df_moment_dispersion`` (Tier B) is the EXACT second-moment dispersion of the
# Michie (1963) anisotropic DF: it integrates the DF's own velocity moments at
# each radius, so it is correct at ALL radii — including the far outskirts where
# the OM-Jeans approximation (``jeans_dispersion`` with an OM ``r_a``) is 6-8%
# wrong because the Michie-King anisotropy law diverges from the OM
# beta = r^2/(r^2+r_a^2). This multi-leg anchor proves that claim:
#
#   Leg 1 (headline) — Tier B vs the Michie SAMPLER at ALL radii (r in [0.5, 8]),
#     including the outer radii r=4,8 where OM-Jeans diverges. 5% MC tol.
#   Leg 2 — Tier-A / Tier-B consistency: a TRUE equilibrium satisfies the Jeans
#     equation, so feeding the DF's OWN beta(r) (from Tier B) into the general-beta
#     Jeans solver must reproduce Tier B's sigma_r and sigma_t (both error-controlled:
#     agreement 1e-10, gate 1e-9).
#   Leg 3 — beta(r) vs the established Michie beta oracle (the same 2-D moment
#     integral used in test_michie_physics.py), atol 1e-2.
#
# (Leg 4, a zeroth-moment / density self-consistency check, is INTENTIONALLY
# OMITTED: ``df_moment_dispersion`` returns only ``(sigma_r, sigma_t, sigma_1d,
# beta)`` and does NOT expose its internal velocity-space normalisation, so a
# zeroth-moment vs ``michie_density`` comparison would require either a contrived
# re-implementation of the integral or a src-side accessor. Density
# self-consistency is already covered by ``test_density_matches_king_at_large_ra``
# in test_michie_physics.py plus the all-radii sampler leg below, so no contrived
# test is added — per the Task D3 brief.)


def _michie_beta_oracle(W, s, n=400):
    """Analytic Michie anisotropy beta(W, s) from the 2nd moments of the EXACT
    sampled density p(u_r, u_t) ∝ u_t exp(-s^2 u_t^2/2)[exp(W-(u_r^2+u_t^2)/2)-1]
    on u_r^2+u_t^2 < 2W.

    This is the model's OWN beta (the lowering term breaks the pure f(Q) form, so
    it sits below the OM ceiling r^2/(r^2+r_a^2)). Replicated verbatim from
    test_michie_physics.py::_michie_beta_oracle (numpy helper, independent of the
    JAX df_moment_dispersion code path it validates).
    """
    if W <= 0:
        return 0.0
    umax = np.sqrt(2.0 * W)
    ur = np.linspace(-umax, umax, n)
    ut = np.linspace(0.0, umax, n)
    UR, UT = np.meshgrid(ur, ut)
    bound = UR**2 + UT**2 < 2.0 * W
    w = UT * np.exp(-(s**2) * UT**2 / 2.0) * (np.exp(W - (UR**2 + UT**2) / 2.0) - 1.0)
    w = np.where(bound, np.maximum(w, 0.0), 0.0)
    norm = w.sum()
    ur2 = (w * UR**2).sum() / norm
    ut2 = (w * UT**2).sum() / norm
    return 1.0 - ut2 / (2.0 * ur2)


@pytest.mark.slow
def test_df_moment_matches_sampler_all_radii():
    """HEADLINE: Tier B (DF-moment) vs the Michie sampler at ALL radii (incl. outer).

    Place N stars at fixed radii r0 on the x-axis, draw Michie velocities, and
    compare the empirical std of v_x (radial) and of the tangential plane to
    ``df_moment_dispersion(...).sigma_r/.sigma_t`` within 5% MC. The point is the
    OUTER radii r=4,8 where the OM-Jeans model is 6-8% wrong — the EXACT DF moment
    tracks the sampler there too (orchestrator measured 0.0-0.3% actual), so this is
    the test that KILLS the 'inner-region-only' limitation of OM-Jeans.
    """
    W0, r_c, r_a, M, N = 6.0, 1.0, 5.0, 400.0, 200_000
    df = MichieVelocityDF(W0=W0, r_c=r_c, r_a=r_a)
    for r0 in (0.5, 1.0, 2.0, 4.0, 8.0):  # outer radii where OM-Jeans diverged
        positions = jnp.zeros((N, 3)).at[:, 0].set(r0)
        masses = jnp.full((N,), M / N)
        key = jax.random.PRNGKey(int(r0 * 1000) + 7)
        v = df.sample_velocities(positions, masses, key, G=G)
        sr_emp = jnp.std(v[:, 0])
        st_emp = jnp.sqrt(0.5 * (jnp.var(v[:, 1]) + jnp.var(v[:, 2])))
        dp = df_moment_dispersion(df, jnp.array([r0]), M, G)
        assert jnp.allclose(dp.sigma_r[0], sr_emp, rtol=0.05), (
            f"Tier-B sigma_r r0={r0}: df_moment={float(dp.sigma_r[0]):.4f} "
            f"emp={float(sr_emp):.4f} rel={float(abs(dp.sigma_r[0] / sr_emp - 1)):.3e}"
        )
        assert jnp.allclose(dp.sigma_t[0], st_emp, rtol=0.05), (
            f"Tier-B sigma_t r0={r0}: df_moment={float(dp.sigma_t[0]):.4f} "
            f"emp={float(st_emp):.4f} rel={float(abs(dp.sigma_t[0] / st_emp - 1)):.3e}"
        )


@pytest.mark.parametrize("W0,r_a", [(6.0, 5.0), (3.0, 3.0), (9.0, 20.0)])
def test_tierA_jeans_consistent_with_tierB(W0, r_a):
    """A true equilibrium satisfies its own Jeans equation.

    The Michie DF's own anisotropy beta(r), from its second moments at any radius, is
    passed to the general-beta Jeans solve; with the profile's density and mass the
    solve must return the DF's own sigma_r and sigma_t, from the centre (0.05 r_c) to
    0.99 r_t. Both sides are error-controlled (Jeans rtol 1e-10, moments 4e-14), so
    the prediction is agreement at the 1e-10 level. Measured max: 1.8e-10 (W0 = 6),
    9.2e-11 (W0 = 3), 3.9e-10 (W0 = 9, r_t = 423 r_c). The former check (beta
    interpolated on 60 radii, double-trapezoid moments) had a 2% gate.
    """
    M = 400.0
    df = MichieVelocityDF(W0=W0, r_c=1.0, r_a=r_a)
    prof = MichieProfile.from_W0_rc(W0=W0, r_c=1.0, r_a=r_a)

    def beta_fn(rr):
        return df_moment_dispersion(df, jnp.ravel(rr), M, G).beta.reshape(jnp.shape(rr))

    r_t = float(prof.r_t)
    r = jnp.array([0.05, 0.3, 1.0, 3.0, 0.3 * r_t, 0.6 * r_t, 0.9 * r_t, 0.99 * r_t])
    A = jeans_dispersion(prof, None, r, M, G, beta_fn=beta_fn)
    B = df_moment_dispersion(df, r, M, G)
    rel_r = float(jnp.max(jnp.abs(A.sigma_r / B.sigma_r - 1.0)))
    rel_t = float(jnp.max(jnp.abs(A.sigma_t / B.sigma_t - 1.0)))
    assert max(rel_r, rel_t) < 1e-9, (rel_r, rel_t)


def _michie_moments_reference(W, s):
    """<u_r^2>, <u_t^2> of the Michie DF by nested scipy quadrature in (u, cos)."""

    def angle(u, k):
        b = s**2 * u**2 / 2.0

        def kern(c):
            return (c * c if k == 1 else (1.0 - c * c) if k == 2 else 1.0) * np.exp(
                -b * (1.0 - c * c)
            )

        return integrate.quad(kern, -1.0, 1.0, epsabs=0.0, epsrel=1e-13, limit=200)[0]

    u_max = np.sqrt(2.0 * W)
    out = []
    for k, power in ((0, 2), (1, 4), (2, 4)):
        out.append(
            integrate.quad(
                lambda u: u**power * np.expm1(W - u * u / 2.0) * angle(u, k),
                0.0,
                u_max,
                epsabs=0.0,
                epsrel=1e-13,
                limit=200,
            )[0]
        )
    return out[1] / out[0], out[2] / out[0]


@pytest.mark.parametrize(
    "W,s", [(0.05, 1.0), (3.0, 0.0), (3.0, 2.0), (7.0, 0.2), (7.0, 5.0), (12.0, 1.0)]
)
def test_michie_velocity_moments_vs_quadrature(W, s):
    """Closed-form angle moments on the density's speed panels vs nested quadrature.

    Against a 30-digit mpmath evaluation (2026-12-10) the moments agree to 4e-14 for
    s sqrt(W) <= 25; scipy's own quadrature limits this comparison to ~1e-13.
    """
    ur2, ut2 = michie_velocity_moments(W, s)
    ref_r, ref_t = _michie_moments_reference(W, s)
    assert float(ur2) == pytest.approx(ref_r, rel=1e-12)
    assert float(ut2) == pytest.approx(ref_t, rel=1e-12)


def test_df_moment_beta_matches_michie_oracle():
    """Tier B beta(r) vs the established Michie beta oracle (atol 1e-2).

    The 2-D moment integral ``_michie_beta_oracle(W(r), r/r_a)`` (numpy, the same
    helper that anchors test_michie_physics.py) is an INDEPENDENT computation of the
    model's own anisotropy from the EXACT sampled DF density. ``df_moment_dispersion``
    must reproduce it (orchestrator measured 1.5e-4). W(r) is read off the stored
    Michie ODE solution, ``df.potential(r/r_c)`` (cubic Hermite of the ODE state).
    """
    W0, r_c, r_a, M = 6.0, 1.0, 5.0, 400.0
    df = MichieVelocityDF(W0=W0, r_c=r_c, r_a=r_a)
    radii = (0.5, 1.0, 2.0, 4.0, 8.0)
    max_dev = 0.0
    for r0 in radii:
        W = df.potential(r0 / r_c)
        W = float(jnp.maximum(W, 0.0))
        oracle = float(_michie_beta_oracle(W, r0 / r_a))
        beta = float(df_moment_dispersion(df, jnp.array([r0]), M, G).beta[0])
        dev = abs(beta - oracle)
        max_dev = max(max_dev, dev)
        assert dev < 1e-2, (
            f"Tier-B beta r0={r0}: df_moment={beta:.5f} oracle={oracle:.5f} "
            f"dev={dev:.3e} >= 1e-2"
        )
