"""Gieles & Zocchi (2015) LIMEPY with the Gieles & Zocchi (2018) erratum: registered
expressions versus independent quadrature, the registered King (1966) corner, an
independent integration of the registered Poisson equation, and production.

Every registered expression was read from the rendered PDF pages (printed pp.577-580,
585; erratum p.3997). E_gamma, 1F1 and Gamma in the registered expressions are named
functions; here they are bound to mpmath (E_gamma from the regularized incomplete gamma),
and the registered integral form of Eq.2 is itself checked against that binding.
"""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation
from scipy.integrate import solve_ivp
from scipy.special import gammainc

from progenax.profiles.limepy import (
    LIMEPYProfile,
    _limepy_poisson_rhs_iso,
    limepy_density_aniso_hat,
    limepy_density_hat,
    lowered_exponential,
)
from progenax.profiles.limepy_multimass import (
    _alpha_map,
    _coupled_rhs,
    _realized_fractions,
    _unnormalized_sources,
    solve_multimass_limepy,
)
from progenax.registry import registry_root

SRC, ERR = "gieles2015", "gieles2018erratum"
LIB = Path("/Users/anna/brain/knowledge/library")
mp.mp.dps = 25


def eq(eid, src=SRC):
    return build_equation(load_source(registry_root(), src), eid)


def E_gamma(a, x):
    """Lowered exponential, Eq.2, from mpmath's regularized incomplete gamma."""
    a, x = mp.mpf(a), mp.mpf(x)
    if x <= 0:
        return mp.mpf(0)
    if a == 0:
        return mp.exp(x)
    return mp.exp(x) * mp.gammainc(a, 0, x, regularized=True)


NAMES = {"E_gamma": E_gamma, "hyp1f1": mp.hyp1f1, "Gamma": mp.gamma}


def fn(e, *names):
    return sp.lambdify(
        [e.symbols[n] for n in names], e.expression, modules=[NAMES, "mpmath"]
    )


def test_sources_are_pinned():
    for src, prefix, pdf in [
        (SRC, "e96cdb08", "gieles2015.pdf"),
        (ERR, "7d22fb8c", "gieles2018erratum.pdf"),
    ]:
        s = load_source(registry_root(), src).source
        assert s.verification == "cross-verified" and s.pdf_sha256.startswith(prefix)
        if (LIB / pdf).exists():
            assert hashlib.sha256((LIB / pdf).read_bytes()).hexdigest() == s.pdf_sha256


def test_registry_links_resolve():
    from jaxstro.registry.links import _link_failures, load_registry

    failures = [
        f for f in _link_failures(load_registry(registry_root())) if "gieles" in f
    ]
    assert failures == []


# ---------------------------------------------------------------- Eq.2 and its corners
@pytest.mark.parametrize("a,x", [(0.5, 0.3), (1.0, 2.0), (2.5, 7.0), (5.0, 1.5)])
def test_registered_eq2_integral_form_is_regularized_gamma(a, x):
    e = eq("EQ-GZ15-LOWERED-EXPONENTIAL")
    sub = {
        e.symbols["a_gz"]: sp.Rational(str(a)),
        e.symbols["x_gz"]: sp.Rational(str(x)),
    }
    got = mp.mpf(str(e.expression.subs(sub).doit().evalf(25)))
    assert float(got / E_gamma(a, x) - 1) == pytest.approx(0.0, abs=1e-15)


def test_footnote2_king_and_wilson_corners():
    """Footnote 2, p.577: E_gamma(1,x)=e^x-1, E_gamma(2,x)=e^x-1-x."""
    for x in (0.2, 3.0, 11.0):
        assert float(E_gamma(1, x) - (mp.exp(x) - 1)) == pytest.approx(0, abs=1e-15)
        assert float(E_gamma(2, x) / (mp.exp(x) - 1 - x) - 1) == pytest.approx(
            0, abs=1e-18
        )
    assert float(fn(eq("EQ-GZ15-LOWERED-EXPONENTIAL-A0"), "x_gz")(1.7)) == float(
        mp.exp(1.7)
    )


@pytest.mark.parametrize("a", [0.0, 0.5, 1.0, 1.5, 2.5, 3.7, 6.0])
@pytest.mark.parametrize("W", [0.01, 0.4, 3.0, 9.0, 30.0])
def test_production_lowered_exponential_is_registered_eq2(a, W):
    got = float(lowered_exponential(jnp.asarray(a), jnp.asarray(W)))
    assert got == pytest.approx(float(E_gamma(a, W)), rel=1e-13)
    assert float(lowered_exponential(jnp.asarray(a), jnp.asarray(-0.5))) == 0.0


def test_limits_eq19_and_eq23():
    small, large = eq("EQ-GZ15-LIMIT-SMALL-PHI"), eq("EQ-GZ15-LIMIT-LARGE-PHI")
    f19 = fn(small, "a_gz", "phihat_gz")
    for a in (0.5, 2.5, 4.0):
        x = mp.mpf("1e-8")
        assert float(E_gamma(a, x) / f19(a, x) - 1) == pytest.approx(0, abs=1e-7)
    f23 = fn(large, "phihat_gz")
    assert float(E_gamma(2.5, 60) / f23(60) - 1) == pytest.approx(0, abs=1e-20)


# ---------------------------------------------------------------- DF and densities
def test_df_at_g1_isotropic_is_king1966_eq7():
    """Independent corner: with s=1, phi(r_t)=0, phi=-W, the g=1 isotropic LIMEPY DF
    is proportional to the registered King (1966) Eq.7 DF (j^2=1/2s^2, V=-s^2 W)."""
    df = eq("EQ-GZ15-DF")
    f = fn(df, "A_gz", "J2_gz", "ra_gz", "s_gz", "g_gz", "E_gz", "phit_gz")
    king = build_equation(
        load_source(registry_root(), "king1966structure"), "EQ-KING-DF"
    )
    fk = sp.lambdify(
        [
            king.symbols[n]
            for n in ("k_kg", "j2_kg", "V_kg", "V0_kg", "v_speed", "ve2_kg")
        ],
        king.expression,
        modules="mpmath",
    )
    W0, ratios = 7.0, []
    for W in (0.3, 2.0, 6.5):
        for v in (0.1, 0.5, 0.9):
            v = v * mp.sqrt(2 * W)
            lim = f(1, 0, 1, 1, 1, v**2 / 2 - W, 0)
            kg = fk(1, mp.mpf(1) / 2, -W, -W0, v, 2 * W)
            ratios.append(lim / kg)
    assert max(ratios) / min(ratios) - 1 == pytest.approx(0, abs=1e-15)
    assert float(ratios[0]) == pytest.approx(float(mp.exp(W0)), rel=1e-15)


@pytest.mark.parametrize("g", [0.0, 1.0, 1.5])
@pytest.mark.parametrize("W", [0.5, 4.0])
def test_density_eq6_eq8_by_direct_velocity_quadrature(g, W):
    """rho=int 4 pi v^2 f dv (Eq.4) with the registered DF equals Eq.6 with Eq.8; g=0 is
    the Woolley branch (no Woolley paper held, so this is the only g=0 check)."""
    f = fn(
        eq("EQ-GZ15-DF"), "A_gz", "J2_gz", "ra_gz", "s_gz", "g_gz", "E_gz", "phit_gz"
    )
    s, A = mp.mpf("1.3"), mp.mpf("0.7")
    direct = mp.quad(
        lambda v: 4 * mp.pi * v**2 * f(A, 0, 1, s, g, v**2 / 2 - s**2 * W, 0),
        [0, s * mp.sqrt(2 * W)],
    )
    irho = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")(g, W)
    rho = fn(eq("EQ-GZ15-DENSITY"), "s_gz", "A_gz", "Irho_gz")(s, A, irho)
    assert float(direct / rho - 1) == pytest.approx(0, abs=1e-14)
    a = fn(eq("EQ-GZ15-NORMALIZATION"), "rho0_gz", "s_gz", "Irho0_gz")(rho, s, irho)
    assert float(a / A - 1) == pytest.approx(0, abs=1e-20)


@pytest.mark.parametrize("g", [0.5, 1.5, 2.7])
def test_eq8_eq9_convolution_equals_closed_form(g):
    phi = mp.mpf("3.3")
    conv8 = (
        2
        / mp.sqrt(mp.pi)
        * mp.quad(lambda k: mp.sqrt(k) * E_gamma(g, phi - k), [0, phi])
    )
    conv8_reg = fn(eq("EQ-GZ15-IRHO-INTEGRAL"), "g_gz", "phihat_gz")
    assert float(conv8 / fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")(g, phi) - 1) == (
        pytest.approx(0, abs=1e-14)
    )
    conv9 = (
        4 / mp.sqrt(mp.pi) * mp.quad(lambda k: k**1.5 * E_gamma(g, phi - k), [0, phi])
    )
    assert float(
        conv9 / fn(eq("EQ-GZ15-IRHOSIG2"), "g_gz", "phihat_gz")(g, phi) - 1
    ) == (pytest.approx(0, abs=1e-14))
    assert (
        conv8_reg is not None
    )  # the registered convolution form parses and lambdifies


@pytest.mark.parametrize("g", [0.0, 1.0, 1.5, 2.5])
@pytest.mark.parametrize("W", [1e-3, 0.7, 5.0, 12.0])
def test_production_isotropic_density_is_eq8_and_king_corner(g, W):
    got = float(limepy_density_hat(jnp.asarray(W), jnp.asarray(g)))
    ref = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")(g, W)
    assert got == pytest.approx(float(ref), rel=1e-13)
    if g == 1.0:
        king = build_equation(
            load_source(registry_root(), "king1966structure"), "EQ-KING-DENSITY-SHAPE"
        )
        psi = mp.exp(W) * mp.quad(lambda t: mp.exp(-t) * t**1.5, [0, W])
        assert float(king.expression.subs(king.symbols["W_kg"], W).evalf(20)) == (
            pytest.approx(float(psi), rel=1e-15)
        )
        assert float(mp.gamma(2.5) * ref / psi - 1) == pytest.approx(0, abs=1e-15)


@pytest.mark.parametrize("g,phi,p", [(0.5, 2.0, 0.6), (1.0, 6.0, 1.5), (2.3, 0.8, 3.0)])
def test_eq11_closed_form_equals_eq10_double_integral(g, phi, p):
    closed = fn(eq("EQ-GZ15-IRHO-ANISO"), "g_gz", "phihat_gz", "phat_gz")(g, phi, p)
    phi, p = mp.mpf(phi), mp.mpf(p)
    double = (
        2
        / mp.sqrt(mp.pi)
        * mp.quad(
            lambda k: (
                mp.sqrt(k)
                * E_gamma(g, phi - k)
                * mp.quad(lambda t: mp.exp(k * p**2 * (t**2 - 1)), [0, 1])
            ),
            [0, phi],
        )
    )
    assert float(closed / double - 1) == pytest.approx(0, abs=1e-12)


def test_eq11_isotropic_limit_ra_to_infinity():
    f11 = fn(eq("EQ-GZ15-IRHO-ANISO"), "g_gz", "phihat_gz", "phat_gz")
    f8 = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")
    for g, phi in [(0.4, 1.0), (1.7, 8.0)]:
        assert float(f11(g, phi, mp.mpf("1e-9")) / f8(g, phi) - 1) == pytest.approx(
            0, abs=1e-15
        )
    # production at p -> 0 is sqrt(2 pi) times the isotropic integral
    got = float(
        limepy_density_aniso_hat(jnp.asarray(4.0), jnp.asarray(1e-9), jnp.asarray(1.7))
    )
    assert got / float(mp.sqrt(2 * mp.pi) * f8(1.7, 4.0)) == pytest.approx(
        1.0, rel=1e-13
    )


@pytest.mark.parametrize(
    "g,W,p", [(0.3, 0.05, 0.2), (1.0, 3.0, 1.0), (1.5, 7.0, 2.5), (2.5, 12.0, 5.0)]
)
def test_production_anisotropic_density_is_sqrt2pi_eq11(g, W, p):
    ref = mp.sqrt(2 * mp.pi) * fn(
        eq("EQ-GZ15-IRHO-ANISO"), "g_gz", "phihat_gz", "phat_gz"
    )(g, W, p)
    got = float(
        limepy_density_aniso_hat(jnp.asarray(W), jnp.asarray(p), jnp.asarray(g))
    )
    assert got == pytest.approx(float(ref), rel=1e-12)


# ---------------------------------------------------------------- Poisson, r_t
def test_eq5_follows_from_eq3_with_king_radius():
    r, rs, s, G, rho0, phit = sp.symbols("r r_s s G rho0 phit", positive=True)
    phi = sp.Function("phi")(r)
    rhohat = sp.Function("q")(r)
    d2phi = 4 * sp.pi * G * rho0 * rhohat - 2 / r * sp.diff(phi, r)  # Eq.3
    phihat = (phit - phi) / s**2  # Sec.2.1.2
    d2hat = sp.diff(phihat, r, 2).subs(sp.diff(phi, r, 2), d2phi) * rs**2
    poisson = eq("EQ-GZ15-POISSON")
    rhs = poisson.expression.subs(
        {
            poisson.symbols["rhohat_gz"]: rhohat,
            poisson.symbols["dphihat_gz"]: rs * sp.diff(phihat, r),
            poisson.symbols["rhat_gz"]: r / rs,
        }
    )
    kr = eq("EQ-GZ15-KING-RADIUS")
    rs_reg = kr.expression.subs(
        {kr.symbols["s_gz"]: s, kr.symbols["G"]: G, kr.symbols["rho0_gz"]: rho0}
    )
    assert sp.simplify((d2hat - rhs).subs(rs, rs_reg)) == 0


@pytest.mark.parametrize(
    "xi,W,dW,W0,g", [(0.4, 4.1, -1.0, 5.0, 1.5), (3.0, 0.6, -0.4, 7.0, 0.5)]
)
def test_production_poisson_rhs_is_eq5(xi, W, dW, W0, g):
    got = _limepy_poisson_rhs_iso(
        jnp.asarray(xi), jnp.array([W, dW]), (jnp.asarray(W0), jnp.asarray(g))
    )
    f8 = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")
    ref = fn(eq("EQ-GZ15-POISSON"), "rhohat_gz", "dphihat_gz", "rhat_gz")(
        f8(g, W) / f8(g, W0), dW, xi
    )
    assert float(got[1]) == pytest.approx(float(ref), rel=1e-12)


@pytest.mark.parametrize("W0,g", [(5.0, 1.5), (7.0, 0.5)])
def test_truncation_radius_against_independent_integration(W0, g):
    """r_t: zero of phi_hat (Sec.2.1.2). An independent scipy DOP853 integration of the
    registered Eq.5 with rho_hat=E_gamma(g+3/2,W)/E_gamma(g+3/2,W0) from scipy.special
    gives xi_t and mu=-xi_t^2 W'(xi_t)/9; production agrees to 1e-8."""
    a = g + 1.5
    I0 = np.exp(W0) * gammainc(a, W0)

    def rhs(x, y):
        W, dW = y
        rho = np.exp(W) * gammainc(a, W) / I0 if W > 0 else 0.0
        return [dW, -9 * rho - 2 * dW / x]

    x0 = 1e-6
    hit = lambda x, y: y[0]  # noqa: E731
    hit.terminal, hit.direction = True, -1
    sol = solve_ivp(
        rhs,
        [x0, 1e5],
        [W0 - 1.5 * x0**2, -3 * x0],
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
        events=hit,
    )
    xi_t = sol.t_events[0][0]
    mu = -(xi_t**2) * sol.y_events[0][0][1] / 9
    prof = LIMEPYProfile.from_W0_rc(W0, g, 1.0)
    assert float(prof.solution.xi_t) == pytest.approx(xi_t, rel=1e-8)
    assert float(prof.solution.mu) == pytest.approx(mu, rel=1e-8)
    assert float(prof.potential(jnp.asarray(xi_t))) == pytest.approx(0.0, abs=1e-8)


# ---------------------------------------------------------------- erratum Eqs.20, 21, 41
def test_erratum_eq20_eq21_follow_from_eq8_eq9_and_eq19():
    g, phi, phi0 = (
        eq("EQ-GZ18-LIMIT-RHOHAT", ERR).symbols[n]
        for n in ("g_gz", "phihat_gz", "phihat0_gz")
    )
    Eg, Gam = sp.Function("E_gamma"), sp.Function("Gamma")
    lim19 = eq("EQ-GZ15-LIMIT-SMALL-PHI")
    small = lambda a: lim19.expression.subs(  # noqa: E731
        {lim19.symbols["a_gz"]: a, lim19.symbols["phihat_gz"]: phi}
    )
    rhohat = small(g + sp.Rational(3, 2)) / Eg(g + sp.Rational(3, 2), phi0)
    rhosig = 3 * small(g + sp.Rational(5, 2)) / Eg(g + sp.Rational(3, 2), phi0)
    assert sp.simplify(rhohat - eq("EQ-GZ18-LIMIT-RHOHAT", ERR).expression) == 0
    assert sp.simplify(rhosig - eq("EQ-GZ18-LIMIT-RHOSIG2", ERR).expression) == 0
    assert Gam(g + sp.Rational(5, 2)) in eq(
        "EQ-GZ18-LIMIT-RHOHAT", ERR
    ).expression.atoms(sp.Function)


@pytest.mark.parametrize("g,W0", [(0.5, 4.0), (1.0, 7.0), (2.0, 9.0)])
def test_production_near_truncation_follows_erratum(g, W0):
    W = 1e-4
    f20 = fn(eq("EQ-GZ18-LIMIT-RHOHAT", ERR), "g_gz", "phihat_gz", "phihat0_gz")
    f21 = fn(eq("EQ-GZ18-LIMIT-RHOSIG2", ERR), "g_gz", "phihat_gz", "phihat0_gz")
    rho = float(
        limepy_density_hat(jnp.asarray(W), g) / limepy_density_hat(jnp.asarray(W0), g)
    )
    assert rho / float(f20(g, W, W0)) == pytest.approx(1.0, abs=2 * W)
    dens, kin = _unnormalized_sources(
        jnp.asarray(W), 0.0, jnp.ones(1), jnp.full(1, jnp.inf), jnp.asarray(g), False
    )
    rho0 = float(limepy_density_hat(jnp.asarray(W0), g))
    assert float(kin[0]) / rho0 / float(f21(g, W, W0)) == pytest.approx(1.0, abs=2 * W)
    # the printed 2015 Eq.20 (no E_gamma(g+3/2, phi0) denominator) misses by that factor
    assert rho / float(W ** (g + 1.5) / mp.gamma(g + 2.5)) == pytest.approx(
        1 / rho0, rel=2 * W
    )


def test_erratum_eq41_is_the_projected_radial_component():
    e = eq("EQ-GZ18-SIGMA-S", ERR)
    sr2, b, R, r = (e.symbols[n] for n in ("sigr2_gz", "beta_gz", "Rproj_gz", "r"))
    sigt2 = 2 * sr2 * (1 - b)  # Eq.32
    geometric = sr2 * R**2 / r**2 + sigt2 / 2 * (1 - R**2 / r**2)
    assert sp.simplify(e.expression - geometric) == 0


# ---------------------------------------------------------------- multimass
def _mbar_eq26(m, alpha):
    return np.sum(m * alpha) / np.sum(alpha)


def test_multimass_eq24_eq25_eq26_eq29_against_production():
    m = np.array([0.3, 0.8, 2.0])
    alpha = np.array([0.5, 0.3, 0.2])
    W0, g, delta, ra, eta = 5.0, 1.2, 0.5, 15.0, 0.3
    mu = m / _mbar_eq26(m, alpha)
    sol = solve_multimass_limepy(alpha, m, W0, g, delta, ra_hat=ra, eta=eta)
    sj = fn(eq("EQ-GZ15-VELOCITY-SCALE-J"), "s_gz", "muj_gz", "delta_gz")
    rescale_ref = np.array([float((1 / sj(1, x, delta)) ** 2) for x in mu])
    np.testing.assert_allclose(np.asarray(sol.rescale_j), rescale_ref, rtol=1e-14)
    raj = fn(eq("EQ-GZ15-ANISO-RADIUS-J"), "rahat_gz", "muj_gz", "eta_gz")
    np.testing.assert_allclose(
        np.asarray(sol.ra_hat_j), [float(raj(ra, x, eta)) for x in mu], rtol=1e-14
    )
    # Eq.29 with the anisotropic I^rho of Eq.11 at p_hat=xi/r_hat_a,j
    f11 = fn(eq("EQ-GZ15-IRHO-ANISO"), "g_gz", "phihat_gz", "phat_gz")
    f8 = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")
    xi = 2.0
    W = float(sol.potential(jnp.asarray(xi)))
    got = np.asarray(sol.density_components(jnp.asarray([xi])))[0]
    for j in range(3):
        k = rescale_ref[j]
        ref = f11(g, k * W, xi / raj(ra, mu[j], eta)) / f8(g, k * W0)
        assert got[j] == pytest.approx(float(ref), rel=1e-10)


def test_multimass_isotropic_eq29_and_eq27_rhs():
    m = np.array([0.5, 1.5])
    alpha = np.array([0.7, 0.3])
    W0, g, delta = 6.0, 1.0, 0.5
    sol = solve_multimass_limepy(alpha, m, W0, g, delta)
    f8 = fn(eq("EQ-GZ15-IRHO"), "g_gz", "phihat_gz")
    k = (m / _mbar_eq26(m, alpha)) ** (2 * delta)
    xi, dW = 1.3, -0.9
    W = float(sol.potential(jnp.asarray(xi)))
    rho = [f8(g, kj * W) / f8(g, kj * W0) for kj in k]
    got = np.asarray(sol.density_components(jnp.asarray([xi])))[0]
    np.testing.assert_allclose(got, np.array(rho, float), rtol=1e-12)
    # Eq.27 right-hand side (Eq.5 with sum_j alpha_j rho_hat_j)
    args = (jnp.asarray(alpha), sol.rescale_j, sol.ra_hat_j, sol.g, sol.rho0_j, None)
    y = jnp.concatenate([jnp.array([W, dW]), jnp.zeros(8)])
    d2 = float(_coupled_rhs(jnp.asarray(xi), y, args, is_aniso=False)[1])
    ref = fn(eq("EQ-GZ15-POISSON"), "rhohat_gz", "dphihat_gz", "rhat_gz")(
        sum(a * r for a, r in zip(alpha, rho)), dW, xi
    )
    assert d2 == pytest.approx(float(ref), rel=1e-12)


def test_relative_central_densities_follow_eqs26_and_28():
    """Relative central densities give Eq. 26's mean mass and Eq. 28's fractions."""
    m, delta = np.array([0.5, 1.5]), 0.5
    alpha = np.array([0.9, 0.3])  # relative rho_0j; sum 1.2
    sol = solve_multimass_limepy(alpha, m, 3.0, 1.0, delta)
    ref = solve_multimass_limepy(alpha / 1.2, m, 3.0, 1.0, delta)
    paper = (m / _mbar_eq26(m, alpha)) ** (2 * delta)
    np.testing.assert_allclose(np.asarray(sol.rescale_j), paper, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(sol.alpha_j), alpha / 1.2, rtol=1e-15)
    assert float(jnp.sum(sol.alpha_j)) == pytest.approx(1.0, abs=4e-16)
    np.testing.assert_allclose(float(sol.xi_t), float(ref.xi_t), rtol=1e-13)


def test_alpha_iteration_is_the_registered_sqrt_update():
    m = jnp.array([0.3, 1.0, 3.0])
    f_target = jnp.array([0.5, 0.35, 0.15])
    alpha = jnp.array([0.4, 0.4, 0.2])
    args = (5.0, 1.0, 0.5, None, 0.0, 1e-10)
    new = np.asarray(_alpha_map(alpha, m, f_target, *args))
    f_real = np.asarray(_realized_fractions(alpha, m, *args[:5], rtol=1e-10))
    upd = fn(eq("EQ-GZ15-ALPHA-UPDATE"), "alpha_gz", "Mj_gz", "Mjp_gz")
    total = 1.0e5  # arbitrary total mass: cancels in the renormalization
    raw = np.array(
        [
            float(upd(a, total * t, total * r))
            for a, t, r in zip(np.asarray(alpha), np.asarray(f_target), f_real)
        ]
    )
    np.testing.assert_allclose(new, raw / raw.sum(), rtol=1e-13)
