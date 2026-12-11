"""Michie (1963) anisotropic DF and the Michie-King composite versus independent quadrature
and the production Michie-King density, velocity moments and exact speed/angle draws.

The registered Michie DF (Eq.5.0) is NOT King's lowered form; the production model is the
composite exp(-J^2/2 r_a^2 sigma^2)[exp(E_rel/sigma^2)-1] (EQ-MICHIE-KING-DF-PRODUCTION),
so the production tests run against the composite, and the Michie-specific tests check the
registered Michie equations on their own terms.
"""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation
from scipy import integrate

from progenax.kinematics._speed_kernels import (
    _sample_costheta_given_u_uniform,
    sample_anisotropic_unit_speed,
)
from progenax.profiles.king import king_lowered_maxwellian_density
from progenax.profiles.michie import michie_density, michie_velocity_moments
from progenax.registry import registry_root

SRC = "michie1963highenergy"
PDF = Path("/Users/anna/brain/knowledge/library/michie1963highenergy.pdf")


def eq(eid):
    return build_equation(load_source(registry_root(), SRC), eid)


def composite_fn():
    """Registered composite DF as a numpy callable f(J2, r_a, sigma2, Erel)."""
    e = eq("EQ-MICHIE-KING-DF-PRODUCTION")
    return sp.lambdify(
        [e.symbols[n] for n in ("Jsq_ang", "r_a", "sigma2_mk", "Erel_mk")],
        e.expression,
        modules="numpy",
    )


def f_unit(f, W, s, u, c):
    """Registered composite at sigma=1, r_a=1, r=s, speed u, direction cosine c."""
    return f(s**2 * u**2 * (1.0 - c**2), 1.0, 1.0, W - u**2 / 2.0)


def test_source_is_pinned():
    source = load_source(registry_root(), SRC).source
    assert source.verification == "agent-verified"
    assert source.pdf_sha256.startswith("80d58253aa6fbfdae3410d69f9b52a1c")
    if PDF.exists():
        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == source.pdf_sha256


def test_michie_df_is_separable_with_gaussian_angular_momentum_factor():
    """Eq.5.0 / Eq.4.2: f(E,J^2)/f(E,0)=exp(-(m/m0) beta J^2), and its cutoff factor
    Q is 1 at E=0 and 0 at E=E_e (the boundary), with Q->1 as k->infinity."""
    df = eq("EQ-MICHIE-DF")
    s = df.symbols
    E, J2, k, X, Ee, mf, beta = (
        s[n]
        for n in (
            "E_mi",
            "Jsq_ang",
            "kappa_mi",
            "xe2_mi",
            "Ee_mi",
            "mfrac_mi",
            "beta_mi",
        )
    )
    ratio = df.expression.subs(J2, J2) / df.expression.subs(J2, 0)
    assert sp.simplify(ratio - sp.exp(-mf * beta * J2)) == 0
    Q = (1 - sp.exp(-k * X * (1 - E / Ee))) / (1 - sp.exp(-k * X))
    assert (
        sp.simplify(
            df.expression / (s["A_mi"] * sp.exp(-mf * (s["alpha_mi"] * E + beta * J2)))
            - Q
        )
        == 0
    )
    assert Q.subs(E, 0) == 1
    assert Q.subs(E, Ee) == 0
    assert sp.limit(Q.subs({X: 1, E: Ee / 2}), k, sp.oo) == 1
    # for small k, Q -> (1-E/Ee): linear, not King's exp(E)-1 form
    assert sp.simplify(sp.limit(Q, k, 0) - (1 - E / Ee)) == 0


def test_michie_energy_and_j2_definitions_and_k():
    e1, e2 = eq("EQ-MICHIE-ENERGY"), eq("EQ-MICHIE-J2")
    assert e1.expression.subs(
        {e1.symbols["v_speed"]: 3, e1.symbols["Phi_mi"]: 2}
    ) == sp.Rational(13, 2)
    r, v, mu = (e2.symbols[n] for n in ("r", "v_speed", "mu_cos"))
    # J^2 = r^2 v_t^2 with v_t = v sqrt(1-mu^2): radial orbit mu=+-1 has no angular momentum
    assert e2.expression.subs(mu, 1) == 0 and e2.expression.subs(mu, -1) == 0
    assert sp.simplify(e2.expression.subs(mu, 0) - r**2 * v**2) == 0
    k = eq("EQ-MICHIE-K")
    s = k.symbols
    beta0 = k.expression.subs(s["beta_mi"], 0)
    assert sp.simplify(sp.diff(beta0, s["mu_cos"])) == 0  # isotropic when beta=0
    # Michie p.138: the cutoff is sharper for more circular orbits (mu=0) than radial (mu=1)
    delta = k.expression.subs(s["mu_cos"], 0) - k.expression.subs(s["mu_cos"], 1)
    assert (
        sp.simplify(delta - 2 * s["mfrac_mi"] * s["beta_mi"] * s["r"] ** 2 / s["j2_mi"])
        == 0
    )


def test_composite_angular_factor_is_michie_factor_under_identification():
    """f_comp(J^2)/f_comp(0) equals the Eq.5.0 factor with (m/m0) beta = 1/(2 r_a^2 sigma^2)."""
    comp = eq("EQ-MICHIE-KING-DF-PRODUCTION")
    mich = eq("EQ-MICHIE-DF")
    J2 = comp.symbols["Jsq_ang"]
    ratio = comp.expression / comp.expression.subs(J2, 0)
    factor = sp.exp(-mich.symbols["mfrac_mi"] * mich.symbols["beta_mi"] * J2).subs(
        mich.symbols["mfrac_mi"] * mich.symbols["beta_mi"], 1
    )  # placeholder, replaced below
    mb = sp.Symbol("mb")
    michie_factor = sp.exp(-mb * J2)
    ident = {mb: 1 / (2 * comp.symbols["r_a"] ** 2 * comp.symbols["sigma2_mk"])}
    assert sp.simplify(ratio - michie_factor.subs(ident)) == 0
    # and the lowering is King's Eq.6 relative-energy form: exp(Erel/sigma^2)-1
    king = build_equation(
        load_source(registry_root(), "king1966structure"), "EQ-KING-DF-ENERGY"
    )
    Erel, sig2 = comp.symbols["Erel_mk"], comp.symbols["sigma2_mk"]
    lowering = comp.expression.subs(J2, 0)
    king_form = king.expression.subs(
        {
            king.symbols["E_kg"]: -Erel,
            king.symbols["j2_kg"]: 1 / (2 * sig2),
            king.symbols["V0_kg"]: 0,
            king.symbols["k_kg"]: 1,
        }
    )
    assert sp.simplify(lowering - king_form) == 0
    assert factor is not None


@pytest.mark.parametrize(
    "W,s",
    [
        (0.3, 0.0),
        (3.0, 0.0),
        (3.0, 0.5),
        (3.0, 2.0),
        (8.0, 1.0),
        (6.0, 7.0),
        (12.0, 0.2),
    ],
)
def test_michie_density_is_registered_composite_integral(W, s):
    """michie_density = (1/2 pi) int f d^3u over the bound ball (sigma=1): independent
    2-D quadrature of the registered composite."""
    f = composite_fn()
    umax = np.sqrt(2.0 * W)
    ref, err = integrate.dblquad(
        lambda c, u: u**2 * f_unit(f, W, s, u, c),
        0.0,
        umax,
        -1.0,
        1.0,
        epsabs=0.0,
        epsrel=1e-12,
    )
    got = float(michie_density(jnp.asarray(W), jnp.asarray(s)))
    assert got == pytest.approx(ref, rel=2e-12)


@pytest.mark.parametrize("W", [0.5, 3.0, 9.0])
def test_isotropic_limit_is_sqrt_2pi_times_king(W):
    """s=0: Michie-King density = sqrt(2 pi) times the King density (documented constant),
    since the composite's J^2 factor is 1 and the rest is King's lowered Maxwellian."""
    got = float(michie_density(jnp.asarray(W), jnp.asarray(0.0)))
    king = float(king_lowered_maxwellian_density(jnp.asarray(W)))
    assert got == pytest.approx(np.sqrt(2.0 * np.pi) * king, rel=1e-12)


@pytest.mark.parametrize("W,s", [(3.0, 0.5), (3.0, 2.0), (8.0, 1.0), (6.0, 7.0)])
def test_michie_velocity_moments_are_registered_composite_moments(W, s):
    """<u_r^2> and <u_t^2> (u_t^2 summed over both tangential components) from the
    registered composite; u_r=u c, u_t^2=u^2(1-c^2)."""
    f = composite_fn()
    umax = np.sqrt(2.0 * W)

    def moment(weight):
        val, _ = integrate.dblquad(
            lambda c, u: u**2 * f_unit(f, W, s, u, c) * weight(u, c),
            0.0,
            umax,
            -1.0,
            1.0,
            epsabs=0.0,
            epsrel=1e-12,
        )
        return val

    rho = moment(lambda u, c: 1.0)
    ur2 = moment(lambda u, c: u**2 * c**2) / rho
    ut2 = moment(lambda u, c: u**2 * (1 - c**2)) / rho
    got_r, got_t = (
        float(x) for x in michie_velocity_moments(jnp.asarray(W), jnp.asarray(s))
    )
    assert got_r == pytest.approx(ur2, rel=5e-11)
    assert got_t == pytest.approx(ut2, rel=5e-11)
    # radial anisotropy: beta=1-<u_t^2>/(2<u_r^2>) is positive and zero at the centre
    assert 1.0 - got_t / (2.0 * got_r) > 0.0


@pytest.mark.parametrize("W,s", [(3.0, 0.5), (3.0, 2.0), (8.0, 1.0)])
@pytest.mark.parametrize("u", [0.05, 0.4, 0.5, 0.93])
def test_anisotropic_speed_draw_inverts_registered_speed_marginal(W, s, u):
    """sample_anisotropic_unit_speed(u, W, None, s) inverts the CDF of
    u^2 int dc f_comp over the registered composite."""
    f = composite_fn()
    umax = np.sqrt(2.0 * W)

    def dens(v):
        return (
            v**2
            * integrate.quad(
                lambda c: f_unit(f, W, s, v, c), -1.0, 1.0, epsabs=0.0, epsrel=1e-13
            )[0]
        )

    total = integrate.quad(dens, 0.0, umax, epsabs=0.0, epsrel=1e-13)[0]
    v = float(
        sample_anisotropic_unit_speed(
            jnp.asarray(u), jnp.asarray(W), None, jnp.asarray(s)
        )
    )
    cdf = integrate.quad(dens, 0.0, v, epsabs=0.0, epsrel=1e-13)[0] / total
    assert cdf == pytest.approx(u, abs=5e-12)


@pytest.mark.parametrize("beta", [0.0, 0.3, 2.0, 12.0])
@pytest.mark.parametrize("u_ang", [0.01, 0.3, 0.5, 0.77, 0.99])
def test_angle_draw_inverts_registered_angular_weight(beta, u_ang):
    """cos(theta) | speed has weight exp(-beta(1-c^2)), beta = s^2 u^2/2: the registered
    composite at fixed speed. Pick s=1 and u=sqrt(2 beta)."""
    f = composite_fn()
    s = 1.0
    u_speed = np.sqrt(2.0 * beta)
    # W large enough that the speed is bound; the weight in c is independent of W
    W = 1.0 + u_speed**2

    def w(c):
        return f_unit(f, W, s, u_speed, c)

    total = integrate.quad(w, -1.0, 1.0, epsabs=0.0, epsrel=1e-13)[0]
    c = float(
        _sample_costheta_given_u_uniform(
            jnp.asarray(u_ang), jnp.asarray(u_speed), jnp.asarray(s)
        )
    )
    cdf = integrate.quad(w, -1.0, c, epsabs=0.0, epsrel=1e-13)[0] / total
    assert cdf == pytest.approx(u_ang, abs=5e-12)
