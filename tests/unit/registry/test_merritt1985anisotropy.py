"""Merritt (1985) Plummer / Osipkov-Merritt relations: Poisson, Jeans and DF-moment identities,
and the production OM speed law."""

import jax.numpy as jnp
import mpmath
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.kinematics import PlummerVelocityDF
from progenax.kinematics.plummer_df import _om_speed_cdf, _om_speed_pdf
from progenax.registry import registry_root

from ._helpers import equation, fn, value

SRC = "merritt1985anisotropy"


def eq(name):
    return equation(SRC, name)


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.pdf_sha256.startswith("5086be05") and s.verification == "cross-verified"


def test_density_mass_poisson_and_jeans():
    rho, U, sig = (
        eq("EQ-MERRITT1985-PLUMMER-DENSITY"),
        eq("EQ-MERRITT1985-PLUMMER-POTENTIAL"),
        eq("EQ-MERRITT1985-PLUMMER-SIGMA-ISO"),
    )
    G, r, r0, s0 = (rho.symbols[n] for n in ("G", "r", "r_0", "sigma_0"))
    # Poisson: (1/r^2) d/dr (r^2 dU/dr) = 4 pi G rho
    lap = sp.diff(r**2 * sp.diff(U.expression, r), r) / r**2
    assert sp.simplify(lap - 4 * sp.pi * G * rho.expression) == 0
    # Isotropic Jeans: d(rho sigma^2)/dr = -rho dU/dr
    jeans = sp.diff(rho.expression * sig.expression**2, r) + rho.expression * sp.diff(
        U.expression, r
    )
    assert sp.simplify(jeans) == 0
    # M = 6 sigma_0^2 r_0 / G  (=> sigma_0^2 = G M/(6 a))
    mass = sp.integrate(4 * sp.pi * r**2 * rho.expression, (r, 0, sp.oo))
    assert sp.simplify(mass - 6 * s0**2 * r0 / G) == 0


def _rho_from_df(df, r_val, G, r0, s0, ra=None):
    """4 pi int_U^0 f(E) sqrt(2(E-U)) dE at radius r (Merritt Eq.11 form), by quadrature."""
    Uf = fn(eq("EQ-MERRITT1985-PLUMMER-POTENTIAL"), "sigma_0", "r_0", "r")
    U = Uf(s0, r0, r_val)
    mpmath.mp.dps = 25
    return (
        4 * mpmath.pi * mpmath.quad(lambda E: df(E) * mpmath.sqrt(2 * (E - U)), [U, 0])
    )


@pytest.mark.parametrize("r_val", [0.0, 0.6, 1.5, 4.0])
def test_isotropic_df_reproduces_density(r_val):
    G, r0, s0 = 1.0, 1.3, 0.8
    dfe = eq("EQ-MERRITT1985-PLUMMER-DF-ISO")
    f = fn(dfe, "sigma_0", "G", "r_0", "E_neg")
    rho = fn(eq("EQ-MERRITT1985-PLUMMER-DENSITY"), "sigma_0", "G", "r_0", "r")
    got = _rho_from_df(lambda E: f(s0, G, r0, E), r_val, G, r0, s0)
    assert float(got) == pytest.approx(float(rho(s0, G, r0, r_val)), rel=1e-10)


@pytest.mark.parametrize("ra", [0.9, 1.5, 3.0])
@pytest.mark.parametrize("r_val", [0.0, 0.7, 2.0])
def test_om_df_reproduces_augmented_density(ra, r_val):
    """Type I: rho_I = (1+r^2/r_a^2) rho = 4 pi int f_I(Q) sqrt(2(Q-U)) dQ."""
    G, r0, s0 = 1.0, 1.0, 1.0
    f = fn(eq("EQ-MERRITT1985-OM-DF"), "sigma_0", "G", "r_0", "r_a", "Q_neg")
    rho = fn(eq("EQ-MERRITT1985-PLUMMER-DENSITY"), "sigma_0", "G", "r_0", "r")
    got = _rho_from_df(lambda Q: f(s0, G, r0, ra, Q), r_val, G, r0, s0)
    want = (1 + r_val**2 / ra**2) * rho(s0, G, r0, r_val)
    assert float(got) == pytest.approx(float(want), rel=1e-10)


def test_om_radial_dispersion_satisfies_anisotropic_jeans():
    """d(rho sigma_r^2)/dr + 2 beta rho sigma_r^2 / r = -rho dU/dr, beta = r^2/(r^2+r_a^2)."""
    rho, U, sr = (
        eq("EQ-MERRITT1985-PLUMMER-DENSITY"),
        eq("EQ-MERRITT1985-PLUMMER-POTENTIAL"),
        eq("EQ-MERRITT1985-OM-SIGMA-R"),
    )
    r, ra = sr.symbols["r"], sr.symbols["r_a"]
    beta = r**2 / (r**2 + ra**2)
    P = rho.expression * sr.expression**2
    resid = sp.diff(P, r) + 2 * beta * P / r + rho.expression * sp.diff(U.expression, r)
    sub = {
        rho.symbols["G"]: 1,
        sr.symbols["sigma_0"]: sp.Rational(7, 10),
        sr.symbols["r_0"]: sp.Rational(13, 10),
    }
    for rv, rav in [(0.4, 1.0), (1.1, 0.8), (3.0, 2.5)]:
        val = resid.subs(sub).subs({r: rv, ra: rav})
        assert abs(float(val)) < 1e-12
    # isotropic limit r_a -> oo recovers Eq.41
    iso = eq("EQ-MERRITT1985-PLUMMER-SIGMA-ISO").expression
    assert sp.simplify(sp.limit(sr.expression, ra, sp.oo) - iso) == 0


def test_ra_min_is_where_central_df_vanishes():
    f = eq("EQ-MERRITT1985-OM-DF")
    ramin = eq("EQ-MERRITT1985-OM-RA-MIN")
    r0 = ramin.symbols["r_0"]
    ra_val = ramin.expression.subs(r0, 1)
    Q = f.symbols["Q_neg"]
    expr = f.expression.subs(
        {f.symbols["r_0"]: 1, f.symbols["sigma_0"]: 1, f.symbols["r_a"]: ra_val, Q: -6}
    )
    assert sp.simplify(expr) == 0
    with pytest.raises(ValueError):
        PlummerVelocityDF(
            r_h=1.0, anisotropy_radius=0.74 * float(PlummerVelocityDF(1.0).a)
        )


@pytest.mark.parametrize("psi,rho_a", [(6.0, 0.0), (4.2, 0.5), (1.3, 1.7)])
def test_production_om_speed_law_matches_eq45(psi, rho_a):
    """Speed density ~ q^2 f_I(Q=-psi(1-q^2)); psi in sigma_0^2 units, rho_a=(r_0/r_a)^2."""
    f = eq("EQ-MERRITT1985-OM-DF")
    ff = fn(f, "sigma_0", "G", "r_0", "r_a", "Q_neg")
    ra = 1.0 / rho_a**0.5 if rho_a > 0 else 1e8
    raw = lambda q: q**2 * ff(1.0, 1.0, 1.0, ra, -psi * (1 - q**2))
    mpmath.mp.dps = 25
    norm = mpmath.quad(raw, [0, 1])
    q = jnp.linspace(0.05, 0.95, 7)
    params = (jnp.asarray((1 - rho_a) * psi**2), jnp.asarray(63.0 / 4.0 * rho_a))
    prod = _om_speed_pdf(q, params)
    ref = jnp.array([float(raw(float(x)) / norm) for x in q])
    assert jnp.allclose(prod, ref, rtol=1e-9, atol=0)
    cdf_ref = [float(mpmath.quad(raw, [0, float(x)]) / norm) for x in q]
    assert jnp.allclose(
        _om_speed_cdf(q, params), jnp.array(cdf_ref), rtol=1e-9, atol=1e-14
    )
