"""EFF (Elson, Fall & Freeman 1987) registered relations versus independent checks and EFFProfile."""

import mpmath
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.profiles import EFFProfile
from progenax.registry import registry_root

from ._helpers import equation, fn, value

SRC = "elson1987eff"


def test_bundle_pinned_and_verification_level():
    src = load_source(registry_root(), SRC).source
    assert src.verification == "cross-verified"
    assert src.pdf_sha256.startswith("2bf27b29")


@pytest.mark.parametrize("gamma_s", [2.2, 2.6, 3.2, 4.0])
def test_abel_deprojection_and_asymptotic_mass(gamma_s):
    """Eq.1 and Eq.13a,b are one law: Sigma(R)=2 int_0^inf rho(sqrt(R^2+t^2)) dt = (M/L) mu(R);
    and 4 pi int rho r^2 dr = Eq.14. Independent quadrature, no production code."""
    surf = equation(SRC, "EQ-EFF-SURFACE")
    dens = equation(SRC, "EQ-EFF-DENSITY")
    rho0 = equation(SRC, "EQ-EFF-RHO0")
    mass = equation(SRC, "EQ-EFF-ASYMPTOTIC-MASS")
    mu0, a, ups = 2.3, 1.3, 1.7
    rho0_val = float(
        rho0.expression.replace(sp.Function("Gamma"), sp.gamma)
        .subs(
            {
                rho0.symbols["mu_0"]: mu0,
                rho0.symbols["a"]: a,
                rho0.symbols["gamma_s"]: gamma_s,
                rho0.symbols["Upsilon_ml"]: ups,
            }
        )
        .evalf(30)
    )
    rho = fn(dens, "rho_0", "r", "a", "gamma_s")
    mpmath.mp.dps = 30
    for R in (0.0, 0.5, 1.3, 4.0):
        sigma = 2 * mpmath.quad(
            lambda t: rho(rho0_val, mpmath.sqrt(R**2 + t**2), a, gamma_s),
            [0, 1, 10, mpmath.inf],
        )
        mu = value(surf, mu_0=mu0, r=R, a=a, gamma_s=gamma_s)
        assert float(sigma) == pytest.approx(ups * mu, rel=1e-10)
    total = (
        4
        * mpmath.pi
        * mpmath.quad(
            lambda r: r**2 * rho(rho0_val, r, a, gamma_s), [0, 1, 10, 1e3, mpmath.inf]
        )
    )
    assert float(total) == pytest.approx(
        value(mass, mu_0=mu0, a=a, gamma_s=gamma_s, Upsilon_ml=ups),
        rel=1e-5,  # slow r^(-gamma_s-1)... tail at gamma_s=2.2
    )


def test_projected_luminosity_is_integral_of_surface_brightness():
    surf = equation(SRC, "EQ-EFF-SURFACE")
    lum = equation(SRC, "EQ-EFF-PROJECTED-LUMINOSITY")
    r = lum.symbols["r"]
    resid = sp.diff(lum.expression, r) - 2 * sp.pi * r * surf.expression
    assert sp.simplify(resid) == 0
    assert sp.simplify(lum.expression.subs(r, 0)) == 0


def test_asymptotic_mass_diverges_at_gamma_s_2():
    """Production default gamma=3 is gamma_s=2: untruncated mass diverges (Eq.14 needs gamma>2)."""
    mass = equation(SRC, "EQ-EFF-ASYMPTOTIC-MASS")
    g = mass.symbols["gamma_s"]
    assert sp.limit(mass.expression, g, 2, "+") == sp.oo


@pytest.mark.parametrize("gamma", [2.5, 3.0, 4.0, 5.0])
def test_production_density_and_cdf_match_registered_law(gamma):
    """EFFProfile gamma is the 3-D index: gamma_prod = gamma_s + 1 (documented departure)."""
    dens = equation(SRC, "EQ-EFF-DENSITY")
    a, r_t = 0.7, 9.0
    prof = EFFProfile(a=a, gamma=gamma, r_t=r_t)
    rho = fn(dens, "rho_0", "r", "a", "gamma_s")
    gs = gamma - 1.0
    radii = [0.0, 0.3, 1.0, 3.0, 8.9]
    for r in radii:
        assert float(prof.density(r)) == pytest.approx(rho(1.0, r, a, gs), rel=1e-12)
    assert float(prof.density(r_t * 1.001)) == 0.0  # sharp truncation, not in the paper
    mpmath.mp.dps = 25
    m = lambda x: mpmath.quad(lambda s: s**2 * rho(1.0, s, a, gs), [0, a, x])
    total = m(r_t)
    for r in (0.3, 1.0, 3.0, 8.9):
        assert float(prof.cdf(r)) == pytest.approx(float(m(r) / total), rel=1e-7)


def test_plummer_limit_is_gamma_prod_5():
    """gamma_s=4 (3-D index 5) is Plummer: Eq.13a shape (1+r^2/a^2)^(-5/2)."""
    dens = equation(SRC, "EQ-EFF-DENSITY")
    shape = dens.expression.subs({dens.symbols["gamma_s"]: 4, dens.symbols["rho_0"]: 1})
    r, a = dens.symbols["r"], dens.symbols["a"]
    assert sp.simplify(shape - (1 + r**2 / a**2) ** sp.Rational(-5, 2)) == 0
