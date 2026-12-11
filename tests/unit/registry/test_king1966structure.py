"""King (1966) lowered isothermal DF, density integral and Poisson equation: registered
expressions versus independent quadrature and the production King profile/DF.

Every registered expression was read from the rendered PDF pages (printed pp.65-66).
G=1 units in the production comparisons that need a mass scale.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation

from progenax.kinematics._speed_kernels import sample_isotropic_unit_speed
from progenax.kinematics.king_df import KingVelocityDF
from progenax.profiles._spherical_poisson import (
    poisson_second_derivative,
    regular_center_state,
)
from progenax.profiles.king import (
    KingProfile,
    _king_poisson_rhs,
    king_lowered_maxwellian_density,
)
from progenax.registry import registry_root

SRC = "king1966structure"
PDF = Path("/Users/anna/brain/knowledge/library/king1966structure.pdf")
mp.mp.dps = 30


def eq(eid):
    return build_equation(load_source(registry_root(), SRC), eid)


def num(e, **kw):
    """Evaluate a registered expression with mpmath at numeric values of its symbols."""
    f = sp.lambdify([e.symbols[k] for k in kw], e.expression.doit(), modules="mpmath")
    return f(*[mp.mpf(v) for v in kw.values()])


def psi_registered(W):
    """Registered Eq.17 Psi(W) by direct quadrature (independent of the closed form)."""
    return mp.exp(W) * mp.quad(lambda t: mp.exp(-t) * t ** mp.mpf(1.5), [0, W])


def test_source_is_pinned():
    source = load_source(registry_root(), SRC).source
    assert source.verification == "agent-verified"
    assert source.pdf_sha256.startswith("d06094b9e08e5d33")
    if PDF.exists():
        import hashlib

        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == source.pdf_sha256


def test_eq7_is_jeans_form_of_eq6_and_reduces_to_eq3_at_centre():
    """f(r,v) of Eq.7 equals Eq.6 evaluated at E=v^2/2+V with v_e^2=-2V (Eqs.4-5), and
    at V=V0 it is Eq.3 (Maxwellian minus a constant)."""
    f7, f6, ve = eq("EQ-KING-DF"), eq("EQ-KING-DF-ENERGY"), eq("EQ-KING-ESCAPE-SPEED")
    k, j2, V, V0, v = (
        f7.symbols[n] for n in ("k_kg", "j2_kg", "V_kg", "V0_kg", "v_speed")
    )
    seven = f7.expression.subs(
        f7.symbols["ve2_kg"], ve.expression.subs(ve.symbols["V_kg"], V)
    )
    six = f6.expression.subs(f6.symbols["E_kg"], v**2 / 2 + V)
    assert sp.simplify(sp.expand(seven - six)) == 0
    centre = seven.subs(V, V0)
    maxwellian_minus_const = k * (sp.exp(-j2 * v**2) - sp.exp(2 * j2 * V0))
    assert sp.simplify(sp.expand(centre - maxwellian_minus_const)) == 0


def test_w_definition_and_poisson_reduce_to_each_other():
    """Eq.9 W=-2 j^2 V turns V'' + (2/r)V' = 4 pi G rho (Eq.12) into Eq.14; with Eq.15
    this is Eq.16: dW/dR=-2 j^2 r_c dV/dr and rho/rho0 yield W''+(2/R)W'=-9 rho/rho0."""
    r = sp.Symbol("r", positive=True)
    j2, rc, G, rho0 = sp.symbols("j2 rc G rho0", positive=True)
    ratio = sp.Function("q")(r)
    V = sp.Function("V")(r)
    W = -2 * j2 * V
    R = r / rc
    # Eq.12 gives V''; Eq.9 gives W''(R) = rc^2 d^2W/dr^2 = -2 j2 rc^2 V''
    d2V = 4 * sp.pi * G * rho0 * ratio - 2 / r * sp.diff(V, r)
    d2W_dR2 = -2 * j2 * rc**2 * d2V
    core = eq("EQ-KING-CORE-RADIUS")
    rc_reg = core.expression.subs(
        {core.symbols["G"]: G, core.symbols["j2_kg"]: j2, core.symbols["rho0_kg"]: rho0}
    )
    poisson = eq("EQ-KING-POISSON")
    rhs = poisson.expression.subs(
        {
            poisson.symbols["rhoratio_kg"]: ratio,
            poisson.symbols["dW_kg"]: rc * sp.diff(W, r),
            poisson.symbols["R_kg"]: R,
        }
    )
    assert sp.simplify((d2W_dR2 - rhs).subs(rc, rc_reg)) == 0


@pytest.mark.parametrize(
    "W,W0,j2,k", [(0.7, 5.0, 0.5, 1.3), (3.0, 9.0, 0.8, 0.2), (12.0, 12.0, 0.5, 1.0)]
)
def test_density_integral_matches_direct_velocity_quadrature(W, W0, j2, k):
    """Eq.8 with Eq.7 (4 pi v^2 dv up to v_e) equals both lines of Eq.11."""
    f7 = eq("EQ-KING-DF")
    # V from Eq.9, v_e^2 from Eq.5
    V = -mp.mpf(W) / (2 * j2)
    V0 = -mp.mpf(W0) / (2 * j2)
    ve2 = -2 * V
    f = sp.lambdify(
        [
            f7.symbols[n]
            for n in ("k_kg", "j2_kg", "V_kg", "V0_kg", "v_speed", "ve2_kg")
        ],
        f7.expression,
        modules="mpmath",
    )
    direct = mp.quad(
        lambda v: 4 * mp.pi * v**2 * f(k, j2, V, V0, v, ve2), [0, mp.sqrt(ve2)]
    )
    first = num(
        eq("EQ-KING-DENSITY-ENERGY-INTEGRAL"), k_kg=k, j2_kg=j2, W_kg=W, W0_kg=W0
    )
    second = num(eq("EQ-KING-DENSITY"), k_kg=k, j2_kg=j2, W_kg=W, W0_kg=W0)
    assert float(first / direct - 1) == pytest.approx(0.0, abs=1e-12)
    assert float(second / direct - 1) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "W", [1e-6, 1e-3, 0.05, 0.1, 0.1000001, 0.5, 3.0, 7.0, 16.0, 30.0]
)
def test_production_density_is_registered_psi_times_constant(W):
    """king_lowered_maxwellian_density = 4/(3 sqrt(pi)) Psi(W), Psi the registered Eq.17,
    across the series/closed-form switch at W=0.1 and the tabulated range up to W0=16."""
    ref = psi_registered(mp.mpf(W)) * 4 / (3 * mp.sqrt(mp.pi))
    got = float(king_lowered_maxwellian_density(jnp.asarray(W)))
    assert got == pytest.approx(float(ref), rel=1e-12)
    # the registry expression itself agrees with the quadrature to quadrature precision
    assert float(
        num(eq("EQ-KING-DENSITY-SHAPE"), W_kg=W) / psi_registered(mp.mpf(W)) - 1
    ) == pytest.approx(0.0, abs=1e-12)


def test_production_density_edges():
    assert float(king_lowered_maxwellian_density(jnp.asarray(0.0))) == 0.0
    assert float(king_lowered_maxwellian_density(jnp.asarray(-1.0))) == 0.0


@pytest.mark.parametrize(
    "xi,psi,dpsi,W0",
    [
        (0.3, 4.2, -0.9, 5.0),
        (2.0, 1.1, -2.2, 7.0),
        (7.5, 0.05, -0.6, 9.0),
        (0.0, 5.0, 0.0, 5.0),
    ],
)
def test_production_poisson_rhs_is_registered_eq16(xi, psi, dpsi, W0):
    """Production second derivative = -9 Psi(psi)/Psi(W0) - 2 W'/xi (registered Eq.16);
    at xi=0 the registered limit (Eq.18) gives -3."""
    got = float(
        _king_poisson_rhs(jnp.asarray(xi), jnp.array([psi, dpsi]), (jnp.asarray(W0),))[
            1
        ]
    )
    ratio = psi_registered(mp.mpf(psi)) / psi_registered(mp.mpf(W0))
    if xi == 0.0:
        limit = float(num(eq("EQ-KING-CENTRAL-LIMIT")))  # lim (2/R) W' = -6
        assert got == pytest.approx(limit / 2.0, rel=1e-14)
        return
    ref = num(eq("EQ-KING-POISSON"), rhoratio_kg=ratio, dW_kg=dpsi, R_kg=xi)
    assert got == pytest.approx(float(ref), rel=1e-11)


def test_central_limit_gives_regular_series_used_by_production():
    """lim (2/R)W' = -6 with W'(0)=0: W'' (0)=-3, W=W0-3R^2/2, W'=-3R."""
    limit = float(num(eq("EQ-KING-CENTRAL-LIMIT")))
    w2 = limit / 2.0
    assert w2 == -3.0
    R = sp.Symbol("R", positive=True)
    poisson = eq("EQ-KING-POISSON")
    # near the centre rho/rho0 -> 1, W'=w2 R: Eq.16 returns W''(0)=w2 only for w2=-3
    resid = (
        poisson.expression.subs(
            {
                poisson.symbols["rhoratio_kg"]: 1,
                poisson.symbols["dW_kg"]: w2 * R,
                poisson.symbols["R_kg"]: R,
            }
        )
        - w2
    )
    assert sp.simplify(resid) == 0
    for xi in (1e-6, 1e-3):
        state = np.asarray(regular_center_state(5.0, xi))
        np.testing.assert_allclose(state, [5.0 + w2 * xi**2 / 2.0, w2 * xi], rtol=1e-15)
    assert float(poisson_second_derivative(0.0, 0.0, 1.0)) == pytest.approx(
        w2, rel=1e-15
    )


def test_sigma_and_mass_relations_follow_from_eq15_and_eq16():
    """M=4 pi rho0 rc^3 mu and Eq.15 with j^2=1/(2 sigma^2) give sigma^2=G M/(9 rc mu);
    Gauss from Eq.16 gives mu=-xi_t^2 W'(xi_t)/9."""
    core = eq("EQ-KING-CORE-RADIUS")
    G, M, rc, mu, sig = sp.symbols("G M rc mu sigma", positive=True)
    rho0 = M / (4 * sp.pi * rc**3 * mu)
    rc_reg = core.expression.subs(
        {
            core.symbols["G"]: G,
            core.symbols["j2_kg"]: 1 / (2 * sig**2),
            core.symbols["rho0_kg"]: rho0,
        }
    )
    solved = sp.solve(sp.Eq(rc_reg, rc), sig**2)
    assert len(solved) == 1 and sp.simplify(solved[0] - G * M / (9 * rc * mu)) == 0
    # (R^2 W')' = -9 (rho/rho0) R^2 (Eq.16) => int_0^xi_t rho/rho0 R^2 dR = -xi_t^2 W'(xi_t)/9
    R = sp.Symbol("R", positive=True)
    W = sp.Function("W")(R)
    q = sp.Function("q")(R)
    poisson = eq("EQ-KING-POISSON")
    w2 = poisson.expression.subs(
        {
            poisson.symbols["rhoratio_kg"]: q,
            poisson.symbols["dW_kg"]: sp.diff(W, R),
            poisson.symbols["R_kg"]: R,
        }
    )
    shell = sp.simplify(
        sp.diff(R**2 * sp.diff(W, R), R).subs(sp.diff(W, R, 2), w2) + 9 * q * R**2
    )
    assert shell == 0


def test_production_mu_and_sigma_against_registered_quantities():
    """King W0=5: mu from the solver's Gauss relation equals int rho_tilde xi^2 with the
    registered density shape; production sigma reproduces r_c through registered Eq.15."""
    profile = KingProfile.from_W0_rc(5.0, 2.0)
    sol = profile.solution
    xi_t = float(sol.xi_t)
    xs, ws = np.polynomial.legendre.leggauss(400)
    xi = 0.5 * xi_t * (xs + 1.0)
    W = np.asarray(sol.potential(jnp.asarray(xi)))
    rho = np.array(
        [
            float(psi_registered(mp.mpf(float(w))) / psi_registered(mp.mpf(5.0)))
            for w in W
        ]
    )
    mu_quad = 0.5 * xi_t * np.sum(ws * rho * xi**2)
    assert float(sol.mu) == pytest.approx(mu_quad, rel=2e-8)
    df = KingVelocityDF.from_profile(profile)
    G, M = 1.0, 3.0
    sigma = float(df._sigma(jnp.asarray(M), G))
    rho0 = M / (4 * math.pi * 2.0**3 * float(sol.mu))
    rc = num(eq("EQ-KING-CORE-RADIUS"), G=G, j2_kg=1 / (2 * sigma**2), rho0_kg=rho0)
    assert float(rc) == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("W", [0.4, 3.0, 9.0])
@pytest.mark.parametrize("u", [0.02, 0.3, 0.5, 0.8, 0.995])
def test_production_speed_draw_inverts_registered_df(W, u):
    """sample_isotropic_unit_speed(u, W, 1) is the inverse CDF of the speed density
    4 pi v^2 f(v) of the registered Eq.7 (sigma=1 so j^2=1/2, V=-W, v_e^2=2W)."""
    f7 = eq("EQ-KING-DF")
    f = sp.lambdify(
        [
            f7.symbols[n]
            for n in ("k_kg", "j2_kg", "V_kg", "V0_kg", "v_speed", "ve2_kg")
        ],
        f7.expression,
        modules="mpmath",
    )
    ve2 = mp.mpf(2) * W

    def dens(v):
        return v**2 * f(1, mp.mpf(1) / 2, -mp.mpf(W), -mp.mpf(W) - 1, v, ve2)

    total = mp.quad(dens, [0, mp.sqrt(ve2)])
    v = float(sample_isotropic_unit_speed(jnp.asarray(u), jnp.asarray(float(W)), 1.0))
    cdf = mp.quad(dens, [0, mp.mpf(v)]) / total
    assert float(cdf) == pytest.approx(u, abs=2e-12)
