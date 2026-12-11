"""Uniform-sphere local derivations versus UniformSphereProfile."""

import jax
import jax.numpy as jnp
import pytest
import sympy as sp

from progenax.profiles import UniformSphereProfile

from ._helpers import equation, value

SRC = "progenaxuniformsphere"


def test_mass_continuity_and_inversion_identities():
    dens, cdf = equation(SRC, "EQ-UNIFORM-DENSITY"), equation(SRC, "EQ-UNIFORM-CDF")
    inv, half = (
        equation(SRC, "EQ-UNIFORM-INVERSE-CDF"),
        equation(SRC, "EQ-UNIFORM-HALF-MASS-RADIUS"),
    )
    r, R, M = cdf.symbols["r"], cdf.symbols["R_sphere"], dens.symbols["M"]
    assert (
        sp.simplify(sp.diff(cdf.expression, r) - 4 * sp.pi * r**2 * dens.expression / M)
        == 0
    )
    assert (
        cdf.expression.subs(r, 0) == 0 and sp.simplify(cdf.expression.subs(r, R)) == 1
    )
    u = inv.symbols["u"]
    assert sp.simplify(cdf.expression.subs(r, inv.expression) - u) == 0
    assert sp.simplify(cdf.expression.subs(r, half.expression) - sp.Rational(1, 2)) == 0
    assert (
        sp.simplify(sp.integrate(4 * sp.pi * r**2 * dens.expression, (r, 0, R)) - M)
        == 0
    )


@pytest.mark.parametrize("R", [0.3, 1.0, 12.0])
def test_production_matches(R):
    inv, half = (
        equation(SRC, "EQ-UNIFORM-INVERSE-CDF"),
        equation(SRC, "EQ-UNIFORM-HALF-MASS-RADIUS"),
    )
    prof = UniformSphereProfile(R=R)
    u = jnp.array([0.0, 1e-12, 0.125, 0.5, 0.999, 1.0])
    ref = jnp.array([value(inv, u=float(x), R_sphere=R) for x in u])
    assert jnp.allclose(prof._sample_radii(u), ref, rtol=1e-13, atol=0.0)
    assert float(prof.half_mass_radius()) == pytest.approx(
        value(half, R_sphere=R), rel=1e-13
    )
    # departure: characteristic_radius is the OUTER radius; density is the unnormalised step
    assert float(prof.characteristic_radius()) == R
    assert float(prof.density(R)) == 1.0 and float(prof.density(R * 1.0001)) == 0.0
    pos = prof.sample_positions(jnp.ones(2000), jax.random.PRNGKey(0))
    assert float(jnp.max(jnp.linalg.norm(pos, axis=1))) <= R
