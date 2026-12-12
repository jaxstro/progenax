"""Lynden-Bell (1960) rotation: registered rows versus production."""

import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.registry import load_source

from progenax import PlummerProfile, build_cluster
from progenax.defaults import DEFAULT_UNITS
from progenax.kinematics.rotation import specific_angular_momentum_z
from progenax.registry import registry_root

from ._helpers import equation, value

SRC = "lyndenbell1960"


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.pdf_sha256.startswith("10e325e2") and s.verification == "agent-verified"


def test_registered_coefficient_is_the_printed_fraction():
    eq = equation(SRC, "EQ-LB60-PLUMMER-MEAN-LZ")
    np.testing.assert_allclose(
        value(eq, G=1.0, M=1.0, a=1.0),
        2048.0 / (49.0 * 99.0 * np.sqrt(2.0)),
        rtol=1e-14,
    )


def test_production_lam_one_plummer_matches_registered_mean_lz():
    eq = equation(SRC, "EQ-LB60-PLUMMER-MEAN-LZ")
    n = 100_000
    prof = PlummerProfile(r_h=1.0)
    ic = build_cluster(prof, key=jax.random.PRNGKey(23), n=n, rotation=1.0)
    lz = specific_angular_momentum_z(
        ic.velocities, ic.positions, jnp.array([0.0, 0.0, 1.0])
    )
    expected = value(
        eq, G=float(DEFAULT_UNITS.G), M=float(jnp.sum(ic.masses)), a=float(prof.a)
    )
    sem = float(jnp.std(lz)) / np.sqrt(n)
    assert abs(float(jnp.mean(lz)) - expected) < 4.0 * sem


def test_printed_coefficient_matches_independent_quadrature():
    """<|L_z|> = int rho 4 pi r^2 (pi/4) r <v>(r)/2 dr for the isotropic Plummer
    f(E) ~ (-E)^(7/2) (G = M = a = 1): <|v_phi|> = <v>/2 for an isotropic DF and
    <sin theta> = pi/4 over the sphere. Measured agreement 9e-11."""
    from scipy.integrate import quad

    def mean_speed(r):
        psi = (1.0 + r * r) ** -0.5
        ve = np.sqrt(2.0 * psi)

        def f(v):
            return (psi - 0.5 * v * v) ** 3.5

        return (
            quad(lambda v: v**3 * f(v), 0, ve)[0]
            / quad(lambda v: v**2 * f(v), 0, ve)[0]
        )

    def integrand(r):
        rho = 3.0 / (4.0 * np.pi) * (1.0 + r * r) ** -2.5
        return 4.0 * np.pi * r * r * rho * (np.pi / 4.0) * r * mean_speed(r) / 2.0

    quadrature = quad(integrand, 0.0, np.inf, limit=200)[0]
    eq = equation(SRC, "EQ-LB60-PLUMMER-MEAN-LZ")
    np.testing.assert_allclose(value(eq, G=1.0, M=1.0, a=1.0), quadrature, rtol=1e-8)
