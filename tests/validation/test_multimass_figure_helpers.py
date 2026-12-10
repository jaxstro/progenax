"""The validation figure's half-mass radius is the exact component median."""

import runpy
from pathlib import Path

import jax.numpy as jnp
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from progenax.cluster.multicomponent import MultiComponentCluster


@pytest.mark.parametrize("j", [0, 1])
def test_half_mass_radius_matches_quadrature(j):
    helper = runpy.run_path(
        str(
            Path(__file__).resolve().parents[2]
            / "scripts/validate_multimass_equilibrium.py"
        )
    )["_half_mass_r"]
    model = MultiComponentCluster.from_mass_segregation(
        alpha_j=jnp.array([0.5, 0.5]),
        m_j=jnp.array([1.0, 4.0]),
        W0=7.0,
        g=1.0,
        delta=0.5,
        r_c=1.3,
    )
    sol = model.solution

    def mass(x):
        f = lambda t: float(sol.density_components(jnp.asarray(t))[j]) * t * t
        return quad(f, 0.0, x, epsabs=0.0, epsrel=1e-12, limit=200)[0]

    total = mass(float(sol.xi_t))
    xi_h = brentq(lambda x: mass(x) - 0.5 * total, 1e-3, float(sol.xi_t), xtol=1e-14)
    # ODE mass state vs adaptive quadrature of the density: ODE tolerance
    assert helper(model, j) == pytest.approx(model.r_c * xi_h, rel=1e-8)
