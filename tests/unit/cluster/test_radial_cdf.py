"""Engine A radii: certified inverse of each component's exact mass profile.

The profile nu_j(<xi)/nu_j is an ODE state of the coupled solve. Oracles: the
forward CDF of each sampled radius returns its uniform; the inverse's derivative
dr/du equals 1/(dF_j/dr) with dF_j/dr = rho_j xi^2 / (nu_j r_c) from the density
source (independent of the ODE state); radii scale exactly with r_c.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.sampling import _engine_a_radii


def _model(r_a=None, r_c=1.0):
    return MultiComponentCluster.from_mass_segregation(
        alpha_j=[0.6, 0.4],
        m_j=[1.0, 4.0],
        W0=5.0,
        g=1.0,
        delta=0.4,
        eta=0.0,
        r_c=r_c,
        r_a=r_a,
    )


@pytest.mark.parametrize("r_a", [None, 4.0])
def test_sampled_radii_follow_component_mass_profile(r_a):
    model = _model(r_a)
    key = jax.random.PRNGKey(13)
    _, position_key, _, _, _ = jax.random.split(key, 5)
    u = jax.random.uniform(position_key, (400,))
    sample = model.sample_cluster(key, 400, G=1.0)
    radius = jnp.linalg.norm(sample.positions, axis=1)
    cdf = model.component_cdf(radius)
    recovered = jnp.take_along_axis(cdf, sample.component_id[:, None], axis=1)[:, 0]
    # inverse residual: a few ulp of the radius
    np.testing.assert_allclose(recovered, u, rtol=0, atol=1e-13)


def test_inverse_derivative_is_reciprocal_density():
    model = _model()
    u = jnp.array([0.01, 0.2, 0.5, 0.8, 0.99, 0.3])
    c = jnp.array([0, 0, 0, 1, 1, 1])
    radii = _engine_a_radii(model, u, c)
    drdu = jax.vmap(
        jax.grad(lambda uu, cc: _engine_a_radii(model, uu[None], cc[None])[0])
    )(u, c)
    sol = model.solution
    xi = radii / model.r_c
    rho = sol.density_components(xi)[jnp.arange(6), c]
    pdf = rho * xi**2 / (sol.nu_j[c] * model.r_c)
    # The inverse's derivative uses the derivative of the solver's dense
    # interpolant; the density source is evaluated directly. Measured 2026-12-10:
    # agreement to 1e-10 in the core, 4.1e-8 at u = 0.99 of the heavy component,
    # where the density is small and the interpolant's derivative has the
    # largest relative error.
    np.testing.assert_allclose(drdu * pdf, 1.0, rtol=1e-7)


def test_radii_scale_with_core_radius():
    u, c = jnp.array([0.1, 0.5, 0.9]), jnp.array([0, 1, 0])
    r1 = _engine_a_radii(_model(r_c=1.0), u, c)
    r2 = _engine_a_radii(_model(r_c=2.5), u, c)
    np.testing.assert_allclose(r2, 2.5 * r1, rtol=1e-14)
