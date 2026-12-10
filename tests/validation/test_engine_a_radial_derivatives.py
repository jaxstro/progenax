"""Engine A radial observables: AD against central differences.

The component mass fraction inside 0.5 r_c and the radius enclosing 2.5% of each
component, as functions of the anisotropy radius and the equipartition index.
With the Poisson solve at rtol 1e-12, finite-difference noise is ~1e-12/h.
"""

import jax
import jax.numpy as jnp
import numpy as np

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.sampling import _engine_a_radii


def _values(t):
    model = MultiComponentCluster.from_mass_segregation(
        alpha_j=[0.6, 0.4],
        m_j=[1.0, 4.0],
        W0=7.0,
        g=1.0,
        eta=0.0,
        r_c=1.0,
        r_a=t[0],
        delta=t[1],
        rtol=1e-12,
    )
    return jnp.concatenate(
        (
            model.component_cdf(jnp.asarray(0.5)),
            _engine_a_radii(model, jnp.full(2, 0.025), jnp.arange(2)),
        )
    )


def test_radial_derivatives_against_central_differences():
    theta = jnp.array([4.0, 0.3])
    ad = jax.jit(jax.jacrev(_values))(theta)
    forward = jax.jit(_values)
    for i in range(2):
        h = 1e-4 * max(float(abs(theta[i])), 1.0)
        shift = jnp.eye(2)[i] * h
        fd = (forward(theta + shift) - forward(theta - shift)) / (2 * h)
        assert bool(jnp.all(jnp.isfinite(ad[:, i])))
        # was 3e-3 with the radial grid
        np.testing.assert_allclose(ad[:, i], fd, rtol=1e-6, atol=0.0)
