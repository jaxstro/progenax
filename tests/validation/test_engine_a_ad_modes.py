"""Forward, reverse and direct-adjoint AD through Engine A construction and radii."""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.sampling import _engine_a_radii


@pytest.mark.parametrize("g", [0.0, 1.0])
def test_engine_a_forward_reverse_and_finite_difference(g):
    def values(theta, adjoint=None):
        model = MultiComponentCluster.from_mass_segregation(
            alpha_j=[0.6, 0.4],
            m_j=[1.0, 4.0],
            W0=5.0,
            g=theta[0],
            delta=theta[1],
            r_a=4.0,
            eta=0.0,
            r_c=1.0,
            rtol=1e-12,
            adjoint=adjoint,
        )
        return jnp.concatenate(
            [
                jnp.stack([model.r_t, model.mu_tot]),
                model.component_cdf(jnp.asarray(0.5)),
                _engine_a_radii(model, jnp.full(2, 0.025), jnp.arange(2)),
            ]
        )

    theta = jnp.array([g, 0.4])
    forward = jax.jit(jax.jacfwd(lambda t: values(t, diffrax.ForwardMode())))(theta)
    reverse = jax.jit(jax.jacrev(values))(theta)
    assert bool(jnp.all(jnp.isfinite(forward)))
    # Each mode differentiates the adaptive solve its own way; measured
    # 2026-12-10: modes agree to 8.5e-8 and each equals central differences
    # (h = 1e-4, truncation 2e-8) to 2e-8.
    np.testing.assert_allclose(forward, reverse, rtol=2e-7, atol=0.0)
    both = lambda t: values(t, diffrax.DirectAdjoint())
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(transform(both))(theta), forward, rtol=2e-7, atol=0.0
        )
    evaluate = jax.jit(values)
    for i in range(2):
        h = 1e-4
        shift = jnp.eye(2)[i] * h
        if i == 0 and g == 0:
            # g = 0 is the boundary of the family: second-order right difference
            fd = (
                -3 * evaluate(theta)
                + 4 * evaluate(theta + shift)
                - evaluate(theta + 2 * shift)
            ) / (2 * h)
        else:
            fd = (evaluate(theta + shift) - evaluate(theta - shift)) / (2 * h)
        # was 3e-3 with the radial grid
        np.testing.assert_allclose(forward[:, i], fd, rtol=1e-6, atol=0.0)
