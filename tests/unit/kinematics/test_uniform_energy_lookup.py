"""Uniform-grid optimization preserves the generic interpolation contract."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics.eddington import _interp_uniform


@pytest.mark.parametrize("size", [2, 17, 1000])
def test_lookup_value_and_derivatives(size):
    assert jax.config.jax_enable_x64
    knots = jnp.linspace(0.1, 2.0, size)
    queries = jnp.concatenate(
        (knots, (knots[:-1] + knots[1:]) / 2, jnp.array([-0.2, 2.2]))
    )

    def evaluate(theta, interp):
        grid = theta[0] * knots + theta[1]
        return interp(queries * theta[2], grid, jnp.sin(grid * theta[3]))

    theta = jnp.array([1.0, 0.0, 1.0, 0.7])
    for transform in (lambda f: f, jax.jacfwd, jax.jacrev):
        actual = jax.jit(transform(lambda t: evaluate(t, _interp_uniform)))(theta)
        expected = jax.jit(transform(lambda t: evaluate(t, jnp.interp)))(theta)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
