"""Direct anisotropic density: isotropic limit and escape boundary."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles.limepy import _aniso_density_scalar, limepy_density_hat


@pytest.mark.parametrize("g", [0.0, 0.5, 1.0, 3.5])
def test_isotropic_limit_and_origin_sensitivity(g):
    potential = jnp.array([1e-6, 0.1, 7.0])
    exact = jnp.sqrt(2 * jnp.pi) * limepy_density_hat(potential, g)
    direct = jax.jit(jax.vmap(lambda w: _aniso_density_scalar(w, 0.0, g)))(potential)
    np.testing.assert_allclose(direct, exact, rtol=1e-5, atol=0.0)
    # rho depends on p only through p^2: zero derivative at p = 0
    dp = jax.jit(
        jax.vmap(lambda w: jax.grad(lambda p: _aniso_density_scalar(w, p, g))(0.0))
    )(potential)
    np.testing.assert_allclose(dp, 0.0, atol=1e-12)
    for w in [0.0, -1.0]:
        value, dw = jax.value_and_grad(lambda v: _aniso_density_scalar(v, 1.0, g))(w)
        assert float(value) == 0.0
        assert float(dw) == 0.0
