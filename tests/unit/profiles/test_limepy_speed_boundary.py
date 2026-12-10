"""Escape-boundary speed scaling, checked against the analytic beta limit.

As W -> 0 the lowered exponential E_gamma(g, W(1 - x^2)) -> [W(1 - x^2)]^g/Gamma(g+1)
(and the angular factor -> 1), so x^2 = (v/v_esc)^2 follows Beta(3/2, g + 1) with
corrections of relative order W; u = x sqrt(2W), so du/dW -> u/(2W).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import betaincinv

from progenax.kinematics._speed_kernels import (
    sample_anisotropic_unit_speed,
    sample_isotropic_unit_speed,
)


@pytest.mark.parametrize("g", [0.0, 0.5, 1.0, 2.5, 3.5])
def test_speed_draws_follow_the_beta_limit_near_the_edge(g):
    q = jnp.array([1e-6, 0.05, 0.3, 0.8, 0.95, 1.0 - 1e-9])
    expected = np.sqrt(betaincinv(1.5, g + 1.0, np.asarray(q)))
    draws = [
        lambda w, qq: sample_isotropic_unit_speed(qq, w, g),
        lambda w, qq: sample_anisotropic_unit_speed(qq, w, g, 10.0),
    ]
    for W in [1e-10, 1e-8, 1e-6]:
        for draw in draws:
            x = jax.vmap(lambda qq: draw(W, qq))(q) / np.sqrt(2.0 * W)
            dx = jax.vmap(lambda qq: jax.grad(draw)(W, qq))(q) * np.sqrt(2.0 * W)
            # first-order corrections in W (and p^2 W for the angular factor)
            tol = 200.0 * W + 1e-13
            np.testing.assert_allclose(x, expected, rtol=tol)
            np.testing.assert_allclose(dx, expected, rtol=tol)
    for draw in draws:
        assert float(draw(0.0, 0.3)) == 0.0
        assert float(draw(-1.0, 0.3)) == 0.0
