"""Fixed-length series / continued-fraction lowered exponential against 30 digits."""

import math

import jax
import jax.numpy as jnp
import mpmath
import numpy as np

from progenax.profiles.limepy import lowered_exponential


def test_value_to_rounding_over_the_model_domain():
    mpmath.mp.dps = 30
    ys = np.concatenate([np.geomspace(1e-12, 1.0, 12), np.linspace(1.0, 100.0, 60)])
    worst = 0.0
    for a in np.linspace(0.0, 6.0, 13):
        got = np.asarray(lowered_exponential(a, jnp.asarray(ys)))
        for y, v in zip(ys, got):
            ref = mpmath.mpf(y) ** a * mpmath.hyp1f1(1, a + 1, y) / mpmath.gamma(a + 1)
            worst = max(worst, abs(v / float(ref) - 1.0))
    assert worst < 1e-14


def test_zero_outside_and_a_derivative_at_the_woolley_corner():
    assert float(lowered_exponential(1.5, -0.3)) == 0.0
    assert float(lowered_exponential(1.5, 0.0)) == 0.0
    # d E_gamma / da at a = 0 is -e^y E1(y) (analytic continuation, both branches)
    for y in (0.3, 2.0, 9.0):
        ad = float(jax.grad(lowered_exponential, 0)(0.0, y))
        ref = -math.exp(y) * float(mpmath.e1(y))
        assert abs(ad / ref - 1.0) < 1e-14
