"""Three-dimensional candidate geometry regression; one compiled configuration."""

import jax
import jax.numpy as jnp

from calibrated_proxies.q_approx import q_approx_fast

import pytest

pytestmark = pytest.mark.experimental

_q_3d = jax.jit(
    lambda pos: q_approx_fast(
        pos, project_to_2d=False, nbins_per_dim=2, calibration=1.0
    )
)


def test_fast_q_preserves_three_dimensional_candidate_coordinates():
    """Catch a two-column sentinel in the Nx3 path against analytic tetrahedral distances."""
    positions = jnp.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    # All four nearest-neighbor distances are 1. The six pair distances are
    # three 1s and three sqrt(2)s; after center-and-radius normalization, the
    # cluster radius cancels cleanly without a native-unit 1e-12/1e-10 bias.
    nearest = 1.0
    mean_distance = (1.0 + jnp.sqrt(2.0)) / 2.0
    expected = 3.0 * nearest / (2.0 * jnp.sqrt(jnp.pi) * mean_distance)
    assert jnp.allclose(_q_3d(positions), expected, rtol=2e-14, atol=0.0)
