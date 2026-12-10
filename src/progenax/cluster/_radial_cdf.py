"""Second radial moment of a tabulated (Engine B) radial distribution."""

import jax.numpy as jnp


def inverse_cdf_second_moments(grid, cumulative):
    """Integrate squared linear inverse CDFs for uniform probabilities on [0, 1].

    Rows must be nondecreasing CDFs in [0, 1]. Repeated CDF knots carry
    zero probability; endpoint terms match ``jnp.interp`` constant tails.
    This is exact for the Engine B sampler, which inverts its tabulated CDF
    linearly.
    """
    left, right = grid[:-1], grid[1:]
    interval_mean = (left**2 + left * right + right**2) / 3
    return (
        jnp.sum(jnp.diff(cumulative, axis=1) * interval_mean, axis=1)
        + cumulative[:, 0] * grid[0] ** 2
        + (1 - cumulative[:, -1]) * grid[-1] ** 2
    )
