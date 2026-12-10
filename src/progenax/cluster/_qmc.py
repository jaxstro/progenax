# progenax/src/progenax/cluster/_qmc.py
"""6-D Joe-Kuo Sobol points with 53-bit LMS randomization, from ``jaxstro.quad``.

Thin adapters over :func:`jaxstro.quad.sobol_integer_points` (Joe & Kuo 2008,
``new-joe-kuo-6.21201``) and :func:`jaxstro.quad.scramble_integers` (linear matrix
scramble then digital shift), giving the first ``n_points`` of the Gray-code
sequence for any ``n_points``.
"""

import math

import jax
import jax.numpy as jnp
from jaxstro.quad import LinearMatrixScramble, scramble_integers, sobol_integer_points
from jaxtyping import Array, Float, PRNGKeyArray, UInt64

_SOBOL_BITS = 53
_DIMENSION = 6


def sobol_integer_points_6d(n_points: int) -> UInt64[Array, "n_points 6"]:
    """Return exact 53-bit Gray-code integer Sobol points for 6 dimensions."""
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    if n_points > (1 << _SOBOL_BITS):
        raise ValueError(f"n_points must be at most {1 << _SOBOL_BITS}")
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("6-D 53-bit Sobol arithmetic requires jax_enable_x64=True")
    level = math.ceil(math.log2(n_points)) if n_points > 1 else 0
    return sobol_integer_points(level, _DIMENSION, bits=_SOBOL_BITS)[:n_points]


def scrambled_sobol_6d(key: PRNGKeyArray, n_points: int) -> Float[Array, "n_points 6"]:
    """Return LMS-scrambled + digitally shifted 6-D Sobol points in ``(0, 1)^6``."""
    scrambled = scramble_integers(
        sobol_integer_points_6d(n_points),
        method=LinearMatrixScramble(),
        key=key,
        bits=_SOBOL_BITS,
    )
    return (scrambled.astype(jnp.float64) + 0.5) / float(1 << _SOBOL_BITS)


__all__ = ["scrambled_sobol_6d", "sobol_integer_points_6d"]
