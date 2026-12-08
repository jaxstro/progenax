# progenax/src/progenax/cluster/_qmc.py
"""Pure-JAX 6-D Joe-Kuo Sobol sequence with 53-bit LMS randomization.

Direction polynomials and initial direction numbers for dimensions 1..6 follow
Joe & Kuo (2008), SIAM J. Sci. Comput. 30, 2635 (``new-joe-kuo-6.21201``).
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray, UInt64

_SOBOL_BITS = 53
_SOBOL_MASK = (1 << _SOBOL_BITS) - 1
_MATRIX_TAG = 0x4C4D5301
_SHIFT_TAG = 0x53484946

# Joe & Kuo (2008), new-joe-kuo-6.21201, dimensions 2..6 (dimension 1 is van der Corput).
_SOBOL_POLYNOMIALS_6D: tuple[tuple[int, int], ...] = (
    (1, 0),
    (2, 1),
    (3, 1),
    (3, 2),
    (4, 1),
)
_SOBOL_INITIAL_DIRECTIONS_6D: tuple[tuple[int, ...], ...] = (
    (1,),
    (1, 3),
    (1, 3, 1),
    (1, 1, 1),
    (1, 1, 3, 3),
)


@lru_cache(maxsize=None)
def _direction_numbers_6d_host() -> tuple[tuple[int, ...], ...]:
    """Return 53-bit Joe-Kuo direction integers for 6 dimensions."""
    bits = _SOBOL_BITS
    directions: list[list[int]] = [[0] * bits for _ in range(6)]
    for bit in range(1, bits + 1):
        directions[0][bit - 1] = 1 << (bits - bit)

    for axis in range(1, 6):
        degree, coefficient = _SOBOL_POLYNOMIALS_6D[axis - 1]
        initial = _SOBOL_INITIAL_DIRECTIONS_6D[axis - 1]
        initial_count = min(degree, bits)
        for bit in range(1, initial_count + 1):
            directions[axis][bit - 1] = initial[bit - 1] << (bits - bit)
        for bit in range(degree + 1, bits + 1):
            value = directions[axis][bit - degree - 1]
            value ^= value >> degree
            for offset in range(1, degree):
                if (coefficient >> (degree - 1 - offset)) & 1:
                    value ^= directions[axis][bit - offset - 1]
            directions[axis][bit - 1] = value

    return tuple(tuple(row) for row in directions)


@lru_cache(maxsize=None)
def _sobol_integer_points_6d_host(n_points: int) -> tuple[tuple[int, ...], ...]:
    """Return the first ``n_points`` 6-D integer Sobol points in Gray-code order."""
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    if n_points > (1 << _SOBOL_BITS):
        raise ValueError(f"n_points must be at most {1 << _SOBOL_BITS}")
    directions = _direction_numbers_6d_host()
    points: list[tuple[int, ...]] = [(0, 0, 0, 0, 0, 0)]
    for point in range(1, n_points):
        least_significant = (point & -point).bit_length() - 1
        prev = points[point - 1]
        points.append(
            tuple(prev[d] ^ directions[d][least_significant] for d in range(6))
        )
    return tuple(points)


def sobol_integer_points_6d(n_points: int) -> UInt64[Array, "n_points 6"]:
    """Return exact 53-bit Gray-code integer Sobol points for 6 dimensions."""
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("6-D 53-bit Sobol arithmetic requires jax_enable_x64=True")
    return jnp.asarray(_sobol_integer_points_6d_host(n_points), dtype=jnp.uint64)


def scrambled_sobol_6d(key: PRNGKeyArray, n_points: int) -> Float[Array, "n_points 6"]:
    """Return LMS-scrambled + digitally shifted 6-D Sobol points in ``(0, 1)^6``."""
    points = sobol_integer_points_6d(n_points)
    bits = _SOBOL_BITS

    matrix_key = jax.random.fold_in(key, _MATRIX_TAG)
    lower = jnp.tril(jax.random.bernoulli(matrix_key, shape=(6, bits, bits)))
    diagonal = jnp.arange(bits)
    lower = lower.at[:, diagonal, diagonal].set(True).astype(jnp.uint32)

    shifts = jnp.arange(bits - 1, -1, -1, dtype=jnp.uint64)
    point_bits = (jnp.right_shift(points[..., None], shifts) & jnp.uint64(1)).astype(
        jnp.uint32
    )
    transformed_bits = (
        jnp.einsum("dbk,ndk->ndb", lower, point_bits) & jnp.uint32(1)
    ).astype(jnp.uint64)
    place_values = jnp.left_shift(jnp.ones((bits,), dtype=jnp.uint64), shifts)
    transformed = jnp.sum(transformed_bits * place_values, axis=-1, dtype=jnp.uint64)

    shift_key = jax.random.fold_in(key, _SHIFT_TAG)
    digital_shift = jax.random.bits(
        shift_key, shape=(6,), dtype=jnp.uint64
    ) & jnp.uint64(_SOBOL_MASK)
    scrambled = jnp.bitwise_xor(transformed, digital_shift[None, :])
    return (scrambled.astype(jnp.float64) + 0.5) / float(1 << bits)


__all__ = ["scrambled_sobol_6d", "sobol_integer_points_6d"]
