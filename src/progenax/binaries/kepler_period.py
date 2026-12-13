"""Kepler's-third-law period <-> semi-major-axis conversions.

Deterministic scalar conversions (distinct from the period *distributions* in
:mod:`period`). Split out of :mod:`kepler` to keep that module focused on the
KeplerElements state machinery. All functions take an explicit ``G``.
"""

import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float


def compute_period(
    a: ArrayLike,
    M_total: ArrayLike,
    G: ArrayLike,
) -> Float[Array, "..."]:
    """
    Compute orbital period from semi-major axis using Kepler's 3rd law.

    Args:
        a: Semi-major axis [length units]
        M_total: Total binary mass [native mass units consistent with G]
        G: Gravitational constant (REQUIRED, no default)

    Returns:
        period: Orbital period [time units]

    Formula:
        T = 2π√(a³/(GM))

    Examples:
        >>> # Earth orbit: a=1 AU, M=1 M☉ → T≈1 year
        >>> G = 39.478  # AU³/Msun/yr²
        >>> T = compute_period(a=1.0, M_total=1.0, G=G)
        >>> print(f"Period: {T:.2f} years")
        Period: 1.00 years

        >>> # Stellar cluster orbit: a=1 pc, M=1000 M☉
        >>> G = 0.00450  # pc³/Msun/Myr²
        >>> T = compute_period(a=1.0, M_total=1000.0, G=G)
        >>> print(f"Period: {T:.2f} Myr")
        Period: 2.96 Myr

    References:
        Kepler's 3rd Law: T² ∝ a³/M
        Standard two-body relation; registry bundle progenaxkepler (background: Murray & Dermott 1999, Ch. 2)
    """
    # T = 2π a^{3/2} / √(GM), defined for a >= 0 and GM > 0. Written with a^{3/2}
    # so dT/da = 3π a^{1/2}/√(GM) is exact at a = 0 (it is zero there). Outside the
    # physical domain (a < 0 or GM <= 0) the result is NaN or inf, not a substitute.
    a = jnp.asarray(a)
    return 2.0 * jnp.pi * a**1.5 / jnp.sqrt(jnp.asarray(G) * jnp.asarray(M_total))


def period_to_semimajor_axis(
    period: ArrayLike,
    M_total: ArrayLike,
    G: ArrayLike,
) -> Float[Array, "..."]:
    """
    Compute semi-major axis from orbital period using Kepler's 3rd law.

    Args:
        period: Orbital period [time units]
        M_total: Total binary mass [native mass units consistent with G]
        G: Gravitational constant (REQUIRED, no default)

    Returns:
        a: Semi-major axis [length units]

    Formula:
        a = (GMT²/(4π²))^(1/3)

    Examples:
        >>> # Binary with 10 day period, M_total=2 M☉
        >>> G = 39.478  # AU³/Msun/yr²
        >>> P_yr = 10.0 / 365.25  # Convert days to years
        >>> a = period_to_semimajor_axis(P_yr, M_total=2.0, G=G)
        >>> print(f"Semi-major axis: {a:.3f} AU")
        Semi-major axis: 0.114 AU

        >>> # Star cluster binary: 10 Myr period, M_total=2 M☉
        >>> G = 0.00450  # pc³/Msun/Myr²
        >>> a = period_to_semimajor_axis(10.0, M_total=2.0, G=G)
        >>> print(f"Semi-major axis: {a:.2f} pc")
        Semi-major axis: 0.28 pc

    References:
        Kepler's 3rd Law: a³ ∝ T²M
        Standard two-body relation; registry bundle progenaxkepler (background: Murray & Dermott 1999, Ch. 2)
    """
    # a = (GM/(4π²))^{1/3} T^{2/3}, defined for T >= 0 and GM > 0. da/dT =
    # (2/3) a/T is the true derivative; it diverges as T -> 0, where a binary does
    # not exist. Outside the physical domain the result is NaN, not a substitute.
    gm = jnp.asarray(G) * jnp.asarray(M_total)
    return (gm / (4.0 * jnp.pi**2)) ** (1.0 / 3.0) * jnp.asarray(period) ** (2.0 / 3.0)


__all__ = ["compute_period", "period_to_semimajor_axis"]
