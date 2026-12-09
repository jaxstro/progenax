"""Tidal physics utilities for star cluster ICs.

Computes tidal/Jacobi radii and applies tidal truncation.

References:
    King (1962) AJ 67, 471 - Point-mass tidal radius definition
    Binney & Tremaine (2008) "Galactic Dynamics" Section 8.3.1
    Baumgardt & Makino (2003) MNRAS 340, 227, Eq. 1 - logarithmic-potential
        (flat-rotation-curve) Jacobi radius implemented in
        jacobi_radius_isothermal
"""

from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array, Float

from .numerics import require_positive


def jacobi_radius(
    M_cluster: float,
    M_galaxy: float,
    R_galactic: float,
) -> float:
    """Compute Jacobi (tidal) radius for a cluster in a galaxy.

    The Jacobi radius is where the cluster's gravitational pull
    equals the tidal force from the galaxy (point mass approximation):

        r_J = R * (M_cluster / (3 * M_galaxy))^(1/3)

    This is the leading Hill approximation for a circular point-mass-host orbit.
    Radius alone does not determine whether an individual star is bound or
    how quickly it escapes.

    Args:
        M_cluster: Cluster mass [Msun]
        M_galaxy: Galaxy mass (enclosed within R) [Msun]
        R_galactic: Distance from galactic center [pc]

    Returns:
        Jacobi radius [pc]

    Note:
        This assumes a point-mass galaxy and circular orbit.
        For more realistic models, use galactic potential functions.

    Reference:
        King (1962) AJ 67, 471
        Binney & Tremaine (2008) Eq. 8.91
    """
    r_J = R_galactic * (M_cluster / (3.0 * M_galaxy)) ** (1.0 / 3.0)
    return r_J


def jacobi_radius_isothermal(
    M_cluster: float,
    V_circ: float,
    R_galactic: float,
    G: float,
) -> float:
    """Compute Jacobi radius for isothermal halo.

    For a singular isothermal sphere with circular velocity V_circ:

        r_J = (G * M_cluster / (2 * Omega^2))^(1/3)

    where Omega = V_circ / R is the angular velocity. Substituting Omega =
    V_circ / R_galactic, this is algebraically identical to the
    flat-rotation-curve form r_J = (G m_c / 2 V_G^2)^(1/3) R_G^(2/3) of
    Baumgardt & Makino (2003), MNRAS 340, 227, Eq. 1 (the N-body-calibrated
    primary; the factor of 2 rather than 3 is the signature of the logarithmic
    / flat-rotation-curve potential).

    Units (IMPORTANT): V_circ must be in the SAME length/time units as G, i.e.
    consistent with the rest of the unit system — pc/Myr for STELLAR, NOT km/s.
    The ecosystem's display convention quotes velocities in km/s, but G is in
    pc^3 Msun^-1 Myr^-2, so pass V_circ in pc/Myr (1 km/s = 1.0227 pc/Myr);
    mixing the two biases r_J by ~1.5% per the km/s->pc/Myr factor.

    Args:
        M_cluster: Cluster mass [Msun]
        V_circ: Circular velocity [pc/Myr for STELLAR — same units as G, not km/s]
        R_galactic: Distance from galactic center [pc]
        G: Gravitational constant [pc^3 Msun^-1 Myr^-2 for STELLAR]

    Returns:
        Jacobi radius [pc]

    Reference:
        Binney & Tremaine (2008) Section 8.3.1
        Baumgardt & Makino (2003) MNRAS 340, 227, Eq. 1 - the same relation,
            N-body-calibrated for clusters in a logarithmic Galactic potential.
    """
    Omega = V_circ / R_galactic
    r_J = (G * M_cluster / (2.0 * Omega**2)) ** (1.0 / 3.0)
    return r_J


@jax.custom_jvp
def _truncation_weight(
    signed_dist: Float[Array, "N"],
    width: Float[Array, ""],
) -> Float[Array, "N"]:
    """Hard membership weight ``1[signed_dist >= 0]`` with a smooth surrogate grad.

    ``signed_dist = r_t - r_i`` (>=0 inside the truncation radius). The forward
    pass is an EXACT Heaviside step (sharp truncation); the custom JVP replaces
    the (delta-function) true derivative with a logistic surrogate of scale
    ``width`` — a straight-through estimator — as a surrogate tangent for the membership weight. The exact fixed-catalogue
    map is piecewise constant in its membership and jumps at crossings; this
    tangent is not its ordinary derivative. ``width``'s own tangent is intentionally ignored (it is a
    gradient-smoothing hyperparameter, not an inference target).

    Reference:
        Bengio, Léonard & Courville (2013) arXiv:1308.3432 (straight-through estimator)
    """
    return jnp.where(signed_dist >= 0.0, 1.0, 0.0)


@_truncation_weight.defjvp
def _truncation_weight_jvp(primals, tangents):
    signed_dist, width = primals
    sd_dot, _width_dot = tangents
    primal_out = _truncation_weight(signed_dist, width)
    s = jax.nn.sigmoid(signed_dist / width)
    surrogate = s * (1.0 - s) / width  # logistic bump; integrates to 1
    return primal_out, surrogate * sd_dot


@jax.custom_jvp
def _membership_no_derivative(signed_dist: Float[Array, "N"]) -> Float[Array, "N"]:
    """Hard membership ``1[signed_dist >= 0]`` that refuses differentiation.

    The membership of a fixed catalogue is piecewise constant in ``r_t`` and in
    the positions; its derivative is zero almost everywhere plus delta functions at
    crossings, so no pointwise tangent is correct. Any non-zero tangent raises at
    trace time instead of returning a silent zero.
    """
    return jnp.where(signed_dist >= 0.0, 1.0, 0.0)


def _membership_no_derivative_jvp(primals, tangents):
    (signed_dist,) = primals
    (sd_dot,) = tangents
    if not isinstance(sd_dot, SymbolicZero):
        raise ValueError(
            "apply_tidal_truncation: the membership of a fixed catalogue has no "
            "pointwise derivative with respect to r_t or the positions (it jumps at "
            "crossings). For d/dr_t draw from the truncated profile instead: "
            "build_cluster(PlummerProfile(...), tidal_radius=r_t), whose radii are "
            "smooth in r_t. grad_width>0 gives a surrogate for optimization only."
        )
    primal_out = _membership_no_derivative(signed_dist)
    return primal_out, jnp.zeros_like(primal_out)


_membership_no_derivative.defjvp(_membership_no_derivative_jvp, symbolic_zeros=True)


def apply_tidal_truncation(
    positions: Float[Array, "N 3"],
    velocities: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    r_t: float,
    grad_width: Optional[float] = None,
) -> Tuple[
    Float[Array, "N 3"], Float[Array, "N 3"], Float[Array, "N"], Float[Array, "N"]
]:
    """Sharp tidal membership cut with static shape and explicit AD boundary.

    Particles with ``r > r_t`` are removed by setting their mass to zero, so
    they contribute nothing to mass-weighted quantities (energy, virial, COM).
    The forward pass is an exact hard cut.

    By default (``grad_width=None``), differentiating through the membership step
    (with respect to ``r_t`` or to positions that can cross it) raises
    ``ValueError`` at trace time: a fixed catalogue's membership has no pointwise
    derivative, and a silent zero would be wrong. For an exact ``d/dr_t`` draw from
    the truncated profile (``build_cluster(..., tidal_radius=r_t)``). Passing a
    positive ``grad_width`` enables a logistic straight-through surrogate (width
    ``grad_width * r_t``) for optimization loops only; it is not a derivative and
    is invalid for Fisher forecasts or parameter uncertainties.

    .. warning::
       The survivors keep the velocities they were drawn with for the UNtruncated
       potential. Removing outer mass generally changes the relation between
       density, potential and velocities; it does not construct a stationary
       equilibrium. A virial rescale sets a global energy ratio but does not
       restore a stationary DF. Use a consistent finite lowered model when
       that equilibrium is required, and check the numerical domain.

    Args:
        positions: Particle positions (N, 3)
        velocities: Particle velocities (N, 3)
        masses: Particle masses (N,)
        r_t: Positive tidal truncation radius [same length units as ``positions``]
        grad_width: Optional surrogate-gradient smoothing scale as a fraction of
            ``r_t`` (default ``None``: differentiating the membership raises). When
            positive, enables the straight-through surrogate tangent without
            changing the exact forward cut. The width's own tangent is ignored.

    Returns:
        Tuple ``(positions, velocities, masses_truncated, keep_mask)``, all
        length ``N``:
        - ``positions``, ``velocities``: unchanged (truncated particles are left
          in place — never moved to ``inf``, which would give ``0 * inf = nan``
          in mass-weighted sums).
        - ``masses_truncated``: masses with ``r > r_t`` entries set to 0.
        - ``keep_mask``: boolean (N,), ``True`` where ``r <= r_t`` (use this to
          filter NUMBER-based downstream quantities, which still see the
          zero-mass "ghost" particles).

    Note:
        Sharp cutoff. For a physically smooth truncation consistent with King
        models, use the King profile directly.
    """
    require_positive(r_t, "r_t")
    r_sq = jnp.sum(positions**2, axis=1)
    nonzero = r_sq > 0.0
    radii = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, r_sq, 1.0)), 0.0)
    if grad_width is None:
        weights = _membership_no_derivative(r_t - radii)
    else:
        require_positive(grad_width, "grad_width")
        width = grad_width * r_t
        weights = _truncation_weight(r_t - radii, width)
    masses_truncated = masses * weights
    keep_mask = radii <= r_t
    return positions, velocities, masses_truncated, keep_mask


def fill_factor_to_r_h(
    fill_factor: float,
    r_J: float,
) -> float:
    """Convert fill factor to half-mass radius.

    The fill (Roche-filling) factor is *defined* as the ratio of the half-mass
    radius to the Jacobi radius, ``fill_factor = r_h / r_J``; this function
    simply inverts that definition, ``r_h = fill_factor * r_J``. This is a
    definitional ratio (the "fill factor" / "tidally filling" terminology is
    later community usage), NOT a relation derived from any single source.

    Typical values:
        - fill_factor ~ 0.05-0.15: Compact, tidally underfilling
        - fill_factor ~ 0.15-0.30: Typical globular cluster
        - fill_factor ~ 0.30-0.50: Tidally filling

    Args:
        fill_factor: r_h / r_J ratio (typically 0.05 to 0.5)
        r_J: Jacobi radius [length units]

    Returns:
        Half-mass radius r_h [length units]
    """
    return fill_factor * r_J


__all__ = [
    "jacobi_radius",
    "jacobi_radius_isothermal",
    "apply_tidal_truncation",
    "fill_factor_to_r_h",
]
