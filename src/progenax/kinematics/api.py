"""
Velocity sampling API for progenax initial conditions.

Provides a unified pipeline for velocity generation:
    DF sampling → rotation → optional virial rescaling

This module combines the individual DF modules with optional rotation and an
optional virial rescale. Radial anisotropy (Osipkov-Merritt) is an intrinsic
property of the velocity DF itself (pass ``anisotropy_radius`` to the DF), not a
separate pipeline stage.

Example:
    >>> from progenax.kinematics import (
    ...     PlummerVelocityDF,
    ...     VelocityModel,
    ...     RotationParams,
    ...     sample_velocities_pipeline,
    ... )
    >>> import jax
    >>> import jax.numpy as jnp
    >>>
    >>> # Radially anisotropic Plummer DF, rotated by Lynden-Bell reversal (lam=0.5).
    >>> model = VelocityModel(
    ...     df=PlummerVelocityDF(r_h=1.0, anisotropy_radius=2.0),
    ...     rotation=RotationParams(lam=0.5),
    ... )
    >>>
    >>> # Sample velocities
    >>> key = jax.random.PRNGKey(42)
    >>> positions = jnp.zeros((100, 3))  # from spatial sampling
    >>> masses = jnp.ones(100)
    >>> from jaxstro.units import STELLAR
    >>> velocities = sample_velocities_pipeline(
    ...     key, positions, masses, model=model, G=STELLAR.G
    ... )
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, PRNGKeyArray

from progenax.dynamics.virial import rescale_velocities_to_virial
from progenax.kinematics.rotation import apply_lynden_bell_rotation

# Single source of truth for the VelocityDF protocol (audit A1): re-exported
# here so progenax.kinematics.api.VelocityDF stays importable, but defined once
# in progenax.protocols to prevent structural drift.
from progenax.protocols import VelocityDF


class RotationParams(eqx.Module):
    """Lynden-Bell (1960) rotation of a spherical equilibrium.

    Stars with ``L_z < 0`` about ``axis`` have ``v_phi`` reflected with probability
    ``lam`` (0 <= lam <= 1). The result, ``f = f_2 [1 + lam Sgn(L_z)]``, is an exact
    equilibrium with the density and energies of the non-rotating DF ``f_2``
    (:mod:`progenax.kinematics.rotation`).

    Attributes:
        lam: Reversal probability; 1 makes every star prograde.
        axis: Rotation axis (3,); None is the z axis. Normalized internally.

    References:
        Lynden-Bell (1960) MNRAS 120, 204
    """

    lam: float = 0.0
    # Default z-axis if None; static: a plain-Python config tuple, not a leaf
    axis: Optional[tuple[float, float, float]] = eqx.field(static=True, default=None)


# fold_in label of the PRNG stream for the reversal uniforms (a stream identifier).
_ROTATION_STREAM = 0x4C42


class VelocityModel(eqx.Module):
    """Complete velocity model specification.

    Bundles a distribution function with optional rotation and a target virial
    ratio. Radial anisotropy is a property of the DF itself: pass
    ``anisotropy_radius`` to PlummerVelocityDF/EFFVelocityDF for an Osipkov-Merritt
    DF (beta(r)=r^2/(r^2+r_a^2)).

    Attributes:
        df: Velocity distribution function (PlummerVelocityDF, KingVelocityDF, etc.;
            anisotropic DFs supply their own radial anisotropy).
        rotation: Optional rotation parameters.
        target_Q: Target kinetic-to-potential energy ratio Q = T / |V|, or None
            to skip virial rescaling. The velocity pipeline still removes the
            centre-of-mass velocity. Setting Q=0.5 imposes the virial energy
            ratio; it does not establish a stationary distribution or repair
            an inconsistent density-DF pairing.

    Example:
        >>> model = VelocityModel(
        ...     df=PlummerVelocityDF(r_h=1.0, anisotropy_radius=2.0),
        ...     rotation=RotationParams(lam=0.5),
        ... )
    """

    df: VelocityDF
    rotation: Optional[RotationParams] = None
    target_Q: Optional[float] = None


def sample_velocities_pipeline(
    key: PRNGKeyArray,
    positions: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    model: VelocityModel,
    G: float,
) -> Float[Array, "N 3"]:
    """Velocity pipeline: DF sampling -> rotation -> optional virial rescale.

    This is the main entry point for velocity generation in progenax. Radial
    anisotropy lives on the DF (pass ``anisotropy_radius``), so the pipeline only
    layers optional rotation and an optional virial rescale on top of the DF sample.

    Pipeline stages:
        1. Sample velocities from distribution function (model.df; carries any
           Osipkov-Merritt anisotropy intrinsically)
        2. Apply Lynden-Bell rotation if configured (speeds unchanged)
        3. Rescale to target virial ratio (only if model.target_Q is not None),
           then remove COM motion

    Args:
        key: JAX random key.
        positions: Particle positions (N, 3) [length units].
        masses: Particle masses (N,) [mass units].
        model: VelocityModel specifying DF + rotation + target Q.
        G: Gravitational constant (REQUIRED, explicit-units policy; e.g. ``STELLAR.G``).

    Returns:
        velocities: Particle velocities (N, 3) [velocity units].

    Example:
        >>> from progenax.kinematics import (
        ...     PlummerVelocityDF, VelocityModel, sample_velocities_pipeline
        ... )
        >>> import jax
        >>>
        >>> from jaxstro.units import STELLAR
        >>> model = VelocityModel(df=PlummerVelocityDF(r_h=1.0), target_Q=0.5)
        >>> key = jax.random.PRNGKey(42)
        >>> velocities = sample_velocities_pipeline(
        ...     key, positions, masses, model, G=STELLAR.G
        ... )

    Notes:
        - All stages are JAX-compatible and differentiable
        - Virial rescaling uses O(N^2) pairwise potential energy calculation
        - COM motion is removed after rescaling
    """
    # Stage 1: DF sampling (the DF is the only source of randomness in the pipeline).
    v = model.df.sample_velocities(positions, masses, key, G=G)

    # Stage 2: Lynden-Bell rotation. Its uniforms come from a separate stream of
    # the key, so the rotated catalogue is the non-rotating one star for star.
    if model.rotation is not None:
        axis = (
            jnp.array([0.0, 0.0, 1.0])
            if model.rotation.axis is None
            else jnp.array(model.rotation.axis)
        )
        u_reverse = jax.random.uniform(
            jax.random.fold_in(key, _ROTATION_STREAM), (positions.shape[0],)
        )
        v = apply_lynden_bell_rotation(
            v, positions, u_reverse, model.rotation.lam, axis
        )

    # Stage 3: Optional virial rescaling. target_Q=None keeps the DF's native
    # equilibrium (Plummer/King/EFF are already sampled in detailed equilibrium);
    # pass a float only to deliberately force an overall virial ratio.
    #
    # Rotation (Stage 2) leaves every speed unchanged, so it does not alter Q.
    if model.target_Q is not None:
        v = rescale_velocities_to_virial(
            positions=positions,
            velocities=v,
            masses=masses,
            G=G,
            target_Q=model.target_Q,
        )

    # Remove COM motion
    M_total = jnp.sum(masses)
    v_com = jnp.sum(masses[:, None] * v, axis=0) / M_total
    v = v - v_com

    return v


__all__ = [
    "VelocityDF",
    "RotationParams",
    "VelocityModel",
    "sample_velocities_pipeline",
]
