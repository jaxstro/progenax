"""Rotation of spherical equilibria by Lynden-Bell's (1960) velocity reversal.

A spherical cluster can rotate without leaving equilibrium. By Jeans' theorem a
steady distribution function in a spherical potential is a function of the energy
and the angular-momentum vector, and the density fixes only its part even in that
vector. Any part odd in it integrates to zero over velocities, so it adds rotation
while leaving the density, the potential and hence the equilibrium unchanged
(Lynden-Bell 1960, MNRAS 120, 204, p. 206, Eq. 4 and the paragraph after it).

Lynden-Bell's "demon" reverses the motions of stars that circulate against a chosen
axis. Here each star with ``L_z < 0`` about the axis is reversed with probability
``lam``. The reversal reflects the azimuthal velocity, ``v_phi -> -v_phi``. That
maps ``L_z -> -L_z`` and keeps ``|v|``, the energy and ``L^2 = r^2 (v_theta^2 +
v_phi^2)``. Applied to a non-rotating spherical DF ``f_2(E, L^2)``, it gives

    f = f_2(E, L^2) [1 + lam Sgn(L_z)],        0 <= lam <= 1,

which is ``f_2`` plus ``lam`` times the demon's antisymmetric deviation
``Sgn(L_z) f_2`` (p. 207). The result is non-negative and an exact equilibrium for
every spherical profile and DF in progenax: Plummer, EFF, King, Michie, LIMEPY,
Osipkov-Merritt, multimass, and Engine B. ``lam = 1`` is the demon's cluster, with
every star prograde.

Two properties make the construction exact for inference.

- Reflecting ``v_phi`` is continuous across ``L_z = 0``, where ``v_phi = 0``. A
  parameter that moves positions or velocities therefore has an exact pathwise
  derivative, with no boundary term. Reversing the whole velocity, as in the
  paper's wording, would jump in ``v_r`` at ``L_z = 0``.
- ``lam`` reaches a catalogue only through the discrete reversal labels. Its exact
  derivative is the single-label replacement term,
  :func:`lynden_bell_rotation_surrogate`. Differentiating the reversal itself in
  ``lam`` raises instead of returning a silent zero.

References:
    Lynden-Bell (1960) MNRAS 120, 204 -- spherical clusters can rotate
    Mohamed et al. (2020) JMLR 21, 132, Sec. 6 -- measure-valued derivatives
"""

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero
from jaxstro.numerics.gradient_estimators import bernoulli_label_surrogate
from jaxtyping import Array, Bool, Float


def _normalized_rotation_axis(axis: Float[Array, "3"]) -> Float[Array, "3"]:
    """Unit rotation axis. A concrete zero axis raises; a traced zero axis gives NaN."""
    axis_mag = jnp.linalg.norm(axis)
    try:
        if float(axis_mag) == 0.0:
            raise ValueError(
                "rotation axis is the zero vector; it has no rotation direction. "
                "Pass a nonzero axis (e.g. jnp.array([0., 0., 1.]))."
            )
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        pass  # traced axis cannot be checked; a zero axis then gives NaN, not a no-op
    return axis / axis_mag


def specific_angular_momentum_z(
    velocities: Float[Array, "N 3"],
    positions: Float[Array, "N 3"],
    axis: Float[Array, "3"],
) -> Float[Array, "N"]:
    """``L_z = (r x v) . n = v . (n x r)`` per unit mass about the unit axis ``n``."""
    n = _normalized_rotation_axis(axis)
    return jnp.sum(velocities * jnp.cross(n, positions), axis=1)


def _reflect_azimuthal(
    velocities: Float[Array, "N 3"],
    positions: Float[Array, "N 3"],
    axis: Float[Array, "3"],
) -> Float[Array, "N 3"]:
    """``v - 2 v_phi phi_hat`` with ``phi_hat = (n x r)/R``; identity on the axis.

    With ``c = n x r`` (``|c| = R``), ``v_phi phi_hat = (v . c) c / R^2``. On the
    axis itself (``R = 0``, a set of measure zero) ``L_z = 0`` and nothing is
    reflected; the denominator is sanitized only in that unselected branch.
    """
    c = jnp.cross(_normalized_rotation_axis(axis), positions)
    R2 = jnp.sum(c * c, axis=1, keepdims=True)
    off_axis = R2 > 0.0
    vc = jnp.sum(velocities * c, axis=1, keepdims=True)
    step = jnp.where(off_axis, 2.0 * vc / jnp.where(off_axis, R2, 1.0), 0.0)
    return velocities - step * c


@jax.custom_jvp
def _reversal_probability(lam: Float[Array, ""]) -> Float[Array, ""]:
    """``lam`` where it only sets discrete labels: a non-zero tangent raises."""
    return lam


def _reversal_probability_jvp(primals, tangents):
    (lam,) = primals
    (lam_dot,) = tangents
    if not isinstance(lam_dot, SymbolicZero):
        raise ValueError(
            "Lynden-Bell rotation: lam sets discrete reversal labels, so a catalogue "
            "has no pathwise derivative in lam (it would be a silent zero). For "
            "d E[observable] / d lam use lynden_bell_rotation_surrogate, the exact "
            "single-label replacement term."
        )
    return lam, jnp.zeros_like(lam)


_reversal_probability.defjvp(_reversal_probability_jvp, symbolic_zeros=True)


def lynden_bell_reversal_labels(
    velocities: Float[Array, "N 3"],
    positions: Float[Array, "N 3"],
    u_reverse: Float[Array, "N"],
    lam: Float[Array, ""],
    axis: Float[Array, "3"],
) -> Bool[Array, "N"]:
    """Stars the demon reverses: ``L_z < 0`` and ``u_reverse < lam``."""
    lz = specific_angular_momentum_z(velocities, positions, axis)
    return jax.lax.stop_gradient((lz < 0.0) & (u_reverse < lam))


def apply_lynden_bell_rotation(
    velocities: Float[Array, "N 3"],
    positions: Float[Array, "N 3"],
    u_reverse: Float[Array, "N"],
    lam: Float[Array, ""],
    axis: Float[Array, "3"],
) -> Float[Array, "N 3"]:
    """Rotate a spherical equilibrium by Lynden-Bell's (1960) velocity reversal.

    Each star with ``L_z < 0`` about ``axis`` has its azimuthal velocity reflected
    when ``u_reverse < lam``. Positions, speeds, energies and ``L^2`` are unchanged,
    so the density, the potential, the kinetic energy and the virial ratio are those
    of the input catalogue. The model is the equilibrium
    ``f = f_2 [1 + lam Sgn(L_z)]``. Its mean ``L_z`` is ``lam <|L_z|>`` and its
    mean streaming ``v_phi(R)`` is ``lam <|v_phi|>(R)``.

    Args:
        velocities: Velocities (N, 3) drawn from a non-rotating spherical DF.
        positions: Positions (N, 3), centred on the cluster.
        u_reverse: One uniform on [0, 1) per star, independent of the catalogue.
        lam: Reversal probability, 0 <= lam <= 1. Not differentiable here: use
            :func:`lynden_bell_rotation_surrogate` for d/d lam.
        axis: Rotation axis (3,), normalized internally; must be nonzero.

    Returns:
        Velocities (N, 3). Pathwise derivatives in positions and velocities are
        exact (the reflection is continuous across ``L_z = 0``).
    """
    labels = lynden_bell_reversal_labels(
        velocities, positions, u_reverse, _reversal_probability(lam), axis
    )
    reflected = _reflect_azimuthal(velocities, positions, axis)
    return jnp.where(labels[:, None], reflected, velocities)


def lynden_bell_rotation_surrogate(
    observable,
    velocities: Float[Array, "N 3"],
    positions: Float[Array, "N 3"],
    u_reverse: Float[Array, "N"],
    lam: Float[Array, ""],
    axis: Float[Array, "3"],
    *,
    probes=None,
) -> Float[Array, ""]:
    """Scalar whose value is ``observable(rotated velocities)`` and whose gradient is
    an unbiased estimate of ``d E[observable]`` in ``lam`` and in whatever moves the
    catalogue.

    Each star with ``L_z < 0`` is a Bernoulli label with probability ``lam``;
    stars with ``L_z >= 0`` have probability 0. The ``lam`` derivative is the
    single-label replacement term
    ``sum_i 1[L_z,i < 0] [g(i reversed) - g(i kept)]``
    (:func:`jaxstro.numerics.gradient_estimators.bernoulli_label_surrogate`). It is
    exact for any observable, additive or not. Derivatives in parameters that move
    positions and velocities are pathwise at fixed labels. Average over independent
    realizations for the expectation. ``probes`` (indices drawn uniformly with
    replacement) estimates the sum over stars without bias. First derivatives only.

    Args:
        observable: ``velocities (N, 3) -> scalar``. It may close over positions
            and other differentiable quantities.
        velocities, positions, u_reverse, lam, axis: as in
            :func:`apply_lynden_bell_rotation`.
        probes: Optional integer indices for the replacement sum.
    """
    lz = specific_angular_momentum_z(velocities, positions, axis)
    labels = lynden_bell_reversal_labels(
        velocities, positions, u_reverse, jax.lax.stop_gradient(lam), axis
    )
    reflected = _reflect_azimuthal(velocities, positions, axis)
    p = jnp.where(lz < 0.0, lam, jnp.zeros_like(lam))

    def from_labels(lab):
        return observable(jnp.where(lab[:, None] == 1, reflected, velocities))

    return bernoulli_label_surrogate(
        from_labels, p, labels.astype(jnp.arange(2).dtype), probes=probes
    )


__all__ = [
    "apply_lynden_bell_rotation",
    "lynden_bell_reversal_labels",
    "lynden_bell_rotation_surrogate",
    "specific_angular_momentum_z",
]
