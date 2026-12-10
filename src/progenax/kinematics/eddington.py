"""Osipkov-Merritt (Merritt 1985) velocity directions shared by the velocity DFs.

`assign_om_directions` turns per-particle speeds into Cartesian velocities. With
anisotropy_radius=None this is isotropic (random 3-D direction); with r_a set it uses
the "stretched isotropic" split that realises the Osipkov-Merritt anisotropy
sigma_r^2/sigma_t^2 = 1 + r^2/r_a^2 exactly (Merritt 1985, Eq. 15):

    draw a global isotropic unit vector n and let y = position/r_a,
    h = sqrt(1 + y.y). Then v = s [n/h + y(y.n)/(h(h+1))].

The radial eigenvalue is 1 and both tangential eigenvalues are 1/h.
This representation is smooth at zero position for fixed s and finite r_a>0.

The Eddington DFs themselves (inversion, moments, exact speed draws) live in
:mod:`progenax.kinematics.eddington_df`.

See docs/website/99-bibliography/per-paper/merritt-1985.md.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray


def assign_om_directions(
    key: PRNGKeyArray,
    positions: Float[Array, "N 3"],
    speeds: Float[Array, "N"],
    r_a,
) -> Float[Array, "N 3"]:
    """Assign Cartesian velocities to per-particle speeds.

    r_a is None      -> isotropic (random 3-D direction; byte-identical to the
                        legacy path).
    r_a scalar       -> Osipkov-Merritt stretched split realising
                        beta(r) = r^2/(r^2 + r_a^2).
    r_a (N,) array   -> PER-STAR anisotropy radii (Engine B: r_a_j[component_id]);
                        the stretch broadcasts radii / r_a elementwise. Non-finite
                        entries (inf = isotropic component) give stretch exactly 1
                        via the finite/inf double-where (gradient-safe: no inf
                        enters the graph). A scalar is broadcast to per-star shape
                        first, so scalar == array-of-same-scalar bit-identically.
    The OM branch applies a smooth Cartesian stretch to a global isotropic
    direction. For fixed speeds and finite positive r_a, position derivatives
    exist at the origin. The speed sampler has its own differentiation contract.
    """
    N = positions.shape[0]
    dirs = jax.random.normal(key, shape=(N, 3))
    # A Gaussian 3-vector is nonzero with probability one.
    dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)
    if r_a is None:
        return speeds[:, None] * dirs

    ra_arr = jnp.broadcast_to(jnp.asarray(r_a), (N,))
    finite = jnp.isfinite(ra_arr)
    ra_safe = jnp.where(finite, ra_arr, 1.0)
    inverse_ra = jnp.where(finite, 1.0 / ra_safe, 0.0)
    y = positions * inverse_ra[:, None]
    h = jnp.sqrt(1.0 + jnp.sum(y**2, axis=1))
    # Equivalent to b I + (1-b) r_hat r_hat^T, without division by radius.
    projection = jnp.sum(y * dirs, axis=1)
    directions = dirs / h[:, None] + y * (projection / (h * (h + 1)))[:, None]
    return speeds[:, None] * directions


__all__ = ["assign_om_directions"]
