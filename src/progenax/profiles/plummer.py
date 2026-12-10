# progenax/src/progenax/profiles/plummer.py
"""
Plummer (1911) density profile as Equinox module.

Implements SpatialProfile protocol for use with IC assembly.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from progenax.numerics import require_positive


class PlummerProfile(eqx.Module):
    """
    Plummer (1911) spherical density profile.

    ρ(r) = (3M / 4πa³) × (1 + r²/a²)^(-5/2)

    Attributes:
        r_h: Half-mass radius [length units]
        a: Scale radius [length units] (computed from r_h)

    References:
        Plummer (1911) MNRAS 71, 460

    Examples:
        >>> profile = PlummerProfile(r_h=1.0)  # 1 pc
        >>> masses = jnp.ones(100)
        >>> key = jax.random.PRNGKey(42)
        >>> positions = profile.sample_positions(masses, key)
    """

    r_h: Float[Array, ""]
    a: Float[Array, ""]

    def __init__(self, r_h: float = 1.0):
        """
        Initialize Plummer profile.

        Args:
            r_h: Half-mass radius [length units]
        """
        require_positive(r_h, "PlummerProfile r_h")
        r_h_arr = jnp.asarray(r_h, dtype=jnp.float64)
        # Scale radius from half-mass radius
        # From Plummer CDF: M(<r_h)/M = 0.5 = r_h³ / (r_h² + a²)^(3/2)
        # Solving: a = r_h * sqrt((1 - 0.5^(2/3)) / 0.5^(2/3))
        a = r_h_arr * jnp.sqrt((1.0 - 0.5 ** (2 / 3)) / 0.5 ** (2 / 3))
        object.__setattr__(self, "r_h", r_h_arr)
        object.__setattr__(self, "a", a)

    def sample_positions(
        self,
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
    ) -> Float[Array, "N 3"]:
        """
        Sample 3D positions from Plummer density profile.

        Uses inverse CDF for radii + isotropic angles.

        Args:
            masses: Particle masses (N,) [Msun]. Note: Only the array
                length is used to determine N; mass values are not used
                for position sampling in this profile.
            key: JAX random key

        Returns:
            Cartesian positions (N, 3) [length units]
        """
        N = len(masses)
        key_r, key_theta, key_phi = jax.random.split(key, 3)

        # Sample radii via inverse CDF
        u = jax.random.uniform(key_r, (N,))
        radii = self._sample_radii(u)

        # Sample isotropic angles
        cos_theta = jax.random.uniform(key_theta, (N,), minval=-1.0, maxval=1.0)
        phi = jax.random.uniform(key_phi, (N,), minval=0.0, maxval=2 * jnp.pi)

        # Convert to Cartesian
        sin_theta = jnp.sqrt(1.0 - cos_theta**2)
        x = radii * sin_theta * jnp.cos(phi)
        y = radii * sin_theta * jnp.sin(phi)
        z = radii * cos_theta

        positions = jnp.stack([x, y, z], axis=1)

        return positions

    @jax.jit
    def _sample_radii(self, u: Float[Array, "N"]) -> Float[Array, "N"]:
        """
        Sample radii from Plummer profile via inverse CDF.

        Plummer cumulative mass: M(<r) / M_total = r³ / (r² + a²)^(3/2)

        Inverse: r = a × sqrt(u^(2/3) / (1 - u^(2/3)))

        Args:
            u: Uniform random [0,1]

        Returns:
            Radii [length units]

        Note:
            Evaluated without cancellation: for u >= 1/8 as
            r = a / sqrt(expm1(-(2/3) ln u)), which keeps full relative accuracy
            as u -> 1 (the outer halo); below 1/8 as a u^(1/3) / sqrt(1 - u^(2/3)),
            which keeps it as u -> 0 (the exponential form loses 460 eps at
            u = 1e-300). Against 50 digits: <= 2e-15 relative for u in [0, 1 - 2^-53].
            u = 0 gives r = 0 exactly; the untruncated tail is drawn as it is (the
            former clamp of u to [1e-12, 1 - 1e-12] moved draws below 1e-12 to
            r = 1e-4 a and capped the halo at 1.2e6 a).
        """
        outer = u >= 0.125
        c = jnp.cbrt(jnp.where(outer, 0.0, u))
        inner_r = c * jax.lax.rsqrt(1.0 - c * c)
        outer_r = jax.lax.rsqrt(jnp.expm1(-(2.0 / 3.0) * jnp.log(jnp.where(outer, u, 0.5))))
        return self.a * jnp.where(outer, outer_r, inner_r)

    def sample_radii_truncated(
        self, u: Float[Array, "N"], r_t: Float[Array, ""]
    ) -> Float[Array, "N"]:
        """Radii drawn from the Plummer profile truncated at ``r_t``.

        ``r_i = F^{-1}(u_i F(r_t))`` with ``F(r) = r^3/(r^2+a^2)^{3/2}`` and the
        analytic inverse ``r = a y^{1/3} / sqrt(1 - y^{2/3})`` at ``y = u F(r_t) < 1``.
        Every radius lies in ``[0, r_t]`` and is a smooth function of ``r_t`` at
        fixed ``u``: ``dr_i/dr_t = u_i f(r_t) / f(r_i)`` with ``f = dF/dr``, the
        exact pathwise derivative (its expectation carries the boundary flux).
        """
        y = u * self.enclosed_mass_fraction(r_t)
        positive = y > 0.0
        y_safe = jnp.where(positive, y, 0.5)
        y13 = jnp.cbrt(y_safe)
        r = self.a * y13 / jnp.sqrt(1.0 - y13 * y13)
        return jnp.where(positive, r, 0.0)

    def sample_positions_truncated(
        self,
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        r_t: Float[Array, ""],
    ) -> Float[Array, "N 3"]:
        """Positions from the Plummer profile truncated at ``r_t`` (isotropic angles).

        Uses the same key split as :meth:`sample_positions`, so at fixed key the
        truncated and untruncated draws share every uniform deviate.
        """
        N = len(masses)
        key_r, key_theta, key_phi = jax.random.split(key, 3)
        u = jax.random.uniform(key_r, (N,))
        radii = self.sample_radii_truncated(u, r_t)
        cos_theta = jax.random.uniform(key_theta, (N,), minval=-1.0, maxval=1.0)
        phi = jax.random.uniform(key_phi, (N,), minval=0.0, maxval=2 * jnp.pi)
        sin_theta = jnp.sqrt(1.0 - cos_theta**2)
        return jnp.stack(
            [radii * sin_theta * jnp.cos(phi), radii * sin_theta * jnp.sin(phi),
             radii * cos_theta],
            axis=1,
        )

    def characteristic_radius(self) -> Float[Array, ""]:
        """
        Return characteristic radius (r_h for Plummer).

        Returns:
            Half-mass radius [length units]
        """
        return self.r_h

    def enclosed_mass_fraction(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """
        Cumulative Plummer mass (== number, equal-mass) fraction M(<r)/M_total.

        The Plummer CDF  M(<r)/M = r³ / (r² + a²)^(3/2)  inverts the
        unclipped interior of :meth:`_sample_radii`; the sampler clips uniform
        draws at its endpoints. For an equal-mass population
        the enclosed *number* fraction equals the enclosed *mass* fraction, so this
        supplies the expected per-shell occupancy p_k = F(r_{k+1}) - F(r_k) that a
        Poisson number-density likelihood differentiates (the N(r) Fisher channel).
        Smooth and fully differentiable in r and in r_h (through a). r may be any
        shape; r=0 → 0, r→∞ → 1.

        Args:
            r: Radial distances [length units]. Can be any shape.

        Returns:
            Enclosed mass/number fraction at each radius (same shape as input).
        """
        return r**3 / (r**2 + self.a**2) ** 1.5

    def density(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """
        Unnormalized density profile ρ(r) ∝ (1 + r²/a²)^(-5/2).

        The Plummer density profile normalized would be:
            ρ(r) = (3M / 4πa³) × (1 + r²/a²)^(-5/2)

        This method returns the unnormalized form, useful for plotting
        and analysis with jaxstroviz.

        Args:
            r: Radial distances [length units]. Can be any shape.

        Returns:
            Unnormalized density at each radius (same shape as input)
        """
        return jnp.power(1.0 + (r / self.a) ** 2, -2.5)


__all__ = ["PlummerProfile"]
