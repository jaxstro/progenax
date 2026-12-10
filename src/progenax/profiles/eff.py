# progenax/src/progenax/profiles/eff.py
"""
EFF (Elson-Fall-Freeman 1987) cluster profile.

Implements the EFF truncated power-law density profile commonly used for
young compact star clusters.

References:
    Elson, Fall & Freeman (1987), ApJ, 323, 54 - Original EFF paper
    Cabrera-Ziri et al. (2016), MNRAS, 457, 809 - EFF fits to young clusters
    Krumholz et al. (2019), ARA&A, 57, 227 - Star cluster structure review
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float, PRNGKeyArray

# Error control of the enclosed-mass integrals (same as the Jeans and Poisson solves).
_RTOL = 1e-10
_ATOL = 1e-30
_MAX_STEPS = 4096


def _integrand(t, a, gamma, r_t):
    """``(t^2 rho, t rho)`` at ``t = r/r_t``, with ``rho = (1 + r^2/a^2)^(-gamma/2)``."""
    rho = jnp.power(1.0 + (r_t * t / a) ** 2, -gamma / 2.0)
    return jnp.stack([t * t * rho, t * rho], axis=-1)


def _mass_integrals(a, gamma, r_t):
    """Dense solution of ``m(t) = int_0^t t'^2 rho(r_t t') dt'`` and
    ``n(t) = int_0^t t' rho(r_t t') dt'`` on ``t = r / r_t`` in ``[0, 1]``.

    ``rho = (1 + r^2/a^2)^(-gamma/2)`` (``rho(0) = 1``). ``m`` gives the enclosed
    mass, ``M(<r) = 4 pi rho_0 r_t^3 m(r/r_t)``; ``n`` gives the outer-shell
    potential term ``int_r^{r_t} rho s ds = r_t^2 (n(1) - n(r/r_t))``.
    ``DirectAdjoint`` differentiates the solve in forward and reverse mode.
    """
    return diffrax.diffeqsolve(
        diffrax.ODETerm(lambda t, y, args: _integrand(t, *args)),
        diffrax.Tsit5(),
        t0=0.0,
        t1=1.0,
        dt0=None,
        y0=jnp.zeros(2, dtype=jnp.result_type(a, gamma, r_t, float)),
        args=(a, gamma, r_t),
        saveat=diffrax.SaveAt(t1=True, dense=True),
        stepsize_controller=diffrax.PIDController(rtol=_RTOL, atol=_ATOL),
        adjoint=diffrax.DirectAdjoint(),
        max_steps=_MAX_STEPS,
    )


@jax.custom_jvp
def _dense_integrals(sol, t, a, gamma, r_t):
    """``(m(t), n(t))`` from the dense solution; ``d/dt`` is the exact integrand.

    The interpolant's own slope is good to ~1e-7 only; by the fundamental theorem
    of calculus the slope of an integral is its integrand, so the force
    ``G M(<r) / r^2`` follows exactly from the potential (Gauss's law).
    """
    return sol.evaluate(t)


@_dense_integrals.defjvp
def _dense_integrals_jvp(primals, tangents):
    sol, t, a, gamma, r_t = primals
    d_sol, d_t, _, _, _ = tangents
    y, dy = jax.jvp(lambda s: s.evaluate(t), (sol,), (d_sol,))
    return y, dy + _integrand(t, a, gamma, r_t) * d_t


class EFFProfile(eqx.Module):
    """
    EFF (Elson-Fall-Freeman 1987) truncated power-law profile.

    3-D volume density:
        rho(r) = rho_0 * (1 + r^2/a^2)^{-gamma/2}  for r <= r_t
               = 0                                   for r > r_t

    Provenance note: Elson, Fall & Freeman (1987) Eq. 1 defines this functional
    form as the *projected surface brightness* mu(r), with gamma the surface
    (projected) slope (their median ~2.6). Here we adopt the same form as the
    3-D *volume* density -- the standard N-body / IC-code convention -- so this
    ``gamma`` is a 3-D density slope, offset by ~1 from EFF87's surface slope
    (Abel projection of r^-gamma gives a surface slope gamma-1). At gamma=5 the
    form reduces exactly to Plummer. No closed-form DF; velocities are assigned
    via Eddington inversion in kinematics.EFFVelocityDF.

    The enclosed mass and the potential come from one error-controlled ODE solve
    (Tsit5, rtol 1e-10, dense output) of the two radial integrals, made once at
    construction; radii are drawn by the certified inverse of the exact mass CDF,
    as for King. Measured against the closed forms at gamma = 2, 3, 4, 5 (r_t = 30 a,
    2026-12-10): CDF and potential to 3e-10 relative, d CDF / d gamma to 2e-10. The
    former 1000-node table, linearly interpolated, was off by 1e-3 in the core.

    Attributes:
        a: Scale radius [length units]
        gamma: 3-D density power-law slope (rho ~ r^-gamma at r >> a)
               - gamma=3.0: typical young-cluster 3-D slope
               - gamma=5.0: reduces to the Plummer profile
        r_t: Tidal/truncation radius [length units]
        mass_solution: dense solution of the two mass integrals in ``t = r/r_t``

    References:
        Elson, Fall & Freeman (1987), ApJ, 323, 54 (Eq. 1 = surface brightness,
        used here as the 3-D volume density; see docs bibliography note).
    """

    a: Float[Array, ""]
    gamma: Float[Array, ""]
    r_t: Float[Array, ""]
    mass_solution: diffrax.Solution

    def __init__(
        self,
        a: float = 1.0,
        gamma: float = 3.0,
        r_t: float = 10.0,
    ):
        """
        Args:
            a: Scale radius [length units] (core-like region)
               Typical values: 0.3-1.0 pc for young massive clusters
            gamma: Power-law index (concentration parameter)
                   Typical value: gamma=3.0 for young clusters
            r_t: Tidal/truncation radius [length units]
                 Typical values: 5-20 pc for young compact clusters
        """
        self.a = jnp.asarray(a, dtype=jnp.float64)
        self.gamma = jnp.asarray(gamma, dtype=jnp.float64)
        self.r_t = jnp.asarray(r_t, dtype=jnp.float64)
        self.mass_solution = _mass_integrals(self.a, self.gamma, self.r_t)

    def _integrals(self, r):
        """``(m(t), n(t), m(1), n(1))`` at ``t = r/r_t`` (``t`` clipped to the
        support ``[0, 1]``; beyond ``r_t`` both integrals are constant)."""
        t = jnp.clip(jnp.asarray(r, dtype=jnp.float64) / self.r_t, 0.0, 1.0)
        y = jnp.vectorize(
            lambda tt: _dense_integrals(
                self.mass_solution, tt, self.a, self.gamma, self.r_t
            ),
            signature="()->(k)",
        )(t)
        y1 = self.mass_solution.ys[-1]
        return t, y[..., 0], y[..., 1], y1[0], y1[1]

    def cdf(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Mass fraction ``M(<r)/M`` (exactly 1 at and beyond ``r_t``)."""
        _, m, _, m1, _ = self._integrals(r)
        return m / m1

    def radial_pdf(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """``dF/dr = r^2 rho(r) / (r_t^3 m(1))``, the radius density of the mass CDF."""
        r = jnp.asarray(r, dtype=jnp.float64)
        m1 = self.mass_solution.ys[-1][0]
        return (r / self.r_t) ** 2 * self.density(r) / (self.r_t * m1)

    def potential(
        self, r: Float[Array, "..."], M: Float[Array, ""], G: Float[Array, ""]
    ) -> Float[Array, "..."]:
        """Gravitational potential of the truncated cluster of total mass ``M``.

        ``Phi(r) = -G [M(<r)/r + 4 pi rho_0 int_r^{r_t} rho s ds]``
        ``       = -(G M / (r_t m(1))) [m(t)/t + n(1) - n(t)]`` inside ``r_t``, and
        ``-G M / r`` outside. At the centre ``m(t)/t -> 0``.
        """
        r = jnp.asarray(r, dtype=jnp.float64)
        t, m, n, m1, n1 = self._integrals(r)
        has = t > 0.0
        m_over_t = jnp.where(has, m / jnp.where(has, t, 1.0), 0.0)
        inside = -G * M / (self.r_t * m1) * (m_over_t + n1 - n)
        exterior = r >= self.r_t
        return jnp.where(exterior, -G * M / jnp.where(exterior, r, self.r_t), inside)

    def sample_positions(
        self,
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
    ) -> Float[Array, "N 3"]:
        """
        Sample particle positions from EFF density profile.

        Radii by the certified inverse of the exact mass CDF; isotropic directions.

        Args:
            masses: Particle masses [mass units]. Note: Only the array
                length is used to determine N; mass values are not used
                for position sampling in this profile.
            key: JAX random key for reproducible sampling

        Returns:
            Particle positions [length units]
        """
        N = len(masses)

        key, subkey = jax.random.split(key)
        radii = self._sample_radii(subkey, N)

        # Isotropic angles
        key, subkey = jax.random.split(key)
        theta = jnp.arccos(1.0 - 2.0 * jax.random.uniform(subkey, shape=(N,)))
        key, subkey = jax.random.split(key)
        phi = 2.0 * jnp.pi * jax.random.uniform(subkey, shape=(N,))

        # Convert to Cartesian
        x = radii * jnp.sin(theta) * jnp.cos(phi)
        y = radii * jnp.sin(theta) * jnp.sin(phi)
        z = radii * jnp.cos(theta)

        return jnp.stack([x, y, z], axis=1)

    def _sample_radii(self, key: PRNGKeyArray, N: int) -> Float[Array, "N"]:
        """Radii by the certified inverse of the exact mass CDF (``cdf``) on [0, r_t].

        Args:
            key: JAX random key
            N: Number of particles to sample

        Returns:
            Radii following the EFF profile [length units]
        """
        u = jax.random.uniform(key, shape=(N,))
        return certified_ppf(
            lambda r, prof: prof.cdf(r),
            self,
            u,
            jnp.zeros((), dtype=jnp.float64),
            self.r_t,
            pdf=lambda r, prof: prof.radial_pdf(r),
        )

    def density(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """
        Unnormalized density profile rho(r) = (1 + r^2/a^2)^{-gamma/2}.

        The EFF density profile normalized would be:
            rho(r) = rho_0 * (1 + r^2/a^2)^{-gamma/2}  for r <= r_t
                   = 0                                   for r > r_t

        This method returns the unnormalized form (rho_0=1), useful for
        plotting and analysis with jaxstroviz.

        Args:
            r: Radial distances [length units]. Can be any shape.

        Returns:
            Unnormalized density at each radius (same shape as input)
        """
        rho = jnp.power(1.0 + (r / self.a) ** 2, -self.gamma / 2.0)
        # Truncate at tidal radius
        return jnp.where(r <= self.r_t, rho, 0.0)

    def characteristic_radius(self) -> Float[Array, ""]:
        """
        Return characteristic radius (tidal radius for EFF).

        Returns:
            Tidal radius [length units]
        """
        return self.r_t


__all__ = ["EFFProfile"]
