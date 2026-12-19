"""
General-g LIMEPY lowered-isothermal velocity distribution function (Equinox module).

Samples the LIMEPY DF (Gieles & Zocchi 2015) in detailed equilibrium with the
general-g potential, optionally with radial anisotropy from an exponential angular-momentum factor.

Isotropic (r_a=None): the local speed distribution at dimensionless potential W(r) is

    g(v) ∝ v^2 E_gamma(g, W - v^2/2s^2),   0 <= v <= v_esc = s sqrt(2W),

with E_gamma the lowered exponential (Eq. 2). At g=1, E_gamma(1,x)=e^x-1 = the King DF.

Anisotropic (finite r_a): the DF carries the factor exp(-J^2/2 r_a^2 s^2). In the
speed-angle (u, theta) parametrization (theta = angle between v and r), the speed
marginal is g(u) ∝ u^2 E_gamma(g, W - u^2/2) T(s^2 u^2/2) (the anisotropic-density
integrand, T the bounded angle integral), and the conditional cos(theta)|u has weight
exp(-(s^2 u^2/2)(1 - cos^2 theta)). v_r = v cos(theta), v_t = v sin(theta) in a random
azimuthal direction perpendicular to r. Anisotropy vanishes in the core and
returns toward isotropy at a finite lowered edge; it is not the monotonic
Osipkov-Merritt beta law. At g=1 it reduces to MichieVelocityDF.

The velocity scale s^2 = G M_total / (9 r_c mu) uses the King-radius (factor-of-9)
nondimensionalization with mu the (iso or aniso) dimensionless mass integral, so the
continuum velocity scale is fixed. Finite realizations fluctuate; their measured
Q = T/|V| is not guaranteed to equal 0.5.

Each speed is the exact inverse of its CDF at the local W (and r/r_a): a convergent
series summed to its remainder bound when isotropic, a tanh-sinh integral when
anisotropic, both inverted by a certified root solve with implicit derivatives
(`kinematics._speed_kernels`); cos(theta)|u is the exact inverse of its closed form.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics._speed_kernels import (
    _sample_costheta_given_u,
    sample_anisotropic_unit_speed,
    sample_isotropic_unit_speed,
)
from progenax.profiles._spherical_poisson import TidalPoissonSolution
from progenax.profiles.limepy import (
    solve_limepy_profile,
)


class LIMEPYVelocityDF(eqx.Module):
    """General-g LIMEPY lowered-isothermal velocity distribution function.

    Isotropic or radially anisotropic with an exponential angular-momentum
    factor. At g=1, these branches reduce to King and Michie-King, respectively.
    The DF's velocity scale is matched to the model parameters. Finite particle
    realizations fluctuate around continuum moments, so their measured virial
    ratio is not guaranteed to equal 0.5. The distribution's velocity support
    is bounded by the model escape energy; numerical samples require
    corresponding support checks.

    Each speed solves F(v) = u to a few ulp in the speed CDF at the local
    potential (``sample_isotropic_unit_speed`` / ``sample_anisotropic_unit_speed``),
    and cos(theta)|u is the exact inverse of its closed-form CDF; both carry
    implicit derivatives in (W0, g, r_c, r_a, M_total).

    Attributes:
        W0, g, r_c: model parameters. r_a: anisotropy radius (inf = isotropic).
        r_t: truncation radius. solution: the Poisson solution, continuous in
            xi = r/r_c (``solve_limepy_profile``).
        mu: dimensionless mass int rho_tilde xi^2 dxi = -xi_t^2 W'(xi_t)/9 (sets s).
        is_aniso: static flag selecting the anisotropic sampler.
    """

    W0: Float[Array, ""]
    g: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    r_t: Float[Array, ""]
    solution: TidalPoissonSolution
    mu: Float[Array, ""]
    is_aniso: bool = eqx.field(static=True)

    def __init__(
        self,
        W0: ArrayLike = 5.0,
        g: ArrayLike = 1.0,
        r_c: ArrayLike = 1.0,
        r_a: ArrayLike | None = None,
        *,
        adjoint=None,
    ):
        """First derivatives (forward or reverse mode) come from the Poisson solve's
        error-controlled sensitivities with either adjoint; diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the
        physical equations or tolerances.

        A model with no finite truncation radius is rejected before velocity
        normalization, eagerly and under JIT.
        """
        is_aniso = r_a is not None
        ra_hat = None if r_a is None else r_a / r_c
        self._init_from_solution(
            W0,
            g,
            r_c,
            jnp.inf if r_a is None else r_a,
            solve_limepy_profile(W0, g, ra_hat, adjoint=adjoint),
            is_aniso=is_aniso,
        )

    def _init_from_solution(
        self,
        W0: ArrayLike,
        g: ArrayLike,
        r_c: ArrayLike,
        r_a: ArrayLike,
        solution: TidalPoissonSolution,
        *,
        is_aniso: bool,
    ) -> None:
        self.W0 = jnp.asarray(W0, dtype=jnp.float64)
        self.g = jnp.asarray(g, dtype=jnp.float64)
        self.r_c = jnp.asarray(r_c, dtype=jnp.float64)
        self.r_a = jnp.asarray(r_a, dtype=jnp.float64)
        self.solution = solution
        self.r_t = self.r_c * solution.xi_t

        # mu = int rho_tilde xi^2 dxi (rho_tilde = 1 at the centre), exact by Gauss's
        # theorem from the ODE state at the truncation radius: -xi_t^2 W'(xi_t) / 9.
        self.mu = solution.mu
        self.is_aniso = is_aniso

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi) from the ODE's continuous solution."""
        return self.solution.potential(xi)

    @classmethod
    def from_profile(cls, profile) -> "LIMEPYVelocityDF":
        """Construct a matched DF reusing an existing ``LIMEPYProfile`` solution."""
        obj = cls.__new__(cls)
        obj._init_from_solution(
            profile.W0,
            profile.g,
            profile.r_c,
            profile.r_a,
            profile.solution,
            is_aniso=profile.is_aniso,
        )
        return obj

    def _s(self, M_total: Float[Array, ""], G: ArrayLike) -> Float[Array, ""]:
        """Self-consistent central velocity scale s = sqrt(G M / (9 r_c mu))."""
        return jnp.sqrt(G * M_total / (9.0 * self.r_c * self.mu))

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """Sample velocities from the general-g lowered DF (isotropic or radially anisotropic).

        Differentiable in (W0, g, r_a, r_c) through the model. Runs through a
        jitted core (`_sample_velocities_core`, the cluster/sampling.py
        pattern): the draw chain fuses under XLA instead of materializing
        every eager intermediate (measured at N=2e4 aniso: draw-chain peak
        +0.63 GB eager -> +0.13 GB jitted; warm call 0.35 -> 0.17 s).

        G is REQUIRED (explicit-units policy; e.g. ``STELLAR.G``).
        """
        return _sample_velocities_core(
            self, positions, masses, key, jnp.asarray(G, dtype=jnp.float64)
        )


@eqx.filter_jit
def _sample_velocities_core(
    df: LIMEPYVelocityDF,
    positions: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    key: PRNGKeyArray,
    G: Float[Array, ""],
) -> Float[Array, "N 3"]:
    """Jitted sampling core (one compiled unit per (N, is_aniso)).

    Gradients with respect to (W0, g, r_a, r_c, M) flow through the Poisson
    solution and the implicit derivatives of the draws. G enters as a traced
    array so changing G never recompiles.
    """
    N = positions.shape[0]
    M_total = jnp.sum(masses)
    r_sq = jnp.sum(positions**2, axis=1)
    r_pos = r_sq > 0.0
    radii = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r_sq, 1.0)), 0.0)
    W = df.potential(radii / df.r_c)
    s = df._s(M_total, G)

    key_speed, key_angle, key_dir = jax.random.split(key, 3)
    unif = jax.random.uniform(key_speed, (N,))

    if df.is_aniso:
        s_local = radii / df.r_a  # = (r/r_c)/(r_a/r_c)
        u_sp = jax.vmap(sample_anisotropic_unit_speed, (0, 0, None, 0))(
            unif, W, df.g, s_local
        )
        cos_t = jax.vmap(_sample_costheta_given_u)(
            jax.random.split(key_angle, N), u_sp, s_local
        )
        u_r = u_sp * cos_t
        one_minus_c2 = (1.0 - cos_t) * (1.0 + cos_t)
        pos_sin = one_minus_c2 > 0.0
        u_t = u_sp * jnp.where(
            pos_sin, jnp.sqrt(jnp.where(pos_sin, one_minus_c2, 1.0)), 0.0
        )
        v_r, v_t = s * u_r, s * u_t
        # v_r along r_hat (signed); v_t in a random azimuth perpendicular to r_hat.
        r_pos_col = r_pos[:, None]
        r_hat_nonzero = positions / jnp.where(r_pos_col, radii[:, None], 1.0)
        fallback_r_hat = jnp.broadcast_to(
            jnp.array([1.0, 0.0, 0.0], dtype=positions.dtype), positions.shape
        )
        r_hat = jnp.where(r_pos_col, r_hat_nonzero, fallback_r_hat)
        rand = jax.random.normal(key_dir, (N, 3))
        rand = rand - jnp.sum(rand * r_hat, axis=1, keepdims=True) * r_hat
        t_sq = jnp.sum(rand**2, axis=1, keepdims=True)
        t_pos = t_sq > 0.0
        t_norm = jnp.where(t_pos, jnp.sqrt(jnp.where(t_pos, t_sq, 1.0)), 1.0)
        fallback_t_hat = jnp.broadcast_to(
            jnp.array([0.0, 1.0, 0.0], dtype=positions.dtype), positions.shape
        )
        t_hat = jnp.where(t_pos, rand / t_norm, fallback_t_hat)
        return v_r[:, None] * r_hat + v_t[:, None] * t_hat

    # Isotropic: speed * isotropic direction (a 3-D Gaussian vector has zero norm
    # with probability zero).
    u = jax.vmap(sample_isotropic_unit_speed, (0, 0, None))(unif, W, df.g)
    speeds = s * u
    dirs = jax.random.normal(key_dir, shape=(N, 3))
    dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)
    return speeds[:, None] * dirs


__all__ = ["LIMEPYVelocityDF"]
