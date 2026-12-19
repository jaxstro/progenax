"""Michie-King anisotropic velocity DF (Michie 1963 anisotropy + King 1966 cutoff).

The DF f ∝ exp(-J^2/2 r_a^2 sigma^2) [exp(-E/sigma^2) - 1] is not a function of a single
integral, so (unlike Osipkov-Merritt) there is no stretch trick: velocities are drawn from
a 2-D joint over (u_r, u_t), u = v/sigma. The speed MARGINAL
u^2 (e^(W - u^2/2) - 1) T(s^2 u^2/2), s = r/r_a, is inverted exactly by a certified
root solve on its tanh-sinh CDF (`kinematics._speed_kernels`), and the angular
conditional cos(theta)|u is drawn exactly from its closed-form (Dawson) CDF
(weight exp(-(s^2 u^2/2)(1 - cos^2 theta)), the u_t-marginal-then-u_r factorization
under u_t = u sin(theta)). The self-consistent sigma uses
the same factor-of-9 relation as the King DF, with the anisotropic density.

See docs/website/99-bibliography/per-paper/michie-1963.md.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics._speed_kernels import (
    _sample_costheta_given_u,
    sample_anisotropic_unit_speed,
)
from progenax.profiles._spherical_poisson import TidalPoissonSolution
from progenax.profiles.michie import solve_michie_profile


class MichieVelocityDF(eqx.Module):
    """Michie-King anisotropic velocity DF (radially anisotropic, lowered-Maxwellian).

    beta(r) vanishes at the center, becomes radially anisotropic in the interior,
    and returns toward isotropy at a finite tidal edge. It is not the
    Osipkov-Merritt beta law. r_a -> infinity is the isotropic King DF. The velocity scale sigma is self-consistent (sigma^2 = G M / (9 r_c mu), mu the
    anisotropic dimensionless mass integral), which fixes the continuum velocity scale. Finite realizations fluctuate; their
    measured Q is not guaranteed to equal 0.5.

    Each speed is the exact inverse of the Michie speed marginal at the local
    (W, r/r_a) (``sample_anisotropic_unit_speed`` with the King lowering
    e^y - 1), accurate to a few ulp in F(v); the angle cos(theta)|u is the exact
    inverse of its closed-form CDF. Both carry implicit derivatives in
    (W0, r_c, r_a, M_total).

    Attributes:
        W0, r_c, r_a: model parameters. solution: the Poisson solution, continuous
            in xi = r/r_c (``solve_michie_profile``).
        mu: int rho_tilde(psi, xi/ra_hat) xi^2 dxi = -xi_t^2 psi'(xi_t)/9 (sets sigma).

    References:
        Michie (1963), MNRAS 125, 127; King (1966), AJ 71, 64.
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    solution: TidalPoissonSolution
    mu: Float[Array, ""]

    def __init__(
        self,
        W0: ArrayLike = 7.0,
        r_c: ArrayLike = 1.0,
        r_a: ArrayLike = 10.0,
        *,
        adjoint=None,
    ):
        """First derivatives (forward or reverse mode) come from the Poisson solve's
        error-controlled sensitivities with either adjoint; diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the
        physical equations or tolerances.

        A model with no finite tidal radius is rejected before velocity
        normalization, eagerly and under JIT.
        """
        self._init_from_solution(
            W0, r_c, r_a, solve_michie_profile(W0, r_a / r_c, adjoint=adjoint)
        )

    def _init_from_solution(
        self,
        W0: ArrayLike,
        r_c: ArrayLike,
        r_a: ArrayLike,
        solution: TidalPoissonSolution,
    ) -> None:
        self.W0 = jnp.asarray(W0)
        self.r_c = jnp.asarray(r_c)
        self.r_a = jnp.asarray(r_a)
        self.solution = solution
        # mu = int rho_tilde xi^2 dxi (rho_tilde = 1 at the centre), exact by Gauss's
        # theorem from the ODE state at the tidal radius: mu = -xi_t^2 psi'(xi_t) / 9.
        self.mu = solution.mu

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi) from the ODE's continuous solution."""
        return self.solution.potential(xi)

    @classmethod
    def from_profile(cls, profile) -> "MichieVelocityDF":
        """Construct a matched DF reusing an existing ``MichieProfile`` solution."""
        obj = cls.__new__(cls)
        obj._init_from_solution(profile.W0, profile.r_c, profile.r_a, profile.solution)
        return obj

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """Sample velocities from the Michie-King DF (exact speed, then exact angle).

        G is REQUIRED (explicit-units policy; e.g. ``STELLAR.G``).
        """
        return _sample_velocities_core(
            self, positions, masses, key, jnp.asarray(G, dtype=jnp.float64)
        )


@eqx.filter_jit
def _sample_velocities_core(
    df: MichieVelocityDF,
    positions: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    key: PRNGKeyArray,
    G: Float[Array, ""],
) -> Float[Array, "N 3"]:
    """Jitted sampling core: G is traced (no recompile per value); gradients with
    respect to (W0, r_c, r_a, M) flow through the Poisson solution and the
    implicit derivatives of the speed and angle draws."""
    N = positions.shape[0]
    M_total = jnp.sum(masses)
    r_sq = jnp.sum(positions**2, axis=1)
    r_pos = r_sq > 0.0
    radii = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r_sq, 1.0)), 0.0)

    W = df.potential(radii / df.r_c)
    s = radii / df.r_a
    sigma = jnp.sqrt(G * M_total / (9.0 * df.r_c * df.mu))

    key_speed, key_angle, key_dir = jax.random.split(key, 3)
    unif = jax.random.uniform(key_speed, (N,))
    # King lowering e^y - 1 (g=None): Michie is the g = 1 anisotropic LIMEPY model.
    u_sp = jax.vmap(sample_anisotropic_unit_speed, (0, 0, None, 0))(unif, W, None, s)
    cos_t = jax.vmap(_sample_costheta_given_u)(jax.random.split(key_angle, N), u_sp, s)
    ur = u_sp * cos_t
    one_minus_c2 = (1.0 - cos_t) * (1.0 + cos_t)
    pos_sin = one_minus_c2 > 0.0
    ut = u_sp * jnp.where(pos_sin, jnp.sqrt(jnp.where(pos_sin, one_minus_c2, 1.0)), 0.0)
    v_r = sigma * ur
    v_t = sigma * ut

    # v_r along r_hat (signed), v_t in a random azimuthal direction perp to r_hat.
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


__all__ = ["MichieVelocityDF"]
