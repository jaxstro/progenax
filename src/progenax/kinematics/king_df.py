"""
King (1966) lowered-Maxwellian velocity distribution function (Equinox module).

This samples the *true* King DF in detailed equilibrium with the King potential:

    f(E) ∝ exp(E/sigma^2) - 1,   E = psi(r) sigma^2 - v^2/2 > 0,

so the speed distribution at radius r is

    g(v) ∝ v^2 [ exp(psi(r) - v^2/2sigma^2) - 1 ],   0 <= v <= v_esc = sigma sqrt(2 psi(r)),

with psi(r) the dimensionless King potential (from the ODE) and sigma the central
velocity scale fixed self-consistently from the model,

    sigma^2 = G M_total / (9 r_c mu(W0)),   mu(W0) = int_0^{xi_t} rho_tilde(xi) xi^2 dxi

(King 1966; Binney & Tremaine 2008, Eq. 4.131; the factor of 9 follows the standard
nondimensionalization where r_c is the King core radius). This fixes the continuum velocity scale; finite
realizations fluctuate and are not guaranteed to have Q = T/|V| = 0.5.

Speed draws invert the exact speed CDF of the lowered Maxwellian (a convergent
series summed to its rigorous remainder bound, `kinematics._speed_kernels`): the
King lowering is E_gamma(1, y) = e^y - 1, so each speed solves F(v) = u to a few
ulp, with the implicit derivative in W0. Directions are isotropic.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics._speed_kernels import sample_isotropic_unit_speed
from progenax.profiles._spherical_poisson import TidalPoissonSolution
from progenax.profiles.king import king_mu, solve_king_profile


class KingVelocityDF(eqx.Module):
    """
    King (1966) lowered-Maxwellian velocity distribution function.

    A true equilibrium DF: velocities are sampled from the lowered Maxwellian whose
    radial speed structure follows the King potential psi(r), with the central velocity
    scale sigma fixed self-consistently from (G, M_total, r_c, W0). Finite realizations
    fluctuate around continuum moments; Q=0.5 is not guaranteed. The model speed
    support is bounded by v_esc(r); numerical draws require support checks.

    Each speed is the exact inverse of the King speed CDF at the local potential
    (``sample_isotropic_unit_speed`` with g = 1, since E_gamma(1, y) = e^y - 1),
    accurate to a few ulp in F(v) and differentiable in (W0, r_c, M_total).

    Attributes:
        W0: King concentration parameter (dimensionless central potential)
        r_c: Core radius [length units] (the King core radius)
        solution: the King Poisson solution (continuous in xi = r/r_c; W(xi), the
            tidal radius and mu to the ODE tolerance)

    References:
        King (1966), AJ, 71, 64
        Binney & Tremaine (2008), "Galactic Dynamics", 2nd ed., Eq. 4.131
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    solution: TidalPoissonSolution

    def __init__(
        self,
        W0: ArrayLike = 5.0,
        r_c: ArrayLike = 1.0,
        *,
        adjoint=None,
    ):
        """First derivatives (forward or reverse mode) come from the Poisson solve's
        error-controlled sensitivities with either adjoint; diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the
        physical equations or tolerances.

        The Poisson solve raises if the potential has no zero (no tidal radius),
        including under JIT and derivative-only AD.
        """
        self._init_from_solution(W0, r_c, solve_king_profile(W0, adjoint=adjoint))

    def _init_from_solution(
        self,
        W0: ArrayLike,
        r_c: ArrayLike,
        solution: TidalPoissonSolution,
    ) -> None:
        self.W0 = jnp.asarray(W0)
        self.r_c = jnp.asarray(r_c)
        self.solution = solution

    @classmethod
    def from_profile(cls, profile) -> "KingVelocityDF":
        """Construct a matched DF reusing an existing ``KingProfile`` Poisson solution."""
        obj = cls.__new__(cls)
        obj._init_from_solution(profile.W0, profile.r_c, profile.solution)
        return obj

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi) from the ODE's continuous solution."""
        return self.solution.potential(xi)

    def _sigma(self, M_total: Float[Array, ""], G: ArrayLike) -> Float[Array, ""]:
        """Self-consistent central velocity scale sigma = sqrt(G M / (9 r_c mu(W0)))."""
        # mu(W0) = -xi_t^2 psi'(xi_t)/9, exact from the ODE state (Gauss)
        mu = king_mu(self.solution)
        sigma_sq = G * M_total / (9.0 * self.r_c * mu)
        return jnp.sqrt(sigma_sq)

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """
        Sample velocities from the King lowered-Maxwellian DF.

        At each radius r, the speed is drawn from g(v) ∝ v^2 [exp(psi(r) - v^2/2sigma^2) - 1]
        on [0, v_esc(r)] by exact inversion of its CDF; directions are isotropic.

        Args:
            positions: Particle positions (N, 3) [length units]
            masses: Particle masses (N,) [M_sun]
            key: JAX random key
            G: Gravitational constant (REQUIRED, explicit-units policy; e.g. ``STELLAR.G``).

        Returns:
            Cartesian velocities (N, 3) [velocity units]
        """
        return _sample_velocities_core(
            self, positions, masses, key, jnp.asarray(G, dtype=jnp.float64)
        )


@eqx.filter_jit
def _sample_velocities_core(
    df: KingVelocityDF,
    positions: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    key: PRNGKeyArray,
    G: Float[Array, ""],
) -> Float[Array, "N 3"]:
    """Jitted sampling core: G is traced (no recompile per value); gradients with
    respect to (W0, r_c, M) flow through the Poisson solution and the implicit
    derivative of each speed draw."""
    N = positions.shape[0]
    M_total = jnp.sum(masses)
    r_sq = jnp.sum(positions**2, axis=1)
    r_pos = r_sq > 0.0
    radii = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r_sq, 1.0)), 0.0)

    # Local dimensionless potential W(r) = psi(r) from the King ODE.
    W = df.solution.potential(radii / df.r_c)

    sigma = df._sigma(M_total, G)

    key_speed, key_dir = jax.random.split(key)
    unif = jax.random.uniform(key_speed, (N,))
    u = jax.vmap(sample_isotropic_unit_speed, (0, 0, None))(unif, W, 1.0)
    speeds = sigma * u

    # Isotropic directions (normalized Gaussian vectors).
    dirs = jax.random.normal(key_dir, shape=(N, 3))
    dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)

    return speeds[:, None] * dirs


__all__ = ["KingVelocityDF"]
