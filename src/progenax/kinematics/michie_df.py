"""Michie-King anisotropic velocity DF (Michie 1963 anisotropy + King 1966 cutoff).

The DF f ∝ exp(-J^2/2 r_a^2 sigma^2) [exp(-E/sigma^2) - 1] is not a function of a single
integral, so (unlike Osipkov-Merritt) there is no stretch trick: velocities are drawn from
a 2-D joint over (u_r, u_t), u = v/sigma. By default the speed MARGINAL comes from one
inverse-CDF table cached at construction (AnisoSpeedCDFTable at g=1 — the exact Michie =
LIMEPY(g=1, finite r_a) reduction) with the numerically sampled angular conditional cos(theta)|u
(weight exp(-(s^2 u^2/2)(1 - cos^2 theta)), identical to the u_t-marginal-then-u_r
factorization under u_t = u sin(theta)); speed_method="quadrature" retains the per-star
2-D marginal-then-conditional inverse-CDF as a reference path. The self-consistent sigma uses
the same factor-of-9 relation as the King DF, with the anisotropic density.

See docs/website/99-bibliography/per-paper/michie-1963.md.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.sampling import inverse_cdf_draw
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics._speed_kernels import (
    _N_C,
    _ORACLE_BATCH,
    _sample_costheta_given_u,
)
from progenax.profiles._spherical_poisson import (
    hermite_potential,
    total_mass_from_exterior,
)
from progenax.profiles.king import _find_tidal_radius, _require_tidal_crossing
from progenax.profiles.limepy_tables import AnisoSpeedCDFTable
from progenax.profiles.michie import solve_michie_profile

_N_T = 128  # tangential inverse-CDF resolution
_N_R = 128  # radial inverse-CDF resolution


def _sample_ur_ut(key, W, s, n_t: int = _N_T, n_r: int = _N_R):
    """Sample one (u_r, u_t) from the Michie-King DF at dimensionless potential W, s=r/r_a.

    Marginal of u_t is u_t exp(-s^2 u_t^2/2) int [exp(W - u^2/2) - 1] du_r (the Michie
    density in (u_r, u_t) form); conditional u_r | u_t is the King
    lowered-Maxwellian [exp(W - (u_r^2+u_t^2)/2) - 1] on |u_r| < sqrt(2W - u_t^2). Both via
    differentiable inverse-CDF. Returns (0, 0) where W <= 0 (outside the system).
    """
    W_pos = jnp.maximum(W, 1e-12)
    ut_max = jnp.sqrt(2.0 * W_pos)

    # Marginal of u_t (= the rho_hat(W, s) integrand). Guard sqrt(2W - u_t^2) against its
    # zero endpoint (sqrt has infinite derivative at 0 -> NaN backward) with double-where.
    u_t = jnp.linspace(0.0, ut_max, n_t)
    arg = 2.0 * W_pos - u_t**2
    a = jnp.where(arg > 0.0, jnp.sqrt(jnp.where(arg > 0.0, arg, 1.0)), 0.0)
    inner = (
        jnp.exp(W_pos - u_t**2 / 2.0)
        * jnp.sqrt(2.0 * jnp.pi)
        * jax.scipy.special.erf(a / jnp.sqrt(2.0))
        - 2.0 * a
    )
    m = jnp.maximum(u_t * jnp.exp(-(s**2) * u_t**2 / 2.0) * inner, 0.0)

    key_t, key_r = jax.random.split(key)
    ut = inverse_cdf_draw(m, u_t, jax.random.uniform(key_t))

    # Conditional u_r | u_t (same sqrt-endpoint guard).
    arg_ut = 2.0 * W_pos - ut**2
    a_ut = jnp.where(arg_ut > 0.0, jnp.sqrt(jnp.where(arg_ut > 0.0, arg_ut, 1.0)), 0.0)
    u_r = jnp.linspace(-a_ut, a_ut, n_r)
    g = jnp.maximum(jnp.exp(W_pos - (u_r**2 + ut**2) / 2.0) - 1.0, 0.0)
    ur = inverse_cdf_draw(g, u_r, jax.random.uniform(key_r))

    # Bound guard: an empty speed range (zero total weight) is NaN from
    # inverse_cdf_draw; such lanes are masked to zero speed here. The threshold is
    # a fixed constant and is replaced by the scaled-variable draw in fix-plan P5.
    bound = W > 1e-6
    return jnp.where(bound, ur, 0.0), jnp.where(bound, ut, 0.0)


class MichieVelocityDF(eqx.Module):
    """Michie-King anisotropic velocity DF (radially anisotropic, lowered-Maxwellian).

    beta(r) vanishes at the center, becomes radially anisotropic in the interior,
    and returns toward isotropy at a finite tidal edge. It is not the
    Osipkov-Merritt beta law. r_a -> infinity is the isotropic King DF. The velocity scale sigma is self-consistent (sigma^2 = G M / (9 r_c mu), mu the
    anisotropic dimensionless mass integral), which fixes the continuum velocity scale. Finite realizations fluctuate; their
    measured Q is not guaranteed to equal 0.5.

    Speed draws are TABLE-BACKED by default (speed_method="table"): the speed
    marginal comes from the inverse-CDF table CACHED at construction
    (AnisoSpeedCDFTable.build(W0, p_box, g=1)) via a jitted core — Michie IS
    the g=1 anisotropic LIMEPY model (E_gamma(1, x) = e^x - 1 exactly; the
    standing distributional proof is
    test_g1_aniso_matches_michie_velocity_df). The angular conditional
    cos(theta)|u is sampled numerically (_sample_costheta_given_u, weight
    exp(-(s^2 u^2/2)(1 - cos^2 theta)) = exp(-s^2 u_t^2/2) under
    u_t = u sin(theta)) — only the speed marginal is tabulated.
    speed_method="quadrature" retains the numerical per-star 2-D
    (u_t-marginal-then-u_r) inverse-CDF as a reference path (statistical agreement
    asserted in tests/unit/kinematics/test_michie_df.py::
    TestMichieTableRouting). Reusing the constructed DF avoids rebuilding its sampling tables. Draw time
    and memory depend on particle count, model configuration, precision,
    compilation state and hardware.

    Agreement between tabulated and quadrature paths checks their consistency.
    Accuracy also depends on convergence of the numerical reference.

    Attributes:
        W0, r_c, r_a: model parameters. xi_grid, psi_raw_grid, dpsi_grid: ODE nodes,
            the unclamped psi and the ODE's dpsi/dxi there (``potential``).
        mu: int rho_tilde(psi, xi/ra_hat) xi^2 dxi = -xi^2 psi'/9 beyond r_t (sets sigma).
        speed_method: static, "table" (default) or "quadrature" (numerical reference path).

    References:
        Michie (1963), MNRAS 125, 127; King (1966), AJ 71, 64.
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    xi_grid: Float[Array, "n_ode"]
    psi_raw_grid: Float[Array, "n_ode"]
    dpsi_grid: Float[Array, "n_ode"]
    mu: Float[Array, ""]
    speed_table: AnisoSpeedCDFTable | None
    speed_method: str = eqx.field(static=True)

    def __init__(
        self,
        W0: ArrayLike = 7.0,
        r_c: ArrayLike = 1.0,
        r_a: ArrayLike = 10.0,
        xi_max: float = 800.0,
        n_ode_points: int = 3000,
        speed_method: str = "table",
        *,
        adjoint=None,
    ):
        """Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
        for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
        static under JIT; it does not change the physical equations or tolerances.

        The finite raw ODE solution must start positive and bracket a tidal zero.
        An unresolved domain is rejected before velocity normalization or table
        construction, including under JIT and derivative-only AD. A failed
        finite-domain crossing does not classify physical extent or total mass.
        """
        if speed_method not in ("table", "quadrature"):
            raise ValueError(
                f"speed_method must be 'table' or 'quadrature', got {speed_method!r}"
            )
        # psi_raw (unclamped) and the ODE slope feed _find_tidal_radius below so
        # the cached aniso-table box edge p_box carries d/dW0 (audit Task 1.2b).
        xi_grid, _, psi_raw, dpsi = solve_michie_profile(
            W0,
            r_a / r_c,
            xi_max=xi_max,
            n_points=n_ode_points,
            adjoint=adjoint,
        )
        _require_tidal_crossing(psi_raw)
        r_c_a = jnp.asarray(r_c)
        r_t_a = r_c_a * _find_tidal_radius(xi_grid, psi_raw, dpsi)
        self._init_from_grid(
            W0, r_c_a, r_a, r_t_a, xi_grid, psi_raw, dpsi, speed_method=speed_method
        )

    def _init_from_grid(
        self,
        W0: ArrayLike,
        r_c: ArrayLike,
        r_a: ArrayLike,
        r_t: ArrayLike,
        xi_grid: Float[Array, "n_ode"],
        psi_raw_grid: Float[Array, "n_ode"],
        dpsi_grid: Float[Array, "n_ode"],
        *,
        speed_method: str = "table",
    ) -> None:
        if speed_method not in ("table", "quadrature"):
            raise ValueError(
                f"speed_method must be 'table' or 'quadrature', got {speed_method!r}"
            )
        self.speed_method = speed_method
        self.W0 = jnp.asarray(W0)
        self.r_c = jnp.asarray(r_c)
        self.r_a = jnp.asarray(r_a)
        self.xi_grid = xi_grid
        self.psi_raw_grid = psi_raw_grid
        self.dpsi_grid = dpsi_grid
        # mu = int rho_tilde xi^2 dxi (rho_tilde = 1 at the centre), exact from the
        # ODE state: xi^2 psi' is constant beyond r_t, so mu = -xi_end^2 psi'_end / 9.
        self.mu = total_mass_from_exterior(xi_grid, dpsi_grid)
        # Aniso table cached at construction (depends only on (W0, r_t/r_a);
        # g=1 is the exact Michie reduction) -- box covers every star: W <= W0, p <= r_t/r_a.
        if speed_method == "table":
            p_box = jnp.maximum(jnp.asarray(r_t) / self.r_a, 1e-3)
            self.speed_table = AnisoSpeedCDFTable.build(
                self.W0, p_box, jnp.asarray(1.0)
            )
        else:
            self.speed_table = None

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi): cubic Hermite through the ODE's (W, W')."""
        return hermite_potential(
            xi, self.xi_grid, self.psi_raw_grid, self.dpsi_grid, self.W0
        )

    @classmethod
    def from_profile(
        cls, profile, *, speed_method: str = "table"
    ) -> "MichieVelocityDF":
        """Construct a matched DF reusing an existing ``MichieProfile`` ODE grid."""
        obj = cls.__new__(cls)
        obj._init_from_grid(
            profile.W0,
            profile.r_c,
            profile.r_a,
            profile.r_t,
            profile.xi_grid,
            profile.psi_raw_grid,
            profile.dpsi_grid,
            speed_method=speed_method,
        )
        return obj

    def sample_velocities(
        self,
        positions: Float[Array, "N 3"],
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
        G: float,
    ) -> Float[Array, "N 3"]:
        """Sample velocities from the Michie-King DF via the 2-D (u_r, u_t) sampler.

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
    """Jitted sampling core (cluster/sampling.py pattern; see LIMEPYVelocityDF).

    `df` is a pytree argument: speed_method selects the branch at trace time;
    array leaves (incl. the CACHED speed_table) are traced, so gradients
    w.r.t. (W0, r_c, r_a, M) flow unchanged. G is traced (no recompile per
    value).
    """
    N = positions.shape[0]
    M_total = jnp.sum(masses)
    r_sq = jnp.sum(positions**2, axis=1)
    r_pos = r_sq > 0.0
    radii = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r_sq, 1.0)), 0.0)

    W = df.potential(radii / df.r_c)
    s = radii / df.r_a
    sigma = jnp.sqrt(G * M_total / (9.0 * df.r_c * df.mu))

    key_speed, key_dir = jax.random.split(key)
    speed_keys = jax.random.split(key_speed, N)
    if df.speed_method == "table":
        # The g=1 aniso table CACHED at construction (the exact Michie
        # reduction): the speed MARGINAL comes from the 3-D CDF table; the
        # angular conditional cos(theta)|u is sampled numerically
        # (_sample_costheta_given_u — the same Michie factor
        # exp(-s^2 u_t^2/2) reparametrized via u_t = u sin(theta)).
        ku_kc = jax.vmap(jax.random.split)(speed_keys)
        unif = jax.vmap(lambda kk: jax.random.uniform(kk))(ku_kc[:, 0])
        # speed_method == "table" guarantees __init__ built the aniso speed_table.
        assert df.speed_table is not None
        u_sp = jax.vmap(df.speed_table.inverse)(W, s, unif)
        cos_t = jax.vmap(lambda kk, uu, pp: _sample_costheta_given_u(kk, uu, pp, _N_C))(
            ku_kc[:, 1], u_sp, s
        )
        ur = u_sp * cos_t
        one_minus_c2 = 1.0 - cos_t**2
        pos_sin = one_minus_c2 > 0.0
        ut = u_sp * jnp.where(
            pos_sin, jnp.sqrt(jnp.where(pos_sin, one_minus_c2, 1.0)), 0.0
        )
    else:
        # Bounded-memory oracle: lax.map in chunks of _ORACLE_BATCH stars
        # (vmap within each chunk) instead of one vmap over all N.
        ur, ut = jax.lax.map(
            lambda kws: _sample_ur_ut(kws[0], kws[1], kws[2]),
            (speed_keys, W, s),
            batch_size=_ORACLE_BATCH,
        )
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
