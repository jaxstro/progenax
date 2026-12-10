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

Speed draws are table-backed by default (one inverse-CDF table cached at construction,
`SpeedCDFTable` at g=1 — E_gamma(1, x) = e^x - 1 IS the King lowering, exactly);
`speed_method="quadrature"` retains the per-star tabulated inverse-CDF (vmap'd,
differentiable, no while_loop) as the numerical reference path. Directions are isotropic.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.sampling import inverse_cdf_draw
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.kinematics._speed_kernels import _ORACLE_BATCH
from progenax.profiles._spherical_poisson import hermite_potential
from progenax.profiles.king import (
    _auto_ode_domain,
    _require_tidal_crossing,
    king_mu,
    solve_king_profile,
)
from progenax.profiles.limepy_tables import SpeedCDFTable

# Resolution of the per-particle speed inverse-CDF table.
_N_SPEED_GRID = 256


def _sample_unit_speed(
    key: PRNGKeyArray, W: Float[Array, ""], n_u: int
) -> Float[Array, ""]:
    """Sample one normalized speed u ~ g(u) = u^2 (exp(W - u^2/2) - 1) on [0, sqrt(2W)].

    u is in units of sigma; the physical speed is sigma * u. Differentiable inverse-CDF
    sampling on a fixed-size grid. Returns 0 where W <= 0 (at/outside the tidal radius,
    where the escape speed vanishes).
    """
    W_safe = jnp.maximum(W, 1e-12)
    u_grid = jnp.linspace(0.0, jnp.sqrt(2.0 * W_safe), n_u)
    g = u_grid**2 * (jnp.exp(W_safe - u_grid**2 / 2.0) - 1.0)
    g = jnp.maximum(g, 0.0)  # numerically non-negative on [0, sqrt(2W)]

    u = inverse_cdf_draw(g, u_grid, jax.random.uniform(key))
    # Bound guard: an empty speed range (zero total weight) is NaN from
    # inverse_cdf_draw; such lanes are masked to zero speed here. The threshold is
    # a fixed constant and is replaced by the scaled-variable draw in fix-plan P5.
    return jnp.where(W > 1e-6, u, 0.0)


class KingVelocityDF(eqx.Module):
    """
    King (1966) lowered-Maxwellian velocity distribution function.

    A true equilibrium DF: velocities are sampled from the lowered Maxwellian whose
    radial speed structure follows the King potential psi(r), with the central velocity
    scale sigma fixed self-consistently from (G, M_total, r_c, W0). Finite realizations
    fluctuate around continuum moments; Q=0.5 is not guaranteed. The model speed
    support is bounded by v_esc(r); numerical draws require support checks.

    Speed draws are TABLE-BACKED by default (speed_method="table"): the
    inverse-CDF table is CACHED at construction (SpeedCDFTable.build(W0, g=1))
    and the draw runs through a jitted core — at g=1 the LIMEPY lowered
    exponential reduces EXACTLY to the King lowering, E_gamma(1, x) = e^x - 1
    (identity guarded to rtol 1e-12 in
    tests/unit/kinematics/test_king_df.py::TestKingTableRouting), so the
    table weight x^2 E_gamma(1, W(1-x^2)) IS the King speed weight
    u^2 (exp(W - u^2/2) - 1). speed_method="quadrature" retains the
    per-star 256-point quadrature as a numerical reference path (statistical agreement
    asserted in TestKingTableRouting). Reusing the constructed DF avoids rebuilding its sampling tables. Draw time
    and memory depend on particle count, model configuration, precision,
    compilation state and hardware.

    Agreement between tabulated and quadrature paths checks their consistency.
    Accuracy also depends on convergence of the numerical reference.

    Attributes:
        W0: King concentration parameter (dimensionless central potential)
        r_c: Core radius [length units] (the King core radius)
        xi_grid, psi_raw_grid, dpsi_grid: ODE solution of the King model (xi = r/r_c,
            unclamped psi(xi) and its slope); W(r) between nodes is their cubic Hermite
        speed_method: static, "table" (default) or "quadrature" (numerical reference path)

    References:
        King (1966), AJ, 71, 64
        Binney & Tremaine (2008), "Galactic Dynamics", 2nd ed., Eq. 4.131
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    xi_grid: Float[Array, "n_ode"]
    psi_raw_grid: Float[Array, "n_ode"]
    dpsi_grid: Float[Array, "n_ode"]
    speed_table: SpeedCDFTable | None
    speed_method: str = eqx.field(static=True)

    def __init__(
        self,
        W0: ArrayLike = 5.0,
        r_c: ArrayLike = 1.0,
        xi_max: float | None = None,
        n_ode_points: int | None = None,
        speed_method: str = "table",
        *,
        adjoint=None,
    ):
        """Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
        for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
        static under JIT; it does not change the physical equations or tolerances.

        The finite raw ODE solution must start positive and bracket a tidal zero.
        An unresolved domain is rejected before velocity normalization or table
        construction, including under JIT and derivative-only AD.
        """
        if speed_method not in ("table", "quadrature"):
            raise ValueError(
                f"speed_method must be 'table' or 'quadrature', got {speed_method!r}"
            )
        # Auto-size the ODE domain from W0 (matches KingProfile.from_W0_rc) so the
        # matched DF stays self-consistent for high-concentration models.
        auto_xi_max, auto_n_points = _auto_ode_domain(W0)
        if xi_max is None:
            xi_max = auto_xi_max
        if n_ode_points is None:
            n_ode_points = auto_n_points
        # The raw potential establishes the finite tidal boundary; density and
        # velocity normalization retain the existing clamped potential.
        xi_grid, _, psi_raw, dpsi = solve_king_profile(
            W0,
            xi_max=xi_max,
            n_points=n_ode_points,
            adjoint=adjoint,
        )
        _require_tidal_crossing(psi_raw)
        self._init_from_grid(W0, r_c, xi_grid, psi_raw, dpsi, speed_method=speed_method)

    def _init_from_grid(
        self,
        W0: ArrayLike,
        r_c: ArrayLike,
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
        self.xi_grid = xi_grid
        self.psi_raw_grid = psi_raw_grid
        self.dpsi_grid = dpsi_grid
        # Table cached at construction (depends only on W0; g=1 is the exact
        # King reduction) -- pre-fix it was rebuilt every sample_velocities
        # call. Differentiable: the table leaves are functions of W0.
        self.speed_table = (
            SpeedCDFTable.build(self.W0, jnp.asarray(1.0))
            if speed_method == "table"
            else None
        )

    @classmethod
    def from_profile(cls, profile, *, speed_method: str = "table") -> "KingVelocityDF":
        """Construct a matched DF reusing an existing ``KingProfile`` ODE grid."""
        obj = cls.__new__(cls)
        obj._init_from_grid(
            profile.W0,
            profile.r_c,
            profile.xi_grid,
            profile.psi_raw_grid,
            profile.dpsi_grid,
            speed_method=speed_method,
        )
        return obj

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi): cubic Hermite through the ODE's (psi, psi')."""
        return hermite_potential(
            xi, self.xi_grid, self.psi_raw_grid, self.dpsi_grid, self.W0
        )

    def _sigma(self, M_total: Float[Array, ""], G: ArrayLike) -> Float[Array, ""]:
        """Self-consistent central velocity scale sigma = sqrt(G M / (9 r_c mu(W0)))."""
        # mu(W0) = -xi^2 psi'/9 beyond r_t, exact from the ODE state (Gauss)
        mu = king_mu(self.xi_grid, self.dpsi_grid)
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
        on [0, v_esc(r)] via a differentiable tabulated inverse-CDF; directions are isotropic.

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
    """Jitted sampling core (cluster/sampling.py pattern; see LIMEPYVelocityDF).

    `df` is a pytree argument: speed_method selects the branch at trace time;
    array leaves (incl. the CACHED speed_table) are traced, so gradients
    w.r.t. (W0, r_c, M) flow unchanged. G is traced (no recompile per value).
    """
    N = positions.shape[0]
    M_total = jnp.sum(masses)
    r_sq = jnp.sum(positions**2, axis=1)
    r_pos = r_sq > 0.0
    radii = jnp.where(r_pos, jnp.sqrt(jnp.where(r_pos, r_sq, 1.0)), 0.0)

    # Local dimensionless potential W(r) = psi(r) from the King ODE.
    W = hermite_potential(
        radii / df.r_c, df.xi_grid, df.psi_raw_grid, df.dpsi_grid, df.W0
    )

    sigma = df._sigma(M_total, G)

    key_speed, key_dir = jax.random.split(key)
    speed_keys = jax.random.split(key_speed, N)
    if df.speed_method == "table":
        # The table CACHED at construction replaces the per-star 256-point
        # quadrature. g=1 is the EXACT King reduction:
        # E_gamma(1, x) = e^x - 1 (see class docstring).
        unif = jax.vmap(lambda kk: jax.random.uniform(kk))(speed_keys)
        # speed_method == "table" guarantees __init__ built the speed_table.
        assert df.speed_table is not None
        u = jax.vmap(df.speed_table.inverse)(W, unif)
    else:
        # Bounded-memory oracle: lax.map in chunks of _ORACLE_BATCH stars
        # (vmap within each chunk) instead of one vmap over all N.
        u = jax.lax.map(
            lambda kw: _sample_unit_speed(kw[0], kw[1], _N_SPEED_GRID),
            (speed_keys, W),
            batch_size=_ORACLE_BATCH,
        )
    speeds = sigma * u

    # Isotropic directions (normalized Gaussian vectors).
    dirs = jax.random.normal(key_dir, shape=(N, 3))
    dirs = dirs / (jnp.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30)

    return speeds[:, None] * dirs


__all__ = ["KingVelocityDF"]
