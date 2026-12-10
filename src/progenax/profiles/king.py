# progenax/src/progenax/profiles/king.py
"""
King (1966) density and potential profiles.

Implements the King (1966) dynamical model for star clusters with tidal cutoff,
widely used for globular cluster simulations. This module contains the core
profile functions (density, potential, cumulative mass) and the KingProfile
class implementing the SpatialProfile protocol.

The King model is characterized by:
- Lowered Maxwellian distribution function
- Tidal truncation at radius r_t
- Concentration parameter W0 (dimensionless central potential)

References:
    King, I. R. (1966), "The Structure of Star Clusters. III. Some Simple
    Dynamical Models", AJ, 71, 64

    Binney & Tremaine (2008), "Galactic Dynamics" (2nd ed.), Section 4.3

Notes:
    - W0 is the dimensionless central potential; larger W0 = more centrally
      concentrated. Galactic globular clusters span W0 ~ 5-9.
    - King (1966) Table II tabulates models up to W0 = 15; as W0 increases the
      model approaches the singular isothermal sphere (Binney & Tremaine 2008).
"""


import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, ArrayLike, Bool, Float, PRNGKeyArray

from progenax.numerics import require_positive
from progenax.profiles._spherical_poisson import (
    TidalPoissonSolution,
    poisson_second_derivative,
    regular_center_state,
    solve_to_tidal_radius,
)


def _is_concrete(x) -> bool:
    """True iff x is a concrete value (codebase idiom; cf. _auto_ode_domain)."""
    try:
        float(x)
        return True
    except (
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
        TypeError,
    ):
        return False


# ==============================================================================
# King lowered-Maxwellian density (Poisson source)
# ==============================================================================


def king_lowered_maxwellian_density(W: Float[Array, "..."]) -> Float[Array, "..."]:
    """
    King (1966) lowered-Maxwellian dimensionless *volume* density rho_hat(W).

        rho_hat(W) = e^W erf(sqrt(W)) - (2/sqrt(pi)) sqrt(W) (1 + 2W/3)

    This is the velocity-space integral of the King DF f(E) ∝ (e^{E/sigma^2} - 1):

        rho(W) ∝ int_0^{sqrt(2W)} v^2 (e^{W - v^2/2} - 1) dv,

    and equals that direct integral divided by sqrt(pi/2). It is the
    3-D *volume* density that appears in the King Poisson equation. The King
    expression erf(sqrt(W)) - (2/sqrt(pi)) sqrt(W) e^{-W} is the Maxwell speed
    cumulative probability at escape speed, not a projected spatial density.
    Surface density requires line-of-sight integration of the volume density.

    Gradient-safe at W=0: rho_hat(0)=0 and d(rho_hat)/dW(0)=0; clamp before
    sqrt/exp so the backward pass never differentiates sqrt at 0.

    Args:
        W: Dimensionless potential (scalar or array). W <= 0 returns 0.

    Returns:
        rho_hat(W), the (unnormalized) King volume density.

    References:
        King (1966), AJ, 71, 64
        Binney & Tremaine (2008), "Galactic Dynamics", 2nd ed., Eq. 4.131
    """
    W_pos = jnp.where(W > 0.0, W, 1.0)  # never feed 0/negative to sqrt
    sqrt_W = jnp.sqrt(W_pos)
    rho_pos = jnp.exp(W_pos) * jax.scipy.special.erf(sqrt_W) - (
        2.0 / jnp.sqrt(jnp.pi)
    ) * sqrt_W * (1.0 + 2.0 * W_pos / 3.0)
    # The closed form cancels terms of order sqrt(W) to obtain W^(5/2).
    # Its relative roundoff grows as eps/W^2. Integrating the DF series gives
    # rho = W^(5/2)/Gamma(7/2) sum_k W^k / (7/2)_k. On [0,0.1], the first
    # omitted term after k=11 is below 1.1e-23 of the leading term.
    small_W = jnp.where(W_pos <= 0.1, W_pos, 0.1)
    term = jnp.ones_like(small_W)
    series = term
    for k in range(1, 12):
        term = term * small_W / (2.5 + k)
        series = series + term
    rho_series = 8.0 / (15.0 * jnp.sqrt(jnp.pi)) * small_W**2.5 * series
    rho_pos = jnp.where(W_pos <= 0.1, rho_series, rho_pos)
    return jnp.where(W > 0.0, rho_pos, 0.0)


# ==============================================================================
# King Profile ODE Solution (Poisson Equation)
# ==============================================================================


def _king_poisson_rhs(
    xi: ArrayLike, y: Float[Array, "2"], args: tuple
) -> Float[Array, "2"]:
    """
    Right-hand side of King's dimensionless Poisson equation.

    The King (1966) model satisfies:
        d^2 psi/d xi^2 + (2/xi) d psi/d xi = -9 rho_tilde(psi)

    where xi = r/r_c is dimensionless radius and rho_tilde(psi) is the dimensionless
    density from integrating the King distribution function.

    We convert to first-order system:
        y[0] = psi(xi)
        y[1] = d psi/d xi

    Then:
        dy[0]/d xi = y[1]
        dy[1]/d xi = -9 rho_tilde(psi) - (2/xi) y[1]

    Args:
        xi: Dimensionless radius xi = r/r_c
        y: State vector [psi, d psi/d xi]
        args: (W0,) - concentration parameter

    Returns:
        Derivative [d psi/d xi, d^2 psi/d xi^2]

    References:
        King (1966), AJ, 71, 64, Eq. 9-10
        Binney & Tremaine (2008), "Galactic Dynamics", Section 4.3.2
    """
    (W0,) = args
    xi = jnp.asarray(xi)
    psi, dpsi_dxi = y[0], y[1]

    # Dimensionless density = lowered-Maxwellian volume density rho_hat(psi),
    # normalized to 1 at the center (psi=W0).
    rho0 = king_lowered_maxwellian_density(W0)
    safe_rho0 = jnp.where(rho0 > 0.0, rho0, 1.0)
    rho_tilde = jnp.where(
        rho0 > 0.0, king_lowered_maxwellian_density(psi) / safe_rho0, 0.0
    )

    # King's Poisson equation in standard nondimensional form (King 1966;
    # Binney & Tremaine 2008, Eq. 4.131): with xi = r/r_c and r_c the King core
    # radius r_0 = sqrt(9 sigma^2 / 4 pi G rho_0), the RHS carries a factor of 9.
    # Regularity gives lim (2/xi) W' = 2 W''(0), hence W''(0) = -3.
    d2psi_dxi2 = poisson_second_derivative(xi, dpsi_dxi, rho_tilde)

    return jnp.array([dpsi_dxi, d2psi_dxi2])


def solve_king_profile(W0: ArrayLike, *, adjoint=None) -> TidalPoissonSolution:
    """
    Solve King's Poisson equation from the centre to the tidal radius (diffrax).

    Integrates from xi = 1e-6 (regular central series W = W0 - 3 xi^2/2, W' = -3 xi;
    omitted terms O(xi^4), O(xi^3)) with Tsit5 at rtol 1e-10 (absolute 1e-14 W0) and stops
    where W = 0: the tidal radius xi_t = r_t/r_c, located on the solver's continuous
    solution. The returned solution gives W(xi), W'(xi) and the enclosed mass
    mu(<xi) = -xi^2 W'/9 at any radius to the ODE tolerance; there is no output grid.

    Boundary conditions (King 1966, Eq. 10):
        psi(0) = W0  (central potential)
        d psi/d xi|_0 = 0  (symmetry at center)

    Measured against an independent DOP853 solve at rtol 1e-13 for W0 = 0.5-16:
    xi_t to 8e-11, rho/rho_0 to 3e-11, mu to 5e-10, in 121-344 adaptive steps;
    d xi_t/dW0 and d mu/dW0 to 4e-7 in forward and reverse AD.

    References:
        King (1966), AJ, 71, 64
        Binney & Tremaine (2008), Section 4.3.2

    Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
    for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
    static under JIT; it does not change the physical equations or tolerances.
    """
    xi_start = 1e-6
    return solve_to_tidal_radius(
        _king_poisson_rhs,
        regular_center_state(W0, xi_start),
        (W0,),
        W0,
        xi_start=xi_start,
        adjoint=adjoint,
    )


def _has_tidal_crossing(psi_raw: Float[Array, "n_points"]) -> Bool[Array, ""]:
    """Whether a finite raw potential starts positive and brackets a tidal zero."""
    return (
        jnp.all(jnp.isfinite(psi_raw))
        & (psi_raw[0] > 0.0)
        & jnp.any((psi_raw[:-1] > 0.0) & (psi_raw[1:] <= 0.0))
    )


def _raise_if_unresolved_tidal_crossing(invalid) -> None:
    # A vmapped cond may execute both branches. Recheck the callback argument
    # instead of treating callback execution itself as evidence of failure.
    if bool(invalid):
        raise ValueError(
            "Self-consistent profile requires a finite raw potential with a "
            "positive centre and an actual tidal crossing. The finite ODE "
            "domain has not established that crossing; check xi_max, "
            "n_ode_points and any anisotropy."
        )


def _require_tidal_crossing(psi_raw: Float[Array, "n_points"]) -> None:
    """Reject an unresolved factory solve, including derivative-only JIT outputs.

    The ordered effect retains the check when AD discards all primal values.
    No derivative of the potential or its tidal root is modified.
    """
    invalid = jax.lax.stop_gradient(~_has_tidal_crossing(psi_raw))
    if _is_concrete(invalid):
        _raise_if_unresolved_tidal_crossing(invalid)
    else:
        jax.lax.cond(
            invalid,
            lambda flag: jax.debug.callback(
                _raise_if_unresolved_tidal_crossing, flag, ordered=True
            ),
            lambda flag: None,
            invalid,
        )


def _find_tidal_radius(
    xi_grid: Float[Array, "n_points"],
    psi_grid: Float[Array, "n_points"],
    slopes: Float[Array, "n_points"] | None = None,
) -> Float[Array, ""]:
    """Locate the first zero of an unclamped, decreasing potential.

    Radii must increase strictly. The cubic Hermite on the crossing cell uses the
    ODE's own nodal slopes ``slopes = dpsi/dxi`` when given (fourth order); without
    them, monotone Fritsch-Carlson slopes from the data. Shared nodal slopes keep the
    derivative continuous as a simple root crosses a saved node.
    Root derivatives follow the implicit equation, including slope dependence.
    A flat multiple root is outside this differentiable contract.

    No crossing returns the last radius; a nonpositive first potential returns
    the first radius. Supply negative potentials beyond the tidal boundary to
    retain its parameter sensitivity; a clipped zero plateau loses that information.
    """
    x, y = xi_grid, psi_grid
    h = jnp.diff(x)
    d = jnp.diff(y) / h
    same = d[:-1] * d[1:] > 0
    a = jnp.where(same, d[:-1], 1.0)
    b = jnp.where(same, d[1:], 1.0)
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    interior = jnp.where(same, (w1 + w2) / (w1 / a + w2 / b), 0.0)
    if slopes is None:
        slopes = jnp.concatenate((d[:1], interior, d[-1:]))
    crossed = y <= 0
    j = jnp.clip(jnp.argmax(crossed), 1, len(x) - 1)
    i = j - 1
    width = x[j] - x[i]

    def polynomial(t):
        return (
            (2 * t**3 - 3 * t * t + 1) * y[i]
            + (t**3 - 2 * t * t + t) * width * slopes[i]
            + (-2 * t**3 + 3 * t * t) * y[j]
            + (t**3 - t * t) * width * slopes[j]
        )

    def solve(f, guess):
        del guess

        def step(_, bracket):
            lo, hi = bracket
            mid = (lo + hi) / 2
            positive = f(mid) > 0
            return jnp.where(positive, mid, lo), jnp.where(positive, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 48, step, (jnp.array(0.0), jnp.array(1.0)))
        return (lo + hi) / 2

    # The selected polynomial, including its nodal slopes, carries parameter AD.
    # A no-crossing input uses an inactive well-conditioned linear polynomial.
    active = jnp.any(crossed) & (y[0] > 0)

    def f(t):
        return jnp.where(active, polynomial(t), 0.5 - t)

    t = jax.lax.custom_root(
        f, jnp.array(0.5), solve, lambda lin, rhs: rhs / lin(jnp.array(1.0))
    )
    return jnp.where(active, x[i] + width * t, jnp.where(y[0] <= 0, x[0], x[-1]))


def king_mu(solution: TidalPoissonSolution) -> Float[Array, ""]:
    """Dimensionless King mass mu(W0) = int_0^xi_t rho_tilde xi^2 dxi.

    Exact from the ODE state by Gauss's theorem, mu = -xi_t^2 W'(xi_t) / 9 (King's
    Poisson equation carries 9 rho_tilde).
    """
    return solution.mu


# ==============================================================================
# KingProfile Class (SpatialProfile implementation)
# ==============================================================================


class KingProfile(eqx.Module):
    """
    King (1966) spherical density profile.

    Implements SpatialProfile protocol for IC assembly. Everything is read from the
    Poisson solver's continuous solution (``solution``): the potential W(xi), the
    density rho_hat(W)/rho_hat(W0), the tidal radius (the root of W) and the mass
    profile M(<r)/M = mu(<xi)/mu with mu(<xi) = -xi^2 W'(xi)/9 (Gauss), all to the
    ODE tolerance. Radii are drawn by a certified inverse of that exact mass CDF.

    Attributes:
        W0: King concentration parameter (dimensionless)
        r_c: Core radius [length units]
        r_t: Tidal (truncation) radius r_c xi_t [length units]
        solution: the King Poisson solution (``solve_king_profile``)

    References:
        King (1966), AJ, 71, 64

    Examples:
        >>> profile = KingProfile.from_W0_rc(W0=7.0, r_c=1.0)
        >>> positions = profile.sample_positions(jnp.ones(100), jax.random.PRNGKey(42))
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    r_t: Float[Array, ""]
    solution: TidalPoissonSolution

    def __init__(self, W0: ArrayLike, r_c: ArrayLike, solution: TidalPoissonSolution):
        """King profile of core radius ``r_c`` on the Poisson ``solution`` for ``W0``.

        Args:
            W0: King concentration parameter (typical 1-12)
            r_c: Core radius [length units]
            solution: ``solve_king_profile(W0)``
        """
        r_c_arr = jnp.asarray(r_c, dtype=jnp.float64)
        self.W0 = jnp.asarray(W0, dtype=jnp.float64)
        self.r_c = r_c_arr
        self.r_t = r_c_arr * solution.xi_t
        self.solution = solution

    @classmethod
    def from_W0_rc(cls, W0: float, r_c: float, *, adjoint=None) -> "KingProfile":
        """
        Create the self-consistent King profile; r_t is the root of W(xi).

        Args:
            W0: King concentration parameter (typical 3-12; supported to ~16)
            r_c: Core radius [length units]

        Returns:
            KingProfile with self-consistent r_t derived from W0

        Examples:
            >>> profile = KingProfile.from_W0_rc(W0=7.0, r_c=1.0)
            >>> print(f"Tidal radius: {profile.r_t:.2f}")

        Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
        for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
        static under JIT; it does not change the physical equations or tolerances.
        """
        require_positive(W0, "KingProfile W0")
        require_positive(r_c, "KingProfile r_c")
        return cls(W0=W0, r_c=r_c, solution=solve_king_profile(W0, adjoint=adjoint))

    def sample_positions(
        self,
        masses: Float[Array, "N"],
        key: PRNGKeyArray,
    ) -> Float[Array, "N 3"]:
        """
        Sample particle positions from King density profile.

        Args:
            masses: Particle masses [mass units]. Only the array length is used.
            key: JAX random key for reproducible sampling

        Returns:
            Particle positions [length units]
        """
        N = len(masses)

        key, subkey = jax.random.split(key)
        radii = self._sample_radii(subkey, N)

        # Isotropic directions: cos(theta) uniform, sin(theta) = sqrt((1-c)(1+c))
        key, subkey = jax.random.split(key)
        c = 1.0 - 2.0 * jax.random.uniform(subkey, shape=(N,))
        sin_t = jnp.sqrt((1.0 - c) * (1.0 + c))
        key, subkey = jax.random.split(key)
        phi = 2.0 * jnp.pi * jax.random.uniform(subkey, shape=(N,))

        return radii[:, None] * jnp.stack(
            [sin_t * jnp.cos(phi), sin_t * jnp.sin(phi), c], axis=1
        )

    def cdf(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Mass fraction M(<r)/M = mu(<r/r_c)/mu, exact by Gauss's theorem."""
        r = jnp.asarray(r, dtype=jnp.float64)
        return self.solution.enclosed_mass(r / self.r_c) / self.solution.mu

    def radial_pdf(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """dF/dr = rho_tilde(r) xi^2 / (mu r_c), the radius density of the mass CDF."""
        xi = jnp.asarray(r, dtype=jnp.float64) / self.r_c
        return self.density(r) * xi**2 / (self.solution.mu * self.r_c)

    def _sample_radii(self, key: PRNGKeyArray, N: int) -> Float[Array, "N"]:
        """
        Radii by the certified inverse of the exact mass CDF (``cdf``) on [0, r_t].

        Args:
            key: JAX random key
            N: Number of particles to sample

        Returns:
            Radii following King profile [length units]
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
        Unnormalized density profile rho(r)/rho_0.

        The King density is the lowered-Maxwellian *volume* density,
        normalized to 1 at the centre:
            rho(r)/rho_0 = rho_hat(psi(r)) / rho_hat(W0)
        with rho_hat(W) = e^W erf(sqrt(W)) - (2/sqrt(pi)) sqrt(W) (1 + 2W/3)
        (king_lowered_maxwellian_density; BT2008 Eq. 4.131), and psi(r) the
        dimensionless potential of the ODE solution (``potential``); zero at and
        beyond the tidal radius.

        Args:
            r: Radial distances [length units]. Can be any shape.

        Returns:
            Unnormalized density at each radius (same shape as input)
        """
        psi_vals = self.potential(jnp.asarray(r, dtype=jnp.float64) / self.r_c)
        rho0 = king_lowered_maxwellian_density(self.W0)
        return king_lowered_maxwellian_density(psi_vals) / rho0

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi), xi = r/r_c, from the ODE's continuous
        solution; 0 at and beyond the tidal radius."""
        return self.solution.potential(xi)

    def mu(self) -> Float[Array, ""]:
        """Dimensionless mass mu(W0) = int_0^xi_t rho_tilde xi^2 dxi (``king_mu``)."""
        return king_mu(self.solution)

    def characteristic_radius(self) -> Float[Array, ""]:
        """
        Return characteristic radius (tidal radius for King).

        Returns:
            Tidal radius [length units]
        """
        return self.r_t


__all__ = ["KingProfile", "king_mu", "solve_king_profile"]
