"""Michie-King anisotropic spherical model.

Combines Michie's (1963) exp(-J^2/2 r_a^2 sigma^2) radial-anisotropy term with King's
(1966) lowered-Maxwellian energy cutoff [exp(-E/sigma^2) - 1] -- the standard
"Michie-King" model (Gunn & Griffin 1979; LIMEPY). Unlike Osipkov-Merritt (which holds a
given density fixed and inverts for f), Michie specifies the DF and solves Poisson for a
new, self-consistent, more centrally-radial density.

See docs/website/99-bibliography/per-paper/michie-1963.md and
an internal design note.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.profiles._spherical_poisson import (
    hermite_potential,
    poisson_second_derivative,
    regular_center_state,
    total_mass_from_exterior,
)
from progenax.profiles.king import _find_tidal_radius, _require_tidal_crossing

_N_U = 256  # tangential-velocity quadrature resolution for the density integral


def _michie_radial_integral(a):
    """Integral of the lowered Maxwellian over the bounded radial velocity.

    I(a) = sqrt(2*pi)*exp(a^2/2)*erf(a/sqrt(2)) - 2*a obeys
    I' = a*I + 2*a^2. Its positive series starts at (2/3)*a^3,
    with successive terms multiplied by a^2/(2*k+3), k=1,2,... .
    Thirteen terms at a<=0.5 leave a relative tail below 7e-24.
    """
    small = a <= 0.5
    a_small = jnp.where(small, a, 0.0)
    term = (2.0 / 3.0) * a_small**3
    series = term
    for k in range(1, 13):
        term = term * a_small**2 / (2 * k + 3)
        series = series + term
    a_large = jnp.where(small, 1.0, a)
    direct = (
        jnp.sqrt(2.0 * jnp.pi)
        * jnp.exp(a_large**2 / 2.0)
        * jax.scipy.special.erf(a_large / jnp.sqrt(2.0))
        - 2.0 * a_large
    )
    return jnp.where(small, series, direct)


def michie_density(W, s, n_u: int = _N_U):
    """Dimensionless Michie-King volume density rho_hat(W, s), s = r / r_a.

    The velocity-space integral of f ∝ exp(-s^2 u_t^2/2) [exp(W - u^2/2) - 1] over the
    bound region u^2 < 2W (u = v/sigma). The radial (u_r) integral is closed-form, leaving
    a 1-D tangential (u_t) quadrature:

        rho_hat(W, s) = int_0^{sqrt(2W)} u_t e^{-s^2 u_t^2/2}
                        [ e^{W - u_t^2/2} sqrt(2 pi) erf(a/sqrt 2) - 2 a ] du_t,
        a = sqrt(2W - u_t^2).

    At s=0 the continuum integral equals sqrt(2 pi) times the King density.
    The finite tangential trapezoid approximates that identity. The radial
    integral uses a positive small-a series to avoid cancellation. W <= 0
    returns zero with a finite inactive branch; positive W is not floored.

    Args:
        W: Dimensionless potential (scalar). s: Dimensionless radius r/r_a (scalar).
        n_u: Tangential quadrature points.

    Returns:
        rho_hat(W, s), unnormalized (consistent constant across W, s).
    """
    W = jnp.asarray(W)
    W_pos = jnp.where(W > 0.0, W, 1.0)
    u_t = jnp.linspace(0.0, jnp.sqrt(2.0 * W_pos), n_u)
    # a = sqrt(2W - u_t^2) hits 0 at the endpoint; sqrt has infinite derivative there,
    # so guard with the double-where pattern (no sqrt(0) reaches the backward pass).
    arg = 2.0 * W_pos - u_t**2
    a = jnp.where(arg > 0.0, jnp.sqrt(jnp.where(arg > 0.0, arg, 1.0)), 0.0)
    inner = _michie_radial_integral(a)
    integrand = u_t * jnp.exp(-(s**2) * u_t**2 / 2.0) * inner
    rho = jnp.trapezoid(integrand, u_t)
    return jnp.where(W > 0.0, rho, 0.0)


def _michie_poisson_rhs(xi, y, args):
    """RHS of the Michie-King Poisson equation (anisotropic, radius-dependent).

    Same factor-of-9 nondimensionalisation as King (xi = r/r_c), but the density is the
    *anisotropic* rho_hat(psi, xi/ra_hat), normalised at the centre (s=0). ra_hat ->
    infinity reduces this to King's RHS exactly.
    """
    W0, ra_hat = args
    psi, dpsi_dxi = y[0], y[1]
    s = xi / ra_hat
    rho0 = michie_density(W0, 0.0)
    rho_tilde = jnp.where(
        rho0 > 0.0,
        michie_density(psi, s) / jnp.where(rho0 > 0.0, rho0, 1.0),
        0.0,
    )
    d2psi_dxi2 = poisson_second_derivative(xi, dpsi_dxi, rho_tilde)
    return jnp.array([dpsi_dxi, d2psi_dxi2])


def solve_michie_profile(
    W0: ArrayLike,
    ra_hat: ArrayLike,
    xi_max: float = 800.0,
    n_points: int = 3000,
    *,
    adjoint=None,
):
    """Solve the Michie-King Poisson equation from the centre outward to psi -> 0.

    Args:
        W0: Central concentration (psi(0) = W0).
        ra_hat: Anisotropy radius in core-radius units, r_a / r_c. ra_hat -> infinity is
            the isotropic King limit. Below a W0-dependent threshold the radial orbits
            can produce very extended models. A concrete-input call raises
            ValueError when the finite integration domain does not establish
            the potential crossing; that alone does not classify infinite extent.
        xi_max: Maximum dimensionless radius. Larger than King's default because
            anisotropic models are far more extended (xi_t up to several hundred).
        n_points: output grid size.

    Returns:
        3-tuple ``(xi_grid, psi_clamped, psi_raw)``. ``psi_clamped`` is psi >= 0,
        truncated at the tidal radius (the physical potential used for density /
        CDF / mu). ``psi_raw`` is the UNCLAMPED ODE solution (negative past the
        crossing) -- feed it to ``_find_tidal_radius`` so d(xi_t)/dW0 flows (audit
        Task 1.2b; see ``solve_king_profile``). The forward value of xi_t is the
        same either way; only the gradient differs.

    References:
        Michie (1963), MNRAS 125, 127 (Eq. 5.8); King (1966), AJ 71, 64.

    Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
    for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
    static under JIT; it does not change the physical equations or tolerances.
    """
    xi_span = (1e-6, xi_max)
    y0 = regular_center_state(W0, xi_span[0])
    term = diffrax.ODETerm(_michie_poisson_rhs)
    solver = diffrax.Tsit5()
    stepsize_controller = diffrax.PIDController(rtol=1e-10, atol=1e-12)
    saveat = diffrax.SaveAt(ts=jnp.linspace(xi_span[0], xi_span[1], n_points))
    solution = diffrax.diffeqsolve(
        term,
        solver,
        t0=xi_span[0],
        t1=xi_span[1],
        dt0=1e-4,
        y0=y0,
        args=(W0, ra_hat),
        saveat=saveat,
        stepsize_controller=stepsize_controller,
        adjoint=diffrax.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
        max_steps=100000,
    )
    xi_grid = solution.ts
    psi_end = solution.ys[-1, 0]  # psi at xi_max (negative once truncated)
    psi_raw = solution.ys[:, 0]  # UNCLAMPED (negative past r_t); for _find_tidal_radius
    dpsi_raw = solution.ys[:, 1]  # the ODE's own dpsi/dxi at the nodes
    psi_grid = jnp.maximum(psi_raw, 0.0)

    # Finite-domain crossing guard (concrete inputs only; skipped under tracing).
    # A positive endpoint does not by itself distinguish an unresolved extended
    # model from an infinite-extent model, or determine its total mass.
    if isinstance(W0, (int, float)) and isinstance(ra_hat, (int, float)):
        if float(psi_end) > 1e-3 * W0:
            raise ValueError(
                f"Michie-King model with W0={W0}, r_a/r_c={ra_hat} does not truncate "
                f"within xi_max={xi_max} (psi(xi_max)={float(psi_end):.3f} > 0): the "
                f"finite domain has not established a tidal crossing. Check resolution "
                f"and a larger integration domain, and assess the anisotropy before "
                f"classifying the model's extent."
            )
    return xi_grid, psi_grid, psi_raw, dpsi_raw


_michie_density_vec = jax.vmap(michie_density)  # over (W, s) grids


class MichieProfile(eqx.Module):
    """Michie-King anisotropic spherical density profile (SpatialProfile).

    The self-consistent density of the Michie-King model (Michie 1963 anisotropy + King
    1966 cutoff). More centrally-radial and more extended than the isotropic King model;
    r_a -> infinity recovers King. Construct with ``from_W0_rc``.

    Attributes:
        W0: central concentration. r_c: core radius. r_a: anisotropy radius [length].
        r_t: tidal radius (derived). xi_grid, psi_grid: ODE nodes and max(psi, 0).
        psi_raw_grid, dpsi_grid: unclamped psi and the ODE's dpsi/dxi at the nodes;
        between nodes psi is their cubic Hermite (``potential``). _r_grid, _cdf_grid:
        precomputed mass-CDF for inverse-transform position sampling.

    References:
        Michie (1963), MNRAS 125, 127; King (1966), AJ 71, 64.
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    r_t: Float[Array, ""]
    xi_grid: Float[Array, "n_points"]
    psi_grid: Float[Array, "n_points"]
    psi_raw_grid: Float[Array, "n_points"]
    dpsi_grid: Float[Array, "n_points"]
    _r_grid: Float[Array, "n_grid"]
    _cdf_grid: Float[Array, "n_grid"]

    def __init__(
        self, W0, r_c, r_a, r_t, xi_grid, psi_raw_grid, dpsi_grid, n_grid: int = 1000
    ):
        """Build the profile from a solved Michie-King ODE and precompute the mass CDF.

        Prefer the :meth:`from_W0_rc` constructor, which solves the ODE and derives r_t;
        this initializer takes the already-solved (xi_grid, psi_raw_grid, dpsi_grid) plus the derived
        r_t and builds the inverse-transform position-sampling CDF on a sqrt-stretched
        radial grid (r = r_t u^2), which concentrates points in the core that a linear
        grid under-resolves at high W0 (audit R4, same fix as KingProfile).

        Args:
            W0: Central concentration psi(0) = W0 (dimensionless).
            r_c: Core radius [length].
            r_a: Anisotropy radius [length].
            r_t: Tidal radius [length] (derived by :meth:`from_W0_rc`).
            xi_grid: Dimensionless-radius grid xi = r/r_c from the Poisson solve.
            psi_raw_grid: Unclamped dimensionless potential on ``xi_grid``.
            dpsi_grid: The ODE's dpsi/dxi on ``xi_grid``.
            n_grid: Number of points on the precomputed mass-CDF grid (default 1000).

        Differentiability:
            The sqrt-stretched CDF grid is smooth in r_t, so the constructor is
            reverse-mode differentiable wrt the inputs.
        """
        W0_a = jnp.asarray(W0, dtype=jnp.float64)
        r_c_a = jnp.asarray(r_c, dtype=jnp.float64)
        r_a_a = jnp.asarray(r_a, dtype=jnp.float64)
        r_t_a = jnp.asarray(r_t, dtype=jnp.float64)
        xi_a = jnp.asarray(xi_grid, dtype=jnp.float64)
        psi_raw_a = jnp.asarray(psi_raw_grid, dtype=jnp.float64)
        dpsi_a = jnp.asarray(dpsi_grid, dtype=jnp.float64)
        psi_a = jnp.maximum(psi_raw_a, 0.0)

        # sqrt-stretched grid (r = r_t * u^2): concentrates points in the core,
        # which a linear grid under-resolves at high W0 (audit R4 — same fix as
        # KingProfile). Smooth in r_t -> differentiable.
        u_grid = jnp.linspace(0.0, 1.0, n_grid)
        r_grid = r_t_a * u_grid**2
        psi_vals = hermite_potential(r_grid / r_c_a, xi_a, psi_raw_a, dpsi_a, W0_a)
        s_vals = r_grid / r_a_a  # = (r/r_c) / (r_a/r_c)

        rho0 = michie_density(W0_a, 0.0)
        rho_vals = _michie_density_vec(psi_vals, s_vals)
        rho_grid = jnp.where(
            rho0 > 0.0, rho_vals / jnp.where(rho0 > 0.0, rho0, 1.0), 0.0
        )
        rho_grid = jnp.where(r_grid <= r_t_a, rho_grid, 0.0)

        # Non-uniform trapezoid: variable spacing -> weight by diff(r_grid).
        integrand = 4.0 * jnp.pi * r_grid**2 * rho_grid
        M_cum = jnp.concatenate(
            [
                jnp.zeros(1, dtype=integrand.dtype),
                jnp.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(r_grid)),
            ]
        )
        cdf_grid = M_cum / (M_cum[-1] + 1e-30)

        object.__setattr__(self, "W0", W0_a)
        object.__setattr__(self, "r_c", r_c_a)
        object.__setattr__(self, "r_a", r_a_a)
        object.__setattr__(self, "r_t", r_t_a)
        object.__setattr__(self, "xi_grid", xi_a)
        object.__setattr__(self, "psi_grid", psi_a)
        object.__setattr__(self, "psi_raw_grid", psi_raw_a)
        object.__setattr__(self, "dpsi_grid", dpsi_a)
        object.__setattr__(self, "_r_grid", r_grid)
        object.__setattr__(self, "_cdf_grid", cdf_grid)

    @classmethod
    def from_W0_rc(
        cls,
        W0: float,
        r_c: float,
        r_a: float,
        xi_max: float = 800.0,
        n_ode_points: int = 3000,
        n_grid: int = 1000,
        *,
        adjoint=None,
    ) -> "MichieProfile":
        """Construct a self-consistent Michie-King profile from (W0, r_c, r_a).

        Solves the anisotropic Michie-King Poisson equation outward from the centre
        (:func:`solve_michie_profile`) and derives the tidal radius r_t from where the
        dimensionless potential psi crosses 0. The UNCLAMPED psi_raw is fed to
        ``_find_tidal_radius`` so d(r_t)/dW0 flows through the crossing interpolation
        (audit Task 1.2b); the forward value of r_t is identical either way.

        Args:
            W0: Central concentration psi(0) = W0 (dimensionless).
            r_c: Core radius [length].
            r_a: Anisotropy radius [length]; r_a -> infinity recovers the isotropic
                King model. Strong radial anisotropy can require a much larger
                resolved integration domain to assess the model's extent.
            xi_max: Maximum dimensionless radius xi = r/r_c for the ODE solve
                (default 800.0; larger than King's because anisotropic models are far
                more extended).
            n_ode_points: Number of output points on the Poisson ODE grid (default 3000).
            n_grid: Number of points on the precomputed mass-CDF position-sampling grid
                (default 1000).

        Returns:
            MichieProfile with W0, r_c, r_a, derived r_t, the ODE solution
            (xi_grid, psi_raw_grid, dpsi_grid), and the precomputed CDF.

        Raises:
            ValueError: Via :func:`solve_michie_profile` for concrete inputs when
                the finite domain has not established a tidal crossing. This is
                not a proof of infinite extent or infinite mass.

        The factory also requires a finite raw potential that starts positive
        and brackets an actual tidal zero, including under JIT. The manual
        precomputed-grid constructor does not impose this factory check.

        Differentiability:
            Reverse-mode differentiable wrt W0/r_c/r_a (the r_t crossing uses the
            UNCLAMPED psi_raw so the gradient flows).

        Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode()
        for forward AD, or diffrax.DirectAdjoint() for both. Keep this choice
        static under JIT; it does not change the physical equations or tolerances.
        """
        # Feed UNCLAMPED psi_raw to _find_tidal_radius so d(r_t)/dW0 flows
        # through the crossing interpolation (audit Task 1.2b).
        xi_grid, _, psi_raw, dpsi = solve_michie_profile(
            W0,
            r_a / r_c,
            xi_max=xi_max,
            n_points=n_ode_points,
            adjoint=adjoint,
        )
        xi_t = _find_tidal_radius(xi_grid, psi_raw, dpsi)
        prof = cls(W0, r_c, r_a, r_c * xi_t, xi_grid, psi_raw, dpsi, n_grid=n_grid)
        _require_tidal_crossing(psi_raw)
        return prof

    def sample_positions(
        self, masses: Float[Array, "N"], key: PRNGKeyArray
    ) -> Float[Array, "N 3"]:
        """Inverse-transform sample 3-D positions from the Michie-King density.

        Draws radii by inverting the precomputed mass CDF and assigns isotropic angular
        directions (uniform on the sphere). The Michie-King density is spatially
        isotropic; the model's radial anisotropy lives in velocity space (the DF), not
        in the positions.

        Args:
            masses: Particle masses (N,) [M_sun]. Only the length N is used -- the mass
                values do not affect the spatial sampling.
            key: JAX random key.

        Returns:
            Cartesian positions (N, 3) [length units].

        Differentiability:
            Reverse-mode differentiable wrt the profile parameters through the CDF
            interpolation; the random draw itself is reparameterized (uniform u).
        """
        N = len(masses)
        key_r, key_theta, key_phi = jax.random.split(key, 3)
        u = jax.random.uniform(key_r, shape=(N,))
        radii = jnp.interp(u, self._cdf_grid, self._r_grid)

        cos_theta = 1.0 - 2.0 * jax.random.uniform(key_theta, shape=(N,))
        theta = jnp.arccos(cos_theta)
        phi = 2.0 * jnp.pi * jax.random.uniform(key_phi, shape=(N,))
        x = radii * jnp.sin(theta) * jnp.cos(phi)
        y = radii * jnp.sin(theta) * jnp.sin(phi)
        z = radii * jnp.cos(theta)
        return jnp.stack([x, y, z], axis=1)

    def density(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Normalized Michie-King volume density rho(r)/rho_0.

        Evaluates the dimensionless potential psi(r/r_c) of the ODE solution, then
        evaluates the anisotropic dimensionless density (:func:`michie_density`) at
        (psi, r/r_a) and normalizes by the central value rho_0 = michie_density(W0, 0).
        Returns 0 outside the tidal radius r_t.

        Args:
            r: Radii [length units] (any broadcastable shape).

        Returns:
            Normalized density rho(r)/rho_0 (dimensionless), same shape as ``r``; 0 for
            r > r_t.

        Differentiability:
            Reverse-mode differentiable wrt r and the profile parameters (the where-mask
            at r_t is a smooth-elsewhere step; cf. the gradient notes on the King/Michie
            equilibrium-solver profiles in ``kinematics/dispersion.py``).
        """
        psi = self.potential(r / self.r_c)
        rho0 = michie_density(self.W0, 0.0)
        rho = jnp.where(
            rho0 > 0.0,
            _michie_density_vec(jnp.atleast_1d(psi), jnp.atleast_1d(r / self.r_a))
            / jnp.where(rho0 > 0.0, rho0, 1.0),
            0.0,
        )
        rho = jnp.reshape(rho, jnp.shape(r))
        return jnp.where(r <= self.r_t, rho, 0.0)

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential psi(xi), xi = r/r_c: cubic Hermite through the ODE's
        (psi, dpsi/dxi) at the saved nodes, fourth order; 0 beyond the tidal radius."""
        return hermite_potential(
            xi, self.xi_grid, self.psi_raw_grid, self.dpsi_grid, self.W0
        )

    def mu(self) -> Float[Array, ""]:
        """Dimensionless mass int_0^xi_t rho_tilde xi^2 dxi = -xi^2 psi'/9 beyond r_t."""
        return total_mass_from_exterior(self.xi_grid, self.dpsi_grid)

    def characteristic_radius(self) -> Float[Array, ""]:
        """Return the stored tidal radius r_t as the characteristic length.

        Returns:
            Scalar tidal radius in the same length units as r_c and r_a
            (pc when using STELLAR units).

        Notes:
            The :meth:`from_W0_rc` constructor derives this boundary from the
            potential's zero crossing. This accessor returns the stored value.
        """
        return self.r_t


__all__ = ["michie_density", "solve_michie_profile", "MichieProfile"]
