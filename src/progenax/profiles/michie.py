"""Michie-King anisotropic spherical model.

Combines Michie's (1963) exp(-J^2/2 r_a^2 sigma^2) radial-anisotropy term with King's
(1966) lowered-Maxwellian energy cutoff [exp(-E/sigma^2) - 1] -- the standard
"Michie-King" model (Gunn & Griffin 1979; LIMEPY). Unlike Osipkov-Merritt (which holds a
given density fixed and inverts for f), Michie specifies the DF and solves Poisson for a
new, self-consistent, more centrally-radial density.

See docs/website/99-bibliography/per-paper/michie-1963.md and
an internal design note.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import gauss_legendre_nodes
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.profiles._spherical_poisson import (
    TidalPoissonSolution,
    poisson_second_derivative,
    regular_center_state,
    solve_to_tidal_radius,
)

# Gauss-Legendre rule for each of the two speed panels of the density integral.
_PANEL_NODES, _PANEL_WEIGHTS = gauss_legendre_nodes(32)
_PANEL_T = (_PANEL_NODES + 1.0) / 2.0
_PANEL_WEIGHTS = _PANEL_WEIGHTS / 2.0

# Maclaurin series of F(x)/x in z = x^2 (F = Dawson's function): sum_n (-2 z)^n /
# (2n+1)!!, n = 0..21, highest power first for polyval. At x < 1 the last term is
# 4e-21, so the series is exact to double precision there.
_DAWSON_RATIO_SERIES = jnp.array(
    [(-2.0) ** n / math.prod(range(1, 2 * n + 2, 2)) for n in range(22)][::-1]
)


# Maclaurin series of T1(x) = int_{-1}^{1} (1 - c^2) exp[-x^2 (1 - c^2)] dc in z = x^2:
# sum_n (-z)^n / n! I_{n+1}, I_m = int (1 - c^2)^m dc = 2^(2m+1) (m!)^2 / (2m+1)!; last
# term at x < 1 is 1e-23. Asymptotic series for x >= 8: sum_j c_j x^-(2j+4), c_j =
# (2j-1)!! (j+1) / 2^j, 20 terms (truncation < 1e-17 relative there).
_T1_SERIES = jnp.array(
    [
        (-1.0) ** n
        / math.factorial(n)
        * 2.0 ** (2 * n + 3)
        * math.factorial(n + 1) ** 2
        / math.factorial(2 * n + 3)
        for n in range(24)
    ][::-1]
)
_T1_ASYMPTOTIC = jnp.array(
    [math.prod(range(1, 2 * j, 2)) * (j + 1) / 2.0**j for j in range(20)][::-1]
)
_T1_ASYMPTOTIC_FROM = 8.0


def _kummer_j2_coefficients(n_terms):
    """(16/15) (1/2)_n / ((7/2)_n n!), n = 0..n_terms-1: the Kummer series of T2."""
    out, a = [], 16.0 / 15.0
    for n in range(n_terms):
        out.append(a)
        a *= (n + 0.5) / ((n + 3.5) * (n + 1.0))
    return out


# T2(x) = int_{-1}^{1} (1 - c^2)^2 exp[-x^2 (1 - c^2)] dc. With y = 1 - c^2 it is
# I_2 M(3, 7/2, -beta), beta = x^2, I_2 = 16/15; Kummer's transformation gives
# I_2 e^(-beta) M(1/2, 7/2, beta), a series of positive terms (no cancellation),
# used below x = 8 with 150 terms (the Poisson(64) tail beyond n = 150 is 3e-20).
# Above it, Watson's lemma: sum_j (2j-1)!! (j+1)(j+2) / 2^j beta^-(j+3), 20 terms.
_T2_KUMMER = jnp.array(_kummer_j2_coefficients(150)[::-1])
_T2_ASYMPTOTIC = jnp.array(
    [math.prod(range(1, 2 * j, 2)) * (j + 1) * (j + 2) / 2.0**j for j in range(20)][
        ::-1
    ]
)


def _dawson_ratio(x):
    """F(x)/x for x >= 0, accurate in value and derivative (F = Dawson's function).

    The derivative of the quotient dawsn(x)/x is (1 - F/x)/x - 2F, which cancels
    catastrophically as x -> 0 (relative error ~eps/x^2: 100% at x = 1e-8). Below
    x = 1 the Maclaurin series is used instead, whose derivative is exact; above it
    the quotient, whose derivative no longer cancels. Against a 40-digit evaluation:
    value 2e-16, derivative 2e-13 relative, for x in [1e-8, 100].
    """
    small = x < 1.0
    series = jnp.polyval(_DAWSON_RATIO_SERIES, jnp.where(small, x * x, 0.0))
    x_big = jnp.where(small, 1.0, x)
    return jnp.where(small, series, jax.scipy.special.dawsn(x_big) / x_big)


def _tangential_angle_moment(x):
    """T1(x) = int_{-1}^{1} (1 - c^2) exp[-x^2 (1 - c^2)] dc for x >= 0.

    In closed form T1 = [(1 + 2x^2) F(x) - x] / x^3 (F = Dawson's function), which
    cancels as x -> 0 and, more mildly, as x grows ((1 + 2x^2) F -> x + 1/x). It is
    evaluated from its Maclaurin series below x = 1, the closed form on [1, 8) (at
    most a factor 2x^2 = 128 of cancellation) and its asymptotic series above. Against
    a 40-digit quadrature: value 6e-15, derivative 1e-13 relative, x in [1e-8, 1e3].
    """
    small = x < 1.0
    large = x >= _T1_ASYMPTOTIC_FROM
    series = jnp.polyval(_T1_SERIES, jnp.where(small, x * x, 0.0))
    x_mid = jnp.where(small | large, 2.0, x)
    closed = (
        (1.0 + 2.0 * x_mid**2) * jax.scipy.special.dawsn(x_mid) - x_mid
    ) / x_mid**3
    x_large = jnp.where(large, x, _T1_ASYMPTOTIC_FROM)
    asymptotic = jnp.polyval(_T1_ASYMPTOTIC, 1.0 / x_large**2) / x_large**4
    return jnp.where(small, series, jnp.where(large, asymptotic, closed))


def _tangential_angle_moment_2(x):
    """T2(x) = int_{-1}^{1} (1 - c^2)^2 exp[-x^2 (1 - c^2)] dc for x >= 0.

    The angle integral of u_t^4 / u^4. Below x = 8 from the positive Kummer series
    (see ``_T2_KUMMER``), above it from its asymptotic series; neither cancels.
    T2(0) = 16/15.
    """
    large = x >= _T1_ASYMPTOTIC_FROM
    beta_small = jnp.where(large, 0.0, x * x)
    kummer = jnp.exp(-beta_small) * jnp.polyval(_T2_KUMMER, beta_small)
    x_large = jnp.where(large, x, _T1_ASYMPTOTIC_FROM)
    asymptotic = jnp.polyval(_T2_ASYMPTOTIC, 1.0 / x_large**2) / x_large**6
    return jnp.where(large, asymptotic, kummer)


def _michie_speed_integrand(u, W, s):
    """u^2 [exp(W - u^2/2) - 1] T(s^2 u^2 / 2), with the angle integral in closed form.

    T(beta) = int_{-1}^{1} exp[-beta (1 - c^2)] dc = 2 F(x) / x, x = sqrt(beta) and F
    Dawson's function; F(x)/x -> 1 at x = 0 (the isotropic limit, T = 2).
    """
    x = s * u / jnp.sqrt(2.0)
    return u**2 * jnp.expm1(W - u**2 / 2.0) * 2.0 * _dawson_ratio(x)


def _michie_moment_integrand(u, W, s):
    """Speed integrands of rho_hat, rho_hat <u_r^2> and rho_hat <u_t^2> (last axis).

    With c the cosine between v and the radial direction, u_r = u c and u_t^2 = u^2 (1 -
    c^2) (both tangential components). The angle integrals are T0 = 2 F(x)/x for the
    density, T1 (:func:`_tangential_angle_moment`) for u_t^2 and T0 - T1 for u_r^2,
    x = s u / sqrt(2).
    """
    x = s * u / jnp.sqrt(2.0)
    g = u**2 * jnp.expm1(W - u**2 / 2.0)
    T0 = 2.0 * _dawson_ratio(x)
    T1 = _tangential_angle_moment(x)
    return jnp.stack([g * T0, g * u**2 * (T0 - T1), g * u**2 * T1], axis=-1)


def _michie_fourth_moment_integrand(u, W, s):
    """Speed integrands of rho_hat and rho_hat times <u_r^4>, <u_r^2 u_t^2>, <u_t^4>.

    u_r^4 = u^4 c^4, u_r^2 u_t^2 = u^4 c^2 (1 - c^2) and u_t^4 = u^4 (1 - c^2)^2;
    their angle integrals are T0 - 2 T1 + T2, T1 - T2 and T2.
    """
    x = s * u / jnp.sqrt(2.0)
    g = u**2 * jnp.expm1(W - u**2 / 2.0)
    T0 = 2.0 * _dawson_ratio(x)
    T1 = _tangential_angle_moment(x)
    T2 = _tangential_angle_moment_2(x)
    g4 = g * u**4
    return jnp.stack(
        [g * T0, g4 * (T0 - 2.0 * T1 + T2), g4 * (T1 - T2), g4 * T2], axis=-1
    )


def _speed_panels(integrand, W, s):
    """int_0^{sqrt(2W)} integrand(u, W, s) du on the two Gauss-Legendre speed panels.

    The angle factors change from their isotropic values to a power-law tail across
    u ~ 1/s, so the range is split there: Gauss-Legendre (32 nodes) on [0, min(1/s,
    sqrt(2W))] and in ln u above it. ``W`` must be positive. Works for scalar or
    vector-valued integrands (vector on the last axis).
    """
    u_max = jnp.sqrt(2.0 * W)
    s_pos = s > 0.0
    split = jnp.where(s_pos, jnp.minimum(u_max, 1.0 / jnp.where(s_pos, s, 1.0)), u_max)
    u_lin = split * _PANEL_T
    f_lin = integrand(u_lin, W, s)
    w = _PANEL_WEIGHTS.reshape((-1,) + (1,) * (jnp.ndim(f_lin) - 1))
    inner = split * jnp.sum(w * f_lin, axis=0)
    log_span = jnp.log(u_max / split)
    u_log = split * jnp.exp(log_span * _PANEL_T)
    f_log = integrand(u_log, W, s)
    u_log = u_log.reshape(w.shape)
    outer = log_span * jnp.sum(w * u_log * f_log, axis=0)
    return inner + outer


def michie_density(W, s):
    """Dimensionless Michie-King volume density rho_hat(W, s), s = r / r_a.

    The velocity-space integral of f ∝ exp(-s^2 u_t^2/2) [exp(W - u^2/2) - 1] over the
    bound region u^2 < 2W (u = v/sigma), divided by 2 pi. In speed and direction cosine
    the angle integral is closed form (Dawson's function, see
    ``_michie_speed_integrand``), leaving

        rho_hat(W, s) = int_0^{sqrt(2W)} u^2 [e^{W - u^2/2} - 1] T(s^2 u^2/2) du,

    an analytic integrand with no endpoint singularity. T changes from 2 to ~2/(s^2 u^2)
    across u ~ 1/s, so the speed range is split there: Gauss-Legendre on [0, min(1/s,
    sqrt(2W))] and in ln u above it, 32 nodes each. Against a 40-digit quadrature the
    relative error is <= 1e-15 for s sqrt(W) <= 30, 1e-10 at 100 and 1e-9 at 2600 (the
    former 256-point trapezoid in u_t was 2e-5 to 2e-3 off). At s = 0 this is
    sqrt(2 pi) times the King density. W <= 0 returns zero.

    Args:
        W: Dimensionless potential (scalar). s: Dimensionless radius r/r_a (scalar).

    Returns:
        rho_hat(W, s), unnormalized (consistent constant across W, s).
    """
    W = jnp.asarray(W)
    s = jnp.asarray(s)
    W_pos = jnp.where(W > 0.0, W, 1.0)
    return jnp.where(W > 0.0, _speed_panels(_michie_speed_integrand, W_pos, s), 0.0)


def michie_velocity_moments(W, s):
    """Second velocity moments <u_r^2> and <u_t^2> of the Michie-King DF at (W, s).

    u = v / sigma; u_t^2 is the sum of both tangential components, so sigma_t^2 =
    sigma^2 <u_t^2> / 2. The moments are ratios of speed integrals taken on the same
    panels as :func:`michie_density`, with the angle integrals in closed form (see
    ``_michie_moment_integrand``). As W -> 0 the bound region shrinks to u -> 0, where
    the anisotropy factor -> 1: the moments vanish and the DF becomes isotropic;
    W <= 0 returns (0, 0).

    Returns:
        (<u_r^2>, <u_t^2>), dimensionless.
    """
    W = jnp.asarray(W)
    s = jnp.asarray(s)
    W_pos = jnp.where(W > 0.0, W, 1.0)
    rho, rho_ur2, rho_ut2 = jnp.moveaxis(
        _speed_panels(_michie_moment_integrand, W_pos, s), -1, 0
    )
    bound = W > 0.0
    return jnp.where(bound, rho_ur2 / rho, 0.0), jnp.where(bound, rho_ut2 / rho, 0.0)


def michie_fourth_moments(W, s):
    """Fourth velocity moments <u_r^4>, <u_r^2 u_t^2>, <u_t^4> of the Michie-King DF.

    u = v / sigma and u_t^2 the sum of both tangential components, as in
    :func:`michie_velocity_moments`, on the same speed panels and with the angle
    integrals in closed form. For a spherical DF the single tangential components
    follow: <u_theta^4> = 3 <u_t^4> / 8, <u_theta^2 u_phi^2> = <u_t^4> / 8 and
    <u_r^2 u_theta^2> = <u_r^2 u_t^2> / 2. W <= 0 returns zeros.

    Returns:
        (<u_r^4>, <u_r^2 u_t^2>, <u_t^4>), dimensionless.
    """
    W = jnp.asarray(W)
    s = jnp.asarray(s)
    W_pos = jnp.where(W > 0.0, W, 1.0)
    rho, a4, ab, b4 = jnp.moveaxis(
        _speed_panels(_michie_fourth_moment_integrand, W_pos, s), -1, 0
    )
    bound = W > 0.0
    safe = jnp.where(bound, rho, 1.0)
    return tuple(jnp.where(bound, m / safe, 0.0) for m in (a4, ab, b4))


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
    W0: ArrayLike, ra_hat: ArrayLike, *, adjoint=None
) -> TidalPoissonSolution:
    """Solve the Michie-King Poisson equation from the centre to the tidal radius.

    Integrates from xi = 1e-6 on the regular central series with Tsit5 (rtol 1e-10,
    absolute tolerance 1e-14 W0) and stops where psi = 0: the tidal radius, located
    on the solver's continuous solution. The returned solution gives psi(xi),
    psi'(xi) and the enclosed mass mu(<xi) = -xi^2 psi'/9 at any radius; there is no
    output grid or integration domain to choose.

    Args:
        W0: Central concentration (psi(0) = W0).
        ra_hat: Anisotropy radius in core-radius units, r_a / r_c. ra_hat -> infinity is
            the isotropic King limit. Below a W0-dependent value the radial orbits
            give a model with no finite tidal radius (Gieles & Zocchi 2015, Sec. 3);
            the solve then raises ValueError, eagerly and under JIT.

    Measured: xi_t equals the crossing on a 40,000-point fixed grid to 5e-9
    (W0 = 3-7, r_a/r_c = 5-10), in 142-349 adaptive steps.

    References:
        Michie (1963), MNRAS 125, 127 (Eq. 5.8); King (1966), AJ 71, 64.

    First derivatives (forward or reverse mode) are the solve's error-controlled
    forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
    allows second derivatives (nested forward mode), which raise with the default
    adjoint=None. Keep this choice static under JIT; it does not change the physical
    equations or tolerances.
    """
    xi_start = 1e-6
    return solve_to_tidal_radius(
        _michie_poisson_rhs,
        regular_center_state(W0, xi_start),
        (W0, ra_hat),
        W0,
        xi_start=xi_start,
        adjoint=adjoint,
    )


_michie_density_vec = jax.vmap(michie_density)  # over (W, s) grids


class MichieProfile(eqx.Module):
    """Michie-King anisotropic spherical density profile (SpatialProfile).

    The self-consistent density of the Michie-King model (Michie 1963 anisotropy + King
    1966 cutoff). More centrally-radial and more extended than the isotropic King model;
    r_a -> infinity recovers King. Construct with ``from_W0_rc``.

    Attributes:
        W0: central concentration. r_c: core radius. r_a: anisotropy radius [length].
        r_t: tidal radius r_c xi_t (derived). solution: the Poisson solution,
        continuous in xi = r/r_c (psi, psi', enclosed mass; ``solve_michie_profile``).

    References:
        Michie (1963), MNRAS 125, 127; King (1966), AJ 71, 64.
    """

    W0: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    r_t: Float[Array, ""]
    solution: TidalPoissonSolution

    def __init__(self, W0, r_c, r_a, solution: TidalPoissonSolution):
        """Michie-King profile of core radius ``r_c`` and anisotropy radius ``r_a`` on
        the Poisson ``solution`` for (W0, r_a/r_c); r_t = r_c xi_t. Prefer
        :meth:`from_W0_rc`, which solves the Poisson equation."""
        self.W0 = jnp.asarray(W0, dtype=jnp.float64)
        self.r_c = jnp.asarray(r_c, dtype=jnp.float64)
        self.r_a = jnp.asarray(r_a, dtype=jnp.float64)
        self.solution = solution
        self.r_t = self.r_c * solution.xi_t

    @classmethod
    def from_W0_rc(
        cls, W0: float, r_c: float, r_a: float, *, adjoint=None
    ) -> "MichieProfile":
        """Construct a self-consistent Michie-King profile from (W0, r_c, r_a).

        Solves the anisotropic Poisson equation to its tidal zero
        (:func:`solve_michie_profile`); r_t = r_c xi_t carries its parameter
        derivatives by the implicit-function theorem. Raises ValueError, eagerly and
        under JIT, when the model has no finite tidal radius.

        First derivatives (forward or reverse mode) are the solve's error-controlled
        forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the physical
        equations or tolerances.
        """
        return cls(W0, r_c, r_a, solve_michie_profile(W0, r_a / r_c, adjoint=adjoint))

    def sample_positions(
        self, masses: Float[Array, "N"], key: PRNGKeyArray
    ) -> Float[Array, "N 3"]:
        """Positions: radii by the certified inverse of the exact mass CDF, directions
        uniform on the sphere (the density is spherical; the anisotropy is in the
        velocities). Only the length of ``masses`` is used."""
        N = len(masses)
        key_r, key_c, key_phi = jax.random.split(key, 3)
        radii = self._sample_radii(key_r, N)
        c = 1.0 - 2.0 * jax.random.uniform(key_c, shape=(N,))
        sin_theta = jnp.sqrt((1.0 - c) * (1.0 + c))
        phi = 2.0 * jnp.pi * jax.random.uniform(key_phi, shape=(N,))
        return jnp.stack(
            [
                radii * sin_theta * jnp.cos(phi),
                radii * sin_theta * jnp.sin(phi),
                radii * c,
            ],
            axis=1,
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
        """Radii by the certified inverse of :meth:`cdf` on [0, r_t]."""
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
        r = jnp.asarray(r, dtype=jnp.float64)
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
        """Dimensionless potential psi(xi) >= 0, xi = r/r_c, from the ODE's continuous
        solution; 0 at and beyond the tidal radius."""
        return self.solution.potential(xi)

    def mu(self) -> Float[Array, ""]:
        """Dimensionless mass int_0^xi_t rho_tilde xi^2 dxi = -xi_t^2 psi'(xi_t)/9."""
        return self.solution.mu

    def characteristic_radius(self) -> Float[Array, ""]:
        """Return the stored tidal radius r_t as the characteristic length.

        Returns:
            Scalar tidal radius in the same length units as r_c and r_a
            (pc when using STELLAR units).

        Notes:
            The tidal radius is the zero of the potential on the continuous solution.
        """
        return self.r_t


__all__ = ["michie_density", "solve_michie_profile", "MichieProfile"]
