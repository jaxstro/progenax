"""
Multi-mass LIMEPY coupled equilibrium (Gieles & Zocchi 2015, Section 2.2).

A first-principles, differentiable, multi-mass lowered-isothermal model: one shared
self-consistent potential phi(r) with per-component velocity scales set by the
equipartition parameter delta. Heavier components get a smaller velocity scale, hence a
deeper effective well and central concentration -- mass segregation AS A GENUINE
EQUILIBRIUM (each component individually virial, Q_j = 1/2).

Three layers:
  A. solve_multicomponent_limepy(alpha_j, rescale_j, ...) -- one coupled Poisson solve
     given central density fractions alpha_j and DIRECT per-component scales (Engine A
     core); solve_multimass_limepy is its thin mass-segregation wrapper. The solve
     integrates from the centre to the tidal zero of the potential and carries, as
     ODE states, each component's mass, radius second moment, kinetic and potential
     virial integrals, so these are exact to the ODE tolerance at every radius.
  B. find_alpha_for_masses(m_j, M_j, ...) -- the GZ15 Section 4 mass-function
     iteration ("eigenvalue problem ... solved by iteration") for the alpha_j that
     reproduce target masses, using the GZ15 stabilized sqrt-update
     alpha_j <- alpha_j sqrt(M_j/M_j') -- NOT Gunn & Griffin's linear M_j/M_j'
     update, which diverges for wide mass functions (this module).
  C. The user-facing model is progenax.cluster.multicomponent.MultiComponentCluster;
     this module keeps its IMF-binning and direction helpers.

Isotropic and per-component anisotropic (ra_hat_j; mass path: r_{a,j} = r_a mu_j^eta).

References:
    Gieles, M. & Zocchi, A. (2015), MNRAS, 454, 576 (Eqs. 24-29, Section 4.1).
"""

import functools
from typing import Literal, NamedTuple, Tuple, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PRNGKeyArray

from progenax.numerics import ln_mass_expectation
from progenax.profiles._spherical_poisson import (
    TidalPoissonSolution,
    poisson_second_derivative,
    regular_center_state,
    solve_to_tidal_radius,
)
from progenax.profiles.limepy import (
    _SPEED_ONE_MINUS_T,
    _SPEED_T,
    _SPEED_WEIGHTS,
    _angle_integral_T,
    lowered_exponential,
)

_XI_START = 1e-6


def _aniso_density_moments(W, p, g):
    """Unnormalized anisotropic density and density times <u^2> at (W, p).

    rho(W, p) = int_0^{sqrt(2W)} u^2 E_gamma(g, W - u^2/2) T(p^2 u^2/2) du and the
    same integral with u^4: the speed |v| = s_j u is angle-independent, so the
    second moment shares the speed and angle quadrature of the density. Both
    are 0 for W <= 0. Same tanh-sinh speed rule and closed-form angle integral
    as ``progenax.profiles.limepy._aniso_density_scalar``.
    """
    W_pos = jnp.where(W > 0.0, W, 1.0)
    u = jnp.sqrt(2.0 * W_pos) * _SPEED_T
    E = lowered_exponential(g, W_pos * _SPEED_ONE_MINUS_T * (1.0 + _SPEED_T))
    weight = jnp.sqrt(2.0 * W_pos) * _SPEED_WEIGHTS * u**2 * E
    weight = weight * _angle_integral_T(p**2 * u**2 / 2.0)
    rho = jnp.sum(weight)
    rho_u2 = jnp.sum(weight * u**2)
    return jnp.where(W > 0.0, rho, 0.0), jnp.where(W > 0.0, rho_u2, 0.0)


def _aniso_v2hat_scalar(W, p, g):
    """Dimensionless 3-D mean-square speed <u^2> of the anisotropic speed distribution
    at potential W and anisotropy p (in units of s_j^2). Since the speed |v|=s_j u is
    angle-independent, <u^2> = int u^4 E_gamma(g,W-u^2/2) T(p^2 u^2/2) du /
    int u^2 E_gamma(...) T(...) du, with T the tangential-angle integral (= isotropic
    moment when p -> 0)."""
    rho, rho_u2 = _aniso_density_moments(W, p, g)
    return jnp.where(W > 0.0, rho_u2 / jnp.where(W > 0.0, rho, 1.0), 0.0)


def _unnormalized_sources(W, xi, rescale, ra_hat_j, g, is_aniso):
    """Per-component unnormalized (density, density x <u^2>) at shared potential W.

    Component j rides the shared potential at depth rescale_j W. Isotropic:
    E_gamma(g+3/2, W_j) and 3 E_gamma(g+5/2, W_j) (Gieles & Zocchi 2015, Eq. 29
    and its second moment). Anisotropic: the speed-angle quadrature at
    p_j = xi / ra_hat_j. Zero where W_j <= 0.
    """
    W_j = rescale * W
    if is_aniso:
        return jax.vmap(lambda w, p: _aniso_density_moments(w, p, g))(
            W_j, xi / ra_hat_j
        )
    return lowered_exponential(g + 1.5, W_j), 3.0 * lowered_exponential(g + 2.5, W_j)


def _coupled_rhs(xi, y, args, *, is_aniso):
    """State [W, W', nu_j, kappa_j, tau_j, omega_j] (each block n_comp long).

        nu_j'    = rho_j xi^2                   (component mass)
        kappa_j' = rho_j xi^4                   (mass times r^2)
        tau_j'   = rho_j <u^2>_j xi^2           (twice kinetic energy / s_j^2)
        omega_j' = rho_j xi (-xi^2 W')          (minus the potential virial term)

    with rho_j the component density normalized to its central value, so that
    W'' + 2 W'/xi = -9 sum_j alpha_j rho_j.
    """
    alpha, rescale, ra_hat_j, g, rho0, rho_u2_0 = args
    W, dW = y[0], y[1]
    rho, rho_u2 = _unnormalized_sources(W, xi, rescale, ra_hat_j, g, is_aniso)
    rho = rho / rho0
    rho_u2 = rho_u2 / rho0
    d2 = poisson_second_derivative(xi, dW, jnp.sum(alpha * rho))
    x2 = xi * xi
    return jnp.concatenate(
        [jnp.stack([dW, d2]), rho * x2, rho * x2 * x2, rho_u2 * x2, -rho * xi * x2 * dW]
    )


_iso_rhs = functools.partial(_coupled_rhs, is_aniso=False)
_aniso_rhs = functools.partial(_coupled_rhs, is_aniso=True)


class MultiComponentSolution(eqx.Module):
    """Coupled multi-component Poisson solution, continuous from centre to tidal zero.

    ``poisson`` holds the solver's dense solution of
    [W, W', nu_j(<xi), kappa_j(<xi), tau_j(<xi), omega_j(<xi)]; every quantity
    below is read from it at any radius to the ODE tolerance. Densities rho_j
    are normalized to their central values; alpha_j are the central density
    fractions; xi = r / r_c.
    """

    poisson: TidalPoissonSolution
    alpha_j: Float[Array, "n_comp"]
    rescale_j: Float[Array, "n_comp"]
    ra_hat_j: Float[Array, "n_comp"]
    g: Float[Array, ""]
    rho0_j: Float[Array, "n_comp"]
    is_aniso: bool = eqx.field(static=True)

    @property
    def n_comp(self) -> int:
        return self.alpha_j.shape[0]

    @property
    def W0(self):
        return self.poisson.W0

    @property
    def xi_t(self):
        """Tidal radius in core radii: the root of W on the continuous solution."""
        return self.poisson.xi_t

    @property
    def mu(self):
        """Total dimensionless mass sum_j alpha_j nu_j = -xi_t^2 W'(xi_t)/9 (Gauss)."""
        return self.poisson.mu

    def _block(self, state, k):
        n = self.n_comp
        return state[..., 2 + k * n : 2 + (k + 1) * n]

    @property
    def nu_j(self):
        """Component masses nu_j = int_0^xi_t rho_j xi^2 dxi."""
        return self._block(self.poisson.state_t, 0)

    @property
    def kappa_j(self):
        """int_0^xi_t rho_j xi^4 dxi; <r^2>_j = r_c^2 kappa_j / nu_j."""
        return self._block(self.poisson.state_t, 1)

    @property
    def tau_j(self):
        """int_0^xi_t rho_j <u^2>_j xi^2 dxi, <u^2>_j in units of s_j^2."""
        return self._block(self.poisson.state_t, 2)

    @property
    def omega_j(self):
        """int_0^xi_t rho_j xi (-xi^2 W') dxi = 9 int rho_j xi mu(<xi) dxi."""
        return self._block(self.poisson.state_t, 3)

    def potential(self, xi):
        """Shared W(xi) >= 0, zero at and beyond the tidal radius."""
        return self.poisson.potential(xi)

    def raw_potential(self, xi):
        """Unclamped W(xi), negative beyond the tidal radius."""
        return self.poisson.raw_potential(xi)

    def component_mass(self, xi):
        """nu_j(<xi), shape xi.shape + (n_comp,); frozen at nu_j beyond xi_t."""
        return self._block(self.poisson.state(xi), 0)

    def component_kinetic(self, xi):
        """tau_j(<xi) = int_0^xi rho_j <u^2>_j xi'^2 dxi', shape xi.shape + (n_comp,).

        With component_mass, the mean square speed of the stars of component j
        between two radii is s_j^2 [tau_j]/[nu_j] (exact to the ODE tolerance).
        """
        return self._block(self.poisson.state(xi), 2)

    def density_components(self, xi):
        """Normalized component densities rho_j(xi), shape xi.shape + (n_comp,)."""
        xi = jnp.asarray(xi, dtype=self.xi_t.dtype)
        W = self.potential(xi)
        flat_xi, flat_W = xi.reshape(-1), W.reshape(-1)
        rho = jax.vmap(
            lambda x, w: _unnormalized_sources(
                w, x, self.rescale_j, self.ra_hat_j, self.g, self.is_aniso
            )[0]
        )(flat_xi, flat_W)
        return (rho / self.rho0_j).reshape(xi.shape + (self.n_comp,))

    def mean_square_speed_components(self, xi):
        """Local <u^2>_j(xi) in units of s_j^2, shape xi.shape + (n_comp,).

        The ratio of the kinetic and density sources of the ODE at the solved
        potential (isotropic: 3 E_gamma(g+5/2, W_j)/E_gamma(g+3/2, W_j)); zero
        beyond the tidal radius, where there are no stars.
        """
        xi = jnp.asarray(xi, dtype=self.xi_t.dtype)
        W = self.potential(xi)
        flat_xi, flat_W = xi.reshape(-1), W.reshape(-1)
        rho, rho_u2 = jax.vmap(
            lambda x, w: _unnormalized_sources(
                w, x, self.rescale_j, self.ra_hat_j, self.g, self.is_aniso
            )
        )(flat_xi, flat_W)
        inside = rho > 0.0
        u2 = jnp.where(inside, rho_u2 / jnp.where(inside, rho, 1.0), 0.0)
        return u2.reshape(xi.shape + (self.n_comp,))

    def realized_fractions(self):
        """Mass fractions alpha_j nu_j / sum_k alpha_k nu_k."""
        M = self.alpha_j * self.nu_j
        return M / jnp.sum(M)

    def virial_ratios(self):
        """Q_j = T_j / |W_j| = w_j^2 tau_j / (2 omega_j), with w_j^2 = 1/rescale_j.

        T_j = (1/2) 4 pi rho_c r_c^3 alpha_j s^2 w_j^2 tau_j and, with the King radius
        9 s^2 = 4 pi G rho_c r_c^2, |W_j| = 4 pi rho_c r_c^3 alpha_j s^2 omega_j.
        """
        return self.tau_j / (2.0 * self.rescale_j * self.omega_j)


def solve_multicomponent_limepy(
    alpha_j: Float[Array, "n_comp"],
    rescale_j: Float[Array, "n_comp"],
    W0: ArrayLike,
    g: ArrayLike,
    ra_hat_j: Float[Array, "n_comp"] | None = None,
    *,
    rtol: float = 1e-10,
    adjoint=None,
) -> MultiComponentSolution:
    """Solve the GENERAL multi-component coupled LIMEPY Poisson equation (Engine A core).

    Given central density fractions alpha_j and a DIRECT per-component
    potential-depth rescaling rescale_j, solve

        (1/xi^2) d/dxi(xi^2 dW/dxi) = -9 sum_j alpha_j rho_j(rescale_j W),

    with the shared King-radius (-9) nondimensionalization, from the regular centre
    until W = 0. The tidal radius is that root, located on the solver's continuous
    solution; its derivatives follow from the implicit-function theorem. A model
    whose potential never reaches zero (anisotropy or g too large for the
    concentration) raises. Each component rides the shared potential at its own
    depth rescale_j W. rescale_j = (s/s_j)^2 is the squared ratio of the reference
    velocity scale s to the component's velocity scale s_j (a smaller s_j, i.e. a
    larger rescale_j, is colder and more concentrated). All rescale_j = 1 reproduces
    the single-component LIMEPY profile.

    Mass segregation is the convenience rescale_j = mu_j^(2 delta) (see
    solve_multimass_limepy); two equal-mass populations of different concentration
    (GC 1G/2G, halo+core) just take different rescale_j directly.

    Optional per-component radial anisotropy: ra_hat_j[j] = r_{a,j}/r_c (None =
    isotropic). The component source is then the anisotropic density at
    p_j = xi/ra_hat_j and rescaled potential rescale_j W, evaluated by its speed and
    angle quadrature (converged to machine precision) at every solver stage.

    alpha_j may be given as any positive relative central densities rho_0j; they
    are normalized to the fractions alpha_j = rho_0j / sum_k rho_0k of Gieles &
    Zocchi (2015) Eq. 28, so sum_j alpha_j = 1 and xi is in King radii (Eq. 5).

    ``rtol`` is the relative tolerance of the adaptive integration (absolute
    1e-4 rtol W0). First derivatives are the solve's error-controlled forward
    sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also allows
    second derivatives (nested forward mode). Keep it static under JIT.
    """
    alpha_j = jnp.asarray(alpha_j, dtype=jnp.result_type(float))
    alpha_j = alpha_j / jnp.sum(alpha_j)  # Eq. 28: alpha_j = rho_0j / rho_0
    rescale = jnp.asarray(rescale_j, dtype=alpha_j.dtype)
    W0 = jnp.asarray(W0, dtype=alpha_j.dtype)
    g = jnp.asarray(g, dtype=alpha_j.dtype)
    is_aniso = ra_hat_j is not None
    n = alpha_j.shape[0]
    ra = (
        jnp.full((n,), jnp.inf, dtype=alpha_j.dtype)
        if ra_hat_j is None
        else jnp.broadcast_to(jnp.asarray(ra_hat_j, dtype=alpha_j.dtype), (n,))
    )
    rho0, rho_u2_0 = _unnormalized_sources(
        W0, jnp.zeros((), alpha_j.dtype), rescale, ra, g, is_aniso
    )
    f0 = jnp.sum(alpha_j)
    x0 = _XI_START
    y0 = jnp.concatenate(
        [
            regular_center_state(W0, x0, f0),
            jnp.full((n,), x0**3 / 3.0),
            jnp.full((n,), x0**5 / 5.0),
            (rho_u2_0 / rho0) * x0**3 / 3.0,
            jnp.full((n,), 3.0 * f0 * x0**5 / 5.0),
        ]
    )
    poisson = solve_to_tidal_radius(
        _aniso_rhs if is_aniso else _iso_rhs,
        y0,
        (alpha_j, rescale, ra, g, rho0, rho_u2_0),
        W0,
        xi_start=x0,
        central_source=f0,
        extra_powers=(3,) * n + (5,) * n + (3,) * n + (5,) * n,
        adjoint=adjoint,
        rtol=rtol,
    )
    return MultiComponentSolution(
        poisson=poisson,
        alpha_j=alpha_j,
        rescale_j=rescale,
        ra_hat_j=ra,
        g=g,
        rho0_j=rho0,
        is_aniso=is_aniso,
    )


def central_mean_mass(alpha_j, m_j) -> Array:
    """Central density-weighted mean mass, Gieles & Zocchi (2015) Eq. 26.

    bar_m = sum_j m_j rho_0j / sum_j rho_0j = sum_j m_j alpha_j / sum_j alpha_j,
    exact for normalized or relative central densities alpha_j.
    """
    alpha_j = jnp.asarray(alpha_j)
    return jnp.sum(jnp.asarray(m_j) * alpha_j) / jnp.sum(alpha_j)


def solve_multimass_limepy(
    alpha_j: Float[Array, "n_comp"],
    m_j: Float[Array, "n_comp"],
    W0: ArrayLike,
    g: ArrayLike,
    delta: ArrayLike,
    ra_hat: ArrayLike | None = None,
    eta: ArrayLike = 0.0,
    *,
    rtol: float = 1e-10,
    adjoint=None,
) -> MultiComponentSolution:
    """Mass-segregation convenience over solve_multicomponent_limepy (Engine A).

    The Gieles & Zocchi (2015) equipartition parametrization: per-component rescaling
    rescale_j = mu_j^(2 delta), mu_j = m_j / bar_m, bar_m = sum_j m_j alpha_j /
    sum_j alpha_j (central density-weighted mean mass, Eq. 26), and per-component anisotropy radius
    hat_r_{a,j} = ra_hat * mu_j^eta (eta=0 = mass-independent, the paper default). At
    delta=0 every rescaling is 1 -- identical to solve_limepy_profile. ra_hat=None is
    the isotropic case. JIT/grad-safe in (alpha_j, m_j, W0, g, delta, ra_hat, eta).
    """
    alpha_j = jnp.asarray(alpha_j)
    m_j = jnp.asarray(m_j)
    mu_j = m_j / central_mean_mass(alpha_j, m_j)
    rescale_j = mu_j ** (2.0 * delta)
    ra_hat_j = None if ra_hat is None else ra_hat * mu_j**eta
    return solve_multicomponent_limepy(
        alpha_j, rescale_j, W0, g, ra_hat_j=ra_hat_j, rtol=rtol, adjoint=adjoint
    )


def _realized_fractions(
    alpha_j, m_j, W0, g, delta, ra_hat=None, eta=0.0, *, rtol=1e-10, adjoint=None
) -> Float[Array, "n_comp"]:
    """Realized mass fractions f_j' = alpha_j nu_j / sum_k alpha_k nu_k; the component
    masses nu_j are ODE states of the coupled solve (exact to its tolerance)."""
    return solve_multimass_limepy(
        alpha_j, m_j, W0, g, delta, ra_hat, eta, rtol=rtol, adjoint=adjoint
    ).realized_fractions()


# ------------------------------------------------------------------------------
# Layer B fixed-point map + residual (shared by the implicit solvers below).
# ------------------------------------------------------------------------------
def _alpha_map(alpha, m_j, f_target, W0, g, delta, ra_hat, eta, rtol):
    """One Gieles & Zocchi sqrt-update: alpha <- normalize(alpha sqrt(f_target/f_real))."""
    f_real = _realized_fractions(alpha, m_j, W0, g, delta, ra_hat, eta, rtol=rtol)
    a = alpha * jnp.sqrt(f_target / f_real)  # f_real > 0 for alpha > 0
    return a / jnp.sum(a)


def _alpha_residual(alpha, m_j, f_target, W0, g, delta, ra_hat, eta, rtol):
    """Fixed-point residual R(alpha, theta) = alpha - sqrt-map(alpha); zero at alpha*.

    The implicit derivative uses this normalized fixed-point residual.
    The normalization constrains the sum of the fitted fractions.
    """
    return alpha - _alpha_map(alpha, m_j, f_target, W0, g, delta, ra_hat, eta, rtol)


def _iterate_alpha(m_j, M_j, W0, g, delta, ra_hat, eta, tol, max_iter, rtol):
    """Solve the normalized fixed point without differentiating iterations."""
    f_target = M_j / jnp.sum(M_j)

    def cond(state):
        _, iteration, residual = state
        return (iteration < max_iter) & (residual > tol)

    def body(state):
        alpha, iteration, _ = state
        updated = _alpha_map(alpha, m_j, f_target, W0, g, delta, ra_hat, eta, rtol)
        realized = _realized_fractions(
            updated, m_j, W0, g, delta, ra_hat, eta, rtol=rtol
        )
        return updated, iteration + 1, jnp.max(jnp.abs(realized - f_target))

    final_alpha, final_iter, _ = jax.lax.while_loop(
        cond, body, (f_target, jnp.array(0), jnp.array(jnp.inf))
    )
    return final_alpha, final_iter


def _implicit_alpha_tangent(residual, alpha, parameters, tangents):
    """Solve R_alpha d_alpha = -R_theta d_theta at the fitted fractions.

    Dense residual Jacobians come from the solve's error-controlled sensitivities.
    Only their linear contraction depends on tangents, so JAX can transpose
    this rule for reverse AD without transposing an adaptive while_loop.
    The least-squares solve fixes the tangent convention at numerical rank loss.
    """
    jacobians = jax.jacrev(residual, argnums=tuple(range(len(parameters) + 1)))(
        alpha, *parameters
    )
    rhs = sum(
        jnp.tensordot(matrix, tangent, axes=jnp.ndim(tangent))
        for matrix, tangent in zip(jacobians[1:], tangents)
    )
    return jnp.linalg.lstsq(jacobians[0], -rhs, rcond=None)[0]


@functools.partial(jax.custom_jvp, nondiff_argnums=(5, 6, 7, 8, 9))
def _solve_alpha_iso(m_j, M_j, W0, g, delta, ra_hat, eta, tol, max_iter, rtol):
    return _iterate_alpha(m_j, M_j, W0, g, delta, ra_hat, eta, tol, max_iter, rtol)


@_solve_alpha_iso.defjvp
def _solve_alpha_iso_jvp(ra_hat, eta, tol, max_iter, rtol, primals, tangents):
    alpha, n_iter = _solve_alpha_iso(*primals, ra_hat, eta, tol, max_iter, rtol)

    def residual(a, mj, Mj, W, gg, d):
        return _alpha_residual(a, mj, Mj / jnp.sum(Mj), W, gg, d, ra_hat, eta, rtol)

    alpha_dot = _implicit_alpha_tangent(residual, alpha, primals, tangents)
    return (alpha, n_iter), (alpha_dot, jnp.zeros((), dtype=jax.dtypes.float0))


@functools.partial(jax.custom_jvp, nondiff_argnums=(7, 8, 9))
def _solve_alpha_aniso(m_j, M_j, W0, g, delta, ra_hat, eta, tol, max_iter, rtol):
    return _iterate_alpha(m_j, M_j, W0, g, delta, ra_hat, eta, tol, max_iter, rtol)


@_solve_alpha_aniso.defjvp
def _solve_alpha_aniso_jvp(tol, max_iter, rtol, primals, tangents):
    alpha, n_iter = _solve_alpha_aniso(*primals, tol, max_iter, rtol)

    def residual(a, mj, Mj, W, gg, d, rah, et):
        return _alpha_residual(a, mj, Mj / jnp.sum(Mj), W, gg, d, rah, et, rtol)

    alpha_dot = _implicit_alpha_tangent(residual, alpha, primals, tangents)
    return (alpha, n_iter), (alpha_dot, jnp.zeros((), dtype=jax.dtypes.float0))


class AlphaSolveDiagnostics(NamedTuple):
    """Diagnostic summary returned by :func:`find_alpha_for_masses`.

    Attributes:
        residual: Maximum absolute fractional mass residual max_j |f_j' - f_j|.
        n_iter: Number of stabilized fixed-point iterations executed.
        converged: Traced boolean indicating ``residual <= tol``.
    """

    residual: Float[Array, ""]
    n_iter: Int[Array, ""]
    converged: Bool[Array, ""]


@overload
def find_alpha_for_masses(
    m_j: Float[Array, "n_comp"],
    M_j: Float[Array, "n_comp"],
    W0: ArrayLike,
    g: ArrayLike,
    delta: ArrayLike,
    n_iter: int = 200,
    ra_hat=None,
    eta: float = 0.0,
    tol: float = 1e-10,
    *,
    rtol: float = 1e-10,
    adjoint=None,
    return_diagnostics: Literal[False] = False,
) -> Tuple[Float[Array, "n_comp"], Float[Array, ""]]: ...


@overload
def find_alpha_for_masses(
    m_j: Float[Array, "n_comp"],
    M_j: Float[Array, "n_comp"],
    W0: ArrayLike,
    g: ArrayLike,
    delta: ArrayLike,
    n_iter: int = 200,
    ra_hat=None,
    eta: float = 0.0,
    tol: float = 1e-10,
    *,
    rtol: float = 1e-10,
    adjoint=None,
    return_diagnostics: Literal[True],
) -> Tuple[Float[Array, "n_comp"], AlphaSolveDiagnostics]: ...


def find_alpha_for_masses(
    m_j: Float[Array, "n_comp"],
    M_j: Float[Array, "n_comp"],
    W0: ArrayLike,
    g: ArrayLike,
    delta: ArrayLike,
    n_iter: int = 200,
    ra_hat=None,
    eta: float = 0.0,
    tol: float = 1e-10,
    *,
    rtol: float = 1e-10,
    adjoint=None,
    return_diagnostics: bool = False,
) -> (
    Tuple[Float[Array, "n_comp"], Float[Array, ""]]
    | Tuple[Float[Array, "n_comp"], AlphaSolveDiagnostics]
):
    """Find the central density fractions alpha_j that reproduce target masses M_j (Layer B).

    Fixed-point iteration on the realized mass fractions, with the stabilized update of
    Gieles & Zocchi (2015, Section 4.1) -- NOT Gunn & Griffin's linear M_j/M_j' (which
    diverges for wide mass functions):

        alpha_j <- alpha_j sqrt(f_j / f_j'),   renormalize sum_j alpha_j = 1,

    f_j = M_j / sum M (target), f_j' = realized fraction. Starts from alpha_j = f_j.
    The realized component masses are ODE states of the coupled solve, so f_j' is
    exact to the Poisson tolerance ``rtol``.

    A custom JVP differentiates the converged residual
    R(alpha, theta) = alpha - sqrt-map(alpha):
    R_alpha d_alpha = -R_theta d_theta. The same least-squares convention
    supports forward AD and, by transposition, reverse AD. Iterations are
    not differentiated. Accuracy requires a converged fit; inspect the
    returned residual. Higher-order derivatives are not qualified.

    Args:
        m_j: component representative masses. M_j: target mass per component.
        W0, g, delta: model parameters. n_iter: forward iteration safety cap (the
            fit contracts the residual by about 0.5 per iteration: Kroupa IMF,
            5-20 bins, W0 = 5-8 took 16-17 iterations to 1e-6 and 29-31 to 1e-10,
            measured 2026-12-10).
        ra_hat, eta: anisotropy radius r_a/r_c and its mass exponent (None: isotropic).
        tol: forward residual tolerance (largest component mass-fraction error);
            default 1e-10, the Poisson tolerance ``rtol``.
        rtol: Poisson integration tolerance, held static under JIT; the iteration,
            implicit residual Jacobian and reported residual use the same value.
        adjoint: ODE AD mode for the returned residual; None uses checkpointed
            reverse AD. The fitted fractions use the implicit JVP in either mode.

    Returns:
        (alpha_j, residual): converged central density fractions (sum to 1, positive)
        and the final fractional residual max_j |f_j' - f_j| (reported, never branched on).
    """
    m_j = jnp.asarray(m_j)
    M_j = jnp.asarray(M_j)
    W0 = jnp.asarray(W0)
    g = jnp.asarray(g)
    delta = jnp.asarray(delta)
    if ra_hat is None:
        # iso: eta passed bare -- it is nondiff here; jnp.asarray(eta) would become a
        # tracer under jit in a nondiff_argnums slot and crash jit(grad).
        alpha, n_steps = _solve_alpha_iso(
            m_j, M_j, W0, g, delta, None, eta, tol, n_iter, rtol
        )
    else:
        alpha, n_steps = _solve_alpha_aniso(
            m_j,
            M_j,
            W0,
            g,
            delta,
            jnp.asarray(ra_hat),
            jnp.asarray(eta),
            tol,
            n_iter,
            rtol,
        )
    f_real = _realized_fractions(
        alpha, m_j, W0, g, delta, ra_hat, eta, rtol=rtol, adjoint=adjoint
    )
    residual = jnp.max(jnp.abs(f_real - M_j / jnp.sum(M_j)))
    if return_diagnostics:
        return alpha, AlphaSolveDiagnostics(
            residual=residual,
            n_iter=jnp.asarray(n_steps),
            converged=residual <= tol,
        )
    return alpha, residual


# ==============================================================================
# Layer C helpers (IMF binning + sampling resolutions), used by
# progenax.cluster.multicomponent.MultiComponentCluster
# ==============================================================================

_N_SPEED = 256  # per-particle speed inverse-CDF resolution


def _isotropic_dirs(key: PRNGKeyArray, n: int) -> Float[Array, "n 3"]:
    """n random unit vectors (isotropic)."""
    v = jax.random.normal(key, (n, 3))
    return v / jnp.linalg.norm(v, axis=1, keepdims=True)  # |v| > 0 almost surely


def _bin_imf(imf, n_comp: int, m_range):
    """Bin an IMF into n_comp log-spaced mass components -> (m_j, M_j).

    Per bin: number N_j = int xi dm and mass M_j = int m xi dm, by Gauss-Legendre in
    ln m on panels split at the IMF's slope breaks (``ln_mass_expectation``, exact to
    rounding: 1e-15 against adaptive quadrature for Kroupa); representative mass
    m_j = M_j / N_j (number-weighted mean). The former 64-node trapezoid per bin was
    off by up to 4e-4 in m_j and 2e-4 in M_j (Kroupa, 4 bins on 0.1-20 Msun).
    """
    edges = np.geomspace(m_range[0], m_range[1], n_comp + 1)
    breaks = tuple(getattr(imf, "mass_breaks", ())) + tuple(
        getattr(imf, "breakpoints", ())
    )

    def pdf(m):
        return jnp.exp(imf.logpdf(m))

    N_j = jnp.stack(
        [
            ln_mass_expectation(pdf, jnp.ones_like, e0, e1, breaks)
            for e0, e1 in zip(edges[:-1], edges[1:])
        ]
    )
    M_j = jnp.stack(
        [
            ln_mass_expectation(pdf, lambda m: m, e0, e1, breaks)
            for e0, e1 in zip(edges[:-1], edges[1:])
        ]
    )
    return M_j / N_j, M_j


def _bin_binary_population(primary_imf, companions, n_comp: int, m_range):
    """Bin a binary population into single and binary-system components.

    Primary masses are binned on n_comp log-spaced edges. Each primary bin gives
    two components of the multimass model: single stars (no stellar companion,
    probability 1 - f(m1)) and binary systems, which move as one point mass
    m1 (1 + q). Per bin, with xi the primary IMF density, f(m1) the companion
    model's ``companion_probability`` and <q>(m1) its ``mean_mass_ratio``:

        singles:  N = int (1 - f) xi dm1,   M = int (1 - f) m1 xi dm1
        binaries: N = int f xi dm1,         M = int f m1 (1 + <q>) xi dm1

    by Gauss-Legendre in ln m1 on panels split at the IMF breaks and every kink of
    the companion law. Representative mass m_j = M_j / N_j.

    Returns (m_j, M_j, is_binary_j, edges): 2 n_comp components, singles in bins
    0..n_comp-1 then binaries in the same bins; edges are the primary-mass edges.
    Raises if any component carries no systems (its representative mass is 0/0).
    """
    from progenax.imf.binary.stellar_companions import COMPANION_LAW_MASS_BREAKS

    imf = primary_imf
    edges = np.geomspace(m_range[0], m_range[1], n_comp + 1)
    breaks = (
        tuple(getattr(imf, "mass_breaks", ()))
        + tuple(getattr(imf, "breakpoints", ()))
        + COMPANION_LAW_MASS_BREAKS
    )

    def pdf(m):
        return jnp.exp(imf.logpdf(m))

    def f(m):
        return companions.companion_probability(m.ravel()).reshape(m.shape)

    def mean_q(m):
        return companions.mean_mass_ratio(m.ravel()).reshape(m.shape)

    integrands = (
        lambda m: 1.0 - f(m),
        lambda m: (1.0 - f(m)) * m,
        f,
        lambda m: f(m) * m * (1.0 + mean_q(m)),
    )
    N_s, M_s, N_b, M_b = (
        jnp.stack(
            [
                # 64 panels per bin: the Moe & Di Stefano companion law moves the
                # Kroupa system-mass budget by 1.1e-14 relative from 16 to 64
                # panels and 1.6e-16 from 64 to 256 (measured 2026-12-14).
                ln_mass_expectation(pdf, g, e0, e1, breaks, n_panels=64)
                for e0, e1 in zip(edges[:-1], edges[1:])
            ]
        )
        for g in integrands
    )
    N_j = jnp.concatenate([N_s, N_b])
    M_j = jnp.concatenate([M_s, M_b])
    N_j = eqx.error_if(
        N_j,
        ~(N_j > 0.0),
        "A single or binary component holds no systems in its primary-mass bin "
        "(binary fraction 0 or 1 there); choose a mass range or binning where "
        "both populations are present.",
        on_error="raise",
    )
    is_binary = np.concatenate([np.zeros(n_comp, bool), np.ones(n_comp, bool)])
    return M_j / N_j, M_j, is_binary, edges


__all__ = [
    "AlphaSolveDiagnostics",
    "MultiComponentSolution",
    "solve_multicomponent_limepy",
    "solve_multimass_limepy",
    "find_alpha_for_masses",
]
