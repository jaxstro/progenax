# progenax/src/progenax/profiles/limepy.py
"""
General-g LIMEPY lowered-isothermal density (Gieles & Zocchi 2015).

This module generalizes the King (1966) lowered-Maxwellian to the continuous
truncation-parameter family of Gieles & Zocchi (2015, MNRAS 454, 576; "LIMEPY"),
of which Woolley (g=0), King (g=1), and Wilson (g=2) are integer members. The
single dimensionless density needed for the self-consistent Poisson solve is

    I_rho(W) = E_gamma(g + 3/2, W),

where E_gamma is the "lowered exponential" of their Eq. 2,

    E_gamma(a, x) = e^x P(a, x),   P(a, x) = gamma(a, x) / Gamma(a),

for a > 0, with E_gamma(0, x) = exp(x) on positive x. P is the regularized
lower incomplete gamma function. The implementation supplies a custom JVP
using a Poisson-mixture representation for the shape derivative; native JAX
gammainc alone does not provide the required derivative in both arguments.
The truncation index g therefore uses that explicit derivative rule.

Index note (verified against the held PDF, MNRAS 454, 576, p. 578): the density
uses g + 3/2, given DIRECTLY by the main-text Eq. 8,

    I_rho = (2/sqrt pi) int_0^W dk k^{1/2} E_gamma(g, W - k) = E_gamma(g + 3/2, W),

which follows from the E_gamma convolution identity (Eq. D11); an alternative
fractional-calculus derivation is in Appendix B. (There is NO "g + 1/2" misprint
in the main text -- Eqs. 8 and 11 both print g + 3/2 in the held PDF; an earlier
provenance note claiming a main-text typo was mistaken.) The 2018 erratum's
Eqs. 20/21 carry the same E_gamma(g + 3/2, W0) normalization. Two cross-checks:
  1. E_gamma(5/2, W) expands exactly to the King volume density
     e^W erf(sqrt W) - (2/sqrt pi) sqrt(W) (1 + 2W/3)  -> g=1 corner.
  2. The erratum (Eqs. 20/21) normalization denominator is E_gamma(g + 3/2, W0).

References:
    Gieles, M. & Zocchi, A. (2015), MNRAS, 454, 576 (Eqs. 1-9, App. B, D).
    Gieles & Zocchi (2018), MNRAS, 474, 3997 (erratum: Eqs. 20, 21, 41).
    King, I. R. (1966), AJ, 71, 64 (the g=1 corner).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import tanh_sinh_nodes
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from progenax.profiles._spherical_poisson import (
    TidalPoissonSolution,
    poisson_second_derivative,
    regular_center_state,
    solve_to_tidal_radius,
)
from progenax.profiles.michie import _DAWSON_RATIO_SERIES

# Switch point and term counts of the series (y < a + 6) and continued fraction
# (y >= a + 6). Against a 30-digit 1F1 evaluation for a in [0, 6] (the DF uses
# a = g, the density g + 3/2 and its second moment g + 5/2, with g < 3.5) and y in
# [1e-12, 100], the cheapest budget reaching 5e-15 is 42 + 10 terms at this
# switch (82 at y = a + 1, 56 at a + 3 or a + 10); the counts below carry a
# margin of 4 terms each (2026-12-10). The continued fraction converges faster
# as y grows, so no bound on y is needed.
_LOWEXP_SWITCH = 6.0
_LOWEXP_SERIES_TERMS = 46
_LOWEXP_CF_TERMS = 14


def _lowered_exponential_parts(a, W):
    """Shared pieces of E_gamma(a, W): the series below W = a + 6 and the
    continued fraction above (see ``lowered_exponential``)."""
    a = jnp.asarray(a)
    W = jnp.asarray(W)
    lo = W < a + _LOWEXP_SWITCH
    ys = jnp.where(lo & (W > 0.0), W, 0.0)
    yc = jnp.where(lo, a + _LOWEXP_SWITCH, W)
    inv_gamma = jnp.exp(-jax.scipy.special.gammaln(a + 1.0))
    # Series M_a(y) = sum_n y^n/(a+1)_n (positive terms).
    term = jnp.ones_like(ys)
    total = jnp.ones_like(ys)
    for n in range(_LOWEXP_SERIES_TERMS):
        term = term * ys / (a + n + 1.0)
        total = total + term
    # Continued fraction for h = e^y Gamma(a, y)/y^a (modified Lentz, Numerical
    # Recipes 6.2.7); its first Lentz step is taken exactly (c_1 = b_1).
    b = yc + 1.0 - a
    d = 1.0 / b
    h = d
    b = b + 2.0
    d = 1.0 / (-(1.0 - a) * d + b)
    c = b
    h = h * d * c
    for i in range(1, _LOWEXP_CF_TERMS):
        an = -(i + 1.0) * (i + 1.0 - a)
        b = b + 2.0
        d = 1.0 / (an * d + b)
        c = b + an / c
        h = h * d * c
    return lo, ys, yc, total * inv_gamma, inv_gamma * h


@jax.custom_jvp
def lowered_exponential(
    a: Float[Array, ""], W: Float[Array, "..."]
) -> Float[Array, "..."]:
    """The lowered exponential E_gamma(a, W) of Gieles & Zocchi (2015) Eq. 2:

        E_gamma(a, W) = e^W              for a = 0   (the Woolley branch),
                      = e^W P(a, W)      for a > 0,

    with P(a, W) the regularized lower incomplete gamma function; 0 for W <= 0
    (no stars above the escape energy).

    Evaluated as W^a M_a(W)/Gamma(a+1), M_a(W) = sum_n W^n/(a+1)_n (positive
    terms), for W < a + 6, and as e^W - a W^a h/Gamma(a+1) with
    h = e^W Gamma(a, W)/W^a from the Legendre continued fraction for W >= a + 6;
    fixed term counts, unrolled so XLA fuses them into one elementwise kernel
    (16 ns per value on CPU, 2026-12-10, against about 0.8 us for
    ``jax.scipy.special.gammainc``).
    4.2e-15 against 30 digits for a in [0, 6], W in [1e-12, 100]. Both forms
    are analytic in a at a = 0, so autodiff of the series gives the a-derivative
    there (-e^W E1(W)).

    Derivative (custom JVP): dE/dW = E_gamma(a, W) + W^(a-1)/Gamma(a) in closed
    form (e^W times the incomplete-gamma integrand; e^W at a = 0), and dE/da by
    forward-mode through the series, computed only when a carries a tangent.
    Reverse mode then keeps two partial values per evaluation, not the 60
    unrolled terms: the anisotropic speed draw's reverse memory falls from about
    0.7 MB per star (2026-12-11).
    """
    return _lowered_exponential_value(a, W)


def _lowered_exponential_value(a, W):
    W = jnp.asarray(W)
    lo, ys, yc, series_ratio, h_scaled = _lowered_exponential_parts(a, W)
    base = jnp.where(ys > 0.0, ys, 1.0)
    series = base**a * series_ratio
    upper = jnp.exp(yc) - a * jnp.exp(a * jnp.log(yc)) * h_scaled
    return jnp.where(W > 0.0, jnp.where(lo, series, upper), 0.0)


def _lowered_exponential_jvp(primals, tangents):
    a, W = primals
    a_dot, W_dot = tangents
    a = jnp.asarray(a)
    W = jnp.asarray(W)
    E = lowered_exponential(a, W)
    pos = W > 0.0
    Ws = jnp.where(pos, W, 1.0)
    # W^(a-1)/Gamma(a) = a W^(a-1)/Gamma(a+1), which is 0 at a = 0 (E = e^W).
    edge = a * jnp.exp((a - 1.0) * jnp.log(Ws) - jax.scipy.special.gammaln(a + 1.0))
    tangent = jnp.zeros_like(E)
    if not isinstance(W_dot, SymbolicZero):
        tangent = tangent + jnp.where(pos, E + edge, 0.0) * W_dot
    if not isinstance(a_dot, SymbolicZero):
        dE_da = jax.jvp(
            lambda aa: _lowered_exponential_value(aa, W), (a,), (jnp.ones_like(a),)
        )[1]
        tangent = tangent + dE_da * a_dot
    return E, tangent


lowered_exponential.defjvp(_lowered_exponential_jvp, symbolic_zeros=True)


def lowered_exponential_ratio(
    a: Float[Array, ""], W: Float[Array, "..."]
) -> Float[Array, "..."]:
    """E_gamma(a, W)/W^a for W >= 0, finite at W = 0 (= 1/Gamma(a+1)).

    W^a carries all of the small-W behaviour, so this never underflows near the
    escape energy. Same series / continued fraction as ``lowered_exponential``;
    above W = a + 6 the factor e^(W - a ln W) adds |W - a ln W| ulp of rounding.
    """
    lo, _, yc, series_ratio, h_scaled = _lowered_exponential_parts(a, W)
    return jnp.where(lo, series_ratio, jnp.exp(yc - a * jnp.log(yc)) - a * h_scaled)


def limepy_density_hat(
    W: Float[Array, "..."], g: Float[Array, ""]
) -> Float[Array, "..."]:
    """Unnormalized isotropic LIMEPY density I_rho(W) = E_gamma(g + 3/2, W).

    This is the dimensionless Poisson source (before normalization to the central
    value). At g=1 it equals the King volume density
    `king_lowered_maxwellian_density(W)` to float64 precision.

    Args:
        W: Dimensionless potential (scalar or array). W <= 0 returns 0.
        g: Truncation parameter (g=0 Woolley, g=1 King, g=2 Wilson; continuous).
           Finite extent also depends on W0 and anisotropy. The necessary
           condition g < 3.5 is not sufficient (Gieles & Zocchi 2015, Sec. 3.1.3).

    Returns:
        I_rho(W), the unnormalized LIMEPY volume density. Differentiable in (W, g).
    """
    return lowered_exponential(g + 1.5, W)


# ==============================================================================
# Anisotropic (Michie exponential angular-momentum) density — stable 1-D speed quadrature
# ==============================================================================

# Speed rule on t = u/sqrt(2W) in (0, 1): tanh-sinh level 5 (203 nodes). The
# integrand carries E_gamma(g, W(1-t^2)) ~ (1-t)^g at the escape speed, an
# algebraic endpoint singularity for non-integer g, on which Gauss-Legendre
# converges only algebraically (the former 128-node rule: 4e-6 at g = 0.1,
# 3.5e-7 at g = 0.5) and tanh-sinh double-exponentially. Against a 30-digit
# integral for g in [0, 3.4], W in [1e-4, 14], p in [0.3, 20]: <= 4e-15
# (level 4: 7e-9). 1 - t is carried separately so W(1-t)(1+t) does not cancel.
_SPEED_X, _SPEED_W = (jnp.asarray(a) for a in tanh_sinh_nodes(5))
_SPEED_T = (_SPEED_X + 1.0) / 2.0
_SPEED_ONE_MINUS_T = (1.0 - _SPEED_X) / 2.0
_SPEED_WEIGHTS = _SPEED_W / 2.0


@jax.custom_jvp
def _angle_integral_T(beta: Float[Array, "..."]) -> Float[Array, "..."]:
    """Angular integral T(beta) = integral exp[-beta(1-c^2)] dc over [-1, 1].

    Here c is the velocity-direction cosine and beta = p^2 u^2 / 2 >= 0,
    with p = r/r_a and dimensionless speed u. In closed form
    T = 2 e^(-beta) int_0^1 e^(beta c^2) dc = 2 F(sqrt beta) / sqrt beta, F Dawson's
    function; below beta = 1 the Maclaurin series in beta (value and derivative
    exact at the isotropic limit, T(0) = 2, T'(0) = -4/3). Against a 40-digit
    quadrature: 4e-16 for beta in [0, 3e6]. Replaces a 64-node Gauss-Legendre rule
    (2026-12-10).
    """
    return _angle_integral_T_value(beta)


def _angle_integral_T_value(beta):
    beta = jnp.asarray(beta)
    small = beta < 1.0
    series = jnp.polyval(_DAWSON_RATIO_SERIES, jnp.where(small, beta, 0.0))
    root = jnp.sqrt(jnp.where(small, 1.0, beta))
    return 2.0 * jnp.where(small, series, jax.scipy.special.dawsn(root) / root)


@_angle_integral_T.defjvp
def _angle_integral_T_jvp(primals, tangents):
    """dT/dbeta by forward mode, evaluated as a primal: reverse mode keeps one
    value per node instead of the Dawson rational approximations' intermediates
    (about 80 kB per star on the 203-node speed rule, 2026-12-11)."""
    (beta,), (beta_dot,) = primals, tangents
    T, dT = jax.jvp(_angle_integral_T_value, (beta,), (jnp.ones_like(beta),))
    return T, dT * beta_dot


def _aniso_density_scalar(
    W: Float[Array, ""], p: Float[Array, ""], g: Float[Array, ""]
) -> Float[Array, ""]:
    """Scalar anisotropic density rho_hat(W, p, g), p = r / r_a (unnormalized).

    The velocity-space integral of the LIMEPY DF with the Michie exponential angular-momentum anisotropy,
    reduced to a 1-D speed quadrature by closing the angle integral into T(beta):

        rho_hat(W, p, g) = int_0^{sqrt(2W)} u^2 E_gamma(g, W - u^2/2) T(p^2 u^2/2) du.

    At p=0, T=2 and this is sqrt(2 pi) times the isotropic limepy_density_hat (the
    same proportionality michie_density uses); at g=1 it equals michie_density(W, p).
    The speed rule is tanh-sinh (``_SPEED_T``), exact to 4e-15 including the
    (1 - t)^g escape-speed singularity. Returns 0 for W <= 0.
    """
    W_pos = jnp.where(W > 0.0, W, 1.0)
    u = jnp.sqrt(2.0 * W_pos) * _SPEED_T
    E = lowered_exponential(g, W_pos * _SPEED_ONE_MINUS_T * (1.0 + _SPEED_T))
    integrand = u**2 * E * _angle_integral_T(p**2 * u**2 / 2.0)
    rho = jnp.sqrt(2.0 * W_pos) * jnp.sum(_SPEED_WEIGHTS * integrand)
    return jnp.where(W > 0.0, rho, 0.0)


def limepy_density_aniso_hat(
    W: Float[Array, "..."], p: Float[Array, ""], g: Float[Array, ""]
) -> Float[Array, "..."]:
    """Anisotropic (Michie exponential angular-momentum) LIMEPY density rho_hat(W, p, g), p = r/r_a (scalar).

    Broadcasts over W (scalar p, g). Unnormalized (consistent constant across W, p);
    normalize by the central value rho_hat(W0, 0, g) as in the Poisson solve. At p=0
    it reduces to the isotropic limepy density (after normalization); at g=1 it equals
    `michie_density`. Differentiable in (W, p, g): p carries the anisotropy radius
    gradient, g the truncation-index gradient.
    """
    W_arr = jnp.asarray(W)
    flat = jnp.atleast_1d(W_arr).reshape(-1)
    out = jax.vmap(lambda w: _aniso_density_scalar(w, p, g))(flat)
    return out.reshape(W_arr.shape) if W_arr.ndim > 0 else out[0]


# Paired (W, p) -> rho vmap, for evaluating the anisotropic density on a grid where
# both the potential psi(xi) and the radius p = xi/ra_hat vary together.
_aniso_density_vec = jax.vmap(_aniso_density_scalar, in_axes=(0, 0, None))


# ==============================================================================
# Self-consistent Poisson solve (general-g; generalizes solve_king_profile)
# ==============================================================================


def _poisson_d2(xi, dpsi_dxi, rho_tilde):
    """King-radius Poisson curvature with its regular spherical center limit."""
    return poisson_second_derivative(xi, dpsi_dxi, rho_tilde)


def _limepy_poisson_rhs_iso(xi, y, args):
    """Isotropic LIMEPY Poisson RHS (fast path). args = (W0, g). At g=1 == King."""
    W0, g = args
    psi, dpsi_dxi = y[0], y[1]
    rho0 = limepy_density_hat(W0, g)
    rho_tilde = jnp.where(rho0 > 1e-300, limepy_density_hat(psi, g) / rho0, 0.0)
    return jnp.array([dpsi_dxi, _poisson_d2(xi, dpsi_dxi, rho_tilde)])


def _limepy_poisson_rhs_aniso(xi, y, args):
    """Anisotropic (Michie exponential angular-momentum) LIMEPY Poisson RHS. args = (W0, g, ra_hat). The source
    depends on xi explicitly through p = xi/ra_hat (as in solve_michie). At g=1 ==
    Michie-King. Central normalization uses the isotropic (p=0) central density."""
    W0, g, ra_hat = args
    psi, dpsi_dxi = y[0], y[1]
    p = xi / ra_hat
    rho0 = _aniso_density_scalar(W0, 0.0, g)
    rho_tilde = jnp.where(rho0 > 1e-300, _aniso_density_scalar(psi, p, g) / rho0, 0.0)
    return jnp.array([dpsi_dxi, _poisson_d2(xi, dpsi_dxi, rho_tilde)])


def solve_limepy_profile(
    W0: ArrayLike,
    g: ArrayLike,
    ra_hat: ArrayLike | None = None,
    *,
    adjoint=None,
) -> TidalPoissonSolution:
    """Solve the general-g (optionally anisotropic) LIMEPY Poisson equation to r_t.

    Integrates W(xi) from xi = 1e-6 on the regular central series with Tsit5 (rtol
    1e-10, absolute tolerance 1e-14 W0) and stops where W = 0: the truncation radius,
    located on the solver's continuous solution. Generalizes `solve_king_profile`
    with the continuous truncation parameter g (g=0 Woolley, g=1 King, g=2 Wilson)
    and an optional Michie exponential angular-momentum anisotropy radius. At g=1
    the isotropic model is King and the anisotropic one Michie-King. There is no
    output grid or integration domain to choose; W0, g and ra_hat may be traced.

    Args:
        W0: Dimensionless central potential.
        g: Truncation parameter. Finite extent requires g < 3.5 and also depends
            on W0 and anisotropy (Gieles & Zocchi 2015, Sec. 3.1.3).
        ra_hat: Anisotropy radius in core-radius units, r_a/r_c; None (default) is
            isotropic and uses the isotropic density.

    Returns:
        The continuous Poisson solution: W(xi), W'(xi), the enclosed mass
        mu(<xi) = -xi^2 W'/9, the truncation radius ``xi_t`` and ``mu``.

    Raises:
        ValueError, eagerly and under JIT, when W does not reach zero: the model has
        no finite truncation radius.

    Measured: W0 = 3-9, g = 0-2.5 (isotropic and r_a/r_c = 10-20) in 146-388
    adaptive steps (W0 = 9, g = 2: xi_t = 2132).

    First derivatives (forward or reverse mode) are the solve's error-controlled
    forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
    allows second derivatives (nested forward mode), which raise with the default
    adjoint=None. Keep this choice static under JIT; it does not change the physical
    equations or tolerances.
    """
    isotropic = ra_hat is None  # static (Python) -> picks the RHS at trace time
    xi_start = 1e-6
    return solve_to_tidal_radius(
        _limepy_poisson_rhs_iso if isotropic else _limepy_poisson_rhs_aniso,
        regular_center_state(W0, xi_start),
        (W0, g) if isotropic else (W0, g, ra_hat),
        W0,
        xi_start=xi_start,
        adjoint=adjoint,
    )


# ==============================================================================
# LIMEPYProfile (SpatialProfile implementation; generalizes KingProfile)
# ==============================================================================


def integer_order(g) -> int | None:
    """``g`` as a Python integer if it is a concrete number equal to 0, 1 or 2
    (Woolley, King, Wilson), else ``None``: a non-integer ``g``, or a traced one
    (a ``g`` that is an argument of a ``jit``-compiled function or is being
    differentiated, whose value is not known when the model is built).

    Model classes call this once, on the value their constructor was given, and
    keep the result as a static field: a Python number stays a Python number
    inside ``jit``, where the array made from it is traced. The static order
    selects closed forms that exist for integer ``g`` only
    (``progenax.kinematics.projection``)."""
    if isinstance(g, jax.core.Tracer):
        return None
    value = float(np.asarray(g))
    return int(value) if value in (0.0, 1.0, 2.0) else None


class LIMEPYProfile(eqx.Module):
    """General-g LIMEPY (lowered-isothermal) spherical density profile.

    Implements the SpatialProfile protocol. Generalizes `KingProfile` with a
    continuous truncation parameter g (g=0 Woolley, g=1 King, g=2 Wilson) and an
    optional Michie exponential angular-momentum radial anisotropy radius r_a. Corners: g=1
    isotropic == KingProfile; g=1 anisotropic == MichieProfile.

    The mass CDF is exact from the Poisson solution (Gauss's theorem); radii are drawn
    by its certified inverse.

    Attributes:
        W0: Dimensionless central potential.
        g: Truncation parameter; g < 3.5 is necessary but not sufficient for finite extent.
        r_c: Core (King) radius [length units].
        r_a: Anisotropy radius [length units]; inf for the isotropic model.
        r_t: Truncation radius r_c xi_t [length units], where W(r) -> 0.
        solution: the Poisson solution, continuous in xi = r/r_c (W, W', enclosed
            mass; ``solve_limepy_profile``).
        is_aniso: static flag selecting the anisotropic density path.
        order: static; ``g`` as a Python integer (0, 1, 2) when the constructor
            was given a concrete integer value, else ``None`` (:func:`integer_order`).
    """

    W0: Float[Array, ""]
    g: Float[Array, ""]
    r_c: Float[Array, ""]
    r_a: Float[Array, ""]
    r_t: Float[Array, ""]
    solution: TidalPoissonSolution
    is_aniso: bool = eqx.field(static=True)
    order: int | None = eqx.field(static=True)

    def __init__(self, W0, g, r_c, solution: TidalPoissonSolution, r_a=None):
        """LIMEPY profile of core radius ``r_c`` on the Poisson ``solution`` for
        (W0, g, r_a/r_c); r_a=None is isotropic. Prefer :meth:`from_W0_rc`."""
        self.is_aniso = r_a is not None
        self.order = integer_order(g)
        self.W0 = jnp.asarray(W0, dtype=jnp.float64)
        self.g = jnp.asarray(g, dtype=jnp.float64)
        self.r_c = jnp.asarray(r_c, dtype=jnp.float64)
        self.r_a = jnp.asarray(jnp.inf if r_a is None else r_a, dtype=jnp.float64)
        self.solution = solution
        self.r_t = self.r_c * solution.xi_t

    @classmethod
    def from_W0_rc(
        cls,
        W0: float,
        g: float,
        r_c: float,
        r_a: float | None = None,
        *,
        adjoint=None,
    ) -> "LIMEPYProfile":
        """Self-consistent constructor: r_t = r_c xi_t, xi_t the zero of W(xi).

        r_a=None (default) is the isotropic model; a finite r_a adds Michie
        exponential angular-momentum radial anisotropy. JIT/grad-safe in
        (W0, g, r_c, r_a); r_t carries its derivatives by the implicit-function
        theorem. Raises ValueError, eagerly and under JIT, when the model has no
        finite truncation radius.

        First derivatives (forward or reverse mode) are the solve's error-controlled
        forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the physical
        equations or tolerances.
        """
        ra_hat = None if r_a is None else r_a / r_c
        solution = solve_limepy_profile(W0, g, ra_hat, adjoint=adjoint)
        return cls(W0, g, r_c, solution, r_a=r_a)

    def sample_positions(
        self, masses: Float[Array, "N"], key: PRNGKeyArray
    ) -> Float[Array, "N 3"]:
        """Positions: radii by the certified inverse of the exact mass CDF, directions
        uniform on the sphere. Only the length of ``masses`` is used."""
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
        """Normalized radial density rho(r)/rho_0 (general-g; anisotropic if r_a set)."""
        r_arr = jnp.asarray(r, dtype=jnp.float64)
        psi_vals = self.potential(r_arr / self.r_c)
        if self.is_aniso:
            rho0 = _aniso_density_scalar(self.W0, jnp.asarray(0.0), self.g)
            flat_psi = jnp.atleast_1d(psi_vals).reshape(-1)
            flat_p = jnp.atleast_1d(r_arr / self.r_a).reshape(-1)
            rho = (_aniso_density_vec(flat_psi, flat_p, self.g) / rho0).reshape(
                r_arr.shape
            )
        else:
            rho0 = limepy_density_hat(self.W0, self.g)
            rho = jnp.where(
                rho0 > 1e-300, limepy_density_hat(psi_vals, self.g) / rho0, 0.0
            )
        return jnp.where(r_arr <= self.r_t, rho, 0.0)

    def potential(self, xi: Float[Array, "..."]) -> Float[Array, "..."]:
        """Dimensionless potential W(xi) >= 0, xi = r/r_c, from the ODE's continuous
        solution; 0 at and beyond the truncation radius."""
        return self.solution.potential(xi)

    def mu(self) -> Float[Array, ""]:
        """Dimensionless mass int_0^xi_t rho_tilde xi^2 dxi = -xi_t^2 W'(xi_t)/9."""
        return self.solution.mu

    def characteristic_radius(self) -> Float[Array, ""]:
        """Truncation radius r_t (the model's outer scale)."""
        return self.r_t


__all__ = [
    "lowered_exponential",
    "limepy_density_hat",
    "limepy_density_aniso_hat",
    "solve_limepy_profile",
    "LIMEPYProfile",
]
