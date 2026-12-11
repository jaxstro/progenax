# progenax/src/progenax/kinematics/_speed_kernels.py
"""Shared per-star speed-sampling kernels (single physics home).

`_sample_costheta_given_u` (exact inverse of its closed-form CDF) has three consumers
-- `kinematics/limepy_df.py`, `kinematics/michie_df.py`, and the jitted
cluster sampler `cluster/sampling.py` -- so it lives here exactly once
(2026-06-10 review consolidation). It is physics (the Michie/LIMEPY
angular conditional), not a numerics primitive, hence a kinematics module
rather than `progenax.numerics`.

The lowered-isothermal speed draws (`sample_isotropic_unit_speed`,
`sample_anisotropic_unit_speed`) are shared the same way by the King, Michie and
LIMEPY DFs and the multimass cluster sampler (they replaced the cached speed-CDF
tables, 2026-12-10).
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import tanh_sinh_nodes
from jaxtyping import Array, Float, PRNGKeyArray

from progenax.profiles.limepy import (
    _angle_integral_T,
    lowered_exponential,
    lowered_exponential_ratio,
)
from progenax.profiles.michie import _DAWSON_RATIO_SERIES


def _dawson_ratio_sq(y):
    """R(y) = F(sqrt y)/sqrt y for y >= 0 (F = Dawson's function), even in sqrt y.

    Maclaurin series in y below y = 1 (exact value and derivative at y = 0, where
    the quotient is 0/0), the quotient above. 4e-16 against 40 digits (limepy.T).
    """
    small = y < 1.0
    series = jnp.polyval(_DAWSON_RATIO_SERIES, jnp.where(small, y, 0.0))
    root = jnp.sqrt(jnp.where(small, 1.0, y))
    return jnp.where(small, series, jax.scipy.special.dawsn(root) / root)


def _costheta_cdf(c, beta):
    """CDF of c = cos(theta) on [-1, 1] for the weight exp(-beta (1 - c^2)).

    int_0^c exp(-beta (1 - t^2)) dt = c exp(-beta (1 - c^2)) R(beta c^2), and the
    half-range normaliser is R(beta), so F(c) = [1 + c exp(-beta(1-c^2))
    R(beta c^2)/R(beta)] / 2: exactly 0 at c = -1 and 1 at c = 1, uniform at beta = 0.
    """
    return 0.5 * (
        1.0
        + c
        * jnp.exp(-beta * (1.0 - c * c))
        * _dawson_ratio_sq(beta * c * c)
        / _dawson_ratio_sq(beta)
    )


def _costheta_pdf(c, beta):
    return 0.5 * jnp.exp(-beta * (1.0 - c * c)) / _dawson_ratio_sq(beta)


def _sample_costheta_given_u_uniform(
    u_ang: Float[Array, ""], u: Float[Array, ""], s: Float[Array, ""]
) -> Float[Array, ""]:
    """Anisotropic angular conditional c = cos(theta) | u at the uniform ``u_ang``.

    Weight exp(-(s^2 u^2/2)(1 - c^2)) (s = r/r_a, u the unit speed), whose CDF is
    closed form in Dawson's function (``_costheta_cdf``); the certified root inverts
    it to a few ulp with the implicit derivative in u and s. Replaces the former
    128-point cos(theta) table (2026-12-10).
    """
    beta = s**2 * u**2 / 2.0
    return certified_ppf(
        _costheta_cdf, beta, u_ang, -1.0, 1.0, pdf=_costheta_pdf, x0=2.0 * u_ang - 1.0
    )


def _sample_costheta_given_u(
    key: PRNGKeyArray, u: Float[Array, ""], s: Float[Array, ""]
) -> Float[Array, ""]:
    """Anisotropic angular conditional: sample c = cos(theta) | u with weight
    exp(-(s^2 u^2/2)(1 - c^2)) (s = r/r_a, the per-star anisotropy parameter)
    by exact inversion of its closed-form CDF."""
    return _sample_costheta_given_u_uniform(jax.random.uniform(key), u, s)


# ==============================================================================
# Speed draws of the lowered-isothermal (King / Michie / LIMEPY) DFs
# ==============================================================================
#
# In x = v / v_esc on [0, 1] the speed density at dimensionless potential W is
#     isotropic:   x^2 E_gamma(g, W (1 - x^2))
#     anisotropic: x^2 E_gamma(g, W (1 - x^2)) T(p^2 W x^2),  p = r / r_a,
# and the drawn unit speed is u = x sqrt(2 W) (units of the velocity scale s).

_EPS_HALF = 0.5 * float(np.finfo(np.float64).eps)  # unit roundoff 2^-53
# The speed CDFs below are accurate to a few ulp (measured <= 1e-14 relative
# against 40 digits): stop the root solve once |F(x) - u| <= 16 eps u, where the
# quantile is as determined as the CDF can make it (certified_ppf ``ftol``).
_SPEED_FTOL = 16.0 * float(np.finfo(np.float64).eps)
_B = 1.5  # first beta parameter: the x^2 dx = z^(1/2) dz / 2 measure


def _beta_increment(z, omz, b):
    """D(b) = I_z(3/2, b + 1) - I_z(3/2, b) = z^(3/2)(1-z)^b Gamma(b+3/2)/(Gamma(3/2)Gamma(b+1))."""
    return jnp.exp(
        _B * jnp.log(z)
        + b * jnp.log(omz)
        + gammaln(b + _B)
        - gammaln(_B)
        - gammaln(b + 1.0)
    )


def _beta_inc_32(z, omz, b):
    """I_z(3/2, b) for z <= 1/2 from its positive hypergeometric series,
    z^a (1-z)^b Gamma(a+b)/(Gamma(a+1)Gamma(b)) sum_n (a+b)_n/(a+1)_n z^n;
    the term ratio falls below z (a+b+n)/(a+1+n) < 1, so the remainder after a
    term c_n is at most c_n r/(1 - r): summed until that is below 2^-53 of the sum.
    """
    pre = jnp.exp(
        _B * jnp.log(z)
        + b * jnp.log(omz)
        + gammaln(_B + b)
        - gammaln(_B + 1.0)
        - gammaln(b)
    )

    def more(c):
        n, c_n, total = c
        r = z * (_B + b + n) / (_B + 1.0 + n)
        return (r >= 1.0) | (c_n * r / (1.0 - r) > _EPS_HALF * total)

    def step(c):
        n, c_n, total = c
        c_next = c_n * z * (_B + b + n) / (_B + 1.0 + n)
        return n + 1.0, c_next, total + c_next

    one = jnp.ones_like(z)
    return pre * jax.lax.while_loop(more, step, (0.0 * one, one, one))[2]


def _iso_cdf_lower(z, omz, W, g):
    """CDF for z = x^2 <= 1/2 as the Poisson-like mixture of incomplete beta
    functions sum_k w_k I_z(3/2, g+k+1) / sum_k w_k, w_k = W^k/(g+5/2)_k.

    I_k grows by D_k = _beta_increment (positive steps). Remainder bounds: I_k is
    at most U_k = z^(3/2) Gamma(b_k+3/2)/(Gamma(5/2)Gamma(b_k)) and w_{k+1}U_{k+1}
    / (w_k U_k) = W/(g+k+1); w_{k+1}/w_k = W/(g+k+5/2). Summed until both tails
    are below 2^-53 of their sums (relative, so the CDF keeps its relative
    accuracy at small speeds).
    """
    b0 = g + 1.0
    I0 = _beta_inc_32(z, omz, b0)
    D0 = _beta_increment(z, omz, b0)
    U0 = jnp.exp(_B * jnp.log(z) + gammaln(b0 + _B) - gammaln(_B + 1.0) - gammaln(b0))

    def more(c):
        k, w, _, _, U, s_num, s_den = c
        w1 = w * W / (g + k + 2.5)
        U1 = U * (g + k + 1.0 + _B) / (g + k + 1.0)
        rho = W / (g + k + 2.0)
        rho_w = W / (g + k + 3.5)
        num = (rho >= 1.0) | (w1 * U1 / (1.0 - rho) > _EPS_HALF * s_num)
        den = (rho_w >= 1.0) | (w1 / (1.0 - rho_w) > _EPS_HALF * s_den)
        return num | den

    def step(c):
        k, w, I, D, U, s_num, s_den = c
        b = g + k + 1.0
        w1 = w * W / (g + k + 2.5)
        I1 = I + D
        return (
            k + 1.0,
            w1,
            I1,
            D * omz * (b + _B) / (b + 1.0),
            U * (b + _B) / b,
            s_num + w1 * I1,
            s_den + w1,
        )

    one = jnp.ones_like(z)
    out = jax.lax.while_loop(more, step, (0.0 * one, one, I0, D0, U0, I0, one))
    return out[5] / out[6]


def _iso_ccdf_upper(z, omz, W, g):
    """1 - CDF for z = x^2 > 1/2: sum_j D_j C_j / sum_k w_k, C_j = sum_{k<=j} w_k
    (from 1 - I_k = sum_{j>=k} D_j). Each term carries (1-z)^(g+1+j), so the
    escape-speed tail keeps its relative accuracy. D_{j+1}/D_j =
    (1-z)(b_j+3/2)/(b_j+1) <= 5/8 here, and C_j <= 2 sum_k w_k once the weight
    tail has converged.
    """
    b0 = g + 1.0
    D0 = _beta_increment(z, omz, b0)

    def more(c):
        j, w, _, D, s_tail, s_den = c
        b = g + j + 1.0
        w1 = w * W / (g + j + 2.5)
        D1 = D * omz * (b + _B) / (b + 1.0)
        r = omz * (b + 1.0 + _B) / (b + 2.0)
        rho_w = W / (g + j + 3.5)
        den = (rho_w >= 1.0) | (w1 / (1.0 - rho_w) > _EPS_HALF * s_den)
        tail = (r >= 1.0) | (D1 / (1.0 - r) * 2.0 * s_den > _EPS_HALF * s_tail)
        return den | tail

    def step(c):
        j, w, C, D, s_tail, s_den = c
        b = g + j + 1.0
        w1 = w * W / (g + j + 2.5)
        D1 = D * omz * (b + _B) / (b + 1.0)
        C1 = C + w1
        return j + 1.0, w1, C1, D1, s_tail + D1 * C1, s_den + w1

    one = jnp.ones_like(z)
    out = jax.lax.while_loop(more, step, (0.0 * one, one, one, D0, D0, one))
    return out[4] / out[5]


def _iso_cdf_value(x, W, g):
    z = x * x
    omz = (1.0 - x) * (1.0 + x)
    lower = z <= 0.5
    lo = _iso_cdf_lower(jnp.where(lower, z, 0.25), jnp.where(lower, omz, 0.75), W, g)
    up = _iso_ccdf_upper(jnp.where(lower, 0.75, z), jnp.where(lower, 0.25, omz), W, g)
    return jnp.where(lower, lo, 1.0 - up)


@jax.custom_jvp
def _iso_speed_cdf(x, W, g):
    """Exact isotropic lowered-isothermal speed CDF in x = v/v_esc (a convergent
    series summed to its rigorous remainder bound; <= 1e-14 relative against 40
    digits for g in [0, 3.4], W in [0, 30])."""
    return _iso_cdf_value(x, W, g)


@_iso_speed_cdf.defjvp
def _iso_speed_cdf_jvp(primals, tangents):
    # The series loops are while_loops, which reverse mode cannot transpose: the
    # gradient is computed in forward mode as a primal, so the tangent is linear.
    x, W, g = primals
    gx, gW, gg = jax.jacfwd(_iso_cdf_value, argnums=(0, 1, 2))(x, W, g)
    dx, dW, dg = tangents
    return _iso_cdf_value(x, W, g), gx * dx + gW * dW + gg * dg


def _iso_speed_pdf(x, W, g):
    """dF/dx = 2 x^2 (1-x^2)^g Gamma(g+5/2) rho(g, W(1-x^2)) / (Gamma(3/2) Gamma(g+1)
    ... ) with rho(a, y) = E_gamma(a, y)/y^a, which keeps W -> 0 finite."""
    omz = (1.0 - x) * (1.0 + x)
    return (
        2.0
        * x
        * x
        * omz**g
        * lowered_exponential_ratio(g, W * omz)
        / (jnp.exp(gammaln(_B)) * lowered_exponential_ratio(g + _B, W))
    )


def sample_isotropic_unit_speed(
    u: Float[Array, ""], W: Float[Array, ""], g: Float[Array, ""]
) -> Float[Array, ""]:
    """Unit speed v/s of a lowered-isothermal DF at potential W from a uniform u.

    Exact inverse of the speed CDF (``_iso_speed_cdf``) by the certified root
    solve, implicit derivative in (W, g). Started at the small-speed asymptote
    F ~ p0 x^3/3 for u < 1/2 and the escape-speed asymptote
    1 - F ~ K (1 - x^2)^(g+1) above. 0 where W <= 0.
    """
    pos = W > 0.0
    Ws = jnp.where(pos, W, 0.0)
    ratio_W = lowered_exponential_ratio(g + _B, Ws)
    p0 = 2.0 * lowered_exponential_ratio(g, Ws) / (jnp.exp(gammaln(_B)) * ratio_W)
    x_lo = jnp.cbrt(3.0 * u / p0)
    K = jnp.exp(-gammaln(g + 1.0) - gammaln(_B)) / ratio_W
    arg = 1.0 - ((g + 1.0) * (1.0 - u) / K) ** (1.0 / (g + 1.0))
    x_hi = jnp.sqrt(jnp.where(arg > 0.0, arg, 0.0))
    x = certified_ppf(
        lambda xx, prm: _iso_speed_cdf(xx, *prm),
        (Ws, g),
        u,
        0.0,
        1.0,
        pdf=lambda xx, prm: _iso_speed_pdf(xx, *prm),
        x0=jnp.where(u < 0.5, x_lo, x_hi),
        ftol=_SPEED_FTOL,
        exact_support=True,
    )
    return jnp.where(pos, x * jnp.sqrt(2.0 * jnp.where(pos, W, 1.0)), 0.0)


# Anisotropic speed marginal: no series, so a tanh-sinh integral (level 5, 203
# nodes) per CDF evaluation, over [0, x] for x <= 1/sqrt 2 and over the escape
# end [x, 1] above, where the (1 - x)^g singularity sits at a node-free endpoint.
# Against 30 digits: <= 1.8e-15 relative for g in [0, 2.2], W to 20, r/r_a to 10.
_TS_X, _TS_W = (np.asarray(v) for v in tanh_sinh_nodes(5))
# Level 3 (51 nodes, <= 4e-5 relative to level 5 over g <= 3.4, W <= 30,
# r/r_a <= 15): only to start the certified solve near its root.
_TS3_X, _TS3_W = (np.asarray(v) for v in tanh_sinh_nodes(3))
_X_SPLIT = float(np.sqrt(0.5))


def _aniso_integrand(t, one_minus_t, W, g, p):
    E = (
        jnp.expm1(W * one_minus_t * (1.0 + t))
        if g is None
        else lowered_exponential(g, W * one_minus_t * (1.0 + t))
    )
    return t * t * E * _angle_integral_T(p * p * W * t * t)


@jax.checkpoint
def _aniso_piece(x, head, W, g, p, nodes=(_TS_X, _TS_W)):
    """int_0^x (head) or int_x^1 of the speed integrand; 1 - t from the interval
    geometry, never as a difference of nearly equal numbers."""
    X, Wt = (jnp.asarray(v) for v in nodes)
    a = jnp.where(head, 0.0, x)
    b = jnp.where(head, x, 1.0)
    half = (b - a) / 2.0
    t = a + half * (X + 1.0)
    one_minus_t = (1.0 - b) + half * (1.0 - X)
    return half * jnp.sum(Wt * _aniso_integrand(t, one_minus_t, W, g, p))


def _aniso_speed_cdf(x, prm, nodes=(_TS_X, _TS_W)):
    W, g, p, norm = prm
    head = x <= _X_SPLIT
    piece = _aniso_piece(x, head, W, g, p, nodes)
    return jnp.where(head, piece / norm, 1.0 - piece / norm)


def _aniso_speed_pdf(x, prm):
    W, g, p, norm = prm
    return _aniso_integrand(x, 1.0 - x, W, g, p) / norm


def sample_anisotropic_unit_speed(
    u: Float[Array, ""],
    W: Float[Array, ""],
    g: Float[Array, ""] | None,
    p: Float[Array, ""],
) -> Float[Array, ""]:
    """Unit speed v/s of the anisotropic (Michie-type) lowered DF at W, p = r/r_a.

    Marginal density x^2 E_gamma(g, W(1-x^2)) T(p^2 W x^2) in x = v/v_esc,
    inverted by the certified root solve on the tanh-sinh CDF; the normaliser is
    a parameter, so the implicit derivative carries its (W, g, p) dependence.
    ``g=None`` is the King lowering E = e^y - 1 (Michie). 0 where W <= 0.
    """
    pos = W > 0.0
    Ws = jnp.where(pos, W, 1.0)
    coarse = (_TS3_X, _TS3_W)

    def norm_with(nodes):
        return _aniso_piece(_X_SPLIT, True, Ws, g, p, nodes) + _aniso_piece(
            _X_SPLIT, False, Ws, g, p, nodes
        )

    norm = norm_with((_TS_X, _TS_W))
    # Start: the small-speed asymptote F ~ E(W) x^3/(3 N) or the escape-speed
    # asymptote 1 - F ~ K (1 - x^2)^(g+1), refined by a solve on the 51-node CDF
    # (a few 1e-5 from the exact one) to |F_coarse - u| <= 1e-6 u, so the certified
    # solve on the full CDF needs about two Newton steps. All stars step together
    # under vmap, so this caps the slowest star's step count, not just the mean.
    gg = 1.0 if g is None else g
    E_W = jnp.expm1(Ws) if g is None else lowered_exponential(g, Ws)
    x_lo = jnp.cbrt(1.5 * u * norm / E_W)
    K = (
        jnp.exp(gg * jnp.log(Ws) - gammaln(gg + 2.0))
        * _angle_integral_T(p * p * Ws)
        / (2.0 * norm)
    )
    arg = 1.0 - ((1.0 - u) / K) ** (1.0 / (gg + 1.0))
    x_hi = jnp.sqrt(jnp.where(arg > 0.0, arg, 0.0))
    prm_c = jax.lax.stop_gradient((Ws, g, p, norm_with(coarse)))
    x_start = jax.lax.stop_gradient(
        certified_ppf(
            lambda xx, q: _aniso_speed_cdf(xx, q, coarse),
            prm_c,
            u,
            0.0,
            1.0,
            pdf=_aniso_speed_pdf,
            x0=jnp.where(u < 0.5, x_lo, x_hi),
            ftol=1e-6,
            exact_support=True,
        )
    )
    x = certified_ppf(
        _aniso_speed_cdf,
        (Ws, g, p, norm),
        u,
        0.0,
        1.0,
        pdf=_aniso_speed_pdf,
        x0=x_start,
        ftol=_SPEED_FTOL,
        exact_support=True,
    )
    return jnp.where(pos, x * jnp.sqrt(2.0 * Ws), 0.0)


__all__ = [
    "_sample_costheta_given_u",
    "_sample_costheta_given_u_uniform",
    "sample_anisotropic_unit_speed",
    "sample_isotropic_unit_speed",
]
