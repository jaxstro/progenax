"""Tout (1996) ZAMS stellar-structure relations (M -> L, R, T_eff, log g) + inverse.

A differentiable, metallicity-dependent placeholder for the eventual ``startrax``
stellar tracks. ``zams_radius`` is the radius progenax's IC builders assign
(Anna's ruling of 2026-09-11, wired 2026-09-15); :func:`progenax.compute_stellar_radii`
(Demircan & Kahraman 1991) remains a named alternative.

Reference: Tout et al. (1996), MNRAS 281, 257 (Tables 1 & 2). Coefficients verified
cell-by-cell vs the held PDF (75/75 exact) — see
``docs/core-papers/tout1996_zams_coefficients_verified.md``.

Fitted range: 0.1 <= M/Msun <= 100, 1e-4 <= Z <= 0.03 (Tout+1996 Sec. 5). A ``Z``
outside [1e-4, 0.03] raises: the paper says metallicity extrapolation "should be
avoided at all costs" because the coefficients can turn negative (p. 262). Mass
extrapolation gives "inaccurate but still reasonable numbers" (p. 262); progenax
uses it down to the hydrogen-burning limit, 0.08 Msun (R = 0.10 Rsun at Z = 0.02).
Checked 2026-12-10 against the held PDF (sha256 3394aa62...): all 75 Table 1/2
coefficients and nu equal; over 1e-4 <= Z <= 0.03 every coefficient is positive, so
both denominators are positive for all M > 0; L and R are positive and L increases
on 0.01-150 Msun. R(M) dips between 1.3 and 1.6 Msun at Z <= 3e-4, inside the fitted
range (the low-Z ZAMS feature the paper notes near 1.33 Msun).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.constants import G_CGS, LSUN_ERG_S, MSUN_G, RSUN_CM, SIGMA_SB
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float

__all__ = [
    "zams_luminosity",
    "zams_radius",
    "zams_effective_temperature",
    "zams_surface_gravity",
    "inverse_zams_luminosity",
]

_Z_SUN = 0.02  # Tout+1996 reference solar metallicity

# Tout+1996 Table 1 — L(M,Z). Row r = degree-4 polynomial [c0..c4] in log10(Z/Zsun)
# for coefficient (alpha, beta, gamma, delta, epsilon, zeta, eta). PDF-verified (P1).
# Every row below is a Tout et al. (1996), MNRAS 281, 257, Table 1 cell (35/35 verified
# cell-by-cell vs the held PDF; see docs/core-papers/tout1996_zams_coefficients_verified.md).
# Hand-maintained provenance table: one row = one cited Tout+1996 coefficient vector.
# ruff would explode these long rows one-number-per-line, pushing each row's citation
# comment outside the provenance window (window=4); fmt:off keeps the row+citation on one
# line so each coefficient is in-window-cited. E501 is ignored for src (formatter's call).
# fmt: off
_TOUT_L_COEFFS = (
    (0.39704170, -0.32913574, 0.34776688, 0.37470851, 0.09011915),  # alpha — Tout+1996 Table 1
    (8.52762600, -24.41225973, 56.43597107, 37.06152575, 5.45624060),  # beta — Tout+1996 Table 1
    (0.00025546, -0.00123461, -0.00023246, 0.00045519, 0.00016176),  # gamma — Tout+1996 Table 1
    (5.43288900, -8.62157806, 13.44202049, 14.51584135, 3.39793084),  # delta — Tout+1996 Table 1
    (5.56357900, -10.32345224, 19.44322980, 18.97361347, 4.16903097),  # epsilon — Tout+1996 Table 1
    (0.78866060, -2.90870942, 6.54713531, 4.05606657, 0.53287322),  # zeta — Tout+1996 Table 1
    (0.00586685, -0.01704237, 0.03872348, 0.02570041, 0.00383376),  # eta — Tout+1996 Table 1
)
# fmt: on

# Tout+1996 Table 2 — R(M,Z). Coefficients (theta, iota, kappa, lambda, mu, xi,
# omicron, pi); nu is a Z-independent scalar. PDF-verified (P1).
# Every row below is a Tout et al. (1996), MNRAS 281, 257, Table 2 cell (40 cells + the
# Z-independent scalar nu verified cell-by-cell vs the held PDF; see
# docs/core-papers/tout1996_zams_coefficients_verified.md).
# Hand-maintained provenance table (see _TOUT_L_COEFFS): one row = one cited Tout+1996
# Table 2 coefficient vector, kept on one line so each is in-window-cited.
# fmt: off
_TOUT_R_COEFFS = (
    (1.71535900, 0.62246212, -0.92557761, -1.16996966, -0.30631491),  # theta — Tout+1996 Table 2
    (6.59778800, -0.42450044, -12.13339427, -10.73509484, -2.51487077),  # iota — Tout+1996 Table 2
    (10.08855000, -7.11727086, -31.67119479, -24.24848322, -5.33608972),  # kappa — Tout+1996 Table 2
    (1.01249500, 0.32699690, -0.00923418, -0.03876858, -0.00412750),  # lambda — Tout+1996 Table 2
    (0.07490166, 0.02410413, 0.07233664, 0.03040467, 0.00197741),  # mu — Tout+1996 Table 2
    (3.08223400, 0.94472050, -2.15200882, -2.49219496, -0.63848738),  # xi — Tout+1996 Table 2
    (17.84778000, -7.45345690, -48.96066856, -40.05386135, -9.09331816),  # omicron — Tout+1996 Table 2
    (0.00022582, -0.00186899, 0.00388783, 0.00142402, -0.00007671),  # pi — Tout+1996 Table 2
)
# fmt: on
_TOUT_R_NU = 0.01077422  # Tout+1996 Table 2, Z-independent scalar nu

_Z_MIN, _Z_MAX = 1e-4, 0.03  # Tout+1996 fitted metallicity range


def _metallicity_coeffs(
    coeff_matrix: tuple[tuple[float, ...], ...], Z: float
) -> Float[Array, "n"]:
    """Evaluate each row's degree-4 log10(Z/Zsun) polynomial -> per-coefficient scalars."""
    # Convert at call time so importing progenax.stellar before x64 is enabled never
    # freezes coefficients as float32.
    coeffs = jnp.asarray(coeff_matrix, dtype=float)
    Z = jnp.asarray(Z, dtype=float)
    Z = eqx.error_if(
        Z,
        (Z < _Z_MIN) | (Z > _Z_MAX),
        "Tout+1996 ZAMS fits are defined only for 1e-4 <= Z <= 0.03",
    )
    log_Z = jnp.log10(Z / _Z_SUN)
    basis = log_Z ** jnp.arange(5)  # (5,)
    return coeffs @ basis  # (n,)


def zams_luminosity(mass: Float[Array, "..."], Z: float = 0.02) -> Float[Array, "..."]:
    """ZAMS luminosity [L_sun] from mass [M_sun] and metallicity Z. Tout+1996 Table 1.

    Elementwise over ``mass``; ``Z`` in [1e-4, 0.03] (default 0.02), else an error.
    Fitted on M in [0.1, 100] M_sun; outside it the rational function is a mass
    extrapolation (see module docstring). Differentiable.
    """
    M = jnp.asarray(mass, float)
    a, b, g, d, e, z, h = _metallicity_coeffs(_TOUT_L_COEFFS, Z)
    num = a * M**5.5 + b * M**11
    den = g + M**3 + d * M**5 + e * M**7 + z * M**8 + h * M**9.5
    return num / den


def zams_radius(mass: Float[Array, "..."], Z: float = 0.02) -> Float[Array, "..."]:
    """ZAMS radius [R_sun] from mass [M_sun] and metallicity Z. Tout+1996 Table 2.

    Elementwise over ``mass``; ``Z`` in [1e-4, 0.03] (default 0.02), else an error.
    Fitted on M in [0.1, 100] M_sun; outside it the rational function is a mass
    extrapolation (see module docstring). Differentiable.
    """
    M = jnp.asarray(mass, float)
    th, io, ka, la, mu, xi, om, pi_ = _metallicity_coeffs(_TOUT_R_COEFFS, Z)
    num = th * M**2.5 + io * M**6.5 + ka * M**11 + la * M**19 + mu * M**19.5
    den = _TOUT_R_NU + xi * M**2 + om * M**8.5 + M**18.5 + pi_ * M**19.5
    return num / den


def zams_effective_temperature(
    mass: Float[Array, "..."], Z: float = 0.02
) -> Float[Array, "..."]:
    """ZAMS effective temperature [K] from mass [M_sun] via Stefan-Boltzmann.

    T_eff = (L / (4 pi R^2 sigma))^(1/4), with L,R from the Tout+1996 relations
    converted to cgs. Elementwise over ``mass``; differentiable.
    """
    L = zams_luminosity(mass, Z) * LSUN_ERG_S
    R = zams_radius(mass, Z) * RSUN_CM
    return (L / (4.0 * jnp.pi * R**2 * SIGMA_SB)) ** 0.25


def zams_surface_gravity(
    mass: Float[Array, "..."], Z: float = 0.02
) -> Float[Array, "..."]:
    """ZAMS surface gravity [log10(cm/s^2), dex] from mass [M_sun].

    log g = log10(G M / R^2) in cgs, with R from the Tout+1996 relation.
    Elementwise over ``mass``; differentiable.
    """
    M_cgs = jnp.asarray(mass, float) * MSUN_G
    R_cgs = zams_radius(mass, Z) * RSUN_CM
    return jnp.log10(G_CGS * M_cgs / R_cgs**2)


def _log_l_fraction(log_m, args):
    """Monotone map ln M -> [0, 1]: (ln L(M) - ln L(m_lo)) / (ln L(m_hi) - ln L(m_lo))."""
    Z, log_l_lo, log_l_hi = args
    return (jnp.log(zams_luminosity(jnp.exp(log_m), Z)) - log_l_lo) / (log_l_hi - log_l_lo)


def inverse_zams_luminosity(
    L_target: Float[Array, "..."],
    Z: float = 0.02,
    *,
    m_lo: float = 0.08,
    m_hi: float = 100.0,
) -> Float[Array, "..."]:
    """Invert L(M, Z): the mass [M_sun] with ``zams_luminosity(M, Z) = L_target``.

    L increases with M (checked on 0.01-150 Msun for the whole Z range), so the
    inverse is a bracketed root on ``[m_lo, m_hi]``, solved to convergence in ln M
    with the certified solver; the derivative is exact (implicit function theorem).
    NaN, never a clipped mass, when ``L_target`` lies outside ``[L(m_lo), L(m_hi)]``.
    """
    L = jnp.asarray(L_target, float)
    log_lo, log_hi = jnp.log(m_lo), jnp.log(m_hi)
    log_l_lo = jnp.log(zams_luminosity(m_lo, Z))
    log_l_hi = jnp.log(zams_luminosity(m_hi, Z))
    u = (jnp.log(L) - log_l_lo) / (log_l_hi - log_l_lo)
    args = (jnp.asarray(Z, float), log_l_lo, log_l_hi)
    log_m = certified_ppf(_log_l_fraction, args, u, log_lo, log_hi)
    return jnp.exp(log_m)
