"""Environment->IMF slope mapping + env_to_imf_params (split from environment.py)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from ..params import IMFParams

if TYPE_CHECKING:
    from .birth_environment import BirthEnvironment
from .coefficients import (
    DEFAULT_SFE,
    JERABKOVA_COEFFICIENTS,
    MARKS_COEFFICIENTS,
    MARKS_TABLE3_COEFFICIENTS,
)
from .density import (
    compute_log_rho_cl_6,
)

# =============================================================================
# Domain of the alpha_3 relations: the data they were fitted to
# =============================================================================
# Marks et al. (2012, MNRAS 422, 2246) Table 1 globular clusters plus the Table 2
# starburst clusters; Jerabkova et al. (2018, A&A 620, A39) Sect. 3.2. Below the
# thresholds the IMF is the canonical field IMF, so no lower mass or density limit.
ALPHA3_FEH_MIN = -2.28  # most metal-poor GC fitted, NGC 6341 (Table 1)
ALPHA3_FEH_MAX = 0.2  # Jerabkova+2018 Sect. 3.2: populations up to [Fe/H] ~ +0.2
# Densest object fitted: NGC 7078, rho_cl = 258.13e6 Msun pc^-3 (Table 1; UCDs in
# Fig. 3 are below it).
ALPHA3_LOG_RHO6_MAX = math.log10(258.13)
# The Table 3 mass relations are fits to the GCs alone (the UCD models form a
# separate, parallel sequence in Fig. 2): most massive cloud core NGC 5139,
# M_cl = 23.10e6 Msun, stellar mass eps*M_cl = 0.25 * 23.10e6 Msun (Table 1).
ALPHA3_LOG_MCL6_MAX = math.log10(23.10)
ALPHA3_LOG_MECL6_MAX = math.log10(0.25 * 23.10)


def _in_domain(value, lo, hi, what):
    """``value``, raising (eagerly and under jit) where it is outside [lo, hi]."""
    value = jnp.asarray(value)
    bad = jnp.zeros(value.shape, dtype=bool)
    if lo is not None:
        bad = bad | (value < lo)
    if hi is not None:
        bad = bad | (value > hi)
    return eqx.error_if(value, bad, f"alpha3 relation defined only for {what}")


def _check_feh(FeH):
    return _in_domain(FeH, ALPHA3_FEH_MIN, ALPHA3_FEH_MAX, "-2.28 <= [Fe/H] <= 0.2")


_RHO_MSG = "alpha3 relation defined only for rho_cl <= 2.58e8 Msun pc^-3"


def _check_log_rho6(log_rho_6):
    return eqx.error_if(
        jnp.asarray(log_rho_6), jnp.asarray(log_rho_6) > ALPHA3_LOG_RHO6_MAX, _RHO_MSG
    )


def _check_rho_through(x, log_rho_6):
    """``x``, raising where the cloud density implied alongside it is too high."""
    return eqx.error_if(x, jnp.asarray(log_rho_6) > ALPHA3_LOG_RHO6_MAX, _RHO_MSG)


# =============================================================================
# Generalized x Functions
# =============================================================================


def x_jerabkova_generalized(
    FeH: Float[Array, "..."],
    M_ecl: Float[Array, "..."],
    sfe: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Mass-based x with explicit ε dependence.

    x = -0.14 × [Fe/H] + 0.6039 × log₁₀(M_ecl/10⁶) + 0.2161 - 0.99 × log₁₀(ε/0.33)

    Derived from Jeřábková Eq. 7 using Marks & Kroupa r_h-M_ecl relation
    and 8π half-mass density convention. See JERABKOVA_COEFFICIENTS for derivation.

    Args:
        FeH: Metallicity [Fe/H]
        M_ecl: Cluster stellar mass [M☉]
        sfe: Star formation efficiency ε

    Returns:
        x parameter for α₃ calculation
    """
    c = JERABKOVA_COEFFICIENTS
    log_mecl_6 = jnp.log10(M_ecl) - 6.0
    epsilon_correction = -0.99 * jnp.log10(sfe / DEFAULT_SFE)
    return (
        c["FeH_coeff"] * FeH
        + c["logMecl_coeff"] * log_mecl_6
        + c["constant"]
        + epsilon_correction
    )


def x_jerabkova_rho(
    FeH: Float[Array, "..."],
    log_rho_6: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Jerabkova+2018 Eq. 7: x from density.

    x = -0.14 × [Fe/H] + 0.99 × log₁₀(ρ_cl/10⁶)

    NOTE: This density-based formula has NO constant term (unlike the mass-based Eq. 9).

    Args:
        FeH: Metallicity [Fe/H]
        log_rho_6: log₁₀(ρ_cl / 10⁶ M☉ pc⁻³)

    Returns:
        x parameter for α₃ calculation
    """
    c = JERABKOVA_COEFFICIENTS
    # Eq. 7 has NO constant term - just FeH and log_rho terms
    return c["FeH_coeff"] * FeH + c["rho_logRho_coeff"] * log_rho_6


def x_hat_marks_plane(
    FeH: Float[Array, "..."],
    log_rho_6: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Marks+2012 Fundamental Plane coordinate (Eq. 14).

    x̂ = cos(θ) × [Fe/H] + sin(θ) × log₁₀(ρ_cl/10⁶)
       = -0.139 × [Fe/H] + 0.990 × log₁₀(ρ_cl/10⁶)

    Args:
        FeH: Metallicity [Fe/H]
        log_rho_6: log₁₀(ρ_cl / 10⁶ M☉ pc⁻³)

    Returns:
        x̂ coordinate on Fundamental Plane
    """
    c = MARKS_COEFFICIENTS
    return c["cos_theta"] * FeH + c["sin_theta"] * log_rho_6


# =============================================================================
# α₃ Functions (High-Mass Slope)
# =============================================================================


def _alpha3_from_x(
    x: Float[Array, "..."],
    threshold: float,
    slope: float,
    intercept: float,
    canonical: float = 2.3,
) -> Float[Array, "..."]:
    """α₃ from the x coordinate, the piecewise relation as published.

    α₃(x) = slope × x + intercept if x ≥ threshold, else canonical.
    No output clip: inside the fitted domain α₃ stays within [0.82, 2.3].
    """
    return jnp.where(x >= threshold, slope * x + intercept, canonical)


def alpha3_jerabkova_generalized(
    FeH: Float[Array, "..."],
    M_ecl: Float[Array, "..."],
    sfe: Float[Array, "..."],
) -> Float[Array, "..."]:
    """α₃ from generalized Jerabkova with explicit ε (RECOMMENDED).

    Uses x_jerabkova_generalized(), the mass-based x built self-consistently from
    Jerabkova Eq. 7 + the Marks r_h–M_ecl relation + the 8π half-mass density
    (constant 0.2161; see coefficients.py). NOTE: this is NOT the constant (2.83)
    printed in Jerabkova Eq. 9 — that printed value is internally inconsistent with
    her own Eq. 7+8 density relation (which reconstructs to ~0.50, not 2.83). We
    deliberately use the density-consistent 8π constant so the mass- and density-
    based paths agree; it does not reproduce Eq. 9 as literally printed.

    Domain: -2.28 <= [Fe/H] <= 0.2 and the implied cloud density
    rho_cl <= 2.58e8 M☉ pc⁻³ (the fitted data); raises outside.

    Args:
        FeH: Metallicity [Fe/H]
        M_ecl: Cluster stellar mass [M☉]
        sfe: Star formation efficiency

    Returns:
        α₃
    """
    c = JERABKOVA_COEFFICIENTS
    FeH = _check_feh(FeH)
    x = _check_rho_through(
        x_jerabkova_generalized(FeH, M_ecl, sfe), compute_log_rho_cl_6(M_ecl, sfe)
    )
    return _alpha3_from_x(
        x,
        c["x_threshold"],
        c["alpha3_slope"],
        c["alpha3_intercept"],
        c["alpha3_canonical"],
    )


def alpha3_jerabkova_mecl(
    log_mecl_6: Float[Array, "..."],
    FeH: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Mass-based α₃ from cluster mass (assumes ε = 0.33).

    x = -0.14 × [Fe/H] + 0.6039 × log₁₀(M_ecl/10⁶) + 0.2161

    Domain (Marks+2012 Table 1; Jerabkova+2018 Sect. 3.2): -2.28 <= [Fe/H] <= 0.2
    and the implied rho_cl <= 2.58e8 M☉ pc⁻³.

    Args:
        log_mecl_6: log₁₀(M_ecl / 10⁶ M☉)
        FeH: Metallicity [Fe/H]

    Returns:
        α₃
    """
    c = JERABKOVA_COEFFICIENTS
    FeH = _check_feh(FeH)
    x = c["FeH_coeff"] * FeH + c["logMecl_coeff"] * log_mecl_6 + c["constant"]
    x = _check_rho_through(
        x, compute_log_rho_cl_6(10.0 ** (jnp.asarray(log_mecl_6) + 6.0), DEFAULT_SFE)
    )
    return _alpha3_from_x(
        x,
        c["x_threshold"],
        c["alpha3_slope"],
        c["alpha3_intercept"],
        c["alpha3_canonical"],
    )


def alpha3_jerabkova_rho(
    log_rho_6: Float[Array, "..."],
    FeH: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Jerabkova+2018 Eq. 7: α₃ from density.

    Domain: -2.28 <= [Fe/H] <= 0.2 and rho_cl <= 2.58e8 M☉ pc⁻³.

    Args:
        log_rho_6: log₁₀(ρ_cl / 10⁶ M☉ pc⁻³)
        FeH: Metallicity [Fe/H]

    Returns:
        α₃
    """
    c = JERABKOVA_COEFFICIENTS
    x = x_jerabkova_rho(_check_feh(FeH), _check_log_rho6(log_rho_6))
    return _alpha3_from_x(
        x,
        c["x_threshold"],
        c["alpha3_slope"],
        c["alpha3_intercept"],
        c["alpha3_canonical"],
    )


def alpha3_marks_plane(
    log_rho_6: Float[Array, "..."],
    FeH: Float[Array, "..."],
) -> Float[Array, "..."]:
    """Marks+2012 Fundamental Plane (Eq. 14-15), with the 2014 erratum applied.

    x̂ = -0.139 × [Fe/H] + 0.990 × log₁₀(ρ_cl/10⁶)
    α₃ = -0.4072·x̂ + 1.9383  for  x̂ ≥ -0.87  (else canonical 2.3)

    The adopted threshold is the 2014 erratum's -0.87 (Marks et al. 2014,
    MNRAS 442, 3315). With the retained coefficients, the varied branch is
    2.292564 at that threshold, so the published hard switch has a 0.007436
    jump from the canonical 2.3. Derivatives apply within branches.
    Domain: -2.28 <= [Fe/H] <= 0.2 and rho_cl <= 2.58e8 M☉ pc⁻³ (the fitted
    data); raises outside.

    The separate `alpha3_jerabkova_rho` uses rounded slope/intercept and a
    slightly different metallicity coefficient; the two helpers are close,
    rather than identical.

    Args:
        log_rho_6: log₁₀(ρ_cl / 10⁶ M☉ pc⁻³)
        FeH: Metallicity [Fe/H]

    Returns:
        α₃
    """
    c = MARKS_COEFFICIENTS
    x_hat = x_hat_marks_plane(_check_feh(FeH), _check_log_rho6(log_rho_6))
    return _alpha3_from_x(
        x_hat,
        c["x_hat_threshold"],
        c["alpha3_slope"],
        c["alpha3_intercept"],
        c["alpha3_canonical"],
    )


# Table 3 domains: limits in each relation's own coordinate.
_TABLE3_DOMAIN = {
    "mcl": (None, ALPHA3_LOG_MCL6_MAX, "M_cl <= 2.31e7 Msun"),
    "mecl": (None, ALPHA3_LOG_MECL6_MAX, "M_ecl <= 5.78e6 Msun"),
    "rho": (None, ALPHA3_LOG_RHO6_MAX, "rho_cl <= 2.58e8 Msun pc^-3"),
    "feh": (ALPHA3_FEH_MIN, ALPHA3_FEH_MAX, "-2.28 <= [Fe/H] <= 0.2"),
}


def alpha3_marks_table3(
    lambda_param: Float[Array, "..."],
    relation: str,
) -> Float[Array, "..."]:
    """Marks+2012 Table 3: 1D relations for α₃.

    α₃(λ) = p × λ + q, if λ ≷ λ_lim, else 2.3 (Eq. 11). For the mass and density
    relations λ is a log₁₀ (of M/10⁶ M☉ or ρ/10⁶ M☉ pc⁻³) while the tabulated
    λ_lim is the value itself in those units: Figs 2 and 3 place the switch at
    M_cl = 6.8e5 M☉ and ρ_cl = 9.5e4 M☉ pc⁻³, so λ is compared with
    log₁₀ λ_lim. For [Fe/H] λ_lim is used as printed (-0.5).
    Domain: the GC data the relations were fitted to (see ``_TABLE3_DOMAIN``);
    raises outside.

    Args:
        lambda_param: log₁₀(M/10⁶), log₁₀(ρ/10⁶), or [Fe/H]
        relation: One of "mcl", "mecl", "rho", "feh"

    Returns:
        α₃
    """
    if relation not in MARKS_TABLE3_COEFFICIENTS:
        raise ValueError(
            f"Unknown relation: {relation}. Use 'mcl', 'mecl', 'rho', or 'feh'"
        )
    coef = MARKS_TABLE3_COEFFICIENTS[relation]
    # The table mixes float coefficients with a str branch flag, so mypy infers the
    # values as ``object``; cast the numeric ones back to float for the arithmetic.
    p = cast(float, coef["p"])
    q = cast(float, coef["q"])
    lim = cast(float, coef["lim"])
    lim = lim if relation == "feh" else math.log10(lim)
    lo, hi, what = _TABLE3_DOMAIN[relation]
    lambda_param = _in_domain(lambda_param, lo, hi, what)
    alpha3_varied = p * lambda_param + q
    if coef["branch"] == ">":
        return jnp.where(lambda_param > lim, alpha3_varied, 2.3)
    return jnp.where(lambda_param < lim, alpha3_varied, 2.3)


# =============================================================================
# Low-Mass Slope Metallicity Dependence
# =============================================================================


# Domain of the low-mass relation: Marks et al. (2012, MNRAS 422, 2246) tabulate
# and apply it over -2.0 <= [Fe/H] <= +1.0 (Table 4, p. 2252); Jerabkova et al.
# (2018, A&A 620, A39, Sect. 3.2) give the populations behind it as [Fe/H] ~ +0.2
# to ~ -2, extrapolated beyond.
LOWMASS_FEH_MIN = -2.0
LOWMASS_FEH_MAX = 1.0


def lowmass_slopes_metallicity(
    FeH: Float[Array, "..."],
) -> tuple[Float[Array, "..."], Float[Array, "..."]]:
    """Marks+2012 Eq. 12: low-mass slopes from metallicity.

    For the 4-segment IMF convention:
        α₁([Fe/H]) = 1.3 + 0.5 × [Fe/H]  (0.08-0.50 M☉)
        α₂([Fe/H]) = 2.3 + 0.5 × [Fe/H]  (0.50-1.00 M☉)

    Defined for -2.0 <= [Fe/H] <= +1.0, the range over which Marks+2012
    tabulate and apply it (Table 4); outside it the call raises (under ``jit``
    too), so a fit cannot leave the domain silently. Linear and exact inside,
    with exact gradients.

    Args:
        FeH: Metallicity [Fe/H], in [-2.0, +1.0].

    Returns:
        (α₁, α₂) - slopes for segments 1 and 2
    """
    FeH = jnp.asarray(FeH)
    FeH = eqx.error_if(
        FeH,
        (FeH < LOWMASS_FEH_MIN) | (FeH > LOWMASS_FEH_MAX),
        "Marks+2012 Eq. 12 low-mass slopes are defined only for -2 <= [Fe/H] <= 1",
    )
    c = MARKS_COEFFICIENTS
    alpha1 = 1.3 + c["lowmass_slope"] * FeH
    alpha2 = 2.3 + c["lowmass_slope"] * FeH
    return alpha1, alpha2


# =============================================================================
# Unified API: env_to_imf_params()
# =============================================================================


def env_to_imf_params(
    env: BirthEnvironment,
    model: str = "jerabkova_generalized",
    include_lowmass_variation: bool = False,
) -> IMFParams:
    """Convert birth environment to 4-segment IMF parameters.

    The α₃ relations are the published piecewise fits: canonical 2.3 below a
    threshold, linear above. Gradients are exact within each branch; on the
    canonical side α₃ does not depend on the environment. Inputs outside the
    data the relations were fitted to raise (eagerly and under jit); there are
    no clips. Model and Boolean options are static under JIT.

    Models:
        - "kroupa": Standard Kroupa (2001), ignores environment
        - "jerabkova_generalized": Eq. 9 with explicit ε (RECOMMENDED)
        - "jerabkova_mecl": Eq. 9 (mass-based, assumes ε = 0.33)
        - "jerabkova_rho": Eq. 7 (density override or mass/SFE-derived density)
        - "marks_plane": Fundamental Plane (same density routing)
        - "marks_mcl": Table 3 (cloud mass)
        - "marks_mecl": Table 3 (stellar mass)
        - "marks_rho": Table 3 (same density routing)
        - "marks_feh": Table 3 (metallicity only)

    Args:
        env: BirthEnvironment with metallicity, log_mecl, sfe
        model: Model name (see above)
        include_lowmass_variation: Apply Marks Eq. 12 to α₁, α₂ (default False);
            needs -2 <= [Fe/H] <= 1 (raises otherwise).

    Returns:
        4-segment IMFParams (α₀, α₁, α₂, α₃), with the existing mass bounds and
        breaks in solar masses.

    Example:
        >>> env = BirthEnvironment.from_cluster_mass(M_ecl=1e6, FeH=-1.5)
        >>> params = env_to_imf_params(env)
        >>> print(f"α₃ = {float(params.alpha3):.2f}")

        >>> # With explicit SFE
        >>> env = BirthEnvironment.from_cluster_mass(M_ecl=1e6, FeH=-1.5, sfe=0.1)
        >>> params = env_to_imf_params(env, model="jerabkova_generalized")
    """
    FeH = env.metallicity
    log_mecl = env.log_mecl

    # Convert to paper units
    log_mecl_6 = log_mecl - 6.0
    M_ecl = 10.0**log_mecl

    # Compute α₃ based on model
    if model == "kroupa":
        alpha3 = jnp.array(2.3)

    elif model == "jerabkova_generalized":
        alpha3 = alpha3_jerabkova_generalized(FeH, M_ecl, env.sfe)

    elif model == "jerabkova_mecl":
        alpha3 = alpha3_jerabkova_mecl(log_mecl_6, FeH)

    elif model == "jerabkova_rho":
        if env.log_rho_cl is None:
            log_rho_6 = compute_log_rho_cl_6(M_ecl, env.sfe)
        else:
            log_rho_6 = env.log_rho_cl
        alpha3 = alpha3_jerabkova_rho(log_rho_6, FeH)

    elif model == "marks_plane":
        if env.log_rho_cl is None:
            log_rho_6 = compute_log_rho_cl_6(M_ecl, env.sfe)
        else:
            log_rho_6 = env.log_rho_cl
        alpha3 = alpha3_marks_plane(log_rho_6, FeH)

    elif model == "marks_mcl":
        # M_cl = M_ecl / ε
        log_mcl_6 = jnp.log10(M_ecl / env.sfe) - 6.0
        alpha3 = alpha3_marks_table3(log_mcl_6, "mcl")

    elif model == "marks_mecl":
        alpha3 = alpha3_marks_table3(log_mecl_6, "mecl")

    elif model == "marks_rho":
        if env.log_rho_cl is None:
            log_rho_6 = compute_log_rho_cl_6(M_ecl, env.sfe)
        else:
            log_rho_6 = env.log_rho_cl
        alpha3 = alpha3_marks_table3(log_rho_6, "rho")

    elif model == "marks_feh":
        alpha3 = alpha3_marks_table3(FeH, "feh")

    else:
        valid_models = [
            "kroupa",
            "jerabkova_generalized",
            "jerabkova_mecl",
            "jerabkova_rho",
            "marks_plane",
            "marks_mcl",
            "marks_mecl",
            "marks_rho",
            "marks_feh",
        ]
        raise ValueError(f"Unknown model: '{model}'. Valid: {valid_models}")

    # Compute low-mass slopes
    if include_lowmass_variation and model != "kroupa":
        alpha1, alpha2 = lowmass_slopes_metallicity(FeH)
    else:
        alpha1 = jnp.array(1.3)
        alpha2 = jnp.array(2.3)

    # α₀ is always fixed at 0.3 (brown dwarf regime)
    alpha0 = jnp.array(0.3)

    return IMFParams(
        alpha0=alpha0,
        alpha1=alpha1,
        alpha2=alpha2,
        alpha3=alpha3,
    )
