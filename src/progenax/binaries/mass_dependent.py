"""Mass-dependent binary prescriptions.

The radial binary fraction is no longer a prescribed law: it follows from an
equilibrium model, :class:`progenax.cluster.binary_population.BinaryPopulationCluster`.

- :class:`MassDependentBinaryConfig` / :func:`sample_mass_dependent_orbits` —
  route stars to low-/high-mass period+eccentricity distributions by primary mass.

References:
    Duquennoy & Mayor (1991) A&A 248, 485 — solar-type (low-mass) binaries.
    Sana et al. (2012) Science 337, 444; Moe & Di Stefano (2017) ApJS 230, 15 —
        massive (high-mass) binaries.
"""

from __future__ import annotations

from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from .eccentricity import (
    LogisticThermalEccentricity,
    MoeEccentricity,
    ThermalEccentricity,
    UniformEccentricity,
)
from .period import LogNormalPeriod, LogUniformPeriod, SanaOBPeriod


class MassDependentBinaryConfig(eqx.Module):
    """Configuration for mass-dependent binary orbital parameter sampling.

    Routes stars to different period/eccentricity distributions based on mass:
    - Low-mass stars (M < m_break): Solar-type binaries (Duquennoy & Mayor)
    - High-mass stars (M >= m_break): O/B-type binaries (Sana+2012, Moe+2017)

    References:
        Sana et al. (2012) Science 337, 444 - O-star binary fraction
        Moe & Di Stefano (2017) ApJS 230, 15 - Binary statistics review
        Duquennoy & Mayor (1991) A&A 248, 485 - Solar-type binary periods

    Parameters:
        m_break: Mass threshold [Msun] separating low/high-mass prescriptions (default: 8.0)
        low_mass_period: Period distribution for M < m_break
        high_mass_period: Period distribution for M >= m_break
        low_mass_eccentricity: Eccentricity distribution for M < m_break
        high_mass_eccentricity: Eccentricity distribution for M >= m_break

    Example:
        >>> config = MassDependentBinaryConfig(
        ...     m_break=8.0,
        ...     low_mass_period=LogNormalPeriod(mu_log_P=4.8, sigma_log_P=2.3),
        ...     high_mass_period=SanaOBPeriod(),
        ...     low_mass_eccentricity=ThermalEccentricity(),
        ...     high_mass_eccentricity=MoeEccentricity(),
        ... )
        >>> masses = jnp.array([1.0, 5.0, 10.0, 20.0])
        >>> companions = 0.5 * masses
        >>> key = jax.random.PRNGKey(42)
        >>> periods, ecc = sample_mass_dependent_orbits(masses, companions, config, key)
    """

    m_break: float
    low_mass_period: LogNormalPeriod | LogUniformPeriod
    high_mass_period: SanaOBPeriod
    low_mass_eccentricity: ThermalEccentricity | UniformEccentricity
    high_mass_eccentricity: MoeEccentricity | LogisticThermalEccentricity


def sample_mass_dependent_orbits(
    masses: Float[Array, "N"],
    companion_masses: Float[Array, "N"],
    config: MassDependentBinaryConfig,
    key: PRNGKeyArray,
) -> Tuple[Float[Array, "N"], Float[Array, "N"]]:
    """Sample orbital parameters with mass-dependent prescriptions.

    Routes each star to appropriate period/eccentricity distribution based on mass:
    - M < m_break: Low-mass prescription (e.g., solar-type binaries)
    - M >= m_break: High-mass prescription (e.g., O/B-type binaries)

    Uses JAX-native branching (jnp.where) for JIT compatibility.

    Args:
        masses: Primary masses [Msun] (shape N,)
        companion_masses: Companion masses [Msun] (shape N,), > 0; they set the
            Roche-lobe eccentricity ceiling of the thermal laws.
        config: Mass-dependent binary configuration
        key: JAX random key

    Returns:
        Tuple of:
            - periods: Orbital periods [days] (shape N,)
            - eccentricities: Orbital eccentricities (shape N,)

    Note:
        Each branch's eccentricity law is conditioned on that branch's periods and
        on (masses, companion_masses).

    Example:
        >>> config = MassDependentBinaryConfig(
        ...     m_break=8.0,
        ...     low_mass_period=LogNormalPeriod(),
        ...     high_mass_period=SanaOBPeriod(),
        ...     low_mass_eccentricity=ThermalEccentricity(),
        ...     high_mass_eccentricity=MoeEccentricity(),
        ... )
        >>> masses = jnp.array([1.0, 5.0, 10.0, 20.0])
        >>> companions = 0.5 * masses
        >>> key = jax.random.PRNGKey(42)
        >>> periods, ecc = sample_mass_dependent_orbits(masses, companions, config, key)
    """
    N = masses.shape[0]
    # One split: the four sub-keys below are independent; we deliberately consume
    # one slot of the first split so period/eccentricity entropy is separable if
    # this is later extended. (The second slot is unused by design.)
    key_period, _ = jax.random.split(key)

    # Sample from both distributions (always sample both for JIT)
    key_p_low, key_p_high, key_e_low, key_e_high = jax.random.split(key_period, 4)

    # Sample periods from both distributions
    periods_low = config.low_mass_period.sample(key_p_low, N)
    periods_high = config.high_mass_period.sample(key_p_high, N)

    # Sample eccentricities from both distributions, each conditioned on its own
    # branch's periods and on both masses (the common law interface).
    ecc_low = config.low_mass_eccentricity.sample(
        key_e_low, periods_low, masses, companion_masses
    )
    ecc_high = config.high_mass_eccentricity.sample(
        key_e_high, periods_high, masses, companion_masses
    )

    # Route based on mass threshold
    is_high_mass = masses >= config.m_break

    # Select appropriate distribution
    periods = jnp.where(is_high_mass, periods_high, periods_low)
    eccentricities = jnp.where(is_high_mass, ecc_high, ecc_low)

    return periods, eccentricities


__all__ = [
    "MassDependentBinaryConfig",
    "sample_mass_dependent_orbits",
]
