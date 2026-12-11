# progenax/src/progenax/cluster/__init__.py
"""
Star cluster initial conditions: the unified multi-component equilibrium model
plus the primordial (non-equilibrium) mass-segregation generator.

Main Entry Points:
    MultiComponentCluster: N populations in ONE self-consistent shared
        potential, via two engines. Engine A (DF-defined,
        lowered-isothermal/LIMEPY family) — mass segregation
        (.from_mass_segregation), GC 1G/2G & halo+core (.from_components),
        IMF-driven (.from_imf). Engine B (density-defined, Eddington
        inversion) — Plummer/EFF/King density components in one shared
        potential (.from_density_profiles), optional per-component
        Osipkov-Merritt anisotropy. Differentiable; samples to ICResult.
    BinaryPopulationCluster: single stars and binary systems in one
        equilibrium, so the radial binary fraction follows from the model --
        dynamical segregation (.from_mass_segregation, Engine A) or primordial
        concentration (.from_density_profiles, Engine B).
    energy_sorted_segregation: Baumgardt+2008 PRIMORDIAL segregation — random
        entry of each star's cumulative-mass slice of an energy-sorted orbit
        pool (equilibrium in expectation over draws).
    baumgardt_pool_size: the orbit-pool length that recipe requires.

Smooth single-population ICs are built with ``progenax.build_spatial_ic``
(any SpatialProfile × VelocityDF). The legacy string-dispatch generator
(``generate_cluster_ic``/``ClusterState``) and the ``lambda_seg`` blend were
retired in the 2026-06 unified redesign (pre-launch, no backwards compat).

Turbulent/fractal substructure ICs live in the experimental ``gravoturb``
package (follow-up paper), not in released progenax.

References:
    Gieles & Zocchi (2015), MNRAS 454, 576 - LIMEPY family
    Baumgardt, De Marchi & Kroupa (2008), ApJ 685, 247
"""

# Physical constants
from progenax.cluster.binary_population import BinaryPopulationCluster
from progenax.cluster.constants import (
    ALPHA_LARSON,
    B_DEFAULT,
    BETA_BURGERS,
    BETA_KOLMOGOROV,
    C_S_DEFAULT,
    G_KMS,
    SIGMA_V0_DEFAULT,
)
from progenax.cluster.mass_segregation import (
    baumgardt_pool_size,
    energy_sorted_segregation,
)
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.rqmc import exact_control_means, rqmc_expectation_and_gradient

# Turbulence physics (stays in core; used by the environment-dependent IMF —
# BirthEnvironment / env_to_imf_params, NOT a phantom "EnvironmentIMF" class)
from progenax.cluster.turbulence import (
    b_from_environment,
    cloud_radius_from_density,
    larson_sigma_v,
    sigma_ln_rho_from_mach,
    spectral_slope_from_mach,
    turbulent_mach_from_cloud,
)

__all__ = [
    "exact_control_means",
    "rqmc_expectation_and_gradient",
    # Unified multi-component equilibrium model (Engine A: DF-defined
    # LIMEPY family; Engine B: density-defined Eddington inversion)
    "MultiComponentCluster",
    # Singles + binary systems in one equilibrium (radial binary fraction)
    "BinaryPopulationCluster",
    # Primordial (non-equilibrium) mass segregation
    "baumgardt_pool_size",
    "energy_sorted_segregation",
    # Physical constants
    "G_KMS",
    "C_S_DEFAULT",
    "B_DEFAULT",
    "BETA_KOLMOGOROV",
    "BETA_BURGERS",
    "SIGMA_V0_DEFAULT",
    "ALPHA_LARSON",
    # Turbulence physics
    "sigma_ln_rho_from_mach",
    "spectral_slope_from_mach",
    "cloud_radius_from_density",
    "larson_sigma_v",
    "turbulent_mach_from_cloud",
    "b_from_environment",
]
