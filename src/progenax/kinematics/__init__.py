"""
Velocity distribution functions and transforms for initial conditions.

This module provides velocity sampling from various distribution functions:
- PlummerVelocityDF: Exact Plummer (1911) DF using Beta distribution
- KingVelocityDF: King (1966) lowered Maxwellian with escape velocity cutoff
- MichieVelocityDF: Michie-King self-consistent radially anisotropic model
- EFFVelocityDF: Ergodic DF for EFF profiles via Eddington inversion

Osipkov-Merritt radial anisotropy is an intrinsic DF property: pass
``anisotropy_radius`` (r_a) to a velocity DF (Plummer/EFF) for beta(r)=r^2/(r^2+r_a^2).
King's radially anisotropic generalisation is the separate MichieVelocityDF
(+ MichieProfile), whose density differs from the isotropic King model.

Velocity transforms:
- apply_lynden_bell_rotation: Lynden-Bell (1960) rotation, an exact equilibrium
- lynden_bell_rotation_surrogate: its exact d/d lam (label replacement)

High-level API:
- VelocityModel: Complete velocity model specification (DF + rotation + target_Q)
- sample_velocities_pipeline: Full pipeline with optional virial rescaling

All classes implement the VelocityDF protocol for use with IC assembly.
"""

from progenax.kinematics.api import (
    RotationParams,
    VelocityDF,
    VelocityModel,
    sample_velocities_pipeline,
)
from progenax.kinematics.binned_moments import (
    BinnedSkyMoments,
    binned_sky_moments,
    jeans_moment_source,
    michie_moment_source,
)
from progenax.kinematics.dispersion import (
    df_moment_dispersion,
    jeans_dispersion,
    project_dispersion,
)
from progenax.kinematics.eff_df import EFFVelocityDF
from progenax.kinematics.king_df import KingVelocityDF
from progenax.kinematics.limepy_df import LIMEPYVelocityDF
from progenax.kinematics.michie_df import MichieVelocityDF
from progenax.kinematics.plummer_df import PlummerVelocityDF
from progenax.kinematics.projection import IsotropicProjection, sky_projection
from progenax.kinematics.rotation import (
    apply_lynden_bell_rotation,
    lynden_bell_rotation_surrogate,
)

__all__ = [
    # Distribution functions
    "PlummerVelocityDF",
    "KingVelocityDF",
    "MichieVelocityDF",
    "LIMEPYVelocityDF",
    "EFFVelocityDF",
    # Transforms
    "apply_lynden_bell_rotation",
    "lynden_bell_rotation_surrogate",
    # Dispersion forward models
    "jeans_dispersion",
    "project_dispersion",
    "df_moment_dispersion",
    # Exact projected distributions (counts, LOS and proper-motion velocities)
    "sky_projection",
    "IsotropicProjection",
    # Exact velocity moments in on-sky annuli (with fourth moments for bin variances)
    "binned_sky_moments",
    "BinnedSkyMoments",
    "michie_moment_source",
    "jeans_moment_source",
    # High-level API
    "VelocityDF",
    "RotationParams",
    "VelocityModel",
    "sample_velocities_pipeline",
]
