# progenax/src/progenax/diagnostics/__init__.py
"""
Diagnostic functions for star cluster initial conditions.

This module provides tools for measuring and quantifying:
- Mass segregation (Λ_MSR ratio from Allison+2009)
- Spatial substructure (Cartwright-Whitworth Q parameter)
- Azimuthal density variation (correlated with fractal dimension)

Exact JAX statistics (``progenax.diagnostics.mst``): ``q_parameter`` and
``lambda_msr`` build the exact MST and differentiate the tree length over its
fixed edge set; they agree with the SciPy oracles below to 1e-12.
``radial_concentration`` (``progenax.diagnostics.segregation``) selects the
massive stars exactly, by mass cut or by count.

``compute_lambda_msr`` and ``compute_q_parameter`` are the NumPy/SciPy reference
implementations (not differentiable); their graph imports are deferred until
they run.

Functions:
    compute_lambda_msr: Mass segregation ratio via MST (Allison+2009)
    compute_q_parameter: Cartwright-Whitworth Q for substructure
    compute_azimuthal_variation: σ_Σ/<Σ> density variation

Example:
    >>> from progenax.diagnostics import compute_lambda_msr, compute_q_parameter
    >>> import numpy as np
    >>>
    >>> # Convert JAX arrays to NumPy for diagnostics
    >>> positions_np = np.array(cluster.positions)
    >>> masses_np = np.array(cluster.masses)
    >>>
    >>> # Compute mass segregation
    >>> lam, err = compute_lambda_msr(positions_np, masses_np, N_massive=20)
    >>> print(f"Λ_MSR = {lam:.2f} ± {err:.2f}")
    >>>
    >>> # Compute substructure
    >>> Q = compute_q_parameter(positions_np)
    >>> print(f"Q = {Q:.3f}")

References:
    Allison et al. (2009), ApJ 700, L99 - Λ_MSR metric
    Cartwright & Whitworth (2004), MNRAS 348, 589 - Q parameter
    Küpper et al. (2011), MNRAS 417, 2300 - Azimuthal variation
"""

from progenax.diagnostics.mass_segregation import compute_lambda_msr
from progenax.diagnostics.mst import lambda_msr, mst_edges, mst_length, q_parameter
from progenax.diagnostics.segregation import radial_concentration
from progenax.diagnostics.substructure import (
    compute_azimuthal_variation,
    compute_q_parameter,
)

__all__ = [
    # Exact MST statistics in JAX (differentiable away from edge ties)
    "mst_edges",
    "mst_length",
    "q_parameter",
    "lambda_msr",
    "compute_lambda_msr",
    "compute_q_parameter",
    "compute_azimuthal_variation",
    "radial_concentration",
]
