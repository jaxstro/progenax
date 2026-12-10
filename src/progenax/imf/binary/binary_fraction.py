"""Binary-fraction models (split from binary.py)."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from .moe_di_stefano import _MASS_NODES_LOG, _MULTIPLICITY_FRACTION

# =============================================================================
# Binary Fraction Models
# =============================================================================


class ConstantBinaryFraction(eqx.Module):
    """Constant binary fraction independent of mass.

    Reference:
        Raghavan et al. (2010) ApJS 190, 1
        Overall multiplicity fraction ~46% for solar-type stars.

    Parameters:
        f_bin: Binary fraction (default: 0.5)
    """

    f_bin: float = 0.5

    def __call__(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return binary fraction (constant)."""
        return jnp.full_like(m, self.f_bin)

    def probability(self, masses, radii=None):
        """BinaryFractionModel protocol: f_bin(masses) (radii ignored)."""
        return self(masses)


class MassDependentBinaryFraction(eqx.Module):
    """Probability that a primary has at least one stellar companion, f(M1).

    For M1 >= 0.8 Msun: Moe & Di Stefano (2017) ApJS 230, 15, Table 13 (p. 52),
    f = 1 - F_{n=0;q>0.1} = 0.40, 0.59, 0.76, 0.84, 0.94 for the solar-type,
    A/late-B, mid-B, early-B and O-type bins, placed at the masses where the authors
    evaluate their fits (M1 = 1, 3.5, 7, 12, 28 Msun, p. 35) and linear in log10 M1
    between them. Above 28 Msun the O-star value holds (one O-type population with
    no measured mass trend; Sana et al. 2012 find the same above 15 Msun).

    Below 0.8 Msun (outside Moe & Di Stefano): Duchene & Kraus (2013) ARA&A 51,
    Table 1 multiplicity fractions, 0.22 below 0.1 Msun and 0.26 for
    0.1-0.5 Msun; 0.44 for 0.5-0.8 Msun (their 0.7-1.3 Msun value). This branch is
    provisional: the low-mass model is being rebuilt from Duchene & Kraus with
    stellar companions only.

    These are multiplicity fractions (one or more companions), not the total
    companion frequency, which exceeds 1 for O stars. One companion per primary is
    drawn; higher-order multiples are not modelled.
    """

    def __call__(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return the multiplicity fraction at primary mass m [Msun]."""
        m = jnp.asarray(m)
        moe = jnp.interp(jnp.log10(m), _MASS_NODES_LOG, _MULTIPLICITY_FRACTION)
        low = jnp.where(m < 0.1, 0.22, jnp.where(m < 0.5, 0.26, 0.44))
        return jnp.where(m < 0.8, low, moe)

    def probability(self, masses, radii=None):
        """BinaryFractionModel protocol: f_bin(masses) (radii ignored)."""
        return self(masses)
