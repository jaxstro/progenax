"""Binary-fraction models (split from binary.py)."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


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
    """Probability that a primary of mass M1 [Msun] has a stellar companion, f(M1).

    Stellar means m2 >= 0.08 Msun with 0.2 < log P [d] < 8. For M1 >= 0.8 Msun this is
    Moe & Di Stefano (2017) ApJS 230, 15, Table 13, f = 1 - F_{n=0;q>0.1} = 0.40,
    0.59, 0.76, 0.84, 0.94 at the authors' evaluation masses M1 = 1, 3.5, 7, 12,
    28 Msun (p. 35), linear in log10 M1 between them, the O-star value held above
    28 Msun. Below 0.8 Msun it is Duchene & Kraus (2013) ARA&A 51, Table 1,
    keeping only companions above 0.08 Msun (it falls to 0 at M1 = 0.08 Msun),
    bridged to Moe & Di Stefano; see
    :class:`progenax.imf.binary.stellar_companions.StellarCompanionJoint`.

    These are multiplicity fractions (one or more companions), not the total
    companion frequency, which exceeds 1 for O stars. One companion per primary is
    drawn; higher-order multiples are not modelled.
    """

    def __call__(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Return f at primary mass(es) m [Msun]."""
        from .moe_di_stefano import MoeDiStefano2017Full, MoePeriod
        from .stellar_companions import StellarCompanionJoint

        m = jnp.asarray(m)
        joint = StellarCompanionJoint(MoePeriod(), MoeDiStefano2017Full(), None)
        return joint.binary_probability(m.reshape(-1)).reshape(m.shape)

    def probability(self, masses, radii=None):
        """BinaryFractionModel protocol: f_bin(masses) (radii ignored)."""
        return self(masses)
