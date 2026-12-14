"""Binary IMF class (split from binary.py)."""

from __future__ import annotations

from typing import Callable, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from ...numerics import ln_mass_expectation, power_integral_stable
from ..base import BaseIMF
from .binary_fraction import (
    ConstantBinaryFraction,
    MassDependentBinaryFraction,
)
from .mass_ratio import (
    FlatMassRatio,
    MassRatioProtocol,
    PowerLawMassRatio,
    TwinPeakedMassRatio,
)
from .stellar_companions import COMPANION_LAW_MASS_BREAKS, StellarCompanionMassRatio

# Type aliases
BinaryFractionCallable = Callable[[Float[Array, "..."]], Float[Array, "..."]]
MassRatioSamplerCallable = Callable[
    [PRNGKeyArray, Float[Array, "n"]], Float[Array, "n"]
]


def mean_mass_ratio(q_dist, m: Float[Array, "K"]) -> Float[Array, "K"]:
    """Mean mass ratio E[q | m1] of a mass-ratio law at primary masses m [Msun]."""
    m = jnp.asarray(m)
    if isinstance(q_dist, PowerLawMassRatio):
        # E[q] = int q^(gamma+1) dq / int q^gamma dq. The stable integral carries the
        # logarithmic gamma=-2 and gamma=-1 limits. At q_min=0 the distribution
        # requires gamma>-1 and the ratio is (gamma+1)/(gamma+2); both masked
        # branches stay finite.
        positive_cutoff = q_dist.q_min > 0.0
        safe_q_min = jnp.where(positive_cutoff, q_dist.q_min, 0.5)
        numerator = power_integral_stable(safe_q_min, 1.0, q_dist.gamma + 2.0)
        denominator = power_integral_stable(safe_q_min, 1.0, q_dist.gamma + 1.0)
        zero_cutoff_gamma = jnp.where(positive_cutoff, 0.0, q_dist.gamma)
        mean = jnp.where(
            positive_cutoff,
            numerator / denominator,
            (zero_cutoff_gamma + 1.0) / (zero_cutoff_gamma + 2.0),
        )
        return jnp.full_like(m, mean)
    if isinstance(q_dist, FlatMassRatio):
        return jnp.full_like(m, 0.5 * (1.0 + q_dist.q_min))
    if hasattr(q_dist, "mean_given_primary"):
        # Exact E[q | m1] on each primary's own support [q_lo(m1), 1].
        return q_dist.mean_given_primary(m)
    if hasattr(q_dist, "ppf"):
        # E[q] = int_0^1 F^{-1}(u) du (Gauss-Legendre, 128 nodes).
        x, w = np.polynomial.legendre.leggauss(128)
        mean = 0.5 * jnp.sum(jnp.asarray(w) * q_dist.ppf(0.5 * (jnp.asarray(x) + 1.0)))
        return jnp.full_like(m, mean)
    raise NotImplementedError(
        "mean_mass_ratio needs a mass-ratio law with ppf or mean_given_primary"
    )


# =============================================================================
# Binary IMF Class
# =============================================================================


class BinaryIMF(eqx.Module):
    """Initial Mass Function for binary star populations.

    Combines a primary-mass IMF with a mass-ratio distribution and
    binary fraction model to generate complete binary populations.

    Default Configuration (Moe & Di Stefano 2017):
        - Mass-ratio distribution: StellarCompanionMassRatio, the period-integrated
          q | M1 of stellar companions (m2 >= 0.08 Msun)
        - Binary fraction: MassDependentBinaryFraction, the probability of such a companion

    Both are marginals of one joint law, StellarCompanionJoint: Moe & Di Stefano
    (2017) ApJS 230, 15 for M1 >= 0.8 Msun, Duchene & Kraus (2013) ARA&A 51 below,
    O-star statistics held above 28 Msun.

    Reference:
        Kroupa (1995) MNRAS 277, 1491 - IMF-consistent binary populations
        Moe & Di Stefano (2017) ApJS 230, 15 - Modern comprehensive model
        Raghavan et al. (2010) ApJS 190, 1 - Solar-type binary statistics
        Sana et al. (2012) Science 337, 444 - O-star binary statistics

    Parameters:
        primary_imf: IMF for primary stars (must implement BaseIMF interface)
        q_distribution: Mass-ratio distribution. Options:
            - StellarCompanionMassRatio() [DEFAULT] - q | M1 from the joint law above
            - FlatMassRatio() - Uniform q ∈ [q_min, 1]
            - PowerLawMassRatio(gamma) - p(q) ∝ q^γ
            - TwinPeakedMassRatio() - Flat + Gaussian twin peak
            - Custom callable: f(key, m1) -> q array
        binary_fraction: Binary fraction model. Options:
            - MassDependentBinaryFraction() [DEFAULT] - stellar-companion probability
            - ConstantBinaryFraction(f_bin) - Constant fraction
            - float - Shorthand for ConstantBinaryFraction
            - Custom callable: f(m) -> f_bin array

    Examples:
        >>> from progenax.imf import PowerLawIMF
        >>> from progenax.imf.binary import BinaryIMF
        >>>
        >>> # Default: stellar companions, Moe & Di Stefano (2017) + Duchene & Kraus (2013)
        >>> imf = BinaryIMF(primary_imf=PowerLawIMF.kroupa())
        >>> # Equivalent to:
        >>> # imf = BinaryIMF(
        >>> #     primary_imf=PowerLawIMF.kroupa(),
        >>> #     q_distribution=StellarCompanionMassRatio(),
        >>> #     binary_fraction=MassDependentBinaryFraction(),
        >>> # )
        >>>
        >>> # Simple constant binary fraction
        >>> imf = BinaryIMF(
        ...     primary_imf=PowerLawIMF.kroupa(),
        ...     binary_fraction=0.5,  # 50% binaries
        ... )
        >>>
        >>> # Custom mass-ratio sampler
        >>> def my_q_sampler(key, m1):
        ...     # Custom logic: q depends on m1
        ...     return jax.random.uniform(key, m1.shape, minval=0.3, maxval=1.0)
        >>> imf = BinaryIMF(
        ...     primary_imf=PowerLawIMF.kroupa(),
        ...     q_distribution=my_q_sampler,
        ... )
        >>>
        >>> # Custom binary fraction function
        >>> def my_f_bin(m):
        ...     # Custom: 40% for low mass, 80% for high mass
        ...     return jnp.where(m < 1.0, 0.4, 0.8)
        >>> imf = BinaryIMF(
        ...     primary_imf=PowerLawIMF.kroupa(),
        ...     binary_fraction=my_f_bin,
        ... )
    """

    primary_imf: BaseIMF
    q_distribution: Union[
        MassRatioProtocol,
        StellarCompanionMassRatio,
        MassRatioSamplerCallable,
        None,
    ] = None
    binary_fraction: Union[
        ConstantBinaryFraction,
        MassDependentBinaryFraction,
        BinaryFractionCallable,
        float,
        None,
    ] = None

    def _get_q_distribution(
        self,
    ) -> Union[MassRatioProtocol, StellarCompanionMassRatio, MassRatioSamplerCallable]:
        """Get mass-ratio distribution, defaulting to StellarCompanionMassRatio."""
        if self.q_distribution is None:
            return StellarCompanionMassRatio()
        return self.q_distribution

    def _get_binary_fraction_model(
        self,
    ) -> Union[
        ConstantBinaryFraction,
        MassDependentBinaryFraction,
        BinaryFractionCallable,
        float,
    ]:
        """Get binary fraction model, defaulting to MassDependentBinaryFraction."""
        if self.binary_fraction is None:
            return MassDependentBinaryFraction()
        return self.binary_fraction

    def _get_binary_fraction(self, m: Float[Array, "..."]) -> Float[Array, "..."]:
        """Get binary fraction for given masses."""
        f_bin_model = self._get_binary_fraction_model()
        if isinstance(f_bin_model, float):
            return jnp.full_like(m, f_bin_model)
        return f_bin_model(m)

    def sample_primaries(self, key: PRNGKeyArray, n: int) -> Float[Array, "n"]:
        """Sample n primary masses from the IMF."""
        return self.primary_imf.sample(key, n)

    def sample_mass_ratios(
        self, key: PRNGKeyArray, m1: Float[Array, "n"]
    ) -> Float[Array, "n"]:
        """Sample mass ratios given primary masses.

        For StellarCompanionMassRatio, the distribution depends on primary mass.
        For other distributions, it's independent.
        For custom callables, passes (key, m1) directly.
        """
        n = m1.shape[0]
        q_dist = self._get_q_distribution()

        # Check if it's a callable (custom sampler)
        if callable(q_dist) and not isinstance(
            q_dist,
            (
                StellarCompanionMassRatio,
                FlatMassRatio,
                PowerLawMassRatio,
                TwinPeakedMassRatio,
            ),
        ):
            return q_dist(key, m1)
        elif isinstance(q_dist, StellarCompanionMassRatio):
            return q_dist.sample_given_primary(key, m1)
        else:
            return q_dist.sample(key, n)

    def sample_systems(
        self, key: PRNGKeyArray, n: int
    ) -> Tuple[Float[Array, "n"], Float[Array, "n"], Bool[Array, "n"]]:
        """Sample n stellar systems (singles + binaries).

        Returns:
            Tuple of:
                - m1: Primary masses (n,)
                - m2: Secondary masses (n,) - 0 for single stars
                - is_binary: Boolean mask (n,) - True for binaries
        """
        key1, key2, key3 = jax.random.split(key, 3)

        # Sample primary masses
        m1 = self.sample_primaries(key1, n)

        # Decide which are binaries
        f_bin = self._get_binary_fraction(m1)
        is_binary = jax.random.uniform(key2, (n,)) < f_bin

        # Sample mass ratios
        q = self.sample_mass_ratios(key3, m1)

        # Compute secondary masses (0 for singles)
        m2 = jnp.where(is_binary, m1 * q, 0.0)

        return m1, m2, is_binary

    def sample_all_masses(
        self, key: PRNGKeyArray, n: int
    ) -> Tuple[Float[Array, "..."], Bool[Array, "n"]]:
        """Sample n systems and return all stellar masses.

        Returns:
            Tuple of:
                - masses: All stellar masses (flattened, primaries + secondaries)
                - is_binary: Boolean mask indicating which systems were binaries

        Note: The returned masses array has length n + n_binary where
        n_binary is the number of binary systems.
        """
        m1, m2, is_binary = self.sample_systems(key, n)

        # Concatenate primary and secondary masses
        # Filter out m2 = 0 (singles)
        all_masses = jnp.concatenate([m1, m2[is_binary]])

        return all_masses, is_binary

    def _imf_expectation(self, g) -> Float[Array, ""]:
        """E[g(m1)] over the primary IMF, Gauss-Legendre in ln m on panels.

        ``g`` maps a 1-D array of masses [Msun] to values of the same shape. Panels
        are split at the IMF's own breaks and at every mass where the stellar-
        companion law has a kink (its table nodes, the 0.8 Msun bridge edge and the
        0.08 Msun companion floor), so the rule converges to rounding.
        """
        imf = self.primary_imf
        if not (jnp.isfinite(imf.m_max) and imf.m_min > 0):
            raise ValueError("IMF expectations need a finite mass range with m_min > 0")
        breaks = (
            tuple(getattr(imf, "mass_breaks", ()))
            + tuple(getattr(imf, "breakpoints", ()))
            + COMPANION_LAW_MASS_BREAKS
        )

        def g_flat(m):
            return g(m.ravel()).reshape(m.shape)

        # 256 uniform panels plus the breaks. With the Moe & Di Stefano fit law
        # (d36e58f4) the mean system mass over Kroupa primaries moves by 9e-12
        # relative from 16 to 64 panels, 2.9e-14 from 64 to 256 and 8e-16 from 256
        # to 1024 (measured 2026-12-14).
        return ln_mass_expectation(
            lambda m: jnp.exp(imf.logpdf(m)),
            g_flat,
            imf.m_min,
            imf.m_max,
            breaks,
            n_panels=256,
        )

    def _mean_q(self, m: Float[Array, "K"]) -> Float[Array, "K"]:
        """Mean mass ratio E[q | m1] of the companion law at primary masses m [Msun]."""
        return mean_mass_ratio(self._get_q_distribution(), m)

    def mean_system_mass(self) -> Float[Array, ""]:
        """Expected total mass per system [Msun].

        E[M_tot] = E[M1] + E[f(M1) M1 E[q | M1]], the second term integrated over the
        primary IMF. For a constant binary fraction and a mass-independent q law this
        is E[M1] (1 + f E[q]), using the IMF's own analytic mean.
        """
        mean_m1 = self.primary_imf.mean_mass()
        f_model = self._get_binary_fraction_model()
        q_dist = self._get_q_distribution()
        constant_f = isinstance(f_model, (float, ConstantBinaryFraction))
        if constant_f and not hasattr(q_dist, "pdf_given_primary"):
            f = f_model if isinstance(f_model, float) else f_model.f_bin
            return mean_m1 * (1.0 + f * self._mean_q(jnp.ones(1))[0])
        companion = self._imf_expectation(
            lambda m: self._get_binary_fraction(m) * m * self._mean_q(m)
        )
        return mean_m1 + companion

    def binary_fraction_overall(self) -> Float[Array, ""]:
        """IMF-weighted fraction of primaries with a companion, E[f(M1)]."""
        f_model = self._get_binary_fraction_model()
        if isinstance(f_model, float):
            return jnp.asarray(f_model)
        if isinstance(f_model, ConstantBinaryFraction):
            return jnp.asarray(f_model.f_bin)
        return self._imf_expectation(self._get_binary_fraction)

    # =========================================================================
    # Factory Methods
    # =========================================================================

    @classmethod
    def moe2017(cls, primary_imf: BaseIMF) -> "BinaryIMF":
        """Create BinaryIMF with the stellar-companion law (the default, made explicit).

        Moe & Di Stefano (2017) ApJS 230, 15 for M1 >= 0.8 Msun, Duchene & Kraus
        (2013) ARA&A 51 below, companions m2 >= 0.08 Msun only; see
        :class:`progenax.imf.binary.StellarCompanionJoint`.

        Args:
            primary_imf: IMF for primary stars

        Returns:
            BinaryIMF with mass-dependent q and f_bin
        """
        return cls(
            primary_imf=primary_imf,
            q_distribution=StellarCompanionMassRatio(),
            binary_fraction=MassDependentBinaryFraction(),
        )

    @classmethod
    def simple(
        cls,
        primary_imf: BaseIMF,
        binary_fraction: float = 0.5,
        q_min: float = 0.1,
    ) -> "BinaryIMF":
        """Create BinaryIMF with simple constant parameters.

        Good for quick tests or when detailed binary statistics aren't needed.

        Reference:
            Raghavan et al. (2010) ApJS 190, 1 - f_bin ≈ 0.46 for FGK stars
            Duchêne & Kraus (2013) ARA&A 51, 269 - General review

        Args:
            primary_imf: IMF for primary stars
            binary_fraction: Constant binary fraction (default: 0.5)
            q_min: Minimum mass ratio (default: 0.1)

        Returns:
            BinaryIMF with flat q distribution and constant f_bin
        """
        return cls(
            primary_imf=primary_imf,
            q_distribution=FlatMassRatio(q_min=q_min),
            binary_fraction=binary_fraction,
        )

    @classmethod
    def massive_stars(
        cls,
        primary_imf: BaseIMF,
        gamma: float = -0.1,
        binary_fraction: float = 0.69,
    ) -> "BinaryIMF":
        """Create BinaryIMF tuned for massive star populations.

        Reference:
            Sana et al. (2012) Science 337, 444
            "Binary Interaction Dominates the Evolution of Massive Stars"
            O-stars: f_bin ≈ 0.69, γ ≈ -0.1 (slight preference for unequal)

        Args:
            primary_imf: IMF for primary stars
            gamma: Power-law exponent for q distribution (default: -0.1, Sana 2012 κ=-0.1)
            binary_fraction: Binary fraction (default: 0.69, Sana 2012 intrinsic f_bin=0.69±0.09)

        Returns:
            BinaryIMF configured for OB star populations
        """
        return cls(
            primary_imf=primary_imf,
            q_distribution=PowerLawMassRatio(gamma=gamma, q_min=0.1),
            binary_fraction=binary_fraction,
        )
