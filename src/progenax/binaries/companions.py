"""Companion/orbit layer for `build_binary_cluster` (Batch 4k).

A :class:`CompanionModel` is the single owner of the binary statistics: given
primary masses it decides multiplicity (f_b -> is_binary) and samples the
companion properties (q -> m2, P -> a, e, isotropic orientation), all keyed on the
primary masses. Folding multiplicity in here (rather than a separate
``binary_fraction`` arg) keeps the model internally consistent — for Moe+2017,
f_b(m1) is *part of* the model, set by the very IMF masses we pull.

Two implementations:

- :class:`IndependentCompanions` — versatile marginals (any f_b x q x P x e);
  reproduces the period-averaged default used today (and by the *Confidently Wrong*
  mass-function model).
- :class:`MoeCompanions` — faithful Moe & Di Stefano (2017): Moe's own mass-dependent
  f_b plus the joint (P, q, e) interrelation; the *same* q sets m2, so the P-q
  coupling ("Mind your Ps and Qs") shows up self-consistently in the secondaries.

Both reuse `period_to_semimajor_axis` and `sample_isotropic_orientations`.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from .kepler_period import period_to_semimajor_axis
from .orientation import sample_isotropic_orientations


class CompanionElements(NamedTuple):
    """Per-system companion mass + relative-orbit elements (singles: m2=0, a sanitized).

    Plugs directly into `resolve_binary_components(..., a, e, inc, Omega, omega, M_anom)`.
    m2 uses the same mass unit as the primary input (M_sun at the companion
    sampling boundary); a uses the length unit implied by G and the period's
    time conversion. Binary-cluster assembly converts masses to native units.
    """

    m2: Float[Array, "N"]
    a: Float[Array, "N"]
    e: Float[Array, "N"]
    inc: Float[Array, "N"]
    Omega: Float[Array, "N"]
    omega: Float[Array, "N"]
    M_anom: Float[Array, "N"]


def _eval_binary_fraction(bf: Any, m1: Float[Array, "N"]) -> Float[Array, "N"]:
    """Binary fraction f_b(m1) — a callable model, or a scalar constant fraction.

    Dispatch on ``callable`` (not ``isinstance(float)``) so a jnp/traced scalar
    ``f_b`` broadcasts instead of crashing with a cryptic "object is not callable"
    (audit D1). NOTE on gradients: a scalar ``f_b`` feeds only the DISCRETE
    multiplicity draw ``is_binary = u < f_b`` downstream, whose pathwise gradient
    w.r.t. ``f_b`` is exactly zero — inferring ``f_b`` requires a likelihood, not
    a gradient through the sampler.
    """
    if callable(bf):
        return bf(m1)
    return jnp.broadcast_to(jnp.asarray(bf, dtype=m1.dtype), m1.shape)


def _sample_mass_ratio(
    q_dist: Any, key: PRNGKeyArray, m1: Float[Array, "N"]
) -> Float[Array, "N"]:
    """Sample q given primaries (duck-typed dispatch, mirrors BinaryIMF.sample_mass_ratios).

    - mass-dependent (`sample_given_primary`, e.g. StellarCompanionMassRatio) -> q | m1
    - unconditional (`sample(key, n)`, e.g. FlatMassRatio/PowerLaw/Twin) -> q
    - custom callable f(key, m1) -> q
    """
    n = m1.shape[0]
    if hasattr(q_dist, "sample_given_primary"):
        return q_dist.sample_given_primary(key, m1)
    if hasattr(q_dist, "sample"):
        return q_dist.sample(key, n)
    if callable(q_dist):
        return q_dist(key, m1)
    raise TypeError(f"Unsupported mass-ratio distribution: {q_dist!r}")


class IndependentCompanions(eqx.Module):
    """Versatile companion model: independent f_b x q x P x e marginals.

    Multiplicity from `binary_fraction(m1)`; q from `q_distribution` (mass-dependent
    or unconditional); period and eccentricity sampled independently. Reproduces the
    period-averaged default of `build_binary_cluster` today. The mass-ratio is the
    single owner of q -> `m2 = m1 * q` (0 for singles).

    Entropy layout (the equivalence contract): ``split(key, 5)`` ->
    ``[is_binary, q, period, eccentricity, orientation]``.
    """

    binary_fraction: Any
    q_distribution: Any
    period_distribution: Any
    eccentricity_distribution: Any

    def sample(
        self,
        key: PRNGKeyArray,
        m1: Float[Array, "N"],
        *,
        G: float,
        day_in_time_units: float,
    ) -> Tuple[Bool[Array, "N"], CompanionElements]:
        """Draw (is_binary, companion elements) for each primary.

        m1 and returned companion masses use M_sun. G must use the selected
        length/time units per M_sun; binary-cluster wrappers supply this
        conversion. day_in_time_units converts the sampled periods from days.

        Differentiability: the smooth channels (q, P, e) carry pathwise gradients
        at a fixed key, but multiplicity is a DISCRETE draw
        (``is_binary = u < f_b``) with no pathwise derivative w.r.t. the binary
        fraction. For d/d f_b of an expectation use the single-label replacement
        term (``jaxstro.numerics.gradient_estimators.bernoulli_label_surrogate``;
        ``DifferentiableBinaryModel.expectation_surrogate`` wires it up).
        """
        n = m1.shape[0]
        kb = jax.random.split(key, 5)[0]
        f_bin = _eval_binary_fraction(self.binary_fraction, m1)
        is_binary = jax.random.uniform(kb, (n,)) < f_bin
        return is_binary, self._elements(key, m1, is_binary, G, day_in_time_units)

    def _elements(self, key, m1, is_binary, G, day_in_time_units):
        n = m1.shape[0]
        _, kq, kP, ke, ko = jax.random.split(key, 5)
        q = _sample_mass_ratio(self.q_distribution, kq, m1)
        m2 = jnp.where(is_binary, m1 * q, 0.0)
        P_days = self.period_distribution.sample(kP, n)
        a = period_to_semimajor_axis(P_days * day_in_time_units, m1 + m2, G)
        # the eccentricity law sees the drawn companion mass m1 q for every system
        # (singles' elements are unused), so its Roche ceiling is always defined
        e = self.eccentricity_distribution.sample(ke, P_days, m1, m1 * q)
        inc, Omega, omega, M_anom = sample_isotropic_orientations(ko, n)
        return CompanionElements(m2, a, e, inc, Omega, omega, M_anom)

    def sample_given_binary(
        self,
        key: PRNGKeyArray,
        m1: Float[Array, "N"],
        *,
        G: float,
        day_in_time_units: float,
    ) -> CompanionElements:
        """Companion elements for primaries known to have a companion.

        The same draws as ``sample`` with every system a binary (same key
        layout, the multiplicity stream unused). Units as in ``sample``.
        """
        return self._elements(key, m1, jnp.ones(m1.shape, bool), G, day_in_time_units)

    def companion_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability f(m1) that a primary of mass m1 [Msun] has a companion."""
        return _eval_binary_fraction(self.binary_fraction, jnp.asarray(m1))

    def mean_mass_ratio(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Mean mass ratio E[q | m1] of the companion law [dimensionless]."""
        from ..imf.binary.imf import mean_mass_ratio

        return mean_mass_ratio(self.q_distribution, jnp.asarray(m1))


class MoeCompanions(eqx.Module):
    """Faithful Moe & Di Stefano (2017) companion model — the P-q-e interrelation.

    Stellar companions only (m2 >= 0.08 Msun). For M1 >= 0.8 Msun: Moe & Di Stefano's
    Table 13 multiplicity and joint (P, q, e) law (`logP ~ MoePeriod(M1)`,
    `q ~ MoeDiStefano2017Full(M1,P)`, `e ~ MoeEccentricity(P,M1)`), O-star values
    held above 28 Msun. Below 0.8 Msun: Duchene & Kraus (2013) M-dwarf and
    very-low-mass statistics, bridged to Moe & Di Stefano by a mixture linear in
    log M1 (:class:`progenax.imf.binary.stellar_companions.StellarCompanionJoint`).
    The same q sets ``m2 = m1 * q`` (self-consistent), so short-period binaries
    carry larger q than long-period ones.

    Reference: Moe & Di Stefano (2017) ApJS 230, 15; Duchene & Kraus (2013) ARA&A 51.
    """

    q_min: float = 0.1

    def _joint(self):
        # Lazy imf import (imf -> binaries is lazy elsewhere; keep this import-cycle-safe).
        from ..imf.binary import MoeDiStefano2017Full, MoePeriod
        from ..imf.binary.stellar_companions import StellarCompanionJoint
        from .eccentricity import MoeEccentricity

        return StellarCompanionJoint(
            period=MoePeriod(),
            massratio=MoeDiStefano2017Full(q_min=self.q_min),
            eccentricity=MoeEccentricity(),
        )

    def sample(
        self,
        key: PRNGKeyArray,
        m1: Float[Array, "N"],
        *,
        G: float,
        day_in_time_units: float,
    ) -> Tuple[Bool[Array, "N"], CompanionElements]:
        """Draw (is_binary, correlated Moe companion elements) per primary.

        m1 and returned companion masses use M_sun for the empirical mass
        relations. G must use the selected length/time units per M_sun;
        binary-cluster wrappers supply this conversion. day_in_time_units
        converts sampled periods from days.

        Differentiability: the correlated (P, q, e) channels carry pathwise
        gradients at a fixed key, but multiplicity is a DISCRETE draw
        (``is_binary = u < f_b``) whose gradient w.r.t. the binary fraction is
        exactly zero — infer ``f_b`` via a likelihood, not through this sampler.
        """
        n = m1.shape[0]
        kb = jax.random.split(key, 3)[0]
        f_bin = self._joint().binary_probability(m1)
        is_binary = jax.random.uniform(kb, (n,)) < f_bin
        return is_binary, self._elements(key, m1, is_binary, G, day_in_time_units)

    def _elements(self, key, m1, is_binary, G, day_in_time_units):
        n = m1.shape[0]
        _, kj, ko = jax.random.split(key, 3)
        P_days, q, e = self._joint().sample(kj, m1)
        m2 = jnp.where(is_binary, m1 * q, 0.0)
        a = period_to_semimajor_axis(P_days * day_in_time_units, m1 + m2, G)
        inc, Omega, omega, M_anom = sample_isotropic_orientations(ko, n)
        return CompanionElements(m2, a, e, inc, Omega, omega, M_anom)

    def sample_given_binary(
        self,
        key: PRNGKeyArray,
        m1: Float[Array, "N"],
        *,
        G: float,
        day_in_time_units: float,
    ) -> CompanionElements:
        """Correlated (P, q, e) companion elements for primaries known to have a
        stellar companion: the same draws as ``sample`` with every system a binary
        (same key layout, the multiplicity stream unused). Units as in ``sample``.
        """
        return self._elements(key, m1, jnp.ones(m1.shape, bool), G, day_in_time_units)

    def companion_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability f(m1) of a stellar companion for primaries m1 [Msun]."""
        return self._joint().binary_probability(jnp.asarray(m1))

    def mean_mass_ratio(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Mean mass ratio E[q | m1] of the joint law (exact to rounding)."""
        return self._joint().mean_q(jnp.asarray(m1))


__all__ = ["CompanionElements", "IndependentCompanions", "MoeCompanions"]
