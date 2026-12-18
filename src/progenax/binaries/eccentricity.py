"""Binary orbital-eccentricity distributions.

Every law samples one eccentricity per orbit from ``sample(key, periods, m1, m2)``:
periods in days, primary and companion masses in Msun.

- :class:`ThermalEccentricity` — f(e) = 2e up to each pair's Roche-lobe ceiling.
- :class:`UniformEccentricity` — uniform on [e_min, e_max].
- :class:`LogisticThermalEccentricity` — circular→thermal blend in period, up to the
  Roche-lobe ceiling.
- :class:`MoeEccentricity` — Moe & Di Stefano (2017) e^η(logP, M1) up to their Eq. 3.

The Roche-lobe ceiling of a pair (:func:`roche_eccentricity_ceiling`) is the largest
eccentricity at which neither star overfills its Roche lobe at pericentre: with
separation a(1 - e) there, star i fills its lobe when R_i = r_L(q_i) a (1 - e), where
r_L is Eggleton's (1983) lobe radius and q_i = M_i / M_other. Radii are the ZAMS
radii the cluster builders assign (:func:`progenax.zams_radius`).

References:
    Ambartsumian (1937); Jeans (1919); Heggie (1975) MNRAS 173, 729 — thermal f(e)=2e.
    Eggleton (1983) ApJ 268, 368, Eq. 2 — Roche-lobe radius.
    Duquennoy & Mayor (1991) A&A 248, 485 §6.1/§7.2 — P<10d circular, P>1000d thermal,
        circularization period P_circ ≈ 11.6 d.
    Moe & Di Stefano (2017) ApJS 230, 15 — period-dependent eccentricity statistics.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.constants import GM_SUN_CGS, RSUN_CM
from jaxtyping import Array, Float, PRNGKeyArray

from ..stellar import zams_radius

# provenance: IAU day = 86400 s (SI definition).
_DAY_S = 86400.0


def eggleton_roche_lobe_radius(q: Float[Array, "..."]) -> Float[Array, "..."]:
    """Roche-lobe volume radius in units of the separation (Eggleton 1983 Eq. 2).

        r_L(q) = 0.49 q^(2/3) / (0.6 q^(2/3) + ln(1 + q^(1/3))),   0 < q < inf,

    where q = M_star / M_companion is the mass ratio of the star whose lobe is
    measured. Within 1% of Eggleton's integrated lobe volumes for all q
    (r_L(1) = 0.3789 vs 0.3799 integrated; r_L(inf) = 0.8167 vs 0.8149).
    """
    q13 = jnp.cbrt(q)
    q23 = q13 * q13
    return 0.49 * q23 / (0.6 * q23 + jnp.log1p(q13))


def roche_eccentricity_ceiling(
    periods: Float[Array, "N"],
    m1: Float[Array, "N"],
    m2: Float[Array, "N"],
) -> Float[Array, "N"]:
    """Largest eccentricity at which neither star overfills its Roche lobe at pericentre.

        e_max = 1 - max_i R_i / (r_L(q_i) a),   q_1 = m1/m2,  q_2 = m2/m1,

    with a from Kepler's third law, a^3 = G (m1 + m2) P^2 / (4 pi^2), and R_i the
    Tout et al. (1996) ZAMS radii (:func:`progenax.zams_radius`, the radii the
    builders assign). Eggleton's r_L is the lobe of a circular, synchronous orbit;
    here it is applied at the pericentre separation a (1 - e).

    A value <= 0 means the pair overfills a lobe even on a circular orbit: no
    detached orbit of that period exists, and the laws return e = 0 for it.

    Args:
        periods: Orbital periods [days].
        m1, m2: Primary and companion masses [Msun], both > 0.

    Returns:
        e_max, dimensionless, < 1.
    """
    P_s = periods * _DAY_S
    a_cm = jnp.cbrt(GM_SUN_CGS * (m1 + m2) * P_s * P_s / (4.0 * jnp.pi**2))
    a = a_cm / RSUN_CM
    fill1 = zams_radius(m1) / (eggleton_roche_lobe_radius(m1 / m2) * a)
    fill2 = zams_radius(m2) / (eggleton_roche_lobe_radius(m2 / m1) * a)
    return 1.0 - jnp.maximum(fill1, fill2)


class ThermalEccentricity(eqx.Module):
    """Thermal eccentricity distribution f(e) = 2e up to each pair's Roche ceiling.

    Energy equipartition in a dynamically relaxed population gives f(e) = 2e on
    [0, 1]. Orbits with a(1 - e) small enough that a star overfills its Roche lobe
    at pericentre are not detached binaries, so the law is truncated at the
    pair's ceiling e_max(P, m1, m2) (:func:`roche_eccentricity_ceiling`):

        f(e) = 2e / e_max^2 on [0, e_max],   F(e) = (e / e_max)^2,   e = e_max sqrt(u).

    A pair with e_max <= 0 overfills a lobe even when circular; it is given e = 0.

    Reference:
        Heggie (1975) MNRAS 173, 729; Jeans (1919) "Problems of Cosmogony and
        Stellar Dynamics" — f(e) = 2e. Eggleton (1983) ApJ 268, 368 — r_L(q).
    """

    def e_max(self, periods, m1, m2) -> Float[Array, "N"]:
        """Roche-lobe ceiling e_max(P, m1, m2) (:func:`roche_eccentricity_ceiling`)."""
        return roche_eccentricity_ceiling(periods, m1, m2)

    def sample(
        self,
        key: PRNGKeyArray,
        periods: Float[Array, "N"],
        m1: Float[Array, "N"],
        m2: Float[Array, "N"],
    ) -> Float[Array, "N"]:
        """One eccentricity per orbit (periods [days], masses [Msun])."""
        u = jax.random.uniform(key, jnp.shape(periods))
        return self.ppf(u, periods, m1, m2)

    def pdf(self, e, periods, m1, m2) -> Float[Array, "..."]:
        """p(e | P, m1, m2) = 2e / e_max^2 on [0, e_max], elementwise.

        A pair with e_max <= 0 has an atom at e = 0; the density is 0 there."""
        cap = self.e_max(periods, m1, m2)
        active = cap > 0.0
        safe = jnp.where(active, cap, 1.0)
        in_range = active & (e >= 0.0) & (e <= cap)
        return jnp.where(in_range, 2.0 * e / safe**2, 0.0)

    def cdf(self, e, periods, m1, m2) -> Float[Array, "..."]:
        """F(e | P, m1, m2) = (e / e_max)^2 on [0, e_max], 0 below and 1 above."""
        cap = self.e_max(periods, m1, m2)
        active = cap > 0.0
        safe = jnp.where(active, cap, 1.0)
        inside = (e / safe) ** 2
        return jnp.where(e < 0.0, 0.0, jnp.where(active & (e < cap), inside, 1.0))

    def ppf(self, u, periods, m1, m2) -> Float[Array, "..."]:
        """Inverse CDF e = e_max sqrt(u); 0 for a pair with e_max <= 0.

        Derivatives in (P, m1, m2) are exact; de/du = e_max/(2 sqrt(u)) is infinite at
        u = 0, as it is for the distribution."""
        cap = self.e_max(periods, m1, m2)
        return jnp.where(cap > 0.0, cap * jnp.sqrt(u), 0.0)


class UniformEccentricity(eqx.Module):
    """Uniform eccentricity distribution.

    Simple uniform distribution, useful for circular-dominated populations.

    Parameters:
        e_min: Minimum eccentricity (default: 0.0)
        e_max: Maximum eccentricity (default: 0.9)
    """

    e_min: float = 0.0
    e_max: float = 0.9

    def sample(
        self,
        key: PRNGKeyArray,
        periods: Float[Array, "N"],
        m1: Float[Array, "N"] | None = None,
        m2: Float[Array, "N"] | None = None,
    ) -> Float[Array, "N"]:
        """One eccentricity per orbit, uniform on [e_min, e_max]; independent of the
        period and the masses (accepted for the common law interface)."""
        u = jax.random.uniform(key, jnp.shape(periods))
        return self.e_min + u * (self.e_max - self.e_min)

    def pdf(self, e: Float[Array, "..."]) -> Float[Array, "..."]:
        """Uniform PDF."""
        in_range = (e >= self.e_min) & (e <= self.e_max)
        return jnp.where(in_range, 1.0 / (self.e_max - self.e_min), 0.0)

    def cdf(self, e: Float[Array, "..."]) -> Float[Array, "..."]:
        """Uniform CDF."""
        cdf_val = (e - self.e_min) / (self.e_max - self.e_min)
        return jnp.clip(cdf_val, 0.0, 1.0)

    def ppf(self, u: Float[Array, "..."]) -> Float[Array, "..."]:
        """Inverse CDF."""
        return self.e_min + u * (self.e_max - self.e_min)


class LogisticThermalEccentricity(eqx.Module):
    """Smooth circular->thermal eccentricity heuristic (period-conditional).

    A differentiable heuristic that scales a thermal f(e)=2e distribution from
    near-circular at short P to fully thermal at long P, via a logistic blend in
    log10(P), up to each pair's Roche-lobe ceiling (:func:`roche_eccentricity_ceiling`):

        e = blend(P) * e_max(P, m1, m2) * sqrt(u),   u ~ U(0, 1).

    This captures the QUALITATIVE three-period structure of solar-type
    eccentricities measured by Duquennoy & Mayor (1991) (§6.1/§7.2): P < ~10 d
    tidally circularized (e ~ 0; their circularization period P_circ ~ 11.6 d),
    P > ~1000 d approaching thermal f(e)=2e (Ambartsumian 1937), with a smooth
    transition between. The logistic midpoint defaults to the geometric mean of
    P_circ=10 d and P_thermal=1000 d (log10 P = 2.0). A pair with e_max <= 0
    overfills a Roche lobe even when circular and is given e = 0.

    It is NOT Moe & Di Stefano's (2017) f(e) ∝ e^η(P, M1) law — for that, use
    :class:`MoeEccentricity`. This class is a smooth, mass-independent surrogate
    motivated by the tidal-circularization physics (Zahn 1977); the masses enter
    only through the Roche ceiling.

    References:
        Duquennoy & Mayor (1991) A&A 248, 485 §6.1/§7.2 - three-period e model.
        Ambartsumian (1937); Heggie (1975) MNRAS 173, 729 - thermal f(e)=2e.
        Zahn (1977) A&A 57, 383 - tidal circularization.
        Eggleton (1983) ApJ 268, 368 - Roche-lobe radius.

    Parameters:
        P_circ: Circularization period [days] (default: 10.0; DM91 ~11.6 d)
        P_thermal: Thermalization period [days] (default: 1000.0; DM91 wide onset)
        transition_width: Width of transition region in log10(P) (default: 0.5)
    """

    P_circ: float = 10.0
    P_thermal: float = 1000.0
    transition_width: float = 0.5

    def _blend(self, periods: Float[Array, "N"]) -> Float[Array, "N"]:
        """Logistic blend factor in [0, 1]: ~0 (circular) -> ~1 (thermal)."""
        log_P = jnp.log10(periods)
        log_P_mid = jnp.log10(jnp.sqrt(self.P_circ * self.P_thermal))
        return 1.0 / (1.0 + jnp.exp(-(log_P - log_P_mid) / self.transition_width))

    def _scale(self, periods, m1, m2):
        """Upper end c = blend(P) e_max(P, m1, m2) of the support; <= 0 is circular."""
        return self._blend(periods) * roche_eccentricity_ceiling(periods, m1, m2)

    def sample(
        self,
        key: PRNGKeyArray,
        periods: Float[Array, "N"],
        m1: Float[Array, "N"],
        m2: Float[Array, "N"],
    ) -> Float[Array, "N"]:
        """One eccentricity per orbit (periods [days], masses [Msun])."""
        u = jax.random.uniform(key, jnp.shape(periods))
        c = self._scale(periods, m1, m2)
        return jnp.where(c > 0.0, c * jnp.sqrt(u), 0.0)

    def pdf(self, e, periods, m1, m2) -> Float[Array, "..."]:
        """Conditional pdf p(e | P, m1, m2) = 2e / c^2 on [0, c], c = blend(P) e_max.

        A pair with c <= 0 has an atom at e = 0; the density is 0 there."""
        c = self._scale(periods, m1, m2)
        active = c > 0.0
        safe = jnp.where(active, c, 1.0)
        in_range = active & (e >= 0.0) & (e <= c)
        return jnp.where(in_range, 2.0 * e / safe**2, 0.0)


class MoeEccentricity(eqx.Module):
    """Moe & Di Stefano (2017) eccentricity distribution p(e) ∝ e^η(logP, M1).

    Faithful implementation of Moe & Di Stefano (2017) §9.2 (Figure 36): the
    eccentricity follows a power law p(e) ∝ e^η on 0 <= e <= e_max, with the
    slope η a function of orbital period AND primary mass:

        Eq. 17 (late-type, 0.8 < M1 < 3 Msun):  η = 0.6 - 0.7 / (logP - 0.5)
        Eq. 18 (early-type, M1 > 7 Msun):       η = 0.9 - 0.2 / (logP - 0.5)

    with a linear interpolation in M1 for 3 <= M1 <= 7 Msun. η = 0 is uniform
    and η = 1 is thermal; on [0, c] their means are c/2 and 2c/3. Eqs. 17-18 themselves
    drive short-period (logP ≲ 1) massive binaries to η < 0 (tidal
    circularization); solar-type binaries asymptote to η ≈ 0.5 at long P;
    intermediate-period massive binaries reach η ≈ 0.8 (near-thermal). For short periods where η <= -1 (e^η non-normalizable),
    the orbit is tidally circularized and this returns e = 0 (Moe notes η is "not
    well defined" for logP ≲ 1).

    Sampling uses the inverse CDF e = e_max(P) * u^(1/(η+1)); as η -> -1+ the
    exponent diverges so e -> 0 (circular) by construction.

    The upper limit is the period-dependent Roche-lobe ceiling (their Eq. 3),

        e_max(P) = 1 - (P / 2 days)^(-2/3)   for P > 2 d,

    which keeps both stars below 70% Roche-lobe filling at periastron. It is the
    source's main-sequence population ceiling, not a contact check using individual
    stellar radii (e.g. e_max(10 d) ≈ 0.66, e_max(100 d) ≈ 0.93); P <= 2 d ->
    circular. It is the only ceiling: e_max(P) < 1 for every finite P.

    Fitted range: Eq. 17 to 0.5 < log P < 6, Eq. 18 to 0.5 < log P < 5. They are
    applied over the whole period range of the companion law (log P to 8); Eq. 17
    tends to eta = 0.51 there, consistent with the source's note that eta ~ 0.5 may
    continue to the widest solar-type companions. For early-type primaries the
    source cautions that most companions at log P ~ 6-8 are tertiaries of
    hierarchical triples, whose eccentricities are further limited by dynamical
    stability; triples are not modelled here.

    Reference:
        Moe & Di Stefano (2017) ApJS 230, 15, §9.2 Eqs. 17-18, Eq. 3, Fig. 36.
        Sana et al. (2012) Science 337, 444 - short-period O-star binaries are
            eccentricity-poor; the precise slope is in their supplementary Table S3
            (not reproduced in the held main report).

    """

    def e_max_of_period(
        self,
        periods: Float[Array, "N"],
    ) -> Float[Array, "N"]:
        """Roche-lobe eccentricity ceiling e_max(P) (Moe & Di Stefano 2017 Eq. 3).

        e_max(P) = 1 - (P / 2 days)^(-2/3) for P > 2 d and 0 (circular) for
        P <= 2 d. The masked branch evaluates the power at P = 2 d so the unused
        side stays finite under differentiation.

        Args:
            periods: Orbital periods [days] (shape N,).

        Returns:
            Period-dependent maximum eccentricity (shape N,), in [0, 1).
        """
        wide = periods > 2.0
        P_wide = jnp.where(wide, periods, 2.0)
        return jnp.where(wide, 1.0 - (P_wide / 2.0) ** (-2.0 / 3.0), 0.0)

    def eta(
        self,
        periods: Float[Array, "N"],
        masses: Float[Array, "N"],
    ) -> Float[Array, "N"]:
        """Power-law slope η(logP, M1) (Moe & Di Stefano 2017 Eqs. 17-18).

        Defined for logP > 0.5, where both fits are finite; η -> -inf as
        logP -> 0.5+. At and below logP = 0.5 the fits do not apply and the orbit
        is circular (see :meth:`_is_circular`); η is returned as -inf there.
        """
        log_P = jnp.log10(periods)
        defined = log_P > 0.5
        denom = jnp.where(defined, log_P - 0.5, 1.0)
        eta_late = 0.6 - 0.7 / denom  # Eq. 17 (0.8 < M1 < 3 Msun)
        eta_early = 0.9 - 0.2 / denom  # Eq. 18 (M1 > 7 Msun)
        # Linear interpolation in M1 across 3-7 Msun (w=0 late, w=1 early).
        w = jnp.clip((masses - 3.0) / (7.0 - 3.0), 0.0, 1.0)
        return jnp.where(defined, (1.0 - w) * eta_late + w * eta_early, -jnp.inf)

    def _is_circular(self, eta, cap):
        """Circular orbit: e^η is not normalizable on [0, e_max(P)] (η <= -1, which
        includes logP <= 0.5 where η = -inf), or the Roche ceiling is zero."""
        return ~(eta > -1.0) | ~(cap > 0.0)

    def sample(
        self,
        key: PRNGKeyArray,
        periods: Float[Array, "N"],
        m1: Float[Array, "N"],
        m2: Float[Array, "N"] | None = None,
    ) -> Float[Array, "N"]:
        """Sample e ∝ e^η(logP, M1) on [0, e_max(P)] via inverse-CDF.

        Args:
            key: JAX random key
            periods: Orbital periods [days] (shape N,)
            m1: Primary masses [Msun] (shape N,) — sets η via Eqs. 17-18.
            m2: Companion masses; not used (the ceiling is Moe & Di Stefano's
                population Eq. 3, which depends on P only). Accepted for the common
                law interface.

        Returns:
            Eccentricities (shape N,). η <= -1 (very short P) -> circular (e=0).
        """
        u = jax.random.uniform(key, periods.shape)
        eta = self.eta(periods, m1)
        # F(e) = (e/e_max(P))^(η+1) -> e = e_max(P) u^(1/(η+1)) for η > -1;
        # double-where guards η <= -1 (degenerate -> circular) so neither branch
        # produces NaN. e_max(P) is the Roche-lobe ceiling (Eq. 3).
        e_max_eff = self.e_max_of_period(periods)
        is_circular = self._is_circular(eta, e_max_eff)
        etap1_safe = jnp.where(is_circular, 1.0, eta + 1.0)
        e = e_max_eff * u ** (1.0 / etap1_safe)
        return jnp.where(is_circular, 0.0, e)

    def pdf(
        self,
        e: Float[Array, "..."],
        periods: Float[Array, "N"],
        masses: Float[Array, "N"],
    ) -> Float[Array, "..."]:
        """Conditional pdf p(e | logP, M1) = (η+1) e^η / e_max(P)^(η+1) on [0, e_max(P)].

        Support is the period-dependent Roche ceiling e_max(P) (Eq. 3). Broadcasts e
        against (periods, masses): result[..., i, j] is p(e_j | P_i, M_i).
        Circular branches have a point mass at zero; this continuous-density
        method returns zero there and does not encode that atom.
        """
        eta = self.eta(periods, masses)
        cap = self.e_max_of_period(periods)
        active = ~self._is_circular(eta, cap)
        etap1 = eta + 1.0
        # Circular systems have an atom at zero, not a continuous density.
        # Keep every inactive power/division finite before selecting zero.
        safe_eta = jnp.where(active, eta, 0.0)
        safe_etap1 = jnp.where(active, etap1, 1.0)
        safe_cap = jnp.where(active, cap, 1.0)
        in_range = (e >= 0.0) & (e <= cap[..., None]) & active[..., None]
        e_pos = jnp.where(in_range, e, safe_cap[..., None])
        p = (
            safe_etap1[..., None]
            * jnp.power(e_pos, safe_eta[..., None])
            / safe_cap[..., None] ** safe_etap1[..., None]
        )
        return jnp.where(in_range, p, 0.0)


__all__ = [
    "eggleton_roche_lobe_radius",
    "roche_eccentricity_ceiling",
    "ThermalEccentricity",
    "UniformEccentricity",
    "LogisticThermalEccentricity",
    "MoeEccentricity",
]
