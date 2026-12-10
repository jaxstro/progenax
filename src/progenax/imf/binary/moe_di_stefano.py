"""Moe & Di Stefano (2017) full mass-dependent mass-ratio model.

Split from ``binary.py`` (file-length limit). Reference: Moe & Di Stefano (2017)
ApJS 230, 15.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float, PRNGKeyArray

from ...numerics import power_integral_stable

if TYPE_CHECKING:
    from ...binaries import MoeEccentricity


# =============================================================================
# Faithful two-slope, period-dependent model (Batch 4i)
# =============================================================================

# Table 13 (Moe & Di Stefano 2017, p.52), transcribed + verified 2026-06-04.
# Rows = log P {1,3,5,7}; cols = mass bins {Solar 0.8-1.2, A/late-B 2-5, Mid-B 5-9,
# Early-B 9-16, O > 16 Msun}. Nodes are the masses at which Moe & Di Stefano
# evaluate their own fits, M1 = 1, 3.5, 7, 12, 28 Msun ("the average primary mass
# within each spectral subtype interval", p.35). Between nodes each statistic is
# linear in log10 M1, as their continuous fits are. Above 28 Msun the O-star values
# hold: their O-type bin (M1 > 16 Msun) is one population with no measured mass
# trend, and Sana et al. (2012, Science 337, 444) find the same for O stars above
# 15 Msun. Below 1 Msun the solar-type values hold down to the bin edge 0.8 Msun.
# "<0.03" twin cells -> 0.
_MOE_EVAL_MASSES = (1.0, 3.5, 7.0, 12.0, 28.0)
_MASS_NODES_LOG = jnp.log10(jnp.array(_MOE_EVAL_MASSES))
# Multiplicity fraction 1 - F_{n=0;q>0.1} (Table 13 single-star fraction row:
# 0.60, 0.41, 0.24, 0.16, 0.06): probability that a primary has >= 1 companion
# with q > 0.1 and 0.2 < log P [d] < 8.
_MULTIPLICITY_FRACTION = jnp.array([0.40, 0.59, 0.76, 0.84, 0.94])
_LOGP_NODES = jnp.array([1.0, 3.0, 5.0, 7.0])
_GAMMA_LARGEQ = jnp.array(
    [  # Moe & Di Stefano (2017) ApJS 230, 15, Table 13 (p.52)
        [-0.5, -0.5, -0.5, -0.5, -0.5],
        [-0.5, -0.9, -1.7, -1.7, -1.7],
        [-0.5, -1.4, -2.0, -2.0, -2.0],
        [-1.1, -2.0, -2.0, -2.0, -2.0],
    ]
)
_GAMMA_SMALLQ = jnp.array(
    [  # Moe & Di Stefano (2017) ApJS 230, 15, Table 13 (p.52)
        [0.3, 0.2, 0.1, 0.1, 0.1],
        [0.3, 0.1, -0.2, -0.2, -0.2],
        [0.3, -0.5, -1.2, -1.2, -1.2],
        [0.3, -1.0, -1.5, -1.5, -1.5],
    ]
)
_F_TWIN = jnp.array(
    [  # Moe & Di Stefano (2017) ApJS 230, 15, Table 13 (p.52), F_twin(logP=1)
        [0.30, 0.22, 0.17, 0.14, 0.08],
        [0.20, 0.10, 0.0, 0.0, 0.0],
        [0.10, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)


def _bilinear(grid: Float[Array, "4 5"], logP, logm1):
    """Bilinear interpolation of a (logP, mass) grid, clamped outside (jnp.interp)."""
    logP, logm1 = jnp.broadcast_arrays(
        jnp.asarray(logP, dtype=jnp.float64), jnp.asarray(logm1, dtype=jnp.float64)
    )
    shape = logP.shape
    fp = logP.reshape(-1)
    fm = logm1.reshape(-1)
    rows = jnp.stack(
        [jnp.interp(fm, _MASS_NODES_LOG, grid[i]) for i in range(4)], axis=0
    )
    out = jax.vmap(lambda lp, col: jnp.interp(lp, _LOGP_NODES, col))(fp, rows.T)
    return out.reshape(shape)


def _pl_integral(a, b, gamma):
    """∫_a^b q^gamma dq for 0 < a <= b, one smooth expression through gamma = -1."""
    return power_integral_stable(a, b, gamma + 1.0)


# provenance: numerical method; Gauss-Legendre nodes for integrals over log P panels
# whose integrand is smooth inside each panel (the Table 13 nodes are the panel edges).
_PANEL_X, _PANEL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(24))

# provenance: Moe & Di Stefano (2017) p. 5: the excess twins sit at q > 0.95; they are
# spread uniformly over [0.95, 1].
_Q_TWIN = 0.95


def _logp_panels(lo, hi, x):
    """Edges of the log P panels on [lo, x], x in [lo, hi]: the Table 13 nodes that lie
    inside, clipped (zero-width panels add nothing). Between edges the companion
    frequency is linear in log P and the q-law parameters are smooth."""
    edges = jnp.concatenate([jnp.atleast_1d(lo), _LOGP_NODES, jnp.atleast_1d(hi)])
    return jnp.clip(edges, lo, x)


def _panel_integral(fn, lo, hi, x):
    """∫_lo^x fn(t) dt by Gauss-Legendre on each log P panel (fn vectorized in t)."""
    e = _logp_panels(lo, hi, x)
    a, b = e[:-1, None], e[1:, None]
    t = a + 0.5 * (b - a) * (_PANEL_X[None] + 1.0)
    return jnp.sum(0.5 * (b - a) * _PANEL_W[None] * fn(t))


class MoeDiStefano2017Full(eqx.Module):
    """Faithful two-slope, period-dependent Moe & Di Stefano (2017) mass-ratio model.

    The mass-ratio pdf is a two-slope power law plus a twin excess block,
    jointly normalized over [q_min, 1.0]:

        p_q(q | M1, P) ∝ p_2slope(q) + [twin block on [0.95, 1.0]]

    where p_2slope ∝ q^γsmallq on [q_min, 0.3] then q^γlargeq on [0.3, 1.0]
    (continuous at q=0.3). F_twin is the EXCESS-twin fraction of the q > 0.3
    population (MD17 p.5, Fig. 2 — NOT the fraction of all q > q_min companions,
    and NOT the total q > 0.95 fraction). To realize that convention the twin
    block carries unnormalized mass ft/(1-ft)·I_B (I_B = power-law mass on
    [0.3, 1]), so twin/(twin + I_B) = ft exactly (see `_components`). The pre-fix
    code mixed ft against the whole [q_min, 1] population, over-weighting twins
    by ~22% at solar logP=1 (realized 0.367 vs Table-13 0.300) — audit R3.
    γsmallq, γlargeq, F_twin are bilinearly interpolated (clamped) over
    Table 13 (verified against the PDF p.52). η(P,M1) for eccentricity is handled by
    `progenax.binaries.MoeEccentricity` (which reproduces Table 13's η).

    This is period-dependent (sample takes periods AND masses) — it does NOT fit the
    unconditional MassRatioProtocol; use it via `MoeJointOrbit`. The single-slope
    q | M1 integrated over period is `StellarCompanionMassRatio`, the BinaryIMF default.

    Reference:
        Moe & Di Stefano (2017) ApJS 230, 15, §9.1 Eqs. 2-3, Table 13 (p.52), Fig. 2.

    Parameters:
        q_min: Minimum mass ratio for the normalized range (default: 0.1).
    """

    q_min: float = 0.1
    q_break: float = 0.3

    def gamma_smallq(self, periods, masses):
        """Power-law slope across 0.1<q<0.3 (Table 13, bilinear in logM1, logP)."""
        return _bilinear(_GAMMA_SMALLQ, jnp.log10(periods), jnp.log10(masses))

    def gamma_largeq(self, periods, masses):
        """Power-law slope across 0.3<q<1.0 (Table 13, bilinear in logM1, logP)."""
        return _bilinear(_GAMMA_LARGEQ, jnp.log10(periods), jnp.log10(masses))

    def f_twin(self, periods, masses):
        """Excess twin fraction at q>0.95 (Table 13, bilinear; <0.03 cells -> 0)."""
        return _bilinear(_F_TWIN, jnp.log10(periods), jnp.log10(masses))

    def _two_slope(self, periods, masses):
        gs = self.gamma_smallq(periods, masses)
        gl = self.gamma_largeq(periods, masses)
        C = jnp.power(self.q_break, gs - gl)  # continuity at q_break
        I_A = _pl_integral(self.q_min, self.q_break, gs)
        I_B = C * _pl_integral(self.q_break, 1.0, gl)
        return gs, gl, C, I_A, I_B

    def _components(self, q, masses, periods):
        """Normalized (power-law, twin-excess) mixture components.

        Paper convention (MD17 p.5, Fig. 2): F_twin is the excess-twin fraction
        of q > 0.3 companions. The unnormalized twin block therefore carries
        mass ft/(1-ft) * I_B (I_B = power-law mass on [q_break, 1]), so that
        twin/(twin + I_B) = ft exactly after joint normalization.
        """
        gs, gl, C, I_A, I_B = self._two_slope(periods, masses)
        ft = self.f_twin(periods, masses)
        p_lo = jnp.power(q, gs)
        p_hi = C * jnp.power(q, gl)
        p_pl_unnorm = jnp.where(q < self.q_break, p_lo, p_hi)
        twin_mass = ft / (1.0 - ft) * I_B  # Table 13 F_twin <= 0.30
        twin_unnorm = twin_mass * jnp.where(
            (q >= _Q_TWIN) & (q <= 1.0), 1.0 / (1.0 - _Q_TWIN), 0.0
        )
        Z_tot = I_A + I_B + twin_mass
        in_range = (q >= self.q_min) & (q <= 1.0)
        p_pl = jnp.where(in_range, p_pl_unnorm / Z_tot, 0.0)
        p_twin = jnp.where(in_range, twin_unnorm / Z_tot, 0.0)
        return p_pl, p_twin

    def pdf(self, q, masses, periods):
        """Conditional mass-ratio pdf p(q | M1, P), normalized on [q_min, 1].

        F_twin follows the paper convention: excess-twin fraction of the
        q > 0.3 population (NOT of all q > q_min companions — audit R3).
        """
        p_pl, p_twin = self._components(q, masses, periods)
        return p_pl + p_twin

    def _blocks(self, masses, periods):
        gs, gl, C, I_A, I_B = self._two_slope(periods, masses)
        ft = self.f_twin(periods, masses)
        twin_mass = ft / (1.0 - ft) * I_B  # Table 13 F_twin <= 0.30
        return gs, gl, C, twin_mass, I_A + I_B + twin_mass

    def cdf(self, q, masses, periods):
        """Conditional CDF F(q | M1, P) on [q_min, 1], exact: power-law segment
        integrals plus the uniform twin block; 0 below q_min and 1 above 1."""
        gs, gl, C, twin_mass, Z = self._blocks(masses, periods)
        qx = jnp.clip(q, self.q_min, 1.0)
        below = _pl_integral(self.q_min, jnp.minimum(qx, self.q_break), gs)
        above = C * _pl_integral(self.q_break, jnp.maximum(qx, self.q_break), gl)
        twin = twin_mass * jnp.clip((qx - _Q_TWIN) / (1.0 - _Q_TWIN), 0.0, 1.0)
        return (below + above + twin) / Z

    def partial_mean(self, lo, masses, periods):
        """∫_lo^1 q p(q | M1, P) dq for lo in [q_min, 1], exact."""
        gs, gl, C, twin_mass, Z = self._blocks(masses, periods)
        lo = jnp.clip(lo, self.q_min, 1.0)
        a = jnp.minimum(lo, self.q_break)
        below = _pl_integral(a, self.q_break, gs + 1.0)
        above = C * _pl_integral(jnp.maximum(lo, self.q_break), 1.0, gl + 1.0)
        b = jnp.maximum(lo, _Q_TWIN)
        twin = twin_mass * 0.5 * (1.0 - b**2) / (1.0 - _Q_TWIN)
        return (below + above + twin) / Z

    def sample(self, key: PRNGKeyArray, masses, periods):
        """Sample q | (M1 [Msun], P [days]) by the certified inverse of the exact CDF.

        ``certified_ppf`` solves F(q | M1, P) = u to a few ulp and differentiates by the
        implicit function theorem, so q is reparameterized in (M1, P).

        Args:
            masses: primary masses (n,) [Msun]; periods: orbital periods (n,) [days].
        """
        u = jax.random.uniform(key, (masses.shape[0],))

        # The law itself is a parameter of the solve, so its fields (q_min, ...) are
        # differentiated by the implicit derivative too.
        def one(m, per, uu):
            return certified_ppf(
                lambda q, p: p[0].cdf(q, p[1], p[2]),
                (self, m, per),
                uu,
                self.q_min,
                1.0,
                pdf=lambda q, p: p[0].pdf(q, p[1], p[2]),
            )

        return jax.vmap(one)(masses, periods, u)


# Companion frequency f_logP;q>0.1 per dex (Table 13) — the M1-dependent period
# distribution shape. Rows = logP {1,3,5,7}; cols = mass bins.
_COMPANION_FREQ = jnp.array(
    [  # Moe & Di Stefano (2017) ApJS 230, 15, Table 13 (p.52) f_logP;q>0.1
        [0.027, 0.07, 0.14, 0.19, 0.29],
        [0.057, 0.12, 0.22, 0.26, 0.32],
        [0.095, 0.13, 0.20, 0.23, 0.30],
        [0.075, 0.09, 0.11, 0.13, 0.18],
    ]
)


class MoePeriod(eqx.Module):
    """Mass-dependent orbital-period distribution from Moe & Di Stefano (2017) Table 13.

    The companion-frequency anchors f_logP;q>0.1(M1) at logP={1,3,5,7} (bilinear in
    M1) define the period-distribution *shape*; we sample logP by inverting the
    normalized cumulative of the piecewise-linear density over [logP_min, logP_max]
    (held constant outside the nodes): the CDF is exact and piecewise quadratic, and
    its certified inverse carries the implicit derivative in M1.

    Solar-type companion frequency peaks at long periods (logP~5); early-type is
    flatter and weighted to shorter periods — reproducing Moe's period trend.

    Reference: Moe & Di Stefano (2017) ApJS 230, 15, Table 13, Figure 37.
    """

    logP_min: float = 0.2
    logP_max: float = 8.0

    def shape(self, logp, masses):
        """Companion frequency per dex f(log P | M1) (unnormalized), linear in log P
        between the Table 13 nodes and held outside them; 0 outside the window."""
        logm1 = jnp.log10(masses)
        anchors = jnp.stack(
            [jnp.interp(logm1, _MASS_NODES_LOG, _COMPANION_FREQ[i]) for i in range(4)]
        )
        f = jnp.interp(logp, _LOGP_NODES, anchors)
        return jnp.where((logp >= self.logP_min) & (logp <= self.logP_max), f, 0.0)

    def shape_integral(self, x, masses):
        """∫_{logP_min}^{x} f dlogP, exact (trapezoid between the panel edges, where f
        is linear). ``masses`` is one primary mass [Msun]."""
        x = jnp.clip(x, self.logP_min, self.logP_max)
        e = _logp_panels(self.logP_min, self.logP_max, x)
        fe = self.shape(e, masses)
        return jnp.sum(0.5 * (e[1:] - e[:-1]) * (fe[1:] + fe[:-1]))

    def cdf(self, logp, masses):
        """CDF of log P | M1 [Msun] (one primary), exact piecewise quadratic."""
        return self.shape_integral(logp, masses) / self.shape_integral(
            self.logP_max, masses
        )

    def sample(self, key: PRNGKeyArray, masses) -> Float[Array, "n"]:
        """Sample one period [days] per primary mass [Msun] (shape n,), by the certified
        inverse of the exact CDF (implicit derivative in M1)."""
        u = jax.random.uniform(key, (masses.shape[0],))

        def one(m, uu):
            return certified_ppf(
                lambda x, p: p[0].cdf(x, p[1]),
                (self, m),
                uu,
                self.logP_min,
                self.logP_max,
                pdf=lambda x, p: p[0].shape(x, p[1])
                / p[0].shape_integral(p[0].logP_max, p[1]),
            )

        return 10.0 ** jax.vmap(one)(masses, u)


class MoeJointOrbit(eqx.Module):
    """Faithful joint (P, q, e) sampler — the Moe & Di Stefano (2017) interrelation.

    Given a primary mass M1, samples the *correlated* orbital parameters:
        logP ~ MoePeriod(M1);  q ~ MoeDiStefano2017Full(M1, P);  e ~ MoeEccentricity(P, M1).
    The P–q–e coupling (short-P -> larger q / twins / circular; long-P -> small q
    approaching random IMF pairings) is the paper's central result ("Mind your Ps and Qs").

    Construct via `MoeJointOrbit.default()` for the standard components, or pass your
    own. The eccentricity sampler is duck-typed (any `.sample(key, periods, masses)`)
    so `imf` need not hard-import `binaries`.

    Reference: Moe & Di Stefano (2017) ApJS 230, 15 (full joint distribution).
    """

    period: MoePeriod
    massratio: MoeDiStefano2017Full
    eccentricity: eqx.Module

    @classmethod
    def default(cls) -> "MoeJointOrbit":
        """Standard Moe joint sampler (lazy-imports the Roche-capped MoeEccentricity)."""
        from ...binaries import MoeEccentricity  # lazy: imf -> binaries (no cycle)

        return cls(
            period=MoePeriod(),
            massratio=MoeDiStefano2017Full(),
            eccentricity=MoeEccentricity(),
        )

    def sample(self, key: PRNGKeyArray, masses):
        """Sample (P [days], q, e) jointly given primary masses [Msun] (shape n,)."""
        k_P, k_q, k_e = jax.random.split(key, 3)
        P = self.period.sample(k_P, masses)
        q = self.massratio.sample(k_q, masses, P)
        # eccentricity is declared as the generic eqx.Module base but is always a
        # MoeEccentricity (set in from_defaults); narrow for the type checker.
        e = cast("MoeEccentricity", self.eccentricity).sample(k_e, P, masses)
        return P, q, e
