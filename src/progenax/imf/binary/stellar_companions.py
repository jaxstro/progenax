"""Stellar companions from 0.08 Msun to O stars: Duchene & Kraus (2013) joined to
Moe & Di Stefano (2017).

Only stellar companions are drawn, m2 >= 0.08 Msun (the hydrogen-burning limit), so
the mass-ratio floor is ``q_min(M1) = max(0.1, 0.08 / M1)``.

Sources and how they are joined
-------------------------------
* M1 >= 0.8 Msun: Moe & Di Stefano (2017) ApJS 230, 15, Table 13: multiplicity
  fraction and period distribution; two-slope + twin mass-ratio law conditional on
  the period from the paper's analytic fits, Eqs. 5-7, 9-11, 13-15
  (:mod:`progenax.imf.binary.moe_di_stefano`).
* M1 < 0.8 Msun: Duchene & Kraus (2013) ARA&A 51, Table 1 and Sec. 3.2. For
  M1 <~ 0.1 Msun: multiplicity 22%, p(q) ~ q^4.2, separations log-normal about
  a = 4.5 AU with sigma_logP = 0.5. For 0.1-0.5 Msun: 26%, q^0.4, a = 5.3 AU,
  sigma_logP = 1.3. These counts include brown-dwarf companions; here only the
  part of the q law with m2 >= 0.08 Msun is kept, so the stellar-companion
  probability is ``MF * P(q >= 0.08/M1)`` with p(q) normalised on [0, 1]. It falls to
  zero as M1 -> 0.08 Msun with no cut.
* Nodes and bridge (Anna's decision (a), 2026-12-10): the Duchene & Kraus bins sit at
  the logarithmic centres of their stellar ranges, sqrt(0.08*0.1) and sqrt(0.1*0.5)
  Msun, and their parameters are linear in log10 M1 between them. From the M-dwarf
  node to the Moe & Di Stefano solar-type bin edge (0.8 Msun) the joint density of
  (log P, q) is the mixture ``(1-w) p_DK + w p_MDS`` with ``w`` linear in log10 M1
  (0 at the M-dwarf node, 1 at 0.8 Msun). The mixture is a proper density, so every
  marginal is continuous in M1. No data constrain 0.5-0.8 Msun; this bridge is the
  stated assumption there.
* Periods: Duchene & Kraus give a log-normal in separation, peak a_0, width in
  log P. With Kepler's third law at the system's own mass,
  ``log P = 1.5 log a - 0.5 log(M1 (1+q)) + const``, so log P | q is Gaussian with
  the stated sigma_logP. Both laws are restricted to Moe & Di Stefano's window
  0.2 < log P [d] < 8 so that one definition of "companion" holds throughout.
* Eccentricity: Moe & Di Stefano Eq. 17 (late-type, period only) via
  :class:`progenax.binaries.MoeEccentricity`; below 0.8 Msun this is an
  extrapolation of the late-type relation.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.constants import AU_CM, G_CGS, MSUN_G
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float, PRNGKeyArray

from .moe_di_stefano import (
    _GAMMA_MASS_KNOTS,
    _MASS_NODES_LOG,
    _MOE_EVAL_MASSES,
    _MULTIPLICITY_FRACTION,
    _Q_TWIN,
    MoeDiStefano2017Full,
    MoePeriod,
    _panel_integral,
    twin_period_kink,
)

__all__ = [
    "StellarCompanionJoint",
    "StellarCompanionMassRatio",
    "M2_MIN_STELLAR",
    "COMPANION_LAW_MASS_BREAKS",
]

#: Hydrogen-burning limit [Msun]: smallest companion mass drawn.
# provenance: Anna's decision 2026-12-09/10, stellar companions only (no brown dwarfs).
M2_MIN_STELLAR = 0.08

# Duchene & Kraus (2013) ARA&A 51, Table 1 (Population I main-sequence stars).
# Columns: [M <~ 0.1 Msun, 0.1-0.5 Msun].
_DK_NODES_LOG = np.log10(np.array([np.sqrt(0.08 * 0.1), np.sqrt(0.1 * 0.5)]))
_DK_MULTIPLICITY = np.array([0.22, 0.26])
_DK_GAMMA = np.array([4.2, 0.4])
# provenance: Duchene & Kraus (2013) Table 1, a ~ 4.5 AU and a ~ 5.3 AU.
_DK_LOG_A_PEAK_AU = np.log10(np.array([4.5, 5.3]))
_DK_SIGMA_LOGP = np.array([0.5, 1.3])

# provenance: Moe & Di Stefano (2017) Table 13 solar-type bin M1 = 0.8-1.2 Msun; their
# statistics hold from this edge up.
_MDS_LOWER_EDGE = 0.8

#: Primary masses [Msun] where the companion law has a kink: the companion floor, the
#: Duchene & Kraus nodes, the bridge edge, the Moe & Di Stefano evaluation masses and
#: fit-interpolation knots (1.2, 3.5, 6.0 Msun) and the Eq. 7 switch at 6.5 Msun, and
#: the masses where the floor q = 0.08/M1 crosses the q-law breaks 0.3 and 0.95.
COMPANION_LAW_MASS_BREAKS = (
    M2_MIN_STELLAR,
    M2_MIN_STELLAR / MoeDiStefano2017Full.q_break,
    M2_MIN_STELLAR / _Q_TWIN,
    *(float(10.0**x) for x in _DK_NODES_LOG),
    _MDS_LOWER_EDGE,
    *_MOE_EVAL_MASSES,
    *_GAMMA_MASS_KNOTS,
    6.5,  # Eq. 7: log P_twin switches from 8 - M1 to 1.5
)

# provenance: IAU day = 86400 s (SI definition).
_DAY_S = 86400.0
# log10 P[d] = 1.5 log10 a[AU] - 0.5 log10 M[Msun] + _KEPLER_LOGP0
_KEPLER_LOGP0 = float(
    np.log10(2.0 * np.pi * np.sqrt(AU_CM**3 / (G_CGS * MSUN_G)) / _DAY_S)
)

# provenance: numerical method; Gauss-Legendre in q converges to 3e-15 at 16 nodes
# (tests/unit/imf/test_stellar_companions.py::test_gauss_legendre_converged).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)

# provenance: numerical method; memory scheduling, not numerics: per-star quantities are evaluated in batches of
# this many primaries (jax.lax.map), so the working set of the exact log P and q
# quadratures (~50-85 kB per star under one vmap) is bounded instead of growing
# with N. Each star's result is the same expression whatever the batching.
_STAR_BATCH = 2048


def _interp_dk(log_m1, values):
    return jnp.interp(log_m1, jnp.asarray(_DK_NODES_LOG), jnp.asarray(values))


def _mixture_weight(log_m1):
    """Weight of Moe & Di Stefano: 0 at the M-dwarf node, 1 at 0.8 Msun (linear in log M1)."""
    return jnp.interp(
        log_m1,
        jnp.array([_DK_NODES_LOG[1], np.log10(_MDS_LOWER_EDGE)]),
        jnp.array([0.0, 1.0]),
    )


def _gauss(x, mu, sigma):
    return jnp.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * jnp.sqrt(2.0 * jnp.pi))


def _gl_nodes(a, b):
    """Gauss-Legendre nodes and weights on [a, b] (the shared q rule)."""
    half = 0.5 * (b - a)
    return a + half * (jnp.asarray(_GL_X) + 1.0), half * jnp.asarray(_GL_W)


class _Star(eqx.Module):
    """Constants of the stellar-companion law for one primary mass m1 [Msun]."""

    m1: Float[Array, ""]
    log_m1: Float[Array, ""]
    q_lo: Float[Array, ""]  # max(0.1, 0.08/m1), at most 1
    c_dk: Float[Array, ""]  # (1-w) * MF_DK
    g: Float[Array, ""]
    sig: Float[Array, ""]
    c_mds: Float[Array, ""]  # w * f_MDS / int f(log P) dlog P


class StellarCompanionJoint(eqx.Module):
    """Stellar-companion probability and joint (P, q, e) for primaries of any mass.

    See the module docstring for sources, the bridge and the period conversion. Every
    probability is exact to rounding: the Duchene & Kraus part integrates the Gaussian
    in log P in closed form (erf) and q by Gauss-Legendre; the Moe & Di Stefano part
    uses the exact piecewise-quadratic period CDF and the analytic q CDF, integrated
    over log P by Gauss-Legendre on each Table 13 panel. Draws are certified inverses
    of these CDFs (log P, then q | log P), differentiated by the implicit function
    theorem.

    Fields:
        period: Moe & Di Stefano period law (sets the log P window).
        massratio: Moe & Di Stefano mass-ratio law.
        eccentricity: any ``.sample(key, periods, m1, m2)`` law (MoeEccentricity);
            may be None when only ``binary_probability`` is used.
    """

    period: MoePeriod
    massratio: MoeDiStefano2017Full
    eccentricity: eqx.Module | None

    @classmethod
    def default(cls) -> "StellarCompanionJoint":
        from ...binaries import MoeEccentricity  # lazy: imf -> binaries (no cycle)

        return cls(MoePeriod(), MoeDiStefano2017Full(), MoeEccentricity())

    # ------------------------------------------------------------------ pieces
    def _dk_logp_mean(self, log_m1, q):
        """Mean log10 P [d] of the Duchene & Kraus law given q (Kepler at M1(1+q))."""
        # provenance: Kepler (1619) third law, P^2 = 4 pi^2 a^3 / (G M), in log form.
        log_a0 = _interp_dk(log_m1, _DK_LOG_A_PEAK_AU)
        return 1.5 * log_a0 - 0.5 * (log_m1 + jnp.log10(1.0 + q)) + _KEPLER_LOGP0

    def _star(self, m1) -> _Star:
        log_m1 = jnp.log10(m1)
        w = _mixture_weight(log_m1)
        q_lo = jnp.minimum(jnp.maximum(M2_MIN_STELLAR / m1, self.massratio.q_min), 1.0)
        f_mds = jnp.interp(log_m1, _MASS_NODES_LOG, _MULTIPLICITY_FRACTION)
        z_p = self.period.shape_integral(self.period.logP_max, m1)
        return _Star(
            m1=m1,
            log_m1=log_m1,
            q_lo=q_lo,
            c_dk=(1.0 - w) * _interp_dk(log_m1, _DK_MULTIPLICITY),
            g=_interp_dk(log_m1, _DK_GAMMA),
            sig=_interp_dk(log_m1, _DK_SIGMA_LOGP),
            c_mds=w * f_mds / z_p,
        )

    def _dk_q_density(self, st, q, logp):
        """Duchene & Kraus joint density in (log P, q) [per dex per unit q]."""
        mu = self._dk_logp_mean(st.log_m1, q)
        return st.c_dk * (st.g + 1.0) * q**st.g * _gauss(logp, mu, st.sig)

    def _dk_logp_window(self, st, q, x):
        """P(logP_min < log P < x | q) of the Duchene & Kraus Gaussian (closed form)."""
        mu = self._dk_logp_mean(st.log_m1, q)
        z = lambda y: jax.scipy.special.ndtr((y - mu) / st.sig)  # noqa: E731
        return z(x) - z(self.period.logP_min)

    def _mds_surv(self, st, logp):
        """P(q >= q_lo | log P, M1) of the Moe & Di Stefano q law."""
        return 1.0 - self.massratio.cdf(st.q_lo, st.m1, 10.0**logp)

    def _logp_density(self, st, logp):
        """Density of log P for a companion (unnormalized: integrates to f(M1))."""
        q, wq = _gl_nodes(st.q_lo, 1.0)
        dk = jnp.sum(wq * self._dk_q_density(st, q, logp))
        mds = st.c_mds * self.period.shape(logp, st.m1) * self._mds_surv(st, logp)
        return dk + mds

    def _logp_cumulative(self, st, x):
        """int_{logP_min}^{x} of :meth:`_logp_density` (x in the window)."""
        q, wq = _gl_nodes(st.q_lo, 1.0)
        dk = st.c_dk * jnp.sum(
            wq * (st.g + 1.0) * q**st.g * self._dk_logp_window(st, q, x)
        )

        def mds_integrand(t):
            return self.period.shape(t, st.m1) * self._mds_surv(st, t)

        mds = st.c_mds * _panel_integral(
            mds_integrand,
            self.period.logP_min,
            self.period.logP_max,
            x,
            twin_period_kink(st.m1),
        )
        return dk + mds

    def _q_cumulative(self, st, q_up, logp):
        """int_{q_lo}^{q_up} of the joint density at fixed log P (q_up in [q_lo, 1])."""
        q, wq = _gl_nodes(st.q_lo, q_up)
        dk = jnp.sum(wq * self._dk_q_density(st, q, logp))
        P = 10.0**logp
        mds = (
            st.c_mds
            * self.period.shape(logp, st.m1)
            * (
                self.massratio.cdf(q_up, st.m1, P)
                - self.massratio.cdf(st.q_lo, st.m1, P)
            )
        )
        return dk + mds

    def _q_density(self, st, q, logp):
        mds = (
            st.c_mds
            * self.period.shape(logp, st.m1)
            * self.massratio.pdf(q, st.m1, 10.0**logp)
        )
        return self._dk_q_density(st, q, logp) + mds

    # ----------------------------------------------------------------- public
    def binary_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability of a stellar companion (m2 >= 0.08 Msun, 0.2 < log P < 8)."""

        def one(m):
            return self._logp_cumulative(self._star(m), self.period.logP_max)

        return jax.lax.map(one, jnp.asarray(m1), batch_size=_STAR_BATCH)

    def _draw_one(self, m1, u_p, u_q):
        # The normalizing totals are computed once, outside the root solves, and passed
        # as parameters: their tangents then enter the implicit derivative by the chain
        # rule, and each Newton step evaluates only the partial integral.
        # The law (self) is a parameter of each solve, so its fields are differentiated
        # by the implicit derivative too.
        lo, hi = self.period.logP_min, self.period.logP_max
        tot_p = self._logp_cumulative(self._star(m1), hi)

        def cdf_p(x, p):
            law, m, tot = p
            return law._logp_cumulative(law._star(m), x) / tot

        def pdf_p(x, p):
            law, m, tot = p
            return law._logp_density(law._star(m), x) / tot

        log_p = certified_ppf(cdf_p, (self, m1, tot_p), u_p, lo, hi, pdf=pdf_p)
        st = self._star(m1)
        tot_q = self._q_cumulative(st, 1.0, log_p)

        def cdf_q(q, p):
            law, m, x, tot = p
            return law._q_cumulative(law._star(m), q, x) / tot

        def pdf_q(q, p):
            law, m, x, tot = p
            return law._q_density(law._star(m), q, x) / tot

        q = certified_ppf(cdf_q, (self, m1, log_p, tot_q), u_q, st.q_lo, 1.0, pdf=pdf_q)
        return log_p, q

    def sample(self, key: PRNGKeyArray, masses: Float[Array, "N"]):
        """Draw (P [days], q, e) for each primary [Msun], given it has a companion.

        A primary at or below 0.08 Msun has no stellar companion; its entries are the
        draw of a 1 Msun primary with the same uniforms (finite, zero derivative), and
        the caller's companion label removes them.
        """
        m1 = jnp.asarray(masses)
        k_P, k_q, k_e = jax.random.split(key, 3)
        u_p = jax.random.uniform(k_P, m1.shape)
        u_q = jax.random.uniform(k_q, m1.shape)
        has = m1 > M2_MIN_STELLAR
        m_eff = jnp.where(has, m1, 1.0)
        log_p, q_s = jax.lax.map(
            lambda x: self._draw_one(*x), (m_eff, u_p, u_q), batch_size=_STAR_BATCH
        )
        periods = 10.0**log_p
        e = (
            None
            if self.eccentricity is None
            else self.eccentricity.sample(k_e, periods, m1, q_s * m1)
        )
        return periods, q_s, e

    def q_marginal_pdf(self, q: Float[Array, "Q"], m1: float) -> Float[Array, "Q"]:
        """Mass-ratio density p(q | M1) of stellar companions, integrated over period.

        p(q | M1) = int p(log P, q | M1) d log P / f(M1), zero outside
        [max(0.1, 0.08/M1), 1]. ``m1`` is one primary mass [Msun].
        """
        q = jnp.asarray(q)
        st = self._star(jnp.asarray(m1, dtype=q.dtype))
        lo, hi = self.period.logP_min, self.period.logP_max
        qq = jnp.clip(q, st.q_lo, 1.0)  # densities are evaluated inside the support
        mu = self._dk_logp_mean(st.log_m1, qq)
        window = jax.scipy.special.ndtr((hi - mu) / st.sig) - jax.scipy.special.ndtr(
            (lo - mu) / st.sig
        )
        dk = st.c_dk * (st.g + 1.0) * qq**st.g * window

        def mds_one(qv):
            return _panel_integral(
                lambda t: (
                    self.period.shape(t, st.m1) * self.massratio.pdf(qv, st.m1, 10.0**t)
                ),
                lo,
                hi,
                hi,
                twin_period_kink(st.m1),
            )

        mds = st.c_mds * jax.vmap(mds_one)(qq.ravel()).reshape(qq.shape)
        f = self._logp_cumulative(st, hi)
        inside = (q >= st.q_lo) & (q <= 1.0) & (f > 0)
        return jnp.where(inside, (dk + mds) / jnp.where(f > 0, f, 1.0), 0.0)

    def mean_q(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """E[q | M1] of stellar companions [exact to rounding]; 1 where no companion
        is possible (m1 <= 0.08 Msun), a finite placeholder multiplied by f = 0."""

        def one(m):
            st = self._star(m)
            lo, hi = self.period.logP_min, self.period.logP_max
            q, wq = _gl_nodes(st.q_lo, 1.0)
            dk = st.c_dk * jnp.sum(
                wq * (st.g + 1.0) * q ** (st.g + 1.0) * self._dk_logp_window(st, q, hi)
            )
            mds = st.c_mds * _panel_integral(
                lambda t: (
                    self.period.shape(t, st.m1)
                    * self.massratio.partial_mean(st.q_lo, st.m1, 10.0**t)
                ),
                lo,
                hi,
                hi,
                twin_period_kink(st.m1),
            )
            f = self._logp_cumulative(st, hi)
            return jnp.where(f > 0, (dk + mds) / jnp.where(f > 0, f, 1.0), 1.0)

        return jax.vmap(one)(jnp.asarray(m1))


class StellarCompanionMassRatio(eqx.Module):
    """Mass-ratio law of stellar companions, q | M1, integrated over orbital period.

    The q marginal of :class:`StellarCompanionJoint` (Moe & Di Stefano 2017 from
    0.8 Msun up, Duchene & Kraus 2013 below, m2 >= 0.08 Msun). The default mass-ratio
    law of :class:`progenax.imf.binary.BinaryIMF`.
    """

    joint: StellarCompanionJoint = eqx.field(
        default_factory=lambda: StellarCompanionJoint(
            MoePeriod(), MoeDiStefano2017Full(), None
        )
    )

    def sample_given_primary(
        self, key: PRNGKeyArray, m1: Float[Array, "n"]
    ) -> Float[Array, "n"]:
        """Mass ratios q for primaries m1 [Msun] (q drawn jointly with P, P discarded)."""
        return self.joint.sample(key, m1)[1]

    def pdf_given_primary(self, q: Float[Array, "Q"], m1: float) -> Float[Array, "Q"]:
        """Density p(q | M1) for one primary mass [Msun]."""
        return self.joint.q_marginal_pdf(q, m1)

    def mean_given_primary(self, m1: Float[Array, "K"]) -> Float[Array, "K"]:
        """E[q | M1] for primaries m1 [Msun] (exact to rounding)."""
        return self.joint.mean_q(m1)
