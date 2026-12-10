"""Stellar companions from 0.08 Msun to O stars: Duchene & Kraus (2013) joined to
Moe & Di Stefano (2017).

Only stellar companions are drawn, m2 >= 0.08 Msun (the hydrogen-burning limit), so
the mass-ratio floor is ``q_min(M1) = max(0.1, 0.08 / M1)``.

Sources and how they are joined
-------------------------------
* M1 >= 0.8 Msun: Moe & Di Stefano (2017) ApJS 230, 15, Table 13: multiplicity
  fraction, period distribution, two-slope + twin mass-ratio law conditional on the
  period (:mod:`progenax.imf.binary.moe_di_stefano`).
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
from jaxtyping import Array, Float, PRNGKeyArray

from .moe_di_stefano import (
    _MASS_NODES_LOG,
    _MULTIPLICITY_FRACTION,
    MoeDiStefano2017Full,
    MoePeriod,
)

__all__ = ["StellarCompanionJoint", "StellarCompanionMassRatio", "M2_MIN_STELLAR"]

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

# provenance: IAU day = 86400 s (SI definition).
_DAY_S = 86400.0
# log10 P[d] = 1.5 log10 a[AU] - 0.5 log10 M[Msun] + _KEPLER_LOGP0
_KEPLER_LOGP0 = float(
    np.log10(2.0 * np.pi * np.sqrt(AU_CM**3 / (G_CGS * MSUN_G)) / _DAY_S)
)

# provenance: numerical method; Gauss-Legendre in q converges to 3e-15 at 16 nodes
# (tests/unit/imf/test_stellar_companions.py::test_gauss_legendre_converged).
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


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


def _uniform_cdf(cdf):
    """Uniform CDF on the same grid (placeholder for rows with zero probability)."""
    n = cdf.shape[-1]
    return jnp.broadcast_to(jnp.linspace(0.0, 1.0, n), cdf.shape)


def _trapz_cdf(density, dx):
    """Cumulative trapezoid integral along the last axis, starting at 0."""
    inc = 0.5 * (density[..., 1:] + density[..., :-1]) * dx
    return jnp.concatenate([jnp.zeros_like(density[..., :1]), jnp.cumsum(inc, -1)], -1)


class StellarCompanionJoint(eqx.Module):
    """Stellar-companion probability and joint (P, q, e) for primaries of any mass.

    See the module docstring for sources, the bridge and the period conversion.
    Every array op is per star; peak memory is ``N * (n_logp + n_q)`` doubles.

    Fields:
        period: Moe & Di Stefano period law (its grid sets the log P grid).
        massratio: Moe & Di Stefano mass-ratio law.
        eccentricity: any ``.sample(key, periods, masses)`` (MoeEccentricity);
            may be None when only ``binary_probability`` is used.
        n_q: mass-ratio grid points for the conditional q | P inverse CDF.
    """

    period: MoePeriod
    massratio: MoeDiStefano2017Full
    eccentricity: eqx.Module | None
    # provenance: numerical method; same q grid as MoeDiStefano2017Full (Table 13 law).
    n_q: int = 512

    @classmethod
    def default(cls) -> "StellarCompanionJoint":
        from ...binaries import MoeEccentricity  # lazy: imf -> binaries (no cycle)

        return cls(MoePeriod(), MoeDiStefano2017Full(), MoeEccentricity())

    # ------------------------------------------------------------------ pieces
    def _logp_grid(self):
        return jnp.linspace(
            self.period.logP_min, self.period.logP_max, self.period.n_grid
        )

    def _dk_logp_mean(self, log_m1, q):
        """Mean log10 P [d] of the Duchene & Kraus law given q (Kepler at M1(1+q))."""
        # provenance: Kepler (1619) third law, P^2 = 4 pi^2 a^3 / (G M), in log form.
        log_a0 = _interp_dk(log_m1, _DK_LOG_A_PEAK_AU)
        return 1.5 * log_a0 - 0.5 * (log_m1 + jnp.log10(1.0 + q)) + _KEPLER_LOGP0

    def _components_logp(self, m1):
        """Unnormalised densities over the log P grid of the two laws, (N, G) each.

        DK: (1-w) MF * int_{x}^{1} (g+1) q^g N(logP; mu(q), sigma) dq, x = 0.08/M1.
        MDS: w f_MDS p_MDS(logP | M1) * P(q >= max(x, 0.1) | logP, M1).
        """
        grid = self._logp_grid()
        log_m1 = jnp.log10(m1)
        x = M2_MIN_STELLAR / m1
        w = _mixture_weight(log_m1)

        # Duchene & Kraus: Gauss-Legendre in q on [x, 1] (empty for x >= 1).
        g = _interp_dk(log_m1, _DK_GAMMA)
        sig = _interp_dk(log_m1, _DK_SIGMA_LOGP)
        mf = _interp_dk(log_m1, _DK_MULTIPLICITY)
        lo = jnp.minimum(x, 1.0)
        half = 0.5 * (1.0 - lo)

        def node(acc, xw):
            xi, wi = xw
            q = lo + half * (xi + 1.0)
            pq = (g + 1.0) * q**g
            mu = self._dk_logp_mean(log_m1, q)
            return acc + (wi * half * pq)[:, None] * _gauss(
                grid[None], mu[:, None], sig[:, None]
            ), None

        dk, _ = jax.lax.scan(
            node,
            jnp.zeros((m1.shape[0], grid.shape[0])),
            (jnp.asarray(_GL_X), jnp.asarray(_GL_W)),
        )
        dk = ((1.0 - w) * mf)[:, None] * dk

        # Moe & Di Stefano: normalised period law times the q-survival above max(x, 0.1).
        _, f_p = self.period._density_grid(m1)  # (N, G), shape only
        dx = grid[1] - grid[0]
        f_p = f_p / _trapz_cdf(f_p, dx)[:, -1:]
        f_mds = jnp.interp(log_m1, _MASS_NODES_LOG, _MULTIPLICITY_FRACTION)
        x_mds = jnp.maximum(x, self.massratio.q_min)
        surv = 1.0 - self._mds_q_cdf(x_mds[:, None], m1[:, None], 10.0 ** grid[None])
        mds = (w * f_mds)[:, None] * f_p * surv
        return grid, dk, mds

    def _mds_q_cdf(self, qx, masses, periods):
        """Moe & Di Stefano conditional CDF of q at qx (two-slope + twin, analytic)."""
        mr = self.massratio
        gs, gl, C, I_A, I_B = mr._two_slope(periods, masses)
        ft = mr.f_twin(periods, masses)
        twin_mass = ft / (1.0 - ft) * I_B  # Table 13 F_twin <= 0.30
        Z = I_A + I_B + twin_mass

        def pl(a, b, gam):
            gp1 = gam + 1.0
            m1_ = jnp.abs(gp1) < 1e-12
            gs_ = jnp.where(m1_, 1.0, gp1)
            return jnp.where(m1_, jnp.log(b / a), (b**gs_ - a**gs_) / gs_)

        qx = jnp.clip(qx, mr.q_min, 1.0)
        below = pl(mr.q_min, jnp.minimum(qx, mr.q_break), gs)
        above = C * pl(mr.q_break, jnp.maximum(qx, mr.q_break), gl)
        # provenance: Moe & Di Stefano (2017) p. 5: excess twins at q > 0.95; spread uniformly
        # over 0.95-1 exactly as MoeDiStefano2017Full.pdf does.
        twin = twin_mass * jnp.clip((qx - 0.95) / 0.05, 0.0, 1.0)
        return (below + above + twin) / Z

    # ----------------------------------------------------------------- public
    def binary_probability(self, m1: Float[Array, "N"]) -> Float[Array, "N"]:
        """Probability of a stellar companion (m2 >= 0.08 Msun, 0.2 < log P < 8)."""
        grid, dk, mds = self._components_logp(m1)
        return _trapz_cdf(dk + mds, grid[1] - grid[0])[:, -1]

    def sample(self, key: PRNGKeyArray, masses: Float[Array, "N"]):
        """Draw (P [days], q, e) for each primary [Msun], given it has a companion."""
        m1 = jnp.asarray(masses)
        k_P, k_q, k_e = jax.random.split(key, 3)
        grid, dk, mds = self._components_logp(m1)
        dx = grid[1] - grid[0]
        cdf = _trapz_cdf(dk + mds, dx)
        # A primary at or below 0.08 Msun has no stellar companion (total 0): keep its
        # dummy draw finite so gradients through the masked branch stay finite.
        tot = cdf[:, -1:]
        cdf = jnp.where(tot > 0, cdf / jnp.where(tot > 0, tot, 1.0), _uniform_cdf(cdf))
        u = jax.random.uniform(k_P, m1.shape)
        log_p = jax.vmap(lambda c, uu: jnp.interp(uu, c, grid))(cdf, u)

        # q | log P: mixture of the two conditional laws on [q_min(M1), 1].
        log_m1 = jnp.log10(m1)
        x = M2_MIN_STELLAR / m1
        q_lo = jnp.maximum(x, self.massratio.q_min)
        t = jnp.linspace(0.0, 1.0, self.n_q)
        q = q_lo[:, None] + (1.0 - q_lo[:, None]) * t[None]  # (N, Q)
        w = _mixture_weight(log_m1)[:, None]
        g = _interp_dk(log_m1, _DK_GAMMA)[:, None]
        sig = _interp_dk(log_m1, _DK_SIGMA_LOGP)[:, None]
        mf = _interp_dk(log_m1, _DK_MULTIPLICITY)[:, None]
        dens_dk = (
            (1.0 - w)
            * mf
            * (g + 1.0)
            * q**g
            * _gauss(log_p[:, None], self._dk_logp_mean(log_m1[:, None], q), sig)
        )
        f_mds = jnp.interp(log_m1, _MASS_NODES_LOG, _MULTIPLICITY_FRACTION)[:, None]
        _, f_p = self.period._density_grid(m1)
        f_p = f_p / _trapz_cdf(f_p, dx)[:, -1:]
        p_at = jax.vmap(lambda fp, lp: jnp.interp(lp, grid, fp))(f_p, log_p)[:, None]
        P = 10.0 ** log_p[:, None]
        dens_mds = w * f_mds * p_at * self.massratio.pdf(q, m1[:, None], P)
        dq = (1.0 - q_lo)[:, None] / (self.n_q - 1)
        cq = _trapz_cdf(dens_dk + dens_mds, dq)
        totq = cq[:, -1:]
        cq = jnp.where(totq > 0, cq / jnp.where(totq > 0, totq, 1.0), _uniform_cdf(cq))
        uq = jax.random.uniform(k_q, m1.shape)
        q_s = jax.vmap(lambda c, qq, uu: jnp.interp(uu, c, qq))(cq, q, uq)

        periods = 10.0**log_p
        e = (
            None
            if self.eccentricity is None
            else self.eccentricity.sample(k_e, periods, m1)
        )
        return periods, q_s, e

    def q_marginal_pdf(self, q: Float[Array, "Q"], m1: float) -> Float[Array, "Q"]:
        """Mass-ratio density p(q | M1) of stellar companions, integrated over period.

        p(q | M1) = int p(log P, q | M1) d log P / f(M1), zero outside
        [max(0.1, 0.08/M1), 1]. ``m1`` is one primary mass [Msun].
        """
        q = jnp.asarray(q)
        m1 = jnp.asarray(m1, dtype=q.dtype)
        grid = self._logp_grid()
        dx = grid[1] - grid[0]
        log_m1 = jnp.log10(m1)
        q_lo = jnp.maximum(M2_MIN_STELLAR / m1, self.massratio.q_min)
        w = _mixture_weight(log_m1)
        g = _interp_dk(log_m1, _DK_GAMMA)
        sig = _interp_dk(log_m1, _DK_SIGMA_LOGP)
        mf = _interp_dk(log_m1, _DK_MULTIPLICITY)
        qq = jnp.clip(q, q_lo, 1.0)[
            :, None
        ]  # densities are evaluated inside the support
        dens_dk = (
            (1.0 - w)
            * mf
            * (g + 1.0)
            * qq**g
            * _gauss(grid[None], self._dk_logp_mean(log_m1, qq), sig)
        )
        f_mds = jnp.interp(log_m1, _MASS_NODES_LOG, _MULTIPLICITY_FRACTION)
        _, f_p = self.period._density_grid(m1[None])
        f_p = f_p / _trapz_cdf(f_p, dx)[:, -1:]
        dens_mds = w * f_mds * f_p * self.massratio.pdf(qq, m1, 10.0 ** grid[None])
        joint = dens_dk + dens_mds  # (Q, G)
        marg = _trapz_cdf(joint, dx)[:, -1]
        inside = (q >= q_lo) & (q <= 1.0)
        f = self.binary_probability(m1[None])[0]
        return jnp.where(inside, marg / jnp.where(f > 0, f, 1.0), 0.0)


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
