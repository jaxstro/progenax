"""Tests for binary population parameter sampling.

Physics tests only - distribution properties and scaling relations.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.binaries import (
    LogNormalPeriod,
    LogUniformPeriod,
    ThermalEccentricity,
    UniformEccentricity,
    sample_isotropic_orientations,
)


class TestLogUniformPeriod:
    """Test Öpik's law: log-uniform period distribution."""

    def test_log_uniform_distribution(self):
        """log10(P) is uniformly distributed (Öpik's law)."""
        dist = LogUniformPeriod(log_P_min=0.0, log_P_max=8.0)
        key = jax.random.PRNGKey(42)
        samples = dist.sample(key, 100000)
        log_samples = jnp.log10(samples)
        mean_log_P = jnp.mean(log_samples)
        # Mean of U(0, 8) should be 4.0
        assert jnp.abs(mean_log_P - 4.0) < 0.1

    def test_pdf_normalization(self):
        """PDF integrates to 1."""
        dist = LogUniformPeriod(log_P_min=0.0, log_P_max=4.0)
        P_vals = jnp.logspace(0, 4, 1000)
        pdf_vals = dist.pdf(P_vals)
        integral = jnp.trapezoid(pdf_vals, P_vals)
        assert jnp.abs(integral - 1.0) < 0.01


class TestLogNormalPeriod:
    """Test log-normal period distribution."""

    def test_mean_log_period(self):
        """Mean of log10(P) matches mu parameter."""
        dist = LogNormalPeriod(mu_log_P=4.0, sigma_log_P=2.0)
        key = jax.random.PRNGKey(42)
        samples = dist.sample(key, 100000)
        log_samples = jnp.log10(samples)
        mean_log_P = jnp.mean(log_samples)
        assert jnp.abs(mean_log_P - 4.0) < 0.05

    def test_std_log_period(self):
        """Std of log10(P) matches sigma parameter."""
        dist = LogNormalPeriod(mu_log_P=4.0, sigma_log_P=2.0)
        key = jax.random.PRNGKey(42)
        samples = dist.sample(key, 100000)
        log_samples = jnp.log10(samples)
        std_log_P = jnp.std(log_samples)
        assert jnp.abs(std_log_P - 2.0) < 0.1


class TestThermalEccentricity:
    """Thermal f(e) = 2e up to each pair's Roche-lobe ceiling (Eggleton 1983 r_L)."""

    @staticmethod
    def _ceiling_numpy(P_days, m1, m2):
        """Independent float64 evaluation of 1 - max_i R_i / (r_L(q_i) a)."""
        from jaxstro.constants import GM_SUN_CGS, RSUN_CM

        from progenax import zams_radius

        def r_l(q):  # Eggleton (1983) Eq. 2
            return 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log(1 + q ** (1 / 3)))

        a = (GM_SUN_CGS * (m1 + m2) * (P_days * 86400.0) ** 2 / (4 * np.pi**2)) ** (
            1 / 3
        ) / RSUN_CM
        R1, R2 = np.asarray(zams_radius(jnp.asarray(m1))), np.asarray(
            zams_radius(jnp.asarray(m2))
        )
        return 1 - np.maximum(R1 / (r_l(m1 / m2) * a), R2 / (r_l(m2 / m1) * a))

    def test_ceiling_is_pericentre_roche_contact(self):
        """At e = e_max the fuller star exactly fills its lobe at pericentre."""
        from progenax.binaries.eccentricity import roche_eccentricity_ceiling

        P = np.array([3.0, 30.0, 300.0, 3.0e4, 5.0])
        m1 = np.array([1.0, 1.0, 10.0, 0.3, 60.0])
        m2 = np.array([1.0, 0.2, 3.0, 0.1, 30.0])
        got = np.asarray(
            roche_eccentricity_ceiling(jnp.asarray(P), jnp.asarray(m1), jnp.asarray(m2))
        )
        np.testing.assert_allclose(got, self._ceiling_numpy(P, m1, m2), rtol=1e-13)
        # a 1 + 0.2 Msun ZAMS pair at P = 30 d touches only above e = 0.95
        assert 0.95 < got[1] < 1.0

    def test_contact_pair_is_circular(self):
        """A pair that overfills a lobe even when circular gets e = 0."""
        P, m = jnp.array([0.2]), jnp.array([1.0])
        dist = ThermalEccentricity()
        assert float(dist.e_max(P, m, m)[0]) < 0.0
        e = dist.sample(jax.random.PRNGKey(0), P, m, m)
        assert float(e[0]) == 0.0
        assert float(dist.cdf(jnp.array([0.0]), P, m, m)[0]) == 1.0

    def test_thermal_within_ceiling(self):
        """(e / e_max)^2 is uniform on [0, 1] across mixed pairs (KS, p > 0.01)."""
        from scipy import stats

        key_p, key_m, key_e = jax.random.split(jax.random.PRNGKey(42), 3)
        n = 20000
        P = 10.0 ** jax.random.uniform(key_p, (n,), minval=0.5, maxval=6.0)
        m1 = 10.0 ** jax.random.uniform(key_m, (n,), minval=-1.0, maxval=1.5)
        m2 = 0.5 * m1
        dist = ThermalEccentricity()
        e = dist.sample(key_e, P, m1, m2)
        cap = dist.e_max(P, m1, m2)
        ok = np.asarray(cap > 0.0)
        assert bool(jnp.all(e <= jnp.where(cap > 0.0, cap, 0.0)))
        x = np.asarray((e / cap) ** 2)[ok]
        assert stats.kstest(x, "uniform").pvalue > 0.01

    def test_ppf_inverse_cdf(self):
        """CDF(PPF(u)) = u inside the support."""
        dist = ThermalEccentricity()
        u = jnp.array([0.0, 0.25, 0.49, 0.81, 0.999])
        P, m1, m2 = jnp.full(5, 100.0), jnp.full(5, 2.0), jnp.full(5, 1.0)
        e = dist.ppf(u, P, m1, m2)
        np.testing.assert_allclose(np.asarray(dist.cdf(e, P, m1, m2)), u, atol=1e-14)

    def test_canonical_moments_wide(self):
        """Wide pairs (e_max -> 1): <e> = 2 e_max / 3 and <e^2> = e_max^2 / 2.

        Reference: Jeans (1919); Heggie (1975) MNRAS 173, 729. At N = 5e4 the
        standard errors are 1.1e-3 and 1.3e-3; the bound 0.01 is about 8 sigma."""
        n = 50000
        P, m = jnp.full(n, 1.0e7), jnp.full(n, 1.0)
        dist = ThermalEccentricity()
        e = dist.sample(jax.random.PRNGKey(0), P, m, m)
        cap = float(dist.e_max(P[:1], m[:1], m[:1])[0])
        assert cap > 0.999
        assert jnp.abs(jnp.mean(e) - 2.0 * cap / 3.0) < 0.01
        assert jnp.abs(jnp.mean(e**2) - cap**2 / 2.0) < 0.01

    def test_eccentricity_gradient_in_period(self):
        """de/dP = sqrt(u) de_max/dP is finite and matches a central difference."""
        u = jnp.array([0.36])
        m1, m2 = jnp.array([1.0]), jnp.array([0.5])
        dist = ThermalEccentricity()

        def e_of(P):
            return dist.ppf(u, jnp.array([P]), m1, m2)[0]

        P0 = 20.0
        g = float(jax.grad(e_of)(P0))
        fd = [float((e_of(P0 + h) - e_of(P0 - h)) / (2 * h)) for h in (1e-2, 1e-3)]
        assert np.isfinite(g) and g > 0.0
        assert abs(g - fd[1]) <= 2.0 * abs(fd[0] - fd[1]) + 1e-12


class TestUniformEccentricity:
    """Test uniform eccentricity distribution."""

    def test_uniform_mean(self):
        """Mean eccentricity is (e_min + e_max) / 2."""
        dist = UniformEccentricity(e_min=0.1, e_max=0.9)
        key = jax.random.PRNGKey(42)
        samples = dist.sample(key, jnp.ones(100000))
        mean_e = jnp.mean(samples)
        assert jnp.abs(mean_e - 0.5) < 0.01


class TestIsotropicOrientations:
    """Test isotropic orbital orientation sampling."""

    def test_inclination_isotropic(self):
        """cos(i) is uniformly distributed for isotropic orientations."""
        key = jax.random.PRNGKey(42)
        inc, _, _, _ = sample_isotropic_orientations(key, 100000)
        cos_inc = jnp.cos(inc)
        # For isotropic: cos(i) ~ U(-1, 1), so mean = 0
        mean_cos_inc = jnp.mean(cos_inc)
        assert jnp.abs(mean_cos_inc) < 0.02

    def test_angles_uniform(self):
        """Ω, ω, M₀ are uniformly distributed in [0, 2π)."""
        key = jax.random.PRNGKey(42)
        _, Omega, omega, M_anom = sample_isotropic_orientations(key, 100000)

        expected_mean = jnp.pi  # Mean of U(0, 2π)
        for angle in [Omega, omega, M_anom]:
            mean_angle = jnp.mean(angle)
            assert jnp.abs(mean_angle - expected_mean) < 0.05


class TestSanaOBPeriod:
    """Test Sana+2012 O/B star period distribution."""

    def test_mean_shorter_than_solar_type(self):
        """O/B stars have shorter periods on average than solar-type stars."""
        from progenax.binaries import SanaOBPeriod

        sana_dist = SanaOBPeriod()
        solar_dist = LogNormalPeriod(mu_log_P=4.8, sigma_log_P=2.3)

        key = jax.random.PRNGKey(42)
        key1, key2 = jax.random.split(key)

        sana_samples = sana_dist.sample(key1, 50000)
        solar_samples = solar_dist.sample(key2, 50000)

        mean_sana = jnp.median(sana_samples)
        mean_solar = jnp.median(solar_samples)

        # O/B stars should have shorter periods
        assert mean_sana < mean_solar

    def test_log_slope_recovers_minus_055(self):
        """Recovered power-law index matches Sana+2012: p(log P) ~ (log P)^-0.55.

        The sampler draws x = log10(P) with p(x) ~ x^power on [0.3, 3.5], so a
        log-log histogram of x has slope = power. Measured -0.551 +/- 0.009 over
        seeds (max dev 0.020), so +/-0.08 is ~9 sigma; it also excludes the
        log-uniform case (slope 0) by ~7 sigma, making the test discriminating.

        Reference: Sana et al. (2012) Science 337, 444.
        """
        from progenax.binaries import SanaOBPeriod

        dist = SanaOBPeriod()  # power = -0.55, log10(P) in [0.3, 3.5]
        key = jax.random.PRNGKey(0)
        x = jnp.log10(dist.sample(key, 50000))

        counts, edges = jnp.histogram(
            x, bins=24, range=(dist.log_P_min, dist.log_P_max)
        )
        centers = 0.5 * (edges[1:] + edges[:-1])
        mask = counts > 0
        slope = jnp.polyfit(jnp.log(centers[mask]), jnp.log(counts[mask]), 1)[0]

        assert jnp.abs(slope - dist.power) < 0.08, (
            f"Recovered log-slope {float(slope):.3f}, expected {dist.power} (Sana+2012)"
        )


class TestSanaOBPeriodDistribution:
    """B4-9: SanaOBPeriod exposes the full pdf/cdf/ppf protocol (truncated power law)."""

    def test_ppf_inverts_cdf(self):
        from progenax.binaries import SanaOBPeriod

        d = SanaOBPeriod()
        u = jnp.array([0.05, 0.25, 0.5, 0.75, 0.95])
        assert jnp.allclose(d.cdf(d.ppf(u)), u, atol=1e-10)

    def test_cdf_endpoints(self):
        from progenax.binaries import SanaOBPeriod

        d = SanaOBPeriod()
        assert jnp.abs(d.cdf(10.0**d.log_P_min)) < 1e-12
        assert jnp.abs(d.cdf(10.0**d.log_P_max) - 1.0) < 1e-12

    def test_pdf_normalized(self):
        from progenax.binaries import SanaOBPeriod

        d = SanaOBPeriod()
        P = jnp.logspace(d.log_P_min, d.log_P_max, 20000)
        integral = jnp.trapezoid(d.pdf(P), P)
        assert jnp.abs(integral - 1.0) < 1e-3

    def test_ppf_inverts_cdf_log_uniform_branch(self):
        """alpha=-1 (Öpik) branch also satisfies cdf(ppf(u))=u."""
        from progenax.binaries import SanaOBPeriod

        d = SanaOBPeriod(power=-1.0)
        u = jnp.array([0.1, 0.5, 0.9])
        assert jnp.allclose(d.cdf(d.ppf(u)), u, atol=1e-10)

    def test_default_range_is_sana_2012(self):
        """Default log_P range matches Sana 2012 Fig.2: P ~ 1.4 d (logP=0.15) to ~9 yr (3.5)."""
        from progenax.binaries import SanaOBPeriod

        d = SanaOBPeriod()
        assert d.log_P_min == 0.15, (
            "Sana 2012 Fig.2 fits down to P~1.4d (logP~0.15), not 0.3"
        )
        assert d.log_P_max == 3.5

    def test_nonpositive_log_p_min_raises(self):
        """log_P_min <= 0 is out of domain: p(logP) ∝ (logP)^power undefined for logP<=0.

        Fail fast at construction with a clear ValueError, not a cryptic
        ZeroDivisionError deep inside sample/ppf.
        """
        from progenax.binaries import SanaOBPeriod

        with pytest.raises(ValueError, match="log_P_min"):
            SanaOBPeriod(log_P_min=0.0)
        with pytest.raises(ValueError, match="log_P_min"):
            SanaOBPeriod(log_P_min=-0.5)
        # valid construction still works
        assert SanaOBPeriod(log_P_min=0.15).log_P_min == 0.15


class TestLogisticThermalEccentricity:
    """Test the LogisticThermalEccentricity circular->thermal heuristic."""

    def test_short_periods_more_circular(self):
        """Short periods (P < 10d) are more circular than long periods (P > 1000d)."""
        from progenax.binaries import LogisticThermalEccentricity

        dist = LogisticThermalEccentricity()
        key = jax.random.PRNGKey(42)

        # Short periods: P ~ 1-10 days (tidally circularized)
        periods_short = jnp.full(10000, 5.0)
        m = jnp.ones(10000)
        e_short = dist.sample(key, periods_short, m, m)

        # Long periods: P ~ 1000-10000 days (thermal-like)
        key = jax.random.PRNGKey(43)
        periods_long = jnp.full(10000, 5000.0)
        e_long = dist.sample(key, periods_long, m, m)

        mean_e_short = jnp.mean(e_short)
        mean_e_long = jnp.mean(e_long)

        # Short periods should be more circular (lower e)
        assert mean_e_short < mean_e_long


class TestFaithfulMoeEccentricity:
    """4c: faithful Moe & Di Stefano (2017) eccentricity p(e) ∝ e^η(logP, M1).

    §9.2 Eq. 17 (late-type 0.8<M1<3 M☉):  η = 0.6 - 0.7/(logP - 0.5).
    §9.2 Eq. 18 (early-type M1>7 M☉):      η = 0.9 - 0.2/(logP - 0.5).
    Interpolate linearly in M1 for 3 <= M1 <= 7. e ∝ e^η on [0, e_max].
    """

    def test_eta_eq17_late_type(self):
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        # logP=3, M1=1: 0.6 - 0.7/2.5 = 0.32 ; logP=6: 0.6 - 0.7/5.5 ~ 0.473
        eta3 = moe.eta(jnp.array([1e3]), jnp.array([1.0]))
        eta6 = moe.eta(jnp.array([1e6]), jnp.array([1.0]))
        assert jnp.allclose(eta3, 0.6 - 0.7 / 2.5, atol=1e-6)
        assert jnp.allclose(eta6, 0.6 - 0.7 / 5.5, atol=1e-6)

    def test_eta_eq18_early_type(self):
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        # logP=3, M1=20: 0.9 - 0.2/2.5 = 0.82 ; logP=1: 0.9 - 0.2/0.5 = 0.5
        assert jnp.allclose(
            moe.eta(jnp.array([1e3]), jnp.array([20.0])), 0.9 - 0.2 / 2.5, atol=1e-6
        )
        assert jnp.allclose(
            moe.eta(jnp.array([1e1]), jnp.array([20.0])), 0.9 - 0.2 / 0.5, atol=1e-6
        )

    def test_eta_interpolates_intermediate_mass(self):
        """M1=5 (midpoint of 3-7) is halfway between Eq.17 and Eq.18."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        P = jnp.array([1e3])
        late = 0.6 - 0.7 / 2.5
        early = 0.9 - 0.2 / 2.5
        assert jnp.allclose(
            moe.eta(P, jnp.array([5.0])), 0.5 * (late + early), atol=1e-6
        )

    def test_sampled_mean_matches_eta(self):
        """<e> of e^η on [0, e_max_eff(P)] is e_max_eff (η+1)/(η+2)."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        key = jax.random.PRNGKey(0)
        P = jnp.full(200000, 1e3)
        M = jnp.full(200000, 20.0)  # eta = 0.82
        eta = 0.9 - 0.2 / 2.5
        e = moe.sample(key, P, M)
        # At P=1e3 d the Roche cap (Moe Eq.3) is e_max(P)=1-(500)^(-2/3)=0.984.
        emax_eff = 1.0 - (1e3 / 2.0) ** (-2.0 / 3.0)
        expected = emax_eff * (eta + 1.0) / (eta + 2.0)
        assert jnp.abs(jnp.mean(e) - expected) < 0.01, (
            f"<e>={float(jnp.mean(e)):.3f} vs {expected:.3f}"
        )

    def test_emax_follows_roche_eq3(self):
        """e_max(P) = 1 - (P/2 days)^(-2/3) for P>2 d (Moe & Di Stefano 2017 Eq. 3)."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        P = jnp.array([10.0, 100.0, 1000.0])
        expected = 1.0 - (P / 2.0) ** (-2.0 / 3.0)
        got = moe.e_max_of_period(P)
        assert jnp.allclose(got, expected, atol=1e-6), f"{got} vs {expected}"
        # P=10 d -> e_max ~ 0.658
        assert jnp.abs(float(moe.e_max_of_period(jnp.array([10.0]))[0]) - 0.658) < 1e-3

    def test_emax_circular_at_and_below_2_days(self):
        """P <= 2 d (Roche/contact limit) -> e_max = 0 (forced circular)."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        got = moe.e_max_of_period(jnp.array([2.0, 1.0, 0.5]))
        assert jnp.all(got == 0.0), f"{got}"

    def test_emax_long_period_is_eq3_without_cap(self):
        """At long P the ceiling is Eq. 3 itself (no numerical cap), below 1."""
        from progenax.binaries import MoeEccentricity

        P = jnp.array([1e4, 1e6, 1e8])
        got = MoeEccentricity().e_max_of_period(P)
        np.testing.assert_allclose(got, 1.0 - (P / 2.0) ** (-2.0 / 3.0), rtol=1e-15)
        assert jnp.all(got < 1.0) and float(got[-1]) > 0.99

    def test_no_roche_overflow_short_period(self):
        """No sampled e exceeds e_max(P) at short period (Roche-lobe physical)."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        key = jax.random.PRNGKey(7)
        P = jnp.full(20000, 10.0)
        M = jnp.full(20000, 20.0)  # early-type: eta(logP=1)=0.5 (NOT circular)
        e = moe.sample(key, P, M)
        emax10 = float(moe.e_max_of_period(jnp.array([10.0]))[0])  # ~0.658
        assert float(jnp.max(e)) <= emax10 + 1e-6, (
            f"max e {float(jnp.max(e))} > e_max(10d) {emax10}"
        )

    def test_sample_grad_finite_wrt_period(self):
        """d<e>/d(period scale) is finite (new P-dependence via e_max(P))."""
        from progenax.binaries import MoeEccentricity

        key = jax.random.PRNGKey(8)
        M = jnp.full(4000, 20.0)

        def loss(scale):
            P = jnp.full(4000, 50.0) * scale
            return jnp.mean(MoeEccentricity().sample(key, P, M))

        g = jax.grad(loss)(1.0)
        assert jnp.isfinite(g), f"grad wrt period scale = {g}"

    def test_short_period_circularizes(self):
        """Very short P (eta <= -1) returns near-circular e ~ 0."""
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        key = jax.random.PRNGKey(1)
        P = jnp.full(20000, 10.0**0.6)  # late eta=-6.4, early eta=-1.1 -> circular
        e = moe.sample(key, P, jnp.full(20000, 1.0))
        assert jnp.mean(e) < 0.05, f"<e>={float(jnp.mean(e)):.3f} should be ~circular"

    def test_pdf_normalized(self):
        from progenax.binaries import MoeEccentricity

        moe = MoeEccentricity()
        P = jnp.array([1e3])
        M = jnp.array([20.0])
        # Integrate over [0, e_max_eff(P)] where the Roche cap (Eq.3) places support.
        emax_eff = 1.0 - (1e3 / 2.0) ** (-2.0 / 3.0)
        e = jnp.linspace(0.0, float(emax_eff), 20000)
        integral = jnp.trapezoid(moe.pdf(e, P, M).ravel(), e)
        assert jnp.abs(integral - 1.0) < 1e-3

    def test_period_gradient_matches_fd(self):
        """d<e>/d(period scale) (FD vs autodiff) through eta(log P) and e_max(P)."""
        from progenax.binaries import MoeEccentricity

        key = jax.random.PRNGKey(3)
        M = jnp.full(4000, 20.0)

        def loss(scale):
            P = jnp.full(4000, 1e3) * scale
            return jnp.mean(MoeEccentricity().sample(key, P, M))

        g_ad = jax.grad(loss)(1.0)
        rel = min(
            float(
                jnp.abs(g_ad - (loss(1.0 + h) - loss(1.0 - h)) / (2.0 * h))
                / jnp.abs(g_ad)
            )
            for h in (1e-3, 1e-4, 1e-5)
        )
        assert jnp.isfinite(g_ad) and rel < 1e-5, (
            f"Moe period grad FD rel-err {rel:.2e}"
        )


class TestMassDependentOrbits:
    """Test mass-dependent orbital parameter sampling."""

    def test_routes_by_mass(self):
        """Low-mass and high-mass stars get different distributions."""
        from progenax.binaries import (
            LogNormalPeriod,
            MassDependentBinaryConfig,
            MoeEccentricity,
            SanaOBPeriod,
            ThermalEccentricity,
            sample_mass_dependent_orbits,
        )

        config = MassDependentBinaryConfig(
            m_break=8.0,
            low_mass_period=LogNormalPeriod(mu_log_P=4.8, sigma_log_P=2.3),
            high_mass_period=SanaOBPeriod(),
            low_mass_eccentricity=ThermalEccentricity(),
            high_mass_eccentricity=MoeEccentricity(),
        )

        # Create many low-mass and high-mass stars
        masses_low = jnp.full(5000, 1.0)  # 1 Msun (solar-type)
        masses_high = jnp.full(5000, 20.0)  # 20 Msun (O-star)

        key = jax.random.PRNGKey(42)
        key1, key2 = jax.random.split(key)

        periods_low, _ = sample_mass_dependent_orbits(
            masses_low, 0.5 * masses_low, config, key1
        )
        periods_high, _ = sample_mass_dependent_orbits(
            masses_high, 0.5 * masses_high, config, key2
        )

        median_period_low = jnp.median(periods_low)
        median_period_high = jnp.median(periods_high)

        # High-mass stars (Sana) should have shorter periods than low-mass (log-normal)
        assert median_period_high < median_period_low


class TestBinarySamplingDifferentiability:
    """Reparameterization gradients through the period/eccentricity samplers.

    Each sampler is an inverse-CDF or location-scale reparameterization, so
    mean(samples) is a smooth, differentiable function of the distribution
    parameters at fixed key. These tests assert gradient *correctness* (against a
    finite difference or a closed form), not merely finiteness, since the
    differentiable-IC pipeline relies on these gradients (gradient-validation).
    """

    def test_sana_power_gradient_matches_finite_difference(self):
        """d<log10 P>/d(power) for SanaOB matches a central finite difference.

        The Sana sampler inverts a power-law CDF via jnp.power, so the gradient
        w.r.t. the index is non-trivial. With a fixed key the loss is
        deterministic, so autodiff must match a central difference to <1e-5
        (h-sweep to bracket the truncation/round-off sweet spot).
        """
        from progenax.binaries import SanaOBPeriod

        key = jax.random.PRNGKey(0)

        def loss(power):
            return jnp.mean(jnp.log10(SanaOBPeriod(power=power).sample(key, 20000)))

        p0 = -0.55
        g_ad = jax.grad(loss)(p0)
        assert jnp.isfinite(g_ad)

        rel_errs = []
        for h in (1e-3, 1e-4, 1e-5):
            g_fd = (loss(p0 + h) - loss(p0 - h)) / (2.0 * h)
            rel_errs.append(
                float(jnp.abs(g_ad - g_fd) / (jnp.abs(g_ad) + jnp.abs(g_fd) + 1e-12))
            )
        assert min(rel_errs) < 1e-5, f"min FD rel-err {min(rel_errs):.2e}"

    def test_lognormal_location_gradient_is_unity(self):
        """d<log10 P>/d(mu) = 1 exactly (log10 P = mu + sigma*z)."""
        from progenax.binaries import LogNormalPeriod

        key = jax.random.PRNGKey(1)
        g = jax.grad(
            lambda mu: jnp.mean(
                jnp.log10(LogNormalPeriod(mu_log_P=mu).sample(key, 20000))
            )
        )(4.8)
        assert jnp.isfinite(g)
        assert jnp.abs(g - 1.0) < 1e-6, f"d<log10P>/dmu={float(g):.6f}, expected 1"

    def test_thermal_period_gradient_is_exact(self):
        """e = e_max sqrt(u) with 1 - e_max proportional to a^-1, i.e. to P^(-2/3),
        so d<e>/d ln P = <sqrt(u) (2/3)(1 - e_max)> exactly at a fixed key."""
        from progenax.binaries import ThermalEccentricity

        key = jax.random.PRNGKey(2)
        n = 20000
        P = jnp.geomspace(10.0, 1.0e5, n)
        m1, m2 = jnp.full(n, 1.0), jnp.full(n, 0.4)
        dist = ThermalEccentricity()
        u = jax.random.uniform(key, (n,))  # the sampler draws this exact u
        cap = dist.e_max(P, m1, m2)
        assert bool(jnp.all(cap > 0.0))
        expected = jnp.mean(jnp.sqrt(u) * (2.0 / 3.0) * (1.0 - cap))
        g = jax.grad(lambda s: jnp.mean(dist.sample(key, P * jnp.exp(s), m1, m2)))(0.0)
        assert jnp.isfinite(g)
        assert jnp.abs(g - expected) <= 1e-13 * jnp.abs(expected)

    def test_lognormal_ppf_exact_quantile_and_parameter_grad(self):
        """LogNormalPeriod.ppf inverts the CDF in both tails; parameter derivatives
        are exact on every float64 uniform in [0, 1). d P/d u = 1/pdf is
        infinite at u = 0, as it is for the distribution, so it is not tested."""
        from progenax.binaries import LogNormalPeriod

        u = jnp.array([0.0, 1e-300, 1e-12, 0.5, 1 - 1e-12, 1 - 2.0**-53])
        dist = LogNormalPeriod()
        P = dist.ppf(u)
        assert P[0] == 0.0
        np.testing.assert_allclose(dist.cdf(P[1:]), u[1:], rtol=1e-12)

        def ppf_mu(mu):
            return LogNormalPeriod(mu_log_P=mu, sigma_log_P=2.3).ppf(u)

        d_mu = jax.jacfwd(ppf_mu)(4.8)
        np.testing.assert_allclose(d_mu, P * jnp.log(10.0), rtol=1e-14)

    def test_thermal_ppf_exact_and_period_grad(self):
        """ThermalEccentricity.ppf = e_max sqrt(u) exactly; d e/d ln P =
        sqrt(u) (2/3)(1 - e_max) everywhere, including u = 0."""
        from progenax.binaries import ThermalEccentricity

        u = jnp.array([0.0, 1e-300, 0.25, 1 - 2.0**-53])
        P, m1, m2 = jnp.full(4, 300.0), jnp.full(4, 3.0), jnp.full(4, 1.0)
        dist = ThermalEccentricity()
        cap = dist.e_max(P, m1, m2)
        np.testing.assert_array_equal(dist.ppf(u, P, m1, m2), cap * jnp.sqrt(u))
        d = jax.jacfwd(lambda s: dist.ppf(u, P * jnp.exp(s), m1, m2))(0.0)
        np.testing.assert_allclose(
            d, jnp.sqrt(u) * (2.0 / 3.0) * (1.0 - cap), rtol=1e-13, atol=0.0
        )


class TestSanaOBPeriodAlphaMinusOne:
    """B4-2 regression: SanaOBPeriod must be finite + grad-safe at the alpha=-1 index.

    The historical bug raised ZeroDivisionError in sample() and returned a NaN
    gradient at power=-1 (the IMF-B5 double-where trap, population.py:283). The
    alpha=-1 member must ALSO be the true alpha->-1 limit of the power-law family
    (log-uniform in log10 P), i.e. continuous across -1 (finding B4-2b).

    Reference: Sana et al. (2012); power=-1 is the Opik/log-uniform special case.
    """

    def test_sample_finite_at_power_minus_one(self):
        from progenax.binaries import SanaOBPeriod

        key = jax.random.PRNGKey(0)
        s = SanaOBPeriod(power=-1.0).sample(key, 200)
        assert jnp.all(jnp.isfinite(s)) and jnp.all(s > 0)

    def test_power_minus_one_matches_general_limit(self):
        """B4-2b: the alpha=-1 special case must equal the alpha->-1 limit of the
        general inverse-CDF (same key => same u draws => same per-sample log P)."""
        from progenax.binaries import SanaOBPeriod

        key = jax.random.PRNGKey(1)
        x_exact = jnp.log10(SanaOBPeriod(power=-1.0).sample(key, 5000))
        x_near = jnp.log10(SanaOBPeriod(power=-1.0 + 1e-6).sample(key, 5000))
        dev = float(jnp.max(jnp.abs(x_exact - x_near)))
        assert dev < 1e-3, (
            f"alpha=-1 branch deviates from the alpha->-1 limit by {dev:.2e}"
        )

    def test_grad_finite_at_power_minus_one(self):
        from progenax.binaries import SanaOBPeriod

        key = jax.random.PRNGKey(2)

        def loss(p):
            return jnp.mean(jnp.log10(SanaOBPeriod(power=p).sample(key, 2000)))

        assert jnp.isfinite(jax.grad(loss)(-1.0))


class TestMassDependentBinaryConfigPyTree:
    """B4-4 regression: MassDependentBinaryConfig must be a proper JAX PyTree.

    A frozen @dataclass registers as ONE opaque leaf, so its submodule array
    leaves are invisible to tree_map/vmap/grad over the config (the docstring's
    'JIT-native' claim does not hold). An eqx.Module exposes the inner leaves.
    """

    def test_config_is_pytree(self):
        import jax.tree_util as jtu

        from progenax.binaries import (
            LogNormalPeriod,
            MassDependentBinaryConfig,
            MoeEccentricity,
            SanaOBPeriod,
            ThermalEccentricity,
        )

        cfg = MassDependentBinaryConfig(
            m_break=8.0,
            low_mass_period=LogNormalPeriod(),
            high_mass_period=SanaOBPeriod(),
            low_mass_eccentricity=ThermalEccentricity(),
            high_mass_eccentricity=MoeEccentricity(),
        )
        leaves = jtu.tree_leaves(cfg)
        assert len(leaves) > 1, f"config is not a PyTree (tree_leaves={len(leaves)})"


class TestMoreSamplerGradients:
    """B4-15: FD-vs-autodiff grad-checks for the samplers that lacked them
    (Moe eccentricity, Uniform eccentricity, LogUniform period). Fixed key =>
    deterministic loss => autodiff must match a central finite difference.
    """

    def test_logistic_thermal_period_gradient_matches_fd(self):
        from progenax.binaries import LogisticThermalEccentricity

        key = jax.random.PRNGKey(0)
        periods = jnp.logspace(0.5, 3.5, 4000)  # fixed period grid
        m1, m2 = jnp.full(4000, 1.0), jnp.full(4000, 0.5)

        def loss(s):
            return jnp.mean(
                LogisticThermalEccentricity().sample(key, periods * jnp.exp(s), m1, m2)
            )

        s0 = 0.0
        g_ad = jax.grad(loss)(s0)
        assert jnp.isfinite(g_ad)
        rel = min(
            float(
                jnp.abs(g_ad - (loss(s0 + h) - loss(s0 - h)) / (2.0 * h))
                / (jnp.abs(g_ad) + 1e-12)
            )
            for h in (1e-3, 1e-4, 1e-5)
        )
        assert rel < 1e-5, f"logistic period grad FD rel-err {rel:.2e}"

    def test_uniform_eccentricity_emax_gradient(self):
        from progenax.binaries import UniformEccentricity

        key = jax.random.PRNGKey(1)
        # e = e_min + u(e_max - e_min)  =>  d<e>/d(e_max) = <u>
        expected = jnp.mean(jax.random.uniform(key, (20000,)))
        g = jax.grad(
            lambda em: jnp.mean(
                UniformEccentricity(e_min=0.0, e_max=em).sample(key, jnp.ones(20000))
            )
        )(0.9)
        assert jnp.isfinite(g) and jnp.abs(g - expected) < 1e-6
        assert jnp.abs(g - 0.5) < 0.02

    def test_loguniform_period_logpmax_gradient(self):
        from progenax.binaries import LogUniformPeriod

        key = jax.random.PRNGKey(2)
        # log10 P = lo + u (hi - lo)  =>  d<log10 P>/d(hi) = <u>
        expected = jnp.mean(jax.random.uniform(key, (20000,)))
        g = jax.grad(
            lambda hi: jnp.mean(
                jnp.log10(
                    LogUniformPeriod(log_P_min=0.0, log_P_max=hi).sample(key, 20000)
                )
            )
        )(8.0)
        assert jnp.isfinite(g) and jnp.abs(g - expected) < 1e-6
        assert jnp.abs(g - 0.5) < 0.02


class TestDistributionProtocols:
    """B4-9: samplers satisfy the runtime_checkable Period/Eccentricity protocols."""

    def test_period_distributions_conform(self):
        from progenax.binaries import LogNormalPeriod, LogUniformPeriod, SanaOBPeriod
        from progenax.protocols import PeriodDistribution

        for d in (LogUniformPeriod(), LogNormalPeriod(), SanaOBPeriod()):
            assert isinstance(d, PeriodDistribution), type(d).__name__

    def test_eccentricity_laws_conform(self):
        """Every eccentricity law draws from (key, periods, m1, m2)."""
        from progenax.binaries import (
            LogisticThermalEccentricity,
            MoeEccentricity,
            ThermalEccentricity,
            UniformEccentricity,
        )
        from progenax.protocols import EccentricityDistribution

        laws = (
            ThermalEccentricity(),
            UniformEccentricity(),
            LogisticThermalEccentricity(),
            MoeEccentricity(),
        )
        P, m1 = jnp.array([30.0, 3.0e3]), jnp.array([1.0, 10.0])
        for d in laws:
            assert isinstance(d, EccentricityDistribution), type(d).__name__
            e = d.sample(jax.random.PRNGKey(0), P, m1, 0.5 * m1)
            assert e.shape == P.shape and bool(jnp.all((e >= 0.0) & (e < 1.0)))
