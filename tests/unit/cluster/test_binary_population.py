"""Binary systems and single stars in one equilibrium (BinaryPopulationCluster).

Checks the exact single/binary budgets, the in-bin primary-mass inverse, the radial
binary fraction of both constructors (dynamical segregation, Engine A; primordial
profiles, Engine B), and sampled populations against the model.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.units import STELLAR

from progenax import PlummerProfile
from progenax.binaries.companions import IndependentCompanions, MoeCompanions
from progenax.binaries.eccentricity import ThermalEccentricity
from progenax.binaries.period import LogUniformPeriod
from progenax.imf import PowerLawIMF
from progenax.imf.binary import BinaryIMF, FlatMassRatio
from progenax.profiles.limepy_multimass import _bin_binary_population

KROUPA = PowerLawIMF.kroupa()
RANGE = (float(KROUPA.m_min), float(KROUPA.m_max))


class TestBudgets:
    def test_moe_budgets_sum_to_population(self):
        m_j, M_j, is_b, _ = _bin_binary_population(KROUPA, MoeCompanions(), 6, RANGE)
        b = BinaryIMF.moe2017(KROUPA)
        N_j = M_j / m_j
        np.testing.assert_allclose(jnp.sum(M_j), b.mean_system_mass(), rtol=1e-14)
        np.testing.assert_allclose(jnp.sum(N_j), 1.0, rtol=1e-14)
        np.testing.assert_allclose(
            jnp.sum(N_j[is_b]), b.binary_fraction_overall(), rtol=1e-14
        )

    def test_constant_fraction_flat_q_closed_form(self):
        """f = 0.5, q ~ U(0.1, 1): F = 0.5 exactly; binary mass per primary bin is
        (1 + <q>) = 1.55 times the singles' mean primary."""
        comps = IndependentCompanions(
            0.5, FlatMassRatio(q_min=0.1), LogUniformPeriod(), ThermalEccentricity()
        )
        m_j, M_j, is_b, _ = _bin_binary_population(KROUPA, comps, 4, RANGE)
        N_j = M_j / m_j
        np.testing.assert_allclose(jnp.sum(N_j[is_b]), 0.5, rtol=1e-14)
        np.testing.assert_allclose(m_j[is_b] / m_j[~is_b], 1.55, rtol=1e-14)


class TestCompanionConsistency:
    def test_given_binary_matches_sample(self):
        m1 = jnp.geomspace(0.1, 50.0, 64)
        for comps in (
            MoeCompanions(),
            IndependentCompanions(
                0.5, FlatMassRatio(), LogUniformPeriod(), ThermalEccentricity()
            ),
        ):
            key = jax.random.PRNGKey(3)
            is_b, full = comps.sample(key, m1, G=STELLAR.G, day_in_time_units=1.0)
            given = comps.sample_given_binary(
                key, m1, G=STELLAR.G, day_in_time_units=1.0
            )
            sel = np.asarray(is_b)
            for a, b in zip(full, given):
                np.testing.assert_array_equal(np.asarray(a)[sel], np.asarray(b)[sel])

    def test_moe_matches_binary_imf(self):
        m = jnp.geomspace(0.08, 100.0, 41)
        b = BinaryIMF.moe2017(KROUPA)
        c = MoeCompanions()
        np.testing.assert_array_equal(
            c.companion_probability(m), b._get_binary_fraction(m)
        )
        np.testing.assert_array_equal(c.mean_mass_ratio(m), b._mean_q(m))


@pytest.fixture(scope="module")
def segregated():
    from progenax.cluster.binary_population import BinaryPopulationCluster

    return BinaryPopulationCluster.from_mass_segregation(
        KROUPA, MoeCompanions(), 4, W0=6.0, g=1.5, delta=0.5
    )


@pytest.fixture(scope="module")
def primordial():
    from progenax.cluster.binary_population import BinaryPopulationCluster

    return BinaryPopulationCluster.from_density_profiles(
        KROUPA, MoeCompanions(), PlummerProfile(r_h=1.0), PlummerProfile(r_h=0.6)
    )


def _number_weighted_mean(c, n_j_fn, r_t):
    x, w = np.polynomial.legendre.leggauss(400)
    r = jnp.asarray(0.5 * r_t * (x + 1.0))
    n = jnp.sum(n_j_fn(r), axis=-1) * r**2
    return float(jnp.sum(w * c.binary_fraction_profile(r) * n) / jnp.sum(w * n))


@pytest.mark.slow
class TestMassSegregation:
    def test_profile_averages_to_global_fraction(self, segregated):
        c, mdl = segregated, segregated.model
        F = float(jnp.sum(jnp.where(c.is_binary_j, c.panel_cumulative_j[:, -1], 0.0)))

        def n_j(r):
            rho = mdl.solution.density_components(r / mdl.r_c)
            return mdl.alpha_j * rho / mdl.m_j

        mean = _number_weighted_mean(c, n_j, float(mdl.r_t))
        np.testing.assert_allclose(mean, F, rtol=1e-8)

    def test_binaries_concentrated(self, segregated):
        r = jnp.array([1e-4, 1.0, 4.0, 8.0])
        f = np.asarray(segregated.binary_fraction_profile(r))
        assert np.all(np.diff(f) < 0.0)

    def test_inverse_cdf_round_trip(self, segregated):
        from jaxstro.numerics.rootfinding import certified_ppf

        import progenax.cluster.binary_population as bp

        c = segregated
        law = bp._InBinMasses(c.primary_imf, c.companions)
        j = 6  # binaries of the second primary bin
        e, cum = c.panel_edges_j[j], c.panel_cumulative_j[j]

        def round_trip(u):
            k = jnp.clip(
                jnp.searchsorted(cum, u * cum[-1], side="right") - 1, 0, e.shape[0] - 2
            )
            args = (law, e[k], cum[k], c.is_binary_j[j], cum[-1])
            x = certified_ppf(bp._ppf_cdf, args, u, e[k], e[k + 1], pdf=bp._ppf_pdf)
            return bp._ppf_cdf(x, args)

        u = jnp.linspace(1e-6, 1.0 - 1e-6, 257)
        np.testing.assert_allclose(jax.vmap(round_trip)(u), u, atol=1e-14)

    def test_sample(self, segregated):
        n = 4000
        ic = segregated.sample_cluster(jax.random.PRNGKey(0), n, units=STELLAR)
        sid = np.asarray(ic.primordial_system_id)
        sec = np.asarray(ic.is_primordial_secondary)
        comp = np.asarray(ic.component_id)
        F = float(
            jnp.sum(
                jnp.where(
                    segregated.is_binary_j, segregated.panel_cumulative_j[:, -1], 0.0
                )
            )
        )
        fb = sec.sum() / n
        assert abs(fb - F) < 4.0 * np.sqrt(F * (1 - F) / n)
        # Secondaries belong to binary components only.
        assert np.all(np.asarray(segregated.is_binary_j)[comp[sec]])
        assert np.unique(sid).size == n


@pytest.mark.slow
class TestPrimordialProfiles:
    def test_profile_averages_to_global_fraction(self, primordial):
        c, mdl = primordial, primordial.model
        F = float(c.panel_cumulative_j[1, -1] / jnp.sum(c.panel_cumulative_j[:, -1]))

        def n_j(r):
            return mdl.engine_b.potential.component_density(r) / mdl.m_j

        mean = _number_weighted_mean(c, n_j, float(mdl.r_t))
        np.testing.assert_allclose(mean, F, rtol=1e-8)

    def test_identical_profiles_give_constant_fraction(self):
        from progenax.cluster.binary_population import BinaryPopulationCluster

        c = BinaryPopulationCluster.from_density_profiles(
            KROUPA, MoeCompanions(), PlummerProfile(r_h=1.0), PlummerProfile(r_h=1.0)
        )
        F = float(c.panel_cumulative_j[1, -1] / jnp.sum(c.panel_cumulative_j[:, -1]))
        r = jnp.geomspace(1e-3, 0.9 * float(c.model.r_t), 9)
        np.testing.assert_allclose(c.binary_fraction_profile(r), F, rtol=1e-12)

    def test_concentrated_binaries(self, primordial):
        r = jnp.array([1e-4, 0.3, 1.0, 3.0])
        f = np.asarray(primordial.binary_fraction_profile(r))
        assert np.all(np.diff(f) < 0.0)
        assert f[0] > 0.5


@pytest.mark.slow
class TestGradients:
    """Forward-mode derivatives of f_b(r) against central differences."""

    def test_mass_segregation_delta(self):
        import diffrax

        from progenax.cluster.binary_population import BinaryPopulationCluster

        def fb(delta):
            c = BinaryPopulationCluster.from_mass_segregation(
                KROUPA,
                MoeCompanions(),
                3,
                W0=6.0,
                g=1.5,
                delta=delta,
                adjoint=diffrax.ForwardMode(),
            )
            return c.binary_fraction_profile(jnp.array(1.0))

        d0, h = 0.5, 1e-4
        _, ad = jax.jvp(fb, (d0,), (1.0,))
        fd = (fb(d0 + h) - fb(d0 - h)) / (2 * h)
        np.testing.assert_allclose(ad, fd, rtol=1e-5)

    def test_primordial_binary_radius(self):
        from progenax.cluster.binary_population import BinaryPopulationCluster

        def fb(r_h):
            c = BinaryPopulationCluster.from_density_profiles(
                KROUPA,
                MoeCompanions(),
                PlummerProfile(r_h=1.0),
                PlummerProfile(r_h=r_h),
            )
            return c.binary_fraction_profile(jnp.array(0.5))

        x0, h = 0.6, 1e-5
        _, ad = jax.jvp(fb, (x0,), (1.0,))
        fd = (fb(x0 + h) - fb(x0 - h)) / (2 * h)
        np.testing.assert_allclose(ad, fd, rtol=1e-6)
