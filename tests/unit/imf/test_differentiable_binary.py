"""Tests for DifferentiableBinaryFraction and DifferentiableBinaryModel.

TDD: These tests are written BEFORE the implementation.
"""

import equinox as eqx
import jax
import numpy as np
import pytest
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class TestDifferentiableBinaryFraction:
    """Test the smooth mass-dependent binary fraction model."""

    def test_import(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        assert DifferentiableBinaryFraction is not None

    def test_from_moe2017_factory(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        assert hasattr(dbf, "a")
        assert hasattr(dbf, "b")

    def test_returns_fraction_in_0_1(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        for m in [0.1, 0.5, 1.0, 5.0, 20.0]:
            fb = dbf(jnp.float64(m))
            assert 0.0 < float(fb) < 1.0, f"f_b({m}) = {float(fb)} not in (0, 1)"

    def test_increases_with_mass(self):
        """Moe+2017: binary fraction increases from M-dwarfs to O-stars."""
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        fb_low = float(dbf(jnp.float64(0.3)))
        fb_high = float(dbf(jnp.float64(10.0)))
        assert fb_high > fb_low, f"f_b should increase with mass: {fb_low} vs {fb_high}"

    def test_matches_moe2017_within_10pct(self):
        """Smooth fit should be within ~10% of step function at representative masses."""
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        # Moe+2017 Table 13 values at representative masses
        expected = [(0.75, 0.44), (1.5, 0.50), (7.5, 0.80)]
        for m, fb_expected in expected:
            fb_actual = float(dbf(jnp.float64(m)))
            assert abs(fb_actual - fb_expected) < 0.10, (
                f"m={m}: expected {fb_expected}, got {fb_actual}"
            )

    def test_differentiable_wrt_a(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        grad = jax.grad(
            lambda a: DifferentiableBinaryFraction(a=a, b=dbf.b, c=dbf.c)(1.0)
        )(dbf.a)
        assert jnp.isfinite(grad)
        assert float(grad) != 0.0

    def test_differentiable_wrt_b(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        grad = jax.grad(
            lambda b: DifferentiableBinaryFraction(a=dbf.a, b=b, c=dbf.c)(2.0)
        )(dbf.b)
        assert jnp.isfinite(grad)
        assert float(grad) != 0.0

    def test_vmap_compatible(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        masses = jnp.array([0.3, 1.0, 5.0, 20.0])
        fbs = jax.vmap(dbf)(masses)
        assert fbs.shape == (4,)
        assert jnp.all(jnp.isfinite(fbs))

    def test_is_equinox_module(self):
        import equinox as eqx

        from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

        dbf = DifferentiableBinaryFraction.from_moe2017()
        assert isinstance(dbf, eqx.Module)


class TestDifferentiableBinaryModel:
    """Hard labels, reparameterized q, exact label-replacement gradients."""

    def _draws(self, n, seed=42):
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
        return jax.random.uniform(k1, (n,)), jax.random.uniform(k2, (n,))

    def test_moe2017_factory_q_min(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryModel

        model = DifferentiableBinaryModel.moe2017()
        assert model.q_min == 0.1
        assert not hasattr(model, "temperature")

    def test_sample_systems_hard_labels(self):
        from progenax.imf.differentiable_binary import DifferentiableBinaryModel

        model = DifferentiableBinaryModel.moe2017()
        m1 = jnp.array([0.5, 1.0, 5.0, 20.0, 50.0])
        u_b, u_q = self._draws(5)
        m2, is_binary = model.sample_systems(m1, u_b, u_q)
        assert m2.shape == (5,) and is_binary.shape == (5,)
        assert bool(jnp.all(is_binary == (u_b < model.binary_probability(m1))))
        q = m2 / m1
        assert bool(jnp.all((q >= 0.1 * (1 - 1e-14)) & (q <= 1.0 + 1e-14)))

    @pytest.mark.parametrize("gamma", [-1.5, -1.0, -0.5, 0.0, 1.0])
    def test_q_law_matches_analytic_cdf(self, gamma):
        """q follows q^gamma normalized on [0.1, 1], including the gamma = -1 limit."""
        from scipy import stats

        from progenax.imf.differentiable_binary import (
            DifferentiableBinaryFraction,
            DifferentiableBinaryModel,
        )

        model = DifferentiableBinaryModel(
            binary_fraction=DifferentiableBinaryFraction(a=0.0, b=0.0),
            gamma_intercept=gamma,
            gamma_slope=0.0,
        )
        n = 50_000
        _, u_q = self._draws(n, seed=3)
        q = np.asarray(model.mass_ratio(jnp.ones(n), u_q))
        if gamma == -1.0:
            cdf = lambda x: np.log(x / 0.1) / np.log(10.0)
        else:
            e = gamma + 1.0
            cdf = lambda x: (x**e - 0.1**e) / (1.0 - 0.1**e)
        assert stats.kstest(q, cdf).pvalue > 1e-3

    def test_label_gradient_additive_exact_zero_variance(self):
        """g = sum_i c_i m2_i: d/da of the surrogate equals sum_i (df_i/da) m2_i exactly,
        for every realization of the labels (zero variance across seeds)."""
        from progenax.imf.differentiable_binary import (
            DifferentiableBinaryFraction,
            DifferentiableBinaryModel,
        )

        m1 = jnp.geomspace(0.2, 40.0, 64)
        _, u_q = self._draws(64, seed=1)

        def model_of(a):
            return DifferentiableBinaryModel(
                binary_fraction=DifferentiableBinaryFraction(a=a, b=1.4170, c=0.4755),
                gamma_intercept=0.1907,
                gamma_slope=-0.7521,
            )

        m2 = model_of(-0.2799).mass_ratio(m1, u_q) * m1
        exact = float(
            jax.grad(lambda a: jnp.sum(model_of(a).binary_probability(m1) * m2))(-0.2799)
        )
        for seed in range(4):
            u_b, _ = self._draws(64, seed=10 + seed)
            g = jax.grad(
                lambda a: model_of(a).expectation_surrogate(
                    lambda mm2, lab: jnp.sum(lab * mm2), m1, u_b, u_q
                )
            )(-0.2799)
            assert float(g) == pytest.approx(exact, rel=1e-12)

    def test_label_gradient_matches_central_difference_of_exact_mixture(self):
        """For the additive oracle the estimator equals a central difference of the
        analytic mixture E[g] = sum_i f_b,i m2_i in (a, b, c), to 1e-8."""
        from progenax.imf.differentiable_binary import (
            DifferentiableBinaryFraction,
            DifferentiableBinaryModel,
        )

        m1 = jnp.geomspace(0.2, 40.0, 32)
        u_b, u_q = self._draws(32, seed=5)
        theta0 = jnp.array([-0.2799, 1.4170, 0.4755])

        def model_of(th):
            return DifferentiableBinaryModel(
                binary_fraction=DifferentiableBinaryFraction(a=th[0], b=th[1], c=th[2]),
                gamma_intercept=0.1907,
                gamma_slope=-0.7521,
            )

        m2 = model_of(theta0).mass_ratio(m1, u_q) * m1
        mixture = lambda th: jnp.sum(model_of(th).binary_probability(m1) * m2)
        est = jax.grad(
            lambda th: model_of(th).expectation_surrogate(
                lambda mm2, lab: jnp.sum(lab * mm2), m1, u_b, u_q
            )
        )(theta0)
        h = 1e-5
        for j in range(3):
            e = jnp.zeros(3).at[j].set(h)
            fd = (mixture(theta0 + e) - mixture(theta0 - e)) / (2 * h)
            assert abs(float(est[j] / fd) - 1.0) < 1e-8, (j, est[j], fd)

    def test_q_slope_gradient_is_pathwise(self):
        """Mass-ratio slope reaches the observable through m2 (FD-consistent)."""
        from progenax.imf.differentiable_binary import DifferentiableBinaryModel

        base = DifferentiableBinaryModel.moe2017()
        m1 = jnp.geomspace(0.5, 60.0, 64)
        u_b, u_q = self._draws(64, seed=9)

        def loss(d):
            mdl = eqx.tree_at(lambda x: x.gamma_slope, base, d)
            return mdl.expectation_surrogate(
                lambda mm2, lab: jnp.sum(lab * mm2**2), m1, u_b, u_q
            )

        ad = float(jax.grad(loss)(-0.7521))
        h = 1e-6
        fd = float((loss(-0.7521 + h) - loss(-0.7521 - h)) / (2 * h))
        assert abs(ad / fd - 1.0) < 1e-6

    def test_binary_fraction_statistics(self):
        """The realized binary fraction matches f_b(m) within binomial error."""
        from progenax.imf.differentiable_binary import DifferentiableBinaryModel

        model = DifferentiableBinaryModel.moe2017()
        n = 20_000
        u_b, u_q = self._draws(n)
        m1 = jnp.ones(n)
        _, is_binary = model.sample_systems(m1, u_b, u_q)
        f = float(model.binary_probability(jnp.array(1.0)))
        assert abs(float(jnp.mean(is_binary)) - f) < 4 * np.sqrt(f * (1 - f) / n)


def test_o_star_statistics_hold_above_moe_evaluation_mass():
    """Above 28 Msun (Moe & Di Stefano O-type evaluation mass) f_b and q do not extrapolate."""
    import jax
    import jax.numpy as jnp

    from progenax.imf.differentiable_binary import DifferentiableBinaryModel

    model = DifferentiableBinaryModel.moe2017()
    m1 = jnp.array([28.0, 40.0, 100.0, 150.0])
    u_q = jnp.full(4, 0.37)
    f_b = model.binary_probability(m1)
    q = model.mass_ratio(m1, u_q)
    assert jnp.allclose(f_b, f_b[0], rtol=0.0, atol=0.0)
    assert jnp.allclose(q, q[0], rtol=0.0, atol=0.0)
    # Below the hold the fitted trend is unchanged.
    assert float(model.binary_probability(jnp.array(10.0))) < float(f_b[0])
    # Parameter gradients still flow at a held primary mass.
    g = jax.grad(lambda d: jnp.sum(
        DifferentiableBinaryModel(model.binary_fraction, model.gamma_intercept, d).mass_ratio(
            jnp.array([100.0]), jnp.array([0.37])
        )
    ))(model.gamma_slope)
    assert jnp.isfinite(g) and g != 0.0
