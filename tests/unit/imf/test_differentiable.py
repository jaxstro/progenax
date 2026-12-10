"""Unit tests for differentiable IMF functions."""

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


class TestLogProbMasses:
    """Test log_prob_masses PDF evaluation."""

    def test_returns_finite_values(self):
        """log_prob returns finite values for valid masses."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        masses = jnp.array([0.1, 0.5, 1.0, 10.0, 50.0])

        log_probs = log_prob_masses(masses, params)

        assert jnp.all(jnp.isfinite(log_probs))
        assert log_probs.shape == (5,)

    def test_power_law_slope_high_mass(self):
        """PDF follows power law with slope alpha_high above m_break2."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()  # alpha_high = 2.3

        # For power law ξ(m) ∝ m^(-α): log(ξ(m2)/ξ(m1)) = -α * log(m2/m1)
        m1, m2 = 10.0, 50.0  # Both above m_break2 = 0.5
        log_p1 = log_prob_masses(jnp.array([m1]), params)[0]
        log_p2 = log_prob_masses(jnp.array([m2]), params)[0]

        # Measured slope from PDF ratio
        measured_alpha = -(log_p2 - log_p1) / jnp.log(m2 / m1)

        assert jnp.isclose(measured_alpha, 2.3, atol=0.01)

    def test_power_law_slope_mid_mass(self):
        """PDF follows power law with slope alpha_mid in middle range."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()  # alpha_mid = 1.3

        # Both in range [0.08, 0.5)
        m1, m2 = 0.1, 0.3
        log_p1 = log_prob_masses(jnp.array([m1]), params)[0]
        log_p2 = log_prob_masses(jnp.array([m2]), params)[0]

        measured_alpha = -(log_p2 - log_p1) / jnp.log(m2 / m1)

        assert jnp.isclose(measured_alpha, 1.3, atol=0.01)

    def test_normalization_integrates_to_one(self):
        """PDF integrates to ~1 over mass range (numerical check)."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()

        # Numerical integration via Monte Carlo
        masses = jnp.logspace(jnp.log10(params.m_min), jnp.log10(params.m_max), 10000)
        outside = jnp.array([0.5 * params.m_min, 1.5 * params.m_max])
        assert bool(jnp.all(jnp.isneginf(log_prob_masses(outside, params))))
        log_probs = log_prob_masses(masses, params)
        probs = jnp.exp(log_probs)

        # Trapezoidal integration in log-space
        log_masses = jnp.log(masses)
        integral = jnp.trapezoid(probs * masses, log_masses)  # dm = m d(log m)

        assert jnp.isclose(integral, 1.0, atol=0.05)

    def test_gradient_through_alpha3(self):
        """Can compute gradient of log_prob wrt alpha3."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        def loss(alpha3):
            params = IMFParams(
                alpha0=jnp.array(0.3),
                alpha1=jnp.array(1.3),
                alpha2=jnp.array(2.3),
                alpha3=alpha3,
            )
            masses = jnp.array([1.0, 10.0, 50.0])
            return jnp.sum(log_prob_masses(masses, params))

        grad_fn = jax.grad(loss)
        gradient = grad_fn(jnp.array(2.3))

        assert jnp.isfinite(gradient)
        assert gradient != 0.0

    def test_jit_compatible(self):
        """log_prob_masses works with JIT compilation."""
        from progenax.imf.differentiable import log_prob_masses
        from progenax.imf.params import IMFParams

        @jax.jit
        def compute_log_prob(masses, params):
            return log_prob_masses(masses, params)

        params = IMFParams.kroupa()
        masses = jnp.array([0.5, 1.0, 10.0])

        result = compute_log_prob(masses, params)

        assert jnp.all(jnp.isfinite(result))


class TestSampleMassesFromParams:
    """Test inverse CDF sampling."""

    def test_returns_correct_shape(self):
        """Output shape matches input uniform samples."""
        from progenax.imf.differentiable import sample_masses_from_params
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        u = jnp.array([0.1, 0.5, 0.9])

        masses = sample_masses_from_params(params, u)

        assert masses.shape == (3,)

    def test_masses_in_valid_range(self):
        """All masses are within [m_min, m_max]."""
        from progenax.imf.differentiable import sample_masses_from_params
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        key = jax.random.PRNGKey(42)
        u = jax.random.uniform(key, (1000,))

        masses = sample_masses_from_params(params, u)

        assert jnp.all(masses >= params.m_min)
        assert jnp.all(masses <= params.m_max)

    def test_monotonic_in_u(self):
        """Masses increase monotonically with u (inverse CDF property)."""
        from progenax.imf.differentiable import sample_masses_from_params
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        u = jnp.linspace(0.01, 0.99, 100)

        masses = sample_masses_from_params(params, u)

        assert jnp.all(jnp.diff(masses) > 0)

    def test_distribution_matches_pdf(self):
        """Sampled masses follow the IMF PDF (KS-style test)."""
        from progenax.imf.differentiable import (
            sample_masses_from_params,
        )
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        key = jax.random.PRNGKey(42)
        u = jax.random.uniform(key, (10000,))

        masses = sample_masses_from_params(params, u)

        # Check high-mass slope via histogram
        high_mass = masses[masses > 1.0]
        log_m = jnp.log10(high_mass)
        hist, edges = jnp.histogram(log_m, bins=20)
        centers = 0.5 * (edges[:-1] + edges[1:])

        # Fit slope to histogram
        valid = hist > 10
        x = centers[valid]
        y = jnp.log10(hist[valid].astype(float))
        slope = jnp.sum((x - jnp.mean(x)) * (y - jnp.mean(y))) / jnp.sum(
            (x - jnp.mean(x)) ** 2
        )

        # For dn/d(log m) ∝ m^(1-α), histogram slope should be ~(1-α) = 1-2.3 = -1.3
        assert jnp.isclose(slope, -1.3, atol=0.2)

    def test_gradient_through_params(self):
        """Can compute gradient through sampled masses."""
        from progenax.imf.differentiable import sample_masses_from_params
        from progenax.imf.params import IMFParams

        def loss(alpha3):
            params = IMFParams(
                alpha0=jnp.array(0.3),
                alpha1=jnp.array(1.3),
                alpha2=jnp.array(2.3),
                alpha3=alpha3,
            )
            u = jnp.array([0.5, 0.9, 0.99])  # Fixed uniforms
            masses = sample_masses_from_params(params, u)
            return jnp.mean(masses)

        grad_fn = jax.grad(loss)
        gradient = grad_fn(jnp.array(2.3))

        assert jnp.isfinite(gradient)
        # Steeper slope → fewer high-mass stars → lower mean mass
        # So d(mean)/d(alpha3) should be negative
        assert gradient < 0

    def test_jit_compatible(self):
        """sample_masses_from_params works with JIT."""
        from progenax.imf.differentiable import sample_masses_from_params
        from progenax.imf.params import IMFParams

        @jax.jit
        def sample(params, u):
            return sample_masses_from_params(params, u)

        params = IMFParams.kroupa()
        u = jnp.array([0.1, 0.5, 0.9])

        masses = sample(params, u)

        assert jnp.all(jnp.isfinite(masses))


class TestIndividualMassNLL:
    """Test negative log-likelihood for individual masses."""

    def test_returns_scalar(self):
        """NLL returns a scalar."""
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        masses = jnp.array([0.5, 1.0, 10.0])

        nll = individual_mass_nll(masses, params)

        assert nll.shape == ()
        assert jnp.isfinite(nll)

    def test_nll_positive(self):
        """NLL is positive (log probs are negative for normalized PDF)."""
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        masses = jnp.array([0.5, 1.0, 10.0])

        nll = individual_mass_nll(masses, params)

        assert nll > 0

    def test_more_data_higher_nll(self):
        """More observations → higher NLL (more terms in sum)."""
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        params = IMFParams.kroupa()
        masses_small = jnp.array([1.0, 10.0])
        masses_large = jnp.array([1.0, 10.0, 1.0, 10.0])

        nll_small = individual_mass_nll(masses_small, params)
        nll_large = individual_mass_nll(masses_large, params)

        assert nll_large > nll_small

    def test_gradient_wrt_alpha3(self):
        """Gradient of NLL wrt alpha3 is computable and sensible."""
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        # Generate "observed" masses from a top-heavy IMF
        masses = jnp.array([5.0, 10.0, 20.0, 50.0])  # Heavy masses

        def loss(alpha3):
            params = IMFParams(
                alpha0=jnp.array(0.3),
                alpha1=jnp.array(1.3),
                alpha2=jnp.array(2.3),
                alpha3=alpha3,
            )
            return individual_mass_nll(masses, params)

        grad_fn = jax.grad(loss)

        # At alpha=2.3 (standard), gradient should push toward lower alpha
        # (to better fit the heavy masses)
        grad_at_23 = grad_fn(jnp.array(2.3))
        assert jnp.isfinite(grad_at_23)
        assert grad_at_23 > 0  # Gradient positive → decrease alpha to reduce loss

    def test_jit_compatible(self):
        """individual_mass_nll works with JIT."""
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        @jax.jit
        def compute_nll(masses, params):
            return individual_mass_nll(masses, params)

        params = IMFParams.kroupa()
        masses = jnp.array([0.5, 1.0, 10.0])

        nll = compute_nll(masses, params)

        assert jnp.isfinite(nll)


class TestAlphaEqualsOneSingularity:
    """Regression: the 4-segment integrals must stay finite at a slope of exactly 1.

    The segment integral of m^(-alpha) is m^(1-alpha)/(1-alpha), which is 0/0 at
    alpha=1 (the removable singularity int m^-1 dm = log(m_hi/m_lo)). power_law.py and
    chabrier.py guard this with a log-branch; differentiable.py must too, otherwise
    gradient-based inference that sweeps a slope across 1.0 (the canonical alpha1=1.3
    is close) hits NaN in the likelihood AND its gradient.
    """

    def _params_with(self, **overrides):
        from progenax.imf.params import IMFParams

        p = IMFParams.kroupa()
        kw = dict(alpha0=p.alpha0, alpha1=p.alpha1, alpha2=p.alpha2, alpha3=p.alpha3)
        kw.update(overrides)
        return IMFParams(**kw)

    def test_nll_finite_at_alpha1_equals_one(self):
        from progenax.imf.differentiable import individual_mass_nll

        masses = jnp.array([0.2, 0.5, 1.0, 5.0, 20.0])
        nll = individual_mass_nll(masses, self._params_with(alpha1=jnp.array(1.0)))
        assert jnp.isfinite(nll), f"NLL is {nll} at alpha1=1.0 (segment singularity)"

    def test_grad_finite_sweeping_alpha1_through_one(self):
        from progenax.imf.differentiable import individual_mass_nll
        from progenax.imf.params import IMFParams

        p = IMFParams.kroupa()
        masses = jnp.array([0.2, 0.5, 1.0, 5.0, 20.0])

        def nll(a1):
            return individual_mass_nll(
                masses,
                IMFParams(alpha0=p.alpha0, alpha1=a1, alpha2=p.alpha2, alpha3=p.alpha3),
            )

        for a1 in [0.98, 1.0, 1.02]:
            g = jax.grad(nll)(a1)
            assert jnp.isfinite(g), f"grad(NLL)/d alpha1 is {g} at alpha1={a1}"

    def test_sampling_finite_at_alpha_one(self):
        from progenax.imf.differentiable import sample_masses_from_params

        u = jnp.linspace(0.01, 0.99, 50)
        masses = sample_masses_from_params(self._params_with(alpha3=jnp.array(1.0)), u)
        assert bool(jnp.all(jnp.isfinite(masses))), "samples non-finite at alpha3=1.0"


def test_public_api_exports():
    """All new symbols are exported from progenax.imf."""
    from progenax.imf import (
        IMFParams,
        individual_mass_nll,
        log_prob_masses,
        sample_masses_from_params,
    )

    assert IMFParams is not None
    assert log_prob_masses is not None
    assert sample_masses_from_params is not None
    assert individual_mass_nll is not None
