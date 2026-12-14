"""Tests for binary star mass functions.

Physics tests only - distribution properties and literature comparisons.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.imf.binary import (
    BinaryIMF,
    ConstantBinaryFraction,
    FlatMassRatio,
    MassDependentBinaryFraction,
    PowerLawMassRatio,
    StellarCompanionMassRatio,
    TwinPeakedMassRatio,
)
from progenax.imf.power_law import PowerLawIMF


class TestMassRatioDistributions:
    """Test mass-ratio distributions (Flat, PowerLaw, TwinPeaked)."""

    def test_flat_pdf_normalization(self):
        """Flat mass ratio: PDF integrates to 1."""
        q_dist = FlatMassRatio(q_min=0.1)
        q_grid = jnp.linspace(0.1, 1.0, 1000)
        integral = jnp.trapezoid(q_dist.pdf(q_grid), q_grid)
        assert jnp.abs(integral - 1.0) < 1e-4

    def test_flat_ppf_inverse_cdf(self):
        """Flat: PPF is inverse of CDF."""
        q_dist = FlatMassRatio(q_min=0.1)
        u = jnp.array([0.0, 0.25, 0.5, 0.75, 1.0])
        q = q_dist.ppf(u)
        u_reconstructed = q_dist.cdf(q)
        assert jnp.allclose(u, u_reconstructed, atol=1e-6)

    def test_powerlaw_pdf_normalization(self):
        """PowerLaw: PDF integrates to 1 for various gamma."""
        for gamma in [-0.5, 0.0, 0.3]:
            q_dist = PowerLawMassRatio(gamma=gamma, q_min=0.1)
            q_grid = jnp.linspace(0.1, 1.0, 1000)
            integral = jnp.trapezoid(q_dist.pdf(q_grid), q_grid)
            assert jnp.abs(integral - 1.0) < 1e-3, f"Failed for gamma={gamma}"

    def test_powerlaw_gamma_zero_is_flat(self):
        """PowerLaw with gamma=0 equals FlatMassRatio."""
        q_dist_pl = PowerLawMassRatio(gamma=0.0, q_min=0.1)
        q_dist_flat = FlatMassRatio(q_min=0.1)

        q = jnp.array([0.2, 0.5, 0.8])
        assert jnp.allclose(q_dist_pl.pdf(q), q_dist_flat.pdf(q), rtol=1e-6)

    def test_twinpeaked_pdf_normalization(self):
        """TwinPeaked: PDF integrates to 1."""
        q_dist = TwinPeakedMassRatio(gamma=0.0, f_twin=0.1, q_min=0.1)
        q_grid = jnp.linspace(0.1, 1.0, 2000)
        integral = jnp.trapezoid(q_dist.pdf(q_grid), q_grid)
        assert jnp.abs(integral - 1.0) < 1e-3

    def test_twinpeaked_peak_at_q_one(self):
        """TwinPeaked: PDF higher near q=1 than mid-range."""
        q_dist = TwinPeakedMassRatio(gamma=0.0, f_twin=0.2, sigma_twin=0.03)
        pdf_near_one = q_dist.pdf(jnp.array(0.98))
        pdf_mid = q_dist.pdf(jnp.array(0.5))
        assert pdf_near_one > pdf_mid


class TestPowerLawMassRatioArrayBranches:
    """Cover PowerLawMassRatio cdf/ppf array branches and sample statistics.

    The existing tests only exercise the PDF and gamma=0 equivalence. These
    target the vmapped cdf/ppf array paths (lines ~177, ~207) and the
    inverse-CDF round-trip, plus sampling statistics.
    """

    @pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.3])
    def test_cdf_array_monotonic_and_boundaries(self, gamma):
        """cdf(array) is monotonic increasing with cdf(q_min)=0, cdf(1)=1."""
        q_min = 0.1
        q_dist = PowerLawMassRatio(gamma=gamma, q_min=q_min)
        q = jnp.linspace(q_min, 1.0, 50)
        F = q_dist.cdf(q)

        # Shape preserved by the array branch
        assert F.shape == q.shape
        # Boundary values
        assert jnp.abs(F[0] - 0.0) < 1e-6, f"cdf(q_min) != 0 for gamma={gamma}"
        assert jnp.abs(F[-1] - 1.0) < 1e-6, f"cdf(1) != 1 for gamma={gamma}"
        # Strictly increasing (discriminating: a constant/garbage CDF fails)
        assert jnp.all(jnp.diff(F) > 0), f"cdf not monotonic for gamma={gamma}"

    @pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.3])
    def test_ppf_array_inverse_of_cdf(self, gamma):
        """ppf(array) inverts cdf: cdf(ppf(u)) ~= u, with q in [q_min, 1]."""
        q_min = 0.1
        q_dist = PowerLawMassRatio(gamma=gamma, q_min=q_min)
        u = jnp.array([0.01, 0.2, 0.4, 0.6, 0.8, 0.99])
        q = q_dist.ppf(u)

        # Shape preserved + physical range
        assert q.shape == u.shape
        assert jnp.all(q >= q_min - 1e-9), f"q < q_min for gamma={gamma}"
        assert jnp.all(q <= 1.0 + 1e-9), f"q > 1 for gamma={gamma}"
        # Round-trip cdf(ppf(u)) == u (analytic inverse, tight tolerance)
        u_round = q_dist.cdf(q)
        assert jnp.allclose(u_round, u, atol=1e-6), (
            f"cdf(ppf(u)) != u for gamma={gamma}"
        )

    @pytest.mark.parametrize("gamma", [-0.5, 0.0, 0.5])
    def test_sample_matches_distribution(self, gamma):
        """sample() statistics match the analytic PDF mean and KS-fit the CDF."""
        q_min = 0.1
        q_dist = PowerLawMassRatio(gamma=gamma, q_min=q_min)
        key = jax.random.PRNGKey(7)
        samples = q_dist.sample(key, 5000)

        # All samples physical
        assert jnp.all(samples >= q_min - 1e-9)
        assert jnp.all(samples <= 1.0 + 1e-9)

        # Analytic mean E[q] = integral q*pdf(q) dq on a fine grid
        q_grid = jnp.linspace(q_min, 1.0, 4000)
        pdf = q_dist.pdf(q_grid)
        mean_analytic = jnp.trapezoid(q_grid * pdf, q_grid)
        mean_sample = jnp.mean(samples)
        # 5000 draws: sample mean within ~0.02 of analytic mean
        assert jnp.abs(mean_sample - mean_analytic) < 0.02, (
            f"mean {mean_sample:.3f} vs analytic {mean_analytic:.3f} (gamma={gamma})"
        )

        # KS statistic: max |empirical CDF - analytic CDF| should be small
        sorted_s = jnp.sort(samples)
        emp_cdf = (jnp.arange(1, sorted_s.shape[0] + 1)) / sorted_s.shape[0]
        ana_cdf = q_dist.cdf(sorted_s)
        ks = jnp.max(jnp.abs(emp_cdf - ana_cdf))
        assert ks < 0.05, f"KS={ks:.3f} too large for gamma={gamma}"


class TestTwinPeakedMassRatioArrayBranches:
    """TwinPeakedMassRatio CDF and its certified inverse (scalar and array)."""

    def test_cdf_array_monotonic_and_boundaries(self):
        """cdf(array): exactly 0 at q_min and below, 1 at q = 1 and above, monotone."""
        q_min = 0.1
        q_dist = TwinPeakedMassRatio(
            gamma=0.0, f_twin=0.2, sigma_twin=0.03, q_min=q_min
        )
        q = jnp.linspace(q_min, 1.0, 80)
        F = q_dist.cdf(q)

        assert F.shape == q.shape
        assert float(F[0]) == 0.0 and float(F[-1]) == 1.0
        assert float(q_dist.cdf(jnp.array(0.05))) == 0.0
        assert float(q_dist.cdf(jnp.array(1.2))) == 1.0
        assert jnp.all(jnp.diff(F) >= 0.0), "twin-peaked cdf must be non-decreasing"

    @pytest.mark.parametrize("u_val", [1e-12, 0.1, 0.5, 0.85, 0.97, 1.0 - 1e-12])
    def test_ppf_scalar_inverts_cdf_to_rounding(self, u_val):
        """Scalar ppf: |cdf(ppf(u)) - u| at rounding (measured <= 5.6e-16)."""
        q_dist = TwinPeakedMassRatio(gamma=0.3, f_twin=0.1, sigma_twin=0.03, q_min=0.1)
        q = q_dist.ppf(jnp.array(u_val))
        assert jnp.ndim(q) == 0, "scalar ppf should return scalar"
        assert 0.1 <= float(q) <= 1.0
        assert abs(float(q_dist.cdf(q)) - u_val) < 4e-15

    def test_ppf_array_and_outside_unit_interval(self):
        """Array ppf keeps shape; u outside [0, 1] returns NaN (no bracket)."""
        q_dist = TwinPeakedMassRatio(gamma=0.0, f_twin=0.2, sigma_twin=0.03, q_min=0.1)
        u = jnp.array([0.05, 0.25, 0.5, 0.75, 0.95])
        q = q_dist.ppf(u)
        assert q.shape == u.shape
        assert float(jnp.max(jnp.abs(q_dist.cdf(q) - u))) < 4e-15
        assert bool(jnp.all(jnp.isnan(q_dist.ppf(jnp.array([-0.1, 1.1])))))

    @pytest.mark.parametrize("u_val", [0.3, 0.95, 0.99])
    def test_ppf_implicit_derivative_in_twin_fraction(self, u_val):
        """dq/df_twin by the implicit function theorem vs a 4th-order central
        difference (h = 1e-4; measured agreement 1e-10 to 2e-9 with h = 1e-6)."""

        def q_of(f_twin):
            law = TwinPeakedMassRatio(
                gamma=0.3, f_twin=f_twin, sigma_twin=0.03, q_min=0.1
            )
            return law.ppf(jnp.array(u_val))

        ad = float(jax.grad(q_of)(0.1))
        h = 1e-4
        fd = float(
            (
                -q_of(0.1 + 2 * h)
                + 8 * q_of(0.1 + h)
                - 8 * q_of(0.1 - h)
                + q_of(0.1 - 2 * h)
            )
            / (12 * h)
        )
        assert abs(ad - fd) <= 1e-9 * abs(fd)


class TestStellarCompanionMassRatio:
    """Period-integrated q | M1 of stellar companions (default of BinaryIMF)."""

    def test_mean_q_falls_with_primary_mass(self):
        """Very-low-mass binaries are near-twins (Duchene & Kraus q^4.2 and the
        0.08 Msun floor); O-star companions favour small q (Moe & Di Stefano)."""
        imf = BinaryIMF.moe2017(PowerLawIMF.kroupa())
        eq = imf._mean_q(jnp.array([0.15, 1.0, 28.0]))
        assert float(eq[0]) > float(eq[1]) > float(eq[2])

    def test_samples_respect_stellar_floor(self):
        m1 = jnp.full(20000, 0.3)
        q = StellarCompanionMassRatio().sample_given_primary(jax.random.PRNGKey(4), m1)
        assert float(jnp.min(q)) >= 0.08 / 0.3 * (1 - 1e-12)
        assert float(jnp.max(q)) <= 1.0


class TestBinaryFractionModels:
    """Test binary fraction models."""

    def test_constant_returns_constant(self):
        """ConstantBinaryFraction returns same value for all masses."""
        model = ConstantBinaryFraction(f_bin=0.6)
        masses = jnp.array([0.1, 0.5, 1.0, 5.0, 10.0])
        assert jnp.allclose(model(masses), 0.6)

    def test_mass_dependent_increases_with_mass(self):
        """MassDependentBinaryFraction increases with mass."""
        model = MassDependentBinaryFraction()
        f_low = model(jnp.array(0.3))
        f_solar = model(jnp.array(1.0))
        f_massive = model(jnp.array(15.0))
        assert f_low < f_solar < f_massive

    def test_mass_dependent_matches_moe2017(self):
        """Moe & Di Stefano (2017) Table 13: f = 1 - F_{n=0} at their evaluation masses."""
        model = MassDependentBinaryFraction()
        nodes = jnp.array([1.0, 3.5, 7.0, 12.0, 28.0])
        table13 = jnp.array([0.40, 0.59, 0.76, 0.84, 0.94])
        assert jnp.allclose(model(nodes), table13, rtol=0.0, atol=1e-12)
        # Linear in log10 M1 between nodes (midpoint in log M of 12 and 28 Msun).
        m_mid = jnp.sqrt(12.0 * 28.0)
        assert jnp.abs(model(m_mid) - 0.89) < 1e-12
        # O-star value holds above the O-type evaluation mass (no measured trend).
        assert jnp.allclose(model(jnp.array([40.0, 100.0, 150.0])), 0.94, atol=1e-12)
        # Solar-type value down to the bin edge 0.8 Msun.
        assert jnp.abs(model(jnp.array(0.8)) - 0.40) < 1e-12
        # Below 0.8 Msun: Duchene & Kraus (2013) companions above 0.08 Msun only;
        # none are possible at 0.08 Msun (test_stellar_companions.py checks the values).
        assert float(model(jnp.array(0.08))) == 0.0
        assert 0.0 < float(model(jnp.array(0.3))) < 0.26


class TestBinaryIMF:
    """Test binary IMF composition."""

    def test_binary_fraction_matches_target(self):
        """Binary fraction matches target within statistics."""
        primary_imf = PowerLawIMF.kroupa()
        binary_imf = BinaryIMF.simple(primary_imf, binary_fraction=0.5)

        key = jax.random.PRNGKey(123)
        _, _, is_binary = binary_imf.sample_systems(key, 10000)

        frac = jnp.mean(is_binary.astype(float))
        assert jnp.abs(frac - 0.5) < 0.02

    def test_singles_have_zero_m2(self):
        """Single stars have m2=0."""
        primary_imf = PowerLawIMF.kroupa()
        binary_imf = BinaryIMF.simple(primary_imf, binary_fraction=0.5)

        key = jax.random.PRNGKey(42)
        _, m2, is_binary = binary_imf.sample_systems(key, 1000)

        singles_m2 = m2[~is_binary]
        assert jnp.allclose(singles_m2, 0.0)

    def test_binaries_satisfy_q_constraint(self):
        """Binary secondaries satisfy q = m2/m1 in [q_min, 1]."""
        primary_imf = PowerLawIMF.kroupa()
        q_min = 0.15
        binary_imf = BinaryIMF(
            primary_imf=primary_imf,
            q_distribution=FlatMassRatio(q_min=q_min),
            binary_fraction=1.0,
        )

        key = jax.random.PRNGKey(42)
        m1, m2, is_binary = binary_imf.sample_systems(key, 1000)

        q = m2 / m1
        assert jnp.all(q >= q_min - 1e-6)
        assert jnp.all(q <= 1.0 + 1e-6)


class TestBinaryIMFHelpers:
    """Cover BinaryIMF helper/aggregate methods and callable branches.

    Targets uncovered lines in binary/imf.py: _get_binary_fraction_model
    default (None path), _get_binary_fraction callable branch,
    sample_mass_ratios custom callable, sample_all_masses, mean_system_mass,
    binary_fraction_overall, and the moe2017/massive_stars factories.
    """

    def test_binary_fraction_model_default_is_mass_dependent(self):
        """binary_fraction=None resolves to MassDependentBinaryFraction."""
        imf = BinaryIMF(primary_imf=PowerLawIMF.kroupa())  # both q & f_bin None
        model = imf._get_binary_fraction_model()
        assert isinstance(model, MassDependentBinaryFraction)
        # And the default q distribution is the Moe+17 model
        assert isinstance(imf._get_q_distribution(), StellarCompanionMassRatio)

    def test_get_binary_fraction_callable_branch(self):
        """A custom callable f_bin(m) is invoked element-wise."""

        def my_f_bin(m):
            return jnp.where(m < 1.0, 0.4, 0.8)

        imf = BinaryIMF(primary_imf=PowerLawIMF.kroupa(), binary_fraction=my_f_bin)
        masses = jnp.array([0.2, 0.5, 1.5, 5.0])
        f = imf._get_binary_fraction(masses)
        expected = jnp.array([0.4, 0.4, 0.8, 0.8])
        assert jnp.allclose(f, expected), f"callable f_bin not applied: {f}"

    def test_get_binary_fraction_float_branch(self):
        """A float binary_fraction broadcasts to a full array."""
        imf = BinaryIMF(primary_imf=PowerLawIMF.kroupa(), binary_fraction=0.55)
        masses = jnp.array([0.3, 1.0, 10.0])
        f = imf._get_binary_fraction(masses)
        assert f.shape == masses.shape
        assert jnp.allclose(f, 0.55)

    def test_sample_mass_ratios_custom_callable(self):
        """A custom q_sampler(key, m1) is called directly (callable branch)."""

        def my_q_sampler(key, m1):
            # Deterministic-ish: q depends on m1 only, in (0.3, 1.0)
            return jnp.full_like(m1, 0.42)

        imf = BinaryIMF(
            primary_imf=PowerLawIMF.kroupa(),
            q_distribution=my_q_sampler,
        )
        key = jax.random.PRNGKey(0)
        m1 = jnp.array([0.5, 1.0, 5.0, 20.0])
        q = imf.sample_mass_ratios(key, m1)
        assert q.shape == m1.shape
        assert jnp.allclose(q, 0.42), "custom q_sampler branch not taken"

    def test_sample_mass_ratios_flat_distribution_branch(self):
        """Non-callable, non-Moe distribution uses q_dist.sample(key, n)."""
        imf = BinaryIMF(
            primary_imf=PowerLawIMF.kroupa(),
            q_distribution=FlatMassRatio(q_min=0.2),
        )
        key = jax.random.PRNGKey(1)
        m1 = jnp.ones(500)
        q = imf.sample_mass_ratios(key, m1)
        assert q.shape == (500,)
        assert jnp.all(q >= 0.2 - 1e-6) and jnp.all(q <= 1.0 + 1e-6)

    def test_sample_all_masses_shapes_and_content(self):
        """sample_all_masses returns flattened masses (n + n_binary) and mask."""
        n = 1000
        imf = BinaryIMF.simple(PowerLawIMF.kroupa(), binary_fraction=0.5)
        key = jax.random.PRNGKey(99)
        all_masses, is_binary = imf.sample_all_masses(key, n)

        n_binary = int(jnp.sum(is_binary))
        assert is_binary.shape == (n,)
        # All n primaries + the n_binary secondaries
        assert all_masses.shape == (n + n_binary,), (
            f"expected {n + n_binary} masses, got {all_masses.shape[0]}"
        )
        # All masses strictly positive (secondaries with m2=0 were filtered out)
        assert jnp.all(all_masses > 0.0)

    def test_mean_system_mass_constant_fbin(self):
        """mean_system_mass = E[M1]*(1 + f_bin*E[q]) for constant f_bin + flat q."""
        primary = PowerLawIMF.kroupa()
        f_bin = 0.5
        q_min = 0.1
        imf = BinaryIMF.simple(primary, binary_fraction=f_bin, q_min=q_min)

        mean_m1 = primary.mean_mass()
        avg_q = (1.0 + q_min) / 2.0  # flat q -> mean is midpoint
        expected = mean_m1 * (1.0 + f_bin * avg_q)

        result = imf.mean_system_mass()
        assert jnp.isclose(result, expected, rtol=1e-5), (
            f"mean_system_mass {float(result):.4f} vs expected {float(expected):.4f}"
        )
        # Sanity: a binary population has more mass per system than singles only
        assert float(result) > float(mean_m1)

    def test_binary_fraction_overall_constant(self):
        """binary_fraction_overall returns the constant fraction exactly."""
        imf = BinaryIMF.simple(PowerLawIMF.kroupa(), binary_fraction=0.37)
        assert jnp.isclose(imf.binary_fraction_overall(), 0.37)

    @pytest.mark.slow  # 1.6e6 exact joint (P, q) draws, ~0.6 ms each: ~16 min on one core
    def test_imf_averages_match_monte_carlo(self):
        """E[f(M1)] and E[m2] over a Kroupa IMF (quadrature) against 1.6e6 sampled systems."""
        imf = BinaryIMF.moe2017(PowerLawIMF.kroupa())
        f_exact = float(imf.binary_fraction_overall())
        m2_exact = float(imf.mean_system_mass() - imf.primary_imf.mean_mass())
        isb, m2 = [], []
        for k in range(8):
            _, mm2, bb = imf.sample_systems(jax.random.PRNGKey(100 + k), 200_000)
            isb.append(bb)
            m2.append(mm2)
        isb, m2 = jnp.concatenate(isb), jnp.concatenate(m2)
        n = isb.shape[0]
        assert abs(float(jnp.mean(isb)) - f_exact) < 4 * np.sqrt(
            f_exact * (1 - f_exact) / n
        )
        assert abs(float(jnp.mean(m2)) - m2_exact) < 4 * float(jnp.std(m2)) / np.sqrt(n)

    def test_factory_moe2017_component_types(self):
        """moe2017() factory wires StellarCompanionMassRatio + MassDependentBinaryFraction."""
        imf = BinaryIMF.moe2017(PowerLawIMF.kroupa())
        assert isinstance(imf.q_distribution, StellarCompanionMassRatio)
        assert isinstance(imf.binary_fraction, MassDependentBinaryFraction)

    def test_factory_massive_stars_component_types(self):
        """massive_stars() factory wires PowerLawMassRatio(gamma<0) + float f_bin."""
        imf = BinaryIMF.massive_stars(
            PowerLawIMF.kroupa(), gamma=-0.1, binary_fraction=0.7
        )
        assert isinstance(imf.q_distribution, PowerLawMassRatio)
        assert jnp.isclose(imf.q_distribution.gamma, -0.1)
        assert float(imf.binary_fraction) == 0.7
        # And the overall fraction equals that constant
        assert jnp.isclose(imf.binary_fraction_overall(), 0.7)

    def test_factory_massive_stars_default_fbin_sana(self):
        """massive_stars() DEFAULT f_bin = 0.69 (Sana et al. 2012, intrinsic f_bin=0.69±0.09)."""
        imf = BinaryIMF.massive_stars(PowerLawIMF.kroupa())
        assert float(imf.binary_fraction) == 0.69
        assert jnp.isclose(
            imf.q_distribution.gamma, -0.1
        )  # Sana kappa = -0.1 (uniform q)


# =============================================================================
# FD-vs-autodiff grad-checks + gamma=-1 edge + pdf_given_primary
# =============================================================================

from progenax.imf.differentiable_binary import (
    DifferentiableBinaryFraction,
    DifferentiableBinaryModel,
)

_U = jnp.array([0.2, 0.4, 0.6, 0.8])


def _central_fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def _assert_grad_matches_fd(f, x0, h=1e-5, rtol=1e-4, atol=1e-9):
    g = jax.grad(f)(x0)
    g_fd = _central_fd(f, x0, h)
    assert jnp.isfinite(g), f"autodiff grad is {g}"
    assert jnp.abs(g) > 1e-6, f"grad effectively zero ({g}); FD says {g_fd}"
    assert jnp.abs(g - g_fd) <= rtol * jnp.abs(g_fd) + atol, (
        f"autodiff {float(g):.6e} vs FD {float(g_fd):.6e} "
        f"(rel {float(jnp.abs(g - g_fd) / (jnp.abs(g_fd) + 1e-12)):.2e})"
    )


class TestBinaryGradients:
    """Autodiff gradients of the binary samplers match central finite differences."""

    def test_powerlaw_ppf_grad_gamma(self):
        _assert_grad_matches_fd(
            lambda g: jnp.sum(PowerLawMassRatio(gamma=g, q_min=0.1).ppf(_U)), -0.1
        )

    def test_twinpeaked_ppf_grad_ftwin(self):
        _assert_grad_matches_fd(
            lambda ft: jnp.sum(
                TwinPeakedMassRatio(f_twin=ft, sigma_twin=0.05, q_min=0.1).ppf(_U)
            ),
            0.1,
        )

    def test_twinpeaked_ppf_grad_sigma(self):
        _assert_grad_matches_fd(
            lambda s: jnp.sum(
                TwinPeakedMassRatio(f_twin=0.1, sigma_twin=s, q_min=0.1).ppf(_U)
            ),
            0.05,
        )

    def test_diffmodel_grad_gamma_intercept(self):
        m1 = jnp.array([1.0, 5.0, 20.0, 50.0])
        ub = jnp.array([0.1, 0.3, 0.5, 0.7])
        uq = jnp.array([0.2, 0.4, 0.6, 0.8])

        def loss(gi):
            mdl = DifferentiableBinaryModel(
                binary_fraction=DifferentiableBinaryFraction.from_moe2017(),
                gamma_intercept=gi,
                gamma_slope=-0.7521,
            )
            m2, _ = mdl.sample_systems(m1, ub, uq)
            return jnp.sum(m2)

        _assert_grad_matches_fd(loss, 0.1907)


class TestPowerLawGammaMinusOne:
    """gamma = -1 (thermal q-distribution) must not crash and must be correct.

    lax.cond traces BOTH branches; the neq-branch's 1/(gamma+1) must be divide-safe so
    exactly gamma=-1 routes to the log-branch without a ZeroDivisionError at trace time.
    """

    def test_ppf_gamma_minus_one_no_crash(self):
        q = PowerLawMassRatio(gamma=-1.0, q_min=0.1).ppf(_U)
        assert jnp.all(jnp.isfinite(q)), f"non-finite ppf at gamma=-1: {q}"
        assert jnp.all((q >= 0.1 - 1e-6) & (q <= 1.0 + 1e-6)), (
            f"q out of [q_min,1]: {q}"
        )

    def test_cdf_gamma_minus_one_no_crash(self):
        c = PowerLawMassRatio(gamma=-1.0, q_min=0.1).cdf(
            jnp.array([0.1, 0.3, 0.6, 1.0])
        )
        assert jnp.all(jnp.isfinite(c)), f"non-finite cdf at gamma=-1: {c}"
        assert float(c[0]) == pytest.approx(0.0, abs=1e-6)
        assert float(c[-1]) == pytest.approx(1.0, abs=1e-6)

    def test_gamma_minus_one_matches_limit(self):
        # gamma=-1 (log branch) should agree with gamma=-1+-eps (power branch) ppf.
        u = jnp.array([0.3, 0.5, 0.7])
        q_exact = PowerLawMassRatio(gamma=-1.0, q_min=0.1).ppf(u)
        q_near = PowerLawMassRatio(gamma=-1.0 + 1e-4, q_min=0.1).ppf(u)
        assert jnp.allclose(q_exact, q_near, atol=1e-3), f"{q_exact} vs {q_near}"


class TestStellarCompanionPDF:
    """pdf_given_primary is a normalized density on [max(0.1, 0.08/M1), 1]."""

    @pytest.mark.parametrize("m1", [0.15, 0.5, 1.0, 2.0, 10.0])
    def test_pdf_normalized(self, m1):
        lo = max(0.1, 0.08 / m1)
        qg = jnp.linspace(lo, 1.0, 8001)
        integral = float(
            jnp.trapezoid(StellarCompanionMassRatio().pdf_given_primary(qg, m1), qg)
        )
        # trapezoid across the twin step at q = 0.95 on this grid: measured <= 1.2e-4
        assert integral == pytest.approx(1.0, abs=3e-4), (
            f"integral={integral} at m1={m1}"
        )
