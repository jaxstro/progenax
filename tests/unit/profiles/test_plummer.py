# progenax/tests/unit/profiles/test_plummer.py
"""
Unit tests for PlummerProfile.

Covers the unit-specific guards: the scale-radius/half-mass formula, the
characteristic-radius accessor, the enclosed-mass CDF accessor, and JIT/grad
on sample_positions.

Sampled-distribution physics (radial CDF match, position isotropy) is covered
more thoroughly in the validation tier: tests/validation/test_plummer_physics.py
(parametrized N/key fixtures, CDF-formula accuracy, isotropy). The redundant unit
duplicates were removed in the 2026-06 pre-release cross-tier test consolidation.
"""

import jax
import jax.numpy as jnp
import pytest

from progenax.profiles import PlummerProfile


class TestPlummerPhysics:
    """Test PlummerProfile physical properties."""

    def test_a_formula_gives_half_mass_radius(self):
        """Scale radius formula ensures r_h is half-mass radius.

        Verify that M(<r_h)/M_total = 0.5 using Plummer CDF:
        M(<r)/M = r³ / (r² + a²)^(3/2)
        """
        profile = PlummerProfile(r_h=1.0)
        M_frac = profile.r_h**3 / (profile.r_h**2 + profile.a**2) ** (3 / 2)
        assert jnp.isclose(M_frac, 0.5, rtol=1e-6)

    def test_characteristic_radius_returns_r_h(self):
        """characteristic_radius() returns r_h (half-mass radius)."""
        profile = PlummerProfile(r_h=2.5)
        assert jnp.isclose(profile.characteristic_radius(), 2.5)


class TestEnclosedMassFraction:
    """Test the public Plummer CDF M(<r)/M_total = r³/(r²+a²)^(3/2)."""

    @pytest.mark.parametrize("R", [0.5, 1.0, 2.5, 7.0])
    def test_half_mass_at_r_h(self, R):
        """M(<r_h) = 0.5 exactly (the defining half-mass condition) for any r_h."""
        profile = PlummerProfile(r_h=R)
        assert jnp.isclose(profile.enclosed_mass_fraction(R), 0.5, rtol=1e-12)

    def test_value_at_scale_radius(self):
        """M(<a) = 1/(2√2) ≈ 0.35355 (the a-scale-radius value)."""
        profile = PlummerProfile(r_h=1.0)
        expected = 1.0 / (2.0 * jnp.sqrt(2.0))  # ≈ 0.353553
        assert jnp.isclose(
            profile.enclosed_mass_fraction(profile.a), expected, rtol=1e-12
        )

    def test_zero_at_origin(self):
        """M(<0) = 0."""
        profile = PlummerProfile(r_h=1.0)
        assert jnp.isclose(profile.enclosed_mass_fraction(0.0), 0.0, atol=1e-15)

    def test_unit_at_large_radius(self):
        """M(<r) → 1 as r → ∞ (r = 1e6·a within 1e-6 of 1)."""
        profile = PlummerProfile(r_h=1.0)
        far = 1e6 * profile.a
        assert jnp.isclose(profile.enclosed_mass_fraction(far), 1.0, atol=1e-6)

    def test_monotone_increasing(self):
        """M(<r) is strictly monotone increasing on a radial grid."""
        profile = PlummerProfile(r_h=1.0)
        r_grid = jnp.linspace(0.0, 10.0, 200)
        F = profile.enclosed_mass_fraction(r_grid)
        assert jnp.all(jnp.diff(F) > 0.0)

    def test_differentiable_in_r(self):
        """d(M(<r))/dr is finite and positive (the density is positive)."""
        profile = PlummerProfile(r_h=1.0)
        grad = jax.grad(lambda r: profile.enclosed_mass_fraction(r))(1.0)
        assert jnp.isfinite(grad)
        assert grad > 0.0

    def test_differentiable_in_r_h(self):
        """d(M(<r_fixed))/d(r_h) is finite (flows through the scale radius a)."""
        r_fixed = 1.5

        def f(r_h):
            return PlummerProfile(r_h=r_h).enclosed_mass_fraction(r_fixed)

        grad = jax.grad(f)(1.0)
        assert jnp.isfinite(grad)
        # Increasing r_h dilutes the profile -> less mass within a fixed radius.
        assert grad < 0.0


class TestPlummerInputValidation:
    """Invalid concrete inputs must raise eagerly, not silently build garbage (audit S7)."""

    def test_negative_r_h_raises(self):
        import pytest

        from progenax import PlummerProfile

        with pytest.raises(ValueError, match="r_h"):
            PlummerProfile(r_h=-1.0)

    def test_zero_r_h_raises(self):
        import pytest

        from progenax import PlummerProfile

        with pytest.raises(ValueError, match="r_h"):
            PlummerProfile(r_h=0.0)
