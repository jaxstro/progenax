"""Unit tests for the Tout+1996 ZAMS stellar relations (progenax.stellar).

Gradient coverage note (2026-07 quality trim): the former per-class finite-only
``test_differentiable`` smokes were deleted — a silently zeroed gradient passes
``isfinite`` (audit T6). All five entry points are FD-audited with teeth by the
grad-audit registry (tests/validation/grad_audit/registry.py :: zams_luminosity /
zams_radius / zams_effective_temperature / zams_surface_gravity /
inverse_zams_luminosity).

Anchors are the PDF-verified solar (M=1, Z=0.02) values from
docs/core-papers/tout1996_zams_coefficients_verified.md:
    L = 0.6977 Lsun, R = 0.8882 Rsun, T_eff ~ 5600 K, log g ~ 4.54.
"""

import jax
import jax.numpy as jnp
import pytest

import progenax  # noqa: F401 — enables float64 on import
from progenax.stellar import (
    inverse_zams_luminosity,
    zams_effective_temperature,
    zams_luminosity,
    zams_radius,
    zams_surface_gravity,
)


class TestZAMSLuminosity:
    def test_sun_anchor(self):
        # Tout+1996 Sun ZAMS L = 0.6977 Lsun (verified P1)
        assert zams_luminosity(jnp.array(1.0)) == pytest.approx(0.698, abs=0.01)

    def test_broadcasts_over_array(self):
        L = zams_luminosity(jnp.array([0.5, 1.0, 10.0]))
        assert L.shape == (3,)
        assert jnp.all(L[1:] > L[:-1])  # monotone increasing


class TestZAMSRadius:
    def test_sun_anchor(self):
        # Tout+1996 Sun ZAMS R = 0.8882 Rsun (verified P1)
        assert zams_radius(jnp.array(1.0)) == pytest.approx(0.888, abs=0.01)

    def test_broadcasts_over_array(self):
        R = zams_radius(jnp.array([0.5, 1.0, 10.0]))
        assert R.shape == (3,)
        assert jnp.all(R > 0)
        # 10 Msun ZAMS radius is a few Rsun
        assert 2.0 < R[2] < 8.0


class TestZAMSEffectiveTemperature:
    def test_sun_anchor(self):
        # Stefan-Boltzmann from the verified L,R -> ~5600 K (pinned with abs=150)
        teff = zams_effective_temperature(jnp.array(1.0))
        assert teff == pytest.approx(5600.0, abs=150.0)

    def test_broadcasts_over_array(self):
        teff = zams_effective_temperature(jnp.array([0.5, 1.0, 10.0]))
        assert teff.shape == (3,)
        assert jnp.all(teff > 0)
        assert jnp.all(teff[1:] > teff[:-1])  # hotter at higher mass


class TestZAMSSurfaceGravity:
    def test_sun_anchor(self):
        # log g = log10(G M / R^2) in cgs -> ~4.54 dex for the ZAMS Sun
        logg = zams_surface_gravity(jnp.array(1.0))
        assert logg == pytest.approx(4.54, abs=0.1)

    def test_broadcasts_over_array(self):
        logg = zams_surface_gravity(jnp.array([0.5, 1.0, 10.0]))
        assert logg.shape == (3,)
        assert jnp.all(jnp.isfinite(logg))


class TestInverseZAMSLuminosity:
    def test_round_trip(self):
        m = jnp.array([0.5, 1.0, 5.0, 20.0])
        m_rec = inverse_zams_luminosity(zams_luminosity(m))
        assert jnp.allclose(m_rec, m, rtol=1e-5)

    def test_scalar_in_scalar_out(self):
        L = zams_luminosity(jnp.array(1.0))
        m = inverse_zams_luminosity(L)
        assert jnp.ndim(m) == 0
        assert m == pytest.approx(1.0, rel=1e-5)


class TestMetallicityDependence:
    def test_low_Z_differs_from_solar_and_finite(self):
        m = jnp.array(1.0)
        L_solar = zams_luminosity(m, Z=0.02)
        L_lowZ = zams_luminosity(m, Z=0.001)
        assert jnp.isfinite(L_lowZ) and L_lowZ > 0
        # Lower metallicity changes ZAMS L at fixed mass (different, not equal)
        assert not jnp.isclose(L_lowZ, L_solar, rtol=1e-3)

    def test_radius_metallicity_finite(self):
        R_lowZ = zams_radius(jnp.array(1.0), Z=0.0005)
        assert jnp.isfinite(R_lowZ) and R_lowZ > 0

    def test_Z_outside_fitted_range_raises(self):
        # Tout+1996 p. 262: metallicity extrapolation "should be avoided at all costs".
        import equinox as eqx

        for Z in (0.5, 1e-8):
            with pytest.raises(eqx.EquinoxRuntimeError):
                zams_luminosity(jnp.array(1.0), Z=Z)

    def test_inverse_is_exact_and_nan_outside_bracket(self):
        m = jnp.geomspace(0.08, 100.0, 50)
        assert float(jnp.max(jnp.abs(inverse_zams_luminosity(zams_luminosity(m)) / m - 1))) < 1e-13
        # implicit derivative: dM/dL = 1 / (dL/dM)
        dm = jax.grad(lambda L: inverse_zams_luminosity(L))(zams_luminosity(2.0))
        assert float(dm * jax.grad(zams_luminosity)(2.0)) == pytest.approx(1.0, rel=1e-12)
        assert bool(jnp.isnan(inverse_zams_luminosity(zams_luminosity(200.0))))


class TestValidRange:
    def test_low_mass_finite_positive(self):
        # 0.1 Msun — lower edge of the Tout+1996 fitted range
        for fn in (
            zams_luminosity,
            zams_radius,
            zams_effective_temperature,
            zams_surface_gravity,
        ):
            v = fn(jnp.array(0.1))
            assert jnp.isfinite(v) and v > 0

    def test_high_mass_finite_positive(self):
        # 100 Msun — upper edge of the fitted range
        for fn in (
            zams_luminosity,
            zams_radius,
            zams_effective_temperature,
            zams_surface_gravity,
        ):
            v = fn(jnp.array(100.0))
            assert jnp.isfinite(v) and v > 0

    def test_inverse_round_trip_wide_grid(self):
        m = jnp.geomspace(0.1, 100.0, 25)
        m_rec = inverse_zams_luminosity(zams_luminosity(m))
        assert jnp.allclose(m_rec, m, rtol=1e-4)


class TestJaxTransforms:
    def test_jit_compiles(self):
        f = jax.jit(zams_luminosity)
        out = f(jnp.array([1.0, 2.0, 5.0]))
        assert jnp.all(jnp.isfinite(out))

    def test_jit_inverse_compiles(self):
        f = jax.jit(inverse_zams_luminosity)
        out = f(jnp.array([0.7, 10.0, 100.0]))
        assert jnp.all(jnp.isfinite(out)) and jnp.all(out > 0)

    def test_vmap_over_mass(self):
        out = jax.vmap(zams_radius)(jnp.array([0.5, 1.0, 2.0]))
        assert out.shape == (3,) and jnp.all(out > 0)

    def test_vmap_over_metallicity(self):
        Zs = jnp.array([0.001, 0.004, 0.02])
        out = jax.vmap(lambda z: zams_luminosity(jnp.array(1.0), z))(Zs)
        assert out.shape == (3,) and jnp.all(jnp.isfinite(out))
