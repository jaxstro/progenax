"""
Tests for King (1966) velocity distribution function.

Physics tests (isotropy, dispersion profile) plus the speed-law contract: the
drawn speeds, transformed by the closed-form King speed CDF at each star's
potential, are uniform (probability integral transform).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.units import STELLAR

from progenax.kinematics.king_df import KingVelocityDF

G = STELLAR.G


class TestKingVelocityDFApi:
    """Audit A3: r_t was a stored-but-never-used field (sigma^2 = GM/(9 r_c mu),
    truncation comes from psi(xi)). Removed — no backwards-compat shim."""

    def test_constructs_without_r_t(self):
        df = KingVelocityDF(W0=7.0, r_c=1.0)
        assert not hasattr(df, "r_t")

    def test_passing_r_t_is_rejected(self):
        with pytest.raises(TypeError):
            KingVelocityDF(W0=7.0, r_c=1.0, r_t=10.0)


class TestKingVelocityDFPhysics:
    """Test King velocity DF physical properties."""

    def test_isotropic_distribution(self):
        """Velocities are isotropically distributed."""
        df = KingVelocityDF(W0=5.0, r_c=1.0)
        N = 1000
        r = 2.0
        positions = jnp.array([[r, 0.0, 0.0]] * N)
        masses = jnp.ones(N)
        key = jax.random.PRNGKey(42)

        velocities = df.sample_velocities(positions, masses, key, G=G)

        vx2_mean = jnp.mean(velocities[:, 0] ** 2)
        vy2_mean = jnp.mean(velocities[:, 1] ** 2)
        vz2_mean = jnp.mean(velocities[:, 2] ** 2)

        assert jnp.abs(vx2_mean - vy2_mean) / vx2_mean < 0.20
        assert jnp.abs(vy2_mean - vz2_mean) / vy2_mean < 0.20

    def test_mean_velocity_zero(self):
        """Mean velocity is zero (no bulk motion)."""
        df = KingVelocityDF(W0=5.0, r_c=1.0)
        N = 1000
        r = 2.0
        positions = jnp.array([[r, 0.0, 0.0]] * N)
        masses = jnp.ones(N)
        key = jax.random.PRNGKey(42)

        velocities = df.sample_velocities(positions, masses, key, G=G)

        mean_vel = jnp.mean(velocities, axis=0)
        v_std = jnp.std(velocities, axis=0)

        for i in range(3):
            assert jnp.abs(mean_vel[i]) < 3 * v_std[i] / jnp.sqrt(N)

    def test_dispersion_decreases_outward(self):
        """Velocity dispersion decreases with radius."""
        df = KingVelocityDF(W0=7.0, r_c=1.0)
        N = 500

        r_inner = 1.0
        r_outer = 5.0
        positions_inner = jnp.array([[r_inner, 0.0, 0.0]] * N)
        positions_outer = jnp.array([[r_outer, 0.0, 0.0]] * N)
        masses = jnp.ones(N)

        key_inner, key_outer = jax.random.split(jax.random.PRNGKey(42))

        velocities_inner = df.sample_velocities(positions_inner, masses, key_inner, G=G)
        velocities_outer = df.sample_velocities(positions_outer, masses, key_outer, G=G)

        sigma_inner = jnp.std(velocities_inner[:, 0])
        sigma_outer = jnp.std(velocities_outer[:, 0])

        assert sigma_inner > sigma_outer


def _king_speed_cdf(v, W):
    """Closed-form King speed CDF in units of sigma: int_0^v u^2 (e^(W - u^2/2) - 1) du
    = e^W [sqrt(pi/2) erf(v/sqrt2) - v e^(-v^2/2)] - v^3/3, normalised at v_esc."""
    from scipy.special import erf

    def raw(x):
        return np.exp(W) * (
            np.sqrt(np.pi / 2) * erf(x / np.sqrt(2)) - x * np.exp(-x * x / 2)
        ) - x**3 / 3

    return raw(v) / raw(np.sqrt(2 * W))


class TestKingSpeedLaw:
    """Each drawn speed is the inverse of the King speed CDF at its potential."""

    def test_probability_integral_transform_is_uniform(self):
        from scipy.stats import kstest

        from progenax.profiles.king import KingProfile

        n = 20000
        prof = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
        df = KingVelocityDF(W0=5.0, r_c=1.0)
        masses = jnp.ones(n)
        pos = prof.sample_positions(masses, jax.random.PRNGKey(0))
        vel = df.sample_velocities(pos, masses, jax.random.PRNGKey(1), G=1.0)
        sigma = float(df._sigma(jnp.sum(masses), 1.0))
        W = np.asarray(df.potential(jnp.linalg.norm(pos, axis=1) / df.r_c))
        v = np.asarray(jnp.linalg.norm(vel, axis=1)) / sigma
        assert np.all(v <= np.sqrt(2 * W) * (1 + 1e-14))
        pit = _king_speed_cdf(v, W)
        # one-sample KS at n = 2e4: the 99.9% critical D is 0.0138
        assert kstest(pit, "uniform").statistic < 0.0138

    def test_g1_lowered_exponential_is_king_weight(self):
        """E_gamma(1, x) = e^x - 1 (Gieles & Zocchi 2015 Eq. 2): the general-g
        speed draw at g = 1 inverts exactly the King speed weight."""
        from progenax.profiles.limepy import lowered_exponential

        x = jnp.linspace(1e-3, 10.0, 201)
        np.testing.assert_allclose(
            np.asarray(lowered_exponential(jnp.asarray(1.0), x)),
            np.asarray(jnp.expm1(x)),
            rtol=1e-14,
        )


class TestKingSamplerDeterminism:
    def test_same_key_same_velocities(self):
        from progenax.profiles.king import KingProfile

        prof = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
        df = KingVelocityDF(W0=5.0, r_c=1.0)
        m = jnp.ones(500)
        pos = prof.sample_positions(m, jax.random.PRNGKey(0))
        v1 = df.sample_velocities(pos, m, jax.random.PRNGKey(1), G=1.0)
        v2 = df.sample_velocities(pos, m, jax.random.PRNGKey(1), G=1.0)
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
