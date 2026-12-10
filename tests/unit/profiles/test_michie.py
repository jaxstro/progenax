"""Michie-King anisotropic model (Michie 1963 anisotropy + King 1966 cutoff).

Built test-first in stages. Stage 1: the anisotropic density integral michie_density(W, s),
s = r/r_a, must reduce to the King lowered-Maxwellian density at s=0 (the isotropic limit).

The isotropic-limit r_t agreement with King (the sampled-density physics) is covered
more thoroughly in the validation tier: tests/validation/test_michie_physics.py
(TestMichieIsotropicLimit::test_density_matches_king_at_large_ra,
TestMichieAnisotropyStructure::test_more_anisotropic_more_extended). The redundant
unit duplicate (test_isotropic_limit_matches_king_rt) was removed in the 2026-06
pre-release cross-tier test consolidation.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles.king import king_lowered_maxwellian_density

G = None  # filled per-test where needed


class TestMichieDensityIsotropicLimit:
    def test_s0_matches_king_shape(self):
        """At s=0 (r_a -> inf) the Michie-King density is proportional to King's."""
        from progenax.profiles.michie import michie_density

        Ws = [1.0, 3.0, 5.0, 7.0, 9.0]
        michie = jnp.array([float(michie_density(W, 0.0)) for W in Ws])
        king = king_lowered_maxwellian_density(jnp.array(Ws))
        ratio = michie / king
        assert jnp.all(jnp.abs(ratio - ratio[0]) < 1e-14 * ratio[0]), (
            f"michie_density(W,0)/king(W) not constant: {ratio}"
        )

    def test_s0_constant_is_sqrt_2pi(self):
        """The proportionality constant is sqrt(2 pi) (spherical reduction of the
        (u_r, u_t) integral vs King's normalised volume density)."""
        from progenax.profiles.michie import michie_density

        ratio = float(michie_density(5.0, 0.0)) / float(
            king_lowered_maxwellian_density(jnp.array(5.0))
        )
        assert abs(ratio - jnp.sqrt(2.0 * jnp.pi)) < 1e-14 * jnp.sqrt(2.0 * jnp.pi)

    @pytest.mark.parametrize(
        "W,s,reference",
        [
            # 40-digit mpmath quadrature of the defining (u_r, u_t) form,
            # int_0^sqrt(2W) u_t e^{-s^2 u_t^2/2} I(sqrt(2W - u_t^2)) du_t.
            (7.0, 1.0, 1366.9847950622307),
            (3.0, 2.0, 8.711300069248191),
            (0.5, 5.0, 0.028643084669231677),
            (2.0, 20.0, 0.0340869943534955),
            (1e-3, 7.0, 2.3527818773000986e-8),
        ],
    )
    def test_anisotropic_density_matches_high_precision_quadrature(
        self, W, s, reference
    ):
        """Closed-angle Gauss-Legendre density vs an independent 40-digit quadrature
        (measured <= 4.4e-16; the former 256-point trapezoid was 4e-5 to 2e-3 off)."""
        from progenax.profiles.michie import michie_density

        assert abs(float(michie_density(W, s)) / reference - 1.0) < 1e-14

    def test_anisotropy_lowers_density(self):
        """s>0 (finite r_a) suppresses tangential velocities, lowering rho_hat(W,s)."""
        from progenax.profiles.michie import michie_density

        assert float(michie_density(7.0, 1.0)) < float(michie_density(7.0, 0.0))

    def test_zero_below_boundary(self):
        from progenax.profiles.michie import michie_density

        assert float(michie_density(0.0, 0.5)) == 0.0
        assert float(michie_density(-1.0, 0.5)) == 0.0


class TestMichieMatchesLimepyG1:
    @pytest.mark.parametrize("W0,r_a", [(3.0, 100.0), (7.0, 8.0), (5.0, 2.0)])
    def test_profile_matches_independent_limepy_g1_solver(self, W0, r_a):
        """Michie-King is LIMEPY g=1 with the same anisotropy; the two densities use
        independent quadratures (Dawson-closed angle vs mapped speed-angle rule).
        Measured: r_t to 1e-14, mu to 2e-13."""
        from progenax.profiles.limepy import LIMEPYProfile
        from progenax.profiles.michie import MichieProfile

        m = MichieProfile.from_W0_rc(W0, 1.0, r_a)
        lim = LIMEPYProfile.from_W0_rc(W0, 1.0, 1.0, r_a=r_a)
        assert abs(float(m.r_t) / float(lim.r_t) - 1.0) < 1e-10
        assert abs(float(m.mu()) / float(lim.mu()) - 1.0) < 1e-10


class TestSolveMichieProfileIsotropicLimit:
    @pytest.mark.parametrize("W0", [3.0, 5.0, 7.0])
    def test_large_r_a_matches_king(self, W0):
        """ra_hat -> inf reduces the anisotropic ODE to King's; W(xi) must match."""
        from progenax.profiles.king import solve_king_profile
        from progenax.profiles.michie import solve_michie_profile

        mic = solve_michie_profile(W0, ra_hat=jnp.inf)
        king = solve_king_profile(W0)
        xi = jnp.linspace(0.0, 1.0, 300) * king.xi_t
        np.testing.assert_allclose(
            np.asarray(mic.potential(xi)), np.asarray(king.potential(xi)), atol=1e-9
        )

    def test_centre_monotone_and_tidal_zero(self):
        from progenax.profiles.michie import solve_michie_profile

        sol = solve_michie_profile(7.0, ra_hat=10.0)
        assert float(sol.potential(0.0)) == 7.0, "psi(0) = W0"
        xi = jnp.linspace(1e-3, 1.0, 400) * sol.xi_t
        assert bool(jnp.all(sol.state(xi)[:, 1] < 0.0)), "psi decreases outward"
        assert float(sol.potential(1.01 * sol.xi_t)) == 0.0


class TestMichieMaxAnisotropy:
    """Refuse an over-anisotropic model that has no finite tidal radius."""

    def test_too_anisotropic_raises(self):
        from progenax.profiles.michie import solve_michie_profile

        with pytest.raises(ValueError, match="did not reach zero"):
            solve_michie_profile(7.0, ra_hat=2.0)  # 1/r^2 tail, no finite r_t

    def test_valid_anisotropy_truncates(self):
        from progenax.profiles.michie import solve_michie_profile

        assert float(solve_michie_profile(7.0, ra_hat=10.0).xi_t) == pytest.approx(
            45.323581, rel=1e-7
        )


class TestMichieProfile:
    def test_constructs_and_samples_within_rt(self):
        from progenax.profiles.michie import MichieProfile

        prof = MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=10.0)
        assert float(prof.r_t) > 0.0
        masses = jnp.ones(3000)
        pos = prof.sample_positions(masses, jax.random.PRNGKey(0))
        assert pos.shape == (3000, 3)
        r = jnp.linalg.norm(pos, axis=1)
        assert jnp.all(r <= float(prof.r_t) * 1.001), "all particles within r_t"

    def test_more_anisotropic_is_more_extended(self):
        """Stronger anisotropy (smaller r_a) gives a larger tidal radius."""
        from progenax.profiles.michie import MichieProfile

        r_t_strong = float(MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=6.0).r_t)
        r_t_weak = float(MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=20.0).r_t)
        assert r_t_strong > r_t_weak

    def test_too_anisotropic_raises(self):
        from progenax.profiles.michie import MichieProfile

        with pytest.raises(ValueError, match="did not reach zero"):
            MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=2.0)
