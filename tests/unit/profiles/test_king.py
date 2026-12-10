# progenax/tests/unit/profiles/test_king.py
"""
Unit tests for KingProfile audit invariants.

Covers the Poisson solution against an independent solve (tidal radius, density,
mass), the vacuum continuation, the exact mass CDF and its certified inverse.

ODE-solution and profile-property physics (truncation, isotropy, concentration,
density, equilibrium DF, King Table II) is covered more thoroughly in the
validation tier: tests/validation/test_king_physics.py. The redundant unit
duplicates were removed in the 2026-06 pre-release test consolidation.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles import KingProfile
from progenax.profiles.king import king_lowered_maxwellian_density


def _dop853_king(W0):
    """Independent King solve: scipy DOP853 at rtol 1e-13 with an event at W = 0."""
    from scipy.integrate import solve_ivp
    from scipy.special import gammainc

    def rho(
        w,
    ):  # e^W P(5/2, W): the King density without the closed form's cancellation
        return np.exp(w) * gammainc(2.5, w) if w > 0 else 0.0

    def rhs(x, y):
        return [y[1], -9 * rho(y[0]) / rho(W0) - 2 * y[1] / x]

    def crossing(x, y):
        return y[0]

    crossing.terminal, crossing.direction = True, -1
    x0 = 1e-6
    return solve_ivp(
        rhs,
        (x0, 1e8),
        [W0 - 1.5 * x0**2, -3 * x0],
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
        dense_output=True,
        events=crossing,
    )


class TestPoissonSolutionAgainstIndependentSolve:
    """The continuous Poisson solution against an independent DOP853 solve at rtol
    1e-13: tidal radius, density and mass (Gauss) to the ODE tolerance, with no
    output grid or domain setting (measured: xi_t 8e-11, rho 3e-11, mu 5e-10)."""

    @pytest.mark.parametrize("W0", [0.5, 3.0, 7.0, 12.0, 16.0])
    def test_tidal_radius_density_and_mass(self, W0):
        ref = _dop853_king(W0)
        xi_t_ref = ref.t_events[0][0]
        mu_ref = -(xi_t_ref**2) * ref.y_events[0][0][1] / 9
        prof = KingProfile.from_W0_rc(W0=W0, r_c=1.0)
        assert float(prof.r_t) / xi_t_ref - 1 == pytest.approx(0.0, abs=5e-10)
        assert float(prof.mu()) / mu_ref - 1 == pytest.approx(0.0, abs=3e-9)
        xi = np.geomspace(1e-3, 0.999 * xi_t_ref, 200)
        rho0 = float(king_lowered_maxwellian_density(jnp.asarray(W0)))
        rho_ref = (
            np.array(king_lowered_maxwellian_density(jnp.asarray(ref.sol(xi)[0])))
            / rho0
        )
        assert np.max(np.abs(np.array(prof.density(jnp.asarray(xi))) - rho_ref)) < 2e-10

    def test_traced_construction_matches_eager_at_high_concentration(self):
        """No domain to size: a jitted W0 = 12 model equals the eager one to rounding."""
        eager = KingProfile.from_W0_rc(W0=12.0, r_c=1.0)
        traced = jax.jit(lambda w: KingProfile.from_W0_rc(W0=w, r_c=1.0))(12.0)
        assert float(traced.r_t) == pytest.approx(float(eager.r_t), rel=4e-15)

    def test_potential_continues_into_vacuum(self):
        """Beyond r_t the raw potential is the vacuum solution W = C (1/xi_t - 1/xi),
        C = xi_t^2 W'(xi_t), and the enclosed mass is constant (Gauss)."""
        prof = KingProfile.from_W0_rc(W0=7.0, r_c=1.0)
        sol = prof.solution
        xi = jnp.array([1.5, 4.0]) * sol.xi_t
        C = sol.xi_t**2 * sol.state_t[1]
        np.testing.assert_allclose(
            sol.raw_potential(xi), C * (1 / sol.xi_t - 1 / xi), rtol=1e-14
        )
        np.testing.assert_allclose(sol.enclosed_mass(xi), sol.mu, rtol=1e-14)
        assert bool(jnp.all(prof.density(xi) == 0.0))


class TestMassProfileAndRadii:
    """M(<r)/M = mu(<xi)/mu from Gauss's theorem; radii by its certified inverse."""

    def test_cdf_matches_quadrature_of_density(self):
        from scipy.integrate import quad

        prof = KingProfile.from_W0_rc(W0=7.0, r_c=2.0)
        r_t = float(prof.r_t)

        def mass(b):
            return quad(
                lambda x: float(prof.density(jnp.asarray(x))) * x * x,
                0.0,
                b,
                epsabs=0.0,
                epsrel=1e-12,
                limit=400,
            )[0]

        total = mass(r_t)
        for r in (0.3, 2.0, 0.5 * r_t):
            assert float(prof.cdf(r)) == pytest.approx(mass(r) / total, abs=3e-10)
        assert float(prof.cdf(0.0)) == 0.0 and float(prof.cdf(r_t)) == 1.0

    def test_sampled_radii_invert_cdf_and_differentiate(self):
        prof = KingProfile.from_W0_rc(W0=7.0, r_c=2.0)
        key = jax.random.PRNGKey(0)
        r = prof._sample_radii(key, 4096)
        u = jax.random.uniform(key, (4096,))
        assert float(jnp.max(jnp.abs(prof.cdf(r) - u))) < 4e-15

        def total(w):
            return jnp.sum(KingProfile.from_W0_rc(w, 2.0)._sample_radii(key, 64))

        h = 1e-2
        fd = (
            -total(7.0 + 2 * h)
            + 8 * total(7.0 + h)
            - 8 * total(7.0 - h)
            + total(7.0 - 2 * h)
        ) / (12 * h)
        assert float(jax.grad(total)(7.0)) / float(fd) - 1 == pytest.approx(
            0.0, abs=1e-6
        )


class TestKingInputValidation:
    """Invalid concrete inputs must raise eagerly (audit S7): W0<=0 silently gave a
    degenerate r_t=1e-6 r_c model; r_c<=0 is unphysical."""

    def test_nonpositive_W0_raises(self):
        import pytest

        from progenax import KingProfile

        with pytest.raises(ValueError, match="W0"):
            KingProfile.from_W0_rc(-1.0, 1.0)

    def test_nonpositive_r_c_raises(self):
        import pytest

        from progenax import KingProfile

        with pytest.raises(ValueError, match="r_c"):
            KingProfile.from_W0_rc(7.0, -1.0)
