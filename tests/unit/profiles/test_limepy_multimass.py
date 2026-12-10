# progenax/tests/unit/profiles/test_limepy_multimass.py
"""Unit tests for the multi-mass LIMEPY coupled equilibrium (Layers A and B).

Layer A -- solve_multicomponent_limepy(alpha_j, rescale_j, W0, g): one coupled
Poisson solve, from the regular centre to the tidal zero of the potential,

    (1/xi^2) d/dxi(xi^2 dW/dxi) = -9 sum_j alpha_j rho_j(rescale_j W),

carrying each component's mass, radius second moment and virial integrals as ODE
states (Gieles & Zocchi 2015, Eqs 24-29). The oracles are an independent DOP853
solve of the same equations at relative tolerance 1e-13, the single-mass LIMEPY
solve (delta = 0, or one component), Gauss's theorem and the virial theorem.

Layer B -- find_alpha_for_masses: the Gieles & Zocchi central-fraction iteration.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.numerics.rootfinding import certified_ppf
from scipy.integrate import solve_ivp
from scipy.special import gammainc

from progenax.profiles.limepy import solve_limepy_profile
from progenax.profiles.limepy_multimass import (
    find_alpha_for_masses,
    solve_multicomponent_limepy,
    solve_multimass_limepy,
)

_ALPHA = np.array([0.3, 0.25, 0.2, 0.12, 0.08, 0.05])
_M = np.geomspace(0.2, 20.0, 6)


def _rescale(alpha, m, delta):
    return (m / np.sum(m * alpha)) ** (2.0 * delta)


def _dop853_coupled(alpha, rescale, W0, g):
    """Independent isotropic coupled solve (scipy DOP853, rtol 1e-13), to W = 0."""

    def lowered(a, w):
        w = np.maximum(w, 0.0)
        return np.exp(w) * gammainc(a, w)

    rho0 = lowered(g + 1.5, rescale * W0)

    def rhs(x, y):
        rho = np.where(y[0] > 0, lowered(g + 1.5, rescale * y[0]), 0.0) / rho0
        return [y[1], -9.0 * np.sum(alpha * rho) - 2.0 * y[1] / x, *(rho * x * x)]

    def crossing(x, y):
        return y[0]

    crossing.terminal, crossing.direction = True, -1
    x0, f0 = 1e-6, np.sum(alpha)
    y0 = [W0 - 1.5 * f0 * x0**2, -3.0 * f0 * x0] + [x0**3 / 3.0] * len(alpha)
    sol = solve_ivp(
        rhs,
        [x0, 1e6],
        y0,
        method="DOP853",
        rtol=1e-13,
        atol=1e-16,
        events=crossing,
        dense_output=True,
    )
    return sol.t_events[0][0], sol.y_events[0][0][2:], sol.sol


class TestCoupledSolveAgainstIndependentSolve:
    """Tidal radius, potential, component masses and mass profiles against DOP853."""

    @pytest.mark.parametrize("W0,g", [(6.0, 1.5), (3.0, 1.0), (9.0, 2.0)])
    def test_matches_dop853(self, W0, g):
        rescale = _rescale(_ALPHA, _M, 0.4)
        sol = solve_multicomponent_limepy(
            jnp.asarray(_ALPHA), jnp.asarray(rescale), W0, g
        )
        xi_t, nu, ref = _dop853_coupled(_ALPHA, rescale, W0, g)
        # measured 2026-12-10: 1.1e-11 to 7.5e-11 (xi_t), 2.2e-10 (nu_j),
        # 6.4e-11 (mass profile / nu_j), 1.4e-11 (W / W0)
        assert float(sol.xi_t) == pytest.approx(xi_t, rel=4e-10)
        np.testing.assert_allclose(np.asarray(sol.nu_j), nu, rtol=1e-9)
        xi = np.geomspace(1e-3, 0.99 * xi_t, 60)
        mass = np.asarray(sol.component_mass(jnp.asarray(xi)))
        assert np.max(np.abs(mass - ref(xi)[2:].T) / nu) < 4e-10
        W = np.asarray(sol.potential(jnp.asarray(xi)))
        assert np.max(np.abs(W - ref(xi)[0])) / W0 < 1e-10

    def test_gauss_total_mass_equals_component_sum(self):
        """mu = -xi_t^2 W'(xi_t)/9 (Gauss) equals sum_j alpha_j nu_j (ODE states)."""
        for ra in (None, jnp.full(6, 10.0)):
            sol = solve_multicomponent_limepy(
                jnp.asarray(_ALPHA),
                jnp.asarray(_rescale(_ALPHA, _M, 0.4)),
                5.0,
                1.0,
                ra_hat_j=ra,
            )
            # measured 3.9e-12 (anisotropic) to 1.9e-11
            assert float(sol.mu / jnp.sum(sol.alpha_j * sol.nu_j)) == pytest.approx(
                1.0, abs=1e-10
            )

    def test_centre_series_continuous_at_start(self):
        sol = solve_multicomponent_limepy(
            jnp.asarray(_ALPHA), jnp.asarray(_rescale(_ALPHA, _M, 0.4)), 5.0, 1.0
        )
        x = jnp.array([0.999e-6, 1.001e-6])
        np.testing.assert_allclose(
            np.asarray(sol.component_mass(x)) * 3.0 / np.asarray(x)[:, None] ** 3,
            1.0,
            rtol=1e-9,
        )


class TestKineticProfile:
    """Kinetic state tau_j(<xi) and the local mean square speed <u^2>_j(xi)."""

    def test_bin_mean_square_speed_against_quadrature(self):
        """[tau_j]/[nu_j] over a radial bin equals the quadrature of the closed form.

        Bins holding at least 1% of a component's mass; the states carry an absolute
        error ~1e-10 of their totals, so a bin average is good to ~1e-10 / (bin
        fraction). The quadrature uses the solved potential, whose relative error
        grows toward the tidal radius (W -> 0).
        """
        from scipy.integrate import quad

        alpha, rescale, W0, g = _ALPHA, _rescale(_ALPHA, _M, 0.4), 5.0, 1.0
        sol = solve_multicomponent_limepy(
            jnp.asarray(alpha), jnp.asarray(rescale), W0, g
        )
        np.testing.assert_allclose(
            np.asarray(sol.component_kinetic(sol.xi_t)),
            np.asarray(sol.tau_j),
            rtol=1e-13,
        )
        xi_t = float(sol.xi_t)
        edges = np.array([0.0, 0.3, 2.0, 0.6 * xi_t, xi_t])
        d_nu = np.diff(np.asarray(sol.component_mass(jnp.asarray(edges))), axis=0)
        d_tau = np.diff(np.asarray(sol.component_kinetic(jnp.asarray(edges))), axis=0)

        def lowered(a, w):
            return np.exp(w) * gammainc(a, w) if w > 0 else 0.0

        W = lambda x: float(sol.potential(jnp.asarray(x)))  # noqa: E731
        nu = np.asarray(sol.nu_j)
        for j in range(6):
            for k in range(len(edges) - 1):
                if d_nu[k, j] < 0.01 * nu[j]:
                    continue
                lo, hi = edges[k], edges[k + 1]
                rho = quad(
                    lambda x: lowered(g + 1.5, rescale[j] * W(x)) * x * x,
                    lo,
                    hi,
                    epsabs=0,
                    epsrel=1e-13,
                    limit=200,
                )[0]
                ku2 = quad(
                    lambda x: 3 * lowered(g + 2.5, rescale[j] * W(x)) * x * x,
                    lo,
                    hi,
                    epsabs=0,
                    epsrel=1e-13,
                    limit=200,
                )[0]
                # measured 2026-12-10: <= 2.2e-9 (outermost bin, 2.5% of the mass)
                assert d_tau[k, j] / d_nu[k, j] == pytest.approx(ku2 / rho, rel=5e-9)

    def test_local_mean_square_speed_closed_form(self):
        rescale, g = _rescale(_ALPHA, _M, 0.4), 1.0
        sol = solve_multicomponent_limepy(
            jnp.asarray(_ALPHA), jnp.asarray(rescale), 5.0, g
        )
        xi = jnp.geomspace(1e-2, 0.95 * sol.xi_t, 25)
        W_j = np.asarray(sol.potential(xi))[:, None] * rescale
        # <u^2>_j = 3 E_gamma(g+5/2, W_j) / E_gamma(g+3/2, W_j), E_gamma(s, w) = e^w P(s, w)
        exact = 3.0 * gammainc(g + 2.5, W_j) / gammainc(g + 1.5, W_j)
        u2 = np.asarray(sol.mean_square_speed_components(xi))
        np.testing.assert_allclose(u2, exact, rtol=1e-12)
        assert np.all(
            np.asarray(sol.mean_square_speed_components(1.01 * sol.xi_t)) == 0
        )


class TestVirialEquilibrium:
    """Each component of a self-consistent model has 2 T_j + W_j = 0 exactly."""

    @pytest.mark.parametrize("ra", [None, 10.0])
    def test_component_virial_ratios_half(self, ra):
        sol = solve_multicomponent_limepy(
            jnp.asarray(_ALPHA),
            jnp.asarray(_rescale(_ALPHA, _M, 0.4)),
            5.0,
            1.0,
            ra_hat_j=None if ra is None else jnp.full(6, ra),
        )
        # measured 2026-12-10: max |Q_j - 1/2| = 1.5e-11 to 1.3e-10
        np.testing.assert_allclose(np.asarray(sol.virial_ratios()), 0.5, atol=1e-9)


class TestSingleMassCorners:
    """delta = 0, equal rescalings or one component reduce to single-mass LIMEPY."""

    @pytest.mark.parametrize("g", [0.0, 1.0, 2.0])
    def test_delta0_recovers_single_mass(self, g):
        W0 = 7.0
        multi = solve_multimass_limepy(
            jnp.array([0.6, 0.3, 0.1]), jnp.array([0.3, 1.0, 8.0]), W0, g, 0.0
        )
        single = solve_limepy_profile(W0, g)
        # Two independent adaptive solves. Against DOP853 (rtol 1e-13), measured
        # 2026-12-10: single 3.6e-11 / 8.0e-11 / 3.5e-10 and multi 1.3e-11 /
        # 3.3e-11 / 1.2e-10 for g = 0 / 1 / 2 (xi_t = 19, 34, 242: the root of
        # the extended g = 2 model is less well conditioned).
        assert float(multi.xi_t) == pytest.approx(float(single.xi_t), rel=6e-10)
        xi = jnp.linspace(0.0, 1.0, 200) * single.xi_t
        np.testing.assert_allclose(
            np.asarray(multi.potential(xi)),
            np.asarray(single.potential(xi)),
            rtol=0,
            atol=1e-10 * W0,
        )
        rho = np.asarray(multi.density_components(xi))
        np.testing.assert_allclose(rho, rho[:, :1] * np.ones((1, 3)), rtol=1e-14)

    def test_equal_rescale_recovers_single_component(self):
        multi = solve_multicomponent_limepy(
            jnp.array([0.6, 0.4]), jnp.array([1.0, 1.0]), 7.0, 1.0
        )
        single = solve_limepy_profile(7.0, 1.0)
        assert float(multi.xi_t) == pytest.approx(float(single.xi_t), rel=1e-10)
        assert float(multi.mu) == pytest.approx(float(single.mu), rel=1e-9)

    @pytest.mark.slow
    def test_single_component_recovers_single_mass_anisotropic(self):
        single = solve_limepy_profile(7.0, 1.0, ra_hat=8.0)
        multi = solve_multimass_limepy(
            jnp.array([1.0]), jnp.array([1.0]), 7.0, 1.0, 0.5, ra_hat=8.0
        )
        # was a 2e-3 gate with the interpolated density table
        assert float(multi.xi_t) == pytest.approx(float(single.xi_t), rel=1e-9)
        xi = jnp.linspace(0.0, 1.0, 100) * single.xi_t
        np.testing.assert_allclose(
            np.asarray(multi.potential(xi)),
            np.asarray(single.potential(xi)),
            atol=1e-9 * 7.0,
        )

    def test_infinite_anisotropy_radius_is_isotropic(self):
        """ra_hat_j = inf takes the anisotropic quadrature at p = 0: the isotropic model."""
        alpha, rescale = jnp.array([0.6, 0.4]), jnp.array([1.0, 1.6])
        iso = solve_multicomponent_limepy(alpha, rescale, 7.0, 1.0)
        inf = solve_multicomponent_limepy(
            alpha, rescale, 7.0, 1.0, ra_hat_j=jnp.array([jnp.inf, jnp.inf])
        )
        assert float(inf.xi_t) == pytest.approx(float(iso.xi_t), rel=1e-10)
        np.testing.assert_allclose(
            np.asarray(inf.nu_j), np.asarray(iso.nu_j), rtol=1e-10
        )

    def test_mass_wrapper_matches_direct_core(self):
        m_j, alpha, delta = jnp.array([0.5, 4.0]), jnp.array([0.6, 0.4]), 0.5
        rescale = (m_j / jnp.sum(m_j * alpha)) ** (2.0 * delta)
        a = solve_multimass_limepy(alpha, m_j, 7.0, 1.0, delta)
        b = solve_multicomponent_limepy(alpha, rescale, 7.0, 1.0)
        assert float(a.xi_t) == float(b.xi_t)
        np.testing.assert_array_equal(np.asarray(a.nu_j), np.asarray(b.nu_j))


def _half_mass_xi(sol, j):
    """Half-mass radius of component j: certified inverse of nu_j(<xi)/nu_j."""
    return float(
        certified_ppf(
            lambda x, s: s.component_mass(x)[j] / s.nu_j[j],
            sol,
            jnp.asarray(0.5),
            jnp.zeros(()),
            sol.xi_t,
        )
    )


class TestSegregation:
    def test_segregation_strength_increases_with_delta(self):
        """Light/heavy half-mass-radius ratio is 1 at delta = 0 and grows with delta."""
        m_j, alpha = jnp.array([0.3, 8.0]), jnp.array([0.5, 0.5])
        ratios = []
        for delta in (0.0, 0.2, 0.4, 0.5, 0.6):
            sol = solve_multimass_limepy(alpha, m_j, 7.0, 1.0, delta)
            ratios.append(_half_mass_xi(sol, 0) / _half_mass_xi(sol, 1))
        assert ratios[0] == pytest.approx(1.0, abs=1e-12)
        assert np.all(np.diff(ratios) > 0), ratios

    def test_colder_component_is_more_concentrated(self):
        sol = solve_multicomponent_limepy(
            jnp.array([0.5, 0.5]), jnp.array([1.0, 4.0]), 7.0, 1.0
        )
        assert _half_mass_xi(sol, 1) < _half_mass_xi(sol, 0)

    @pytest.mark.slow
    def test_anisotropy_changes_the_potential(self):
        alpha, rescale = jnp.array([0.6, 0.4]), jnp.array([1.0, 2.0])
        iso = solve_multicomponent_limepy(alpha, rescale, 7.0, 1.0)
        aniso = solve_multicomponent_limepy(
            alpha, rescale, 7.0, 1.0, ra_hat_j=jnp.array([8.0, 8.0])
        )
        assert float(aniso.xi_t) > 1.01 * float(iso.xi_t)


def _central_difference(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


class TestDerivatives:
    """AD through the coupled solve against central differences (step 1e-4)."""

    @pytest.mark.slow
    @pytest.mark.parametrize("which", ["W0", "g", "delta"])
    def test_tidal_radius_and_masses(self, which):
        import diffrax

        m_j, alpha = jnp.array([0.3, 1.0, 8.0]), jnp.array([0.6, 0.3, 0.1])
        base = dict(W0=7.0, g=1.0, delta=0.4)

        def f(x, adjoint=None):
            p = dict(base, **{which: x})
            sol = solve_multimass_limepy(
                alpha, m_j, p["W0"], p["g"], p["delta"], adjoint=adjoint
            )
            return jnp.concatenate([sol.xi_t[None], sol.nu_j])

        ad = np.asarray(jax.jacfwd(lambda x: f(x, diffrax.ForwardMode()))(base[which]))
        fd = np.asarray(_central_difference(f, base[which], 1e-4))
        # ODE noise / h ~ 1e-6 relative
        np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-8)

    @pytest.mark.slow
    def test_anisotropic_radius_and_eta(self):
        m_j, alpha = jnp.array([1.0, 4.0]), jnp.array([0.6, 0.4])

        def f(params):
            ra, eta = params
            sol = solve_multimass_limepy(alpha, m_j, 7.0, 1.0, 0.4, ra_hat=ra, eta=eta)
            return sol.xi_t

        x = jnp.array([10.0, 0.3])
        ad = np.asarray(jax.grad(f)(x))
        fd = [
            float(_central_difference(lambda t: f(x.at[k].set(t)), x[k], 1e-4))
            for k in range(2)
        ]
        np.testing.assert_allclose(ad, fd, rtol=1e-5)

    def test_rescale(self):
        alpha = jnp.array([0.5, 0.5])

        def f(rescale):
            return solve_multicomponent_limepy(alpha, rescale, 7.0, 1.0).xi_t

        x = jnp.array([1.0, 2.0])
        ad = np.asarray(jax.grad(f)(x))
        fd = [
            float(_central_difference(lambda t: f(x.at[k].set(t)), x[k], 1e-4))
            for k in range(2)
        ]
        np.testing.assert_allclose(ad, fd, rtol=1e-5)


class TestEigenvalueSolve:
    """Layer B: find_alpha_for_masses iterates alpha_j to reproduce target masses M_j."""

    pytestmark = pytest.mark.slow

    def _kroupa_like_components(self, n=4):
        m_edges = np.geomspace(0.1, 20.0, n + 1)
        m_j = np.sqrt(m_edges[:-1] * m_edges[1:])
        M_j = np.array(
            [(e1**-0.3 - e0**-0.3) / -0.3 for e0, e1 in zip(m_edges[:-1], m_edges[1:])]
        )
        return jnp.asarray(m_j), jnp.asarray(M_j)

    def test_realized_masses_match_targets(self):
        m_j, M_j = self._kroupa_like_components(4)
        alpha_j, residual = find_alpha_for_masses(
            m_j, M_j, W0=7.0, g=1.0, delta=0.5, n_iter=60, tol=1e-10
        )
        assert float(residual) <= 1e-10
        sol = solve_multimass_limepy(alpha_j, m_j, 7.0, 1.0, 0.5)
        np.testing.assert_allclose(
            np.asarray(sol.realized_fractions()),
            np.asarray(M_j / jnp.sum(M_j)),
            atol=1e-10,
        )

    def test_delta0_alpha_equals_mass_fractions(self):
        """At delta = 0 every nu_j is equal, so the realized fraction is alpha_j."""
        m_j, M_j = self._kroupa_like_components(4)
        alpha_j, residual = find_alpha_for_masses(
            m_j, M_j, W0=6.0, g=1.0, delta=0.0, n_iter=40
        )
        np.testing.assert_allclose(
            np.asarray(alpha_j), np.asarray(M_j / jnp.sum(M_j)), atol=1e-14
        )

    def test_alpha_normalized_and_positive(self):
        m_j, M_j = self._kroupa_like_components(5)
        alpha_j, _ = find_alpha_for_masses(m_j, M_j, W0=7.0, g=1.5, delta=0.4)
        assert float(jnp.sum(alpha_j)) == pytest.approx(1.0, abs=1e-14)
        assert bool(jnp.all(alpha_j > 0.0))

    def test_anisotropic_realized_masses_match_targets(self):
        m_j, M_j = jnp.array([0.5, 2.0]), jnp.array([1.0, 1.0])
        alpha_j, residual = find_alpha_for_masses(
            m_j, M_j, W0=5.0, g=1.0, delta=0.4, n_iter=40, ra_hat=10.0, tol=1e-10
        )
        assert float(residual) <= 1e-10
        sol = solve_multimass_limepy(alpha_j, m_j, 5.0, 1.0, 0.4, ra_hat=10.0)
        np.testing.assert_allclose(
            np.asarray(sol.realized_fractions()), [0.5, 0.5], atol=1e-10
        )

    def test_differentiable_in_targets_and_delta(self):
        m_j, M_j = self._kroupa_like_components(3)

        def metric(M, delta):
            a, _ = find_alpha_for_masses(m_j, M, 7.0, 1.0, delta, n_iter=60, tol=1e-12)
            return jnp.sum(a**2)

        dM, dd = jax.grad(metric, argnums=(0, 1))(M_j, 0.4)
        fd = float(_central_difference(lambda d: metric(M_j, d), 0.4, 1e-4))
        assert jnp.all(jnp.isfinite(dM)) and jnp.any(jnp.abs(dM) > 0)
        assert float(dd) == pytest.approx(fd, rel=1e-5)
