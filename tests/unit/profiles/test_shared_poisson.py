"""The continuous shared potential against exact potentials and mass profiles.

G = 1 and total mass 1 (the solution's units). Tolerances are tied to the ODE's
relative tolerance (1e-10) and the core Chebyshev series; measured values are in
each docstring.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles import KingProfile, PlummerProfile
from progenax.profiles.shared_poisson import (
    SharedPoissonSolution,
    _king_drho_dW,
    density_x,
)

_A_PLUMMER = 1.0 / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # r_h giving scale radius 1


def _plummer_exact(r, rt):
    """Psi, dPsi/dx, d^2Psi/dx^2 (x = r^2) of the unit-mass truncated Plummer."""
    Mt = 4.0 * np.pi / 3.0 * rt**3 / (1.0 + rt**2) ** 1.5
    A = (4.0 * np.pi / 3.0) / Mt
    b = 1.0 + np.asarray(r) ** 2
    Psi = A * (b**-0.5 - (1.0 + rt**2) ** -0.5)
    return Psi, -0.5 * A * b**-1.5, 0.75 * A * b**-2.5


@pytest.mark.parametrize("rt", [10.0, 100.0])
def test_truncated_plummer_potential_and_derivatives(rt):
    """Psi, Psi_x and Psi_xx from the centre (inside the core series) to r_t/2,
    and the mass profile, to 1e-9 relative (measured 2e-11 to 7e-11)."""
    pot = SharedPoissonSolution([PlummerProfile(r_h=_A_PLUMMER)], [1.0], rt)
    r = jnp.array([0.0, 1e-6, 1e-3, 0.3, 0.999, 1.0, 1.001, 3.0, 0.5 * rt])
    Psi, _ = pot.potential_and_mass(r)
    Px, Pxx = pot.x_derivatives(r)
    for got, exact in zip((Psi, Px, Pxx), _plummer_exact(r, rt)):
        np.testing.assert_allclose(np.asarray(got), exact, rtol=1e-9)
    # M(<1)/M(<r_t) of a Plummer sphere with scale radius 1
    cdf_exact = 2.0**-1.5 / (rt**3 / (1.0 + rt**2) ** 1.5)
    assert float(pot.component_cdf(1.0)[0]) == pytest.approx(cdf_exact, rel=1e-9)
    assert float(pot.potential(rt)) == 0.0


def test_component_masses_are_the_mass_fractions():
    pot = SharedPoissonSolution(
        [PlummerProfile(2.0), PlummerProfile(0.5)], [0.7, 0.3], 60.0
    )
    np.testing.assert_allclose(
        np.asarray(pot.component_mass(jnp.asarray(60.0))), [0.7, 0.3], rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(pot.component_mass(jnp.asarray(60.0 * (1 - 1e-12)))),
        [0.7, 0.3],
        rtol=1e-9,
    )


@pytest.mark.parametrize("W0", [3.0, 12.0])
def test_king_potential_and_mass_are_the_king_solution(W0):
    """Psi/sigma^2 equals King's own W(r) to 1e-8 (measured <= 3e-9) and the radial
    CDF King's own to 1e-9 (measured 2e-10), at W0 = 12 too, where r_t ~ 550 r_c
    and the core is resolved by the core series, not by a grid."""
    k = KingProfile.from_W0_rc(W0, 1.0)
    pot = SharedPoissonSolution([k], [1.0], k.r_t)
    s2 = float(pot.Psi0) / W0
    r = jnp.array([0.0, 1e-4, 0.5, 1.0, 2.0, 0.5 * float(k.r_t)])
    np.testing.assert_allclose(
        np.asarray(pot.potential(r)) / s2,
        np.asarray(k.solution.potential(r)),
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        np.asarray(pot.component_cdf(r)[1:, 0]), np.asarray(k.cdf(r))[1:], rtol=1e-9
    )
    # rho_xx inside the core: the Chebyshev series equals the direct integrals
    rq = jnp.array([1e-3, 0.2, 0.7, 0.99]) * float(pot.r_s)
    np.testing.assert_allclose(
        np.asarray(pot.component_x(0, rq)[2]),
        np.asarray(density_x(k, rq)[2]),
        rtol=1e-9,
    )


def test_king_density_derivative_closed_form_matches_autodiff():
    """The closed-form d rho/dW (the erf'/boundary cancellation) equals jax.grad
    of the King lowered-Maxwellian density."""
    from progenax.profiles.king import king_lowered_maxwellian_density

    W = jnp.linspace(0.01, 9.0, 400)
    ad = jax.vmap(jax.grad(king_lowered_maxwellian_density))(W)
    np.testing.assert_allclose(np.asarray(_king_drho_dW(W)), np.asarray(ad), rtol=1e-10)


def test_radius_of_potential_inverts_the_potential():
    """Psi(r(Psi)) = Psi to rounding from the centre to the edge, and r(Psi0) = 0
    exactly. (r itself is ill-conditioned near the centre, where Psi0 - Psi grows
    as r^2: one ulp of Psi moves r = 1e-4 by 3e-9 of itself.)"""
    pot = SharedPoissonSolution([PlummerProfile(r_h=_A_PLUMMER)], [1.0], 10.0)
    r = jnp.array([0.0, 1e-4, 0.1, 1.0, 5.0, 9.9])
    Psi = pot.potential(r)
    back = pot.radius_of_potential(Psi)
    assert float(back[0]) == 0.0
    np.testing.assert_allclose(
        np.asarray(pot.potential(back)), np.asarray(Psi), rtol=1e-13
    )
    np.testing.assert_allclose(np.asarray(back[2:]), np.asarray(r[2:]), rtol=1e-12)


def test_potential_derivative_matches_finite_difference():
    """d Psi(r = 1)/d(scale radius) through the dense ODE solution (DirectAdjoint)."""

    def psi(scale):
        pot = SharedPoissonSolution([PlummerProfile(r_h=scale)], [1.0], 10.0)
        return pot.potential(jnp.asarray(1.0))

    h = 1e-5
    fd = (float(psi(1.0 + h)) - float(psi(1.0 - h))) / (2.0 * h)
    assert float(jax.grad(psi)(1.0)) == pytest.approx(fd, rel=1e-6)


def test_zero_potential_is_the_tidal_radius_under_jit():
    """Psi = 0 inverts to r_t exactly, and r_t's derivative is carried.

    Under a jitted, vectorised evaluation the raw sum M/r - 1/r_t + ... rounds to
    1.1e-16 at r_t for this mix (EFF core a = 0.68), which left Psi = 0
    unbracketed and the inverse NaN before the boundary value was taken exactly.
    """
    from progenax.profiles import EFFProfile

    def r_of(a, rt):
        pot = SharedPoissonSolution(
            [PlummerProfile(r_h=2.0), EFFProfile(a=a, gamma=5.0, r_t=9.0)],
            [0.6, 0.4],
            rt,
        )
        return pot.radius_of_potential(jnp.array([0.0, 1e-300, 1e-16]))

    for a in (0.67, 0.68, 0.70):
        r = np.asarray(jax.jit(r_of)(jnp.asarray(a), jnp.asarray(9.0)))
        np.testing.assert_array_equal(r[:2], 9.0)
        # Psi = 1e-16 lies inside the edge by Psi r_t^2 / M = 8.1e-15 (|dPsi/dr| =
        # M/r_t^2 with M = 1). The raw potential there is a sum of three O(1) terms,
        # M/r - 1/r_t + (n_t - n), each rounded to eps/2, so the inverse can be off by
        # up to 3 (eps/2) r_t^2 = 2.7e-14 (measured 2.1e-14).
        eps = np.finfo(np.float64).eps
        assert abs(r[2] - (9.0 - 1e-16 * 81.0)) <= 3.0 * (eps / 2.0) * 81.0
    d = jax.grad(lambda rt: r_of(jnp.asarray(0.68), rt)[0])(jnp.asarray(9.0))
    assert float(d) == 1.0


def test_inverse_potential_is_regular_at_the_centre():
    """r(Psi) is solved in x = r^2, where dPsi/dx -> -(2 pi/3) rho_c is finite, so
    Psi a few ulp below Psi0 inverts to r ~ sqrt(eps) instead of failing, and Psi0
    itself is the centre in a vectorised call (where Psi/Psi0 may round to 1 - eps/2).
    Predicted r = sqrt(k eps Psi0 / ((2 pi/3) rho_c)) for Psi = Psi0 (1 - k eps)."""
    from progenax.profiles import EFFProfile

    pot = SharedPoissonSolution(
        [PlummerProfile(r_h=2.0), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
        [0.6, 0.4],
        30.0,
    )
    eps = np.finfo(np.float64).eps
    k = np.array([0.0, 0.0, 4.0, 1e3, 1e6])
    r = np.asarray(pot.radius_of_potential(pot.Psi0 * (1.0 - k * eps)))
    assert np.all(np.isfinite(r))
    np.testing.assert_array_equal(r[:2], 0.0)
    slope = -float(pot.x_derivatives(jnp.asarray(0.0))[0])  # (2 pi/3) rho_c
    predicted = np.sqrt(k[2:] * eps * float(pot.Psi0) / slope)
    # Psi0 (1 - k eps) itself is rounded to eps/2 relative: up to 1/(2k) relative
    # in k eps (half that in r).
    # The O(r^4) term adds a relative (r / r_s)^2 (r_s = 0.8), the root a few ulp.
    budget = 1.0 / (2.0 * k[2:]) + (predicted / 0.8) ** 2 + 8.0 * eps
    assert np.all(np.abs(r[2:] / predicted - 1.0) <= budget)


def test_solution_is_independent_of_the_length_unit():
    """The solve runs in u = r / r_s: a cluster in cm is the cluster in pc to roundoff
    (the r-parametrised solve took 70 steps against 55 and differed by 8e-9 in Psi)."""
    from jaxstro.units import CGS, STELLAR

    from progenax.profiles import EFFProfile

    L = float(STELLAR.convert_length(1.0, to=CGS))
    s1 = SharedPoissonSolution([EFFProfile(a=1.0, gamma=3.0, r_t=10.0)], [1.0], 10.0)
    s2 = SharedPoissonSolution(
        [EFFProfile(a=L, gamma=3.0, r_t=10.0 * L)], [1.0], 10.0 * L
    )
    assert int(s1.solution.stats["num_steps"]) == int(s2.solution.stats["num_steps"])
    r = jnp.array([0.3, 0.9, 1.7, 3.0, 6.0])
    np.testing.assert_allclose(
        np.asarray(s2.potential(r * L)) * L, np.asarray(s1.potential(r)), rtol=1e-12
    )
