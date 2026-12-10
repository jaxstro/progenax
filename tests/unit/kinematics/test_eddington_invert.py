"""Eddington inversion in x = r^2 against the exact truncated-Plummer DF, and the
angle-variable speed draw against its own closed-form moments."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import beta

from progenax.kinematics.eddington import (
    _sample_speed_from_f_table_uniform,
    eddington_invert,
    sample_speed_from_f_table,
    speed_moments,
)


def _plummer_inputs(rt, n=6000):
    """Analytic Plummer (a = 1, rho_0 = 1, G = 1) in x = r^2, truncated zero point.

    Psi = M_inf [(1+x)^{-1/2} - (1+r_t^2)^{-1/2}], so dPsi/dx and d^2Psi/dx^2 are
    closed form; nothing is differentiated numerically.
    """
    r = 1e-5 + (rt - 1e-5) * jnp.linspace(0.0, 1.0, n) ** 2
    x = r**2
    base = 1.0 + x
    rho, rho_x, rho_xx = base**-2.5, -2.5 * base**-3.5, 8.75 * base**-4.5
    M_inf = 4.0 * jnp.pi / 3.0
    Psi = M_inf / jnp.sqrt(base) - M_inf / jnp.sqrt(1.0 + rt**2)
    Psi_x = -0.5 * M_inf * base**-1.5
    Psi_xx = 0.75 * M_inf * base**-2.5
    return r, rho, rho_x, rho_xx, Psi, Psi_x, Psi_xx


def _exact_F(E, rt):
    """sqrt(E) f(E) of the truncated Plummer: rho = k (Psi + c)^5 for r < r_t."""
    M_inf = 4.0 * np.pi / 3.0
    k, c = M_inf**-5, M_inf / np.sqrt(1.0 + rt**2)
    coef = [c**3, 3 * c**2, 3 * c, 1.0]  # (Psi + c)^3
    integral = sum(q * E ** (j + 0.5) * beta(j + 1, 0.5) for j, q in enumerate(coef))
    return (20 * k * integral * np.sqrt(E) + 5 * k * c**4) / (np.sqrt(8.0) * np.pi**2)


@pytest.mark.parametrize("rt", [10.0, 100.0])
def test_truncated_plummer_exact_dF(rt):
    """Interior energies to 1e-5 relative (measured 1e-7 to 4e-6), all energies
    including E = 0 and E = Psi0 to 3e-4 (measured <= 1.9e-4, second order in the
    radial grid)."""
    E, F = eddington_invert(*_plummer_inputs(rt))
    E, F = np.asarray(E), np.asarray(F)
    rel = np.abs(F / _exact_F(E, rt) - 1.0)
    Psi0 = E[-1]
    interior = (E >= 0.1 * Psi0) & (E <= 0.9 * Psi0)
    assert rel[interior].max() < 1e-5
    assert rel.max() < 3e-4


def test_eff_gamma5_table_is_the_truncated_plummer():
    """The standalone EFF table (gamma = 5 is Plummer) reproduces the exact DF and
    reports a non-negative realizability margin."""
    from progenax.kinematics.eff_df import _eff_eddington_table

    _, _, E, F, _, margin = _eff_eddington_table(1.0, 5.0, 10.0)
    E, F = np.asarray(E), np.asarray(F)
    rel = np.abs(F / _exact_F(E, 10.0) - 1.0)
    assert rel[(E >= 0.1 * E[-1]) & (E <= 0.9 * E[-1])].max() < 1e-5
    assert rel.max() < 1e-4
    assert float(margin) >= 0.0


def test_om_reduces_to_iso_at_infinite_ra():
    """r_a = inf augmentation weight is exactly 1 -> identical tables."""
    args = _plummer_inputs(30.0, 2000)
    _, f1 = eddington_invert(*args, r_a=None)
    _, f2 = eddington_invert(*args, r_a=jnp.inf)
    np.testing.assert_array_equal(np.asarray(f1), np.asarray(f2))


def _table(lam=1.0, n=400):
    E = jnp.linspace(0.0, lam, n)
    return E, (E / lam) ** 4  # sqrt(E) f with f ~ E^{3.5}


@pytest.mark.parametrize("lam", [1e-8, 1e-4, 1e8])
def test_speeds_scale_exactly_with_sqrt_energy(lam):
    """E' = lam E, Psi' = lam Psi  =>  s' = sqrt(lam) s: no absolute thresholds."""
    keys = jax.random.split(jax.random.PRNGKey(0), 64)
    E1, F1 = _table(1.0)
    El, Fl = _table(lam)
    Psi1 = jnp.linspace(0.05, 0.95, 64)
    s1 = jax.vmap(lambda k, p: sample_speed_from_f_table(k, p, E1, F1))(keys, Psi1)
    sl = jax.vmap(lambda k, p: sample_speed_from_f_table(k, p, El, Fl))(
        keys, lam * Psi1
    )
    assert bool(jnp.all(s1 > 0.0))
    np.testing.assert_allclose(
        np.asarray(sl), np.asarray(jnp.sqrt(lam) * s1), rtol=1e-10
    )


@pytest.mark.parametrize("psi", [0.02, 0.5, 1.0])
def test_moments_are_those_of_the_draw(psi):
    """<w^2> from the closed-form oracle equals int_0^1 w(u)^2 du of the sampler's
    exact inverse CDF. The midpoint rule on 2e5 nodes limits the check to ~1e-7:
    w(u) ~ u^{1/3} at u -> 0."""
    E, F = _table()
    u = (jnp.arange(200_000) + 0.5) / 200_000
    w = jax.vmap(lambda uu: _sample_speed_from_f_table_uniform(uu, psi, E, F))(u)
    m0, m2 = speed_moments(psi, E, F)
    assert float(jnp.mean(w**2)) == pytest.approx(float(m2 / m0), rel=1e-6)


def test_zero_potential_gives_zero_speed_with_finite_gradient():
    E, F = _table()
    g = jax.grad(lambda p: _sample_speed_from_f_table_uniform(0.3, p, E, F))(0.0)
    assert float(_sample_speed_from_f_table_uniform(0.3, 0.0, E, F)) == 0.0
    assert bool(jnp.isfinite(g))


def test_negative_table_gives_nan_not_a_repaired_draw():
    E, F = _table()
    F = F.at[150:250].set(-1e-3)  # a negative band wider than the angle grid
    assert bool(jnp.isnan(_sample_speed_from_f_table_uniform(0.3, 0.9, E, F)))
