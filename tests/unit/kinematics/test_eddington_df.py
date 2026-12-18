"""The Eddington DF in the shared potential against exact DFs, the densities it must
reproduce, and its exact speed draw against its own moments.

G = 1 and total mass 1 throughout (the shared solution's units).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta, binom

from progenax.kinematics.eddington_df import DF_RTOL, EddingtonDF
from progenax.profiles import EFFProfile, KingProfile, PlummerProfile
from progenax.profiles.shared_poisson import SharedPoissonSolution

_A_PLUMMER = 1.0 / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # r_h giving scale radius 1


def _plummer_exact_F(E, rt):
    """sqrt(E) f(E) of the Plummer sphere (scale radius 1) truncated at r_t, total
    truncated mass 1: rho = (Psi/A + c)^5 / M_t with c = (1 + r_t^2)^{-1/2},
    A = (4 pi/3)/M_t, so the Eddington integral is a finite beta-function sum."""
    E = np.asarray(E, dtype=float)
    Mt = 4.0 * np.pi / 3.0 * rt**3 / (1.0 + rt**2) ** 1.5
    c = 1.0 / np.sqrt(1.0 + rt**2)
    A = (4.0 * np.pi / 3.0) / Mt
    integral = sum(
        binom(3, j) * c ** (3 - j) * A**-j * E ** (j + 0.5) * beta(j + 1, 0.5)
        for j in range(4)
    )
    second = 20.0 / (A**2 * Mt) * integral
    edge = 5.0 * c**4 / (A * Mt)
    return (np.sqrt(E) * second + edge) / (np.sqrt(8.0) * np.pi**2)


@pytest.fixture(scope="module")
def plummer10():
    pot = SharedPoissonSolution([PlummerProfile(r_h=_A_PLUMMER)], [1.0], 10.0)
    return pot, EddingtonDF(pot, 0)


@pytest.fixture(scope="module")
def mixture():
    """A Plummer halo to r_t = 30 and an EFF (Plummer-slope) core truncated at 9:
    the core's edge lies inside the cluster, so its DF has an interior edge energy
    and the halo's DF a square-root branch point there."""
    profs = [PlummerProfile(r_h=2.0), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)]
    pot = SharedPoissonSolution(profs, [0.6, 0.4], 30.0)
    return pot, [EddingtonDF(pot, 0), EddingtonDF(pot, 1)], [30.0, 9.0]


@pytest.mark.parametrize("rt", [10.0, 100.0])
def test_truncated_plummer_matches_exact_df(rt):
    """Every energy, E = 0 and E = Psi0 included, to DF_RTOL (measured 1.3e-10 at
    r_t = 10); the build certifies its own error below DF_RTOL."""
    pot = SharedPoissonSolution([PlummerProfile(r_h=_A_PLUMMER)], [1.0], rt)
    df = EddingtonDF(pot, 0)
    E = np.linspace(0.0, float(pot.Psi0), 41)
    rel = np.abs(np.asarray(df.F(jnp.asarray(E))) / _plummer_exact_F(E, rt) - 1.0)
    assert rel.max() < DF_RTOL
    assert float(df.quad_error) < DF_RTOL and float(df.cheb_error) < DF_RTOL
    assert float(df.margin) >= 0.0


def test_plummer_df_reproduces_the_density_above_its_edge_value(plummer10):
    """4 pi int w^2 f dw = rho - rho(r_t): the DF of a truncated density carries it
    less its edge value (measured 3e-10)."""
    pot, df = plummer10
    r = jnp.array([0.05, 0.5, 1.0, 3.0, 8.0])
    m0, _ = df.speed_moments(pot.potential(r))
    rho = np.asarray(pot.component_density(r)[:, 0])
    rho_t = float(pot.component_density(jnp.asarray(10.0))[0])
    np.testing.assert_allclose(4.0 * np.pi * np.asarray(m0), rho - rho_t, rtol=1e-8)


def test_speed_moments_to_fourth_order_match_the_exact_df(plummer10):
    """int w^{p+1} f dE for p = 1, 3, 5 (int w^2, w^4, w^6 f dw) against adaptive
    quadrature of the exact truncated-Plummer F, the E^{-1/2} and (Psi - E)^{p/2}
    end behaviour carried by the quadrature weight, from the centre to 0.8 r_t
    (measured 1.2e-10, 1.2e-10, 1.1e-10: the DF's own error). The default call is
    unchanged (two moments)."""
    pot, df = plummer10
    Psi = np.asarray(pot.potential(jnp.array([0.05, 0.5, 1.0, 3.0, 8.0])))
    got = np.stack([np.asarray(m) for m in df.speed_moments(jnp.asarray(Psi), fourth=True)])
    exact = np.array(
        [
            [
                quad(
                    lambda E, p=p: 2.0 ** (p / 2.0) * float(_plummer_exact_F(E, 10.0)),
                    0.0,
                    P,
                    weight="alg",
                    wvar=(-0.5, p / 2.0),
                    epsabs=0.0,
                    epsrel=1e-13,
                    limit=200,
                )[0]
                for P in Psi
            ]
            for p in (1.0, 3.0, 5.0)
        ]
    )
    np.testing.assert_allclose(got, exact, rtol=1e-9)
    assert len(df.speed_moments(jnp.asarray(Psi))) == 2


@pytest.mark.parametrize("W0", [3.0, 12.0])
def test_king_df_is_the_lowered_isothermal(W0):
    """King's f ∝ exp(E/s^2) - 1 (shape exact; amplitude free) and its density to
    1e-8 at every radius out to 0.9 r_t (measured 4e-10 to 9e-10). W0 = 12 needs
    the geometric grading: ungraded, the low-energy panel errs by 1e-4."""
    k = KingProfile.from_W0_rc(W0, 1.0)
    pot = SharedPoissonSolution([k], [1.0], k.r_t)
    df = EddingtonDF(pot, 0)
    s2 = float(pot.Psi0) / W0
    E = jnp.linspace(0.0, float(pot.Psi0), 400)[1:]
    shape = np.asarray(df.F(E)) / (np.sqrt(E) * np.expm1(E / s2))
    np.testing.assert_allclose(shape, np.median(shape), rtol=1e-7)
    r = jnp.array([0.05, 0.5, 1.0, 3.0, 0.9 * float(k.r_t)])
    m0, _ = df.speed_moments(pot.potential(r))
    rho = np.asarray(pot.component_density(r)[:, 0])
    np.testing.assert_allclose(4.0 * np.pi * np.asarray(m0), rho, rtol=1e-8)


def test_mixture_dfs_reproduce_each_component_density(mixture):
    """Both components, the core's interior edge included: rho_DF = rho - rho(edge)
    (measured 2.5e-9 halo, 1.3e-8 core near its edge)."""
    pot, dfs, edges = mixture
    for j, (df, e) in enumerate(zip(dfs, edges)):
        r = jnp.array([0.1, 1.0, 3.0, 0.7 * e, 0.97 * e])
        m0, _ = df.speed_moments(pot.potential(r))
        rho = np.asarray(pot.component_density(r)[:, j])
        rho_e = float(pot.component_density(jnp.asarray(e))[j])
        np.testing.assert_allclose(
            4.0 * np.pi * np.asarray(m0), rho - rho_e, rtol=5e-8
        )
        assert float(df.margin) >= 0.0


def test_core_df_vanishes_below_its_edge_energy(mixture):
    pot, dfs, _ = mixture
    core = dfs[1]
    P = jnp.array([0.5, 0.99]) * core.Psi_e
    m0, m2 = core.speed_moments(P)
    assert np.all(np.asarray(m0) == 0.0) and np.all(np.asarray(m2) == 0.0)
    assert np.all(np.asarray(core.sample_speed(jnp.array([0.3, 0.7]), P)) == 0.0)
    assert np.all(np.asarray(core.F(P)) == 0.0)


def test_infinite_anisotropy_radius_is_the_isotropic_df(plummer10):
    pot, df = plummer10
    om = EddingtonDF(pot, 0, r_a=jnp.inf)
    np.testing.assert_array_equal(np.asarray(om.coeffs), np.asarray(df.coeffs))


@pytest.mark.parametrize("radius", [0.5, 2.0, 8.5])
def test_speed_draw_inverts_the_df_speed_distribution(mixture, radius):
    """At radii in the core, near the core edge, and in the halo outside it, the
    DF's own speed CDF (adaptive quadrature of w^2 f(Psi - w^2/2), split at the
    panel energies) at each drawn speed returns its uniform input: measured
    1e-11 or better. Outside the core there are no bound core speeds."""
    pot, dfs, _ = mixture
    Psi = float(pot.potential(jnp.asarray(radius)))
    u = jnp.linspace(0.02, 0.98, 9)
    for df in dfs:
        w = np.asarray(jax.jit(lambda uu, d=df: d.sample_speed(uu, Psi))(u))
        assert np.all(np.isfinite(w)) and np.all(np.diff(w) > 0.0)
        if Psi <= float(df.Psi_e):
            continue
        F = jax.jit(lambda E, d=df: d.F(E))
        cuts = np.asarray(df.cuts)

        def cdf(s, F=F, cuts=cuts):
            lo = Psi - s * s / 2.0
            pts = [c for c in cuts if lo < c < Psi] or None
            return quad(
                lambda E: np.sqrt(2.0 * (Psi - E)) * float(F(E)) / np.sqrt(E),
                lo,
                Psi,
                points=pts,
                epsabs=0.0,
                epsrel=1e-13,
                limit=500,
            )[0]

        m0 = float(df.speed_moments(Psi)[0])
        got = np.array([cdf(s) for s in w]) / m0
        np.testing.assert_allclose(got, np.asarray(u), rtol=0.0, atol=1e-10)


def test_speed_draw_derivative_matches_finite_difference():
    """d w / d(halo scale) at fixed u and r through the potential, the DF and the
    root (implicit-function rule): AD equals the central difference (measured
    -0.0895250769 vs -0.0895250772)."""

    def draw(scale):
        profs = [
            PlummerProfile(r_h=2.0 * scale),
            EFFProfile(a=0.8, gamma=5.0, r_t=9.0),
        ]
        pot = SharedPoissonSolution(profs, [0.6, 0.4], 30.0)
        df = EddingtonDF(pot, 1)
        return df.sample_speed(jnp.asarray(0.37), pot.potential(jnp.asarray(2.0)))

    ad = float(jax.grad(draw)(1.0))
    h = 1e-5
    fd = (float(draw(1.0 + h)) - float(draw(1.0 - h))) / (2.0 * h)
    assert np.isfinite(ad)
    assert ad == pytest.approx(fd, rel=1e-6)


def test_eff_gamma5_df_is_the_truncated_plummer():
    """The standalone EFF DF (gamma = 5 is Plummer) reproduces the exact DF."""
    from progenax.kinematics.eff_df import _eff_eddington_df

    _, df = _eff_eddington_df(1.0, 5.0, 10.0)
    E = np.linspace(0.0, float(df.cuts[-1]), 21)
    rel = np.abs(np.asarray(df.F(jnp.asarray(E))) / _plummer_exact_F(E, 10.0) - 1.0)
    assert rel.max() < DF_RTOL
    assert float(df.margin) >= 0.0
