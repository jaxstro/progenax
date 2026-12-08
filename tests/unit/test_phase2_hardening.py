"""Focused regression tests for Phase 2 core hardening fixes."""

import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
from jaxstro.units import STELLAR

import progenax  # noqa: F401
from progenax import (
    ICResult,
    KingProfile,
    LIMEPYProfile,
    LIMEPYVelocityDF,
    MichieProfile,
    MichieVelocityDF,
    MultiComponentCluster,
    PlummerProfile,
    PlummerVelocityDF,
    build_cluster,
    build_spatial_ic,
    matched_velocity_df,
)
from progenax.diagnostics import (
    lambda_msr_approx,
    q_approx,
    q_approx_fast,
    radial_concentration_approx,
    sigma_m_approx,
)
from progenax.dynamics.virial import compute_kinetic_energy, compute_potential_energy
from progenax.imf.base import IMFProtocol as BaseIMFProtocol
from progenax.imf.differentiable_binary import DifferentiableBinaryModel
from progenax.imf.power_law import PowerLawIMF
from progenax.kinematics.king_df import KingVelocityDF
from progenax.profiles.limepy_multimass import (
    AlphaSolveDiagnostics,
    _bin_imf,
    find_alpha_for_masses,
)
from progenax.protocols import IMFProtocol

PC_TO_CM = 3.085677581491367e18
MSUN_TO_G = 1.988409870698051e33


def test_q_approx_and_fast_are_cgs_invariant_and_smooth():
    """Catches unnormalized 1e10/1e-12/1e-10 distance thresholds breaking CGS scaling."""
    pos_pc = PlummerProfile(r_h=1.0).sample_positions(
        jnp.ones(64), jax.random.PRNGKey(0)
    )
    pos_cgs = pos_pc * PC_TO_CM

    q_pc = q_approx(pos_pc)
    q_cgs = q_approx(pos_cgs)
    assert jnp.allclose(q_pc, q_cgs, rtol=1e-12, atol=0.0)
    assert jnp.all(jnp.isfinite(jax.grad(q_approx)(pos_cgs)))

    qf_pc = q_approx_fast(pos_pc, nbins_per_dim=16)
    qf_cgs = q_approx_fast(pos_cgs, nbins_per_dim=16)
    assert jnp.allclose(qf_pc, qf_cgs, rtol=1e-12, atol=0.0)


def test_segregation_approx_observables_are_cgs_invariant():
    """Catches unit-dependent pairwise floors and 1e10 self-masking in Sigma-m/Lambda/C."""
    pos_pc = PlummerProfile(r_h=1.0).sample_positions(
        jnp.ones(64), jax.random.PRNGKey(1)
    )
    masses_msun = jax.random.uniform(
        jax.random.PRNGKey(2), (64,), minval=0.3, maxval=8.0
    )
    pos_cgs = pos_pc * PC_TO_CM
    masses_g = masses_msun * MSUN_TO_G

    s_pc = sigma_m_approx(pos_pc, masses_msun, m_cut=2.0, tau=0.5, k=6)
    s_cgs = sigma_m_approx(pos_cgs, masses_g, m_cut=2.0 * MSUN_TO_G, tau=0.5 * MSUN_TO_G, k=6)
    assert jnp.allclose(s_pc, s_cgs, rtol=1e-12, atol=0.0)
    assert jnp.all(
        jnp.isfinite(
            jax.grad(lambda p: sigma_m_approx(p, masses_g, m_cut=2.0 * MSUN_TO_G, tau=0.5 * MSUN_TO_G))(
                pos_cgs
            )
        )
    )

    c_pc = radial_concentration_approx(pos_pc, masses_msun, m_cut=2.0, tau=0.5)
    c_cgs = radial_concentration_approx(
        pos_cgs, masses_g, m_cut=2.0 * MSUN_TO_G, tau=0.5 * MSUN_TO_G
    )
    assert jnp.allclose(c_pc, c_cgs, rtol=1e-12, atol=0.0)

    l_pc = lambda_msr_approx(pos_pc, masses_msun, m_cut=2.0, tau=0.5, beta=0.1)
    l_cgs = lambda_msr_approx(
        pos_cgs, masses_g, m_cut=2.0 * MSUN_TO_G, tau=0.5 * MSUN_TO_G, beta=0.1
    )
    assert jnp.allclose(l_pc, l_cgs, rtol=1e-12, atol=0.0)


def test_component_virial_ratios_scale_invariant_for_compact_clusters():
    """Catches native-length radial grid and missing r_c normalization in component_virial_ratios."""
    imf = PowerLawIMF([2.35], [], m_min=0.5, m_max=10.0)
    kwargs = dict(imf=imf, n_comp=4, W0=5.0, g=1.0, delta=0.4, m_range=(0.5, 10.0))
    q_unit = MultiComponentCluster.from_imf(r_c=1.0, **kwargs).component_virial_ratios()
    q_compact = MultiComponentCluster.from_imf(r_c=1e-4, **kwargs).component_virial_ratios()
    assert jnp.allclose(q_compact, q_unit, rtol=1e-12, atol=0.0)
    assert jnp.all(jnp.abs(q_compact - 0.5) < 5e-3)


def test_differentiable_binary_exact_powerlaw_and_smooth_through_minus_one():
    """Catches zero high-mass gamma_slope gradients and point-mass pileup at q=0.01."""
    model = DifferentiableBinaryModel.moe2017()
    u_bin = jax.random.uniform(jax.random.PRNGKey(3), (256,))
    u_q = jnp.linspace(0.01, 0.99, 256)
    m1 = jnp.full((256,), 50.0)  # Moe+17 gamma(50) ~ -1.087 < -1

    m2, _ = model.sample_systems(m1, u_bin, u_q)
    q = m2 / m1
    assert float(jnp.min(q)) > model.q_min
    assert float(jnp.mean(q <= model.q_min * (1.0 + 1e-9))) == 0.0

    # Independent analytic CDF check for normalized q^gamma on [q_min, 1]:
    gamma = model.gamma_intercept + model.gamma_slope * jnp.log10(50.0)
    e = gamma + 1.0
    analytic_cdf = (q**e - model.q_min**e) / (1.0 - model.q_min**e)
    assert jnp.allclose(analytic_cdf, u_q, rtol=1e-12, atol=1e-12)

    def loss(slope):
        m = DifferentiableBinaryModel(
            binary_fraction=model.binary_fraction,
            gamma_intercept=model.gamma_intercept,
            gamma_slope=slope,
            temperature=model.temperature,
            q_min=model.q_min,
        )
        m2_out, _ = m.sample_systems(m1, u_bin, u_q)
        return jnp.mean(m2_out)

    ad = float(jax.grad(loss)(jnp.asarray(model.gamma_slope)))
    h = 1e-6
    fd = float((loss(model.gamma_slope + h) - loss(model.gamma_slope - h)) / (2.0 * h))
    assert jnp.isfinite(ad) and abs(ad) > 1e-2
    assert abs(ad - fd) / abs(fd) < 1e-5

    # Smoothness exactly through gamma = -1 (e = 0)
    gamma_crit_slope = (-1.0 - model.gamma_intercept) / jnp.log10(50.0)
    ad_crit = jax.grad(loss)(gamma_crit_slope)
    assert jnp.isfinite(ad_crit) and abs(float(ad_crit)) > 1e-2


def test_velocity_dfs_finite_position_gradients_at_origin():
    """Catches NaN position gradients from unguarded sqrt(r^2) and 1/r at r=0."""
    pos = jnp.array([[0.0, 0.0, 0.0], [0.2, -0.3, 0.1], [0.5, 0.4, -0.2]])
    masses = jnp.ones(3)
    key = jax.random.PRNGKey(7)
    G = STELLAR.G

    limepy_aniso = LIMEPYVelocityDF(W0=5.0, g=1.0, r_c=1.0, r_a=5.0, n_ode_points=400)
    michie = MichieVelocityDF(W0=5.0, r_c=1.0, r_a=5.0, xi_max=200.0, n_ode_points=400)
    king = KingVelocityDF(W0=5.0, r_c=1.0, xi_max=100.0, n_ode_points=400)

    for df in (limepy_aniso, michie, king):
        g = jax.grad(lambda p: jnp.sum(df.sample_velocities(p, masses, key, G)))(pos)
        assert jnp.all(jnp.isfinite(g)), f"nonfinite grad at r=0 for {type(df).__name__}: {g}"


def test_builders_default_unscaled_and_preserve_custom_profile_grid():
    """Catches silent Q=0.5 virial rescaling and matched_velocity_df grid loss."""
    key = jax.random.PRNGKey(11)
    masses = jnp.ones(128)
    prof = PlummerProfile(r_h=1.0)
    df = PlummerVelocityDF(r_h=1.0)
    G = STELLAR.G

    ic_default = build_spatial_ic(prof, masses, df, key, G=G)
    q_def = compute_kinetic_energy(ic_default.velocities, ic_default.masses) / jnp.abs(
        compute_potential_energy(ic_default.positions, ic_default.masses, G)
    )
    assert abs(float(q_def) - 0.5) > 1e-4

    ic_rescaled = build_spatial_ic(prof, masses, df, key, G=G, Q=0.5)
    q_res = compute_kinetic_energy(ic_rescaled.velocities, ic_rescaled.masses) / jnp.abs(
        compute_potential_energy(ic_rescaled.positions, ic_rescaled.masses, G)
    )
    assert abs(float(q_res) - 0.5) < 1e-12

    ic_cluster_def = build_cluster(prof, n=128, key=key)
    assert jnp.array_equal(ic_cluster_def.velocities, ic_default.velocities)

    ic_ids = build_spatial_ic(prof, masses, df, key, G=G, id_offset=1)
    assert ic_ids.ids is not None and jnp.issubdtype(ic_ids.ids.dtype, jnp.integer)
    assert "Int[" in str(ICResult.__annotations__["ids"])

    # Custom grid lengths survive matched_velocity_df without re-solving
    k_prof = KingProfile.from_W0_rc(W0=5.0, r_c=1.0, xi_max=80.0, n_ode_points=321)
    k_df = matched_velocity_df(k_prof)
    assert isinstance(k_df, KingVelocityDF)
    assert k_df.xi_grid.shape == (321,)
    assert jnp.array_equal(k_df.xi_grid, k_prof.xi_grid)

    m_prof = MichieProfile.from_W0_rc(W0=5.0, r_c=1.0, r_a=5.0, xi_max=200.0, n_ode_points=333)
    m_df = matched_velocity_df(m_prof)
    assert isinstance(m_df, MichieVelocityDF)
    assert m_df.xi_grid.shape == (333,)

    l_prof = LIMEPYProfile.from_W0_rc(W0=5.0, g=1.0, r_c=1.0, r_a=5.0, xi_max=200.0, n_ode_points=345)
    l_df = matched_velocity_df(l_prof)
    assert isinstance(l_df, LIMEPYVelocityDF)
    assert l_df.xi_grid.shape == (345,)

    # Differentiability wrt r_c through matched_velocity_df stays FD-consistent
    pos = jnp.array([[0.2, 0.1, -0.1], [0.5, -0.3, 0.2]])
    m2 = jnp.ones(2)

    def v_sum(r_c):
        p = KingProfile.from_W0_rc(W0=5.0, r_c=r_c, xi_max=80.0, n_ode_points=321)
        d = matched_velocity_df(p)
        return jnp.sum(d.sample_velocities(pos, m2, key, G))

    ad_rc = float(jax.grad(v_sum)(1.0))
    fd_rc = float((v_sum(1.0 + 1e-6) - v_sum(1.0 - 1e-6)) / 2e-6)
    assert abs(ad_rc - fd_rc) / abs(fd_rc) < 1e-5


def test_stellar_zams_lazy_float64_after_import_before_x64():
    """Catches Tout+96 tables frozen in float32 if imported before x64 is enabled."""
    code = """
import progenax.stellar as stellar
import jax
jax.config.update("jax_enable_x64", True)
lum = stellar.zams_luminosity(2.5)
rad = stellar.zams_radius(2.5)
assert str(lum.dtype) == "float64", lum.dtype
assert str(rad.dtype) == "float64", rad.dtype
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_find_alpha_for_masses_diagnostics():
    """Catches silent non-convergence hiding inside find_alpha_for_masses."""
    imf = PowerLawIMF([2.35], [], m_min=0.5, m_max=10.0)
    m_j, M_j = _bin_imf(imf, n_comp=3, m_range=(0.5, 10.0))

    alpha, diag = find_alpha_for_masses(m_j, M_j, 5.0, 1.0, 0.4, return_diagnostics=True)
    assert isinstance(diag, AlphaSolveDiagnostics)
    assert bool(diag.converged) is True
    assert 1 <= int(diag.n_iter) <= 30
    assert float(diag.residual) <= 1e-6

    _, diag_unconv = find_alpha_for_masses(
        m_j, M_j, 5.0, 1.0, 0.4, n_iter=1, tol=1e-15, return_diagnostics=True
    )
    assert bool(diag_unconv.converged) is False
    assert int(diag_unconv.n_iter) == 1

    # AD remains FD-consistent when diagnostics are returned
    def sum_alpha(W0):
        a, _ = find_alpha_for_masses(m_j, M_j, W0, 1.0, 0.4, return_diagnostics=True)
        return jnp.sum(a**2)

    ad = float(jax.grad(sum_alpha)(5.0))
    fd = float((sum_alpha(5.0 + 1e-5) - sum_alpha(5.0 - 1e-5)) / 2e-5)
    assert abs(ad - fd) / abs(fd) < 1e-5


def test_imf_protocol_single_owner_and_plummer_tail_clamp():
    """Catches duplicated IMFProtocol definitions and float32-era 1e-7 Plummer clamp."""
    assert IMFProtocol is BaseIMFProtocol
    prof = PlummerProfile(r_h=1.0)
    r_high = prof._sample_radii(jnp.array([1.0 - 1e-10, 1.0 - 1e-7]))
    assert float(r_high[0]) > float(r_high[1]) * 10.0
