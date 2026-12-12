"""
Physics validation for rotation transforms + Osipkov-Merritt anisotropy.

Rotation (Lynden-Bell 1960): reversing v_phi of retrograde stars with probability lam
gives the equilibrium f = f_2 [1 + lam Sgn(L_z)], whose mean streaming is
<v_phi>(R) = lam <|v_phi|>(R) and whose second moments are those of f_2.
Anisotropy (Merritt 1985): the `anisotropy_radius` r_a realizes the Osipkov-Merritt
profile beta(r) = r^2/(r^2 + r_a^2) *exactly* via a velocity-direction stretch -- in
contrast to the self-consistent Michie-King DF, whose beta is suppressed below OM.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics import EFFVelocityDF, PlummerVelocityDF
from progenax.kinematics.rotation import apply_lynden_bell_rotation
from progenax.profiles import EFFProfile, PlummerProfile

G = 1.0
ZAXIS = jnp.array([0.0, 0.0, 1.0])


def _cyl(pos, vel):
    """Cylindrical R, v_phi, v_R about the z-axis."""
    x, y = pos[:, 0], pos[:, 1]
    R = jnp.sqrt(x**2 + y**2)
    v_phi = (x * vel[:, 1] - y * vel[:, 0]) / (R + 1e-30)
    v_R = (x * vel[:, 0] + y * vel[:, 1]) / (R + 1e-30)
    return np.asarray(R), np.asarray(v_phi), np.asarray(v_R)


def _isotropic_ic(n=40_000, seed=0):
    prof = PlummerProfile(r_h=1.0)
    df = PlummerVelocityDF(r_h=1.0)
    m = jnp.ones(n)
    kp, kv = jax.random.split(jax.random.PRNGKey(seed))
    pos = prof.sample_positions(m, kp)
    vel = df.sample_velocities(pos, m, kv, G=G)
    return m, pos, vel


class TestLyndenBellRotation:
    def test_streaming_is_lam_times_mean_abs_vphi_in_every_radial_bin(self):
        """<v_phi>(R) = lam <|v_phi|>(R), the first moment of f_2 [1 + lam Sgn(L_z)],
        in 8 cylindrical bins at N = 40000 (each within 4 standard errors)."""
        lam = 0.6
        m, pos, vel = _isotropic_ic()
        u = jax.random.uniform(jax.random.PRNGKey(4), (pos.shape[0],))
        rot = apply_lynden_bell_rotation(vel, pos, u, lam, ZAXIS)
        R, vphi0, _ = _cyl(pos, vel)
        _, vphi1, _ = _cyl(pos, rot)
        edges = np.quantile(R, np.linspace(0.0, 1.0, 9))
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (R >= lo) & (R < hi)
            pred = lam * np.mean(np.abs(vphi0[sel]))
            sem = np.std(vphi1[sel]) / np.sqrt(sel.sum())
            assert abs(np.mean(vphi1[sel]) - pred) < 4.0 * sem

    def test_om_second_moments_are_unchanged_star_by_star(self):
        """The reversal keeps v_r and v_theta^2 + v_phi^2 of every star, so the
        Osipkov-Merritt beta(r) and dispersions of f_2 hold exactly."""
        n = 20_000
        prof = PlummerProfile(r_h=1.0)
        df = PlummerVelocityDF(r_h=1.0, anisotropy_radius=1.0)
        m = jnp.ones(n)
        kp, kv = jax.random.split(jax.random.PRNGKey(2))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        u = jax.random.uniform(jax.random.PRNGKey(3), (n,))
        rot = apply_lynden_bell_rotation(vel, pos, u, 1.0, ZAXIS)
        rhat = pos / jnp.linalg.norm(pos, axis=1, keepdims=True)
        vr0, vr1 = jnp.sum(vel * rhat, axis=1), jnp.sum(rot * rhat, axis=1)
        np.testing.assert_allclose(vr1, vr0, rtol=1e-12, atol=1e-14)
        vt0 = jnp.sum(vel**2, axis=1) - vr0**2
        vt1 = jnp.sum(rot**2, axis=1) - vr1**2
        np.testing.assert_allclose(vt1, vt0, rtol=1e-11, atol=1e-13)


def _beta_binned(pos, vel, edges):
    radii = np.linalg.norm(np.asarray(pos), axis=1)
    r_hat = np.asarray(pos) / (radii[:, None] + 1e-30)
    v_r = np.sum(np.asarray(vel) * r_hat, axis=1)
    v_t = np.linalg.norm(np.asarray(vel) - v_r[:, None] * r_hat, axis=1)
    mids, beta = [], []
    for lo, hi in edges:
        m = (radii >= lo) & (radii < hi)
        if m.sum() < 200:
            continue
        mids.append(0.5 * (lo + hi))
        beta.append(1.0 - np.mean(v_t[m] ** 2) / (2.0 * np.mean(v_r[m] ** 2)))
    return np.array(mids), np.array(beta)


class TestOsipkovMerrittAnisotropy:
    def test_plummer_beta_matches_exact_om(self):
        """Plummer OM realizes beta(r) = r^2/(r^2+r_a^2) *exactly* (stretch split)."""
        r_a = 1.5
        prof = PlummerProfile(r_h=1.0)
        df = PlummerVelocityDF(r_h=1.0, anisotropy_radius=r_a)
        m = jnp.ones(60_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(1))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        mids, beta = _beta_binned(
            pos, vel, [(0.4, 0.8), (0.9, 1.3), (1.6, 2.2), (2.6, 3.6)]
        )
        target = mids**2 / (mids**2 + r_a**2)
        assert np.all(np.abs(beta - target) < 0.04), f"beta={beta} vs OM={target}"

    def test_eff_beta_matches_om(self):
        """EFF OM realizes the OM beta profile via the same stretch."""
        r_a = 1.5
        prof = EFFProfile(a=1.0, gamma=4.0, r_t=15.0)
        df = EFFVelocityDF(a=1.0, gamma=4.0, r_t=15.0, anisotropy_radius=r_a)
        m = jnp.ones(60_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(2))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        mids, beta = _beta_binned(
            pos, vel, [(0.4, 0.8), (0.9, 1.3), (1.6, 2.2), (2.6, 3.6)]
        )
        target = mids**2 / (mids**2 + r_a**2)
        assert np.all(np.abs(beta - target) < 0.05), f"beta={beta} vs OM={target}"

    def test_none_is_isotropic(self):
        """anisotropy_radius=None gives beta ~ 0 (isotropic)."""
        prof = PlummerProfile(r_h=1.0)
        df = PlummerVelocityDF(r_h=1.0, anisotropy_radius=None)
        m = jnp.ones(40_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(3))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        _, beta = _beta_binned(pos, vel, [(0.5, 1.0), (1.0, 1.8)])
        assert np.all(np.abs(beta) < 0.04), f"isotropic beta should be ~0: {beta}"


# AD-vs-FD for apply_solid_body_rotation(omega) and apply_differential_rotation(v_peak)
# is owned by the grad-audit registry (tests/validation/grad_audit/registry.py ::
# apply_solid_body_rotation, apply_differential_rotation); see
# docs/website/50-validation/differentiability-audit.md. The former
# TestRotationDifferentiability class was removed here (audit T6 consolidation; registry is SoT).
# All physics tests in this file (solid-body / differential rotation curves, OM anisotropy) stay.


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
