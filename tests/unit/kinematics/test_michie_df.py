"""MichieVelocityDF: the 2-D (v_r, v_t) sampler for the Michie-King anisotropic model.

Headline checks: beta(r) ~ 0 at the centre and increases outward (radial anisotropy);
large r_a -> isotropic; JIT; the speed and angle laws by independent PIT.

Virial-equilibrium (unscaled Q ~ 0.5) physics is covered more thoroughly in the
validation tier: tests/validation/test_michie_physics.py
(TestMichieEquilibrium::test_virial_ratio_half_unscaled, with a companion
all-particles-bound check). The redundant unit duplicate (test_virial_equilibrium)
was removed in the 2026-06 pre-release cross-tier test consolidation.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.units import STELLAR

from progenax.profiles.michie import MichieProfile

G = STELLAR.G


def _shell(r, N, seed):
    dirs = jax.random.normal(jax.random.PRNGKey(seed), (N, 3))
    dirs = dirs / jnp.linalg.norm(dirs, axis=1, keepdims=True)
    return r * dirs


def _beta(v, pos):
    r_hat = pos / jnp.linalg.norm(pos, axis=1, keepdims=True)
    v_r = jnp.sum(v * r_hat, axis=1)
    v_t2 = jnp.sum(v**2, axis=1) - v_r**2
    return 1.0 - jnp.mean(v_t2) / (2.0 * jnp.mean(v_r**2))


class TestMichieVelocityDF:
    def test_beta_isotropic_center_radial_outward(self):
        from progenax.kinematics.michie_df import MichieVelocityDF

        df = MichieVelocityDF(W0=7.0, r_c=1.0, r_a=8.0)
        N = 40000
        betas = []
        for r, seed in [(1.0, 0), (8.0, 1), (25.0, 2)]:
            pos = _shell(r, N, seed)
            v = df.sample_velocities(
                pos, jnp.ones(N), jax.random.PRNGKey(seed + 10), G=G
            )
            betas.append(float(_beta(v, pos)))
        assert abs(betas[0]) < 0.06, f"beta(center)={betas[0]:.3f} should be ~0"
        assert betas[0] < betas[1] < betas[2], f"beta must increase outward: {betas}"
        assert betas[2] > 0.3, f"outer beta={betas[2]:.3f} should be clearly radial"

    def test_large_r_a_isotropic(self):
        from progenax.kinematics.michie_df import MichieVelocityDF

        df = MichieVelocityDF(W0=7.0, r_c=1.0, r_a=1e4)
        N = 40000
        pos = _shell(10.0, N, seed=3)
        v = df.sample_velocities(pos, jnp.ones(N), jax.random.PRNGKey(13), G=G)
        assert abs(float(_beta(v, pos))) < 0.05, "large r_a must be ~isotropic"

    def test_jit_compatible(self):
        from progenax.kinematics.michie_df import MichieVelocityDF

        df = MichieVelocityDF(W0=7.0, r_c=1.0, r_a=8.0)
        N = 128
        pos = _shell(5.0, N, seed=4)
        v = jax.jit(lambda p, m, k: df.sample_velocities(p, m, k, G=G))(
            pos, jnp.ones(N), jax.random.PRNGKey(5)
        )
        assert v.shape == (128, 3) and jnp.all(jnp.isfinite(v))

    # AD-vs-FD for MichieVelocityDF.sample_velocities(W0) is owned by the grad-audit
    # registry (tests/validation/grad_audit/registry.py :: MichieVelocityDF.sample_velocities);
    # see docs/website/50-validation/differentiability-audit.md. The former
    # test_grad_wrt_W0_matches_fd was removed here (audit T6 consolidation; registry is SoT).


class TestMichieVelocityLaw:
    """Drawn speeds and angles, transformed by independently integrated CDFs of the
    Michie speed marginal and the angular conditional, are uniform."""

    def test_probability_integral_transforms_are_uniform(self):
        from scipy.stats import kstest

        from progenax.kinematics.michie_df import MichieVelocityDF
        from tests.unit.kinematics._lowered_pit import velocity_pits

        n = 4000
        df = MichieVelocityDF(W0=7.0, r_c=1.0, r_a=8.0)
        prof = MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=8.0)
        masses = jnp.ones(n)
        pos = prof.sample_positions(masses, jax.random.PRNGKey(0))
        vel = df.sample_velocities(pos, masses, jax.random.PRNGKey(1), G=G)
        s = float(jnp.sqrt(G * n / (9.0 * df.r_c * df.mu)))
        W = np.asarray(df.potential(jnp.linalg.norm(pos, axis=1) / df.r_c))
        sp, an = velocity_pits(pos, vel, W, s, float(df.r_a), None)
        # one-sample KS at n = 4000: the 99.9% critical D is 0.0309
        assert kstest(sp, "uniform").statistic < 0.0309
        assert kstest(an, "uniform").statistic < 0.0309


class TestMichieSamplerDeterminism:
    def test_same_key_same_velocities(self):
        from progenax.kinematics.michie_df import MichieVelocityDF

        df = MichieVelocityDF(W0=7.0, r_c=1.0, r_a=8.0)
        pos = _shell(5.0, 500, seed=0)
        m = jnp.ones(500)
        v1 = df.sample_velocities(pos, m, jax.random.PRNGKey(1), G=G)
        v2 = df.sample_velocities(pos, m, jax.random.PRNGKey(1), G=G)
        np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
