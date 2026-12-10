"""
Physics validation tests for the Michie-King anisotropic model.

The self-consistent Michie (1963) radial-anisotropy term on King's (1966) lowered
cutoff. Tests anchor the quantitative physics with explicit tolerances:
- Michie (1963), MNRAS 126, 499 (anisotropy term)
- King (1966), AJ 71, 64 (lowered-isothermal cutoff)
- Binney & Tremaine (2008), Galactic Dynamics (Osipkov-Merritt beta(r))

These validate the *existing* implementation (already unit-tested); each asserts a
measured-vs-expected match the validation figures (scripts/validate_michie.py) also
reproduce.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.builders import compute_kinetic_energy, compute_potential_energy
from progenax.kinematics import MichieVelocityDF
from progenax.profiles import KingProfile, MichieProfile
from tests.validation.michie_oracle import (
    binned_comparison,
    michie_velocity_moments,
    moment_splines,
)

G = 1.0
W0, RC = 7.0, 1.0
RA_ISO = 1.0e4  # r_a >> r_t  -> isotropic King limit
RA_ANISO = 8.0  # clear radial anisotropy that still truncates at W0=7 (r_t/r_c~56)


def _radial_tangential(positions, velocities):
    """Decompose velocities into radial (signed) and tangential (magnitude)."""
    radii = jnp.linalg.norm(positions, axis=1)
    r_hat = positions / (radii[:, None] + 1e-30)
    v_r = jnp.sum(velocities * r_hat, axis=1)
    v_t = jnp.linalg.norm(velocities - v_r[:, None] * r_hat, axis=1)
    return radii, v_r, v_t


def _sampled_vs_oracle(r_a, n_stars, seed, edges):
    """Binned sampled <v_r^2>, <v_t^2>, beta against the independent DF oracle."""
    prof = MichieProfile.from_W0_rc(W0, RC, r_a)
    df = MichieVelocityDF(W0=W0, r_c=RC, r_a=r_a)
    m = jnp.ones(n_stars)
    kp, kv = jax.random.split(jax.random.PRNGKey(seed))
    pos = prof.sample_positions(m, kp)
    vel = df.sample_velocities(pos, m, kv, G=G)
    radii, v_r, v_t = map(np.asarray, _radial_tangential(pos, vel))
    sigma2 = float(G * n_stars / (9.0 * df.r_c * df.mu))
    splines = moment_splines(
        lambda r: np.asarray(df.potential(jnp.asarray(r) / RC)), float(prof.r_t), r_a
    )
    edges = [(f_lo * float(prof.r_t), f_hi * float(prof.r_t)) for f_lo, f_hi in edges]
    return binned_comparison(radii, v_r, v_t, sigma2, splines, edges)


def _assert_within_4_se(rows):
    """Each binned moment and beta lies within 4 standard errors of the oracle."""
    for row in rows:
        for key in ("vr2", "vt2", "beta"):
            z = (row[key] - row[key + "_pred"]) / row[key + "_se"]
            assert abs(z) < 4.0, f"{key} at r={row['r']:.2f}: z={z:+.2f} ({row})"


def _beta_binned(positions, velocities, edges):
    """Anisotropy beta(r) = 1 - <v_t^2>/(2 <v_r^2>) in radial bins."""
    radii, v_r, v_t = _radial_tangential(positions, velocities)
    mids, beta = [], []
    for lo, hi in edges:
        m = (radii >= lo) & (radii < hi)
        if int(jnp.sum(m)) < 200:
            continue
        sr2 = float(jnp.mean(v_r[m] ** 2))
        st2 = float(jnp.mean(v_t[m] ** 2))
        mids.append(0.5 * (lo + hi))
        beta.append(1.0 - st2 / (2.0 * sr2))
    return np.array(mids), np.array(beta)


class TestMichieIsotropicLimit:
    def test_density_matches_king_at_large_ra(self):
        """r_a -> infinity recovers the King density profile."""
        king = KingProfile.from_W0_rc(W0, RC)
        mich = MichieProfile.from_W0_rc(W0, RC, RA_ISO)
        r = jnp.linspace(0.05, 0.9 * float(king.r_t), 40)
        rk = np.asarray(king.density(r))
        rm = np.asarray(mich.density(r))
        rel = np.max(np.abs(rm / rm[0] - rk / rk[0]))
        assert rel < 1e-2, f"Michie(r_a=1e4) vs King max rel = {rel:.2e}"

    def test_isotropic_limit_moments_match_oracle(self):
        """At r_a = 1e4 r_c the sampled <v_r^2>, <v_t^2> and beta (oracle |beta| <
        1e-5) match the DF within 4 standard errors (measured max |z| = 1.0)."""
        rows = _sampled_vs_oracle(
            RA_ISO, 40_000, 0, [(0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8)]
        )
        assert len(rows) == 4
        _assert_within_4_se(rows)


class TestMichieAnisotropyProfile:
    def test_moments_and_beta_match_df_oracle(self):
        """Sampled <v_r^2>, <v_t^2> and beta(r) at r_a = 8 r_c match the DF's own
        moments (independent quadrature oracle; per-star prediction averaged over each
        bin) within 4 standard errors, in seven bins from the core to 0.75 r_t
        (measured max |z| = 2.1). This validates that the sampler reproduces the
        model's anisotropy and both dispersions."""
        edges = [(0.0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.22)]
        edges += [(0.22, 0.32), (0.32, 0.5), (0.5, 0.75)]
        rows = _sampled_vs_oracle(RA_ANISO, 60_000, 1, edges)
        assert len(rows) == 7
        _assert_within_4_se(rows)

    def test_beta_below_osipkov_merritt_ceiling(self):
        """The King energy cutoff suppresses beta below the pure Osipkov-Merritt
        ceiling r^2/(r^2+r_a^2) -- a defining property of the *lowered* Michie model.
        A property of the DF, checked on its moments from the centre to the edge."""
        df = MichieVelocityDF(W0=W0, r_c=RC, r_a=RA_ANISO)
        r_t = float(MichieProfile.from_W0_rc(W0, RC, RA_ANISO).r_t)
        r = np.linspace(0.02, 0.98, 49) * r_t
        W = np.asarray(df.potential(jnp.asarray(r) / RC))
        mom = np.array(
            [michie_velocity_moments(float(w), x / RA_ANISO) for w, x in zip(W, r)]
        )
        beta = 1.0 - mom[:, 1] / (2.0 * mom[:, 0])
        beta_om = r**2 / (r**2 + RA_ANISO**2)
        assert np.all(beta < beta_om), (
            f"beta={beta} should be below OM ceiling {beta_om}"
        )

    def test_beta_increases_outward(self):
        """Radial anisotropy grows with radius (beta_inner < beta_outer)."""
        prof = MichieProfile.from_W0_rc(W0, RC, RA_ANISO)
        df = MichieVelocityDF(W0=W0, r_c=RC, r_a=RA_ANISO)
        m = jnp.ones(60_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(2))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        _, beta = _beta_binned(pos, vel, [(1.0, 3.0), (18.0, 30.0)])
        assert beta[0] < beta[-1], f"beta should increase outward: {beta}"


class TestMichieEquilibrium:
    def test_virial_ratio_half_unscaled(self):
        """Unscaled virial Q = T/|V| = 1/2 within 4 standard errors (no rescale).

        rho(r_t) = 0, so the self-consistent Michie DF satisfies the virial theorem
        exactly; the standard error is that of T from the spread of v^2."""
        prof = MichieProfile.from_W0_rc(W0, RC, RA_ANISO)
        df = MichieVelocityDF(W0=W0, r_c=RC, r_a=RA_ANISO)
        m = jnp.ones(5_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(3))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        V = float(jnp.abs(compute_potential_energy(pos, m, G=G)))
        Q = float(compute_kinetic_energy(vel, m)) / V
        Q_se = 0.5 * float(jnp.std(jnp.sum(vel**2, axis=1))) * np.sqrt(5_000) / V
        assert abs(Q - 0.5) < 4.0 * Q_se, f"unscaled Q = {Q:.4f} +- {Q_se:.4f}"

    def test_all_particles_bound(self):
        """100% of velocities satisfy v <= v_esc(r) = sigma sqrt(2 W(r))."""
        prof = MichieProfile.from_W0_rc(W0, RC, RA_ANISO)
        df = MichieVelocityDF(W0=W0, r_c=RC, r_a=RA_ANISO)
        m = jnp.ones(5_000)
        kp, kv = jax.random.split(jax.random.PRNGKey(4))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=G)
        radii = jnp.linalg.norm(pos, axis=1)
        W = jnp.maximum(
            df.potential(radii / df.r_c),
            0.0,
        )
        sigma = jnp.sqrt(G * jnp.sum(m) / (9.0 * df.r_c * df.mu))
        v_esc = sigma * jnp.sqrt(2.0 * W)
        v = jnp.linalg.norm(vel, axis=1)
        assert float(jnp.mean(v <= v_esc + 1e-9)) == 1.0


class TestMichieAnisotropyStructure:
    def test_more_anisotropic_more_extended(self):
        """Stronger anisotropy (smaller r_a) yields a more extended model
        (larger tidal radius r_t at fixed W0, r_c)."""
        rt_aniso = float(MichieProfile.from_W0_rc(W0, RC, RA_ANISO).r_t)
        rt_iso = float(MichieProfile.from_W0_rc(W0, RC, RA_ISO).r_t)
        assert rt_aniso > rt_iso, f"r_t(aniso)={rt_aniso} !> r_t(iso)={rt_iso}"

    def test_too_anisotropic_raises(self):
        """Excessive anisotropy (no finite tidal radius) raises ValueError."""
        with pytest.raises(ValueError):
            MichieProfile.from_W0_rc(W0, RC, 0.1)


class TestMichieDifferentiability:
    # AD-vs-FD for the Michie density observable log rho(r=1.5) is owned by the grad-audit
    # registry (tests/validation/grad_audit/registry.py :: MichieProfile.density[log rho(r)],
    # which has BOTH the r_c AND the W0 channel of the verbatim log rho(1.5) observable at
    # r_a=8). NOTE: the density() formula is a DIFFERENT code path than the inverse-CDF
    # sampler MichieProfile.sample_positions[W0], so the W0 density channel has its OWN
    # registry case (added in the 4.2b review-fix) rather than relying on the sampler case.
    # See docs/website/50-validation/differentiability-audit.md. The former
    # test_grad_profile_observable was removed here (audit T6 consolidation; registry is SoT).
    # test_grad_wrt_mass_velocity_scale (closed-form sigma(M)) and all physics tests stay.
    def test_grad_wrt_mass_velocity_scale(self):
        """Velocity scale sigma ~ sqrt(M) is differentiable in total mass."""

        def sigma(M):
            df = MichieVelocityDF(W0=W0, r_c=RC, r_a=RA_ANISO)
            return jnp.sqrt(G * M / (9.0 * df.r_c * df.mu))

        ad = float(jax.grad(sigma)(1000.0))
        fd = float((sigma(1000.0 + 1.0) - sigma(1000.0 - 1.0)) / 2.0)
        rel = abs(ad - fd) / (abs(ad) + abs(fd) + 1e-30)
        assert np.isfinite(ad) and rel < 1e-5, f"AD={ad}, FD={fd}, rel={rel:.2e}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
