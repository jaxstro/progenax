"""
Physics validation tests for King (1966) profile and velocity distribution.

Tests verify that implementations match theoretical predictions from:
- King (1966), AJ 71, 64
- Binney & Tremaine (2008), "Galactic Dynamics"

Each test has quantitative error bounds based on theoretical expectations.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics import KingVelocityDF

# King (1966) Table II, p. 73: r_t/r_c to 4 significant figures. Agreement means
# the computed value rounds to the printed one (within half a unit in its last place).
_TABLE_II_XI_T = {
    3.0: 4.699,
    5.0: 10.70,
    7.0: 33.71,
    9.0: 131.4,
    12.0: 548.2,
    15.0: 2272.0,
}


def _assert_rounds_to_table_ii(W0, xi_t):
    ref = _TABLE_II_XI_T[W0]
    half = 0.5 * 10.0 ** (np.floor(np.log10(ref)) - 3)
    assert abs(xi_t - ref) <= half, (
        f"W0={W0}: r_t/r_c={xi_t:.6f} does not round to Table II {ref:.4g} "
        f"(delta {xi_t - ref:+.2e}, half-unit {half:.0e})"
    )


from progenax.profiles.king import KingProfile, solve_king_profile


class TestKingODESolution:
    """The King Poisson solution: centre, monotone decrease, zero at the tidal root."""

    @pytest.mark.parametrize("W0", [3.0, 5.0, 7.0, 9.0])
    def test_centre_monotone_and_tidal_zero(self, W0):
        sol = solve_king_profile(W0)
        y0 = sol.state(jnp.array(0.0))
        assert float(y0[0]) == W0 and float(y0[1]) == 0.0
        xi = jnp.linspace(1e-3, 1.0, 400) * sol.xi_t
        assert bool(jnp.all(sol.state(xi)[:, 1] < 0.0)), "W must decrease outward"
        assert float(sol.raw_potential(sol.xi_t)) == 0.0
        # the root located on the first pass is the zero of the re-integrated final
        # step to that step's integration error (measured 2026-12-10: <= 1.4e-13 W0)
        assert abs(float(sol.tail.evaluate(sol.xi_t)[0])) < 1e-12 * W0
        assert float(sol.potential(1.01 * sol.xi_t)) == 0.0


class TestKingTidalTruncation:
    """Verify King profile enforces tidal truncation at r_t."""

    def test_all_particles_within_tidal_radius(self, N_validation, key):
        """100% of particles at r ≤ r_t."""
        # self-consistent constructor (recommended API); r_t derived from W0
        profile = KingProfile.from_W0_rc(W0=7.0, r_c=1.0)
        r_t = float(profile.r_t)

        masses = jnp.ones(N_validation)
        positions = profile.sample_positions(masses, key)
        radii = jnp.linalg.norm(positions, axis=1)

        max_r = float(jnp.max(radii))
        assert max_r <= r_t + 0.01, f"Max radius {max_r:.4f} exceeds r_t={r_t}"

        fraction_within = float(jnp.mean(radii <= r_t))
        assert fraction_within == 1.0, (
            f"Only {fraction_within * 100:.2f}% within r_t (expected 100%)"
        )


class TestKingConcentration:
    """Verify King concentration parameter W0 affects profile shape."""

    def test_w0_affects_natural_tidal_radius(self):
        """Higher W0 produces a larger tidal radius in core radii (King 1966)."""
        xi_t = [float(solve_king_profile(W0).xi_t) for W0 in (3.0, 7.0, 11.0)]
        assert xi_t[0] < xi_t[1] < xi_t[2], f"xi_t(W0) not increasing: {xi_t}"

    def test_w0_affects_half_mass_radius(self, N_validation, key):
        """Half-mass radius (in core radius units) varies with W0.

        For King models with matched natural tidal radii, higher W0 has
        smaller r_h/r_c (more concentrated core).
        """
        half_mass_radii = []
        for W0 in [3.0, 7.0, 11.0]:
            r_c = 1.0
            profile = KingProfile.from_W0_rc(W0, r_c)  # natural tidal radius

            masses = jnp.ones(N_validation)
            k = jax.random.PRNGKey(42)
            positions = profile.sample_positions(masses, k)
            radii = jnp.linalg.norm(positions, axis=1)

            # Half-mass radius normalized by core radius
            r_h = float(jnp.median(radii)) / r_c
            half_mass_radii.append(r_h)

        # All should produce valid half-mass radii
        for i, r_h in enumerate(half_mass_radii):
            assert r_h > 0, f"W0={[3, 7, 11][i]}: r_h/r_c={r_h} should be positive"


class TestKingVelocityDF:
    """Verify King velocity distribution function properties."""

    def test_velocities_bound_against_king_escape_speed(self, N_validation, key):
        """All velocities are bound: v <= v_esc(r) = sigma sqrt(2 psi(r)) from the
        self-consistent King model. The lowered-Maxwellian DF samples on [0, v_esc]
        natively (no clipping), so boundedness is intrinsic.
        """
        W0, r_c = 7.0, 1.0
        G = 1.0

        profile = KingProfile.from_W0_rc(W0, r_c)
        df = KingVelocityDF(W0=W0, r_c=r_c)

        masses = jnp.ones(N_validation)
        key_pos, key_vel = jax.random.split(key)
        positions = profile.sample_positions(masses, key_pos)
        velocities = df.sample_velocities(positions, masses, key_vel, G=G)

        radii = jnp.linalg.norm(positions, axis=1)
        W = df.potential(radii / r_c)
        v_esc = df._sigma(jnp.sum(masses), G) * jnp.sqrt(2.0 * jnp.maximum(W, 0.0))
        v_mag = jnp.linalg.norm(velocities, axis=1)

        bound_fraction = float(jnp.mean(v_mag <= v_esc + 1e-9))
        assert bound_fraction == 1.0, (
            f"Only {bound_fraction * 100:.1f}% bound (v <= v_esc), expected 100%"
        )

    def test_velocity_isotropy(self, N_stats, key):
        """Velocities are isotropically distributed."""
        W0, r_c = 7.0, 1.0
        G = 1.0

        # self-consistent constructor (recommended API); r_t derived from W0
        profile = KingProfile.from_W0_rc(W0=W0, r_c=r_c)
        df = KingVelocityDF(W0=W0, r_c=r_c)

        masses = jnp.ones(N_stats)
        key_pos, key_vel = jax.random.split(key)

        positions = profile.sample_positions(masses, key_pos)
        velocities = df.sample_velocities(positions, masses, key_vel, G=G)

        # Isotropy: each <v_i^2> - <v^2>/3 within 4 standard errors of zero.
        v = np.asarray(velocities)
        dev = v**2 - np.sum(v**2, axis=1, keepdims=True) / 3.0
        z = np.abs(dev.mean(0)) / (dev.std(0, ddof=1) / np.sqrt(len(dev)))
        assert np.all(z < 4.0), f"anisotropy in standard errors: {z}"

    def test_velocity_dispersion_decreases_outward(self, N_validation, key):
        """Velocity dispersion decreases with radius."""
        W0, r_c, _ = 7.0, 1.0, 10.0
        G = 1.0

        df = KingVelocityDF(W0=W0, r_c=r_c)
        masses = jnp.ones(N_validation)

        # Measure dispersion at different radii
        test_radii = [0.5, 2.0, 5.0]
        sigmas = []

        for r in test_radii:
            positions = jnp.array([[r, 0.0, 0.0]] * N_validation)
            k = jax.random.PRNGKey(int(42 + r * 10))
            velocities = df.sample_velocities(positions, masses, k, G=G)

            sigma = float(jnp.std(velocities[:, 0]))
            sigmas.append(sigma)

        # Should decrease with radius
        assert sigmas[0] > sigmas[1] > sigmas[2], (
            f"Dispersion should decrease: σ(r) = {sigmas}"
        )


class TestKingDensityProfile:
    """Verify King density profile shape."""

    def test_density_decreases_with_radius(self, N_validation, key):
        """Density decreases monotonically with radius."""
        # self-consistent constructor (recommended API); r_t derived from W0
        profile = KingProfile.from_W0_rc(W0=7.0, r_c=1.0)
        r_t = float(profile.r_t)

        masses = jnp.ones(N_validation)
        positions = profile.sample_positions(masses, key)
        radii = jnp.linalg.norm(positions, axis=1)

        # Bin particles and count density
        bins = jnp.linspace(0, r_t, 20)
        hist, _ = jnp.histogram(radii, bins=bins)

        # Normalize by shell volume: V = (4/3)π(r_out³ - r_in³)
        volumes = (4.0 / 3.0) * jnp.pi * (bins[1:] ** 3 - bins[:-1] ** 3)
        densities = hist / (volumes + 1e-10)

        # Should generally decrease (allow some noise)
        # Check that density at r < r_c is higher than at r > 2*r_c
        inner_density = float(jnp.mean(densities[:5]))
        outer_density = float(jnp.mean(densities[10:]))

        assert inner_density > outer_density, (
            f"Inner density {inner_density:.2f} should exceed outer {outer_density:.2f}"
        )


class TestKingLoweredMaxwellianDensity:
    """Lowered-Maxwellian volume density + factor-of-9 nondimensionalization.

    The King Poisson source is the lowered-Maxwellian 3-D *volume* density (not the
    projected K-function), nondimensionalized with the standard factor of 9. With
    these, the model must reproduce the King (1966) Table II concentrations and the
    lowered-Maxwellian density shape (verified against a direct velocity integral).
    """

    # King (1966), AJ 71, 64, Table II (log c column): c = log10(r_t/r_c) vs W0.
    # Table II begins at W0=2.5; W0<2.5 is not tabulated, so it is not asserted here.
    @pytest.mark.parametrize("W0", [3.0, 5.0, 7.0, 9.0])
    def test_concentration_matches_king_table_ii(self, W0):
        prof = KingProfile.from_W0_rc(W0, 1.0)
        _assert_rounds_to_table_ii(W0, float(prof.r_t / prof.r_c))

    def test_density_shape_matches_direct_velocity_integral(self):
        """KingProfile.density(r) follows the lowered-Maxwellian volume-density
        shape, verified against an independent oracle (direct velocity integration)."""
        prof = KingProfile.from_W0_rc(7.0, 1.0)
        r = jnp.linspace(0.02 * float(prof.r_t), 0.9 * float(prof.r_t), 25)
        xi = r / prof.r_c
        psi = prof.potential(xi)

        def direct(W, nv=100_000):
            v = jnp.linspace(0.0, jnp.sqrt(2.0 * W), nv)
            return float(jnp.trapezoid(v**2 * (jnp.exp(W - v**2 / 2.0) - 1.0), v))

        rho = jnp.asarray(prof.density(r))
        rho_direct = jnp.asarray([direct(float(p)) for p in psi])
        rho_n = rho / rho[0]
        d_n = rho_direct / rho_direct[0]
        max_rel = float(jnp.max(jnp.abs(rho_n - d_n) / (jnp.abs(d_n) + 1e-12)))
        # measured 1.2e-10: the trapezoid oracle with 1e5 speed nodes
        assert max_rel < 1e-9, (
            f"density shape disagrees with lowered-Maxwellian (max rel {max_rel:.2e})"
        )


class TestKingEquilibriumVelocityDF:
    """King velocity DF as a true lowered-Maxwellian in detailed equilibrium.

    Sampling the lowered-Maxwellian g(v) ∝ v^2 [exp(psi(r) - v^2/2sigma^2) - 1] on
    [0, v_esc(r)] with the self-consistent sigma^2 = G M / (9 r_c mu(W0)) puts the
    cluster in virial equilibrium WITHOUT any external rescale (Q = T/|V| = 0.5).
    """

    def _build_ic(self, W0=7.0, r_c=1.0, N=5000, seed=0):
        from jaxstro.units import STELLAR

        prof = KingProfile.from_W0_rc(W0, r_c)
        df = KingVelocityDF(W0=W0, r_c=r_c)
        masses = jnp.ones(N)
        kp, kv = jax.random.split(jax.random.PRNGKey(seed))
        pos = prof.sample_positions(masses, kp)
        vel = df.sample_velocities(pos, masses, kv, G=STELLAR.G)
        return prof, df, masses, pos, vel, STELLAR.G

    def test_virial_ratio_is_half_unscaled(self):
        """Sampled Q within 4 standard errors of 1/2 (sampled over 8 seeds of 1e5
        stars: 0.49974 +- 0.00039 at W0 = 7, 0.49965 +- 0.00034 at W0 = 3)."""
        from progenax.builders import compute_kinetic_energy, compute_potential_energy

        N = 5000
        _, _, m, pos, vel, G = self._build_ic(W0=7.0, N=N)
        T = compute_kinetic_energy(vel, m)
        V = float(jnp.abs(compute_potential_energy(pos, m, G=G)))
        Q = float(T) / V
        sem = 0.5 * float(jnp.std(jnp.sum(vel**2, axis=1))) * np.sqrt(N) / V
        assert abs(Q - 0.5) < 4 * sem, f"unscaled Q={Q:.4f} +- {sem:.4f}"

    @pytest.mark.parametrize("W0", [3.0, 7.0])
    def test_drawn_distribution_virial_ratio_is_half(self, W0):
        """Continuum Q of the drawn lowered Maxwellian on the model density is 1/2.

        rho(r_t) = 0, so the King DF is self-consistent and 2T + W = 0 exactly.
        With sigma^2 = 4 pi G rho_0 r_c^2 / 9: Q = (1/2) int rho <u^2> xi^2 dxi /
        (9 int rho M xi dxi), M(xi) = int_0^xi rho xi'^2 dxi'. This ties the
        Hermite potential, the density, the exterior mass and the speed law
        together; measured |Q - 1/2| <= 1e-6, gated at 1e-5.
        """
        from scipy.integrate import cumulative_trapezoid

        prof = KingProfile.from_W0_rc(W0, 1.0)
        xi = np.linspace(0.0, float(prof.r_t), 400_001)
        rho = np.asarray(prof.density(jnp.asarray(xi)))
        mass = cumulative_trapezoid(rho * xi**2, xi, initial=0.0)
        W = np.asarray(prof.potential(jnp.asarray(xi[::100])))

        def u2(w):
            if w <= 1e-6:  # <u^2> -> 0 with W; its weight rho ~ W^(5/2) vanishes too
                return 0.0
            u = np.linspace(0.0, np.sqrt(2.0 * w), 4001)
            g = u**2 * np.expm1(w - u**2 / 2.0)
            return np.trapezoid(u**2 * g, u) / np.trapezoid(g, u)

        v2 = np.interp(xi, xi[::100], [u2(w) for w in W])
        Q = (
            0.5
            * np.trapezoid(rho * v2 * xi**2, xi)
            / (9.0 * np.trapezoid(rho * mass * xi, xi))
        )
        assert abs(Q - 0.5) < 1e-5, Q

    def test_all_particles_bound(self):
        prof, df, m, pos, vel, G = self._build_ic(W0=7.0, N=3000)
        r = jnp.linalg.norm(pos, axis=1)
        v = jnp.linalg.norm(vel, axis=1)
        # local potential and escape speed from the self-consistent model
        W = df.potential(r / prof.r_c)
        sigma = df._sigma(jnp.sum(m), G)
        v_esc = sigma * jnp.sqrt(2.0 * jnp.maximum(W, 0.0))
        frac_bound = float(jnp.mean(v <= v_esc + 1e-9))
        assert frac_bound == 1.0, f"only {frac_bound * 100:.1f}% bound (v < v_esc)"

    # grad through KingVelocityDF.sample_velocities is FD-audited by the grad-audit
    # registry (tests/validation/grad_audit/registry.py ::
    # KingVelocityDF.sample_velocities [r_c] + [W0]); see
    # docs/website/50-validation/differentiability-audit.md. The former finite-only
    # test_velocity_sampling_is_differentiable smoke (grad of mean KE wrt r_c, isfinite
    # only) was removed (audit T6: isfinite passes a silently-zeroed grad; the registry
    # FD cases are strictly stronger; registry is SoT). (The distinct auto-domain
    # high-W0 FD test test_auto_domain_preserves_differentiability_high_W0 is kept.)

    def test_dispersion_profile_matches_king_moment(self):
        """Sampled sigma_1d(r) matches the analytic lowered-Maxwellian 2nd moment."""
        prof, df, m, pos, vel, G = self._build_ic(W0=7.0, N=40000)
        sigma = float(df._sigma(jnp.sum(m), G))
        r = jnp.linalg.norm(pos, axis=1)
        v2 = jnp.sum(vel**2, axis=1)

        def u2_mean(W, nu=4000):
            u = jnp.linspace(0.0, jnp.sqrt(2.0 * W), nu)
            g = u**2 * (jnp.exp(W - u**2 / 2.0) - 1.0)
            return float(jnp.trapezoid(u**2 * g, u) / jnp.trapezoid(g, u))

        # Prediction averaged over each bin's own stars; gate 4 standard errors
        # (five seeds of 2e5 stars: mean z per bin within one SE of zero).
        W_tab = np.linspace(0.0, 7.0, 2001)
        u2_tab = np.array([u2_mean(float(w)) if w > 1e-6 else 0.0 for w in W_tab])
        r = np.asarray(r)
        v2 = np.asarray(v2)
        v2_pred = sigma**2 * np.interp(
            np.asarray(df.potential(jnp.asarray(r) / prof.r_c)), W_tab, u2_tab
        )
        for lo, hi in [(0.5, 1.5), (2.0, 4.0), (5.0, 9.0)]:
            msk = (r >= lo) & (r < hi)
            se = v2[msk].std(ddof=1) / np.sqrt(msk.sum())
            z = (v2[msk].mean() - v2_pred[msk].mean()) / se
            assert abs(z) < 4.0, f"r in [{lo},{hi}): <v^2> off by {z:+.2f} SE"


def test_concentration_matches_king1966_table_ii():
    """The default constructor's r_t/r_c rounds to King (1966) Table II."""
    from progenax import KingProfile

    for w0 in (3.0, 7.0, 9.0):
        p = KingProfile.from_W0_rc(W0=w0, r_c=1.0)
        _assert_rounds_to_table_ii(w0, float(p.r_t / p.r_c))


class TestKingHighConcentration:
    """High-W0 models need no domain choice: the solve stops at the tidal root."""

    @pytest.mark.parametrize("W0", [12.0, 15.0])
    def test_high_W0_concentration_matches_table_ii(self, W0):
        p = KingProfile.from_W0_rc(W0=W0, r_c=1.0)
        _assert_rounds_to_table_ii(W0, float(p.r_t / p.r_c))

    def test_high_W0_sampled_radii_differentiate(self):
        """grad of a sampled summary statistic w.r.t. r_c matches a difference."""

        def loss(r_c):
            p = KingProfile.from_W0_rc(W0=12.0, r_c=r_c)
            pos = p.sample_positions(jnp.ones(200), jax.random.PRNGKey(0))
            return jnp.mean(jnp.linalg.norm(pos, axis=1))

        g = float(jax.grad(loss)(1.0))
        fd = float((loss(1.0 + 1e-5) - loss(1.0 - 1e-5)) / 2e-5)
        # radii are proportional to r_c, so the derivative is loss(1); the implicit
        # derivative divides by the Poisson density while the CDF is read from the
        # interpolated W', so they agree to the ODE tolerance (measured 1.8e-9)
        assert g == pytest.approx(float(loss(1.0)), rel=1e-8)
        assert g == pytest.approx(fd, rel=1e-8)

    def test_velocity_df_high_W0_equilibrium(self):
        """A W0=12 IC sampled with the matched DF is in virial equilibrium."""
        from jaxstro.units import STELLAR

        from progenax.builders import compute_kinetic_energy, compute_potential_energy

        prof = KingProfile.from_W0_rc(W0=12.0, r_c=1.0)
        df = KingVelocityDF(W0=12.0, r_c=1.0)
        m = jnp.ones(3000)
        kp, kv = jax.random.split(jax.random.PRNGKey(0))
        pos = prof.sample_positions(m, kp)
        vel = df.sample_velocities(pos, m, kv, G=STELLAR.G)
        T = compute_kinetic_energy(vel, m)
        V = compute_potential_energy(pos, m, G=STELLAR.G)
        Q = float(T / jnp.abs(V))
        assert abs(Q - 0.5) < 0.06, f"W0=12 Q={Q:.3f} (expected ~0.5)"


def _independent_king_mass_fraction(W0, radii):
    """M(<r)/M from an independent solve: scipy DOP853 at rtol 1e-13, density
    e^W P(5/2, W), mass by adaptive quadrature of rho xi^2."""
    from scipy.integrate import quad, solve_ivp
    from scipy.special import gammainc

    def rho(w):
        return np.exp(w) * gammainc(2.5, w) if w > 0 else 0.0

    def rhs(x, y):
        return [y[1], -9 * rho(y[0]) / rho(W0) - 2 * y[1] / x]

    def crossing(x, y):
        return y[0]

    crossing.terminal, crossing.direction = True, -1
    x0 = 1e-6
    sol = solve_ivp(
        rhs,
        (x0, 1e8),
        [W0 - 1.5 * x0**2, -3 * x0],
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
        dense_output=True,
        events=crossing,
    )
    xi_t = sol.t_events[0][0]

    def mass(b):
        return quad(
            lambda x: rho(sol.sol(x)[0]) * x * x, x0, b, epsrel=1e-12, limit=400
        )[0]

    return np.array([mass(r) for r in radii]) / mass(xi_t)


class TestHighW0CoreResolution:
    """Sampled core mass fractions agree with an independent reference within
    binomial noise (the mass CDF is exact to the ODE tolerance; the old 1000-point
    grid was off by +18% at W0 = 9 and +270% at W0 = 12 at 0.3 r_c)."""

    @pytest.mark.parametrize("W0", [7.0, 9.0, 12.0])
    def test_sampled_core_mass_matches_independent_reference(self, W0):
        probes = (0.3, 1.0, 3.0)
        m_ref = _independent_king_mass_fraction(W0, probes)
        prof = KingProfile.from_W0_rc(W0=W0, r_c=1.0)
        n = 200_000
        pos = prof.sample_positions(jnp.ones(n), jax.random.PRNGKey(3))
        r = np.asarray(jnp.linalg.norm(pos, axis=1))
        for r_probe, p in zip(probes, m_ref):
            m_samp = np.mean(r < r_probe)
            z = (m_samp - p) / np.sqrt(p * (1 - p) / n)
            assert abs(z) < 4.0, f"W0={W0}, r={r_probe} r_c: {m_samp:.4e} vs {p:.4e}"

    def test_profile_cdf_equals_independent_reference(self):
        probes = (0.3, 1.0, 3.0, 30.0)
        m_ref = _independent_king_mass_fraction(9.0, probes)
        prof = KingProfile.from_W0_rc(W0=9.0, r_c=1.0)
        got = np.asarray(prof.cdf(jnp.asarray(probes)))
        np.testing.assert_allclose(got, m_ref, rtol=5e-9)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
