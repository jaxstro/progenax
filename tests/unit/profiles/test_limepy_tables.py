# tests/unit/profiles/test_limepy_tables.py
"""SpeedCDFTable and AnisoSpeedCDFTable: tabulated speed inverse CDFs.

The tables must reproduce the exact quadrature oracles (_sample_unit_speed /
direct DF quadrature) to the stated budgets across their whole domains, and be
differentiable in (g, queries).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _ks_two_sample(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic max|ECDF_a - ECDF_b| (scipy-free, numpy only)."""
    a = np.sort(np.asarray(a))
    b = np.sort(np.asarray(b))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


class TestSpeedCDFTable:
    """Tabulated isotropic speed inverse-CDF (Tranche B, Task 5).

    One (sqrt W, x = u/sqrt(2W)) CDF table replaces the per-star 256-point
    E_gamma quadrature of _sample_unit_speed. The contract: the table draw is
    DISTRIBUTIONALLY identical to the exact sampler (1% moments, KS < 0.02)
    and matches the direct DF quadrature moments to 1%.
    """

    def _table(self, W_max=10.0, g=1.0, n_W=256, n_x=256):
        from progenax.profiles.limepy_tables import SpeedCDFTable

        return SpeedCDFTable.build(W_max=W_max, g=g, n_W=n_W, n_x=n_x)

    def test_sampled_moments_match_exact_sampler(self):
        """Per W bin (8 values spanning [0.2, 9.5]): mean u and rms u from the
        table draw agree with the exact per-star sampler (_sample_unit_speed)
        to 1% relative, and the two-sample KS statistic < 0.02.

        20k INDEPENDENT draws per bin per path (fixed seeds): the two-sample
        noise floor is E[KS] ~ 0.87/sqrt(10^4) ~ 0.009 and ~0.45% on the mean,
        so the 0.02 / 1% gates sit several sigma above pure sampling noise.
        """
        from progenax.kinematics.limepy_df import _sample_unit_speed

        g = jnp.asarray(1.0)
        tab = self._table(W_max=10.0, g=1.0)
        n = 20_000
        sample_exact = jax.jit(
            jax.vmap(lambda k, w: _sample_unit_speed(k, w, g, 256), in_axes=(0, None))
        )
        sample_table = jax.jit(jax.vmap(tab.inverse, in_axes=(None, 0)))
        for i, W0 in enumerate(np.linspace(0.2, 9.5, 8)):
            W = jnp.asarray(W0)
            keys = jax.random.split(jax.random.PRNGKey(100 + i), n)
            u_exact = sample_exact(keys, W)
            unif = jax.random.uniform(jax.random.PRNGKey(900 + i), (n,))
            u_tab = sample_table(W, unif)

            mean_e, mean_t = float(jnp.mean(u_exact)), float(jnp.mean(u_tab))
            rms_e = float(jnp.sqrt(jnp.mean(u_exact**2)))
            rms_t = float(jnp.sqrt(jnp.mean(u_tab**2)))
            assert abs(mean_t - mean_e) / mean_e < 0.01, (
                f"W={W0:.2f}: mean u {mean_t:.4f} vs exact {mean_e:.4f}"
            )
            assert abs(rms_t - rms_e) / rms_e < 0.01, (
                f"W={W0:.2f}: rms u {rms_t:.4f} vs exact {rms_e:.4f}"
            )
            ks = _ks_two_sample(np.asarray(u_exact), np.asarray(u_tab))
            assert ks < 0.02, f"W={W0:.2f}: KS statistic {ks:.4f} >= 0.02"

    def test_moments_match_df_quadrature(self):
        """Sharper oracle than sampler-vs-sampler: per W in {0.5, 2, 5, 9},
        the table-drawn mean u and <u^2> (50k draws) match the DIRECT DF
        quadrature int u * u^2 E_gamma(g, W - u^2/2) du / int u^2 E_gamma du
        (and <u^2> likewise) to 1% -- this catches a WRONG CDF, not just
        table-vs-sampler agreement."""
        from progenax.profiles.limepy import lowered_exponential

        g = 1.0
        tab = self._table(W_max=10.0, g=g)
        n = 50_000
        for i, W0 in enumerate((0.5, 2.0, 5.0, 9.0)):
            u_grid = jnp.linspace(0.0, jnp.sqrt(2.0 * W0), 4001)
            wgt = u_grid**2 * lowered_exponential(jnp.asarray(g), W0 - u_grid**2 / 2.0)
            norm = jnp.trapezoid(wgt, u_grid)
            mean_q = float(jnp.trapezoid(u_grid * wgt, u_grid) / norm)
            u2_q = float(jnp.trapezoid(u_grid**2 * wgt, u_grid) / norm)

            unif = jax.random.uniform(jax.random.PRNGKey(2000 + i), (n,))
            u = jax.vmap(tab.inverse)(jnp.full((n,), W0), unif)
            mean_t = float(jnp.mean(u))
            u2_t = float(jnp.mean(u**2))
            assert abs(mean_t - mean_q) / mean_q < 0.01, (
                f"W={W0}: <u> {mean_t:.4f} vs DF quadrature {mean_q:.4f}"
            )
            assert abs(u2_t - u2_q) / u2_q < 0.01, (
                f"W={W0}: <u^2> {u2_t:.4f} vs DF quadrature {u2_q:.4f}"
            )

    def test_differentiable_through_table_draw(self):
        """grad of the mean drawn speed w.r.t. a velocity multiplier is finite
        and nonzero through the table draw; grad w.r.t. g through the table
        BUILD is also finite."""
        from progenax.profiles.limepy_tables import SpeedCDFTable

        W = jnp.linspace(0.3, 9.0, 64)
        unif = jax.random.uniform(jax.random.PRNGKey(7), (64,))
        tab = self._table()

        def mean_speed(scale):
            return jnp.mean(scale * jax.vmap(tab.inverse)(W, unif))

        d_scale = jax.grad(mean_speed)(jnp.asarray(1.0))
        assert bool(jnp.isfinite(d_scale)) and float(d_scale) > 0.0

        def mean_speed_g(g):
            t = SpeedCDFTable.build(W_max=10.0, g=g, n_W=64, n_x=64)
            return jnp.mean(jax.vmap(t.inverse)(W, unif))

        d_g = jax.grad(mean_speed_g)(jnp.asarray(1.0))
        assert bool(jnp.isfinite(d_g)), f"d<u>/dg through the build: {d_g}"

    @pytest.mark.parametrize("g", [0.0, 2.5, 3.5])
    def test_high_g_low_W_draws_match_exact_sampler(self, g):
        """High-g W->0 regression: the row-0 raw CDF total scales as W^g, so a
        W=1e-12 row floor underflows an ABSOLUTE 1e-30 normalization guard at
        g >= 2.5 (~1e-31 at g=2.5, ~1e-43 at g=3.5) -- the row-0 'CDF' then
        tops out far below 1 and every interp clamps to x=1, corrupting draws
        for stars with W just above the 1e-6 draw guard (measured ~1.8-1.9x
        moment inflation pre-fix). Gate: at W=1e-5, table draws match the
        exact per-star sampler to 2% on mean u and rms u (the W->0 shape
        x^2 (1-x^2)^g has O(1) normalized moments, resolvable at 20k draws),
        and the row-0 CDF itself must end at exactly 1.0."""
        from progenax.kinematics.limepy_df import _sample_unit_speed

        tab = self._table(W_max=10.0, g=g)
        assert float(tab.cdf[0, -1]) == 1.0, (
            f"g={g}: row-0 CDF ends at {float(tab.cdf[0, -1]):.3e}, not 1.0"
        )

        n = 20_000
        W0 = 1e-5
        W = jnp.full((n,), W0)
        gg = jnp.asarray(g)
        keys = jax.random.split(jax.random.PRNGKey(4242), n)
        u_exact = jax.vmap(lambda k, w: _sample_unit_speed(k, w, gg, 256))(keys, W)
        unif = jax.random.uniform(jax.random.PRNGKey(4343), (n,))
        u_tab = jax.vmap(tab.inverse)(W, unif)

        mean_e, mean_t = float(jnp.mean(u_exact)), float(jnp.mean(u_tab))
        rms_e = float(jnp.sqrt(jnp.mean(u_exact**2)))
        rms_t = float(jnp.sqrt(jnp.mean(u_tab**2)))
        assert abs(mean_t - mean_e) / mean_e < 0.02, (
            f"g={g}, W={W0}: mean u {mean_t:.4e} vs exact {mean_e:.4e} "
            f"(ratio {mean_t / mean_e:.3f})"
        )
        assert abs(rms_t - rms_e) / rms_e < 0.02, (
            f"g={g}, W={W0}: rms u {rms_t:.4e} vs exact {rms_e:.4e} "
            f"(ratio {rms_t / rms_e:.3f})"
        )

    def test_w_zero_draw_is_zero(self):
        """W = 0 (a star at the truncation radius) draws u = 0, no NaN; the
        normalized coordinate makes this automatic (u = x sqrt(2W) = 0)."""
        tab = self._table()
        u0 = jax.vmap(tab.inverse, in_axes=(None, 0))(
            jnp.asarray(0.0), jnp.array([0.0, 0.3, 0.7, 1.0])
        )
        np.testing.assert_array_equal(np.asarray(u0), 0.0)
        assert bool(jnp.all(jnp.isfinite(u0)))


class TestAnisoSpeedCDFTable:
    """Tabulated ANISOTROPIC speed-marginal inverse-CDF (Tranche B, Task 6).

    One (sqrt W, asinh p, x = u/sqrt(2W)) CDF table replaces the per-star
    256-point quadrature of the speed-marginal step of _sample_speed_angle:
    weight x^2 E_gamma(g, W(1-x^2)) T(p^2 W x^2) per row (the (2W)^(3/2)
    prefactor cancels in the relative row normalization; T's argument is
    beta = p^2 u^2 / 2 = p^2 W x^2 in normalized coordinates). The angular
    conditional cos(theta)|u stays EXACT and is not tabulated.
    """

    def _table(self, W_max=10.0, p_max=10.0, g=1.0, n_W=192, n_p=96, n_x=192):
        from progenax.profiles.limepy_tables import AnisoSpeedCDFTable

        return AnisoSpeedCDFTable.build(
            W_max=W_max, p_max=p_max, g=g, n_W=n_W, n_p=n_p, n_x=n_x
        )

    def test_marginal_moments_match_df_quadrature(self):
        """Per (W, p) in {0.5, 2, 5, 9} x {0, 0.5, 2, 8}: table-drawn <u> and
        <u^2> (30k draws) match the DIRECT quadrature of the exact marginal
        u^2 E_gamma(g, W - u^2/2) T(p^2 u^2 / 2) to 1.5% relative. At p=0
        the marginal must reduce to the ISOTROPIC marginal: cross-check the
        table-drawn moments against the SpeedCDFTable draw to 1%.

        30k draws -> ~0.6% MC noise on <u>; the 1.5% gate sits ~2.5 sigma up.
        One off-g spot check (g=2.5, off-node (W, p)) guards the g dependence
        of the tabulated weight (measured deviation <= 0.81% there).
        """
        from progenax.profiles.limepy import _angle_integral_T, lowered_exponential
        from progenax.profiles.limepy_tables import SpeedCDFTable

        g = 1.0
        tab = self._table(W_max=10.0, p_max=10.0, g=g)
        iso = SpeedCDFTable.build(W_max=10.0, g=g)
        n = 30_000
        i = 0
        for W0 in (0.5, 2.0, 5.0, 9.0):
            for p0 in (0.0, 0.5, 2.0, 8.0):
                u_grid = jnp.linspace(0.0, jnp.sqrt(2.0 * W0), 4001)
                wgt = (
                    u_grid**2
                    * lowered_exponential(jnp.asarray(g), W0 - u_grid**2 / 2.0)
                    * _angle_integral_T(p0**2 * u_grid**2 / 2.0)
                )
                norm = jnp.trapezoid(wgt, u_grid)
                mean_q = float(jnp.trapezoid(u_grid * wgt, u_grid) / norm)
                u2_q = float(jnp.trapezoid(u_grid**2 * wgt, u_grid) / norm)

                unif = jax.random.uniform(jax.random.PRNGKey(3000 + i), (n,))
                u = jax.vmap(tab.inverse, in_axes=(None, None, 0))(
                    jnp.asarray(W0), jnp.asarray(p0), unif
                )
                mean_t, u2_t = float(jnp.mean(u)), float(jnp.mean(u**2))
                assert abs(mean_t - mean_q) / mean_q < 0.015, (
                    f"W={W0}, p={p0}: <u> {mean_t:.4f} vs quadrature {mean_q:.4f}"
                )
                assert abs(u2_t - u2_q) / u2_q < 0.015, (
                    f"W={W0}, p={p0}: <u^2> {u2_t:.4f} vs quadrature {u2_q:.4f}"
                )

                if p0 == 0.0:
                    u_iso = jax.vmap(iso.inverse)(jnp.full((n,), W0), unif)
                    mean_i = float(jnp.mean(u_iso))
                    u2_i = float(jnp.mean(u_iso**2))
                    assert abs(mean_t - mean_i) / mean_i < 0.01, (
                        f"W={W0}, p=0: aniso <u> {mean_t:.4f} vs iso table {mean_i:.4f}"
                    )
                    assert abs(u2_t - u2_i) / u2_i < 0.01, (
                        f"W={W0}, p=0: aniso <u^2> {u2_t:.4f} vs iso table {u2_i:.4f}"
                    )
                i += 1

        # Off-g spot check (Task-6 review): g=2.5 at one off-node (W, p) --
        # the main sweep is g=1 only; this guards the g dependence of the
        # tabulated weight x^2 E_gamma(g, W(1-x^2)) T(p^2 W x^2). Same 1.5%
        # gate (reviewer measured <= 0.81% deviation here).
        g2 = 2.5
        tab2 = self._table(W_max=10.0, p_max=10.0, g=g2)
        W0, p0 = 3.3, 1.7  # off any sqrt(W)/asinh(p) grid node
        u_grid = jnp.linspace(0.0, jnp.sqrt(2.0 * W0), 4001)
        wgt = (
            u_grid**2
            * lowered_exponential(jnp.asarray(g2), W0 - u_grid**2 / 2.0)
            * _angle_integral_T(p0**2 * u_grid**2 / 2.0)
        )
        norm = jnp.trapezoid(wgt, u_grid)
        mean_q = float(jnp.trapezoid(u_grid * wgt, u_grid) / norm)
        u2_q = float(jnp.trapezoid(u_grid**2 * wgt, u_grid) / norm)
        unif = jax.random.uniform(jax.random.PRNGKey(3100), (n,))
        u = jax.vmap(tab2.inverse, in_axes=(None, None, 0))(
            jnp.asarray(W0), jnp.asarray(p0), unif
        )
        mean_t, u2_t = float(jnp.mean(u)), float(jnp.mean(u**2))
        assert abs(mean_t - mean_q) / mean_q < 0.015, (
            f"g={g2}, W={W0}, p={p0}: <u> {mean_t:.4f} vs quadrature {mean_q:.4f}"
        )
        assert abs(u2_t - u2_q) / u2_q < 0.015, (
            f"g={g2}, W={W0}, p={p0}: <u^2> {u2_t:.4f} vs quadrature {u2_q:.4f}"
        )

    @pytest.mark.parametrize("g", [0.0, 2.5, 3.5])
    def test_high_g_low_W_rows_normalized(self, g):
        """Rows remain finite, normalized and monotone; the zero-W isotropic
        row agrees with its independent beta CDF. Escape-tail probability can
        be below machine precision, so a penultimate value of one is valid.
        """
        from scipy.special import betainc

        from progenax.profiles.limepy_tables import SpeedCDFTable

        iso = SpeedCDFTable.build(W_max=10.0, g=g, n_W=48, n_x=96)
        tab = self._table(W_max=10.0, p_max=10.0, g=g, n_W=48, n_p=16, n_x=96)
        for name, cdf in (
            ("SpeedCDFTable", np.asarray(iso.cdf)),
            ("AnisoSpeedCDFTable", np.asarray(tab.cdf)),
        ):
            assert np.isfinite(cdf).all(), (
                f"g={g} {name}: non-finite CDF entries "
                f"({np.size(cdf) - np.isfinite(cdf).sum()} of {np.size(cdf)})"
            )
            ends = cdf[..., -1]
            np.testing.assert_array_equal(
                ends,
                1.0,
                err_msg=f"g={g} {name}: CDF row ends range "
                f"[{ends.min():.3e}, {ends.max():.3e}], expected exactly 1.0",
            )
            diffs = np.diff(cdf, axis=-1)
            assert (diffs >= 0.0).all(), (
                f"g={g} {name}: non-monotone CDF rows (min diff {diffs.min():.3e})"
            )
        for table, row in [(iso, iso.cdf[0]), (tab, tab.cdf[0, 0])]:
            expected = betainc(1.5, g + 1.0, np.asarray(table.x_nodes) ** 2)
            np.testing.assert_allclose(row, expected, rtol=1e-5, atol=0.0)

    def test_differentiable(self):
        """grad through the table BUILD (g) and through a drawn-speed
        functional (velocity multiplier and W) are finite; the multiplier
        gradient is nonzero."""
        from progenax.profiles.limepy_tables import AnisoSpeedCDFTable

        W = jnp.linspace(0.3, 9.0, 32)
        p = jnp.linspace(0.0, 8.0, 32)
        unif = jax.random.uniform(jax.random.PRNGKey(11), (32,))
        tab = self._table(n_W=64, n_p=16, n_x=64)

        def mean_speed(scale):
            return jnp.mean(scale * jax.vmap(tab.inverse)(W, p, unif))

        d_scale = jax.grad(mean_speed)(jnp.asarray(1.0))
        assert bool(jnp.isfinite(d_scale)) and float(d_scale) > 0.0

        def mean_speed_g(g):
            t = AnisoSpeedCDFTable.build(
                W_max=10.0, p_max=10.0, g=g, n_W=32, n_p=12, n_x=48
            )
            return jnp.mean(jax.vmap(t.inverse)(W, p, unif))

        d_g = jax.grad(mean_speed_g)(jnp.asarray(1.0))
        assert bool(jnp.isfinite(d_g)), f"d<u>/dg through the build: {d_g}"

        def mean_speed_W(w0):
            return jnp.mean(jax.vmap(tab.inverse, in_axes=(None, 0, 0))(w0, p, unif))

        d_W = jax.grad(mean_speed_W)(jnp.asarray(4.0))
        assert bool(jnp.isfinite(d_W))

    def test_w_zero_draw_is_zero(self):
        """W = 0 (truncation radius) draws u = 0, no NaN, at any p."""
        tab = self._table(n_W=48, n_p=16, n_x=96)
        u0 = jax.vmap(tab.inverse, in_axes=(None, 0, 0))(
            jnp.asarray(0.0),
            jnp.array([0.0, 1.0, 5.0, 9.0]),
            jnp.array([0.0, 0.3, 0.7, 1.0]),
        )
        np.testing.assert_array_equal(np.asarray(u0), 0.0)
        assert bool(jnp.all(jnp.isfinite(u0)))
