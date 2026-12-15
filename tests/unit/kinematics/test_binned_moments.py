"""Exact velocity moments of the stars in on-sky annuli (binned_moments)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics.binned_moments import (
    binned_sky_moments,
    jeans_moment_source,
    michie_moment_source,
)
from progenax.kinematics.dispersion import project_dispersion
from progenax.kinematics.projection import LoweredKernel
from progenax.profiles import KingProfile
from progenax.profiles.michie import MichieProfile, michie_fourth_moments

G = 0.0044983  # pc (km/s)^2 / Msun
M = 1.0e5

# 30-digit nested quadrature of the Michie DF (speed, then direction cosine),
# scratch computation 2026-12-15 (mpmath, dps = 30).
_REFERENCE = {
    (7.0, 0.5): (2.722207819821983658, 1.4829977963766380731, 4.836868606331091173),
    (3.0, 2.0): (1.4306941622397297855, 0.27941281951318282593, 0.29765628500102202826),
    (1e-3, 1.0): (
        1.9047618371046960755e-7,
        1.2696103800308052513e-7,
        5.0775182833428397461e-7,
    ),
}


@pytest.mark.parametrize("W,s", list(_REFERENCE))
def test_michie_fourth_moments_match_high_precision_quadrature(W, s):
    got = np.array([float(v) for v in michie_fourth_moments(W, s)])
    np.testing.assert_allclose(got, _REFERENCE[(W, s)], rtol=1e-14)


@pytest.mark.parametrize("W", [0.3, 3.0, 9.0])
def test_isotropic_fourth_moment_is_the_lowered_kernel_identity(W):
    """s = 0: <v_x^4> nu = 3 (2 pi)^(3/2) K_(7/2)(Psi); with <u_r^2 u_t^2> =
    2/3 <u_r^4> and <u_t^4> = 8/3 <u_r^4> from isotropy."""
    k = LoweredKernel(jnp.asarray(1.0), jnp.asarray(1.0))
    a4, ab, b4 = (float(v) for v in michie_fourth_moments(W, 0.0))
    ref = float(3.0 * k(3.5, W) / k(1.5, W))
    np.testing.assert_allclose([a4, 1.5 * ab, 0.375 * b4], ref, rtol=1e-14)


EDGES = jnp.array([0.0, 0.5, 2.0, 8.0, 30.0])


def test_michie_without_anisotropy_matches_the_king_jeans_bins():
    """Two independent routes to the same isotropic King bins: the Michie DF's own
    moments at r_a = 1e9 r_c and the Jeans equation of the King profile."""
    king = KingProfile.from_W0_rc(7.0, 1.0)
    edges = EDGES.at[-1].set(king.r_t)
    bm = binned_sky_moments(
        michie_moment_source(MichieProfile.from_W0_rc(7.0, 1.0, 1e9), M, G, N=1e3),
        edges,
    )
    bj = binned_sky_moments(jeans_moment_source(king, None, M, G, N=1e3), edges)
    np.testing.assert_allclose(float(bm.number.sum()), 1e3, rtol=1e-9)
    np.testing.assert_allclose(bm.number, bj.number, rtol=1e-9)
    np.testing.assert_allclose(bm.second, bj.second, rtol=1e-9)
    f = np.asarray(bm.fourth)
    # isotropic: all three channels share <v^4>; every cross moment is <v^4>/3
    np.testing.assert_allclose(f[:, 1:3], f[:, [0, 0]], rtol=1e-13)
    np.testing.assert_allclose(3.0 * f[:, 3:], f[:, [0, 0, 0]], rtol=1e-13)


def test_osipkov_merritt_bins_match_the_integrated_point_projection():
    """Bin means against the point projection (Binney & Mamon 1982; Strigari+2007
    kernels) integrated over each annulus with weight 2 pi R Sigma."""
    king = KingProfile.from_W0_rc(7.0, 1.0)
    r_a = 3.0
    edges = jnp.array([0.5, 2.0, 8.0])
    b = binned_sky_moments(jeans_moment_source(king, r_a, M, G), edges)
    x, w = np.polynomial.legendre.leggauss(48)
    for i in range(2):
        lo, hi = float(edges[i]), float(edges[i + 1])
        R = 0.5 * (hi - lo) * (x + 1.0) + lo
        pd = project_dispersion(king, r_a, R, M, G)
        wt = w * R * np.asarray(pd.Sigma)
        ref = [
            np.sum(wt * np.asarray(c) ** 2) / np.sum(wt)
            for c in (pd.sigma_los, pd.sigma_pm_r, pd.sigma_pm_t)
        ]
        np.testing.assert_allclose(b.second[i], ref, rtol=1e-9)


def test_bin_moments_reverse_mode_matches_central_difference():
    edges = jnp.array([0.0, 1.0, 4.0])

    def f(r_a):
        prof = MichieProfile.from_W0_rc(7.0, 1.0, r_a)
        b = binned_sky_moments(michie_moment_source(prof, M, G, N=1e3), edges)
        return jnp.concatenate([b.number, b.second.ravel(), b.fourth.ravel()])

    r_a, h = 6.0, 6e-4
    g = jax.jacrev(f)(r_a)
    fd = (-f(r_a + 2 * h) + 8 * f(r_a + h) - 8 * f(r_a - h) + f(r_a - 2 * h)) / (12 * h)
    scale = np.abs(np.asarray(f(r_a))) / r_a
    assert np.max(np.abs(np.asarray(g - fd)) / scale) < 1e-6
