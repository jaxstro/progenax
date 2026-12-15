"""Sampled Michie catalogues against the exact bin moments and bin covariances.

The bin means of (v_los^2, v_R^2, v_T^2) of sampled stars are compared with the
predicted means using the predicted covariance (<q_i q_j> - <q_i><q_j>)/n from the
fourth moments: a chi^2 with 3 n_bins degrees of freedom. 2026-12-15, four seeds of
1e5 stars: chi^2 = 147 for 132 d.o.f.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics.binned_moments import binned_sky_moments, michie_moment_source
from progenax.kinematics.michie_df import MichieVelocityDF
from progenax.profiles.michie import MichieProfile

pytestmark = pytest.mark.slow  # samples 1e5 Michie stars


def test_sampled_bins_follow_the_predicted_means_and_covariances():
    G, M, N = 0.0044983, 1e5, 100_000
    prof = MichieProfile.from_W0_rc(7.0, 1.0, 6.0)
    edges = np.array(
        [0.0, 0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5, 9.0, 13.0, float(prof.r_t)]
    )
    pred = binned_sky_moments(
        michie_moment_source(prof, M, G, N=float(N)), jnp.asarray(edges)
    )
    kp, kv = jax.random.split(jax.random.PRNGKey(100))
    m = jnp.ones(N)
    x = prof.sample_positions(m, kp)
    v = np.asarray(MichieVelocityDF.from_profile(prof).sample_velocities(x, m, kv, G))
    x = np.asarray(x)
    R = np.hypot(x[:, 0], x[:, 1])
    q_all = np.stack(
        [
            v[:, 2] ** 2,
            ((x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]) / R) ** 2,
            ((x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]) / R) ** 2,
        ],
        axis=1,
    )
    idx = np.digitize(R, edges) - 1
    nb = len(edges) - 1
    counts = np.bincount(idx, minlength=nb)[:nb]
    p = np.asarray(pred.number) / N
    chi2_counts = np.sum((counts - N * p) ** 2 / (N * p))
    chi2 = 0.0
    for b in range(nb):
        q = q_all[idx == b]
        s2, f = np.asarray(pred.second[b]), np.asarray(pred.fourth[b])
        E = np.array([[f[0], f[3], f[4]], [f[3], f[1], f[5]], [f[4], f[5], f[2]]])
        C = (E - np.outer(s2, s2)) / len(q)
        d = q.mean(axis=0) - s2
        chi2 += d @ np.linalg.solve(C, d)
    dof = 3 * nb
    assert abs(chi2 - dof) < 5.0 * np.sqrt(2.0 * dof), chi2
    assert abs(chi2_counts - (nb - 1)) < 5.0 * np.sqrt(2.0 * (nb - 1)), chi2_counts
