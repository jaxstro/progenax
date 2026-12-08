"""
JAX-native approximate Q parameter computation.

Provides differentiable, JIT-compatible approximations of the Cartwright & Whitworth
(2004) Q parameter using k-nearest neighbor distances instead of exact MST.

Two implementations:
    q_approx_naive: O(N^2) brute-force for small N (< 2000)
    q_approx_fast: O(N log N) with Morton-based spatial indexing for large N

The approximation:
    Q_exact = m_bar / s_bar
    Q_approx ~ m_bar_knn / s_bar
    where m_bar_knn = (N-1) * mean(d_1NN) / sqrt(N * A)

References:
    Cartwright & Whitworth (2004), MNRAS 348, 589
"""

from __future__ import annotations

from typing import Literal

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = [
    "q_approx_naive",
    "q_approx_fast",
    "q_approx",
    "calibrate_q_approx",
    "DEFAULT_CALIBRATION",
]

# Default calibration factor from calibrate_q_approx(n_samples=100, N_stars=500, seed=42):
# the raw m_bar/s_bar underestimates the EXACT CW04 Q (compute_q_parameter, A=pi R^2
# convention) by ~22% on uniform spheres, so multiply by ~1.287 to correct. Re-fit against
# the current exact oracle (audit S3): the previous 1.375696 predated the A=pi R^2 switch
# and made calibrated q_approx over-read Q_exact by ~+7%. Pinned by
# TestQApproxCalibrationAccuracy (calibrated q_approx must track the exact Q to a few %).
DEFAULT_CALIBRATION: float = 1.287344


def q_approx_naive(
    positions: Float[Array, "N 3"],
    project_to_2d: bool = True,
    calibration: float = DEFAULT_CALIBRATION,
) -> Float[Array, ""]:
    """
    Compute approximate Q parameter using O(N^2) brute-force kNN.

    Suitable for N < 2000 where O(N^2) is acceptable.

    Args:
        positions: Particle positions [N, 3] or [N, 2]
        project_to_2d: Project to xy plane (CW04 methodology)
        calibration: Multiplicative calibration factor

    Returns:
        Q_approx: Approximate Q parameter (scalar)
    """
    # Handle 2D input
    if positions.shape[1] == 2:
        xy = positions
    elif positions.shape[1] == 3:
        xy = positions[:, :2] if project_to_2d else positions
    else:
        raise ValueError(f"positions must be (N, 2) or (N, 3), got {positions.shape}")

    N = xy.shape[0]

    # Degenerate case
    def degenerate_case(_):
        return jnp.array(0.79)

    def normal_case(_):
        # Normalize positions by cluster bounding radius so self-mask and floors
        # are strictly dimensionless and unit-invariant across pc, kpc, AU, and cm.
        u, R_cluster = _normalize_positions(xy)

        # 1. Compute all dimensionless pairwise distances [N, N]
        dist = _safe_distance_matrix(u)

        # 2. Find 1-NN distance (exclude self with a finite upper bound > max(dist))
        off_diag = ~jnp.eye(N, dtype=bool)
        dist_no_self = jnp.where(off_diag, dist, jnp.max(dist) + 1.0)
        nn_dist = jnp.min(dist_no_self, axis=1)  # [N]

        # 3. Approximate MST length: L_MST ~ (N-1) * mean(d_1NN)
        L_approx = (N - 1) * jnp.mean(nn_dist)

        # 4. Cluster geometry (u is already centered with max radius R_cluster)
        A_approx = jnp.pi * R_cluster**2

        # 5. m_bar approximation
        m_bar = L_approx / jnp.sqrt(N * A_approx)

        # 6. s_bar: mean pairwise separation / R_cluster
        triu_mask = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)
        n_pairs = N * (N - 1) // 2
        s_raw = jnp.sum(dist * triu_mask) / n_pairs
        s_bar = s_raw / R_cluster

        # 7. Q = calibration * m_bar / s_bar
        return calibration * m_bar / jnp.maximum(s_bar, 1e-12)

    return jax.lax.cond(N < 3, degenerate_case, normal_case, operand=None)


def q_approx_fast(
    positions: Float[Array, "N 3"],
    project_to_2d: bool = True,
    nbins_per_dim: int = 16,
    calibration: float = DEFAULT_CALIBRATION,
) -> Float[Array, ""]:
    """
    Compute approximate Q parameter using O(N log N) spatial indexing.

    Uses Morton-based spatial binning from jaxstro.spatial for efficient
    k-nearest neighbor computation.

    Args:
        positions: Particle positions [N, 3] or [N, 2]
        project_to_2d: Project to xy plane (CW04 methodology)
        nbins_per_dim: Spatial bins per dimension (16-32 recommended)
        calibration: Multiplicative calibration factor

    Returns:
        Q_approx: Approximate Q parameter (scalar)
    """
    from jaxstro.spatial import (
        approx_knn_candidates,
        assign_particles_to_bins,
        fill_bins,
    )

    # Handle 2D/3D input
    if positions.shape[1] == 2:
        xy = positions
    elif positions.shape[1] == 3:
        xy = positions[:, :2] if project_to_2d else positions
    else:
        raise ValueError("positions must be (N, 2) or (N, 3)")

    N = xy.shape[0]

    # Pre-compute static parameters outside of cond
    Nbins = nbins_per_dim**3
    # Use fixed Bcap (maximum expected particles per bin)
    # For N=5000, nbins=32: 5000/(32^3/8) = ~1.2, so 128 is safe
    Bcap = max(128, int(N // (Nbins // 8) + 1))

    def degenerate_case(_):
        return jnp.array(0.79)

    def normal_case(_):
        u, R_cluster = _normalize_positions(xy)
        if u.shape[1] == 2:
            u_3d = jnp.concatenate([u, jnp.zeros((N, 1), dtype=u.dtype)], axis=1)
        else:
            u_3d = u

        # 1. Build spatial grid on unitless normalized coordinates
        pos_min = u_3d.min(axis=0)
        pos_max = u_3d.max(axis=0)
        L_box = jnp.maximum((pos_max - pos_min).max() * 1.01, 1e-6)
        center = (pos_min + pos_max) / 2

        bin_of = assign_particles_to_bins(
            u_3d, L_box=L_box, Nbins_per_dim=nbins_per_dim, box_center=center
        )

        particle_ids = jnp.arange(N, dtype=jnp.int32)
        bin_members, bin_mask = fill_bins(particle_ids, bin_of, Nbins=Nbins, Bcap=Bcap)

        # 2. Add sentinel position
        pos_with_sentinel = jnp.concatenate(
            [u_3d, jnp.zeros((1, 3), dtype=u.dtype)], axis=0
        )

        # 3. Get kNN candidates
        cand_idx, cand_mask = approx_knn_candidates(
            pos=pos_with_sentinel,
            bin_members=bin_members,
            bin_mask=bin_mask,
            bin_of=bin_of,
            Nbins_per_dim=nbins_per_dim,
            K_target=6,
        )

        # 4. Compute distances in normalized coordinates
        u_sentinel = jnp.concatenate([u, jnp.zeros((1, u.shape[1]), dtype=u.dtype)], axis=0)
        cand_pos = u_sentinel[cand_idx]  # [N, Cand_max, D]
        diff = u[:, None, :] - cand_pos
        cand_sq = jnp.sum(diff**2, axis=-1)
        pos_c = cand_sq > 0.0
        cand_dist = jnp.where(
            pos_c, jnp.sqrt(jnp.where(pos_c, cand_sq, 1.0) + 1e-24), 0.0
        )
        cand_dist = jnp.where(cand_mask, cand_dist, jnp.inf)

        # 5. Find 1-NN distance
        nn_dist = jnp.min(cand_dist, axis=1)

        # 6. Approximate MST length
        L_approx = (N - 1) * jnp.mean(nn_dist)

        # 7. Cluster geometry
        A_approx = jnp.pi * R_cluster**2

        # 8. m_bar
        m_bar = L_approx / jnp.sqrt(N * A_approx)

        # 9. s_bar (subsampled for large N)
        s_bar = _compute_s_bar_subsampled(u, R_cluster, max_pairs=10000)

        return calibration * m_bar / jnp.maximum(s_bar, 1e-12)

    return jax.lax.cond(N < 3, degenerate_case, normal_case, operand=None)


def _compute_s_bar_subsampled(
    xy: Float[Array, "N 2"],
    R_cluster: float,
    max_pairs: int = 10000,
) -> Float[Array, ""]:
    """Compute s_bar with deterministic subsampling for large N."""
    N = xy.shape[0]
    n_pairs = N * (N - 1) // 2

    def exact():
        dist = _safe_distance_matrix(xy)
        triu_mask = jnp.triu(jnp.ones((N, N), dtype=bool), k=1)
        return jnp.sum(dist * triu_mask) / n_pairs / R_cluster

    def subsampled():
        n_sample = max_pairs
        idx_i = jnp.arange(n_sample) % N
        idx_j = (jnp.arange(n_sample) * 7919 + 1) % N
        idx_j = jnp.where(idx_i == idx_j, (idx_j + 1) % N, idx_j)
        diffs = xy[idx_i] - xy[idx_j]
        dist_sq = jnp.sum(diffs**2, axis=-1)
        pos_d = dist_sq > 0.0
        dists = jnp.where(
            pos_d, jnp.sqrt(jnp.where(pos_d, dist_sq, 1.0) + 1e-24), 0.0
        )
        return jnp.mean(dists) / R_cluster

    # n_pairs and max_pairs are STATIC Python ints; a Python if avoids tracing
    # and compiling the O(N^2) exact() branch when subsampling (audit J6 — saves
    # both compile time and the (N,N) allocation for large N).
    if n_pairs <= max_pairs:
        return exact()
    return subsampled()


def _normalize_positions(
    xy: Float[Array, "N D"],
) -> tuple[Float[Array, "N D"], Float[Array, ""]]:
    """Center and scale projected positions by max radius for unit invariance."""
    rel = xy - jnp.mean(xy, axis=0)
    max_r_sq = jnp.max(jnp.sum(rel**2, axis=1))
    positive = max_r_sq > 0.0
    scale = jnp.sqrt(jnp.where(positive, max_r_sq, 1.0))
    return rel / scale, jnp.where(positive, 1.0, 1e-12)


def _safe_distance_matrix(u: Float[Array, "N D"]) -> Float[Array, "N N"]:
    """Pairwise Euclidean distances on dimensionless ``u`` with finite AD at 0."""
    diff = u[:, None, :] - u[None, :, :]
    dist_sq = jnp.sum(diff**2, axis=-1)
    positive = dist_sq > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, dist_sq, 1.0) + 1e-24), 0.0)


def q_approx(
    positions: Float[Array, "N 3"],
    project_to_2d: bool = True,
    method: Literal["auto", "naive", "fast"] = "auto",
    calibration: float = DEFAULT_CALIBRATION,
    **kwargs,
) -> Float[Array, ""]:
    """
    Compute approximate Q parameter with automatic method selection.

    Args:
        positions: Particle positions [N, 3] or [N, 2]
        project_to_2d: Project to xy plane (CW04 methodology)
        method: "auto" (default), "naive", or "fast"
        calibration: Multiplicative calibration factor
        **kwargs: Passed to underlying implementation

    Returns:
        Q_approx: Approximate Q parameter (scalar)
    """
    N = positions.shape[0]

    if method == "naive":
        return q_approx_naive(positions, project_to_2d, calibration)
    elif method == "fast":
        return q_approx_fast(
            positions, project_to_2d, calibration=calibration, **kwargs
        )
    elif method == "auto":
        # N is a STATIC Python int, so a lax.cond would compile BOTH branches
        # every shape (~0.4 s + the fast branch's extra memory). A Python if
        # selects exactly one — identical semantics, half the compile (audit J6).
        if N > 1000:
            return q_approx_fast(
                positions, project_to_2d, calibration=calibration, **kwargs
            )
        return q_approx_naive(positions, project_to_2d, calibration)
    else:
        raise ValueError("method must be 'auto', 'naive', or 'fast'")


def calibrate_q_approx(
    n_samples: int = 100,
    N_stars: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """
    Determine calibration factor by comparing to exact scipy Q.

    Args:
        n_samples: Number of random samples
        N_stars: Particles per sample
        seed: Random seed

    Returns:
        Dictionary with calibration factors and statistics
    """
    import numpy as np

    from progenax.diagnostics.substructure import compute_q_parameter

    Q_exact_list, Q_naive_list, Q_fast_list = [], [], []

    for i in range(n_samples):
        key = jax.random.PRNGKey(seed + i)
        key_r, key_theta, key_phi = jax.random.split(key, 3)

        u = jax.random.uniform(key_r, (N_stars,))
        r = u ** (1 / 3)
        cos_theta = jax.random.uniform(key_theta, (N_stars,), minval=-1.0, maxval=1.0)
        sin_theta = jnp.sqrt(1 - cos_theta**2)
        phi = jax.random.uniform(key_phi, (N_stars,), minval=0.0, maxval=2 * jnp.pi)

        positions = jnp.stack(
            [r * sin_theta * jnp.cos(phi), r * sin_theta * jnp.sin(phi), r * cos_theta],
            axis=1,
        )

        Q_exact_list.append(compute_q_parameter(np.asarray(positions)))
        Q_naive_list.append(float(q_approx_naive(positions, calibration=1.0)))
        Q_fast_list.append(float(q_approx_fast(positions, calibration=1.0)))

    Q_exact = np.array(Q_exact_list)
    Q_naive = np.array(Q_naive_list)
    Q_fast = np.array(Q_fast_list)

    return {
        "calibration_naive": float(np.mean(Q_exact) / np.mean(Q_naive)),
        "calibration_fast": float(np.mean(Q_exact) / np.mean(Q_fast)),
        "correlation_naive": float(np.corrcoef(Q_exact, Q_naive)[0, 1]),
        "correlation_fast": float(np.corrcoef(Q_exact, Q_fast)[0, 1]),
        "rmse_naive": float(np.sqrt(np.mean((Q_exact - Q_naive) ** 2))),
        "n_samples": n_samples,
    }
