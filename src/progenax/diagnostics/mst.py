# progenax/src/progenax/diagnostics/mst.py
"""Exact minimum-spanning-tree statistics in JAX, with exact derivatives.

The MST edge set is a piecewise-constant function of the positions: it changes
only where two candidate edges have equal length, a set of measure zero. Away
from those ties the tree length ``L = sum_{(a,b) in MST} |x_a - x_b|`` is a sum of
smooth edge lengths over a fixed edge set, so its derivative is the sum of the
edge-length derivatives. The edge set is found in a forward pass with no
derivative (Prim's algorithm, O(N^2) work, O(N) memory); the length is then
summed over the fixed edges, so reverse mode stores O(N), not an N x N matrix.
``L`` is Lipschitz in the positions, so expectations over a cluster draw are
differentiable and the pathwise derivative is unbiased.

Statistics:
    ``mst_length``       total MST length (any dimension).
    ``q_parameter``      Cartwright & Whitworth (2004) Q = m_bar / s_bar.
    ``lambda_msr``       Allison et al. (2009) Lambda_MSR = <l_norm> / l_massive.

References (held PDFs, brain library):
    Cartwright & Whitworth 2004, MNRAS 348, 589 (``cartwright2004structure.pdf``):
        Sec. 3.2, R_cluster = distance from the mean position to the furthest star;
        Sec. 3.3, s_bar = mean separation / R_cluster;
        Sec. 4.1, m_bar = (L_MST / (N - 1)) / ((N A)^{1/2} / (N - 1)) = L_MST / (N A)^{1/2},
        A "the area of the cluster"; Eq. 6, Q = m_bar / s_bar. Table 1 is computed
        on 2D (projected) positions.
    Allison et al. 2009, MNRAS 395, 1449 (``allison2009mst.pdf``): Sec. 3.2, Eq. 1,
        Lambda_MSR = <l_norm> / l_massive +- sigma_norm / l_massive, with <l_norm>
        the mean MST length of random sets of N_MST stars.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

__all__ = ["mst_edges", "mst_length", "q_parameter", "lambda_msr"]


def _norm(d: Float[Array, "... D"]) -> Float[Array, "..."]:
    """Euclidean norm with the zero subgradient at coincident points."""
    s = jnp.sum(d**2, axis=-1)
    pos = s > 0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, s, 1.0)), 0.0)


def mst_edges(x: Float[Array, "N D"]) -> Int[Array, "N-1 2"]:
    """Edges ``(parent, child)`` of the Euclidean MST by Prim's algorithm.

    No derivative flows through this function. O(N^2) time, O(N) memory: each
    step computes one row of squared distances.
    """
    x = jax.lax.stop_gradient(x)
    n = x.shape[0]
    big = jnp.asarray(jnp.inf, x.dtype)

    def row(j):
        return jnp.sum((x - x[j]) ** 2, axis=1)

    in_tree = jnp.zeros(n, bool).at[0].set(True)
    best = row(0)
    parent = jnp.zeros(n, jnp.int32)

    def step(carry, _):
        in_tree, best, parent = carry
        j = jnp.argmin(jnp.where(in_tree, big, best)).astype(jnp.int32)
        edge = jnp.stack([parent[j], j])
        in_tree = in_tree.at[j].set(True)
        d = row(j)
        closer = d < best
        best = jnp.where(closer, d, best)
        parent = jnp.where(closer, j, parent)
        return (in_tree, best, parent), edge

    _, edges = jax.lax.scan(step, (in_tree, best, parent), None, length=n - 1)
    return edges


def mst_length(x: Float[Array, "N D"]) -> Float[Array, ""]:
    """Total Euclidean MST length, differentiable in ``x`` away from ties."""
    e = mst_edges(x)
    return jnp.sum(_norm(x[e[:, 0]] - x[e[:, 1]]))


@jax.custom_vjp
def _mean_pairwise_separation(x: Float[Array, "N D"]) -> Float[Array, ""]:
    """Mean separation over ordered pairs ``i != j``, O(N) memory in both passes."""
    n = x.shape[0]
    total = jnp.sum(jax.lax.map(lambda xi: jnp.sum(_norm(x - xi)), x, batch_size=256))
    return total / (n * (n - 1))


def _mps_fwd(x):
    return _mean_pairwise_separation(x), x


def _mps_bwd(x, ct):
    # d/dx_i of (1/(n(n-1))) sum_{i != j} |x_i - x_j| = (2/(n(n-1))) sum_j unit(x_i - x_j)
    n = x.shape[0]

    def unit_sum(xi):
        d = xi - x
        r = _norm(d)
        return jnp.sum(jnp.where(r[:, None] > 0, d / jnp.where(r > 0, r, 1.0)[:, None], 0.0), 0)

    g = jax.lax.map(unit_sum, x, batch_size=256)
    return (ct * 2.0 / (n * (n - 1)) * g,)


_mean_pairwise_separation.defvjp(_mps_fwd, _mps_bwd)


def q_parameter(
    positions: Float[Array, "N D"], *, project: bool = True
) -> Float[Array, ""]:
    """Cartwright & Whitworth (2004) Q = m_bar / s_bar, exact MST.

    Args:
        positions: ``(N, 2)`` or ``(N, 3)``.
        project: For 3D input, use the projected ``(x, y)`` positions, which is
            the CW04 convention and the one their Table 1 values refer to. With
            ``project=False`` the statistic is computed in 3D with the same
            Beardwood-Halton-Hammersley normalization, ``m_bar = L / (N^{2/3}
            V^{1/3})`` and ``V = 4 pi R^3 / 3``; it has no published reference values.

    The cluster area is ``A = pi R_cluster^2`` (CW04 call A "the area of the
    cluster"; with this reading the estimator reproduces their radial Table 1
    entries, see the tests).
    """
    x = positions[:, :2] if (project and positions.shape[1] == 3) else positions
    n, dim = x.shape
    rel = x - jnp.mean(x, axis=0)
    r_cluster = jnp.max(_norm(rel))
    s_bar = _mean_pairwise_separation(x) / r_cluster
    length = mst_length(x)
    if dim == 2:
        m_bar = length / jnp.sqrt(n * jnp.pi * r_cluster**2)
    elif dim == 3:
        m_bar = length / (n ** (2 / 3) * (4 * jnp.pi * r_cluster**3 / 3) ** (1 / 3))
    else:
        raise ValueError("positions must be (N, 2) or (N, 3)")
    return m_bar / s_bar


def lambda_msr(
    positions: Float[Array, "N D"],
    rank_key: Float[Array, "N"],
    n_mst: int,
    key: jax.Array,
    *,
    n_random: int = 500,
    project: bool = False,
):
    """Allison et al. (2009) mass segregation ratio, exact MSTs.

    Args:
        positions: ``(N, 2)`` or ``(N, 3)``.
        rank_key: Quantity ranking the stars; the ``n_mst`` largest form the
            massive set. Pass the stellar masses, or the IMF uniforms (same order
            for a monotone IMF quantile, and independent of the IMF parameters).
            The selection carries no derivative.
        n_mst: Size of the massive set and of every random set (static).
        key: Fixed key for the random sets (common random numbers across
            parameter values; the sets are fixed, so the result is differentiable
            in the positions).
        n_random: Random sets; Allison et al. suggest 500-1000 at small ``n_mst``.
        project: Use projected ``(x, y)`` positions (Allison et al. Fig. 4 is 2D).

    Returns:
        dict with ``lambda`` = <l_norm>/l_massive, ``sigma`` = sigma_norm/l_massive
        (Allison et al. Eq. 1: the spread of single random sets), and
        ``mc_stderr`` = sigma / sqrt(n_random), the Monte Carlo error of ``lambda``
        from the finite number of random sets.
    """
    x = positions[:, :2] if (project and positions.shape[1] == 3) else positions
    n = x.shape[0]
    massive = jnp.argsort(-jax.lax.stop_gradient(rank_key))[:n_mst]
    l_massive = mst_length(x[massive])
    keys = jax.random.split(key, n_random)
    subsets = jax.vmap(lambda k: jax.random.choice(k, n, (n_mst,), replace=False))(keys)
    l_rand = jax.lax.map(lambda idx: mst_length(x[idx]), subsets, batch_size=64)
    mean = jnp.mean(l_rand)
    sigma = jnp.std(l_rand, ddof=1)
    return {
        "lambda": mean / l_massive,
        "sigma": sigma / l_massive,
        "mc_stderr": sigma / l_massive / jnp.sqrt(n_random),
    }
