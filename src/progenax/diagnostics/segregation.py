# progenax/src/progenax/diagnostics/segregation.py
"""Radial concentration of the massive stars, with a hard selection.

``C = <r>_massive / <r>_all``, radii measured from the centroid of the massive
stars (projected by default). ``C < 1`` means the massive stars are more
concentrated than the cluster as a whole.

The massive set is selected exactly, either by a mass cut or by count (the
``n_massive`` largest). The selection is piecewise constant, so the statistic is
differentiable in the positions with the set held fixed. For a multicomponent
cluster, where a star's mass is set by its component label, the derivative of the
expectation with respect to the component weights and masses comes from the
label-replacement term of :func:`progenax.cluster.rqmc_expectation_and_gradient`;
no smoothing of the cut is involved. For continuous IMF masses select by count
(ranked by mass or by the IMF uniform), which makes the set independent of the IMF
parameters.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

__all__ = ["radial_concentration"]


def radial_concentration(
    positions: Float[Array, "N D"],
    masses: Float[Array, "N"],
    *,
    m_cut: float | None = None,
    n_massive: int | None = None,
    project: bool = True,
) -> Float[Array, ""]:
    """``<r>_massive / <r>_all`` about the massive stars' centroid.

    Exactly one of ``m_cut`` (stars with ``m > m_cut``) or ``n_massive`` (the
    ``n_massive`` most massive; static) selects the massive set.
    """
    if (m_cut is None) == (n_massive is None):
        raise ValueError("give exactly one of m_cut or n_massive")
    x = positions[:, :2] if (project and positions.shape[1] == 3) else positions
    m = jax.lax.stop_gradient(masses)
    if m_cut is not None:
        sel = (m > m_cut).astype(x.dtype)
    else:
        idx = jnp.argsort(-m)[:n_massive]
        sel = jnp.zeros(x.shape[0], x.dtype).at[idx].set(1.0)
    n_sel = jnp.sum(sel)
    center = jnp.sum(sel[:, None] * x, axis=0) / n_sel
    d2 = jnp.sum((x - center) ** 2, axis=1)
    pos = d2 > 0
    r = jnp.where(pos, jnp.sqrt(jnp.where(pos, d2, 1.0)), 0.0)
    return (jnp.sum(sel * r) / n_sel) / jnp.mean(r)
