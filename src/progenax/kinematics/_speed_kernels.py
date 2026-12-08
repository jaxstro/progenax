# progenax/src/progenax/kinematics/_speed_kernels.py
"""Shared per-star speed-sampling kernels (single physics home).

`_sample_costheta_given_u` (+ its grid resolution `_N_C`) has three consumers
-- `kinematics/limepy_df.py`, `kinematics/michie_df.py`, and the jitted
cluster sampler `cluster/sampling.py` -- so it lives here exactly once
(2026-06-10 review consolidation). It is physics (the Michie/LIMEPY
angular conditional), not a numerics primitive, hence a kinematics module
rather than `progenax.numerics`.

`_ORACLE_BATCH` is the shared `jax.lax.map` chunk size for the quadrature
ORACLE branches (king/limepy/michie `speed_method="quadrature"`): chunking the
per-star vmap bounds the live E_gamma Poisson-sum buffers to
O(batch * n_u * ~91) floats instead of O(N * n_u * ~91) (~11 GB at N=2e4).
Numerical caveat: for N > `_ORACLE_BATCH` the chunked `lax.map` scan may
differ from an eager full-N vmap at the <= 1-ulp level (XLA fuses the two
shapes differently) -- inherent to chunking, and no seed-exact output pins
exist at N > 2048.
"""

import jax
import jax.numpy as jnp
from jaxstro.numerics.sampling import inverse_cdf_draw
from jaxtyping import Array, Float, PRNGKeyArray

_N_C = 128  # cos(theta) grid (anisotropic conditional)
_ORACLE_BATCH = 2048  # lax.map chunk size for the per-star quadrature oracles


def _sample_costheta_given_u_uniform(
    u_ang: Float[Array, ""], u: Float[Array, ""], s: Float[Array, ""], n_c: int
) -> Float[Array, ""]:
    """Anisotropic angular conditional evaluated at explicit uniform draw ``u_ang``."""
    beta_u = s**2 * u**2 / 2.0
    c_grid = jnp.linspace(-1.0, 1.0, n_c)
    w_c = jnp.maximum(jnp.exp(-beta_u * (1.0 - c_grid**2)), 0.0)
    return inverse_cdf_draw(w_c, c_grid, u_ang)


def _sample_costheta_given_u(
    key: PRNGKeyArray, u: Float[Array, ""], s: Float[Array, ""], n_c: int
) -> Float[Array, ""]:
    """Anisotropic angular conditional: sample c = cos(theta) | u with weight
    exp(-(s^2 u^2/2)(1 - c^2)) via differentiable inverse-CDF (s = r/r_a, the
    per-star anisotropy parameter). The fixed-grid conditional step of
    `_sample_speed_angle`, shared with the table-accelerated sampler
    (`AnisoSpeedCDFTable` draws u; the angle uses quadrature -- cheap exp
    arithmetic, no special functions)."""
    return _sample_costheta_given_u_uniform(jax.random.uniform(key), u, s, n_c)


__all__ = [
    "_N_C",
    "_ORACLE_BATCH",
    "_sample_costheta_given_u",
    "_sample_costheta_given_u_uniform",
]
