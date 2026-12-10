# progenax/src/progenax/kinematics/_speed_kernels.py
"""Shared per-star speed-sampling kernels (single physics home).

`_sample_costheta_given_u` (exact inverse of its closed-form CDF) has three consumers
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
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float, PRNGKeyArray

from progenax.profiles.michie import _DAWSON_RATIO_SERIES

_ORACLE_BATCH = 2048  # lax.map chunk size for the per-star quadrature oracles


def _dawson_ratio_sq(y):
    """R(y) = F(sqrt y)/sqrt y for y >= 0 (F = Dawson's function), even in sqrt y.

    Maclaurin series in y below y = 1 (exact value and derivative at y = 0, where
    the quotient is 0/0), the quotient above. 4e-16 against 40 digits (limepy.T).
    """
    small = y < 1.0
    series = jnp.polyval(_DAWSON_RATIO_SERIES, jnp.where(small, y, 0.0))
    root = jnp.sqrt(jnp.where(small, 1.0, y))
    return jnp.where(small, series, jax.scipy.special.dawsn(root) / root)


def _costheta_cdf(c, beta):
    """CDF of c = cos(theta) on [-1, 1] for the weight exp(-beta (1 - c^2)).

    int_0^c exp(-beta (1 - t^2)) dt = c exp(-beta (1 - c^2)) R(beta c^2), and the
    half-range normaliser is R(beta), so F(c) = [1 + c exp(-beta(1-c^2))
    R(beta c^2)/R(beta)] / 2: exactly 0 at c = -1 and 1 at c = 1, uniform at beta = 0.
    """
    return 0.5 * (
        1.0
        + c * jnp.exp(-beta * (1.0 - c * c)) * _dawson_ratio_sq(beta * c * c)
        / _dawson_ratio_sq(beta)
    )


def _costheta_pdf(c, beta):
    return 0.5 * jnp.exp(-beta * (1.0 - c * c)) / _dawson_ratio_sq(beta)


def _sample_costheta_given_u_uniform(
    u_ang: Float[Array, ""], u: Float[Array, ""], s: Float[Array, ""]
) -> Float[Array, ""]:
    """Anisotropic angular conditional c = cos(theta) | u at the uniform ``u_ang``.

    Weight exp(-(s^2 u^2/2)(1 - c^2)) (s = r/r_a, u the unit speed), whose CDF is
    closed form in Dawson's function (``_costheta_cdf``); the certified root inverts
    it to a few ulp with the implicit derivative in u and s. Replaces the former
    128-point cos(theta) table (2026-12-10).
    """
    beta = s**2 * u**2 / 2.0
    return certified_ppf(
        _costheta_cdf, beta, u_ang, -1.0, 1.0, pdf=_costheta_pdf, x0=2.0 * u_ang - 1.0
    )


def _sample_costheta_given_u(
    key: PRNGKeyArray, u: Float[Array, ""], s: Float[Array, ""]
) -> Float[Array, ""]:
    """Anisotropic angular conditional: sample c = cos(theta) | u with weight
    exp(-(s^2 u^2/2)(1 - c^2)) (s = r/r_a, the per-star anisotropy parameter)
    by exact inversion of its closed-form CDF."""
    return _sample_costheta_given_u_uniform(jax.random.uniform(key), u, s)


__all__ = [
    "_ORACLE_BATCH",
    "_sample_costheta_given_u",
    "_sample_costheta_given_u_uniform",
]
