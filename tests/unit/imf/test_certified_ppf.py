"""Certified inverse CDF for every IMF that inverts its CDF numerically.

The quantile must satisfy F(m) = u to the CDF's rounding level at every u,
including the Chabrier lognormal / power-law join, and its derivatives must be
the implicit-function ones: dm/du = 1/f(m), and dm/dalpha matching a central
difference whose error falls as h^2.
"""

import jax
import jax.numpy as jnp
import pytest

from progenax.imf import ChabrierIMF, Schechter, TaperedPowerLaw

U = jnp.array([1e-12, 1e-6, 0.01, 0.3, 0.5, 0.9, 0.99, 1 - 1e-6, 1 - 1e-12])

IMFS = [ChabrierIMF(), TaperedPowerLaw(), Schechter()]
IDS = ["chabrier", "tapered", "schechter"]


def _join_u(imf):
    if isinstance(imf, ChabrierIMF):
        I_ln, _, Z = imf._compute_normalization()
        return jnp.array([I_ln / Z])
    return jnp.zeros((0,))


@pytest.mark.parametrize("imf", IMFS, ids=IDS)
def test_residual_at_cdf_rounding_level(imf):
    u = jnp.concatenate([U, _join_u(imf)])
    m = imf.ppf(u)
    assert jnp.all(jnp.isfinite(m))
    assert jnp.all((m >= imf.m_min) & (m <= imf.m_max))
    resid = jnp.abs(imf.cdf(m) - u)
    # A converged quantile leaves only the CDF's own rounding, O(eps).
    assert jnp.all(resid <= 32 * jnp.finfo(jnp.float64).eps), resid


@pytest.mark.parametrize("imf", IMFS, ids=IDS)
def test_dm_du_is_inverse_density(imf):
    u = jnp.concatenate([U[1:-1], _join_u(imf)])
    m = imf.ppf(u)
    dm_du = jax.vmap(jax.grad(lambda ui: imf.ppf(ui)))(u)
    inv_f = 1.0 / jnp.exp(imf.logpdf(m))
    assert jnp.allclose(dm_du, inv_f, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("imf", IMFS, ids=IDS)
def test_dm_dalpha_matches_central_difference(imf):
    u = jnp.array([0.05, 0.5, 0.95])
    a0 = imf.alpha

    def m_of(alpha):
        return jax.tree_util.tree_map(lambda x: x, imf).__class__(
            **{**{k: getattr(imf, k) for k in imf.__dataclass_fields__}, "alpha": alpha}
        ).ppf(u)

    ad = jax.jacfwd(m_of)(a0)
    errs = []
    for h in (1e-3, 5e-4):
        fd = (m_of(a0 + h) - m_of(a0 - h)) / (2 * h)
        errs.append(jnp.max(jnp.abs(fd - ad) / jnp.abs(ad)))
    # Second-order convergence of the difference to the implicit derivative.
    assert errs[1] < 0.3 * errs[0] or errs[1] < 1e-9, errs
