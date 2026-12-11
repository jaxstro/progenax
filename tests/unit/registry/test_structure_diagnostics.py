"""Local diagnostics relations (progenaxstructurediag) versus production."""

import jax
import jax.numpy as jnp
import numpy as np

from progenax.diagnostics.mst import lambda_msr
from progenax.diagnostics.segregation import radial_concentration

from ._helpers import equation, value

LOCAL = "progenaxstructurediag"


def test_radial_concentration_matches_registered_ratio():
    eq = equation(LOCAL, "EQ-PROGENAX-RADIAL-CONCENTRATION")
    rng = np.random.default_rng(6)
    x = rng.normal(size=(300, 3))
    m = rng.pareto(1.3, 300) + 0.1
    got = float(radial_concentration(jnp.asarray(x), jnp.asarray(m), n_massive=25))
    xy = x[:, :2]
    sel = np.argsort(-m)[:25]
    c = xy[sel].mean(0)
    r = np.linalg.norm(xy - c, axis=1)
    ref = value(eq, rmass_sd=float(r[sel].mean()), rall_sd=float(r.mean()))
    np.testing.assert_allclose(got, ref, rtol=1e-12)
    # a hard mass cut selects the same star set
    cut = np.sort(m)[-25] - 1e-12
    np.testing.assert_allclose(
        float(radial_concentration(jnp.asarray(x), jnp.asarray(m), m_cut=cut)),
        got,
        rtol=1e-12,
    )


def test_radial_concentration_is_below_one_for_core_concentrated_massive_stars_and_not_a_null_one():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 3))
    m = rng.random(500)
    heavy = np.argsort(-m)[:30]
    seg = x.copy()
    seg[heavy] *= 0.2
    c_seg = float(radial_concentration(jnp.asarray(seg), jnp.asarray(m), n_massive=30))
    c_null = float(radial_concentration(jnp.asarray(x), jnp.asarray(m), n_massive=30))
    assert c_seg < 0.5 and c_seg < c_null
    assert 0.9 < c_null < 1.1  # near, but not exactly, 1 for a random subset


def test_lambda_msr_mc_stderr_matches_registered_relation():
    eq = equation(LOCAL, "EQ-PROGENAX-LAMBDA-MSR-MCSTDERR")
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 3))
    m = rng.random(200)
    nrand = 64
    out = lambda_msr(
        jnp.asarray(x), jnp.asarray(m), 10, jax.random.PRNGKey(0), n_random=nrand
    )
    ref = value(eq, signorm_al=float(out["sigma"]), lmassive_al=1.0, nrand_al=nrand)
    np.testing.assert_allclose(float(out["mc_stderr"]), ref, rtol=1e-12)
