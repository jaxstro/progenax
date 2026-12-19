"""Allison et al. (2009) Lambda_MSR (Eq.1) versus the numpy and JAX production estimators."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.registry import load_source

from progenax.diagnostics.mass_segregation import compute_lambda_msr
from progenax.diagnostics.mst import lambda_msr
from progenax.registry import registry_root

from ._helpers import equation, value

SRC = "allison2009mst"


def _prim_length(x):
    """Independent MST length (Prim, O(n^2) numpy)."""
    n = len(x)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    inside = np.zeros(n, bool)
    inside[0] = True
    best = d[0].copy()
    total = 0.0
    for _ in range(n - 1):
        j = np.argmin(np.where(inside, np.inf, best))
        total += best[j]
        inside[j] = True
        best = np.minimum(best, d[j])
    return total


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.pdf_sha256.startswith("44dc26e8") and s.verification == "cross-verified"
    assert (
        "L99" in s.source_version
    )  # the ApJL paper is a different, non-defining paper


def test_definition_values():
    lam = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR")
    err = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR-ERROR")
    assert value(lam, lnorm_al=6.0, lmassive_al=2.0) == 3.0  # segregated
    assert value(lam, lnorm_al=2.0, lmassive_al=2.0) == 1.0  # indistinguishable
    assert value(lam, lnorm_al=1.0, lmassive_al=2.0) == 0.5  # inverse segregation
    assert abs(value(err, signorm_al=0.3, lmassive_al=1.5) - 0.2) < 1e-15


def _cluster(seed, segregated):
    rng = np.random.default_rng(seed)
    n = 400
    pos = rng.normal(size=(n, 3))
    masses = rng.pareto(1.3, n) + 0.1
    if segregated:  # put the heaviest 20 stars in the core, as in the paper's Sect. 4.2 construction
        heavy = np.argsort(-masses)[:20]
        pos[heavy] *= 0.15
    return pos, masses


def test_numpy_production_matches_registered_ratio_and_dispersion():
    lam = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR")
    err = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR-ERROR")
    pos, masses = _cluster(1, segregated=True)
    N, Nm, nrand, seed = len(masses), 15, 60, 42
    got_l, got_e = compute_lambda_msr(
        pos, masses, N_massive=Nm, N_random_samples=nrand, seed=seed
    )
    rng = np.random.default_rng(seed)
    l_massive = _prim_length(pos[np.argsort(-masses)[:Nm]])
    l_rand = np.array(
        [_prim_length(pos[rng.choice(N, size=Nm, replace=False)]) for _ in range(nrand)]
    )
    ref_l = value(lam, lnorm_al=float(l_rand.mean()), lmassive_al=l_massive)
    ref_e = value(err, signorm_al=float(l_rand.std(ddof=0)), lmassive_al=l_massive)
    np.testing.assert_allclose(got_l, ref_l, rtol=1e-12)
    np.testing.assert_allclose(got_e, ref_e, rtol=1e-12)  # numpy: ddof=0
    assert got_l > 1.5  # segregated cluster
    unseg_l, _ = compute_lambda_msr(
        *_cluster(1, False), N_massive=Nm, N_random_samples=nrand, seed=seed
    )
    assert (
        0.5 < unseg_l < 1.7
    )  # not segregated: consistent with 1 within the single-set scatter


def test_jax_production_matches_registered_ratio_with_ddof1_dispersion():
    lam = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR")
    err = equation(SRC, "EQ-ALLISON2009-LAMBDA-MSR-ERROR")
    pos, masses = _cluster(2, segregated=True)
    N, Nm, nrand = len(masses), 12, 40
    key = jax.random.PRNGKey(5)
    out = lambda_msr(jnp.asarray(pos), jnp.asarray(masses), Nm, key, n_random=nrand)
    keys = jax.random.split(key, nrand)
    subsets = np.asarray(
        jax.vmap(lambda k: jax.random.choice(k, N, (Nm,), replace=False))(keys)
    )
    l_massive = _prim_length(pos[np.argsort(-masses)[:Nm]])
    l_rand = np.array([_prim_length(pos[s]) for s in subsets])
    np.testing.assert_allclose(
        float(out["lambda"]),
        value(lam, lnorm_al=float(l_rand.mean()), lmassive_al=l_massive),
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        float(out["sigma"]),
        value(err, signorm_al=float(l_rand.std(ddof=1)), lmassive_al=l_massive),
        rtol=1e-10,
    )
    # the registered departure: numpy ddof=0 versus JAX ddof=1 differ by sqrt(n/(n-1))
    assert (
        abs(l_rand.std(ddof=1) / l_rand.std(ddof=0) - np.sqrt(nrand / (nrand - 1)))
        < 1e-12
    )


def test_numpy_reference_raises_when_the_massive_stars_coincide():
    """A massive set of zero MST length has no Lambda_MSR; the reference must say so,
    not report 'no segregation'."""
    rng = np.random.default_rng(0)
    positions = rng.normal(size=(50, 3))
    masses = np.ones(50)
    masses[:5] = 10.0
    positions[:5] = positions[0]
    with pytest.raises(ValueError, match="coincide"):
        compute_lambda_msr(positions, masses, N_massive=5, N_random_samples=10, seed=0)
