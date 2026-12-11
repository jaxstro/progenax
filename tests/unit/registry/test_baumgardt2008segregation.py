"""Baumgardt, De Marchi and Kroupa (2008) Appendix recipe versus production energy_sorted_segregation.

Production departs from the paper (deterministic bin-centre target, isotonic rounding, caller-sized
pool); the departures are registered in progenaxmasssegregation and tested here against the code.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.registry import load_source

from progenax.cluster.mass_segregation import energy_sorted_segregation
from progenax.registry import registry_root

from ._helpers import equation, fn

PAPER = "baumgardt2008segregation"
LOCAL = "progenaxmasssegregation"


def test_pinned():
    s = load_source(registry_root(), PAPER).source
    assert s.pdf_sha256.startswith("2478e57c") and s.verification == "cross-verified"
    assert load_source(registry_root(), LOCAL).source.verification == "self-verified"
    b = load_source(registry_root(), PAPER)
    assert b.equations["EQ-BAUMGARDT2008-RECIPE"].representation == "algorithmic"


def test_orbit_array_size_gives_one_entry_for_the_lowest_mass_star():
    """N'=N<m>/m_Low makes the cumulative-mass bin of the lightest star exactly one entry wide."""
    n_eq = equation(PAPER, "EQ-BAUMGARDT2008-ORBIT-ARRAY-SIZE")
    up = equation(PAPER, "EQ-BAUMGARDT2008-BIN-UPPER")
    lo = equation(PAPER, "EQ-BAUMGARDT2008-BIN-LOWER")
    rng = np.random.default_rng(3)
    m = np.sort(rng.pareto(1.35, 300) * 0.1 + 0.1)[::-1]  # descending
    N = len(m)
    Nprime = fn(n_eq, "Nstars_bg", "mmean_bg", "mlow_bg")(N, m.mean(), m[-1])
    cum = np.cumsum(m) / m.sum()
    width = fn(up, "Nprime_bg", "Mcum_bg")(Nprime, cum[-1]) - fn(
        lo, "Nprime_bg", "Mcumprev_bg"
    )(Nprime, cum[-2])
    np.testing.assert_allclose(float(width), 1.0, rtol=1e-12)
    # every other bin is wider (the lightest star has the narrowest bin in a descending array)
    widths = Nprime * np.diff(np.concatenate([[0.0], cum]))
    assert widths.min() >= 1.0 - 1e-12


def _pool(N_pool, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(N_pool, 3))
    vel = rng.normal(size=(N_pool, 3)) * 0.5
    return jnp.asarray(pos), jnp.asarray(vel)


def _phi(x):
    return -1.0 / jnp.sqrt(jnp.sum(x**2, axis=1) + 1.0)


def _expected_indices(masses, N_pool):
    """Orbit index per ORIGINAL star from the registered local relations."""
    tgt = equation(LOCAL, "EQ-PROGENAX-SEGREGATION-BIN-CENTRE-TARGET")
    iso = equation(LOCAL, "EQ-PROGENAX-SEGREGATION-ISOTONIC-INDEX")
    f_t = fn(tgt, "Npool_ms", "Mcumprev_bg", "Mcum_bg")
    f_i = fn(iso, "idxprev_ms", "tgt_ms", "Npool_ms", "Nstars_bg", "irank_ms")
    N = len(masses)
    order = np.argsort(-masses)
    cum = np.cumsum(masses[order]) / masses.sum()
    prev = np.concatenate([[0.0], cum[:-1]])
    idx = np.empty(N, dtype=int)
    last = -1
    for i in range(N):
        t = int(np.floor(float(f_t(N_pool, prev[i], cum[i]))))
        last = int(f_i(last, t, N_pool, N, i))
        idx[i] = last
    out = np.empty(N, dtype=int)
    out[order] = idx
    return out, idx


def _run(masses, N_pool, seed=0):
    pos, vel = _pool(N_pool, seed)
    m_out, p, v = energy_sorted_segregation(
        jax.random.PRNGKey(0), jnp.asarray(masses), pos, vel, _phi
    )
    e = 0.5 * np.sum(np.asarray(vel) ** 2, axis=1) + np.asarray(_phi(pos))
    order = np.argsort(e)
    return (
        np.asarray(m_out),
        np.asarray(p),
        np.asarray(v),
        np.asarray(pos)[order],
        np.asarray(vel)[order],
    )


def test_production_matches_registered_bin_centre_and_isotonic_rule_large_pool():
    rng = np.random.default_rng(11)
    N = 120
    masses = rng.uniform(0.2, 5.0, N)
    N_pool = 50 * N
    expect_idx, rank_idx = _expected_indices(masses, N_pool)
    _, p, v, sp_, sv = _run(masses, N_pool)
    np.testing.assert_array_equal(p, sp_[expect_idx])
    np.testing.assert_array_equal(v, sv[expect_idx])
    # large pool: the isotonic device is inactive, the targets are returned unchanged
    tgt = equation(LOCAL, "EQ-PROGENAX-SEGREGATION-BIN-CENTRE-TARGET")
    f_t = fn(tgt, "Npool_ms", "Mcumprev_bg", "Mcum_bg")
    order = np.argsort(-masses)
    cum = np.cumsum(masses[order]) / masses.sum()
    prev = np.concatenate([[0.0], cum[:-1]])
    raw = np.array([int(np.floor(float(f_t(N_pool, a, b)))) for a, b in zip(prev, cum)])
    np.testing.assert_array_equal(rank_idx, raw)
    # heaviest star on the most bound region of the pool, lightest on the least bound
    assert rank_idx[0] < rank_idx[-1] and np.all(np.diff(rank_idx) > 0)


def test_production_matches_registered_isotonic_rule_when_it_binds():
    """Steep spectrum and a pool only slightly above N: the running max and the clamp are active."""
    rng = np.random.default_rng(5)
    N = 100
    masses = 0.1 + rng.pareto(1.3, N) * 0.1
    N_pool = N + 7
    expect_idx, rank_idx = _expected_indices(masses, N_pool)
    _, p, v, sp_, sv = _run(masses, N_pool)
    np.testing.assert_array_equal(p, sp_[expect_idx])
    assert len(set(rank_idx.tolist())) == N  # every star gets a distinct orbit
    assert rank_idx.min() >= 0 and rank_idx.max() <= N_pool - 1
    # the raw bin-centre targets alone WOULD collide here, which is why production needs the device
    tgt = equation(LOCAL, "EQ-PROGENAX-SEGREGATION-BIN-CENTRE-TARGET")
    f_t = fn(tgt, "Npool_ms", "Mcumprev_bg", "Mcum_bg")
    order = np.argsort(-masses)
    cum = np.cumsum(masses[order]) / masses.sum()
    prev = np.concatenate([[0.0], cum[:-1]])
    raw = [int(np.floor(float(f_t(N_pool, a, b)))) for a, b in zip(prev, cum)]
    assert len(set(raw)) < N


def test_production_ignores_the_key_and_is_deterministic_unlike_the_paper_recipe():
    rng = np.random.default_rng(2)
    masses = rng.uniform(0.2, 5.0, 50)
    pos, vel = _pool(400)
    a = energy_sorted_segregation(
        jax.random.PRNGKey(0), jnp.asarray(masses), pos, vel, _phi
    )
    b = energy_sorted_segregation(
        jax.random.PRNGKey(99), jnp.asarray(masses), pos, vel, _phi
    )
    np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]))


def test_pool_size_departure_from_the_paper_n_prime():
    """Production accepts a pool far below the paper's N'=N<m>/m_Low (only N_pool>=N is required)."""
    n_eq = equation(PAPER, "EQ-BAUMGARDT2008-ORBIT-ARRAY-SIZE")
    rng = np.random.default_rng(4)
    masses = 0.1 + rng.pareto(1.3, 100) * 0.1
    Nprime = float(
        fn(n_eq, "Nstars_bg", "mmean_bg", "mlow_bg")(100, masses.mean(), masses.min())
    )
    assert (
        Nprime > 107
    )  # the pool of the previous test (N+7) is below the paper's minimum
    _run(masses, 107)  # and production still returns an assignment without raising
