"""Baumgardt, De Marchi and Kroupa (2008) Appendix recipe versus production energy_sorted_segregation.

Production implements the paper's recipe: each star takes a random entry of its cumulative-mass
slice of the energy-sorted orbit array, which must be longer than N<m>/m_Low.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.registry import load_source

from progenax.cluster.mass_segregation import (
    baumgardt_pool_size,
    energy_sorted_segregation,
)
from progenax.registry import registry_root

from ._helpers import equation, fn

PAPER = "baumgardt2008segregation"


def test_pinned():
    s = load_source(registry_root(), PAPER).source
    assert s.pdf_sha256.startswith("2478e57c") and s.verification == "cross-verified"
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


def _slices(masses, N_pool):
    """Registered slice bounds [N' M_Cum(i-1), N' M_Cum(i)) per mass rank, N' = N_pool."""
    up = fn(equation(PAPER, "EQ-BAUMGARDT2008-BIN-UPPER"), "Nprime_bg", "Mcum_bg")
    lo = fn(equation(PAPER, "EQ-BAUMGARDT2008-BIN-LOWER"), "Nprime_bg", "Mcumprev_bg")
    order = np.argsort(-masses)
    cum = np.cumsum(masses[order]) / masses.sum()
    prev = np.concatenate([[0.0], cum[:-1]])
    lows = np.array([float(lo(N_pool, c)) for c in prev])
    highs = np.array([float(up(N_pool, c)) for c in cum])
    return order, lows, highs


def _entries(masses, N_pool, key, seed=0):
    """Energy-array entry taken by each mass rank (rank 0 = most massive)."""
    pos, vel = _pool(N_pool, seed)
    _, p, _ = energy_sorted_segregation(key, jnp.asarray(masses), pos, vel, _phi)
    e = 0.5 * np.sum(np.asarray(vel) ** 2, axis=1) + np.asarray(_phi(pos))
    rank_of_orbit = np.argsort(np.argsort(e))
    hit = np.all(np.asarray(p)[:, None, :] == np.asarray(pos)[None, :, :], axis=2)
    entry = rank_of_orbit[np.argmax(hit, axis=1)]
    return entry[np.argsort(-masses)]


def test_production_takes_an_entry_of_the_registered_slice():
    rng = np.random.default_rng(5)
    masses = 0.1 + rng.pareto(1.3, 100) * 0.1  # steep spectrum
    N_pool = baumgardt_pool_size(masses)
    _, lows, highs = _slices(masses, N_pool)
    j = _entries(masses, N_pool, jax.random.PRNGKey(0))
    assert np.all(j >= np.ceil(lows - 1e-9)) and np.all(j < highs + 1e-9)
    assert len(set(j.tolist())) == len(masses)  # disjoint slices: distinct orbits


def test_entry_within_a_slice_is_uniform():
    """The paper's random choice: over keys, the entry of a wide slice is uniform."""
    masses = np.array(
        [4.0, 1.0, 1.0, 1.0, 1.0]
    )  # rank 0 slice holds about half the array
    N_pool = baumgardt_pool_size(masses)  # 9
    _, lows, highs = _slices(masses, N_pool)
    cells = np.arange(int(np.ceil(lows[0])), int(np.ceil(highs[0])))
    draws = np.array(
        [
            _entries(masses, N_pool, k)[0]
            for k in jax.random.split(jax.random.PRNGKey(3), 800)
        ]
    )
    counts = np.array([np.sum(draws == c) for c in cells])
    assert counts.sum() == 800
    chi2 = float(np.sum((counts - 800 / len(cells)) ** 2 / (800 / len(cells))))
    assert chi2 < 18.5  # chi-square, len(cells)-1 = 4 dof, p = 0.001


def test_orbit_array_not_longer_than_n_prime_is_refused():
    n_eq = equation(PAPER, "EQ-BAUMGARDT2008-ORBIT-ARRAY-SIZE")
    masses = np.array([0.25, 1.0, 5.0, 2.0])
    n_prime = float(
        fn(n_eq, "Nstars_bg", "mmean_bg", "mlow_bg")(4, masses.mean(), 0.25)
    )
    assert n_prime == 33.0 and baumgardt_pool_size(masses) == 34
    pos, vel = _pool(33)
    with pytest.raises(ValueError, match="N'"):
        energy_sorted_segregation(
            jax.random.PRNGKey(0), jnp.asarray(masses), pos, vel, _phi
        )
