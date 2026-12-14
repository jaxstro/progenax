"""The jit contract of the public entry points: a compiled call returns what the
eager call returns (same key, same inputs), and the result is finite.

One parametrized test replaces the per-module "runs under jax.jit" smoke tests,
which asserted only shapes or finiteness; this one asserts the compiled value.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.units import STELLAR

from progenax import (
    EFFProfile,
    EFFVelocityDF,
    KingVelocityDF,
    MichieVelocityDF,
    PlummerProfile,
    PlummerVelocityDF,
    find_bound_multiples,
    inverse_zams_luminosity,
    jeans_dispersion,
    zams_luminosity,
)
from progenax.binaries import MoeCompanions
from progenax.dynamics.virial import mass_group_masks, per_group_virial_ratio
from progenax.imf.binary import MoeJointOrbit
from progenax.imf.differentiable import (
    individual_mass_nll,
    log_prob_masses,
    sample_masses_from_params,
)
from progenax.imf.differentiable_binary import DifferentiableBinaryFraction
from progenax.imf.environment import alpha3_jerabkova_mecl
from progenax.imf.params import IMFParams

jax.config.update("jax_enable_x64", True)

G = STELLAR.G
DAY = 86400.0 / STELLAR.time_scale_cgs
KEY = jax.random.PRNGKey(7)


def _shell(r, n, seed):
    u = jax.random.normal(jax.random.PRNGKey(seed), (n, 3))
    return r * u / jnp.linalg.norm(u, axis=1, keepdims=True)


def _df(df, r):
    pos = _shell(r, 64, 3)
    return lambda k: df.sample_velocities(pos, jnp.ones(64), k, G=G)


def _pair_cluster():
    # two tight equal-mass pairs, far apart: find_bound_multiples has work to do
    pos = jnp.array([[0, 0, 0], [1e-3, 0, 0], [5, 0, 0], [5, 1e-3, 0]], float)
    v = jnp.sqrt(G * 2.0 / 1e-3) / 2.0
    vel = jnp.array([[0, v, 0], [0, -v, 0], [v, 0, 0], [-v, 0, 0]], float)
    return pos, vel, jnp.ones(4)


def _virial():
    pos = jax.random.normal(jax.random.PRNGKey(3), (60, 3))
    vel = 0.3 * jax.random.normal(jax.random.PRNGKey(4), (60, 3))
    m = jnp.linspace(0.2, 3.0, 60)
    masks = mass_group_masks(m, n_groups=3)
    return lambda: per_group_virial_ratio(pos, vel, m, G=G, group_masks=masks)


_m = jnp.array([0.5, 1.0, 10.0])
_kroupa = IMFParams.kroupa()

CASES = {
    "PlummerProfile.sample_positions": lambda: (
        lambda k: PlummerProfile(r_h=1.0).sample_positions(jnp.ones(64), k)
    ),
    "EFFProfile.sample_positions": lambda: (
        lambda k: EFFProfile(a=1.0, gamma=3.0, r_t=10.0).sample_positions(
            jnp.ones(64), k
        )
    ),
    "PlummerVelocityDF": lambda: _df(PlummerVelocityDF(r_h=1.0), 1.0),
    "PlummerVelocityDF[OM]": lambda: _df(
        PlummerVelocityDF(r_h=1.0, anisotropy_radius=1.5), 1.0
    ),
    "KingVelocityDF": lambda: _df(KingVelocityDF(W0=7.0, r_c=1.0), 3.0),
    "EFFVelocityDF": lambda: _df(EFFVelocityDF(a=1.0, gamma=3.0, r_t=10.0), 1.0),
    "EFFVelocityDF[OM]": lambda: _df(
        EFFVelocityDF(a=1.0, gamma=3.0, r_t=10.0, anisotropy_radius=1.5), 1.0
    ),
    "MichieVelocityDF": lambda: _df(MichieVelocityDF(W0=7.0, r_c=1.0, r_a=8.0), 5.0),
    "MoeJointOrbit.sample": lambda: (
        lambda k: MoeJointOrbit.default().sample(k, jnp.full(64, 5.0))
    ),
    "MoeCompanions.sample": lambda: (
        lambda k: MoeCompanions().sample(
            k, jnp.full(64, 3.0), G=G, day_in_time_units=DAY
        )
    ),
}

DETERMINISTIC = {
    "PlummerProfile.enclosed_mass_fraction": lambda: (
        lambda: PlummerProfile(r_h=1.0).enclosed_mass_fraction(
            jnp.array([0.5, 1.0, 2.0])
        )
    ),
    "log_prob_masses": lambda: lambda: log_prob_masses(_m, _kroupa),
    "individual_mass_nll": lambda: lambda: individual_mass_nll(_m, _kroupa),
    "sample_masses_from_params": lambda: (
        lambda: sample_masses_from_params(_kroupa, jnp.array([0.1, 0.5, 0.9]))
    ),
    "DifferentiableBinaryFraction": lambda: (
        lambda: jax.vmap(DifferentiableBinaryFraction.from_moe2017())(
            jnp.array([0.3, 1.0, 5.0, 20.0])
        )
    ),
    "alpha3_jerabkova_mecl": lambda: (
        lambda: jax.vmap(alpha3_jerabkova_mecl)(
            jnp.array([-2.0, 0.0, 1.0]), jnp.array([-2.0, 0.0, -0.5])
        )
    ),
    "zams_luminosity": lambda: lambda: zams_luminosity(jnp.array([1.0, 2.0, 5.0])),
    "inverse_zams_luminosity": lambda: (
        lambda: inverse_zams_luminosity(jnp.array([0.7, 10.0, 100.0]))
    ),
    "jeans_dispersion": lambda: (
        lambda: (
            jeans_dispersion(
                PlummerProfile(r_h=1.0), 2.0, jnp.array([0.5, 1.0]), 400.0, G
            ).sigma_r
        )
    ),
    "per_group_virial_ratio": _virial,
    "find_bound_multiples": lambda: lambda: find_bound_multiples(*_pair_cluster(), G=G),
}


def _assert_same(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        x, y = np.asarray(x), np.asarray(y)
        if x.dtype.kind in "fc":
            assert np.all(np.isfinite(x))
            np.testing.assert_allclose(x, y, rtol=1e-12, atol=0.0)
        else:
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("name", sorted(CASES))
def test_sampler_jit_matches_eager(name):
    f = CASES[name]()
    _assert_same(jax.jit(f)(KEY), f(KEY))


@pytest.mark.parametrize("name", sorted(DETERMINISTIC))
def test_function_jit_matches_eager(name):
    f = DETERMINISTIC[name]()
    _assert_same(jax.jit(f)(), f())
