"""Lynden-Bell (1960) rotation: invariants, the published Plummer angular momentum,
and the exact lam derivative."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax import PlummerProfile, build_cluster
from progenax.builders_cluster import RotationSpec
from progenax.defaults import DEFAULT_UNITS
from progenax.kinematics.rotation import (
    apply_lynden_bell_rotation,
    lynden_bell_reversal_labels,
    lynden_bell_rotation_surrogate,
    specific_angular_momentum_z,
)

Z = jnp.array([0.0, 0.0, 1.0])


def _catalogue(n=4000, seed=0):
    kp, kv = jax.random.split(jax.random.PRNGKey(seed))
    pos = jax.random.normal(kp, (n, 3))
    vel = jax.random.normal(kv, (n, 3))
    return pos, vel


def _spherical_components(pos, vel):
    r = jnp.linalg.norm(pos, axis=1)
    vr = jnp.sum(pos * vel, axis=1) / r
    L2 = jnp.sum(jnp.cross(pos, vel) ** 2, axis=1)
    return vr, L2


def test_reflection_keeps_speed_vr_and_L2_and_flips_lz():
    pos, vel = _catalogue()
    u = jax.random.uniform(jax.random.PRNGKey(5), (pos.shape[0],))
    out = apply_lynden_bell_rotation(vel, pos, u, 0.7, Z)
    labels = lynden_bell_reversal_labels(vel, pos, u, 0.7, Z)
    np.testing.assert_allclose(
        jnp.linalg.norm(out, axis=1), jnp.linalg.norm(vel, axis=1), rtol=1e-14
    )
    vr0, L20 = _spherical_components(pos, vel)
    vr1, L21 = _spherical_components(pos, out)
    np.testing.assert_allclose(vr1, vr0, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(L21, L20, rtol=1e-12)
    lz0 = specific_angular_momentum_z(vel, pos, Z)
    lz1 = specific_angular_momentum_z(out, pos, Z)
    np.testing.assert_allclose(
        lz1, jnp.where(labels, -lz0, lz0), rtol=1e-12, atol=1e-15
    )
    assert bool(jnp.all(lz0[labels] < 0.0))


def test_lam_zero_is_identity_and_lam_one_makes_every_star_prograde():
    pos, vel = _catalogue()
    u = jax.random.uniform(jax.random.PRNGKey(6), (pos.shape[0],))
    np.testing.assert_array_equal(apply_lynden_bell_rotation(vel, pos, u, 0.0, Z), vel)
    out = apply_lynden_bell_rotation(vel, pos, u, 1.0, Z)
    assert bool(jnp.all(specific_angular_momentum_z(out, pos, Z) >= 0.0))


def test_plummer_demon_cluster_angular_momentum_matches_lynden_bell_1960():
    """Lynden-Bell (1960) p. 207: the Schuster (Plummer) demon cluster carries
    H = 2048/(49 99 sqrt 2) m (M/m) a (G M / a)^(1/2), i.e. a mean L_z per star of
    0.298527 sqrt(G M a). Sampling error at N = 2e5 is 0.24% (1 sigma)."""
    n = 200_000
    prof = PlummerProfile(r_h=1.0)
    ic = build_cluster(prof, key=jax.random.PRNGKey(11), n=n, rotation=1.0)
    G = DEFAULT_UNITS.G
    M = float(jnp.sum(ic.masses))
    lz = specific_angular_momentum_z(ic.velocities, ic.positions, Z)
    expected = 2048.0 / (49.0 * 99.0 * np.sqrt(2.0)) * np.sqrt(G * M * float(prof.a))
    sem = float(jnp.std(lz)) / np.sqrt(n)
    assert abs(float(jnp.mean(lz)) - expected) < 4.0 * sem
    assert sem / expected < 3e-3


def test_build_rotation_keeps_positions_and_kinetic_energy():
    prof = PlummerProfile(r_h=1.0)
    key = jax.random.PRNGKey(3)
    base = build_cluster(prof, key=key, n=5000)
    rot = build_cluster(prof, key=key, n=5000, rotation=RotationSpec(lam=0.5))
    np.testing.assert_array_equal(rot.positions, base.positions)
    ke0 = jnp.sum(base.masses * jnp.sum(base.velocities**2, axis=1))
    ke1 = jnp.sum(rot.masses * jnp.sum(rot.velocities**2, axis=1))
    np.testing.assert_allclose(ke1, ke0, rtol=1e-13)


def test_rotation_spec_rejects_lam_outside_unit_interval():
    with pytest.raises(ValueError, match="reversal probability"):
        RotationSpec(lam=1.2)


def test_surrogate_lam_gradient_is_the_exact_label_replacement_sum():
    """For g = mean L_z, reversing retrograde star i changes g by 2|L_z,i|/N, so
    dg/dlam = sum_{L_z,i<0} 2|L_z,i|/N exactly, whose expectation is <|L_z|>."""
    pos, vel = _catalogue()
    n = pos.shape[0]
    u = jax.random.uniform(jax.random.PRNGKey(7), (n,))

    def obs(v):
        return jnp.mean(specific_angular_momentum_z(v, pos, Z))

    def sur(lam):
        return lynden_bell_rotation_surrogate(obs, vel, pos, u, lam, Z)

    value, grad = jax.value_and_grad(sur)(0.4)
    rotated = apply_lynden_bell_rotation(vel, pos, u, 0.4, Z)
    np.testing.assert_allclose(value, obs(rotated), rtol=1e-14)
    lz = specific_angular_momentum_z(vel, pos, Z)
    exact = jnp.sum(jnp.where(lz < 0.0, -2.0 * lz, 0.0)) / n
    np.testing.assert_allclose(grad, exact, rtol=1e-12)


def test_surrogate_lam_gradient_is_unbiased_for_a_nonadditive_observable():
    """g = (mean L_z)^2 is not a sum over stars. Exact E[g] at fixed catalogue:
    each retrograde star adds 2|L_z,i|/N with probability lam independently, so
    E[g] = (m0 + lam S)^2 + lam (1 - lam) V with S = sum d_i, V = sum d_i^2."""
    pos, vel = _catalogue(n=400)
    n = pos.shape[0]
    lz = specific_angular_momentum_z(vel, pos, Z)
    d = jnp.where(lz < 0.0, -2.0 * lz, 0.0) / n
    m0, S, V = jnp.mean(lz), jnp.sum(d), jnp.sum(d * d)
    lam = 0.3
    exact = 2.0 * (m0 + lam * S) * S + (1.0 - 2.0 * lam) * V

    def obs(v):
        return jnp.mean(specific_angular_momentum_z(v, pos, Z)) ** 2

    def one(k):
        u = jax.random.uniform(k, (n,))
        return jax.grad(
            lambda l: lynden_bell_rotation_surrogate(obs, vel, pos, u, l, Z)
        )(lam)

    # Each realization's replacement sum evaluates g at N single-label flips, an
    # (N, N, 3) working set; vmapping all 4096 realizations at once peaked at 42 GB.
    # Batches of 64 give the same draws with bounded memory.
    grads = jax.lax.map(
        one, jax.random.split(jax.random.PRNGKey(9), 4096), batch_size=64
    )
    sem = float(jnp.std(grads)) / np.sqrt(grads.shape[0])
    assert abs(float(jnp.mean(grads)) - float(exact)) < 4.0 * sem


def test_gradient_through_the_build_in_lam_raises():
    pos, vel = _catalogue(n=50)
    u = jax.random.uniform(jax.random.PRNGKey(1), (50,))
    with pytest.raises(ValueError, match="lynden_bell_rotation_surrogate"):
        jax.grad(lambda l: jnp.sum(apply_lynden_bell_rotation(vel, pos, u, l, Z)))(0.5)


def test_pathwise_derivative_is_continuous_across_lz_zero():
    """At L_z = 0 the reflection is the identity (v_phi = 0), so the rotated
    velocity is continuous there: a star placed on either side of L_z = 0 by a
    tiny shift gets velocities that differ by O(shift)."""
    pos = jnp.array([[1.0, 0.0, 0.3]])
    u = jnp.array([0.0])  # always reversed when retrograde
    out = []
    for vy in (-1e-9, 1e-9):
        vel = jnp.array([[0.4, vy, -0.2]])
        out.append(apply_lynden_bell_rotation(vel, pos, u, 1.0, Z))
    assert float(jnp.max(jnp.abs(out[0] - out[1]))) < 3e-9


def test_zero_axis_raises():
    pos, vel = _catalogue(n=5)
    with pytest.raises(ValueError, match="zero vector"):
        apply_lynden_bell_rotation(vel, pos, jnp.zeros(5), 0.5, jnp.zeros(3))
