"""End-to-end integration tests for the cluster-builder convenience API.

build_cluster orchestrates masses -> matched_velocity_df -> build_spatial_ic ->
optional tidal/rotation modifiers. build_spatial_ic applies the Q=0.5 virial scale by
default, so every profile family lands near virial equilibrium (Q = T/|V| ~ 0.5) regardless
of the unscaled DF's native virial ratio. These tests confirm the end-to-end equilibrium for
all 5 profiles plus jit/grad transparency through the builder.

The non-Plummer equilibria (EFF/King/Michie/LIMEPY) re-solve their ODEs at N=3000 and are
SLOW -> marked @pytest.mark.slow so the FAST GATE (-m "not slow") skips them. The Plummer
near-virial case and the small-N jit/grad smoke tests stay fast (unmarked).
"""

import jax
import jax.numpy as jnp
import pytest
from jaxstro.units import STELLAR

from progenax import (
    ClusterParams,
    EFFProfile,
    KingProfile,
    LIMEPYProfile,
    MichieProfile,
    PlummerProfile,
    build_cluster,
    build_cluster_from_params,
    compute_kinetic_energy,
    compute_potential_energy,
)

_K = jax.random.PRNGKey(3)


def _Q(ic):
    """Virial ratio Q = T / |V| (0.5 == equilibrium)."""
    T = compute_kinetic_energy(ic.velocities, ic.masses)
    V = compute_potential_energy(ic.positions, ic.masses, G=STELLAR.G)
    return float(T / jnp.abs(V))


@pytest.mark.parametrize(
    "profile",
    [
        # Plummer: fast (closed-form sampler) -> stays in the FAST GATE.
        PlummerProfile(r_h=1.0),
        # EFF/King/Michie/LIMEPY: ODE-backed equilibria at N=3000 -> SLOW.
        pytest.param(
            EFFProfile(a=1.0, gamma=5.0, r_t=12.0),  # gamma=5 ~ virial
            marks=pytest.mark.slow,
        ),
        pytest.param(
            KingProfile.from_W0_rc(W0=7.0, r_c=1.0),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            MichieProfile.from_W0_rc(W0=7.0, r_c=1.0, r_a=8.0),
            marks=pytest.mark.slow,
        ),
        pytest.param(
            LIMEPYProfile.from_W0_rc(W0=5.0, g=1.0, r_c=1.0),
            marks=pytest.mark.slow,
        ),
    ],
    ids=["plummer", "eff", "king", "michie", "limepy"],
)
def test_each_profile_builds_near_virial(profile):
    """build_cluster applies Q=0.5 virial scaling by default, so every profile family
    builds into near-virial equilibrium (Q = T/|V| ~ 0.5) with finite phase space."""
    ic = build_cluster(profile, masses=jnp.ones(3000), key=_K)
    measured_Q = _Q(ic)
    print(f"\n[virial] {type(profile).__name__}: measured Q = {measured_Q:.4f}")
    # NEVER loosen this tolerance: if a profile is outside abs=0.05 it is a physics bug
    # in the DF/virial-scale path, not a tolerance issue. (plan Batch 6 hard constraint)
    assert measured_Q == pytest.approx(0.5, abs=0.05), (
        f"{type(profile).__name__}: measured Q={measured_Q:.4f} outside 0.5 +/- 0.05"
    )
    assert jnp.all(jnp.isfinite(ic.positions))
    assert jnp.all(jnp.isfinite(ic.velocities))


def test_jit_through_build_cluster():
    """build_cluster is jit-transparent: positions are finite under jax.jit."""

    @jax.jit
    def f(r_h):
        return build_cluster(
            PlummerProfile(r_h=r_h), masses=jnp.ones(200), key=_K
        ).positions

    assert jnp.all(jnp.isfinite(f(1.0)))


def _Lz(ic):
    """Net angular momentum about z (rotation injects L_z > 0)."""
    x, y = ic.positions[:, 0], ic.positions[:, 1]
    vx, vy = ic.velocities[:, 0], ic.velocities[:, 1]
    return jnp.sum(ic.masses * (x * vy - y * vx))


def test_grad_through_build_cluster_from_params_bites_each_channel():
    """jax.grad flows through build_cluster_from_params (the theta -> ICResult inference
    map) on EACH differentiable channel of the ClusterParams PyTree, with a reduction
    chosen so that channel actually carries the gradient:

      - r_h (profile leaf):        d<radius>/d r_h            (positions scale with r_h)
      - tidal_radius (default grad_width=None stops membership gradient;
            explicit apply_tidal_truncation(..., grad_width=0.05) carries surrogate)
      - rotation omega (overlay):  d L_z / d omega            (L_z = omega * Sigma m R^2)

    Each gradient must be finite AND non-zero, proving the wrapper differentiates through
    the profile AND the modifier knobs (the unit-level channels are pinned in the Batch-5
    grad-audit; this is the integration-level confirmation that they compose through the
    ClusterParams -> build_cluster path)."""
    m = jnp.ones(200)

    # (1) profile leaf r_h -> mean radius (modifiers present but r_h-orthogonal here).
    def loss_rh(r_h):
        p = ClusterParams(
            profile=PlummerProfile(r_h=r_h), tidal_radius=3.0, rotation=0.1
        )
        ic = build_cluster_from_params(p, masses=m, key=_K)
        return jnp.mean(jnp.linalg.norm(ic.positions, axis=1))

    g_rh = jax.grad(loss_rh)(1.0)
    assert jnp.isfinite(g_rh) and abs(g_rh) > 1e-6, f"r_h gradient dead: {g_rh}"

    # (2) tidal_radius channel stops membership gradients by default (grad_width=None);
    # opt-in apply_tidal_truncation(..., grad_width=0.05) retains the surrogate.
    from progenax import apply_tidal_truncation

    def loss_rt(r_t):
        p = ClusterParams(profile=PlummerProfile(r_h=1.0), tidal_radius=r_t)
        ic = build_cluster_from_params(p, masses=m, key=_K)
        return jnp.sum(ic.masses)

    g_rt = jax.grad(loss_rt)(1.5)
    assert jnp.isfinite(g_rt) and abs(g_rt) < 1e-12, (
        f"tidal_radius gradient should be stopped by default, got {g_rt}"
    )

    ic_base = build_cluster(PlummerProfile(r_h=1.0), masses=m, key=_K)
    g_surrogate = jax.grad(
        lambda r_t: jnp.sum(
            apply_tidal_truncation(
                ic_base.positions, ic_base.velocities, ic_base.masses, r_t, grad_width=0.05
            )[2]
        )
    )(1.5)
    assert jnp.isfinite(g_surrogate) and abs(g_surrogate) > 1e-6, (
        f"opt-in tidal surrogate gradient dead: {g_surrogate}"
    )

    # (3) rotation omega channel -> L_z (the solid-body overlay injects angular momentum).
    def loss_omega(omega):
        p = ClusterParams(profile=PlummerProfile(r_h=1.0), rotation=omega)
        ic = build_cluster_from_params(p, masses=m, key=_K)
        return _Lz(ic)

    g_omega = jax.grad(loss_omega)(0.3)
    assert jnp.isfinite(g_omega) and abs(g_omega) > 1e-6, (
        f"omega gradient dead: {g_omega}"
    )
