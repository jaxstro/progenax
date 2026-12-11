# progenax/src/progenax/cluster/mass_segregation.py
"""
PRIMORDIAL (energy-ordered) mass segregation for cluster ICs.

Implements the orbit-assignment recipe of Baumgardt, De Marchi & Kroupa (2008),
Appendix (printed pp. 252-253), as published: an array of more than
N<m>/m_low equilibrium orbits (the paper's 'at least', taken strictly) is sorted by specific energy, and the star of
mass rank i (masses sorted descending) receives a random entry of its
cumulative-mass slice [N' M_cum(i-1), N' M_cum(i)) of that array.

Each slice has width N' m_i / M >= N' m_low / M >= 1, so it contains at least one
integer entry, and the half-open slices are disjoint: no two stars share an
orbit, for any mass spectrum, without any further rule. Because each star
samples its slice uniformly and every pool orbit carries mass M/N', the expected
mass-weighted density of the assignment is the parent profile, which is the
basis of the paper's statement that the segregated cluster is in virial
equilibrium. A single realisation is not exactly stationary: finalize with a
global virial rescale if exact Q = 1/2 is wanted.

For a *differentiable* segregation knob, use the equilibrium family
MultiComponentCluster.from_mass_segregation(delta) (multi-mass lowered
isothermal, a shared-potential equilibrium).

References:
    Baumgardt, De Marchi & Kroupa (2008), ApJ 685, 247, Appendix
    Kuepper et al. (2011), MNRAS 417, 2300 - McLuster code
"""

import math
from typing import Callable, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float, PRNGKeyArray


def baumgardt_pool_size(masses) -> int:
    """Smallest orbit-array length for the Baumgardt et al. (2008) recipe: the
    smallest integer N' strictly greater than N <m> / m_low = sum(m) / min(m).

    The paper asks for at least N <m> / m_low entries, so that the lowest-mass
    star's cumulative-mass slice (width N' m_low / M) holds an entry. Taking the
    strict inequality makes every slice strictly wider than one entry, so floating
    rounding of the slice boundaries cannot empty a slice (with equality, equal
    masses and N' = N give slices of width exactly one whose rounded boundaries
    can coincide). Needs concrete (non-traced) masses.
    """
    m = np.asarray(masses, dtype=np.float64)
    return int(math.floor(float(m.sum()) / float(m.min()))) + 1


def energy_sorted_segregation(
    key: PRNGKeyArray,
    masses: Float[Array, "N"],
    positions_pool: Float[Array, "N_pool 3"],
    velocities_pool: Float[Array, "N_pool 3"],
    potential_fn: Callable[[Float[Array, "N_pool 3"]], Float[Array, "N_pool"]],
) -> Tuple[Float[Array, "N"], Float[Array, "N 3"], Float[Array, "N 3"]]:
    """Assign pool orbits to stars by the Baumgardt et al. (2008) recipe (S = 1).

    Algorithm (Baumgardt+2008 Appendix):
        1. Sort masses descending; M_cum(i) = sum_{k<=i} m_k / M, M_cum(-1) = 0.
        2. Sort the orbit pool by specific energy E = v^2/2 + Phi, most bound first.
        3. Star of rank i takes a uniformly random integer entry j of the half-open
           slice [N_pool M_cum(i-1), N_pool M_cum(i)): j = ceil(a_i) +
           floor(u_i (ceil(b_i) - ceil(a_i))), u_i ~ U[0, 1).
        4. Map back to the caller's mass ordering.

    Args:
        key: PRNG key for the within-slice draws.
        masses: Positive stellar masses, shape (N,).
        positions_pool, velocities_pool: Equilibrium orbit array drawn from the
            cluster's DF, shape (N_pool, 3), N_pool >= baumgardt_pool_size(masses).
            Every pool orbit stands for mass M/N_pool.
        potential_fn: Specific potential of the parent profile (analytic, the
            potential the DF equilibrates in), shape (N_pool,).

    Returns:
        (masses, positions, velocities) in the caller's mass ordering.

    Raises:
        ValueError: if N_pool < baumgardt_pool_size(masses) (checked when the masses
            are concrete); the recipe is undefined for a shorter array.

    Not differentiable (sorting and integer selection); for gradients use the
    equilibrium family MultiComponentCluster.from_mass_segregation(delta).
    """
    N_pool = positions_pool.shape[0]
    if positions_pool.shape != velocities_pool.shape:
        raise ValueError("positions_pool and velocities_pool must have equal shapes")
    if not isinstance(masses, jax.core.Tracer):
        required = baumgardt_pool_size(masses)
        if N_pool < required:
            raise ValueError(
                f"orbit array has {N_pool} entries; Baumgardt et al. (2008) need at "
                f"least N' = floor(N <m> / m_low) + 1 = {required}"
            )

    mass_order = jnp.argsort(-masses)
    m_sorted = masses[mass_order]
    M_cum = jnp.cumsum(m_sorted) / jnp.sum(m_sorted)
    M_prev = jnp.concatenate([jnp.zeros(1, M_cum.dtype), M_cum[:-1]])
    lo = jnp.ceil(N_pool * M_prev).astype(jnp.int32)
    hi = jnp.ceil(N_pool * M_cum).astype(jnp.int32)
    hi = hi.at[-1].set(N_pool)  # M_cum(N-1) = 1 exactly
    u = jax.random.uniform(key, m_sorted.shape, dtype=M_cum.dtype)
    orbit_indices = lo + jnp.floor(u * (hi - lo)).astype(jnp.int32)

    specific_energy = 0.5 * jnp.sum(velocities_pool**2, axis=1) + potential_fn(
        positions_pool
    )
    energy_order = jnp.argsort(specific_energy)
    pos_for_rank = positions_pool[energy_order][orbit_indices]
    vel_for_rank = velocities_pool[energy_order][orbit_indices]

    inverse_order = jnp.argsort(mass_order)
    return masses, pos_for_rank[inverse_order], vel_for_rank[inverse_order]


__all__ = [
    "baumgardt_pool_size",
    "energy_sorted_segregation",
]
