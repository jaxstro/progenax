"""
IC builders for progenax.

Provides:
- ICResult: Immutable Equinox module (PyTree) for initial condition outputs
- build_spatial_ic: Generic builder using profile + velocity DF
- to_com_frame: Center-of-mass frame transformation
- virial_scale: Scale velocities to target virial ratio
- compute_stellar_radii: Estimate stellar radii from mass
- compute_kinetic_energy, compute_potential_energy: Energy helpers
"""

from typing import NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.units import STELLAR
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .binaries import (
    CatalogedBinaryClusterIC,
    CompanionElements,
    PrimordialSystemCatalog,
    ResolvedBinaries,
    periapsis_contact_margin,
    resolve_binary_components,
)

# Single canonical energy implementation lives in dynamics.virial; re-export it
# here so the public API (progenax.compute_*_energy) and virial_scale share one
# gradient-safe source of truth (Batch 0, F1+F2).
from .dynamics.virial import (
    compute_kinetic_energy,
    compute_potential_energy,
    rescale_velocities_to_virial,
)
from .protocols import SpatialProfile, VelocityDF
from .stellar import zams_radius

# Seconds in one (SI) day — exact; used to convert sampled periods (days) into the
# code time unit via units.time_scale_cgs.
_SECONDS_PER_DAY = 86400.0


# =============================================================================
# Population-size budget targets (Batch 4k)
# =============================================================================


class Systems(eqx.Module):
    """Target a fixed number of stellar *systems* (singles + binaries).

    Companions are **not** counted toward the count — the observational convention of
    Rosen, *Confidently Wrong* (``N`` = observed systems; primaries from the IMF,
    companions attached on top, so total stars = ``n + n_binary``). The only
    **fixed-shape => differentiable** target (supports the masked ``compact=False`` path).
    """

    n: int = eqx.field(static=True)


class Stars(eqx.Module):
    """Target a fixed number of resolved *stars* (primaries + real secondaries).

    Companions count toward the total — the dynamical-IC convention of McLuster
    (Kuepper+2011 draws ``N`` stars then forms ``N*b/2`` binaries). Draw whole systems
    in draw order until the resolved star count first reaches ``n`` (overshoot <= 1 star
    — a binary is never split, so the result is ``n`` or ``n+1`` stars). The
    data-dependent system count makes this **eager only** (``compact=True``).
    """

    n: int = eqx.field(static=True)


class TotalMass(eqx.Module):
    """Target a fixed total stellar *mass* Σ(m1+m2) [M_sun] (companions counted).

    Whole-system, McLuster-style mass filling: draw until the cumulative system
    mass first reaches ``m`` (overshoot ≤ one system). **Eager only** (``compact=True``).
    """

    m: float = eqx.field(static=True)


def _system_star_counts(is_binary: Bool[Array, "N"]) -> Int[Array, "N"]:
    """Resolved stars contributed by each system: 1 (single) or 2 (binary)."""
    return 1 + is_binary.astype(jnp.int32)


def _target_system_mask(
    target, is_binary: Bool[Array, "N"], system_masses: Float[Array, "N"]
) -> Bool[Array, "N"]:
    """Prefix keep-mask over systems (draw order) for a budget target.

    Keeps whole systems until the budget is first reached (the crossing system is
    included), so star/mass budgets overshoot by at most one system. `Systems(n)`
    keeps the first ``n`` slots (all of them when the draw is exactly ``n``).
    """
    n_sys = is_binary.shape[0]
    idx = jnp.arange(n_sys)
    if isinstance(target, Systems):
        return idx < target.n
    if isinstance(target, Stars):
        stars = _system_star_counts(is_binary)
        cum_before = jnp.cumsum(stars) - stars  # exclusive prefix sum
        return cum_before < target.n
    if isinstance(target, TotalMass):
        cum_before = jnp.cumsum(system_masses) - system_masses
        return cum_before < target.m
    raise TypeError(f"Unknown population target: {target!r}")


def _target_satisfied(
    target, is_binary: Bool[Array, "N"], system_masses: Float[Array, "N"]
) -> bool:
    """Whether a draw of these systems is large enough to fill the target."""
    if isinstance(target, Systems):
        return is_binary.shape[0] >= target.n
    if isinstance(target, Stars):
        return int(jnp.sum(_system_star_counts(is_binary))) >= target.n
    if isinstance(target, TotalMass):
        return float(jnp.sum(system_masses)) >= target.m
    raise TypeError(f"Unknown population target: {target!r}")


class ICResult(eqx.Module):
    """
    Result from initial conditions generation — pure physical state.

    Immutable Equinox module (a JAX PyTree) containing all particle data. No
    dependency on gravax; can be converted to any state format and passed
    through jit/vmap/grad boundaries.

    Softening is intentionally **NOT** stored here: it is a force-model /
    integration choice (selected on the integrator, e.g. ε=0 for collisional
    Hermite/IAS15), not a property of the initial conditions.

    Attributes:
        positions: Particle positions (N, 3) [length units]
        velocities: Particle velocities (N, 3) [velocity units]
        masses: Particle masses (N,) [dynamical mass units; M_sun by default]
        stellar_radii: Tout et al. (1996) ZAMS stellar radii (N,) [R_sun]
        ids: Particle IDs (N,) or None
        primordial_system_id: (N,) int — which primordial system each particle
            belongs to (paired particles share an id); None for single-only ICs.
            **PROVENANCE at t=0 only** — goes stale under dynamical evolution
            (ionization / formation / exchange). Measure the *current* binary
            population with `binaries.diagnostics.find_bound_pairs`, not this.
        is_primordial_secondary: (N,) bool — True for the secondary of a
            primordial binary; None for single-only ICs.
        component_id: (N,) int — which population component each particle was
            drawn from (multi-component generators, e.g. MultiComponentCluster);
            None for single-population ICs. Like primordial_system_id, this is
            **PROVENANCE at t=0** — a label of the generating component, not a
            dynamical invariant.
        unbound_mass_fraction: For a tidally truncated Plummer build, the mass
            fraction with non-negative energy in the truncated potential (the
            velocities come from the parent DF). None otherwise.
    """

    positions: Float[Array, "N 3"]
    velocities: Float[Array, "N 3"]
    masses: Float[Array, "N"]
    stellar_radii: Float[Array, "N"]
    ids: Optional[Int[Array, "N"]] = None
    primordial_system_id: Optional[Int[Array, "N"]] = None
    is_primordial_secondary: Optional[Bool[Array, "N"]] = None
    component_id: Optional[Int[Array, "N"]] = None
    unbound_mass_fraction: Optional[Float[Array, ""]] = None

    def virial_ratio(self, G: Optional[float] = None) -> Float[Array, ""]:
        """Measured virial ratio Q = T/|W| of the built catalogue, on system centres.

        Each primordial binary (particles sharing ``primordial_system_id``) enters as
        one body at its centre of mass, with its total mass and centre-of-mass
        velocity, so the internal orbital energy, which is not part of the cluster's
        virial balance, is left out. Velocities are taken relative to the cluster's
        centre of mass. Q = 1/2 is virial equilibrium; a truncated EFF build at the
        default gamma=3, r_t=10a sits at Q = 0.4513 by construction (see
        :class:`~progenax.kinematics.EFFVelocityDF`).

        Costs one blocked O(N^2) pair sum (:func:`compute_potential_energy`).

        Args:
            G: Gravitational constant in the catalogue's units; defaults to
                ``progenax.DEFAULT_UNITS.G``.
        """
        from .defaults import DEFAULT_UNITS

        G = DEFAULT_UNITS.G if G is None else G
        m, x, v = self.masses, self.positions, self.velocities
        if self.primordial_system_id is not None:
            # Each system becomes one body carried by its non-secondary particle;
            # secondaries keep zero mass at their own positions, which differ from
            # every system centre, so their pair terms are exactly zero.
            sid = self.primordial_system_id
            n = m.shape[0]
            M = jax.ops.segment_sum(m, sid, num_segments=n)[sid]
            X = (
                jax.ops.segment_sum(m[:, None] * x, sid, num_segments=n)[sid]
                / M[:, None]
            )
            V = (
                jax.ops.segment_sum(m[:, None] * v, sid, num_segments=n)[sid]
                / M[:, None]
            )
            sec = self.is_primordial_secondary
            if sec is None:
                raise ValueError(
                    "primordial_system_id is set but is_primordial_secondary is not"
                )
            m = jnp.where(sec, 0.0, M)
            x = jnp.where(sec[:, None], x, X)
            v = jnp.where(sec[:, None], 0.0, V)
        v = v - jnp.sum(m[:, None] * v, axis=0) / jnp.sum(m)
        T = compute_kinetic_energy(v, m)
        W = compute_potential_energy(x, m, G=G)
        return T / jnp.abs(W)


def compute_stellar_radii(masses: Float[Array, "N"]) -> Float[Array, "N"]:
    """
    Main-sequence stellar radii from mass, in SOLAR RADII.

    Demircan & Kahraman (1991), Ap&SS 181, 313, Table II — the EMPIRICAL fits to
    MS binary data (log R = a + b log M, so R = 10^a M^b), NOT their ZAMS fit:
        R/Rsun = 1.06 (M/Msun)^0.945   for 0.08 <= M < 1.66 Msun  (a=0.026, b=0.945)
        R/Rsun = 1.33 (M/Msun)^0.555   for M >= 1.66 Msun         (a=0.124, b=0.555)
    The 1.66 Msun break is D&K91's measured knee (1.66 +/- 0.08, their Section 4).
    (D&K91's ZAMS fit is different: R ~ 0.89 M^0.89 / 1.01 M^0.57 — not used here.)
    Brown dwarfs (M < 0.08): R ~ 0.1 Rsun plateau (electron degeneracy),
    R = 0.1 (M/0.08)^0.08. The D&K branches meet at 1.66 Msun with their
    own ~3.5% fit discontinuity; the low-mass branch meets the BD plateau
    nearly continuously (1.06 * 0.08^0.945 = 0.0975).

    Audit R6: the previous exponents were INVERTED vs MS homology (M^0.8
    above 1 Msun instead of below), giving 10 Msun -> 6.3 Rsun (ZAMS ~4.8)
    and 0.2 Msun -> 0.40 Rsun (observed ~0.23), with a factor-2.4 jump at
    the hydrogen-burning limit.

    Used for collision radii in downstream N-body; empirical MS radii, no evolution.
    See :func:`progenax.zams_radius` for the Tout+1996 *photometric* ZAMS radii (this
    function is the D&K91 *collision* radius — a different relation for a different use).

    .. note::
       Not used by the IC builders, which assign :func:`progenax.zams_radius`
       (Tout et al. 1996) since 2026-09-15 (Anna's ruling of 2026-09-11); kept as a
       named alternative. Originally a TEMPORARY single-relation stand-in, to be REPLACED by the
       ``startrax`` package once it lands: first Tout et al. (1996) ZAMS radii
       (metallicity-dependent rational-polynomial fits), then MIST and the
       Hurley+2000 SSE tracks (mass- AND age-dependent radii with real stellar
       evolution). The D&K91 fit here is a static empirical main-sequence
       approximation chosen only to be cited and correct until then.

    Args:
        masses: Particle masses (N,) [M☉]

    Returns:
        Radii in R☉
    """

    def radius_high_mass(m):
        return 1.33 * jnp.power(m, 0.555)

    def radius_low_mass(m):
        return 1.06 * jnp.power(m, 0.945)

    def radius_brown_dwarf(m):
        return 0.1 * jnp.power(m / 0.08, 0.08)

    return jax.vmap(
        lambda m: jax.lax.cond(
            m >= 1.66,
            radius_high_mass,
            lambda mv: jax.lax.cond(
                mv >= 0.08, radius_low_mass, radius_brown_dwarf, mv
            ),
            m,
        )
    )(masses)


def to_com_frame(
    positions: Float[Array, "N 3"],
    velocities: Float[Array, "N 3"],
    masses: Float[Array, "N"],
) -> tuple[Float[Array, "N 3"], Float[Array, "N 3"]]:
    """
    Transform to center-of-mass frame.

    Args:
        positions: Particle positions (N, 3)
        velocities: Particle velocities (N, 3)
        masses: Particle masses (N,)

    Returns:
        (positions_com, velocities_com): Transformed coordinates
    """
    M_total = jnp.sum(masses)

    # COM position and velocity
    r_com = jnp.sum(positions * masses[:, None], axis=0) / M_total
    v_com = jnp.sum(velocities * masses[:, None], axis=0) / M_total

    return positions - r_com, velocities - v_com


def virial_scale(
    positions: Float[Array, "N 3"],
    velocities: Float[Array, "N 3"],
    masses: Float[Array, "N"],
    Q_target: float,
    G: float,
    softening: float = 0.0,
) -> Float[Array, "N 3"]:
    """
    Scale velocities to achieve target virial ratio Q = T/|V|.

    Physical interpretation:
        - Q = 0.5: Virial equilibrium (2T + V = 0)
        - Q < 0.5: Sub-virial (cold), system will collapse
        - Q > 0.5: Super-virial (hot), system will expand/unbind

    Args:
        positions: Particle positions (N, 3)
        velocities: Particle velocities (N, 3)
        masses: Particle masses (N,)
        Q_target: Target virial ratio (0.5 for equilibrium)
        G: Gravitational constant
        softening: Softening length (default: 0)

    Returns:
        Scaled velocities

    Cold input (T=0) raises for concrete inputs / yields NaN under tracing —
    see the delegate's docstring.

    References:
        Goodwin & Whitworth (2004) A&A 413, 929 - Sub-virial clusters
        Baumgardt & Kroupa (2007) MNRAS 380, 1589 - Cluster dissolution
    """
    # Single implementation lives in dynamics.virial (audit J5 dedupe); this is
    # the builders-level convenience signature (Q_target before G).
    return rescale_velocities_to_virial(
        positions, velocities, masses, G=G, target_Q=Q_target, softening=softening
    )


def build_spatial_ic(
    profile: SpatialProfile,
    masses: Float[Array, "N"],
    velocity_df: VelocityDF,
    key: PRNGKeyArray,
    G: float,
    Q: Optional[float] = None,
    softening: float = 0.0,
    id_offset: int = 0,
    *,
    mass_scale_to_msun: float = 1.0,
) -> ICResult:
    """
    Build initial conditions from spatial profile and velocity DF.

    Args:
        profile: Spatial density profile (must implement SpatialProfile protocol)
        masses: Particle masses (N,) in the dynamical mass unit consistent with
            G and profile lengths. Passed unchanged to sampling and the result.
        velocity_df: Velocity distribution function (must implement VelocityDF protocol)
        key: JAX random key
        G: Gravitational constant (REQUIRED - no default)
        Q: Virial ratio target Q = T/|V| (None by default: preserves matched-DF
            velocities without post-hoc O(N^2) rescaling; pass 0.5 for explicit
            equilibrium rescaling)
        softening: Softening length used ONLY to virial-scale the IC under the same
            force law it will be integrated with (default: 0.0 = exact Newtonian,
            matching the analytic equilibrium DFs and collisional integration).
            Pass ε>0 for a collisionless science case so the IC is virialized
            consistently. This is a force-model knob (a future shared `ForceModel`
            will supply it); it is **not** stored on the returned `ICResult`.
        id_offset: Offset for particle IDs (default: 0)
        mass_scale_to_msun: Solar masses per dynamical mass unit, used only for
            ZAMS stellar labels. Default 1.0 assumes M_sun masses; for gram
            masses pass CGS.mass_scale_cgs / STELLAR.mass_scale_cgs. Stellar
            radii remain in R_sun, independent of the dynamical length unit.

    Returns:
        ICResult (pure physical state — no softening field)
    """
    N = masses.shape[0]

    # Split keys
    key_pos, key_vel = jax.random.split(key)

    # 1. Sample positions
    positions = profile.sample_positions(masses, key_pos)

    # 2. Sample velocities (G must be threaded through — see audit C1; without it
    #    the DF silently falls back to DEFAULT_UNITS.G and ignores the caller's units)
    velocities = velocity_df.sample_velocities(positions, masses, key_vel, G=G)

    # 3. Stellar radii: Tout et al. (1996) ZAMS (Anna, 2026-09-11)
    stellar_radii = zams_radius(masses * mass_scale_to_msun)

    # 4. Transform to COM frame
    positions, velocities = to_com_frame(positions, velocities, masses)

    # 5. Apply virial scaling under the given force law (ε=0 by default — exact
    #    Newtonian, consistent with the analytic equilibrium DFs).
    if Q is not None:
        velocities = virial_scale(positions, velocities, masses, Q, G, softening)

    # 6. Generate IDs
    ids = jnp.arange(id_offset, id_offset + N) if id_offset != 0 else None

    return ICResult(
        positions=positions,
        velocities=velocities,
        masses=masses,
        stellar_radii=stellar_radii,
        ids=ids,
    )


_MASS_PRESAMPLE = (
    8192  # systems presampled to estimate mean system mass for a TotalMass budget.
)


def _index_companions(comp, keep: Bool[Array, "N"]):
    """Boolean-index every field of a `CompanionElements` (eager budget cut)."""
    return jax.tree_util.tree_map(lambda x: x[keep], comp)


def _concat_companions(a, b):
    """Concatenate two `CompanionElements` along axis 0 (eager TotalMass top-up)."""
    return jax.tree_util.tree_map(lambda x, y: jnp.concatenate([x, y]), a, b)


def _draw_systems_for_target(target, primary_imf, companion_model, key, *, G, day):
    """Draw enough systems to fill `target` (in draw order).

    `Systems(n)` / `Stars(n)` are filled by a single draw of `n` systems (>=1 star
    per system guarantees >= n stars). `TotalMass(M)` over-draws from a mean-system-
    mass estimate and tops up until the mass budget is reached.

    Returns (m1, is_binary, CompanionElements), with masses in M_sun. G must
    therefore use M_sun as its mass unit and the requested length/time units.
    """
    if isinstance(target, (Systems, Stars)):
        km, kc = jax.random.split(key)
        m1 = primary_imf.sample(km, target.n)
        is_binary, comp = companion_model.sample(kc, m1, G=G, day_in_time_units=day)
        return m1, is_binary, comp

    if isinstance(target, TotalMass):
        key, kp, kc = jax.random.split(key, 3)
        m1_pre = primary_imf.sample(kp, _MASS_PRESAMPLE)
        _, comp_pre = companion_model.sample(kc, m1_pre, G=G, day_in_time_units=day)
        mbar = float(jnp.mean(m1_pre + comp_pre.m2))
        n = int(1.5 * target.m / max(mbar, 1e-12)) + 64
        m1_all = is_binary_all = comp_all = None
        while True:
            key, km, kc = jax.random.split(key, 3)
            m1 = primary_imf.sample(km, n)
            is_binary, comp = companion_model.sample(kc, m1, G=G, day_in_time_units=day)
            if m1_all is None:
                m1_all, is_binary_all, comp_all = m1, is_binary, comp
            else:
                m1_all = jnp.concatenate([m1_all, m1])
                is_binary_all = jnp.concatenate([is_binary_all, is_binary])
                comp_all = _concat_companions(comp_all, comp)
            if _target_satisfied(target, is_binary_all, m1_all + comp_all.m2):
                return m1_all, is_binary_all, comp_all
            n = max(n // 2, 64)  # smaller top-up batches

    raise TypeError(f"Unknown population target: {target!r}")


class _BinaryClusterConstruction(NamedTuple):
    """Shared products; all masses are native dynamical masses after budget cuts."""

    primary_masses: Float[Array, "S"]
    is_binary: Bool[Array, "S"]
    companion_elements: CompanionElements
    resolved: ResolvedBinaries


def _construct_binary_cluster(
    profile: SpatialProfile,
    velocity_df: VelocityDF,
    primary_imf,
    companion_model,
    target,
    key: PRNGKeyArray,
    *,
    units,
    Q: Optional[float],
    softening: float,
    compact: bool,
) -> _BinaryClusterConstruction:
    """Run the one physical construction shared by legacy and cataloged APIs."""

    G = units.G
    mass_scale_to_msun = units.mass_scale_cgs / STELLAR.mass_scale_cgs
    day_in_time_units = _SECONDS_PER_DAY / units.time_scale_cgs

    if not compact and not isinstance(target, Systems):
        raise ValueError(
            "compact=False (masked, differentiable output) requires a Systems(n) target; "
            "Stars/TotalMass have data-dependent counts and are eager-only (compact=True)."
        )

    key_draw, key_spatial = jax.random.split(key)
    m1, is_binary, comp = _draw_systems_for_target(
        target,
        primary_imf,
        companion_model,
        key_draw,
        G=G / mass_scale_to_msun,
        day=day_in_time_units,
    )
    system_masses = m1 + comp.m2

    if not isinstance(target, Systems):
        keep = _target_system_mask(target, is_binary, system_masses)
        m1 = m1[keep]
        is_binary = is_binary[keep]
        comp = _index_companions(comp, keep)
        system_masses = system_masses[keep]

    # Empirical companion laws and TotalMass budgets use solar masses. Convert
    # only after those decisions; sampled orbital lengths are already native.
    m1 = m1 / mass_scale_to_msun
    comp = comp._replace(m2=comp.m2 / mass_scale_to_msun)
    system_masses = system_masses / mass_scale_to_msun
    ic_sys = build_spatial_ic(
        profile,
        system_masses,
        velocity_df,
        key_spatial,
        G,
        Q=Q,
        softening=softening,
        mass_scale_to_msun=mass_scale_to_msun,
    )
    resolved = resolve_binary_components(
        ic_sys.positions,
        ic_sys.velocities,
        m1,
        comp.m2,
        is_binary,
        comp.a,
        comp.e,
        comp.inc,
        comp.Omega,
        comp.omega,
        comp.M_anom,
        G=G,
    )
    return _BinaryClusterConstruction(m1, is_binary, comp, resolved)


def build_binary_cluster(
    profile: SpatialProfile,
    velocity_df: VelocityDF,
    primary_imf,
    companion_model,
    target,
    key: PRNGKeyArray,
    *,
    units,
    Q: Optional[float] = 0.5,
    softening: float = 0.0,
    compact: bool = True,
):
    """Assemble a star cluster with a primordial binary population.

    Composes five independent axes: `profile` x `velocity_df` (spatial), `primary_imf`
    (the **primary**-star IMF — vary alpha freely), `companion_model` (the single owner
    of the binary statistics: f_b -> is_binary AND q -> m2, P -> a, e, orientation), and
    `target` (what the population size holds fixed).

    Pipeline: draw `target`-many systems -> `companion_model.sample` -> system masses
    `m1 + m2` -> budget cut -> `build_spatial_ic` on the system masses (COMs virialized
    treating binaries as point masses, eps=0 by default) -> `resolve_binary_components`
    places each binary's two components around its COM (COM preserved exactly).

    **Conventions.** `primary_imf` is the IMF of *primaries*; companions are generated
    conditionally (`m2 = q*m1`, with `q | M1` from the companion model), so the all-stars
    mass function is a *derived* consequence — not the input IMF (Rosen, *Confidently
    Wrong*, S9.6; the conditional `q | M1` parameterization follows Moe & Di Stefano 2017).
    The COM virialization treats each binary as a single CoM particle and replaces it with
    its two constituents only at the end (the McLuster convention, Kuepper+2011 SA8);
    internal binary binding energy is a separate reservoir untouched by `Q` (measure it
    with `binaries.diagnostics`).

    Args:
        profile, velocity_df: spatial profile + velocity DF for the system COMs.
        primary_imf: primary-star IMF with `sample(key, n) -> m1 [Msun]`.
        companion_model: a `CompanionModel` (e.g. `IndependentCompanions`, `MoeCompanions`)
            owning multiplicity + (q, P, e); `sample(key, m1, *, G, day_in_time_units)
            -> (is_binary, CompanionElements)`. No separate `binary_fraction` arg — f_b
            lives in the model (Moe sets it from the masses).
        target: population-size budget — `Systems(n)` (count systems; companions not
            counted; the only differentiable / `compact=False` target), `Stars(n)` (count
            resolved stars, companions included), or `TotalMass(M)` [Msun]. Stars/TotalMass
            have data-dependent counts and are **eager only** (`compact=True`).
        key: JAX random key.
        units: `UnitSystem` supplying G and mass/length/time scales. IMF and
            companion masses and TotalMass budgets stay in M_sun. The builder
            converts masses to native units for dynamics and the result; it
            supplies the companion's Kepler calculation with G in native
            length/time units per M_sun. Stellar labels remain in R_sun.
        Q: system-level virial ratio target (0.5 = equilibrium; None to disable).
        softening: virial-scaling softening for the COM cluster (default 0 = exact; NOT stored).
        compact: True (default) -> eagerly compacted `ICResult`; False -> the masked
            fixed-shape `ResolvedBinaries` (jit/grad-safe; requires a `Systems` target).

    Returns:
        `ICResult` (compact=True) or `ResolvedBinaries` (compact=False).
    """
    construction = _construct_binary_cluster(
        profile,
        velocity_df,
        primary_imf,
        companion_model,
        target,
        key,
        units=units,
        Q=Q,
        softening=softening,
        compact=compact,
    )
    resolved = construction.resolved

    if not compact:
        return resolved

    # 5. Eager compaction -> real-particle ICResult (one-shot; dynamic shape).
    mask = resolved.is_real
    masses = resolved.masses[mask]
    return ICResult(
        positions=resolved.positions[mask],
        velocities=resolved.velocities[mask],
        masses=masses,
        stellar_radii=zams_radius(
            masses * (units.mass_scale_cgs / STELLAR.mass_scale_cgs)
        ),
        ids=jnp.arange(masses.shape[0]),
        primordial_system_id=resolved.primordial_system_id[mask],
        is_primordial_secondary=resolved.is_primordial_secondary[mask],
    )


def build_cataloged_binary_cluster(
    profile: SpatialProfile,
    velocity_df: VelocityDF,
    primary_imf,
    companion_model,
    target,
    key: PRNGKeyArray,
    *,
    units,
    Q: Optional[float] = 0.5,
    softening: float = 0.0,
    compact: bool = True,
) -> CatalogedBinaryClusterIC:
    """Build binary-cluster ICs with stable system-level birth provenance.

    This opt-in API executes the same physical construction as
    :func:`build_binary_cluster` but always returns
    :class:`CatalogedBinaryClusterIC`.  Sampled orbital elements and the
    initial periapsis contact margin are retained in ``primordial_systems``.
    The catalog is generation provenance, not a claim that the pair remains
    bound and not a downstream numerical-owner assignment.

    ``compact=True`` returns real particles only.  ``compact=False`` retains
    two interleaved slots per primordial system and is available only with a
    fixed-shape :class:`Systems` target.

    IMF/companion inputs and TotalMass budgets use M_sun, as in the legacy
    builder. Returned masses are native dynamical masses; radii remain R_sun.
    Orbital semimajor axes and contact margins use the position length unit.
    """

    from jaxstro.constants import RSUN_CM

    construction = _construct_binary_cluster(
        profile,
        velocity_df,
        primary_imf,
        companion_model,
        target,
        key,
        units=units,
        Q=Q,
        softening=softening,
        compact=compact,
    )
    m1 = construction.primary_masses
    is_binary = construction.is_binary
    comp = construction.companion_elements
    resolved = construction.resolved
    system_count = m1.shape[0]

    primary_ids = 2 * jnp.arange(system_count, dtype=jnp.int64)
    secondary_ids = primary_ids + 1
    component_particle_ids = jnp.stack(
        [primary_ids, jnp.where(is_binary, secondary_ids, -1)], axis=1
    )
    component_active = jnp.stack([jnp.ones_like(is_binary), is_binary], axis=1)

    mass_scale_to_msun = units.mass_scale_cgs / STELLAR.mass_scale_cgs
    primary_radii = zams_radius(m1 * mass_scale_to_msun)
    secondary_radii = jnp.where(
        is_binary, zams_radius(comp.m2 * mass_scale_to_msun), 0.0
    )
    radius_to_position = RSUN_CM / units.length_scale_cgs
    contact_margins = periapsis_contact_margin(
        comp.a,
        comp.e,
        primary_radii * radius_to_position,
        secondary_radii * radius_to_position,
    )

    def binary_or_zero(value):
        return jnp.where(is_binary, value, 0.0)

    catalog = PrimordialSystemCatalog(
        system_ids=jnp.arange(system_count, dtype=jnp.int64),
        is_binary=is_binary,
        component_particle_ids=component_particle_ids,
        component_active=component_active,
        semimajor_axes=binary_or_zero(comp.a),
        eccentricities=binary_or_zero(comp.e),
        inclinations=binary_or_zero(comp.inc),
        longitudes_ascending_node=binary_or_zero(comp.Omega),
        arguments_periapsis=binary_or_zero(comp.omega),
        mean_anomalies=binary_or_zero(comp.M_anom),
        periapsis_contact_margins=binary_or_zero(contact_margins),
    )

    masked_ids = jnp.arange(2 * system_count, dtype=jnp.int64)
    masked_radii = zams_radius(resolved.masses * mass_scale_to_msun)
    if compact:
        mask = resolved.is_real
        return CatalogedBinaryClusterIC(
            positions=resolved.positions[mask],
            velocities=resolved.velocities[mask],
            masses=resolved.masses[mask],
            stellar_radii=masked_radii[mask],
            ids=masked_ids[mask],
            is_real=jnp.ones_like(resolved.masses[mask], dtype=bool),
            primordial_system_id=resolved.primordial_system_id[mask],
            is_primordial_secondary=resolved.is_primordial_secondary[mask],
            primordial_systems=catalog,
        )

    return CatalogedBinaryClusterIC(
        positions=resolved.positions,
        velocities=resolved.velocities,
        masses=resolved.masses,
        stellar_radii=masked_radii,
        ids=masked_ids,
        is_real=resolved.is_real,
        primordial_system_id=resolved.primordial_system_id,
        is_primordial_secondary=resolved.is_primordial_secondary,
        primordial_systems=catalog,
    )


__all__ = [
    "Systems",
    "Stars",
    "TotalMass",
    "ICResult",
    "compute_stellar_radii",
    "compute_kinetic_energy",
    "compute_potential_energy",
    "to_com_frame",
    "virial_scale",
    "build_spatial_ic",
    "build_binary_cluster",
    "build_cataloged_binary_cluster",
]
