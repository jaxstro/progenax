"""Convenience cluster-IC builders (thin, differentiable sugar over build_spatial_ic).

Public API: build_cluster, matched_velocity_df, RotationSpec, ClusterParams,
build_cluster_from_params, and the named aliases build_{plummer,king,eff,michie,limepy}_cluster.

Design: internal design note (round-2 addendum).
"""

from __future__ import annotations

from typing import Optional, Union

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.units import STELLAR
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray

from .builders import ICResult, build_spatial_ic
from .defaults import DEFAULT_UNITS
from .kinematics import (
    EFFVelocityDF,
    KingVelocityDF,
    LIMEPYVelocityDF,
    MichieVelocityDF,
    PlummerVelocityDF,
    apply_lynden_bell_rotation,
)
from .numerics import require_positive
from .profiles import (
    EFFProfile,
    KingProfile,
    LIMEPYProfile,
    MichieProfile,
    PlummerProfile,
)
from .protocols import SpatialProfile, VelocityDF
from .stellar import zams_radius

__all__ = [
    "build_cluster",
    "matched_velocity_df",
    "RotationSpec",
    "ClusterParams",
    "build_cluster_from_params",
    "build_plummer_cluster",
    "build_king_cluster",
    "build_eff_cluster",
    "build_michie_cluster",
    "build_limepy_cluster",
]


def matched_velocity_df(
    profile: SpatialProfile,
    anisotropy_radius: Optional[ArrayLike] = None,
) -> VelocityDF:
    """Return the equilibrium velocity DF whose scale params match `profile` exactly.

    Kills the r_h-desync footgun: the DF reads the profile's OWN scale fields, so a
    Plummer profile can never be paired with a mismatched-r_h DF.

    `anisotropy_radius` (Osipkov-Merritt r_a; β(r)=r²/(r²+r_a²)) is valid ONLY for
    Plummer/EFF (whose base DFs are isotropic and OM-augmentable). King is isotropic;
    Michie/LIMEPY carry their anisotropy intrinsically (set `r_a` on the profile via
    `from_W0_rc(..., r_a=...)`), so passing `anisotropy_radius` for those is an ERROR
    (no silent ignore).

    Returns the equilibrium velocity DF whose scale params and ODE grid match ``profile``.
    """
    if isinstance(profile, PlummerProfile):
        return PlummerVelocityDF(r_h=profile.r_h, anisotropy_radius=anisotropy_radius)
    if isinstance(profile, EFFProfile):
        return EFFVelocityDF(
            a=profile.a,
            gamma=profile.gamma,
            r_t=profile.r_t,
            anisotropy_radius=anisotropy_radius,
        )
    # --- isotropic / intrinsically-anisotropic models: anisotropy_radius is invalid ---
    if anisotropy_radius is not None:
        raise ValueError(
            f"anisotropy_radius is only valid for Plummer/EFF DFs; got "
            f"{type(profile).__name__}. King is isotropic; for Michie/LIMEPY set the "
            f"anisotropy radius r_a on the profile (e.g. "
            f"{type(profile).__name__}.from_W0_rc(..., r_a=...))."
        )
    if isinstance(profile, KingProfile):
        return KingVelocityDF.from_profile(profile)
    if isinstance(profile, MichieProfile):
        return MichieVelocityDF.from_profile(profile)
    if isinstance(profile, LIMEPYProfile):
        return LIMEPYVelocityDF.from_profile(profile)
    raise TypeError(
        f"matched_velocity_df: unknown profile type {type(profile).__name__}. "
        f"Supported: Plummer, EFF, King, Michie, LIMEPY."
    )


def _resolve_masses(masses, n, imf, key, *, mass_scale_to_msun):
    """Return native masses and spatial key; IMF/equal-star inputs are in M_sun."""
    if masses is not None:
        if n is not None:
            raise ValueError("pass exactly one of `masses` or `n` (got both).")
        if imf is not None:
            raise ValueError(
                "`imf` requires `n` (the count to sample); pass `n=...`, not `masses=...`."
            )
        return masses, key
    if n is None:
        raise ValueError("pass exactly one of `masses` or `n` (got neither).")
    if imf is None:
        return jnp.ones(n) / mass_scale_to_msun, key  # physical 1 M_sun each
    key_imf, key_spatial = jax.random.split(key)
    return imf.sample(key_imf, n) / mass_scale_to_msun, key_spatial


def build_cluster(
    profile: SpatialProfile,
    *,
    key: PRNGKeyArray,
    masses: Optional[Float[Array, "N"]] = None,
    n: Optional[int] = None,
    imf=None,
    units=None,
    Q: Optional[float] = None,
    anisotropy_radius: Optional[Float[Array, ""]] = None,
    tidal_radius: Optional[Float[Array, ""]] = None,
    tidal_mass: str = "fixed",
    rotation: Optional[Union[float, RotationSpec]] = None,
    softening: float = 0.0,
) -> ICResult:
    """Build a single-population IC with a scale-matched velocity distribution.

    Resolves masses, pairs the profile through :func:`matched_velocity_df`, and
    delegates sampling, center-of-mass subtraction and optional velocity
    rescaling to :func:`build_spatial_ic`. Tidal cuts and rotation follow.

    Args:
        profile: Plummer, King, EFF, Michie or LIMEPY profile instance. Custom
            profile/DF pairs use :func:`build_spatial_ic` directly.
        key: JAX random key. An IMF draw splits it into mass and spatial keys;
            supplied masses or equal masses pass it directly to spatial sampling.
        masses: Particle masses of shape (N,). Choose exactly one of ``masses``
            and ``n``. Supplied masses use the chosen dynamical mass unit.
        n: Particle count when ``masses`` is omitted; static under JIT. Without
            ``imf``, each star has physical mass 1 M_sun, converted to native units.
        imf: Mass sampler providing ``sample(key, n)`` in M_sun; draws are
            converted to native units. Requires ``n`` and cannot accompany
            supplied ``masses``. Default None.
        units: UnitSystem supplying G and mass_scale_cgs; None resolves to
            DEFAULT_UNITS (STELLAR: M_sun, pc, Myr). Supplied masses, profile
            lengths and modifier parameters must use this system's units.
        Q: Target energy ratio T/abs(V), with T the kinetic energy and V the
            gravitational potential energy. Default None skips post-hoc velocity
            rescaling while preserving center-of-mass subtraction; pass 0.5 for
            explicit equilibrium rescaling.
        anisotropy_radius: Osipkov-Merritt radius in profile length units for
            Plummer/EFF; None is isotropic. Michie/LIMEPY use their profile's r_a.
        tidal_radius: Optional Plummer truncation radius ``r_t`` in profile length
            units. Radii are drawn from the truncated profile,
            ``r_i = F^{-1}(u_i F(r_t))``, so all N stars are drawn inside ``r_t``
            (before the centre-of-mass shift, which moves them by
            ``O(r_t/sqrt(N))``) and every radius is a smooth function of ``r_t``
            (exact pathwise derivative). Velocities are drawn from the parent (untruncated)
            Plummer DF at each radius; this is NOT a stationary equilibrium, and
            the result reports the mass fraction unbound in the truncated
            potential. Q, if given, is applied to the truncated cluster. Native
            truncated profiles reject this modifier.
        tidal_mass: What ``r_t`` holds fixed. ``"fixed"`` (default, for
            inference on an observed catalogue): the N supplied masses are kept,
            so the total mass does not depend on ``r_t`` and the parent Plummer
            has mass ``M/F(r_t)``. ``"parent"`` (forward models of a stripped
            cluster): the supplied masses describe the parent of mass ``M``; each
            star carries the mass weight ``m_i F(r_t)``, so the bound mass is
            ``M F(r_t)`` and ``dM/dr_t = M f(r_t)`` (the boundary flux) appears
            exactly. Stellar radii always use the supplied masses.
        rotation: Optional Lynden-Bell (1960) rotation: a reversal probability
            ``lam`` in [0, 1] about the z axis, or a :class:`RotationSpec`. Stars
            with ``L_z < 0`` have ``v_phi`` reflected with probability ``lam``; the
            result is an exact rotating equilibrium with the same density and Q.
            Applied last.
        softening: Length used for potential energy during rescaling, default
            0.0. It is not stored on the returned IC.

    Returns:
        :class:`ICResult` with positions and velocities (N, 3), masses (N,)
        and ZAMS stellar radii (N,) [R_sun]. With ``tidal_radius`` it also carries
        ``unbound_mass_fraction``.

    Raises:
        ValueError: Incompatible mass/count/IMF selection, unsupported anisotropy
            or tidal modifier, or an unknown ``tidal_mass``.
        TypeError: Profile type unsupported by :func:`matched_velocity_df`.

    Notes:
        Supplied masses and profile lengths are not converted. For stellar
        labels, native masses are converted to M_sun before :func:`zams_radius`;
        its output stays in R_sun. Profile/DF domain restrictions still apply.
        A target Q sets an energy ratio; it does not certify stationarity.
        Rotation leaves every star's speed, and so Q, unchanged. To cut an
        existing catalogue use :func:`apply_tidal_truncation`, whose membership
        step refuses differentiation.
    """
    units = DEFAULT_UNITS if units is None else units
    mass_scale_to_msun = units.mass_scale_cgs / STELLAR.mass_scale_cgs
    masses, key_spatial = _resolve_masses(
        masses, n, imf, key, mass_scale_to_msun=mass_scale_to_msun
    )
    df = matched_velocity_df(profile, anisotropy_radius)
    if tidal_radius is None:
        ic = build_spatial_ic(
            profile,
            masses,
            df,
            key_spatial,
            G=units.G,
            Q=Q,
            softening=softening,
            mass_scale_to_msun=mass_scale_to_msun,
        )
    else:
        ic = _build_truncated_plummer(
            profile,
            masses,
            df,
            key_spatial,
            tidal_radius,
            tidal_mass,
            G=units.G,
            Q=Q,
            softening=softening,
            mass_scale_to_msun=mass_scale_to_msun,
        )

    if rotation is None:
        return ic  # base case: bit-identical to build_spatial_ic without rotation
    # The reversal uniforms come from their own stream of the caller's key, so the
    # catalogue they act on is the non-rotating build's, star for star.
    return _apply_rotation(ic, rotation, jax.random.fold_in(key, _ROTATION_STREAM))


class _TruncatedPlummerPositions(eqx.Module):
    """Spatial sampler for a Plummer profile truncated at ``r_t`` (internal)."""

    profile: PlummerProfile
    r_t: Float[Array, ""]

    def sample_positions(self, masses, key):
        return self.profile.sample_positions_truncated(masses, key, self.r_t)


class _ParentMassDF(eqx.Module):
    """Velocity DF evaluated for the parent cluster of mass ``sum(masses) * factor``."""

    df: VelocityDF
    factor: Float[Array, ""]

    def sample_velocities(self, positions, masses, key, G):
        return self.df.sample_velocities(positions, masses * self.factor, key, G=G)


def _plummer_unbound_mass_fraction(positions, velocities, masses, a, r_t, M_parent, G):
    """Mass fraction with E >= 0 in the truncated Plummer potential.

    Inside ``r_t`` the truncated potential is the parent's plus the constant
    ``G M_p a^2 / (r_t^2 + a^2)^{3/2}`` removed with the outer shell.
    """
    r2 = jnp.sum(positions**2, axis=1)
    s3 = (r_t**2 + a**2) ** 1.5
    phi = -G * M_parent / jnp.sqrt(r2 + a**2) + G * M_parent * a**2 / s3
    energy = 0.5 * jnp.sum(velocities**2, axis=1) + phi
    return jnp.sum(jnp.where(energy >= 0.0, masses, 0.0)) / jnp.sum(masses)


def _build_truncated_plummer(
    profile,
    masses,
    df,
    key,
    tidal_radius,
    tidal_mass,
    *,
    G,
    Q,
    softening,
    mass_scale_to_msun,
):
    if isinstance(profile, _TRUNCATED_PROFILES):
        raise ValueError(
            f"{type(profile).__name__} is already tidally truncated (native r_t); passing "
            f"tidal_radius would double-truncate. For a stationary truncated equilibrium set "
            f"r_t on the profile instead."
        )
    if not isinstance(profile, PlummerProfile):
        raise ValueError(
            f"tidal_radius is implemented for PlummerProfile only, got {type(profile).__name__}"
        )
    if tidal_mass not in ("fixed", "parent"):
        raise ValueError(f"tidal_mass must be 'fixed' or 'parent', got {tidal_mass!r}")
    require_positive(tidal_radius, "tidal_radius")
    r_t = jnp.asarray(tidal_radius, dtype=jnp.result_type(float))
    F_t = profile.enclosed_mass_fraction(r_t)
    kept = masses if tidal_mass == "fixed" else masses * F_t
    ic = build_spatial_ic(
        _TruncatedPlummerPositions(profile, r_t),
        kept,
        _ParentMassDF(df, 1.0 / F_t),
        key,
        G=G,
        Q=Q,
        softening=softening,
        mass_scale_to_msun=mass_scale_to_msun,
    )
    unbound = _plummer_unbound_mass_fraction(
        ic.positions,
        ic.velocities,
        ic.masses,
        profile.a,
        r_t,
        jnp.sum(kept) / F_t,
        G,
    )
    return eqx.tree_at(
        lambda x: (x.stellar_radii, x.unbound_mass_fraction),
        ic,
        (zams_radius(masses * mass_scale_to_msun), unbound),
        is_leaf=lambda x: x is None,
    )


class RotationSpec(eqx.Module):
    """Lynden-Bell (1960) rotation: reversal probability ``lam`` about ``axis``.

    Stars circulating against ``axis`` have their azimuthal velocity reflected with
    probability ``lam`` (0 <= lam <= 1), giving the equilibrium
    ``f = f_2 [1 + lam Sgn(L_z)]`` of the non-rotating model ``f_2``. Density,
    potential, energies and Q are unchanged. ``lam`` acts through discrete labels:
    differentiate it with :func:`~progenax.kinematics.rotation.lynden_bell_rotation_surrogate`
    (a gradient through the build raises).
    """

    lam: Float[Array, ""]
    # Array class-defaults are rejected by eqx/dataclasses ("mutable default ... use
    # default_factory"), so the z-hat axis is supplied via a default_factory.
    axis: Float[Array, "3"] = eqx.field(
        default_factory=lambda: jnp.array([0.0, 0.0, 1.0])
    )

    def __post_init__(self):
        try:
            lam = float(self.lam)
        except (jax.errors.ConcretizationTypeError, TypeError):
            return  # traced lam: the range is the caller's contract under JIT
        if not 0.0 <= lam <= 1.0:
            raise ValueError(
                f"RotationSpec.lam is a reversal probability in [0, 1], got {lam}"
            )


# All non-Plummer build_cluster profiles carry a native truncation radius r_t, so the
# `tidal_radius` modifier would double-truncate them (audit-S4 inner cut) or be a silent
# outer no-op. `tidal_radius` is therefore valid ONLY for Plummer (the one untruncated
# profile); the truncated families set r_t on the profile (already differentiable for
# inference). King/Michie/LIMEPY derive r_t from where ψ→0; EFF's r_t is a prescribed
# truncation — both make `tidal_radius` illegitimate.
_TRUNCATED_PROFILES = (KingProfile, LIMEPYProfile, MichieProfile, EFFProfile)

# fold_in label of the PRNG stream for Lynden-Bell reversal uniforms (an RNG stream
# identifier, not a physical or numerical constant).
_ROTATION_STREAM = 0x4C42


def _apply_rotation(ic, rotation, key):
    spec = (
        rotation if isinstance(rotation, RotationSpec) else RotationSpec(lam=rotation)
    )
    u_reverse = jax.random.uniform(key, (ic.positions.shape[0],), dtype=jnp.float64)
    velocities = apply_lynden_bell_rotation(
        ic.velocities, ic.positions, u_reverse, spec.lam, spec.axis
    )
    return eqx.tree_at(lambda x: x.velocities, ic, velocities)


def build_plummer_cluster(*, key, masses=None, n=None, r_h=1.0, imf=None, **kw):
    """Build a Plummer IC through :func:`build_cluster`.

    Args:
        key: JAX random key.
        masses: Mass array (N,); choose exactly one of ``masses`` and ``n``.
        n: Static sample count; absent ``imf``, each star has physical mass 1 M_sun.
        r_h: Three-dimensional half-mass radius in length units, default 1.0.
        imf: Optional mass sampler; requires ``n``.
        **kw: :func:`build_cluster` options, including units, Q, anisotropy_radius,
            tidal_radius, tidal_mass, rotation and softening. Q defaults to None
            (no post-hoc velocity rescaling); pass Q=0.5 to rescale.

    Returns:
        :class:`ICResult` with the units, shapes and modifier behavior documented
        by :func:`build_cluster`.
    """
    return build_cluster(
        PlummerProfile(r_h=r_h), key=key, masses=masses, n=n, imf=imf, **kw
    )


def build_king_cluster(*, key, masses=None, n=None, W0=7.0, r_c=1.0, imf=None, **kw):
    """Build an isotropic King IC through :func:`build_cluster`.

    Args:
        key: JAX random key.
        masses: Mass array (N,); choose exactly one of ``masses`` and ``n``.
        n: Static sample count; absent ``imf``, each star has physical mass 1 M_sun.
        W0: Dimensionless central potential, default 7.0.
        r_c: King core-radius scale in length units, default 1.0.
        imf: Optional mass sampler; requires ``n``.
        **kw: :func:`build_cluster` options. Q defaults to None (no post-hoc
            velocity rescaling); pass Q=0.5 to rescale. anisotropy_radius and
            tidal_radius are rejected.

    Returns:
        :class:`ICResult` with the units, shapes and modifier behavior documented
        by :func:`build_cluster`.

    Notes:
        :meth:`KingProfile.from_W0_rc` derives the tidal radius as the root of the
        Poisson solution; the matched DF reuses that solution.
    """
    return build_cluster(
        KingProfile.from_W0_rc(W0=W0, r_c=r_c),
        key=key,
        masses=masses,
        n=n,
        imf=imf,
        **kw,
    )


def build_eff_cluster(
    *, key, masses=None, n=None, a=1.0, gamma=3.0, r_t=10.0, imf=None, **kw
):
    """Build a truncated EFF IC through :func:`build_cluster`.

    Args:
        key: JAX random key.
        masses: Mass array (N,); choose exactly one of ``masses`` and ``n``.
        n: Static sample count; absent ``imf``, each star has physical mass 1 M_sun.
        a: EFF scale radius in length units, default 1.0.
        gamma: Dimensionless projected-density slope, default 3.0.
        r_t: Prescribed truncation radius in length units, default 10.0.
        imf: Optional mass sampler; requires ``n``.
        **kw: :func:`build_cluster` options, including anisotropy_radius for
            Osipkov-Merritt velocities. Q defaults to None (no post-hoc velocity
            rescaling); pass Q=0.5 to rescale. The additional tidal_radius modifier
            is rejected.

    Returns:
        :class:`ICResult` with the units, shapes and modifier behavior documented
        by :func:`build_cluster`. EFF profile/DF boundary limitations still apply.
    """
    return build_cluster(
        EFFProfile(a=a, gamma=gamma, r_t=r_t),
        key=key,
        masses=masses,
        n=n,
        imf=imf,
        **kw,
    )


def build_michie_cluster(
    *, key, masses=None, n=None, W0=7.0, r_c=1.0, r_a=8.0, imf=None, **kw
):
    """Build a Michie-King IC through :func:`build_cluster`.

    Args:
        key: JAX random key.
        masses: Mass array (N,); choose exactly one of ``masses`` and ``n``.
        n: Static sample count; absent ``imf``, each star has physical mass 1 M_sun.
        W0: Dimensionless central potential, default 7.0.
        r_c: Core-radius scale in length units, default 1.0.
        r_a: Intrinsic Michie anisotropy radius in length units, default 8.0.
        imf: Optional mass sampler; requires ``n``.
        **kw: :func:`build_cluster` options. Q defaults to None (no post-hoc
            velocity rescaling); pass Q=0.5 to rescale. anisotropy_radius and
            tidal_radius are rejected.

    Returns:
        :class:`ICResult` with the units, shapes and modifier behavior documented
        by :func:`build_cluster`.

    Notes:
        :meth:`MichieProfile.from_W0_rc` derives the tidal radius using its
        default solve settings and concrete-input non-truncation guard.
        Consult :func:`matched_velocity_df` for custom profile solve domains.
    """
    return build_cluster(
        MichieProfile.from_W0_rc(W0=W0, r_c=r_c, r_a=r_a),
        key=key,
        masses=masses,
        n=n,
        imf=imf,
        **kw,
    )


def build_limepy_cluster(
    *, key, masses=None, n=None, W0=5.0, g=1.0, r_c=1.0, r_a=None, imf=None, **kw
):
    """Build a single-component LIMEPY IC through :func:`build_cluster`.

    Args:
        key: JAX random key.
        masses: Mass array (N,); choose exactly one of ``masses`` and ``n``.
        n: Static sample count; absent ``imf``, each star has physical mass 1 M_sun.
        W0: Dimensionless central potential, default 5.0.
        g: Dimensionless lowering index, default 1.0 (King energy cutoff).
        r_c: Core-radius scale in length units, default 1.0.
        r_a: Intrinsic anisotropy radius in length units; default None is
            isotropic. Use this parameter rather than anisotropy_radius.
        imf: Optional mass sampler; requires ``n``.
        **kw: :func:`build_cluster` options. Q defaults to None (no post-hoc
            velocity rescaling); pass Q=0.5 to rescale. anisotropy_radius and
            tidal_radius are rejected.

    Returns:
        :class:`ICResult` with the units, shapes and modifier behavior documented
        by :func:`build_cluster`.

    Notes:
        :meth:`LIMEPYProfile.from_W0_rc` uses its default solve settings and
        derives the tidal radius. Consult :func:`matched_velocity_df` for custom
        profile solve domains. Stellar masses share this one spatial/velocity
        population; multicomponent equilibrium uses MultiComponentCluster.
    """
    return build_cluster(
        LIMEPYProfile.from_W0_rc(W0=W0, g=g, r_c=r_c, r_a=r_a),
        key=key,
        masses=masses,
        n=n,
        imf=imf,
        **kw,
    )


class ClusterParams(eqx.Module):
    """Differentiable θ-PyTree: profile + named modifier knobs (see design doc).

    jax.grad over a ClusterParams gives joint gradients over the profile's float leaves AND
    any non-None modifier (the structure declares which params are free). `tidal_mass`/
    `softening` are static config -> kwargs of build_cluster_from_params, not fields.
    """

    profile: SpatialProfile
    anisotropy_radius: Optional[Float[Array, ""]] = None
    tidal_radius: Optional[Float[Array, ""]] = None
    rotation: Optional[Union[float, RotationSpec]] = None
    Q: Optional[float] = None


def build_cluster_from_params(
    params: ClusterParams,
    *,
    key,
    masses=None,
    n=None,
    imf=None,
    units=None,
    tidal_mass: str = "fixed",
    softening: float = 0.0,
) -> ICResult:
    """Unpack a ClusterParams θ-PyTree into build_cluster (the inference forward map)."""
    return build_cluster(
        params.profile,
        key=key,
        masses=masses,
        n=n,
        imf=imf,
        units=units,
        anisotropy_radius=params.anisotropy_radius,
        tidal_radius=params.tidal_radius,
        rotation=params.rotation,
        Q=params.Q,
        tidal_mass=tidal_mass,
        softening=softening,
    )
