# progenax/src/progenax/profiles/density_poisson.py
"""Domain of a prescribed-density multi-component equilibrium (Engine B).

Domain (design decision 2, "derived"): a component's extent is part of the
prescribed model. Plummer is infinite (extent None); EFF and King end at their own
r_t. The cluster edge r_t is the max over finite component extents; if ALL
components are infinite, the radius enclosing ``f_enc`` of the summed analytic
mass. An explicit ``r_t=`` override wins, but a King component whose natural r_t
exceeds the override raises (no silent re-truncation of a lowered-Maxwellian edge).
``r_t = inf`` is the untruncated cluster (Plummer components only).

The shared potential itself is :class:`progenax.profiles.shared_poisson.SharedPoissonSolution`.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from progenax.profiles.eff import EFFProfile
from progenax.profiles.king import KingProfile
from progenax.profiles.plummer import PlummerProfile

_SUPPORTED = "PlummerProfile, EFFProfile, KingProfile"


def _is_infinite(r_t) -> bool:
    """``True`` for a concrete ``r_t = inf``. The untruncated domain is a construction
    choice, decided on the caller's value before any conversion: inside ``jit`` even
    ``jnp.asarray(inf)`` is a tracer, and a traced ``r_t`` is a finite radius."""
    if r_t is None or isinstance(r_t, jax.core.Tracer):
        return False
    return bool(np.isinf(np.asarray(r_t)))


def component_extent(profile) -> Float[Array, ""] | None:
    """Natural radial extent of a prescribed-density component.

    Plummer -> None (infinite); EFF/King -> their own truncation radius r_t.
    Raises TypeError for profiles outside the Engine B v1 set.
    """
    if isinstance(profile, PlummerProfile):
        return None
    if isinstance(profile, (EFFProfile, KingProfile)):
        return profile.r_t
    raise TypeError(
        f"Engine B does not support {type(profile).__name__}; supported density "
        f"components are: {_SUPPORTED}."
    )


def _analytic_enclosed_fraction(profile, r: Float[Array, ""]) -> Float[Array, ""]:
    """Analytic M(<r)/M(inf) for an infinite-extent component (Plummer only)."""
    if isinstance(profile, PlummerProfile):
        x = r / profile.a
        return x**3 / (1.0 + x**2) ** 1.5
    raise TypeError(  # pragma: no cover - guarded by component_extent dispatch
        f"No analytic enclosed-mass fraction for {type(profile).__name__}."
    )


def derive_r_t(profiles, mass_fractions, r_t=None, f_enc: float = 0.995):
    """Resolve the cluster truncation radius r_t (design decision 2, derived).

    Returns ``(r_t, provenance)`` where provenance is a static string naming the
    rule that set the domain: explicit "override", maximum finite component
    extent, or the ``f_enc`` summed-mass radius for an all-infinite mix.

    An explicit override wins, BUT a King component whose natural r_t exceeds the
    override raises ValueError: a King model's lowered-Maxwellian edge is part of
    the prescribed physics and must not be silently re-truncated. The
    override/conflict branch requires a CONCRETE r_t -- domain resolution is a
    construction-time decision, not a traced quantity.

    Differentiability, branch by branch:

    - override: r_t is supplied, so there is nothing to differentiate.
    - finite extents: ``rt_arr = jnp.max(...)`` DOES carry a gradient to whichever
      component sets the maximum. Provenance names the rule and candidates,
      independent of dynamic extent values.
    - all infinite: differentiable via the implicit function theorem (see the
      Newton step below). Plain bisection would silently return a ZERO gradient.
    """
    extents = [component_extent(p) for p in profiles]

    if _is_infinite(r_t):
        # Kept a Python float, so the shared solve still sees it as concrete.
        return float("inf"), "untruncated (explicit r_t = inf)"
    if r_t is not None:
        rt_arr = jnp.asarray(r_t)
        for j, (p, ext) in enumerate(zip(profiles, extents)):
            if not isinstance(p, KingProfile):
                continue
            # component_extent returns r_t (never None) for a KingProfile.
            assert ext is not None
            if float(ext) > float(rt_arr) * (1.0 + 1e-12):
                raise ValueError(
                    f"r_t override {float(rt_arr):.6g} would re-truncate the King "
                    f"component {j} (natural r_t = {float(ext):.6g}). A King model's "
                    f"edge is part of the prescribed physics -- raise the override "
                    f"to >= the King r_t or drop it."
                )
        # Provenance carries the RULE only, never the float value: the string
        # is a STATIC PyTree field, so embedding the number would give models
        # differing only in r_t distinct treedefs (per-value recompiles,
        # vmap/stack breakage). The value itself is dynamic data (the r_t field).
        return rt_arr, "override (explicit r_t)"

    finite = [
        (j, p, ext)
        for j, (p, ext) in enumerate(zip(profiles, extents))
        if ext is not None
    ]
    if finite:
        rt_arr = jnp.max(jnp.stack([jnp.asarray(ext) for _, _, ext in finite]))
        candidates = ", ".join(
            f"{type(p).__name__} component {j}" for j, p, _ in finite
        )
        prov = f"maximum finite extent ({candidates})"
        return rt_arr, prov

    # All components infinite (pure Plummer mix): radius enclosing f_enc of the
    # summed analytic mass, via a fixed 80-step bisection (jax.lax.scan) for the
    # VALUE plus one Newton step for the GRADIENT -- see below.
    mass_fractions = jnp.asarray(mass_fractions)
    hi0 = 1e4 * jnp.max(jnp.stack([p.a for p in profiles]))

    def summed_enclosed(r):
        return sum(
            mass_fractions[j] * _analytic_enclosed_fraction(p, r)
            for j, p in enumerate(profiles)
        ) / jnp.sum(mass_fractions)

    def step(carry, _):
        lo, hi = carry
        mid = 0.5 * (lo + hi)
        below = summed_enclosed(mid) < f_enc
        return (jnp.where(below, mid, lo), jnp.where(below, hi, mid)), None

    (lo, hi), _ = jax.lax.scan(step, (jnp.zeros(()), hi0), None, length=80)

    # Bisection alone has NO usable derivative: its answer is built purely from
    # arithmetic on the bracket endpoints, and the profile parameters enter only
    # through the hard comparison `summed_enclosed(mid) < f_enc`, whose gradient
    # is zero. That leaves r_t = c * hi0 with c piecewise-constant, so d c/d(params)
    # is silently dropped -- the value stays accurate to ~1e-16 while the gradient
    # is wrong. (A homogeneous test does NOT catch this: when every component
    # scales together r_t is degree-1 homogeneous, c really is constant, and the
    # gradient comes out right through hi0 alone. See TestDeriveRtGradient.)
    #
    # Fix: bisect under stop_gradient for the value, then take one Newton step,
    # which carries the derivative by the implicit function theorem,
    #     d r_t/dp = -(dF/dp) / (dF/dr),   F = summed_enclosed.
    # At convergence F(r_b) - f_enc is ~0, so the forward value is unchanged.
    # Same pattern as gravoturb.profiles._scaling.half_mass_xi.
    r_b = jax.lax.stop_gradient(0.5 * (lo + hi))
    rt_arr = r_b - (summed_enclosed(r_b) - f_enc) / jax.grad(summed_enclosed)(r_b)
    # Rule-only provenance (static field; f_enc is a constructor argument, not
    # re-embedded here -- see the override branch's treedef rationale).
    return rt_arr, "f_enc summed-mass radius (all components infinite)"


def _untruncated_mass(profile, m_trunc):
    """Analytic total mass M_j(inf) of the unnormalized rho_hat_j (diagnostic).

    Plummer: 4 pi a^3 / 3 (closed form). EFF gamma > 3: 4 pi a^3 *
    (sqrt(pi)/4) Gamma((gamma-3)/2)/Gamma(gamma/2); gamma <= 3 has DIVERGENT mass
    -> returns inf so trunc_frac_j stores 0.0 (documented on the field). King ends
    naturally at its own r_t, so its "infinite" mass IS its truncated mass.
    """
    if isinstance(profile, PlummerProfile):
        return 4.0 * jnp.pi * profile.a**3 / 3.0
    if isinstance(profile, EFFProfile):
        gamma = profile.gamma
        g_safe = jnp.where(gamma > 3.0, gamma, 4.0)
        integral = (jnp.sqrt(jnp.pi) / 4.0) * jnp.exp(
            jax.scipy.special.gammaln((g_safe - 3.0) / 2.0)
            - jax.scipy.special.gammaln(g_safe / 2.0)
        )
        return jnp.where(gamma > 3.0, 4.0 * jnp.pi * profile.a**3 * integral, jnp.inf)
    # King: the lowered-Maxwellian density ends smoothly at its own r_t; the model
    # has no untruncated counterpart, so M(inf) = M(<r_t) = the truncated mass.
    return m_trunc


__all__ = [
    "component_extent",
    "derive_r_t",
]
