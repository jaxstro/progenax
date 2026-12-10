"""Differentiable dispersion forward models for cluster kinematics.

Two packaged, differentiable forward models that expose the *equilibrium*
velocity dispersion of a (potential, anisotropy) pair — a property of the
spatial ``profile`` (which owns rho, M, Phi), not the stochastic velocity-DF
sampler:

- :func:`jeans_dispersion` — the 3-D anisotropic Jeans solution
  (sigma_r / sigma_t / sigma_1d / beta) for an Osipkov-Merritt (1985)
  anisotropy radius ``r_a`` or an arbitrary ``beta(r)``.
- :func:`project_dispersion` — the OBSERVED line-of-sight and proper-motion
  dispersions (sigma_los / sigma_pm,R / sigma_pm,T / Sigma) via the
  anisotropic projection integrals (line-of-sight: Binney & Mamon 1982;
  the two proper-motion channels: Strigari, Bullock & Kaplinghat 2007).

Numerical method
----------------
Both are error-controlled; neither has a grid or a resolution knob.

- **Jeans equation.** ``P = rho sigma_r^2`` solves the anisotropic Jeans equation
  ``dP/dr = -2 beta P / r - rho G M(<r) / r^2`` with ``P = 0`` at the outer edge
  (``r_t``, or infinity). It is integrated inward as an ODE (diffrax Tsit5 with an
  embedded error estimate, relative tolerance ``rtol``) with dense output, so
  ``sigma_r^2 = P / rho`` is read at any radius from the continuous solution.
  ``M(<r)`` is the profile's own enclosed-mass function (Plummer closed form;
  King / Michie / LIMEPY from their Poisson solutions by Gauss's theorem); a
  profile that exposes only a density is given its mass by an outward ODE of the
  same tolerance. The absolute tolerance sits 30 decades below the central
  scale ``rho(0) G M / L``, so the control is relative at every radius that holds
  stars: ``P`` falls by 20 decades before the floor matters (Plummer ``r ~ 2000 a``;
  King within ``1e-5 r_t`` of the edge).
- **Projection.** Each projected integral ``2 int_R^edge K(r, R) g(r) r dr /
  sqrt(r^2 - R^2)`` is taken in ``u = sqrt(r^2 - R^2)`` (which removes the endpoint
  singularity exactly) by adaptive Gauss-Kronrod (21 points) with relative
  tolerance ``epsrel`` on all four integrals jointly; non-convergence raises.

Measured accuracy at the defaults (``rtol = epsrel = 1e-10``): isotropic and
Osipkov-Merritt Plummer ``sigma_r`` within ``2.5e-10`` of the closed forms from
``r = 0`` to ``100 a``; isotropic King ``sigma_r`` within ``3e-10`` of the
distribution-function moment for ``W0 = 3-12`` out to ``0.999 r_t``; projected
``sigma_los`` and both proper-motion channels within ``4e-11`` of independent
quadratures (Plummer isotropic and OM; King ``W0 = 3, 7, 12``). The per-step
control lets the global error grow with the number of steps: Osipkov-Merritt EFF
(``gamma = 3.5``, ``r_t = 20 a``, ``r_a = 3 a``) is within ``5.4e-9`` at the sample
radii and ``2e-8`` at worst against an independent quadrature, and every error
falls in proportion to ``rtol`` (``1e-6`` to ``1e-12``).

Derivatives follow the solver (reverse mode by default; forward mode with
``adjoint=diffrax.ForwardMode()``, which also needs a forward-mode profile solve
for King / Michie / LIMEPY). Against central differences they agree to the
difference's own noise, ``1e-8`` to ``1e-7`` relative for ``r_a``, ``M``, scale
radius, ``gamma``, ``r_t`` and ``W0`` (King and Michie).

Physics references
------------------
- Binney & Tremaine (2008), *Galactic Dynamics* (2nd ed.), sec. 4.8.3 —
  anisotropic Jeans equation.
- Merritt, D. (1985), AJ 90, 1027 — Osipkov-Merritt anisotropy,
  beta(r) = r^2 / (r^2 + r_a^2); closed-form OM-Plummer dispersion oracle.
- Binney, J. & Mamon, G. A. (1982), MNRAS 200, 361, Eq. 7 — line-of-sight
  projection of an anisotropic spherical model (sigma_los kernel only; the
  ONLY projection formula in this paper).
- Strigari, L. E., Bullock, J. S. & Kaplinghat, M. (2007), ApJ 657, L1,
  Eqs. 2-3 — the two proper-motion (on-sky radial / tangential) projection
  kernels (1 - beta + beta R^2/r^2) and (1 - beta); earliest first-principles
  derivation: Leonard & Merritt (1989), ApJ 339, 195.
- Dejonghe, H. (1987), MNRAS 224, 13 — Plummer-family projected dispersion;
  the isotropic ``sigma_los^2(R) = (3 pi / 64) G M / sqrt(a^2 + R^2)`` oracle.

Units follow the caller-supplied ``G`` and ``M`` (progenax DEFAULT_UNITS is
STELLAR: Msun, pc, Myr): the returned dispersions are in whatever velocity unit
``sqrt(G M / length)`` implies, set entirely by the caller.

Differentiation: reverse mode (``jax.grad`` / ``jax.jacrev``) by default, through
the checkpointed ODE solve and the Gauss-Kronrod replay of the converged
partition. Forward mode (``jax.jacfwd``) needs ``adjoint=diffrax.ForwardMode()``
here and, for King / Michie / LIMEPY, a profile built with the same adjoint.

Scope (Phase 0): spherical, single-population, mass-follows-light, Osipkov-Merritt
anisotropy. Rotation, non-sphericity, tracer != mass, native (non-OM) anisotropy,
and multi-population kinematics are tracked extensions — see the versatility
roadmap (internal design note).
"""

from functools import partial
from typing import NamedTuple, Optional

import diffrax
import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
from jaxstro import quad
from jaxtyping import Array, Float

#: Relative tolerance of the Jeans ODE and the projection quadrature (the
#: package-wide ODE tolerance).
_RTOL = 1e-10
#: Absolute floor of the Jeans ODE in units of the central scale rho(0) G M / L:
#: 20 decades below rtol, so the control stays relative wherever stars are.
_ATOL_CENTRAL = 1e-30
_MAX_STEPS = 4096
#: Region capacity of the adaptive projection quadrature (King W0 = 12 needs 10).
_QUAD_MAX_REGIONS = 32


def _safe_sqrt(x):
    """sqrt with an exact-0 forward value and a finite (0) gradient at x==0 (avoids the
    inf-derivative of sqrt at 0 that poisons jacrev over a radial grid past r_t)."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


class DispersionProfile(NamedTuple):
    """3-D anisotropic Jeans dispersion evaluated at radii ``r``.

    Fields (all CGS-agnostic; velocities in the units implied by ``G``):

    - ``r``: radii at which the dispersion is evaluated.
    - ``sigma_r``: radial velocity dispersion sqrt(sigma_r^2).
    - ``sigma_t``: tangential (1-component) dispersion; for OM,
      sigma_t^2 = sigma_r^2 * r_a^2 / (r_a^2 + r^2).
    - ``sigma_1d``: 1-D (isotropic-equivalent) dispersion,
      sigma_1d^2 = (sigma_r^2 + 2 sigma_t^2) / 3.
    - ``beta``: Osipkov-Merritt anisotropy beta(r) = r^2 / (r^2 + r_a^2).
    """

    r: Float[Array, " n"]
    sigma_r: Float[Array, " n"]
    sigma_t: Float[Array, " n"]
    sigma_1d: Float[Array, " n"]
    beta: Float[Array, " n"]


class ProjectedDispersion(NamedTuple):
    """Observed (projected) dispersions at on-sky radii ``R`` (Binney & Mamon 1982).

    - ``R``: projected (on-sky) radii.
    - ``sigma_los``: line-of-sight dispersion (the RV channel).
    - ``sigma_pm_r``: on-sky radial proper-motion dispersion.
    - ``sigma_pm_t``: on-sky tangential proper-motion dispersion.
    - ``Sigma``: projected surface density (the projection normalisation).
    """

    R: Float[Array, " m"]
    sigma_los: Float[Array, " m"]
    sigma_pm_r: Float[Array, " m"]
    sigma_pm_t: Float[Array, " m"]
    Sigma: Float[Array, " m"]


def _sigma_components(
    sigma_r2: Float[Array, " n"],
    r: Float[Array, " n"],
    r_a: Optional[float],
    beta: Optional[Float[Array, " n"]] = None,
):
    """Build (sigma_r, sigma_t, sigma_1d, beta) from sigma_r^2(r).

    Two anisotropy sources:

    - **Explicit ``beta`` array (general-beta path):** when ``beta`` is given,
      ``sigma_t^2 = (1 - beta) sigma_r^2`` and ``sigma_1d^2 = (sigma_r^2 +
      2 sigma_t^2)/3`` directly (the arbitrary-beta(r) integrating-factor path of
      :func:`jeans_dispersion`'s ``beta_fn``). ``r_a`` is ignored in this branch.
    - **OM / isotropic closed form (``beta`` is None):** Osipkov-Merritt
      (Merritt 1985) ``beta(r) = r^2 / (r^2 + r_a^2)``, giving
      ``sigma_t^2 = sigma_r^2 * r_a^2 / (r_a^2 + r^2)``; isotropic
      (``r_a is None``) -> ``beta = 0``, ``sigma_t = sigma_r``.

    Returns
    -------
    (sigma_r, sigma_t, sigma_1d, beta) : tuple of arrays shaped like ``r``.
    """
    sigma_r = _safe_sqrt(sigma_r2)
    if beta is not None:
        sigma_t2 = (1.0 - beta) * sigma_r2
    elif r_a is None:
        beta = jnp.zeros_like(r)
        sigma_t2 = sigma_r2
    else:
        r_a2 = jnp.asarray(r_a) ** 2
        beta = r**2 / (r**2 + r_a2)
        sigma_t2 = sigma_r2 * r_a2 / (r_a2 + r**2)
    sigma_t = _safe_sqrt(sigma_t2)
    sigma_1d = _safe_sqrt((sigma_r2 + 2.0 * sigma_t2) / 3.0)
    return sigma_r, sigma_t, sigma_1d, beta


def _mass_fraction_fn(profile, rtol, adjoint):
    """Enclosed-mass fraction ``M(<r)/M`` of ``profile`` as a callable of ``r``.

    Uses the profile's own exact mass function when it has one (``cdf`` for the
    Poisson-solution profiles, ``enclosed_mass_fraction`` for Plummer). A profile
    with only a density and a finite edge ``r_t`` gets ``m(t) = int_0^t t'^2
    rho(r_t t') dt'`` from an outward ODE (dense output, same tolerances as the
    Jeans solve), normalised by ``m(1)``.
    """
    if hasattr(profile, "cdf"):
        return profile.cdf
    if hasattr(profile, "enclosed_mass_fraction"):
        return profile.enclosed_mass_fraction
    r_t = getattr(profile, "r_t", None)
    if r_t is None:
        raise TypeError(
            f"{type(profile).__name__} has neither an enclosed-mass function nor a "
            "finite edge r_t; the Jeans solution needs one of them."
        )
    rho0 = profile.density(jnp.zeros(()))

    def rhs(t, m, args):
        prof, rho_c = args
        return t**2 * prof.density(prof.r_t * t) / rho_c

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=0.0,
        t1=1.0,
        dt0=None,
        y0=jnp.zeros((), dtype=jnp.result_type(rho0, float)),
        args=(profile, rho0),
        saveat=diffrax.SaveAt(t1=True, dense=True),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=_ATOL_CENTRAL),
        adjoint=diffrax.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
        max_steps=_MAX_STEPS,
    )
    m_tot = sol.ys[-1]

    def fraction(r):
        t = jnp.clip(jnp.asarray(r) / r_t, 0.0, 1.0)
        return jnp.vectorize(sol.evaluate)(t) / m_tot

    return fraction


class _JeansSolution(NamedTuple):
    """Dense solution of the Jeans equation for ``P = rho sigma_r^2`` (a pytree).

    The ODE runs in ``t``: ``r = L t`` for a profile with an edge ``L = r_t``, and
    ``r = L t / (1 - t)`` with ``L = a`` for Plummer (no edge), so ``t = 1`` is the
    outer boundary in both cases. ``p(t)`` is ``P`` in units of ``rho(0) G M / L``.
    """

    sol: diffrax.Solution
    L: Array
    rho0: Array
    scale: Array  # G M / L


def _t_of_r(r, L, infinite: bool):
    if infinite:
        return r / (r + L)
    return jnp.minimum(r / L, 1.0)


def _pressure(js: _JeansSolution, r, infinite: bool):
    """``rho(r) sigma_r^2(r) / rho(0)`` from the dense Jeans solution (0 past the edge)."""
    t = _t_of_r(r, js.L, infinite)
    return js.scale * jnp.vectorize(js.sol.evaluate)(t)


def _solve_jeans(profile, beta_of_r, M, G, r_inner, rtol, adjoint):
    """Integrate the anisotropic Jeans equation inward from the edge to ``r_inner``.

    ``dp/dt = -2 beta(r) p (dr/dt)/r - (rho/rho0) c(r) L (dr/dt)/r^2`` with
    ``(dr/dt)/r = 1/t`` (edge) or ``1/(t(1-t))`` (Plummer) and ``L (dr/dt)/r^2 =
    1/t^2`` in both maps; ``c = M(<r)/M``. At ``t = 0`` and (Plummer) ``t = 1`` the
    right-hand side is evaluated by its exact limit, 0: ``c ~ t^3`` and ``beta(0) =
    0`` at the centre (OM and isotropic), and ``rho -> 0``, ``P = o(r^-4)`` at
    infinity for any finite-mass profile. A ``beta_fn`` with ``beta(0) != 0`` has a
    divergent central ``P`` and must be queried at ``r > 0`` only.
    """
    r_t = getattr(profile, "r_t", None)
    infinite = r_t is None
    L = jnp.asarray(profile.a if infinite else r_t)
    rho0 = profile.density(jnp.zeros(()))
    cfrac = _mass_fraction_fn(profile, rtol, adjoint)

    def rhs(t, p, args):
        Lc, rho_c = args
        if infinite:
            interior = (t > 0.0) & (t < 1.0)
        else:
            interior = t > 0.0
        ts = jnp.where(interior, t, 0.5)
        if infinite:
            r = Lc * ts / (1.0 - ts)
            J1 = 1.0 / (ts * (1.0 - ts))
        else:
            r = Lc * ts
            J1 = 1.0 / ts
        J2 = 1.0 / ts**2
        val = (
            -2.0 * beta_of_r(r) * p * J1 - (profile.density(r) / rho_c) * cfrac(r) * J2
        )
        return jnp.where(interior, val, 0.0)

    t_inner = jax.lax.stop_gradient(_t_of_r(r_inner, L, infinite))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=1.0,
        t1=t_inner,
        dt0=None,
        y0=jnp.zeros((), dtype=jnp.result_type(rho0, float)),
        args=(L, rho0),
        saveat=diffrax.SaveAt(t1=True, dense=True),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=_ATOL_CENTRAL),
        adjoint=diffrax.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
        max_steps=_MAX_STEPS,
    )
    return _JeansSolution(sol=sol, L=L, rho0=rho0, scale=G * M / L), infinite


def _om_beta(r_a):
    """Osipkov-Merritt ``beta(r) = r^2/(r^2 + r_a^2)`` (isotropic for ``r_a=None``)."""
    if r_a is None:
        return lambda r: jnp.zeros_like(r)
    r_a2 = jnp.asarray(r_a) ** 2
    return lambda r: r**2 / (r**2 + r_a2)


def ftable_sigma_r_isotropic(
    E_grid: Float[Array, " n_e"],
    F_grid: Float[Array, " n_e"],
    Psi_r: Float[Array, ""],
) -> Float[Array, ""]:
    """Isotropic radial dispersion sigma_r^2 from a tabulated Eddington DF.

    The table stores ``F(E) = sqrt(E) f(E)`` on ``E_grid`` (the convention of
    :func:`progenax.kinematics.eddington.eddington_invert`). At relative potential
    ``Psi_r`` the speed pdf of an isotropic ergodic model is ``p(s) ∝ s^2 f(Psi_r -
    s^2/2)`` on ``[0, sqrt(2 Psi_r)]``; each velocity component carries one third of
    the speed second moment::

        sigma_r^2 = <s^2> / 3        (sigma_r = sigma_t = sigma_1d, isotropic)

    ``<s^2>`` is the closed-form moment of exactly the distribution the speed
    sampler draws (:func:`~progenax.kinematics.eddington.speed_moments`). This is
    the DF-side cross-check of the anisotropic-Jeans ``sigma_r`` solve
    (:func:`jeans_dispersion`): the Jeans equation uses
    only ``rho`` and ``Psi``, this path only the inverted DF. Isotropic only: the
    Osipkov-Merritt second moment is a 2-D (energy, angular-momentum) integral.

    ``Psi_r`` must be in the table's energy units; the result is in those units.
    Zero at ``Psi_r = 0`` (no bound speeds).
    """
    from progenax.kinematics.eddington import speed_moments

    m0, m2 = speed_moments(Psi_r, E_grid, F_grid)
    has = m0 > 0.0
    return jnp.where(has, m2 / jnp.where(has, m0, 1.0), 0.0) / 3.0


def jeans_dispersion(
    profile, r_a, r, M, G, beta_fn=None, *, rtol: float = _RTOL, adjoint=None
) -> DispersionProfile:
    """3-D anisotropic Jeans dispersion of ``profile`` under OM ``r_a``.

    Returns the equilibrium ``(sigma_r, sigma_t, sigma_1d, beta)`` of the
    spatial ``profile`` (which owns rho, M, Phi) for an Osipkov-Merritt (1985)
    anisotropy radius ``r_a`` (``None`` -> isotropic), or for an arbitrary
    ``beta(r)`` given as ``beta_fn``. ``P = rho sigma_r^2`` solves::

        dP/dr = -2 beta(r) P / r - rho(r) G M(<r) / r^2,   P(edge) = 0,

    integrated inward as an error-controlled ODE with dense output (module
    docstring, "Numerical method"); ``sigma_t^2 = (1 - beta) sigma_r^2`` and
    ``sigma_1d^2 = (sigma_r^2 + 2 sigma_t^2)/3``. The edge is ``profile.r_t`` when
    the profile has one (King / EFF / Michie / LIMEPY), else infinity (Plummer).

    Anisotropy model (IMPORTANT — read before using on a Michie/King profile).
    With ``r_a`` this function **imposes the Osipkov-Merritt anisotropy law**
    ``beta(r) = r^2 / (r^2 + r_a^2)`` on the *density* of ``profile``, regardless
    of the profile's own intrinsic anisotropy. Consequences:

    - **Plummer / EFF** are intrinsically isotropic, so layering OM on their
      density is the EXACT Osipkov-Merritt model — correct at all radii.
    - **Michie** is intrinsically anisotropic with its OWN (Michie-King)
      anisotropy law, which agrees with OM in the core but DIVERGES outward.
      ``jeans_dispersion(MichieProfile, r_a)`` is therefore "the Michie *density*
      under OM anisotropy", NOT the native Michie equilibrium — validated only in
      the inner region (r << r_t) where OM is a good model of the Michie law. The
      native Michie dispersion is :func:`df_moment_dispersion`.

    Units follow the caller-supplied ``G`` and ``M``; the returned velocities are
    in whatever ``sqrt(G M / length)`` implies.

    Parameters
    ----------
    profile : spatial profile exposing ``density(r)`` and either an enclosed-mass
        function (``cdf`` or ``enclosed_mass_fraction``) or a finite ``r_t``.
    r_a : Osipkov-Merritt anisotropy radius, or ``None`` for isotropic. Ignored
        when ``beta_fn`` is given.
    r : query radii (array-like; broadcast to at least 1-D).
    M : total mass (``M(<r) = M * mass_fraction(r)``).
    G : gravitational constant (sets the velocity units).
    beta_fn : optional callable ``beta_fn(r) -> beta`` for general anisotropy. A
        ``beta(0) != 0`` makes the central ``sigma_r`` diverge (``P ~ r^(-2 beta(0))``),
        so query such a model at ``r > 0``.
    rtol : relative tolerance of the ODE (default ``1e-10``).
    adjoint : ``None`` (checkpointed reverse mode) or ``diffrax.ForwardMode()``.

    Returns
    -------
    DispersionProfile

    Notes
    -----
    For a *concrete* (non-traced) ``r_a`` the Plummer OM DF requires
    ``r_a >= 0.75 a`` (Merritt 1985, Eq. 46); a smaller value is unphysical
    (negative phase-space DF) and raises ``ValueError``. The check is eager,
    skipped under tracing so ``jax.grad``/``jax.jit`` over ``r_a`` still work,
    and gated on ``hasattr(profile, "a")`` so non-Plummer profiles (different
    validity domains) do not trip it.

    Near a truncation-divergence the forward map is stiff. For a strongly
    anisotropic Michie profile the tidal radius runs away as ``W0`` approaches the
    no-finite-truncation edge (e.g. at ``r_a = 5 r_c`` the Michie ``r_t`` grows
    ~28 -> 545 over ``W0`` 6 -> 7 and the model has no finite ``r_t`` past
    ``W0 ~ 7.1``). The ``sigma(W0)`` gradient stays CORRECT there (reverse-mode AD
    matches a converged finite difference), but a single fixed-step FD is an
    unreliable truth-proxy because the map's curvature is near-singular — so the
    Michie-``W0`` gradient gate is exercised in the well-truncated regime (``W0=6``);
    the high-``W0`` correctness is pinned by a Richardson-FD test
    (``test_grad_jeans_michie_high_W0_ad_correct``).
    """
    # Eager r_a validity-domain guard (Plummer OM): mirror plummer_df.py:128.
    # Concrete = a Python scalar or a non-traced array; under tracing the value
    # is a Tracer and the check is skipped so the caller owns the r_a >= 0.75 a
    # bound. Gated on hasattr(profile, "a") so non-Plummer profiles (different
    # validity domains) do not trip it. BOTH r_a AND profile.a must be concrete:
    # differentiating through r_h (jax.grad over a Plummer r_h) makes profile.a a
    # tracer even when r_a is a plain float, so float(profile.a) would raise a
    # ConcretizationTypeError — skip the eager guard in that case too.
    if (
        beta_fn is None
        and r_a is not None
        and not isinstance(r_a, jax.core.Tracer)
        and hasattr(profile, "a")
        and not isinstance(profile.a, jax.core.Tracer)
    ):
        a_val = float(profile.a)
        if float(r_a) < 0.75 * a_val:
            raise ValueError(
                f"Plummer Osipkov-Merritt dispersion requires r_a >= 0.75 a = "
                f"{0.75 * a_val:.4f} (Merritt 1985, Eq. 46); got {float(r_a)}. Smaller "
                f"r_a makes the phase-space DF negative (unphysical)."
            )

    r = jnp.atleast_1d(jnp.asarray(r))
    beta_of_r = beta_fn if beta_fn is not None else _om_beta(r_a)
    js, infinite = _solve_jeans(profile, beta_of_r, M, G, jnp.min(r), rtol, adjoint)
    rho = profile.density(r) / js.rho0
    has = rho > 0.0
    sigma_r2 = jnp.where(
        has, _pressure(js, r, infinite) / jnp.where(has, rho, 1.0), 0.0
    )
    beta = beta_fn(r) if beta_fn is not None else None
    sr, st, s1d, beta = _sigma_components(sigma_r2, r, r_a, beta=beta)
    return DispersionProfile(r=r, sigma_r=sr, sigma_t=st, sigma_1d=s1d, beta=beta)


def df_moment_dispersion(
    df, r, M, G, n_w: int = 256, n_alpha: int = 128
) -> DispersionProfile:
    """Exact second-moment dispersion of the anisotropic Michie-King DF (Tier B).

    Computes ``(sigma_r, sigma_t, sigma_1d, beta)`` by directly integrating the
    Michie (1963) velocity DF's second velocity moments at each radius — the
    *native* Michie equilibrium, correct at ALL radii (unlike
    :func:`jeans_dispersion` with an OM ``r_a``, which imposes the OM anisotropy
    law and is valid only in the inner region where OM approximates the Michie
    law). This is the DF-side truth that the Michie sampler draws from.

    Physics (verified vs ``michie_df.py`` / ``_michie_beta_oracle``; Michie 1963,
    King 1966). With dimensionless speed ``u = v/sigma``, at radius ``r``::

        W(r)  = df.potential(r/r_c)   (cubic Hermite of the ODE solution; 0 past r_t)
        s     = r/r_a
        sigma = sqrt(G M / (9 r_c mu))     (self-consistent Michie velocity scale)
        f~(u_r, u_t) = exp(-s^2 u_t^2/2) [exp(W - (u_r^2+u_t^2)/2) - 1]
                       on the bound region u_r^2 + u_t^2 <= 2W.

    The bound region is integrated by a fixed-domain POLAR quadrature that needs
    NO boundary mask (fully differentiable): ``u_r = w cos(alpha)``,
    ``u_t = w sin(alpha)`` with ``w in [0, sqrt(2W)]`` and ``alpha in [0, pi]``
    (the energy bound becomes exactly the ``w`` upper limit). The velocity-space
    measure ``d^3u = 2 pi u_t du_r du_t = 2 pi w^2 sin(alpha) dw dalpha`` — the
    ``2 pi`` (and any constant) cancels in the moment RATIOS, so the integration
    weight is simply ``w^2 sin(alpha)``::

        <u_r^2> = int f~ (w cos a)^2 w^2 sin a / int f~ w^2 sin a
        <u_t^2> = int f~ (w sin a)^2 w^2 sin a / int f~ w^2 sin a

    Then ``sigma_r = sigma sqrt(<u_r^2>)``, ``sigma_t = sigma sqrt(<u_t^2>/2)``
    (since ``<v_t^2> = 2 sigma_t^2``), and::

        beta     = 1 - sigma_t^2/sigma_r^2 = 1 - <u_t^2>/(2 <u_r^2>)
        sigma_1d = sqrt((sigma_r^2 + 2 sigma_t^2)/3).

    The ``beta`` here matches ``_michie_beta_oracle``'s ``1 - ut2/(2 ur2)`` exactly.
    A fixed ``w_hat in [0,1]`` grid is scaled per-``r`` by ``sqrt(2W)`` (clamped
    so ``W <= 0`` outside the system gives ``sigma_r = sigma_t -> 0`` naturally —
    the integrand vanishes); the per-``r`` 2-D moment is ``jax.vmap``ed over ``r``.
    Fully reverse-mode differentiable; ``jnp.trapezoid`` (integrate ``alpha`` then
    ``w``). Zero new deps.

    Parameters
    ----------
    df : :class:`~progenax.kinematics.MichieVelocityDF` exposing ``W0``, ``r_c``,
        ``r_a``, ``potential``, ``mu``.
    r : query radii (array-like; broadcast to at least 1-D).
    M : total mass setting the self-consistent velocity scale ``sigma``.
    G : gravitational constant (sets the velocity units).
    n_w, n_alpha : quadrature resolutions in ``w`` (speed) and ``alpha`` (angle).

    Returns
    -------
    DispersionProfile
    """
    r = jnp.atleast_1d(jnp.asarray(r))

    sigma = jnp.sqrt(G * M / (9.0 * df.r_c * df.mu))

    # Fixed reference grids (shared across radii). w_hat in [0,1] is scaled by
    # sqrt(2W) per-r; alpha in [0, pi]. sin(alpha) supplies the polar measure.
    w_hat = jnp.linspace(0.0, 1.0, n_w)
    alpha = jnp.linspace(0.0, jnp.pi, n_alpha)
    sin_a = jnp.sin(alpha)
    cos_a = jnp.cos(alpha)

    def _moments_at_r(r_i):
        W = df.potential(r_i / df.r_c)
        s = r_i / df.r_a
        # wmax = sqrt(2W); clamp W against 0 so wmax stays finite (the integrand
        # below -> 0 as W -> 0, so the moments tend to 0 outside the system).
        wmax = jnp.sqrt(2.0 * jnp.maximum(W, 1e-30))
        w = w_hat * wmax  # (n_w,) speed grid for this radius

        # 2-D grids: rows = w, cols = alpha. u_r = w cos a, u_t = w sin a.
        WW = w[:, None]
        SA = sin_a[None, :]
        CA = cos_a[None, :]
        u_r = WW * CA
        u_t = WW * SA
        u2 = u_r**2 + u_t**2  # = w^2 (<= 2W by construction)

        # f~(u_r, u_t) on the bound region (the w upper-limit IS the energy bound,
        # so no mask). exp(W - u2/2) - 1 >= 0 there; clamp tiny negatives from
        # round-off at the w=wmax edge.
        f_tilde = jnp.exp(-(s**2) * u_t**2 / 2.0) * jnp.maximum(
            jnp.exp(W - u2 / 2.0) - 1.0, 0.0
        )
        weight = w[:, None] ** 2 * SA  # polar measure w^2 sin(alpha)
        base = f_tilde * weight

        # Integrate alpha (axis=1) then w (axis=0).
        norm = jnp.trapezoid(jnp.trapezoid(base, alpha, axis=1), w)
        num_r = jnp.trapezoid(jnp.trapezoid(base * u_r**2, alpha, axis=1), w)
        num_t = jnp.trapezoid(jnp.trapezoid(base * u_t**2, alpha, axis=1), w)
        norm_safe = jnp.maximum(norm, 1e-300)
        return num_r / norm_safe, num_t / norm_safe

    ur2_mean, ut2_mean = jax.vmap(_moments_at_r)(r)

    sigma_r2 = sigma**2 * ur2_mean
    sigma_t2 = 0.5 * sigma**2 * ut2_mean  # <v_t^2> = 2 sigma_t^2

    # NaN-safe outer sqrt: at/beyond r_t the clamped W -> 0 makes sigma_*2 == 0
    # exactly, where sqrt has derivative 1/(2 sqrt(0)) = inf -> inf*0 = NaN on the
    # backward pass. A single beyond-r_t point in a jacrev/grad over a radial grid
    # would otherwise poison the entire OED Fisher to NaN. Module-level _safe_sqrt
    # (cf. michie_df.py:50,60): forward is bit-exact 0 at 0 and the gradient there
    # is a finite 0; a no-op at interior radii where the argument is strictly positive.
    sigma_r = _safe_sqrt(sigma_r2)
    sigma_t = _safe_sqrt(sigma_t2)
    sigma_1d = _safe_sqrt((sigma_r2 + 2.0 * sigma_t2) / 3.0)
    beta = 1.0 - ut2_mean / (2.0 * jnp.maximum(ur2_mean, 1e-300))
    return DispersionProfile(
        r=r, sigma_r=sigma_r, sigma_t=sigma_t, sigma_1d=sigma_1d, beta=beta
    )


def _projection_integrand(x, args, *, infinite: bool):
    """The four projection integrands at unit-interval nodes ``x`` (one ``R``).

    ``u = sqrt(r^2 - R^2)`` maps to ``x in (0, 1)`` by ``u = u_max x`` (edge) or
    ``u = a x/(1 - x)`` (Plummer); the Jacobian is folded in. Columns: ``rho``,
    and ``P`` times the line-of-sight, on-sky radial and on-sky tangential kernels.
    Gauss-Kronrod nodes are interior, so ``x = 1`` is never evaluated.
    """
    R_i, js, profile, r_a2 = args
    if infinite:
        u = js.L * x / (1.0 - x)
        jac = js.L / (1.0 - x) ** 2
    else:
        u_max = _safe_sqrt(js.L**2 - R_i**2)
        u = u_max * x
        jac = u_max * jnp.ones_like(x)
    r = _safe_sqrt(R_i**2 + u**2)
    pos = r > 0.0
    ratio = jnp.where(pos, R_i**2 / jnp.where(pos, r, 1.0) ** 2, 0.0)  # R^2 / r^2
    beta = jnp.zeros_like(r) if r_a2 is None else r**2 / (r**2 + r_a2)
    P = _pressure(js, r, infinite)
    rho = profile.density(r) / js.rho0
    cols = [
        rho,
        (1.0 - beta * ratio) * P,  # Binney & Mamon 1982 Eq. 7
        (1.0 - beta + beta * ratio) * P,  # Strigari+2007 Eq. 2
        (1.0 - beta) * P,  # Strigari+2007 Eq. 3
    ]
    return jac[..., None] * jnp.stack(cols, axis=-1)


def project_dispersion(
    profile, r_a, R, M, G, *, rtol: float = _RTOL, adjoint=None
) -> ProjectedDispersion:
    """Observed projected dispersions of ``profile`` (Binney & Mamon 1982 LOS +
    Strigari+2007 proper motions).

    Projects the 3-D anisotropic Jeans model (:func:`jeans_dispersion`) onto the
    sky along the line of sight, returning the OBSERVED dispersions at on-sky
    radii ``R``. The line-of-sight kernel ``(1 - beta R^2/r^2)`` is Binney &
    Mamon (1982), MNRAS 200, 361, Eq. 7 (the only projection formula in that
    paper); the two proper-motion kernels ``(1 - beta + beta R^2/r^2)`` (on-sky
    radial) and ``(1 - beta)`` (on-sky tangential) are Strigari, Bullock &
    Kaplinghat (2007), ApJ 657, L1, Eqs. 2-3 (earliest first-principles
    derivation: Leonard & Merritt 1989, ApJ 339, 195). All three share the same
    projection measure ``r/sqrt(r^2-R^2)`` and the weight ``P = rho sr^2``. With
    Osipkov-Merritt anisotropy ``beta(r) = r^2 / (r^2 + r_a^2)``::

        Sigma(R)            = 2 int_R^inf rho                       r/sqrt(r^2-R^2) dr
        Sigma sigma_los^2   = 2 int_R^inf (1 - beta R^2/r^2)  rho sr^2 r/sqrt(r^2-R^2) dr  # B&M82 Eq. 7
        Sigma sigma_pmR^2   = 2 int_R^inf (1 - beta + beta R^2/r^2) rho sr^2 r/sqrt(...) dr  # Strigari+2007 Eq. 2
        Sigma sigma_pmT^2   = 2 int_R^inf (1 - beta)         rho sr^2 r/sqrt(r^2-R^2) dr  # Strigari+2007 Eq. 3

    ``sigma_los`` is the line-of-sight (RV) channel, ``sigma_pmR`` / ``sigma_pmT`` the
    on-sky radial / tangential proper-motion channels; ``Sigma`` is the projected
    surface density in ``profile.density`` units. The isotropic limit (``r_a=None``)
    collapses all three kernels to 1, so ``sigma_los = sigma_pm_r = sigma_pm_t``.

    Isotropic-Plummer ``sigma_los`` oracle: ``sigma_los^2(R) = (3 pi / 64) G M /
    sqrt(a^2 + R^2)`` (Dejonghe 1987, MNRAS 224, 13).

    Method: ``P(r)`` comes from ONE Jeans ODE solve (from the edge in to ``min R``),
    read from its dense output inside the integrands; the substitution ``r^2 = R^2 +
    u^2`` turns ``r dr / sqrt(r^2-R^2)`` into ``du``, so the integrands are smooth,
    and each ``R`` is integrated by adaptive Gauss-Kronrod to relative tolerance
    ``rtol`` on all four integrals jointly (``u in [0, sqrt(r_t^2 - R^2)]``, or
    ``[0, inf)`` mapped to the unit interval for Plummer). Non-convergence raises.

    Parameters
    ----------
    profile : spatial profile exposing ``density(r)`` (and ``r_t``, or ``a`` for
        Plummer), as for :func:`jeans_dispersion`.
    r_a : Osipkov-Merritt anisotropy radius, or ``None`` for isotropic (beta=0).
    R : projected (on-sky) radii (array-like; broadcast to at least 1-D).
    M : total mass (``M(<r) = M * mass_fraction(r)``).
    G : gravitational constant (sets the velocity units).
    rtol : relative tolerance of the Jeans ODE and the projection quadrature.
    adjoint : ``None`` (checkpointed reverse mode) or ``diffrax.ForwardMode()``.

    Returns
    -------
    ProjectedDispersion
    """
    R = jnp.atleast_1d(jnp.asarray(R))
    js, infinite = _solve_jeans(profile, _om_beta(r_a), M, G, jnp.min(R), rtol, adjoint)
    r_a2 = None if r_a is None else jnp.asarray(r_a) ** 2

    def _one(R_i):
        res = quad.integrate(
            partial(_projection_integrand, infinite=infinite),
            quad.Interval(0.0, 1.0),
            args=(R_i, js, profile, r_a2),
            method=quad.GaussKronrod(21),
            epsabs=0.0,
            epsrel=rtol,
            max_evaluations=21 * 3 * _QUAD_MAX_REGIONS,
            max_regions=_QUAD_MAX_REGIONS,
        )
        return res.value, res.status

    vals, status = jax.vmap(_one)(R)
    vals = eqx.error_if(
        vals,
        jnp.any(status != quad.QuadStatus.CONVERGED),
        "project_dispersion: adaptive projection quadrature did not converge",
    )
    norm = vals[:, 0]
    has = norm > 0.0
    safe = jnp.where(has, norm, 1.0)

    def _channel(k):
        return _safe_sqrt(jnp.where(has, vals[:, k] / safe, 0.0))

    return ProjectedDispersion(
        R=R,
        sigma_los=_channel(1),
        sigma_pm_r=_channel(2),
        sigma_pm_t=_channel(3),
        Sigma=2.0 * js.rho0 * norm,
    )
