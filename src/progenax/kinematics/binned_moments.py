r"""Velocity moments of a spherical cluster in on-sky radial bins.

What an observer fits in a dispersion profile is the mean of ``v^2`` over the stars
in an annulus ``R_1 < R < R_2``, for the line-of-sight velocity and the two
proper-motion components (on-sky radial ``v_R`` and tangential ``v_T``). This
module returns the model's exact value of each, and the fourth moments that set
the exact sampling variance of those bin means.

The angular weights
-------------------
A star at radius ``r`` and polar angle ``theta`` from the line of sight has
``R = r sin theta``. With ``mu = cos theta`` and the local spherical velocity
components ``(v_r, v_theta, v_phi)``,

.. math::
    v_{\rm los} = v_r \mu - v_\theta \sin\theta, \quad
    v_R = v_r \sin\theta + v_\theta \mu, \quad v_T = v_\phi .

The odd moments of a spherical distribution function vanish, so every bin moment
is a polynomial in ``mu^2`` times the local moments ``<v_r^2>``, ``<v_t^2>``,
``<v_r^4>``, ``<v_r^2 v_t^2>``, ``<v_t^4>`` (``v_t^2 = v_theta^2 + v_phi^2``;
``<v_theta^2> = <v_t^2>/2``, ``<v_theta^4> = 3<v_t^4>/8``, ``<v_theta^2 v_phi^2> =
<v_t^4>/8``, ``<v_r^2 v_theta^2> = <v_r^2 v_t^2>/2``). The stars of a shell that
fall in the annulus have ``mu_lo < |mu| < mu_hi``, ``mu_hi = sqrt(1 - R_1^2/r^2)``,
``mu_lo = sqrt(max(0, 1 - R_2^2/r^2))``, so the angle integrals are closed:
``m_k = 2 int_{mu_lo}^{mu_hi} mu^(2k) dmu``. A bin moment is then one radial
integral,

.. math::
    \sum_{\rm bin} \langle q \rangle = \int 2\pi r^2\, \nu(r)\, Q(r) \,\mathrm{d}r,

with ``Q`` the angular combination for the quantity ``q``. It is taken on the two
panels ``[R_1, R_2]`` and ``[R_2, r_t]`` in ``u = sqrt(r^2 - R_i^2)``, which makes
the integrand smooth at the panel ends where ``mu_hi`` or ``mu_lo`` has a square
root, by adaptive Gauss-Kronrod (21 points) to relative tolerance ``epsrel``; the
number, second-moment and fourth-moment integrals are controlled separately (each
group against its own scale). Non-convergence raises.

Sources
-------
A source gives ``nu`` and the local moments at any radius:

- :func:`michie_moment_source`: the Michie-King distribution function's own
  moments to fourth order (:func:`~progenax.profiles.michie.michie_fourth_moments`).
- :func:`jeans_moment_source`: second moments of a density profile with
  Osipkov-Merritt (or isotropic) anisotropy from the Jeans equation; it has no
  fourth moments (the Jeans equation does not close them).

Units follow ``G`` and ``M`` as in :mod:`progenax.kinematics.dispersion`; ``N`` is
the number of stars the model holds.

Measured accuracy (2026-12-15, ``epsrel = 1e-10``): the Michie DF at ``r_a = 1e9
r_c`` and the Jeans equation of the King profile give the same bins to ``6e-11``;
Osipkov-Merritt King bins match the point projection integrated over each annulus
to ``6e-10``; the local fourth moments match a 30-digit quadrature to ``1e-15`` for
``s sqrt(W) <= 3.5`` and ``6e-12`` at ``s sqrt(W) = 15``. Sampled Michie catalogues
(``W_0 = 7``, ``r_a = 6 r_c``, four seeds of ``1e5`` stars, 11 bins) give
``chi^2 = 147`` for 132 degrees of freedom against the predicted bin means and
covariances. Reverse-mode derivatives in ``W_0``, ``r_a`` and ``M`` agree with
fourth-order central differences to ``8e-8`` (the differences' own noise).
The bins are evaluated in sequence (``lax.map``), which holds one bin's quadrature
in memory at a time. (Before jaxstro commit ``1c21efe`` a vmap over bins also
failed in reverse mode.)
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple, Optional

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro import quad
from jaxtyping import Array, Float

from progenax.kinematics.dispersion import (
    _jeans_length,
    _om_beta,
    _pressure,
    _safe_sqrt,
    _solve_jeans,
)
from progenax.profiles.michie import michie_fourth_moments, michie_velocity_moments

_EPSREL = 1e-10
_MAX_REGIONS = 64


class BinnedSkyMoments(NamedTuple):
    """Velocity moments of the stars in on-sky annuli.

    - ``R_edges``: bin edges, shape ``(n_bins + 1,)``.
    - ``number``: expected number of stars per bin.
    - ``second``: bin means of ``(v_los^2, v_R^2, v_T^2)``, shape ``(n_bins, 3)``.
    - ``fourth``: bin means of ``(v_los^4, v_R^4, v_T^4, v_los^2 v_R^2,
      v_los^2 v_T^2, v_R^2 v_T^2)``, shape ``(n_bins, 6)``; ``None`` for a source
      without fourth moments.
    """

    R_edges: Float[Array, " n1"]
    number: Float[Array, " n"]
    second: Float[Array, "n 3"]
    fourth: Optional[Float[Array, "n 6"]]


class MichieMomentSource(eqx.Module):
    """Local moments of the Michie-King DF (see :func:`michie_moment_source`)."""

    profile: eqx.Module
    nu_scale: Float[Array, ""]
    sigma2: Float[Array, ""]
    order: int = eqx.field(static=True, default=4)
    infinite: bool = eqx.field(static=True, default=False)

    @property
    def edge(self):
        return self.profile.r_t

    def __call__(self, r, order):
        """``(nu, nu<v_r^2>, nu<v_t^2>[, nu<v_r^4>, nu<v_r^2 v_t^2>, nu<v_t^4>])``
        on the last axis, in units of ``nu_scale`` and ``sigma2``."""
        p = self.profile
        rho = p.density(r)
        W = p.potential(r / p.r_c)
        s = r / p.r_a
        cols = [rho]
        if order >= 2:
            ur2, ut2 = jnp.vectorize(michie_velocity_moments)(W, s)
            cols += [rho * ur2, rho * ut2]
        if order >= 4:
            a4, ab, b4 = jnp.vectorize(michie_fourth_moments)(W, s)
            cols += [rho * a4, rho * ab, rho * b4]
        return jnp.stack(cols, axis=-1)


class JeansMomentSource(eqx.Module):
    """Second moments from the Jeans equation (see :func:`jeans_moment_source`)."""

    profile: eqx.Module
    jeans: tuple
    r_a2: Optional[Float[Array, ""]]
    nu_scale: Float[Array, ""]
    sigma2: Float[Array, ""]
    order: int = eqx.field(static=True, default=2)
    infinite: bool = eqx.field(static=True, default=False)

    @property
    def edge(self):
        L, _ = _jeans_length(self.profile)
        return jnp.inf if self.infinite else L

    def __call__(self, r, order):
        js = self.jeans[0]
        rho = self.profile.density(r) / js.rho0
        cols = [rho]
        if order >= 2:
            P = _pressure(js, r, self.infinite) / self.sigma2
            beta = jnp.zeros_like(r) if self.r_a2 is None else r**2 / (r**2 + self.r_a2)
            cols += [P, 2.0 * (1.0 - beta) * P]
        return jnp.stack(cols, axis=-1)


def michie_moment_source(profile, M, G, *, N=1.0) -> MichieMomentSource:
    """Moment source of a ``MichieProfile`` of total mass ``M`` holding ``N`` stars:
    ``sigma^2 = G M / (9 r_c mu)`` and ``nu = N rho_tilde / (4 pi r_c^3 mu)``."""
    sol = profile.solution
    return MichieMomentSource(
        profile=profile,
        nu_scale=N / (4.0 * jnp.pi * profile.r_c**3 * sol.mu),
        sigma2=G * M / (9.0 * profile.r_c * sol.mu),
    )


def jeans_moment_source(
    profile, r_a, M, G, *, N=1.0, rtol: float = _EPSREL, adjoint=None
) -> JeansMomentSource:
    """Second-moment source of ``profile`` (mass follows light) with
    Osipkov-Merritt anisotropy radius ``r_a`` (``None``: isotropic), from one
    Jeans solve (:func:`~progenax.kinematics.dispersion.jeans_dispersion`).
    ``nu = N rho / int rho d^3r``; ``P = rho sigma_r^2`` in units of
    ``rho(0) G M / L``."""
    js, infinite = _solve_jeans(profile, _om_beta(r_a), M, G, 0.0, rtol, adjoint)
    r_a2 = None if r_a is None else jnp.asarray(r_a) ** 2
    src = JeansMomentSource(
        profile=profile,
        jeans=(js,),
        r_a2=r_a2,
        nu_scale=jnp.ones(()),
        sigma2=js.scale,
        infinite=infinite,
    )
    total = _volume_integral(src)
    return eqx.tree_at(lambda s: s.nu_scale, src, N / total)


# ----------------------------------------------------------------------------
# Angular combinations and the radial panels
# ----------------------------------------------------------------------------


def _angular_moments(r2, d1, d2):
    """``m_k = 2 int mu^(2k) dmu`` over the annulus' ``|mu|`` range, k = 0, 1, 2.

    ``d_i = r^2 - R_i^2`` is passed as computed from the panel variable (exact,
    without cancellation): ``mu_hi^2 = d_1 / r^2``, ``mu_lo^2 = d_2 / r^2``, each
    clipped to ``[0, 1]``. The square root has a zero derivative where it is
    clipped to 0 (no star of that shell lies beyond the clipped edge)."""
    pos = r2 > 0.0
    r2s = jnp.where(pos, r2, 1.0)
    hi = _safe_sqrt(jnp.where(pos, jnp.clip(d1 / r2s, 0.0, 1.0), 0.0))
    lo = _safe_sqrt(jnp.where(pos, jnp.clip(d2 / r2s, 0.0, 1.0), 0.0))
    return [
        2.0 * (hi ** (2 * k + 1) - lo ** (2 * k + 1)) / (2 * k + 1) for k in range(3)
    ]


def _combinations(local, m, order):
    """Shell sums of ``(n, los^2, R^2, T^2, los^4, R^4, T^4, los^2R^2, los^2T^2,
    R^2T^2)`` from the local moments and the angular moments ``m``."""
    m0, m1, m2 = m
    s1 = m0 - m1  # int (1 - mu^2)
    s2 = m0 - 2.0 * m1 + m2  # int (1 - mu^2)^2
    x = m1 - m2  # int mu^2 (1 - mu^2)
    nu = local[..., 0]
    out = [nu * m0]
    if order >= 2:
        a2, b2 = local[..., 1], 0.5 * local[..., 2]
        out += [a2 * m1 + b2 * s1, a2 * s1 + b2 * m1, b2 * m0]
    if order >= 4:
        a4 = local[..., 3]
        ab = 0.5 * local[..., 4]  # <v_r^2 v_theta^2> = <v_r^2 v_phi^2>
        b4 = 0.375 * local[..., 5]  # <v_theta^4> = <v_phi^4>
        bc = 0.125 * local[..., 5]  # <v_theta^2 v_phi^2>
        out += [
            a4 * m2 + 6.0 * ab * x + b4 * s2,
            a4 * s2 + 6.0 * ab * x + b4 * m2,
            b4 * m0,
            x * (a4 + b4 - 2.0 * ab) + ab * (m2 - 2.0 * x + s2),
            ab * m1 + bc * s1,
            ab * s1 + bc * m1,
        ]
    return jnp.stack(out, axis=-1)


_GROUPS = {0: slice(0, 1), 2: slice(1, 4), 4: slice(4, 10)}


def _panel_nodes(order, group, infinite_panel, t, args):
    """Integrand at unit-interval nodes ``t`` of one panel: ``r^2 = R_0^2 + u^2``,
    ``u = u_max t`` (finite) or ``u = L t/(1 - t)`` (untruncated outer panel);
    ``r^2 dr = r u du``."""
    src, R0, u_max, L, R1, R2 = args
    if infinite_panel:
        # finite on the closed interval (batched evaluation may visit t = 1)
        ts = jnp.where(t < 1.0, t, 0.0)
        u = L * ts / (1.0 - ts)
        jac = jnp.where(t < 1.0, L / (1.0 - ts) ** 2, 0.0)
    else:
        u = u_max * t
        jac = u_max * jnp.ones_like(t)
    r2 = R0**2 + u**2
    r = jnp.sqrt(r2)
    local = src(r, order)
    m = _angular_moments(r2, (R0 - R1) * (R0 + R1) + u**2, (R0 - R2) * (R0 + R2) + u**2)
    vals = _combinations(local, m, order)[..., _GROUPS[group]]
    return (2.0 * jnp.pi * r * u * jac)[..., None] * vals


def _gk(f, args, epsrel):
    res = quad.integrate(
        f,
        quad.Interval(0.0, 1.0),
        args=args,
        method=quad.GaussKronrod(21),
        epsabs=0.0,
        epsrel=epsrel,
        max_evaluations=21 * 3 * _MAX_REGIONS,
        max_regions=_MAX_REGIONS,
    )
    return res.value, res.status == quad.QuadStatus.CONVERGED


def _integrate_group(src, R1, R2, order, group, epsrel):
    """One group's bin sums: panel ``[R_1, min(R_2, edge)]`` in ``u^2 = r^2 - R_1^2``
    and panel ``[R_2, edge]`` in ``u^2 = r^2 - R_2^2``."""
    zero = jnp.zeros((), dtype=jnp.float64)
    edge = src.edge
    top = jnp.minimum(R2, edge)
    uA = _safe_sqrt(jnp.maximum((top - R1) * (top + R1), 0.0))
    a, ok_a = _gk(
        partial(_panel_nodes, order, group, False), (src, R1, uA, zero, R1, R2), epsrel
    )
    if src.infinite:
        L = jnp.sqrt(R2**2 + src.profile.a**2)
        b, ok_b = _gk(
            partial(_panel_nodes, order, group, True),
            (src, R2, zero, L, R1, R2),
            epsrel,
        )
    else:
        uB = _safe_sqrt(jnp.maximum((edge - R2) * (edge + R2), 0.0))
        b, ok_b = _gk(
            partial(_panel_nodes, order, group, False),
            (src, R2, uB, zero, R1, R2),
            epsrel,
        )
    return a + b, ok_a & ok_b


def _volume_nodes(t, src):
    if src.infinite:
        a = src.profile.a
        ts = jnp.where(t < 1.0, t, 0.0)
        r, jac = a * ts / (1.0 - ts), jnp.where(t < 1.0, a / (1.0 - ts) ** 2, 0.0)
    else:
        r, jac = src.edge * t, src.edge * jnp.ones_like(t)
    return 4.0 * jnp.pi * r**2 * jac * src(r, 0)[..., 0]


def _volume_integral(src, epsrel=_EPSREL):
    """``int nu d^3r`` in source units."""
    val, ok = _gk(_volume_nodes, src, epsrel)
    return eqx.error_if(val, ~ok, "binned moments: volume quadrature did not converge")


def binned_sky_moments(source, R_edges, *, epsrel: float = _EPSREL) -> BinnedSkyMoments:
    """Exact bin means of ``v^2`` (and ``v^4``, if the source has them) of the stars
    in each on-sky annulus ``[R_edges[i], R_edges[i+1]]``.

    The variance of a bin's sample mean of ``v^2`` over ``n`` stars follows from
    these, ``(<v^4> - <v^2>^2) / n`` (and its covariances from the cross moments);
    a Gaussian measurement error of dispersion ``e`` adds ``e^2`` to ``<v^2>`` and
    ``6 <v^2> e^2 + 3 e^4`` to ``<v^4>``.
    """
    R_edges = jnp.asarray(R_edges, dtype=jnp.float64)
    order = source.order

    groups = (0, 2, 4)[: 1 + order // 2]

    def one(R1, R2):
        parts = [_integrate_group(source, R1, R2, order, g, epsrel) for g in groups]
        return (
            jnp.concatenate([v for v, _ in parts]),
            jnp.all(jnp.stack([ok for _, ok in parts])),
        )

    # lax.map holds one bin's quadrature in memory at a time; reverse mode through
    # a vmap over bins needs jaxstro at or after 1c21efe.
    vals, ok = jax.lax.map(lambda e: one(*e), (R_edges[:-1], R_edges[1:]))
    vals = eqx.error_if(
        vals, ~jnp.all(ok), "binned_sky_moments: quadrature did not converge"
    )
    n = vals[:, 0]
    safe = jnp.where(n > 0.0, n, 1.0)
    s2 = source.sigma2
    second = s2 * vals[:, 1:4] / safe[:, None]
    fourth = s2**2 * vals[:, 4:10] / safe[:, None] if order >= 4 else None
    return BinnedSkyMoments(
        R_edges=R_edges, number=source.nu_scale * n, second=second, fourth=fourth
    )


__all__ = [
    "BinnedSkyMoments",
    "binned_sky_moments",
    "jeans_moment_source",
    "michie_moment_source",
]
