# progenax/src/progenax/kinematics/eddington_df.py
"""Eddington distribution functions of components in a shared potential.

Each component's ergodic (or Osipkov-Merritt) DF is inverted at the exact radii
``r(Psi)`` of a continuous :class:`~progenax.profiles.shared_poisson.SharedPoissonSolution`
and represented exactly enough to be integrated and sampled without tables.

Where ``F(E) = sqrt(E) f(E)`` is not analytic (derived for the cored Plummer, EFF
and King families):

* below the component's own edge energy ``Psi_e`` it vanishes;
* just above ``Psi_e`` it carries the closed-form boundary term
  ``(d rho_Q/dPsi)_e sqrt(E/(E - Psi_e))`` (``Psi_e = 0``: a constant). On the
  untruncated domain (``r_t = inf``) every edge is at infinity, ``Psi_e = 0``, and
  the term vanishes: ``rho = o(r^-4)`` and ``Psi ~ M/r`` give
  ``d rho_Q/dPsi ~ r^2 rho_Q / M -> 0`` (Plummer, Osipkov-Merritt:
  ``rho_Q ~ Psi^3``), so ``f`` itself vanishes at escape;
* its integral part has square-root branch points where another component's edge
  makes the total density jump, ``E = Psi_k``.

Between consecutive edge energies the integral part is analytic in
``v = sqrt((E - E_a)/(E_b - E_a))``, so it is stored as a Chebyshev series in ``v``
per panel; the coefficient tail is its error estimate. Speed moments and the speed
draw then integrate smooth functions only (``E = E_a + (E_c - E_a) sin^2 phi`` per
panel removes every endpoint branch), by Gauss-Legendre quadrature.

Units: ``G = 1`` and total mass 1, as the shared solution.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxstro import quad
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import gauss_legendre_nodes, tanh_sinh_nodes
from jaxtyping import Array, Float

from progenax.numerics import (
    chebyshev_coefficients,
    chebyshev_evaluate,
    chebyshev_lobatto,
)
from progenax.profiles.density_poisson import component_extent
from progenax.profiles.shared_poisson import SharedPoissonSolution

_NORM = float(np.sqrt(8.0) * np.pi**2)

_TS_X, _TS_W = (np.asarray(a) for a in tanh_sinh_nodes(5))
_TS_XC, _TS_WC = (np.asarray(a) for a in tanh_sinh_nodes(4))
_TS_WC_ON_FINE = np.zeros_like(_TS_W)
for _x, _w in zip(_TS_XC, _TS_WC):
    _TS_WC_ON_FINE[np.argmin(np.abs(_TS_X - _x))] = _w
# Untruncated domain: the integrand of the Eddington integral is analytic at both
# ends of the theta range (no edge singularity; d^2 rho_Q/dPsi^2 -> 0 smoothly as
# Psi -> 0), so Gauss-Legendre converges geometrically, and its nodes stay a finite
# distance from Psi = 0 (tanh-sinh's endpoint clustering would put nodes at
# Psi ~ 1e-31 E, r ~ 1e31 r_s, where the x-derivatives underflow). 48 points; the
# 24-point rule on its own nodes is the error estimate.
_GL48_X, _GL48_W = (np.asarray(a) for a in gauss_legendre_nodes(48))
_GL24_X, _GL24_W = (np.asarray(a) for a in gauss_legendre_nodes(24))
_INF_X = np.concatenate([_GL48_X, _GL24_X])
_INF_W = np.concatenate([_GL48_W, np.zeros_like(_GL24_W)])
_INF_WC = np.concatenate([np.zeros_like(_GL48_W), _GL24_W])

# Chebyshev-Lobatto points of the DF representation per panel (in v on [0, 1]).
_N_DF = 33
# Geometric grading toward each panel's lower energy: sub-panel edges at
# E_a + (E_b - E_a) 4^-k, k = 1.._LEVELS, so that F changes by a bounded factor
# within each sub-panel and its error is certified against its own scale.
_LEVELS = 6
_GRADE = 0.25
# Gauss-Legendre points of the moment and draw integrals per panel (in phi).
_GL_X, _GL_W = (np.asarray(a) for a in gauss_legendre_nodes(32))
# Relative tolerances the build certifies (quadrature and representation).
DF_RTOL = 1e-9


def component_edge(solution: SharedPoissonSolution, j: int):
    """Outer edge of component ``j`` inside the cluster: ``min(extent_j, r_t)``
    (``inf`` on the untruncated domain)."""
    e = component_extent(solution.profiles[j])
    return solution.r_t if e is None else jnp.minimum(e, solution.r_t)


def component_radial_integral(solution: SharedPoissonSolution, j: int, integrand):
    """``(domain, mapped)``: a finite interval and integrand whose integral is
    ``int integrand(r, args) dr`` over component ``j``'s radii.

    ``[0, edge_j]`` as it is; on the untruncated domain ``[0, inf)`` becomes
    ``t = r/(r + r_s)`` on ``[0, 1]``, ``dr/dt = (r + r_s)^2/r_s``, and the mapped
    integrand is 0 at ``t = 1``: the limit for the radial moments of a density
    ``o(r^-4)``, whose integrands fall faster than ``r^-2``.
    """
    zero = jnp.zeros((), dtype=jnp.float64)
    if not solution.infinite:
        return quad.Interval(zero, component_edge(solution, j)), integrand

    def mapped(t, args):
        r_s = solution.r_s
        inner = t < 1.0
        ts = jnp.where(inner, t, 0.5)
        r = r_s * ts / (1.0 - ts)
        jac = (r + r_s) ** 2 / r_s
        val = integrand(r, args)
        tail = (1,) * (val.ndim - jac.ndim)  # integrands may carry trailing components
        keep = inner.reshape(inner.shape + tail)
        return jnp.where(keep, val * jac.reshape(jac.shape + tail), 0.0)

    return quad.Interval(zero, jnp.ones((), dtype=jnp.float64)), mapped


def _om_inverse_square(r_a):
    if r_a is None:
        return jnp.zeros(())
    r_a = jnp.asarray(r_a, dtype=jnp.float64)
    finite = jnp.isfinite(r_a)
    return jnp.where(finite, 1.0 / jnp.where(finite, r_a, 1.0) ** 2, 0.0)


def _edge_data(solution, j, r_a):
    """Edge energies of all components, this component's edge, Psi_e and the
    boundary slope ``(d rho_Q/dPsi)_e / (sqrt 8 pi^2)``; and ``h(r) = d rho_Q/dx``."""
    J = solution.n_comp
    w_j = solution.weights[j]
    inv_a2 = _om_inverse_square(r_a)

    def h_hx(r):
        rho, rx, rxx = solution.component_x(j, r)
        weight = 1.0 + r**2 * inv_a2
        h = w_j * (inv_a2 * rho + weight * rx)
        hx = w_j * (2.0 * inv_a2 * rx + weight * rxx)
        return h, hx

    if solution.infinite:
        # Every edge at r = inf: Psi_e = 0 and the boundary slope is its limit 0.
        zero = jnp.zeros((), dtype=jnp.float64)
        return jnp.zeros(J, dtype=jnp.float64), zero, zero, h_hx

    edges_r = jnp.stack([component_edge(solution, k) for k in range(J)])
    Psi_edges = solution.potential(edges_r)
    h_e, _ = h_hx(edges_r[j])
    p_e, _ = solution.x_derivatives(edges_r[j])
    return Psi_edges, Psi_edges[j], h_e / p_e / _NORM, h_hx


def eddington_integral(solution: SharedPoissonSolution, j: int, E, r_a=None):
    """Integral part of ``F_j(E) = sqrt(E) f_j(E)``, and the same by the nested
    coarser rule (its quadrature-error estimate):

        I(E) = sqrt(E) int_{Psi_e}^{E} (d^2 rho_Q/dPsi^2) dPsi / sqrt(E - Psi) / (sqrt 8 pi^2),

    zero for ``E <= Psi_e``. ``d^2 rho_Q/dPsi^2 = (h_x p - h p_x)/p^3`` with
    ``h = d rho_Q/dx`` and ``p = dPsi/dx`` (``x = r^2``) at the exact radius
    ``r(Psi)``. With ``Psi = Psi_e + (E - Psi_e) cos^2 theta``,
    ``dPsi/sqrt(E - Psi) = 2 sqrt(E - Psi_e) cos(theta) d theta`` removes
    ``1/sqrt(E - Psi)`` and a King edge's ``(Psi - Psi_e)^{-1/2}``; panels in
    ``theta`` are split at every other component's edge energy (where the total
    density jumps). Tanh-sinh level 5; level 4 on the same values is the estimate.
    On the untruncated domain (no edges, integrand analytic at both ends):
    48-point Gauss-Legendre, with the 24-point rule as the estimate.
    """
    E = jnp.asarray(E, dtype=jnp.float64)
    Psi_edges, Psi_e, _, h_hx = _edge_data(solution, j, r_a)

    def g(r):
        p, px = solution.x_derivatives(r)
        h, hx = h_hx(r)
        return (hx * p - h * px) / p**3

    if solution.infinite:
        x, W, Wc = (jnp.asarray(q) for q in (_INF_X, _INF_W, _INF_WC))
    else:
        x, W, Wc = (jnp.asarray(q) for q in (_TS_X, _TS_W, _TS_WC_ON_FINE))

    def one(Ek):
        D = Ek - Psi_e
        above = D > 0.0
        Ds = jnp.where(above, D, 1.0)
        # An edge energy strictly between Psi_e and E cuts the theta range at
        # arccos(sqrt((Psi_k - Psi_e)/(E - Psi_e))) and moves with the parameters;
        # the rest sit at the ends (pi/2 below the range, 0 above) as constants.
        inside = (Psi_edges > Psi_e) & (Psi_edges < Ek)
        ratio = jnp.where(inside, (Psi_edges - Psi_e) / Ds, 0.5)
        theta_k = jnp.where(
            inside,
            jnp.arccos(jnp.sqrt(ratio)),
            jnp.where(Psi_edges >= Ek, 0.0, jnp.pi / 2),
        )
        if solution.infinite:
            # No edges: one panel, theta in [0, pi/2] (a zero-width panel at
            # pi/2 would evaluate the integrand at Psi = 0, r = inf).
            cuts = jnp.asarray([0.0, jnp.pi / 2])
        else:
            cuts = jnp.sort(
                jnp.concatenate([jnp.zeros(1), theta_k, jnp.full(1, jnp.pi / 2)])
            )
        a, b = cuts[:-1, None], cuts[1:, None]
        theta = a + (b - a) * (x[None] + 1.0) / 2.0
        c = jnp.cos(theta)
        r = solution.radius_of_potential(Psi_e + Ds * c**2)
        vals = g(r) * c * (b - a) / 2.0
        lead = 2.0 * jnp.sqrt(jnp.where(above, Ek, 1.0) * Ds) / _NORM
        return (
            jnp.where(above, lead * jnp.sum(W * vals), 0.0),
            jnp.where(above, lead * jnp.sum(Wc * vals), 0.0),
        )

    flat = E.reshape(-1)
    I, Ic = jax.lax.map(one, flat)
    return I.reshape(E.shape), Ic.reshape(E.shape)


class EddingtonDF(eqx.Module):
    """``F(E) = sqrt(E) f(E)`` of one component, as a closed-form boundary term plus a
    piecewise Chebyshev series in ``v = sqrt((E - E_a)/(E_b - E_a))``.

    Attributes:
        cuts: ascending panel energies ``Psi_e, ..., Psi0`` (zero-width panels allowed).
        coeffs: ``(n_panel, n_df)`` Chebyshev coefficients of the integral part.
        slope: boundary coefficient ``(d rho_Q/dPsi)_e / (sqrt 8 pi^2)``.
        Psi_e: the component's own edge energy.
        quad_error: largest ``|I - I_coarse|`` relative to its panel's ``max |F|``
            (inversion error).
        cheb_error: largest last-two-coefficient size relative to its panel's
            ``max |F|`` (representation error).
        margin: realizability margin ``min_nodes (F + |I - I_coarse|) / max F``.
    """

    cuts: Float[Array, " n_cut"]
    coeffs: Float[Array, "n_panel n_df"]
    slope: Float[Array, ""]
    Psi_e: Float[Array, ""]
    quad_error: Float[Array, ""]
    cheb_error: Float[Array, ""]
    margin: Float[Array, ""]

    def __init__(
        self,
        solution: SharedPoissonSolution,
        j: int,
        r_a=None,
        *,
        n_df: int = _N_DF,
        levels: int = _LEVELS,
    ):
        Psi_edges, Psi_e, slope, _ = _edge_data(solution, j, r_a)
        Psi0 = solution.Psi0
        base = jnp.sort(
            jnp.concatenate([Psi_e[None], jnp.maximum(Psi_edges, Psi_e), Psi0[None]])
        )
        lo, hi = base[:-1, None], base[1:, None]
        grade = _GRADE ** jnp.arange(levels, 0, -1, dtype=jnp.float64)
        inner = lo + (hi - lo) * grade[None]
        self.cuts = jnp.concatenate(
            [jnp.concatenate([lo, inner], axis=1).ravel(), base[-1:]]
        )
        a, b = self.cuts[:-1, None], self.cuts[1:, None]
        v = (jnp.asarray(chebyshev_lobatto(n_df)) + 1.0) / 2.0
        E_nodes = a + (b - a) * v[None] ** 2
        I, Ic = eddington_integral(solution, j, E_nodes, r_a)
        live = (b > a)[:, 0]
        # a zero-width panel holds no energies: zero coefficients, so an energy
        # assigned to it (only one below the support, where F is masked to 0) gives
        # a finite value and not the integral's value at a degenerate node set
        self.coeffs = jnp.where(live[:, None], chebyshev_coefficients(I), 0.0)
        self.slope = slope
        self.Psi_e = Psi_e
        # Errors relative to each panel's own scale (zero-width panels excluded).
        F = I + slope * self._ratio(E_nodes)
        scale = jnp.where(live, jnp.max(jnp.abs(F), axis=1), 1.0)
        self.quad_error = jnp.max(
            jnp.where(live, jnp.max(jnp.abs(I - Ic), axis=1) / scale, 0.0)
        )
        self.cheb_error = jnp.max(
            jnp.where(live, jnp.max(jnp.abs(self.coeffs[:, -2:]), axis=1) / scale, 0.0)
        )
        ok = E_nodes > Psi_e
        self.margin = jnp.min(jnp.where(ok, F + jnp.abs(I - Ic), jnp.inf)) / jnp.max(
            jnp.abs(F)
        )

    # ---------------------------------------------------------------- evaluation

    def _ratio(self, E):
        """``sqrt(E/(E - Psi_e))`` above the edge (1 if ``Psi_e = 0``), else 0."""
        above = E > self.Psi_e
        gap = jnp.where(above, E - self.Psi_e, 1.0)
        val = jnp.sqrt(jnp.where(above, E, 1.0) / gap)
        return jnp.where(self.Psi_e <= 0.0, 1.0, jnp.where(above, val, 0.0))

    def _integral_part(self, E):
        P = self.coeffs.shape[0]
        p = jnp.clip(jnp.searchsorted(self.cuts, E, side="right") - 1, 0, P - 1)
        a, b = self.cuts[p], self.cuts[p + 1]
        width = jnp.where(b > a, b - a, 1.0)
        # E below the panel only where it is below the support (masked below);
        # keep the masked branch finite: XLA may recompute E in another fusion
        # with different rounding, so a NaN there would reach the kept branch
        v = jnp.sqrt(jnp.where(E > a, E - a, 0.0) / width)
        val = chebyshev_evaluate(self.coeffs[p], 2.0 * v - 1.0)
        return jnp.where(E > self.Psi_e, val, 0.0)

    def F(self, E):
        """``sqrt(E) f(E)``; zero below the edge energy, ``slope`` at ``E = 0``
        for an edge at the cluster radius."""
        E = jnp.asarray(E, dtype=jnp.float64)
        at_zero_edge = (self.Psi_e <= 0.0) & (E >= 0.0)
        bterm = jnp.where(
            at_zero_edge | (E > self.Psi_e), self.slope * self._ratio(E), 0.0
        )
        return jax.vmap(self._integral_part)(E.reshape(-1)).reshape(E.shape) + bterm

    # ---------------------------------------------------------------- moments

    def _panel_integrand(self, Psi, power):
        """Per panel and GL node in ``phi``: ``(2(Psi - E))^{power/2} F(E)/sqrt(E)
        dE/dphi`` with ``E = a + (c - a) sin^2 phi``, ``c = min(b, Psi)``; the node
        values times ``pi/4`` weights sum to ``int w^{power+1} f dE`` per panel."""
        a, b = self.cuts[:-1], self.cuts[1:]
        c = jnp.minimum(b, Psi)
        live = c > a
        span = jnp.where(live, c - a, 0.0)
        phi = (jnp.asarray(_GL_X) + 1.0) * jnp.pi / 4.0
        s, co = jnp.sin(phi), jnp.cos(phi)
        E = a[:, None] + span[:, None] * s[None] ** 2
        dE = 2.0 * span[:, None] * (s * co)[None]
        Es = jnp.where(live[:, None], E, 1.0)
        # Psi - E as a sum of non-negative terms (no cancellation, never negative)
        rest = jnp.where(
            live[:, None],
            (Psi - jnp.where(live, c, Psi))[:, None] + span[:, None] * co**2,
            1.0,
        )
        val = (2.0 * rest) ** (power / 2.0) * self.F(Es) / jnp.sqrt(Es) * dE
        return jnp.where(live[:, None], val, 0.0)

    def speed_moments(self, Psi, *, fourth: bool = False):
        """``(int w^2 f dw, int w^4 f dw)`` at relative potential ``Psi`` (0 at or
        below the edge energy). ``rho_DF = 4 pi`` times the first.

        With ``fourth=True`` a third entry ``int w^6 f dw`` follows: the fourth
        speed moment, which with the second sets the per-star variance of
        ``w^2`` (the sampling covariance of binned second moments).
        """
        Psi = jnp.asarray(Psi, dtype=jnp.float64)
        w = jnp.asarray(_GL_W) * jnp.pi / 4.0
        powers = (1.0, 3.0, 5.0) if fourth else (1.0, 3.0)

        def one(P):
            above = P > self.Psi_e
            Ps = jnp.where(above, P, self.cuts[-1])
            return tuple(
                jnp.where(above, jnp.sum(self._panel_integrand(Ps, p) @ w), 0.0)
                for p in powers
            )

        moments = jax.vmap(one)(Psi.reshape(-1))
        return tuple(m.reshape(Psi.shape) for m in moments)

    def speed_second_moment(self, Psi):
        """``E[w^2 | Psi]`` (0 at or below the edge energy)."""
        m0, m2 = self.speed_moments(Psi)
        ok = m0 > 0.0
        return jnp.where(ok, m2 / jnp.where(ok, m0, 1.0), 0.0)

    # ---------------------------------------------------------------- speed draw

    def sample_speed(self, u, Psi):
        """Speed ``w ~ w^2 f(Psi - w^2/2)`` from a unit uniform ``u`` (exact inverse).

        ``u`` must lie in ``(0, 1)``; the speed increases with ``u``. The panel is
        chosen by its share of
        ``int w^2 f dw``; inside it the cumulative integral in ``phi`` (smooth on
        ``[0, pi/2]``) is inverted by the certified root solve (implicit-function
        derivative). ``Psi`` at or below the edge energy gives 0.
        """
        u = jnp.asarray(u, dtype=jnp.float64)
        Psi = jnp.asarray(Psi, dtype=jnp.float64)
        # NumPy constants: the root solve's derivative rule closes over the CDF,
        # so nothing it closes over may be a tracer (all traced inputs go in
        # params).
        w = _GL_W * (np.pi / 4.0)
        x = _GL_X

        def one(u_speed, P):
            # Panels run up in energy, i.e. down in speed: draw the energy at
            # 1 - u so that the speed increases with u.
            uu = 1.0 - u_speed
            above = P > self.Psi_e
            Ps = jnp.where(above, P, self.cuts[-1])
            masses = self._panel_integrand(Ps, 1.0) @ w
            cum = jnp.cumsum(masses)
            target = uu * cum[-1]
            p = jnp.searchsorted(cum, target, side="right")
            prior = jnp.where(p > 0, cum[jnp.maximum(p - 1, 0)], 0.0)
            frac = (target - prior) / masses[p]
            a = self.cuts[p]
            cpan = jnp.minimum(self.cuts[p + 1], Ps)

            def h(phi, params):
                dfm, a_, c_, P_, _ = params
                s, co = jnp.sin(phi), jnp.cos(phi)
                E = a_ + (c_ - a_) * s**2
                return (
                    jnp.sqrt(2.0 * ((P_ - c_) + (c_ - a_) * co**2))
                    * dfm.F(E)
                    / jnp.sqrt(E)
                    * 2.0
                    * (c_ - a_)
                    * s
                    * co
                )

            # params carry the panel mass (the same GL sum as `masses`), so the
            # normalized CDF's parameter derivative includes it.
            # At phi = 0 the integrand is 0 * inf (E = 0 on the lowest panel);
            # the CDF there is exactly 0.
            def cdf(phi, params):
                pos = phi > 0.0
                ph = jnp.where(pos, phi, 1.0)
                nodes = (x + 1.0) * ph / 2.0
                part = jnp.sum(jax.vmap(lambda q: h(q, params))(nodes) * _GL_W) * ph / 2
                return jnp.where(pos, part / params[4], 0.0)

            def pdf(phi, params):
                return h(phi, params) / params[4]

            phi = certified_ppf(
                cdf,
                (self, a, cpan, Ps, masses[p]),
                frac,
                0.0,
                jnp.pi / 2.0,
                pdf=pdf,
            )
            speed = jnp.sqrt(2.0 * ((Ps - cpan) + (cpan - a) * jnp.cos(phi) ** 2))
            return jnp.where(above, speed, 0.0)

        flat = jax.vmap(one)(u.reshape(-1), jnp.broadcast_to(Psi, u.shape).reshape(-1))
        return flat.reshape(u.shape)


__all__ = [
    "DF_RTOL",
    "EddingtonDF",
    "component_edge",
    "component_radial_integral",
    "eddington_integral",
]
