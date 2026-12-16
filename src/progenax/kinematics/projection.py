r"""Projected phase-space distributions of isotropic spherical equilibria.

What an observer measures of a spherical cluster is its distribution on the sky:
star counts at projected radius ``R``, line-of-sight velocities and proper motions.
This module returns those distributions for any isotropic distribution function
``f(epsilon)`` of the relative energy ``epsilon = Psi(r) - v^2/2``, as one family
of operators shared by every model.

The identity
------------
Integrating ``f`` over ``k`` Cartesian velocity components leaves a function of the
relative energy left in the remaining components, given by the Riemann-Liouville
fractional integral of ``f`` of order ``k/2``:

.. math::
    \int f\!\left(X - \tfrac12\textstyle\sum_{i\le k} v_i^2\right)
    \mathrm{d}^k v = (2\pi)^{k/2}\, K_{k/2}(X), \qquad
    K_\alpha(X) = \frac{1}{\Gamma(\alpha)} \int_0^X f(\epsilon)\,
    (X - \epsilon)^{\alpha - 1}\, \mathrm{d}\epsilon .

So the number density is ``nu(r) = (2 pi)^{3/2} K_{3/2}(Psi(r))``; the density of
one line-of-sight velocity ``v`` at a point is ``2 pi K_1(Psi - v^2/2)``; and of a
proper-motion pair ``(v_x, v_y)`` it is ``sqrt(2 pi) K_{1/2}(Psi - (v_x^2 + v_y^2)/2)``.
Projecting along the line of sight is one more integral in ``z``:

.. math::
    \Sigma(R) = 2\int_0^{z_{\rm t}} \nu\, \mathrm{d}z, \qquad
    \Sigma(R)\,\mathcal{L}(v \mid R) = 2\int_0^{z_{\rm t}}
    2\pi K_1\!\left(\Psi(r) - \tfrac{v^2}{2}\right) \mathrm{d}z,
    \qquad r^2 = R^2 + z^2 .

For the lowered isothermal family ``f = A E_gamma(g, epsilon/s^2)`` (King ``g=1``,
Wilson ``g=2``, Woolley ``g=0``; Gieles & Zocchi 2015, Eq. 1) the fractional
integral is closed: ``K_alpha = A s^{2 alpha} E_gamma(g + alpha, X/s^2)`` (Gieles &
Zocchi 2015, Appendix B). For the Plummer sphere ``f = A epsilon^{7/2}`` it is
``A Gamma(9/2)/Gamma(9/2 + alpha) X^{7/2 + alpha}``.

A component is a kernel ``K_alpha`` and the relative potential ``Psi(r)`` it
rides; a multi-component model is a sum of components in one potential, each with
its own number normalization.

Numerical method
----------------
Every ``z`` integral is taken on ``[0, z_edge]`` with ``z = z_edge t`` by adaptive
Gauss-Kronrod (21 points) to relative tolerance ``epsrel``; non-convergence
raises. ``z_edge`` is where the integrand's support ends: the tidal radius for
``Sigma``, and for ``L(v | R)`` the radius where ``Psi(r) = v^2/2`` (a velocity
cannot exceed the local escape speed), found by a certified root of the monotone
potential. The integrand then vanishes at ``t = 1`` as a power of ``1 - t`` and
has no interior kink. A Gaussian measurement error of dispersion ``e`` is
convolved exactly, as an inner integral over the true velocity
``v' = sqrt(2 Psi) y``, ``y`` in ``[-1, 1]``, inside the ``z`` integral.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln
from jaxstro import quad
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float

from progenax.profiles.limepy import lowered_exponential

_EPSREL = 1e-10
_MAX_REGIONS = 64


# =============================================================================
# Fractional energy kernels K_alpha(X) of isotropic distribution functions
# =============================================================================


class LoweredKernel(eqx.Module):
    """``K_alpha`` of ``f = E_gamma(g, epsilon/s^2)``: ``s^(2 alpha) E_gamma(g +
    alpha, X/s^2)`` (Gieles & Zocchi 2015, App. B). ``s2`` is the squared velocity
    scale; ``g`` the truncation parameter."""

    g: Float[Array, ""]
    s2: Float[Array, ""]

    def __call__(self, alpha, X):
        X = jnp.asarray(X)
        w = jnp.where(X > 0.0, X / self.s2, 0.0)
        return self.s2**alpha * jnp.where(
            X > 0.0, lowered_exponential(self.g + alpha, w), 0.0
        )


class PolytropeKernel(eqx.Module):
    """``K_alpha`` of ``f = epsilon^n`` (Plummer: ``n = 7/2``):
    ``Gamma(n + 1)/Gamma(n + 1 + alpha) X^(n + alpha)``."""

    n: Float[Array, ""]

    def __call__(self, alpha, X):
        X = jnp.asarray(X)
        pos = X > 0.0
        lnX = jnp.log(jnp.where(pos, X, 1.0))
        val = jnp.exp(
            gammaln(self.n + 1.0)
            - gammaln(self.n + 1.0 + alpha)
            + (self.n + alpha) * lnX
        )
        return jnp.where(pos, val, 0.0)


class ScaledPoissonPotential(eqx.Module):
    """``Psi(r) = s^2 W(r / r_c)`` of a dimensionless Poisson solution ``W(xi)``."""

    s2: Float[Array, ""]
    r_c: Float[Array, ""]
    solution: eqx.Module

    def __call__(self, r):
        return self.s2 * self.solution.potential(jnp.asarray(r) / self.r_c)


class PlummerPotential(eqx.Module):
    """``Psi(r) = G M / sqrt(r^2 + a^2)`` of the Plummer sphere."""

    GM: Float[Array, ""]
    a: Float[Array, ""]

    def __call__(self, r):
        r = jnp.asarray(r)
        return self.GM / jnp.sqrt(r**2 + self.a**2)


class Component(eqx.Module):
    """One isotropic population: ``nu(r) = A (2 pi)^(3/2) K_(3/2)(Psi(r))``.

    ``kernel(alpha, X)`` is the fractional integral of the component's DF (up to
    the constant ``A``); ``amplitude`` is ``A``, so that ``nu`` is a number density
    in the caller's units.
    """

    kernel: Callable
    amplitude: Float[Array, ""]


def _gk(f, lo, hi, args, epsrel, epsabs=0.0, gradient="replay"):
    res = quad.integrate(
        f,
        quad.Interval(lo, hi),
        args=args,
        method=quad.GaussKronrod(21),
        epsabs=epsabs,
        epsrel=epsrel,
        max_evaluations=21 * 3 * _MAX_REGIONS,
        max_regions=_MAX_REGIONS,
        gradient=gradient,
    )
    return res.value, res.status


class IsotropicProjection(eqx.Module):
    """Projected distributions of one or more isotropic components in a shared
    spherical potential.

    Attributes:
        psi: relative potential ``Psi(r) > 0`` inside the system [velocity^2], zero
            at and beyond ``r_t`` for a truncated model; a differentiable callable.
        psi0: ``Psi(0)`` [velocity^2].
        r_t: truncation radius [length]; for an untruncated model (``infinite``)
            the length scale of the radial maps ``r = r_t x/(1 - x)``.
        components: tuple of :class:`Component`.
        infinite: ``True`` for a model without a truncation radius (Plummer).
    """

    psi: Callable
    psi0: Float[Array, ""]
    r_t: Float[Array, ""]
    components: tuple
    infinite: bool = eqx.field(static=True, default=False)

    # ------------------------------------------------------------ line of sight
    # Every quadrature integrand is a module-level function of its nodes and an
    # explicit argument tuple (the projection itself included), so that reverse-mode
    # replay of the adaptive rule sees every traced input.
    def _z_integral(self, point_fn, R, z_edge, extra, epsrel, k):
        """``2 int_0^z_edge point_fn(self, r(z), extra) dz`` by adaptive
        Gauss-Kronrod in ``t``, with ``z = L u/(1 - u)``, ``u = t_edge t``, ``L =
        sqrt(r_t^2 + R^2)`` and ``t_edge = z_edge/(L + z_edge)`` (1 for ``z_edge =
        inf``). The map puts nodes on the scale ``L`` where the stars are, whatever
        the length of the line of sight (a slow star's range ``z_edge`` can exceed
        ``L`` by many decades in an untruncated model).

        Accuracy: relative ``epsrel``, or absolute ``epsrel`` times the
        distribution's own scale at ``R``, ``2 L sum_j A_j (2 pi)^(k/2)
        K_j,k/2(Psi(R))`` (an upper bound on its peak, which is at zero velocity),
        whichever is looser. The absolute part matters only near the escape speed,
        where the density falls to zero and ``X = Psi - w`` is a difference of two
        nearly equal numbers: there the integrand carries a rounding error of
        relative size ``eps Psi / X`` that no subdivision can remove."""
        L = jnp.sqrt(self.r_t**2 + R**2)
        t_edge = jnp.where(jnp.isinf(z_edge), 1.0, z_edge / (L + z_edge))
        scale = L * jnp.max(self._kernel_sum(k, self.psi(R)))
        val, st = _gk(
            partial(_z_node_values, point_fn),
            0.0,
            1.0,
            (self, R, L, t_edge, extra),
            epsrel,
            epsrel * scale,
        )
        return 2.0 * val, st

    def _r_of_x(self, x):
        return self.r_t * x / (1.0 - x) if self.infinite else self.r_t * x

    def _radius_of_psi(self, target):
        """Radius where ``Psi(r) = target``, by a certified root of the monotone
        potential in ``x`` (``r = r_t x``, or ``r_t x/(1 - x)`` untruncated); the
        support's end where the target lies outside ``(0, psi0)``."""
        inside = (target > 0.0) & (target < self.psi0)
        u = jnp.where(inside, (self.psi0 - target) / self.psi0, 0.5)
        x = certified_ppf(_root_cdf, self, u, 0.0, 1.0, pdf=_root_pdf, atol=1e-15)
        r = self._r_of_x(x)
        edge = jnp.inf if self.infinite else self.r_t
        return jnp.where(inside, r, jnp.where(target <= 0.0, edge, 0.0))

    def _kernel_sum(self, k, X):
        """``sum_j A_j (2 pi)^(k/2) K_j,k/2(X)``, per component on the last axis."""
        return jnp.stack(
            [
                c.amplitude * (2.0 * jnp.pi) ** (0.5 * k) * c.kernel(0.5 * k, X)
                for c in self.components
            ],
            axis=-1,
        )

    def _projected(self, k, w, R, epsrel):
        """``2 int dz sum_j A_j (2 pi)^(k/2) K_j,k/2(Psi(r) - w)``: the projected
        density at ``R`` of the ``3 - k`` velocity components left, whose kinetic
        energy per unit mass is ``w``. The ``z`` range ends where ``Psi = w``."""
        r_w = self._radius_of_psi(w)
        z_w = jnp.where(jnp.isinf(r_w), jnp.inf, _sqrt_positive(r_w**2 - R**2))
        return self._z_integral(partial(_kernel_at, k), R, z_w, w, epsrel, k)

    @staticmethod
    def _raise(val, st, what):
        return eqx.error_if(
            val,
            jnp.any(st != quad.QuadStatus.CONVERGED),
            f"{what}: projection quadrature did not converge",
        )

    # ------------------------------------------------------------- 3-D totals
    def number_density(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Number density per component ``nu_j(r)``, shape ``r.shape + (n_comp,)``."""
        return self._kernel_sum(3, self.psi(jnp.asarray(r)))

    def total_number(self, *, epsrel: float = _EPSREL) -> Float[Array, " n_comp"]:
        """``int nu_j d^3 r`` per component, by adaptive quadrature in ``x``."""
        val, st = _gk(_total_node_values, 0.0, 1.0, self, epsrel)
        return self._raise(val, st, "total_number")

    # ------------------------------------------------------- sky distributions
    def surface_density(self, R, *, epsrel: float = _EPSREL):
        """Projected number density ``Sigma_j(R)`` per component, shape
        ``R.shape + (n_comp,)``."""
        R = jnp.asarray(R, dtype=jnp.float64)
        val, st = jax.vmap(
            lambda Ri: self._projected(3, jnp.zeros((), R.dtype), Ri, epsrel)
        )(R.reshape(-1))
        return self._raise(val, st, "surface_density").reshape(R.shape + (-1,))

    def los_density(
        self, v, R, *, error=None, epsrel: float = _EPSREL, derivative="replay"
    ):
        """``Sigma_j(R) L_j(v | R)`` per component: the projected number density of
        stars at ``R`` with line-of-sight velocity ``v`` (per unit ``v``), shape
        ``broadcast(v, R).shape + (n_comp,)``. By isotropy it is also the density of
        any one proper-motion component. ``error``: dispersion of a Gaussian
        measurement error (broadcastable), convolved exactly; ``None`` for the true
        velocities. ``derivative``: how the error-convolved density is
        differentiated (see :meth:`_velocity_density`)."""
        return self._velocity_density(
            2, "los", v, R, error, epsrel, "los_density", derivative
        )

    def pm_density(
        self, v_pm, R, *, error=None, epsrel: float = _EPSREL, derivative="replay"
    ):
        """Projected density of the proper-motion vector at on-sky radius ``R``,
        per unit area of the velocity plane, as a function of its magnitude
        ``v_pm = |(v_x, v_y)|`` (isotropic: it depends on nothing else), shape
        ``broadcast(v_pm, R).shape + (n_comp,)``. ``error``: dispersion per axis
        of an isotropic Gaussian measurement error, convolved exactly.
        ``derivative``: as for :meth:`los_density`."""
        return self._velocity_density(
            1, "pm", v_pm, R, error, epsrel, "pm_density", derivative
        )

    def _velocity_density(self, k, kind, v, R, error, epsrel, what, derivative):
        """With a measurement error the density is a double integral: over the
        line of sight and, inside it, over the true velocity. ``derivative``
        chooses how it is differentiated:

        - ``"replay"``: each adaptive integral replays its accepted rule; forward
          and reverse mode. Under a forward-mode derivative the inner integrals
          are solved again at every outer node and replayed over all their region
          slots, which costs about 300 times the value.
        - ``"forward"``: forward mode only. The tangent is integrated alongside
          the value, as the derivative of the integrand under both integral
          signs (the integration variables are mapped to fixed ``[0, 1]``
          intervals, and the integrand vanishes at the moving support ends, so no
          boundary terms arise), with both integrals adaptive on value and
          tangent together: the derivative's own quadrature error is controlled,
          to the same tolerance. Measured 2026-12-16 (King ``W_0 = 7``, 1 km/s
          errors): value and four tangents in 7.6 ms per star against 344 ms with
          replay; agreement with the replay derivative to ``3e-9`` of the value.
          Reverse mode raises.

        Without a measurement error there is one integral, and both options
        replay it."""
        if derivative not in ("replay", "forward"):
            raise ValueError('derivative must be "replay" or "forward"')
        v, R = jnp.broadcast_arrays(
            jnp.asarray(v, dtype=jnp.float64), jnp.asarray(R, dtype=jnp.float64)
        )
        shape = v.shape
        if error is None:
            out, st = jax.vmap(
                lambda vi, Ri: self._projected(k, 0.5 * vi**2, Ri, epsrel)
            )(v.ravel(), R.ravel())
        else:
            e = jnp.broadcast_to(jnp.asarray(error, dtype=jnp.float64), shape)

            def one(vi, Ri, ei):
                z_edge = (
                    jnp.inf if self.infinite else _sqrt_positive(self.r_t**2 - Ri**2)
                )
                return self._z_integral(
                    partial(_convolved_at, k, kind, epsrel),
                    Ri,
                    z_edge,
                    (vi, ei),
                    epsrel,
                    k,
                )

            if derivative == "forward":
                out = jax.vmap(
                    lambda vi, Ri, ei: _forward_convolved(
                        k, kind, epsrel, self, vi, Ri, ei
                    )
                )(v.ravel(), R.ravel(), e.ravel())
                return out.reshape(shape + (-1,))
            out, st = jax.vmap(one)(v.ravel(), R.ravel(), e.ravel())
        return self._raise(out, st, what).reshape(shape + (-1,))


# ----------------------------------------------------------------------------
# Quadrature integrands (pure functions of nodes and explicit arguments)
# ----------------------------------------------------------------------------


def _sqrt_positive(x):
    """``sqrt(x)`` for ``x > 0`` and 0 otherwise: the length of a support (a line
    of sight inside the tidal radius, the speed range below escape) that is empty
    where ``x <= 0``. There the quantity is identically zero in a neighbourhood,
    so its derivative is exactly 0; ``sqrt(maximum(x, 0))`` would give the
    derivative ``0 * inf = nan`` (the maximum passes a zero tangent into the
    square root at 0), which reached every parameter derivative of a projection
    evaluated at ``R >= r_t``."""
    inside = x > 0.0
    return jnp.where(inside, jnp.sqrt(jnp.where(inside, x, 1.0)), 0.0)


def _root_cdf(x, proj):
    return (proj.psi0 - proj.psi(proj._r_of_x(x))) / proj.psi0


def _root_pdf(x, proj):
    return jax.grad(_root_cdf)(x, proj)


def _z_node_values(point_fn, t, args):
    proj, R, L, t_edge, extra = args
    u = t_edge * t
    z = L * u / (1.0 - u)
    jac = t_edge * L / (1.0 - u) ** 2
    r = jnp.sqrt(R**2 + z**2)
    return jac[..., None] * point_fn(proj, r, extra)


def _kernel_at(k, proj, r, w):
    return proj._kernel_sum(k, proj.psi(r) - w)


def _total_node_values(x, proj):
    r = proj._r_of_x(x)
    jac = proj.r_t / (1.0 - x) ** 2 if proj.infinite else proj.r_t
    return (4.0 * jnp.pi * r**2 * jac)[..., None] * proj.number_density(r)


def _measurement_kernel(kind, q, v, e):
    """Measurement kernel times the velocity-measure Jacobian, for a true speed
    ``q``. LOS: the Gaussian of the measured ``v`` about both signs of the true
    velocity. PM: the 2-D isotropic Gaussian about a true vector of magnitude
    ``q``, averaged over its direction, times the ring measure ``2 pi q``,
    ``q/e^2 exp(-(v - q)^2/2e^2) I0e(v q/e^2)``."""
    if kind == "los":
        c = 1.0 / (jnp.sqrt(2.0 * jnp.pi) * e)
        return c * (
            jnp.exp(-0.5 * ((v - q) / e) ** 2) + jnp.exp(-0.5 * ((v + q) / e) ** 2)
        )
    return (
        q
        / e**2
        * jnp.exp(-0.5 * ((v - q) / e) ** 2)
        * jax.scipy.special.i0e(v * q / e**2)
    )


def _inner_node_values(k, kind, y, args):
    proj, P, vmax, v, e = args
    q = vmax * y
    return (vmax * _measurement_kernel(kind, q, v, e))[..., None] * proj._kernel_sum(
        k, P - 0.5 * q**2
    )


def _convolved_at(k, kind, epsrel, proj, r, extra):
    """Per line-of-sight node: ``int_0^1 dy`` over the true speed ``q = vmax(r) y``
    of the measurement kernel times the local velocity density."""
    v, e = extra

    def one(ri):
        P = proj.psi(ri)
        vmax = _sqrt_positive(2.0 * P)
        val, st = _gk(
            partial(_inner_node_values, k, kind),
            0.0,
            1.0,
            (proj, P, vmax, v, e),
            epsrel,
        )
        return eqx.error_if(
            val,
            st != quad.QuadStatus.CONVERGED,
            "velocity convolution quadrature did not converge",
        )

    return jax.vmap(one)(r)


def _convolved_node(k, kind, proj, v, R, e, t, y):
    """The error-convolved double integrand at one node ``(t, y)``: line-of-sight
    map of :meth:`IsotropicProjection._z_integral` (with its factor 2) times the
    true-velocity map of :func:`_convolved_at`."""
    L = jnp.sqrt(proj.r_t**2 + R**2)
    if proj.infinite:
        t_edge = jnp.ones_like(L)
    else:
        z_edge = _sqrt_positive(proj.r_t**2 - R**2)
        t_edge = z_edge / (L + z_edge)
    u = t_edge * t
    z = L * u / (1.0 - u)
    jac = t_edge * L / (1.0 - u) ** 2
    r = jnp.sqrt(R**2 + z**2)
    P = proj.psi(r)
    vmax = _sqrt_positive(2.0 * P)
    q = vmax * y
    return (2.0 * jac * vmax * _measurement_kernel(kind, q, v, e))[
        ..., None
    ] * proj._kernel_sum(k, P - 0.5 * q**2)


def _stacked_inner_values(k, kind, y, args):
    prim, tan, t = args

    def node(yi):
        val, dval = jax.jvp(
            lambda p: _convolved_node(k, kind, *p, t, yi), (prim,), (tan,)
        )
        return jnp.concatenate([val, dval], axis=-1)

    return jax.vmap(node)(y)


def _stacked_outer_values(k, kind, epsrel, t, args):
    prim, tan = args

    def one(ti):
        val, st = _gk(
            partial(_stacked_inner_values, k, kind),
            0.0,
            1.0,
            (prim, tan, ti),
            epsrel,
            gradient="stop",
        )
        return eqx.error_if(
            val,
            st != quad.QuadStatus.CONVERGED,
            "velocity convolution quadrature did not converge",
        )

    return jax.vmap(one)(t)


def _stacked_convolved(k, kind, epsrel, prim, tan):
    """Value and tangent of the error-convolved density, both integrals adaptive
    on the two together; the absolute floor is that of ``_z_integral``."""
    proj, _, R, _ = prim
    L = jnp.sqrt(proj.r_t**2 + R**2)
    scale = L * jnp.max(proj._kernel_sum(k, proj.psi(R)))
    val, st = _gk(
        partial(_stacked_outer_values, k, kind, epsrel),
        0.0,
        1.0,
        (prim, tan),
        epsrel,
        2.0 * epsrel * scale,
        gradient="stop",
    )
    val = eqx.error_if(
        val,
        st != quad.QuadStatus.CONVERGED,
        "projection quadrature did not converge",
    )
    n = val.shape[-1] // 2
    return val[..., :n], val[..., n:]


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _forward_convolved(k, kind, epsrel, proj, v, R, e):
    """Error-convolved velocity density whose derivative is integrated alongside
    it (``derivative="forward"``); forward mode only."""
    prim = (proj, v, R, e)
    zero = jax.tree.map(_zero_tangent, prim)
    return _stacked_convolved(k, kind, epsrel, prim, zero)[0]


@_forward_convolved.defjvp
def _forward_convolved_jvp(k, kind, epsrel, primals, tangents):
    # The adaptive rule of the stacked integral depends on the tangent, so its
    # value half would vary with the tangent direction (and be batched under
    # jacfwd); the primal output is the tangent-free integral.
    primal_out = _forward_convolved(k, kind, epsrel, *primals)
    tangent_out = _stacked_convolved(k, kind, epsrel, tuple(primals), tuple(tangents))[
        1
    ]
    return primal_out, tangent_out


def _zero_tangent(leaf):
    leaf = jnp.asarray(leaf)
    if jnp.issubdtype(leaf.dtype, jnp.inexact):
        return jnp.zeros_like(leaf)
    return np.zeros(leaf.shape, dtype=jax.dtypes.float0)


def _normalized(proj: IsotropicProjection, N_j) -> IsotropicProjection:
    """Rescale each component's amplitude so that it holds ``N_j`` stars."""
    totals = proj.total_number()
    comps = tuple(
        Component(c.kernel, c.amplitude * N / t)
        for c, N, t in zip(proj.components, jnp.atleast_1d(N_j), totals)
    )
    return eqx.tree_at(lambda p: p.components, proj, comps)


def lowered_projection(profile, M, G, *, N=1.0) -> IsotropicProjection:
    """Projection of an isotropic King (``KingProfile``) or LIMEPY
    (``LIMEPYProfile`` with ``r_a = None``) model of total mass ``M`` holding ``N``
    stars. ``s^2 = G M / (9 r_c mu)`` (the self-consistent velocity scale of the
    Poisson normalization) and ``Psi(r) = s^2 W(r/r_c)``."""
    if getattr(profile, "is_aniso", False):
        raise ValueError("lowered_projection: isotropic models only (r_a = None)")
    g = jnp.asarray(getattr(profile, "g", 1.0), dtype=jnp.float64)
    sol = profile.solution
    r_c = jnp.asarray(profile.r_c, dtype=jnp.float64)
    s2 = G * M / (9.0 * r_c * sol.mu)
    proj = IsotropicProjection(
        psi=ScaledPoissonPotential(s2, r_c, sol),
        psi0=s2 * sol.W0,
        r_t=r_c * sol.xi_t,
        components=(Component(LoweredKernel(g, s2), jnp.ones(())),),
    )
    return _normalized(proj, N)


def plummer_projection(profile, M, G, *, N=1.0) -> IsotropicProjection:
    """Projection of the isotropic Plummer sphere (``PlummerProfile``) of mass
    ``M`` holding ``N`` stars: ``f = A epsilon^(7/2)`` in ``Psi = G M/sqrt(r^2 +
    a^2)`` (Plummer 1911; Binney & Tremaine 2008, Eq. 4.83)."""
    a = jnp.asarray(profile.a, dtype=jnp.float64)
    GM = G * M
    proj = IsotropicProjection(
        psi=PlummerPotential(GM, a),
        psi0=GM / a,
        r_t=a,
        components=(Component(PolytropeKernel(jnp.asarray(3.5)), jnp.ones(())),),
        infinite=True,
    )
    return _normalized(proj, N)


def multimass_projection(cluster, M, G, *, N=1.0) -> IsotropicProjection:
    """Projection of an isotropic Engine A multimass model
    (``MultiComponentCluster``) of total mass ``M``: component ``j`` rides ``Psi = s^2 W(r/r_c)`` with
    velocity scale ``s_j = s w_j``, ``s^2 = G M / (9 r_c mu_tot)``, and holds
    ``N N_frac_j`` stars."""
    if cluster.engine != "A" or cluster.is_aniso:
        raise ValueError("multimass_projection: isotropic Engine A models only")
    sol = cluster.solution
    r_c = jnp.asarray(cluster.r_c, dtype=jnp.float64)
    s2 = G * M / (9.0 * r_c * cluster.mu_tot)
    comps = tuple(
        Component(LoweredKernel(cluster.g, s2 * w**2), jnp.ones(()))
        for w in cluster.w_j
    )
    proj = IsotropicProjection(
        psi=ScaledPoissonPotential(s2, r_c, sol),
        psi0=s2 * cluster.W0,
        r_t=r_c * sol.xi_t,
        components=comps,
    )
    return _normalized(proj, N * cluster.N_frac_j)


def sky_projection(model, M, G, *, N=1.0) -> IsotropicProjection:
    """The projected (on-sky) distributions of an equilibrium model: the one entry
    point to this module.

    Args:
        model: ``KingProfile``, isotropic ``LIMEPYProfile`` (``r_a = None``; Woolley
            ``g = 0``, King ``g = 1``, Wilson ``g = 2``), ``PlummerProfile``, or an
            isotropic Engine A ``MultiComponentCluster``.
        M: total mass [Msun] (sets the velocity scale through the Poisson equation).
        G: gravitational constant in the caller's units.
        N: number of stars the model holds (all components together).

    Returns:
        :class:`IsotropicProjection`, with ``surface_density(R)``,
        ``los_density(v, R, error=)`` and ``pm_density(v_pm, R, error=)`` per
        component, each differentiable in the model parameters and ``M``.

    Anisotropic models (Osipkov-Merritt, Michie, anisotropic LIMEPY) raise
    ``NotImplementedError``: their projections are not built yet.
    """
    from progenax.cluster.multicomponent import MultiComponentCluster
    from progenax.profiles import KingProfile, LIMEPYProfile, PlummerProfile

    if isinstance(model, MultiComponentCluster):
        if model.engine != "A" or model.is_aniso:
            raise NotImplementedError(
                "sky_projection: anisotropic or Engine B multimass models are not "
                "supported yet"
            )
        return multimass_projection(model, M, G, N=N)
    if isinstance(model, PlummerProfile):
        return plummer_projection(model, M, G, N=N)
    if isinstance(model, (KingProfile, LIMEPYProfile)):
        if getattr(model, "is_aniso", False):
            raise NotImplementedError(
                "sky_projection: anisotropic LIMEPY (r_a set) is not supported yet"
            )
        return lowered_projection(model, M, G, N=N)
    raise NotImplementedError(
        f"sky_projection: no projection for {type(model).__name__} yet"
    )
