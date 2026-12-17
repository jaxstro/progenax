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
convolved exactly, as an inner integral over the true velocity inside the ``z``
integral, in the variable ``u = v + e sinh(tau)`` centred on the measured value
``v`` with the error as its scale, so the error peak is resolved for any ``e``.
For one line-of-sight velocity of lowered-isothermal components of integer ``g``
(Woolley, King, Wilson) the inner integral is not adaptive: the error Gaussian
times ``e^x`` is a Gaussian, integrated in closed form over the strongly bound
stars, and the rest (a Gaussian times a polynomial, and the weakly bound stars
near the escape speed, where the closed form would cancel) is a fixed
Gauss-Legendre rule with a proven error bound
(:func:`_lowered_los_convolution`).

Derivatives, forward and reverse mode: each ``z`` integral replays its accepted
rule (the exact derivative of the computed quadrature). The inner convolution
integral has its own rule: its value and its gradient in the few scalars it
depends on are integrated together, adaptively on every channel, so the
derivative's quadrature error is controlled like the value's.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache, partial, reduce
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero
from jax.flatten_util import ravel_pytree
from jax.scipy.special import gammaln, ndtr
from jaxstro import quad
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float
from scipy.special import factorial, gamma, gammainc, hyp1f1

from progenax.profiles.limepy import lowered_exponential

_EPSREL = 1e-10
# Room reserved for adaptive subintervals (a fixed array size). The integral and
# its replayed derivative evaluate only the accepted subintervals (jaxstro >=
# 472c422); under vmap a batch of points runs to its largest accepted count. The
# room sets the arrays' size, not the cost. Overflow is not silent:
# non-convergence raises. Sized from the sweep in
# tests/unit/kinematics/test_projection.py::test_region_capacity_has_a_factor_two_margin
# (King W0 = 3-11 and Plummer, radii to 0.999 r_t, speeds to past escape, errors
# 0.01-5 km/s), which must converge with half of each: the most used there,
# 2026-12-16, was 10 line-of-sight and 11 inner subintervals (inner integrals
# measured down to Psi = 1e-12 Psi0, at speeds to 2000 times the local escape
# speed).
_MAX_REGIONS = 24  # line-of-sight (z) and total-number integrals
_MAX_REGIONS_V = 24  # inner velocity-convolution integral


# =============================================================================
# Fractional energy kernels K_alpha(X) of isotropic distribution functions
# =============================================================================


class LoweredKernel(eqx.Module):
    """``K_alpha`` of ``f = E_gamma(g, epsilon/s^2)``: ``s^(2 alpha) E_gamma(g +
    alpha, X/s^2)`` (Gieles & Zocchi 2015, App. B). ``s2`` is the squared velocity
    scale; ``g`` the truncation parameter.

    ``g`` is the truncation parameter of every quantity the kernel gives, a
    differentiable array. ``order`` is the integer the model was built with
    where that was a concrete 0, 1 or 2 (Woolley, King, Wilson;
    ``progenax.profiles.limepy.integer_order``), else ``None``. It is a hint,
    not a second value of ``g``: it names the closed form of the
    error-convolved line-of-sight density that applies while ``g == order``,
    and that equality is checked on the value of ``g`` before the closed form
    is used (:func:`_where_g_is_the_order`). If ``g`` has been replaced by
    anything else the adaptive integral is used at that ``g``."""

    g: Float[Array, ""]
    s2: Float[Array, ""]
    order: int | None = eqx.field(static=True, default=None)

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


def _gk(f, lo, hi, args, epsrel, epsabs=0.0, gradient="replay", regions=None):
    regions = _MAX_REGIONS if regions is None else regions
    res = quad.integrate(
        f,
        quad.Interval(lo, hi),
        args=args,
        method=quad.GaussKronrod(21),
        epsabs=epsabs,
        epsrel=epsrel,
        max_evaluations=21 * 3 * regions,
        max_regions=regions,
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
        return _component_sum(self.components, k, X)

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
        val, st = _map_points(
            lambda Ri: self._projected(3, jnp.zeros((), R.dtype), Ri, epsrel),
            (R.reshape(-1),),
            R.reshape(-1),
        )
        return self._raise(val, st, "surface_density").reshape(R.shape + (-1,))

    def los_density(self, v, R, *, error=None, epsrel: float = _EPSREL):
        """``Sigma_j(R) L_j(v | R)`` per component: the projected number density of
        stars at ``R`` with line-of-sight velocity ``v`` (per unit ``v``), shape
        ``broadcast(v, R).shape + (n_comp,)``. By isotropy it is also the density of
        any one proper-motion component. ``error``: dispersion of a Gaussian
        measurement error (broadcastable), convolved exactly; ``None`` for the true
        velocities."""
        if error is None:
            return self._velocity_density(2, "los", v, R, None, epsrel, "los_density")
        return _where_g_is_the_order(
            self,
            lambda proj: proj._velocity_density(
                2, "los", v, R, error, epsrel, "los_density"
            ),
        )

    def pm_density(self, v_pm, R, *, error=None, epsrel: float = _EPSREL):
        """Projected density of the proper-motion vector at on-sky radius ``R``,
        per unit area of the velocity plane, as a function of its magnitude
        ``v_pm = |(v_x, v_y)|`` (isotropic: it depends on nothing else), shape
        ``broadcast(v_pm, R).shape + (n_comp,)``. ``error``: dispersion per axis
        of an isotropic Gaussian measurement error, convolved exactly."""
        return self._velocity_density(1, "pm", v_pm, R, error, epsrel, "pm_density")

    def _velocity_density(self, k, kind, v, R, error, epsrel, what):
        """With a measurement error the density is a double integral: over the
        line of sight and, inside it, over the true velocity
        (:func:`_convolved_at`: closed form for one line-of-sight velocity of
        lowered-isothermal components of integer ``g``, else the adaptive
        :func:`_convolution`). Forward and reverse mode: the line-of-sight
        integral replays its accepted rule; the closed form is differentiated
        directly, and the adaptive inner integral carries its own derivative
        (value and gradient integrated together, adaptively).
        Points are evaluated in batches of ``_POINT_BATCH`` to bound memory."""
        v, R = jnp.broadcast_arrays(
            jnp.asarray(v, dtype=jnp.float64), jnp.asarray(R, dtype=jnp.float64)
        )
        shape = v.shape
        if error is None:
            out, st = _map_points(
                lambda vi, Ri: self._projected(k, 0.5 * vi**2, Ri, epsrel),
                (v.ravel(), R.ravel()),
                R.ravel(),
            )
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

            out, st = _map_points(one, (v.ravel(), R.ravel(), e.ravel()), R.ravel())
        return self._raise(out, st, what).reshape(shape + (-1,))


# ----------------------------------------------------------------------------
# Quadrature integrands (pure functions of nodes and explicit arguments)
# ----------------------------------------------------------------------------


# Points per batch of every projected density. Under vmap all points hold their
# quadrature workspace (and, in reverse mode, their cotangents into the tabulated
# potential) at once. Measured 2026-12-16, compiled temporary memory for 500
# stars of a King model: error-convolved LOS density with 4 forward derivatives,
# 10.8 GB with vmap, 2.2 GB in batches of 100, 0.55 GB in batches of 25; its
# gradient, 0.33 GB in batches of 25; the gradient of Sigma(R), 6.4 GB with
# vmap. Values are identical; only memory and run time depend on it.
_POINT_BATCH = 25


def _map_points(f, points, radius):
    """``vmap`` of ``f`` over the leading axis of ``points``, evaluated in
    batches of ``_POINT_BATCH`` points (``lax.map``) to bound the workspace.
    Each batch is checkpointed: reverse mode recomputes a batch's intermediates
    in the backward pass instead of storing those of every batch (measured
    2026-12-16, 500-star likelihood gradient: 11 GB stored).

    The points are batched in order of projected radius ``radius`` and the
    results returned in the input order. A batch runs as long as its slowest
    point (its line-of-sight integral's adaptive loop and replay take as many
    iterations as the batch's largest number of accepted regions), and that
    number follows the radius, so neighbours in radius share a batch. Each
    point's value is computed independently of the others in its batch: which
    batch a point falls in changes no bit. Its position within the batch can
    change the last bit, since the compiled batch is vectorised across points
    (measured 2026-12-17, King W0 = 11, 500 stars: 1 star in 500 differed by
    1.6e-16 relative when the points within each batch were reversed)."""
    order = jnp.argsort(radius)
    inverse = jnp.zeros_like(order).at[order].set(jnp.arange(order.size))
    sorted_out = jax.lax.map(
        jax.checkpoint(lambda a: f(*a)),
        tuple(p[order] for p in points),
        batch_size=_POINT_BATCH,
    )
    return jax.tree.map(lambda x: x[inverse], sorted_out)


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


def _convolution_node(k, kind, x, y):
    """Integrand of :func:`_convolution` at ``y`` in ``[0, 1]``; ``x = (components,
    Psi, v, e)``.

    The true velocity is ``u = v + e sinh(tau)``, ``tau`` linear in ``y`` between
    the values at the ends of its range: ``[-vmax, vmax]`` for one line-of-sight
    component (the local density is even in ``u``), ``[0, vmax]`` for the
    proper-motion speed, ``vmax = sqrt(2 Psi)``. Centred on the measured value
    with the error as its scale, the variable resolves the error peak for any
    ``e``: in ``tau`` the Gaussian has one fixed shape, ``exp(-sinh^2/2)``. (In
    ``q = vmax y`` a peak much narrower than ``vmax`` fell between the first
    rule's nodes and the integral returned zero as converged: 12 of 36 cases at
    ``e = 0.01`` km/s, 2026-12-16.) LOS kernel: ``N(v - u; e)``. PM kernel: the
    2-D Gaussian about a true vector of magnitude ``u``, averaged over its
    direction, times the ring measure, ``u/e^2 exp(-(v - u)^2/2e^2) I0e(v u/e^2)``.
    """
    comps, P, v, e = x
    vmax = _sqrt_positive(2.0 * P)
    lo = -vmax if kind == "los" else jnp.zeros_like(vmax)
    t0, t1 = jnp.arcsinh((lo - v) / e), jnp.arcsinh((vmax - v) / e)
    tau = t0 + (t1 - t0) * y
    s = jnp.sinh(tau)
    u = v + e * s
    w = (t1 - t0) * jnp.cosh(tau) * jnp.exp(-0.5 * s**2)  # du N(v - u; e) sqrt(2 pi)
    if kind == "los":
        w = w / jnp.sqrt(2.0 * jnp.pi)
    else:
        w = w * (u / e) * jax.scipy.special.i0e(v * u / e**2)
    return w[..., None] * _component_sum(comps, k, P - 0.5 * u**2)


def _component_sum(comps, k, X):
    """``sum_j A_j (2 pi)^(k/2) K_j,k/2(X)`` per component (last axis)."""
    return jnp.stack(
        [
            c.amplitude * (2.0 * jnp.pi) ** (0.5 * k) * c.kernel(0.5 * k, X)
            for c in comps
        ],
        axis=-1,
    )


def _converged(val, st):
    return eqx.error_if(
        val,
        st != quad.QuadStatus.CONVERGED,
        "velocity convolution quadrature did not converge",
    )


def _inner_epsabs(k, epsrel, comps, P):
    """Absolute tolerance of :func:`_convolution` (see its docstring)."""
    return epsrel * jax.lax.stop_gradient(jnp.max(_component_sum(comps, k, P)))


@partial(jax.custom_jvp, nondiff_argnums=(0, 1, 2))
def _convolution(k, kind, epsrel, comps, P, v, e):
    """``int_0^1 dy`` of :func:`_convolution_node`: the measurement kernel
    integrated against the local velocity density at potential ``Psi = P``,
    per component.

    Its derivative is its own rule, not a replay. The integral depends on a few
    scalars only (``Psi``, the components' kernel parameters and amplitudes,
    ``v``, ``e``), so the value and its whole gradient in them are integrated
    together, adaptively on all channels: the derivative's quadrature error is
    controlled to the same tolerance. The tangent is then the gradient applied
    to the input tangents, linear in them, so reverse mode is its transpose.
    (Replaying the inner rule instead re-solved every inner integral inside the
    line-of-sight replay: 340 times the value under a forward derivative.)

    Accuracy: relative ``epsrel``, or absolute ``epsrel`` times the local
    unconvolved peak ``sum_j A_j (2 pi)^(k/2) K_j,k/2(Psi)``, whichever is
    looser. The absolute part is the line-of-sight integral's own scale at this
    node (that integral's absolute tolerance uses the same peak at ``Psi(R) >=
    Psi``), so it matters only where the convolved density is negligible there:
    a star observed far beyond the local escape speed, where the integral is a
    Gaussian tail (e.g. ``exp(-648)``) that a relative tolerance alone would
    still refine (31 subintervals, King W0 = 11 near r_t, 2026-12-16)."""
    val, st = _gk(
        lambda y, x: jax.vmap(lambda yi: _convolution_node(k, kind, x, yi))(y),
        0.0,
        1.0,
        (comps, P, v, e),
        epsrel,
        _inner_epsabs(k, epsrel, comps, P),
        gradient="stop",
        regions=_MAX_REGIONS_V,
    )
    return _converged(val, st)


@_convolution.defjvp
def _convolution_jvp(k, kind, epsrel, primals, tangents):
    x = tuple(primals)
    flat, unravel = ravel_pytree(x)

    def channels(y, flat):
        def one(yi):
            f = lambda fl: _convolution_node(k, kind, unravel(fl), yi)  # noqa: E731
            return jnp.concatenate([f(flat), jax.jacfwd(f)(flat).ravel()])

        return jax.vmap(one)(y)

    out, st = _gk(
        channels,
        0.0,
        1.0,
        flat,
        epsrel,
        _inner_epsabs(k, epsrel, x[0], x[1]),
        gradient="stop",
        regions=_MAX_REGIONS_V,
    )
    out = _converged(out, st)
    n = out.shape[0] // (1 + flat.size)
    val, grad = out[:n], out[n:].reshape(n, flat.size)
    t_flat, _ = ravel_pytree(
        jax.tree.map(
            lambda t, p: jnp.zeros_like(p) if t.dtype == jax.dtypes.float0 else t,
            tuple(tangents),
            x,
        )
    )
    return val, grad @ t_flat


def _convolved_at(k, kind, epsrel, proj, r, extra):
    """Per line-of-sight node: the measurement kernel integrated against the
    local velocity density at ``Psi(r)``. One line-of-sight velocity of
    lowered-isothermal components of integer ``g``: the closed form
    (:func:`_lowered_los_component`). Otherwise (non-integer ``g``, or one not
    known when the model was built; Plummer; proper motions): the adaptive
    integral (:func:`_convolution`)."""
    v, e = extra
    comps = proj.components
    if kind == "los" and all(
        isinstance(c.kernel, LoweredKernel) and c.kernel.order is not None
        for c in comps
    ):
        P = proj.psi(r)
        return jnp.stack(
            [
                _lowered_los_component(epsrel, c.kernel, c.amplitude, P, v, e)
                for c in comps
            ],
            axis=-1,
        )
    return jax.vmap(lambda P: _convolution(k, kind, epsrel, comps, P, v, e))(
        proj.psi(r)
    )


# ----------------------------------------------------------------------------
# Closed form of the error-convolved line-of-sight density, integer g
# ----------------------------------------------------------------------------

# Cut of the windows of the two parts of the closed form that are integrated: a
# window keeps the part where the error Gaussian exceeds exp(-_CF_CUT) of its
# largest value on the window, at most 2 sqrt(2 _CF_CUT) = 20 error dispersions.
# The discarded part is below 2^p p! E_p(p)/p^p (_CF_CUT + p)^p/p!
# exp(-_CF_CUT) = 3e-20, 2e-18, 1e-16 of the kept part for p = g + 1 = 1, 2, 3
# (below 2^-53 for these three; :func:`_lowered_los_parts`).
_CF_CUT = 50.0


def _gauss_legendre_count(p: int) -> int:
    """Smallest number of Gauss-Legendre nodes ``m`` for which the rule's
    relative error on every cut window is proven below ``2^-53`` (``p = g + 1``).

    For a positive integrand analytic inside the Bernstein ellipse of parameter
    ``rho`` of its window and bounded there by ``M``, the ``m``-point rule on a
    window of half-length ``h`` errs by at most ``h 64 M/(15 (1 - rho^-2)
    rho^(2m))`` (Trefethen 2008, SIAM Review 50, 67, Theorem 4.5, eq. 4.14).
    With ``b = (rho - 1/rho)/2`` and ``Lambda = _CF_CUT``, for all windows the
    cut can produce, ``h M`` over the integral is at most ``K max(R_s, R_o)``:

    * ``K = rho^(2p) M_p(rho^2 p)``: a polynomial of degree ``n`` grows by at
      most ``rho^n`` from the window to the ellipse, and ``E_p = x^p/p! M_p(x)``
      with ``x <= p`` on a shell a polynomial of degree 2 in the speed;
    * ``R_s = (L/2) L^p exp(L^2 b^2/8) / int_0^(L/4) z^p exp(-z^2/2) dz`` at
      ``L = 2 sqrt(2 Lambda)`` (a window containing the measured velocity);
    * ``R_o = 2^p (Lambda/2)^(p+1)/gamma(p + 1, Lambda/2) exp(Lambda b^2/4)``
      (a window to one side of it).

    The bound holds for every ``rho > 1``; the smallest over a grid of ``rho``
    is used (any grid gives a valid bound). The polynomial part ``B`` obeys the
    same bound with ``p - 1`` for ``p`` and no ``M_p``, which is smaller.
    Result: 55, 60, 64 nodes for ``p = 1, 2, 3``. Derivation: the methods
    paper's ``data/b11/closed_form_convolution.md``, section 4.3."""
    rho = np.linspace(1.3, 3.5, 441)
    b2 = ((rho - 1.0 / rho) / 2.0) ** 2
    L = 2.0 * np.sqrt(2.0 * _CF_CUT)
    # int_0^a z^p exp(-z^2/2) dz = 2^((p-1)/2) Gamma((p+1)/2) P((p+1)/2, a^2/2)
    q = (p + 1.0) / 2.0
    half_moment = 2.0 ** (q - 1.0) * gamma(q) * gammainc(q, (L / 4.0) ** 2 / 2.0)
    log_straddle = np.log(L / 2.0 * L**p / half_moment) + L**2 * b2 / 8.0
    log_one_sided = (
        np.log(2.0**p * (_CF_CUT / 2.0) ** (p + 1))
        - np.log(gamma(p + 1.0) * gammainc(p + 1.0, _CF_CUT / 2.0))
        + _CF_CUT * b2 / 4.0
    )
    log_bound = (
        np.log(64.0 / 15.0 / (1.0 - rho**-2.0))
        + 2.0 * p * np.log(rho)
        + np.log(hyp1f1(1.0, p + 1.0, rho**2 * p))
        + np.maximum(log_straddle, log_one_sided)
    )
    m = np.arange(2, 400)
    best = np.min(log_bound - 2.0 * m[:, None] * np.log(rho), axis=1)
    return int(m[np.argmax(best <= -53.0 * np.log(2.0))])


def _gauss_legendre(m: int):
    """The ``m``-point Gauss-Legendre rule on [0, 1], correctly rounded: nodes
    ``t``, ``1 - t`` and weights.

    ``numpy.polynomial.legendre.leggauss`` gives the nodes to a rounding but the
    weights to about 1e-12 only (measured against 50 digits: 2.3e-12 at 60
    nodes, 9e-13 at 56; SciPy's ``roots_legendre`` 3e-12), which was a
    systematic 2e-15 to 5e-15 in every integral of the closed form. Here the
    nodes are one Newton step from NumPy's, in exact rational arithmetic (the
    step squares the error of the starting value, 1e-16, and is kept to 40
    digits), and the weights are ``2 (1 - x^2)/(m P_{m-1}(x))^2`` there, also
    rational; both are then rounded once. ``1 - t`` is rounded from the
    rational too, so a node's distance from either end is exact to a
    rounding. Checked against 50-digit values at 55, 60 and 64 nodes: every
    node and weight equal."""
    start, _ = np.polynomial.legendre.leggauss(m)

    def legendre_pair(x):  # (P_{m-1}(x), P_m(x)), three-term recurrence
        return reduce(
            lambda s, n: (s[1], ((2 * n + 1) * x * s[1] - n * s[0]) / (n + 1)),
            range(1, m),
            (x**0, x),
        )

    x = np.array([Fraction(float(a)) for a in start], dtype=object)
    lower, top = legendre_pair(x)
    x = x - top * (1 - x * x) / (m * (lower - x * top))
    x = np.array([a.limit_denominator(10**40) for a in x], dtype=object)
    lower, _ = legendre_pair(x)
    weight = (1 - x * x) / (m * lower) ** 2  # half of the weight on [-1, 1]
    return tuple(
        np.array([float(a) for a in q]) for q in ((1 + x) / 2, (1 - x) / 2, weight)
    )


@lru_cache(maxsize=None)
def _lowered_rule(p: int):
    """What the closed form evaluates for ``E_p(x) = e^x - sum_{k<p} x^k/k!``
    (``p = g + 1``), each count from its bound:

    * the energy ``x1 = p`` that separates the two forms of ``E_p``;
    * coefficients (highest power first) of the series ``M_p(x) = sum_n x^n
      p!/(p + n)!`` of ``E_p = x^p/p! M_p`` (positive terms) for ``0 <= x <=
      x1``, cut after the first ``N`` terms where the rest, at most ``x1^N
      p!/(p + N)! / (1 - x1/(p + N + 1))``, is below ``2^-55`` of ``M_p >= 1``:
      ``N = 18, 22, 25`` for ``p = 1, 2, 3``;
    * coefficients of ``e_p(x) = sum_{k<p} x^k/k!`` (exact);
    * the Gauss-Legendre rule on [0, 1] (:func:`_gauss_legendre`) with the
      node count of :func:`_gauss_legendre_count`."""
    x1 = float(p)
    n = np.arange(1, 200)
    rest = x1**n * factorial(p) / factorial(p + n) / (1.0 - x1 / (p + n + 1.0))
    terms = int(n[np.argmax(rest <= 2.0**-55)])
    series = factorial(p) / factorial(p + np.arange(terms))
    low = 1.0 / factorial(np.arange(p))
    rule = _gauss_legendre(_gauss_legendre_count(p))
    return x1, series[::-1].copy(), low[::-1].copy(), rule


def _normal_between(a, b):
    """``Phi(b) - Phi(a)`` for ``a <= b``, from the tail that does not cancel
    when both lie on one side of zero."""
    return jnp.where(a > 0.0, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


def _cut_window(za, zb, full, t, one_minus_t):
    """Nodes of ``int_za^zb phi(z) f dz`` (``z`` in error dispersions about the
    measured velocity; ``full = zb - za >= 0`` given separately, as a length,
    because the difference of two large ``z`` would lose it), on the part of the
    window where ``phi`` exceeds ``exp(-_CF_CUT)`` of its largest value there:
    within ``T = 2 Lambda/(sqrt(d^2 + 2 Lambda) + d)`` of the point nearest
    zero, ``d`` its distance from zero. ``t``, ``one_minus_t``: the rule's nodes
    on [0, 1]. Returns

    * the Gaussian at the nodes as two factors, ``phi(z_i) = lead * rel_i``:
      ``lead = phi(nearest)``, its largest value on the window, and ``rel_i =
      exp(-delta_i (2 nearest + delta_i)/2) <= 1`` with ``delta_i = z_i -
      nearest`` built from the node's position in the window, not as a
      difference of two ``z``. The sum over nodes is then of numbers of order
      one, and ``lead`` multiplies it once: far beyond the escape speed, where
      ``phi(z_i)`` itself would be a subnormal number with few digits, the
      result keeps its accuracy down to the smallest normal number;
    * the nodes' distances from the window's lower and upper ends (sums of
      non-negative numbers: a function that vanishes at an end is evaluated
      there without cancellation);
    * the kept length.

    The cut itself carries no derivative."""
    d = jnp.maximum(jnp.maximum(za, -zb), 0.0)
    reach = jax.lax.stop_gradient(2.0 * _CF_CUT / (jnp.sqrt(d**2 + 2.0 * _CF_CUT) + d))
    below = jnp.where(za > 0.0, 0.0, jnp.where(zb < 0.0, full, -za))
    above = jnp.where(za > 0.0, full, jnp.where(zb < 0.0, 0.0, zb))
    nearest = jnp.where(za > 0.0, za, jnp.where(zb < 0.0, zb, 0.0))
    kept_below, kept_above = jnp.minimum(below, reach), jnp.minimum(above, reach)
    length = kept_below + kept_above
    delta = kept_above * t - kept_below * one_minus_t
    lead = jnp.exp(-0.5 * nearest**2) / jnp.sqrt(2.0 * jnp.pi)
    rel = jnp.exp(-0.5 * delta * (2.0 * nearest + delta))
    from_lower = (below - kept_below) + length * t
    from_upper = (above - kept_above) + length * one_minus_t
    return lead, rel, from_lower, from_upper, length


def _escape_margins(P, v, w):
    """``(w - v, w + v)`` for ``w = sqrt(2 Psi)``: the distances of the measured
    velocity from the two escape speeds, each to a relative rounding of itself.

    ``w - |v|`` taken as a difference of the two rounded numbers is wrong by
    ``eps w`` (the rounding of the square root), which is ``eps w/e`` error
    dispersions: for a star measured at the escape speed with an error far
    smaller than it, 1e-13 in the density (measured, King, 0.01 km/s). It is
    ``(2 Psi - v^2)/(w + |v|)`` instead, with ``v^2`` as an exact sum of two
    numbers (Dekker's product: ``v^2 = h + low`` exactly, from the halves of
    ``v``), so that ``2 Psi - v^2`` is rounded once, relative to itself."""
    v_abs = jnp.where(v >= 0.0, v, -v)
    h = v_abs * v_abs
    split = jax.lax.stop_gradient(134217729.0 * v_abs)  # 2^27 + 1 (Veltkamp)
    hi = split - (split - jax.lax.stop_gradient(v_abs))
    lo = jax.lax.stop_gradient(v_abs) - hi
    low = ((hi * hi - jax.lax.stop_gradient(h)) + 2.0 * hi * lo) + lo * lo
    far = w + v_abs
    near = ((2.0 * jnp.where(P > 0.0, P, 0.0) - h) - low) / jnp.where(
        far > 0.0, far, 1.0
    )
    return jnp.where(v >= 0.0, near, far), jnp.where(v >= 0.0, far, near)


def _lowered_los_parts(order, s2, P, v, e):
    r"""The four positive parts ``(T, B, S_+, S_-)`` of

    .. math::
        \int_{-w}^{w} N(u; v, e)\, E_p(x(u))\,\mathrm{d}u = T - B + S_+ + S_-,
        \quad w = \sqrt{2\Psi},\; x = \frac{w^2 - u^2}{2 s^2},\;
        E_p(x) = e^x - \sum_{k<p} \frac{x^k}{k!},\; p = g + 1,

    for one lowered-isothermal component of integer ``g = order`` at relative
    potential ``P`` (:func:`_lowered_los_convolution`).

    The direct closed form (a Gaussian times ``e^x`` is a Gaussian; a Gaussian
    times a polynomial has normal-integral moments) subtracts terms of order one
    that cancel to ``x^p/p!`` wherever ``x`` is small where the stars are: in a
    model's outskirts, at a measured velocity near or beyond the escape speed.
    So the speed range is divided at the true speed ``u1`` where ``x = x1 = p``
    (``u1 = 0`` if ``x < x1`` everywhere), and each part is evaluated in a form
    whose terms do not cancel:

    * inner part ``|u| <= u1``, ``x >= x1``: ``T - B``. ``T = int N e^x du`` in
      closed form, ``s/S exp(Psi/s^2 - v^2/2S^2) [Phi(b) - Phi(a)]`` with ``S^2 =
      s^2 + e^2`` and ``a, b = z s/S -/+ u1 e/(s S)`` at the two ends ``z = (-/+u1
      - v)/e``. ``B = int N e_p(x) du``, a Gaussian times a positive polynomial,
      by the Gauss-Legendre rule on its cut window. Since ``e_p(x) e^-x`` falls
      with ``x``, ``B <= (1 - P(p, x1)) T``: the difference keeps at least
      ``P(p, p) > 0.57`` of ``T``.
    * the two shells ``u1 <= |u| <= w``, ``x <= x1`` (``S_+`` at ``u > 0``):
      the same rule on ``N E_p``, with ``E_p = x^p/p! M_p(x)`` from its positive
      series and ``x = d (2 w - d)/2 s^2`` from the distance ``d`` below the
      escape speed.

    Every term is positive and evaluated without cancellation, so the relative
    error is that of the rule and the cut (:func:`_gauss_legendre_count`,
    :data:`_CF_CUT`, both below ``2^-53``) plus rounding: ``eps`` times the
    size of the exponents, ``x_max = Psi/s^2`` and half the squared distance of
    ``v`` from the window in error dispersions.

    Verified regime far beyond the escape speed (against the direct closed
    form in 800-digit arithmetic and an independent 50-digit quadrature; ``g =
    0, 1, 2``, ``Psi/s^2`` from 1e-6 to 30, ``e/s`` from 1e-3 to 30, ``v`` 10
    to 37 error dispersions beyond ``w``): the value and its forward-mode
    derivatives are within 3.2e-13 (relative) wherever the result exceeds
    2.2e-296, and the reverse-mode derivatives wherever it exceeds 2.2e-292;
    the error grows with the distance as ``eps`` times half its square (2e-14
    at 10 dispersions, 2.6e-13 at 35). Between those sizes and the smallest
    normal number 2.2e-308 factors of the result are subnormal and digits are
    lost progressively (to 1e-10 at 1e-300, none left at 1e-307); below it
    the result is exactly 0, never ``nan``.

    Derivatives: the division is exact for any ``u1``, so ``u1`` is held fixed
    (no derivative through it, nor through the cut); ``Psi <= 0`` gives 0 with
    zero derivative. ``Psi/s^2 > 709`` overflows, as ``E_gamma`` itself does.
    """
    p = order + 1
    x1, series, low, (t, one_minus_t, weight) = _lowered_rule(p)
    w = _sqrt_positive(2.0 * P)
    u1 = jax.lax.stop_gradient(_sqrt_positive(2.0 * (P - x1 * s2)))
    edge = w - u1  # width of each shell
    S2 = s2 + e**2
    s_over_S = jnp.sqrt(s2 / S2)
    # Ends in error dispersions about the measured velocity: of the inner part
    # (za, zb) and of the shells (the escape speed on either side). Each is the
    # difference of two speeds, exact where it is small (v near that end), and a
    # window's nodes are placed from its end nearest v (:func:`_cut_window`).
    # T, B and the shells integrate one function in different forms, so they
    # must divide at the same true speed, to a rounding of u1 (a mismatch du
    # costs N e^x1 du): B and the shells share the numbers za, zb, and T's
    # arguments (-/+u1 - mu)/tau follow from them as sums whose terms do not
    # cancel when v is near u1: (u1 - mu)/tau = zb s/S + u1 e/(s S).
    za, zb = (-u1 - v) / e, (u1 - v) / e
    below_upper_escape, above_lower_escape = _escape_margins(P, v, w)
    shift = u1 * e / jnp.sqrt(s2 * S2)
    T = jnp.where(
        u1 > 0.0,
        s_over_S
        * jnp.exp(P / s2 - v**2 / (2.0 * S2))
        * _normal_between(za * s_over_S - shift, zb * s_over_S + shift),
        0.0,  # no inner part (the two arguments may differ by a rounding)
    )

    lead, rel, from_lower, from_upper, length = _cut_window(
        za, zb, 2.0 * u1 / e, t, one_minus_t
    )
    x = (edge + e * from_upper) * (edge + e * from_lower) / (2.0 * s2)
    B = lead * (length * jnp.sum(weight * rel * jnp.polyval(low, x, unroll=p)))

    def shell(z_inner, z_outer):
        # from |u| = u1 (z_inner) up to the escape speed (z_outer), about the
        # measured velocity mirrored onto the shell's side
        lead, rel, _, below_escape, length = _cut_window(
            z_inner, z_outer, edge / e, t, one_minus_t
        )
        d = e * below_escape
        x = d * (2.0 * w - d) / (2.0 * s2)
        E = x**p / float(factorial(p)) * jnp.polyval(series, x, unroll=series.size)
        return lead * (length * jnp.sum(weight * rel * E))

    return (
        T,
        B,
        shell(zb, below_upper_escape / e),
        shell(-za, above_lower_escape / e),
    )


def _lowered_los_convolution(order, amplitude, s2, P, v, e):
    r"""Error-convolved line-of-sight velocity density of one lowered-isothermal
    component of integer ``g = order`` at relative potential ``P``:

    .. math::
        C = A\,2\pi s^2 \int_{-w}^{w} N(u; v, e)\, E_p(x(u))\,\mathrm{d}u

    (``2 pi K_1 = 2 pi s^2 E_gamma(g + 1, x)``, Gieles & Zocchi 2015 App. B),
    from its four positive parts (:func:`_lowered_los_parts`). The same quantity
    as :func:`_convolution` (``k = 2``, ``"los"``), with exact derivatives by
    automatic differentiation in everything but ``g``, which it does not take
    (:func:`_lowered_los_component`)."""
    T, B, S_upper, S_lower = _lowered_los_parts(order, s2, P, v, e)
    return amplitude * 2.0 * jnp.pi * s2 * ((T - B) + (S_upper + S_lower))


def _lowered_los_component(epsrel, kernel, amplitude, P, v, e):
    """Error-convolved line-of-sight density of one lowered-isothermal
    component at the potentials ``P`` (one axis), for a kernel that carries a
    static integer ``order`` equal to its ``g``.

    The caller guarantees ``kernel.g == kernel.order``
    (:func:`_where_g_is_the_order`, the gate every public route passes).

    Where ``g == order``: the closed form exists at integer ``g`` only and
    cannot give ``d/dg``. So the value and every other derivative come from
    :func:`_lowered_los_convolution`, and the derivative in ``g`` from the
    adaptive integral (:func:`_convolution`), which is evaluated only when
    ``g`` carries a tangent. Otherwise the tangent is a symbolic zero and
    nothing is computed for it. (That needs a line-of-sight quadrature whose
    derivative keeps the tangent of an undifferentiated argument symbolic:
    jaxstro's replay rule with ``symbolic_zeros``. With an older jaxstro the
    result is the same and the adaptive integral runs on every derivative.)"""
    order = kernel.order

    def closed(amplitude, s2, P, v, e):
        return jax.vmap(
            partial(_lowered_los_convolution, order),
            in_axes=(None, None, 0, None, None),
        )(amplitude, s2, P, v, e)

    def adaptive(g, amplitude, s2, P, v, e):
        comps = (Component(LoweredKernel(g, s2), amplitude),)
        return jax.vmap(lambda Pi: _convolution(2, "los", epsrel, comps, Pi, v, e))(P)[
            :, 0
        ]

    @jax.custom_jvp
    def value(g, amplitude, s2, P, v, e):
        return closed(amplitude, s2, P, v, e)

    def value_jvp(primals, tangents):
        g, *rest = primals
        g_dot, *rest_dot = tangents
        perturbed = tuple(
            i for i, d in enumerate(rest_dot) if not isinstance(d, SymbolicZero)
        )

        def closed_of(*live):
            return closed(
                *(
                    live[perturbed.index(i)] if i in perturbed else x
                    for i, x in enumerate(rest)
                )
            )

        out, out_dot = (
            jax.jvp(
                closed_of,
                tuple(rest[i] for i in perturbed),
                tuple(rest_dot[i] for i in perturbed),
            )
            if perturbed
            else (closed(*rest), jnp.zeros_like(P))
        )
        if not isinstance(g_dot, SymbolicZero):
            out_dot = (
                out_dot + jax.jvp(lambda gg: adaptive(gg, *rest), (g,), (g_dot,))[1]
            )
        return out, out_dot

    value.defjvp(value_jvp, symbolic_zeros=True)
    return value(kernel.g, amplitude, kernel.s2, P, v, e)


def _where_g_is_the_order(proj, evaluate):
    """``evaluate(proj)`` with every lowered kernel's static ``order`` checked
    against the value of its ``g``: the gate in front of the closed form.

    ``g`` is the only value of the truncation parameter a result may depend
    on; ``order`` only names the closed form that applies while ``g ==
    order``. A ``g`` leaf replaced after the model was built
    (``equinox.tree_at``, an optimiser's partition/combine) no longer equals
    it. Then ``evaluate`` is given the same projection with the orders removed,
    so that every kernel takes the adaptive integral at the ``g`` it holds.

    The check is made here, on the whole evaluation, not inside the
    line-of-sight quadrature: there a run-time branch does not survive
    batching over points (jaxstro guards its integrand evaluations with a
    conditional whose predicate is per point; under ``vmap`` JAX turns it into
    a selection and batches everything inside, so a nested branch on ``g``
    would evaluate both sides for every point; measured by tracing). Here
    ``g`` is not batched:

    * a concrete ``g`` (a model built from Python numbers, also inside
      ``jit``) is compared in Python: one path is traced, nothing is added;
    * a traced ``g`` (the model is an argument of a compiled function, or
      ``g`` is being differentiated) is compared at run time (``lax.cond``):
      both paths are compiled, one is executed. Under ``vmap`` over models
      both are evaluated and one selected.
    """
    kernels = [
        c.kernel
        for c in proj.components
        if isinstance(c.kernel, LoweredKernel) and c.kernel.order is not None
    ]
    if not kernels:
        return evaluate(proj)
    plain = eqx.tree_at(
        lambda q: [c.kernel for c in q.components],
        proj,
        [
            LoweredKernel(c.kernel.g, c.kernel.s2)
            if isinstance(c.kernel, LoweredKernel)
            else c.kernel
            for c in proj.components
        ],
    )
    if not any(isinstance(k.g, jax.core.Tracer) for k in kernels):
        matches = all(float(k.g) == k.order for k in kernels)
        return evaluate(proj if matches else plain)
    matches = jnp.all(jnp.stack([k.g == k.order for k in kernels]))
    return jax.lax.cond(
        matches,
        lambda both: evaluate(both[0]),
        lambda both: evaluate(both[1]),
        (proj, plain),
    )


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
    # A King profile has no g: it is 1. A LIMEPY profile carries the integer
    # value of the g it was built from as a static field.
    order = profile.order if hasattr(profile, "g") else 1
    g = jnp.asarray(getattr(profile, "g", 1.0), dtype=jnp.float64)
    sol = profile.solution
    r_c = jnp.asarray(profile.r_c, dtype=jnp.float64)
    s2 = G * M / (9.0 * r_c * sol.mu)
    proj = IsotropicProjection(
        psi=ScaledPoissonPotential(s2, r_c, sol),
        psi0=s2 * sol.W0,
        r_t=r_c * sol.xi_t,
        components=(Component(LoweredKernel(g, s2, order), jnp.ones(())),),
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
    order = cluster.order
    comps = tuple(
        Component(LoweredKernel(cluster.g, s2 * w**2, order), jnp.ones(()))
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
