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

Derivatives, forward and reverse mode: each ``z`` integral replays its accepted
rule (the exact derivative of the computed quadrature). The inner convolution
integral has its own rule: its value and its gradient in the few scalars it
depends on are integrated together, adaptively on every channel, so the
derivative's quadrature error is controlled like the value's.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.special import gammaln
from jaxstro import quad
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float

from progenax.profiles.limepy import lowered_exponential

_EPSREL = 1e-10
# Room reserved for adaptive subintervals (a fixed array size). A replayed
# derivative evaluates every reserved slot, and each line-of-sight slot holds a
# whole inner integral, so the room sets the derivative's cost. Overflow is not
# silent: non-convergence raises. Sized from the sweep in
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
        )
        return self._raise(val, st, "surface_density").reshape(R.shape + (-1,))

    def los_density(self, v, R, *, error=None, epsrel: float = _EPSREL):
        """``Sigma_j(R) L_j(v | R)`` per component: the projected number density of
        stars at ``R`` with line-of-sight velocity ``v`` (per unit ``v``), shape
        ``broadcast(v, R).shape + (n_comp,)``. By isotropy it is also the density of
        any one proper-motion component. ``error``: dispersion of a Gaussian
        measurement error (broadcastable), convolved exactly; ``None`` for the true
        velocities."""
        return self._velocity_density(2, "los", v, R, error, epsrel, "los_density")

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
        (:func:`_convolution`). Forward and reverse mode: the line-of-sight
        integral replays its accepted rule, and the inner integral carries its
        own derivative (value and gradient integrated together, adaptively).
        Points are evaluated in batches of ``_POINT_BATCH`` to bound memory."""
        v, R = jnp.broadcast_arrays(
            jnp.asarray(v, dtype=jnp.float64), jnp.asarray(R, dtype=jnp.float64)
        )
        shape = v.shape
        if error is None:
            out, st = _map_points(
                lambda vi, Ri: self._projected(k, 0.5 * vi**2, Ri, epsrel),
                (v.ravel(), R.ravel()),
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

            out, st = _map_points(one, (v.ravel(), R.ravel(), e.ravel()))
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


def _map_points(f, points):
    """``vmap`` of ``f`` over the leading axis of ``points``, evaluated in
    batches of ``_POINT_BATCH`` points (``lax.map``) to bound the workspace.
    Each batch is checkpointed: reverse mode recomputes a batch's intermediates
    in the backward pass instead of storing those of every batch (measured
    2026-12-16, 500-star likelihood gradient: 11 GB stored)."""
    return jax.lax.map(jax.checkpoint(lambda a: f(*a)), points, batch_size=_POINT_BATCH)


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
    """Per line-of-sight node: :func:`_convolution` at ``Psi(r)``."""
    v, e = extra
    return jax.vmap(lambda P: _convolution(k, kind, epsrel, proj.components, P, v, e))(
        proj.psi(r)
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
