"""Regular centre limits and the continuous solution of the King-radius spherical Poisson equation."""

import functools

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float


def regular_center_state(W0, xi_start, central_source=1.0):
    """Return W and W' through order xi^2 and xi for a regular central source.

    For W'' + 2 W'/xi = -9 f, spherical regularity gives W''(0)=-3 f(0).
    The omitted terms are O(xi^4) in W and O(xi^3) in W'. This requires a
    smooth spherical source and a start small compared with its variation scale.
    """
    return jnp.stack(
        (W0 - 1.5 * central_source * xi_start**2, -3.0 * central_source * xi_start)
    )


def poisson_second_derivative(xi, dW_dxi, source):
    """Evaluate W'' with the regular -3 f(0) limit at exactly zero radius.

    Use the ordinary equation at every positive radius. The safe denominator
    also keeps the inactive branch finite under JVP, VJP, JIT, and vmap.
    At xi=0 the state is assumed regular; this is not an extension to arbitrary
    nonsymmetric data or a contract for derivatives in radius at the origin.
    """
    xi = jnp.asarray(xi)
    safe_xi = jnp.where(xi != 0.0, xi, 1.0)
    ordinary = -9.0 * source - 2.0 * dW_dxi / safe_xi
    return jnp.where(xi == 0.0, -3.0 * source, ordinary)


# ==============================================================================
# Solve to the tidal radius with the solver's continuous (dense) solution
# ==============================================================================

#: Step capacity of the dense solution. Not an accuracy setting: the adaptive solver
#: takes 120-350 steps for King W0 = 0.5-16 at rtol 1e-10; reaching the capacity
#: raises instead of truncating.
_MAX_STEPS = 4096


class TidalPoissonSolution(eqx.Module):
    """Regular spherical Poisson solution integrated from the centre to its tidal zero.

    The adaptive solver's continuous (dense) solution is stored, so W(xi), W'(xi) and
    any extra ODE states (e.g. component masses) are available at every radius to the
    ODE tolerance; the tidal radius ``xi_t`` is the root of W found on that solution
    by the solver's event location. The step that crossed the root is replaced by a
    re-integration from its start ``xi_a`` to exactly ``xi_t`` (``tail``): the
    density sources stop at W = 0, so a step across the root carries a kink its
    error estimate does not see. Inside ``xi_start`` the regular centre series
    holds; beyond ``xi_t`` the vacuum continuation holds: xi^2 W' is constant (Gauss)
    and the extra states are frozen. Extra states are radial integrals
    int_0^xi s(x) x^(p-1) dx of sources regular at the centre; inside ``xi_start``
    each follows its leading power xi^p (``extra_powers``), scaled to its value at
    ``xi_start``.
    """

    interpolation: diffrax.DenseInterpolation
    tail: diffrax.DenseInterpolation
    xi_a: Float[Array, ""]
    W0: Float[Array, ""]
    xi_start: Float[Array, ""]
    xi_t: Float[Array, ""]
    state_t: Float[Array, " n_state"]
    central_source: Float[Array, ""]
    extra_powers: tuple = eqx.field(static=True, default=())

    def _state_scalar(self, xi):
        inner = jnp.clip(xi, self.xi_start, self.xi_t)
        y = jnp.where(
            inner < self.xi_a,
            self.interpolation.evaluate(jnp.minimum(inner, self.xi_a)),
            self.tail.evaluate(jnp.maximum(inner, self.xi_a)),
        )
        n_extra = y.shape[0] - 2
        # centre series (regular): W0 - (3/2) f0 xi^2, W' = -3 f0 xi; extra states
        # y_extra(xi_start) (xi / xi_start)^p
        if n_extra:
            powers = jnp.asarray(self.extra_powers, dtype=y.dtype)
            y_start = self.interpolation.evaluate(self.xi_start)[2:]
            safe = jnp.where(xi > 0.0, xi, self.xi_start)
            extra_centre = jnp.where(
                xi > 0.0, y_start * (safe / self.xi_start) ** powers, 0.0
            )
        else:
            extra_centre = jnp.zeros(0, dtype=y.dtype)
        centre = jnp.concatenate(
            [
                jnp.stack(
                    [
                        self.W0 - 1.5 * self.central_source * xi**2,
                        -3.0 * self.central_source * xi,
                    ]
                ),
                extra_centre,
            ]
        )
        # vacuum continuation from the tidal state (Gauss): W' = W'_t (xi_t/xi)^2,
        # W = xi_t W'_t (1 - xi_t/xi); at xi = xi_t exactly the stored end state, so
        # the mass profile ends at the total mass to the last bit
        safe = jnp.where(xi >= self.xi_t, xi, self.xi_t)
        ratio = self.xi_t / safe
        dW_t = self.state_t[1]
        exterior = jnp.concatenate(
            [
                jnp.stack([self.xi_t * dW_t * (1.0 - ratio), dW_t * ratio**2]),
                self.state_t[2:],
            ]
        )
        y = jnp.where(xi < self.xi_start, centre, y)
        return jnp.where(xi >= self.xi_t, exterior, y)

    def state(self, xi):
        """ODE state at radii ``xi`` (any shape); trailing axis is the state."""
        xi = jnp.asarray(xi, dtype=self.xi_t.dtype)
        flat = jax.vmap(self._state_scalar)(xi.reshape(-1))
        return flat.reshape(xi.shape + flat.shape[-1:])

    def potential(self, xi):
        """W(xi) >= 0: the bound-star potential, zero at and beyond ``xi_t``."""
        W = self.state(xi)[..., 0]
        return jnp.where(W > 0.0, W, 0.0)

    def raw_potential(self, xi):
        """Unclamped W(xi), negative beyond ``xi_t`` (vacuum continuation)."""
        return self.state(xi)[..., 0]

    def enclosed_mass(self, xi):
        """mu(<xi) = -xi^2 W'(xi) / 9 by Gauss's theorem (exact to the ODE tolerance)."""
        xi = jnp.asarray(xi, dtype=self.xi_t.dtype)
        return -(xi**2) * self.state(xi)[..., 1] / 9.0

    @property
    def mu(self):
        """Total dimensionless mass mu = -xi_t^2 W'(xi_t) / 9."""
        return -(self.xi_t**2) * self.state_t[1] / 9.0


def _raise_if_no_tidal_crossing(no_event) -> None:
    if bool(no_event):
        raise ValueError(
            "The potential did not reach zero within the integration bound: the model "
            "has no finite tidal radius there (for anisotropic or high-g models this "
            "can be physical). Check the concentration, g and anisotropy."
        )


def _split_rms_norm(error):
    """Error norm of the sensitivity-augmented state ``(y, S)``: the larger of the RMS
    norms of the state and of its scaled sensitivities, so that the step control
    bounds both (the "full" error control of CVODES; Hindmarsh et al. 2005)."""
    return jnp.maximum(*(optx.rms_norm(e) for e in error))


def _event_W(t, y, args, **kwargs):
    return (y[0] if isinstance(y, tuple) else y)[0]


def _atol(cfg, W0):
    """The absolute tolerance: given, or 1e-4 rtol W0 (the potential's own scale)."""
    if cfg[4] is not None:
        return cfg[4]
    return 1e-4 * cfg[0] * jax.lax.stop_gradient(W0)


def _dense_solve(rhs, y0, args, atol, cfg, norm, adjoint):
    """Solve from the centre to W = 0 and re-integrate the crossing step.

    Returns ``(interpolation, tail, xi_a, xi_t)``. ``y0`` may be a pytree whose first
    leaf holds (W, W', ...); the event and the step control act on the whole state.
    """
    rtol, xi_start, xi_bound, max_steps = cfg
    event = diffrax.Event(
        _event_W, optx.Newton(rtol=1e-14, atol=1e-14), direction=False
    )
    controller = diffrax.PIDController(rtol=rtol, atol=atol, norm=norm)
    adj = (
        diffrax.RecursiveCheckpointAdjoint(checkpoints=max_steps)
        if adjoint is None
        else adjoint
    )
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=xi_start,
        t1=xi_bound,
        dt0=1e-4,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(t1=True, dense=True),
        stepsize_controller=controller,
        adjoint=adj,
        event=event,
        max_steps=max_steps,
    )
    no_event = jax.lax.stop_gradient(~jnp.any(jnp.asarray(sol.event_mask)))
    try:
        _raise_if_no_tidal_crossing(no_event)
    except jax.errors.ConcretizationTypeError:
        jax.lax.cond(
            no_event,
            lambda flag: jax.debug.callback(
                _raise_if_no_tidal_crossing, flag, ordered=True
            ),
            lambda flag: None,
            no_event,
        )
    # Re-integrate the crossing step [xi_a, xi_t] so that no stage lies beyond the
    # root, where the sources vanish. xi_a is a step boundary (a discrete choice of
    # the controller); the state there is the solver's error-controlled step end.
    xi_t = sol.ts[-1]
    ts = sol.interpolation.ts
    xi_a = jax.lax.stop_gradient(ts[sol.interpolation.ts_size - 2])
    xi_a = jnp.minimum(xi_a, jax.lax.stop_gradient(xi_t))
    tail = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Tsit5(),
        t0=xi_a,
        t1=xi_t,
        dt0=None,
        y0=sol.interpolation.evaluate(xi_a),
        args=args,
        saveat=diffrax.SaveAt(t1=True, dense=True),
        stepsize_controller=controller,
        adjoint=adj,
        max_steps=max_steps,
    )
    return sol.interpolation, tail.interpolation, xi_a, xi_t


def _part(interp, k):
    """Leaf ``k`` of a dense interpolation of a tuple-valued state."""
    return eqx.tree_at(
        lambda d: (d.infos, d.y0_if_trivial),
        interp,
        (
            {key: value[k] for key, value in interp.infos.items()},
            interp.y0_if_trivial[k],
        ),
    )


def _tangent(interp, infos, y0_trivial):
    """A tangent of ``interp`` on its fixed step grid: the given coefficients, zero
    for the grid (the solution at a fixed radius does not move with the steps)."""

    def zero(leaf):
        leaf = jnp.asarray(leaf)
        if jnp.issubdtype(leaf.dtype, jnp.inexact):
            return jnp.zeros_like(leaf)
        return np.zeros(leaf.shape, dtype=jax.dtypes.float0)

    out = jax.tree_util.tree_map(zero, interp)
    return eqx.tree_at(lambda d: (d.infos, d.y0_if_trivial), out, (infos, y0_trivial))


@jax.custom_jvp
def _first_order_only(x):
    return x


@_first_order_only.defjvp
def _first_order_only_jvp(primals, tangents):
    raise ValueError(
        "Second derivatives of a tidal Poisson solve need adjoint=diffrax.ForwardMode() "
        "(its sensitivities are then differentiated in forward mode); with the default "
        "adjoint the solve gives first derivatives only."
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(0, 4, 5))
def _tidal_core(rhs, y0, args, W0, cfg, adjoint):
    return _dense_solve(rhs, y0, args, _atol(cfg, W0), cfg[:4], optx.rms_norm, adjoint)


@_tidal_core.defjvp
def _tidal_core_jvp(rhs, cfg, adjoint, primals, tangents):
    """Error-controlled forward sensitivities (Hindmarsh et al. 2005, CVODES).

    With q = (W(xi_start), W'(xi_start), args) and S = dy/dq, the sensitivities obey
    S' = (df/dy) S + df/dq, S(xi_start) = dy0/dq. They are integrated with the state,
    scaled to S q_bar with q_bar the magnitude of each parameter (the state's own
    scale for the two initial values), under one step control that bounds the error
    of both (``_split_rms_norm``). The returned solution is the state part of that
    solve and its tangent S q_dot on the same step grid. The extra states (radial
    integrals) do not enter the right-hand side, so their sensitivity to their own
    initial values is the identity: a constant shift. The tidal radius moves by
    -dW(xi_t)/W'(xi_t) (implicit-function theorem on the sensitivity solution).
    """
    y0, args, W0 = primals
    dy0, dargs, _ = tangents
    if adjoint is None:
        y0, args, W0 = jax.lax.stop_gradient(_first_order_only((y0, args, W0)))
    n = y0.shape[0]
    flat, unravel = ravel_pytree(args)
    dflat = ravel_pytree(dargs)[0]
    na = flat.shape[0]
    K = 2 + na
    scale = jax.lax.stop_gradient(
        jnp.concatenate(
            [
                jnp.full((2,), jnp.abs(W0)),
                jnp.where(jnp.isfinite(flat) & (flat != 0.0), jnp.abs(flat), 1.0),
            ]
        )
    )
    # A[:, k] = scale_k e_(k-2): the args direction of sensitivity k
    A = jnp.concatenate([jnp.zeros((na, 2), flat.dtype), jnp.diag(scale[2:])], axis=1)

    def rhs_aug(xi, z, a):
        y, S = z

        def f(yy, aa):
            return rhs(xi, yy, unravel(aa))

        fy, jvp_lin = jax.linearize(f, y, a)
        dS = jax.vmap(jvp_lin, in_axes=(1, 1), out_axes=1)(S, A)
        return fy, dS

    S0 = jnp.zeros((n, K), y0.dtype).at[0, 0].set(scale[0]).at[1, 1].set(scale[1])
    interp, tail, xi_a, xi_t = _dense_solve(
        rhs_aug, (y0, S0), flat, _atol(cfg, W0), cfg[:4], _split_rms_norm, adjoint
    )
    qdot = jnp.concatenate([dy0[:2], dflat]) / scale
    shift = jnp.concatenate([jnp.zeros((2,), y0.dtype), dy0[2:]])

    def tangent_of(dense):
        S_infos = dense.infos
        infos = {}
        for key, (_, S_leaf) in S_infos.items():
            # rows past the last step are padding (not finite); they are never
            # evaluated, and zeroing them keeps the reverse pass finite
            S_leaf = jnp.where(jnp.isfinite(S_leaf), S_leaf, 0.0)
            value = jnp.einsum("...nk,k->...n", S_leaf, qdot)
            if key in ("y0", "y1"):
                value = value + shift
            infos[key] = value
        y0_triv = dense.y0_if_trivial[1] @ qdot + shift
        return _tangent(_part(dense, 0), infos, y0_triv)

    y_t, S_t = tail.evaluate(xi_t)
    dxi_t = -(S_t[0] @ qdot) / y_t[1]
    primal_out = (_part(interp, 0), _part(tail, 0), xi_a, xi_t)
    tangent_out = (
        tangent_of(interp),
        tangent_of(tail),
        jnp.zeros_like(xi_a),
        dxi_t,
    )
    return primal_out, tangent_out


def solve_to_tidal_radius(
    rhs,
    y0,
    args,
    W0,
    *,
    xi_start: float = 1e-6,
    xi_bound: float = 1e8,
    central_source=1.0,
    extra_powers: tuple = (),
    adjoint=None,
    rtol: float = 1e-10,
    atol=None,
    max_steps: int = _MAX_STEPS,
) -> TidalPoissonSolution:
    """Integrate ``rhs`` from ``xi_start`` until W = y[0] falls to zero.

    The tidal radius is located on the solver's own continuous solution (diffrax
    event with a Newton root find to a few ulp). ``xi_bound`` is the radius past
    which the model is declared untruncated (an error), not an accuracy setting.
    The absolute tolerance defaults to ``1e-4 rtol W0``: the potential's own scale is
    W0, so shallow models (W0 << 1) keep the relative accuracy rtol.
    ``extra_powers`` gives, for each state after (W, W'), its leading power in xi at
    the centre (3 for a mass integral int rho xi^2 dxi); one per extra state. The
    extra states must not enter ``rhs`` (radial integrals of the sources).

    Derivatives. First derivatives with respect to ``y0`` and ``args`` (and so to
    whatever they are built from) are the error-controlled forward sensitivities of
    the solve: when the solve is differentiated, the sensitivity equations are
    integrated with the state under one step control that bounds the error of both
    (Hindmarsh et al. 2005), instead of differentiating the solver's steps, whose
    derivative is not error controlled (in B2, 2026-12-18: tangents scattered by
    1.5e-8 relative while the values scattered by 1e-11). The same first
    derivatives serve forward and reverse mode; neither differentiates through the
    integrator. The solution returned under differentiation is the state part of
    that solve, so it can differ from the undifferentiated one within the
    tolerance. ``adjoint=diffrax.ForwardMode()`` additionally differentiates the
    sensitivity solve in forward mode, for second derivatives (nested ``jacfwd``);
    with the default ``adjoint=None`` a second derivative raises.
    """
    if len(extra_powers) != jnp.shape(y0)[0] - 2:
        raise ValueError("extra_powers needs one leading power per extra ODE state")
    dtype = jnp.result_type(float)
    W0 = jnp.asarray(W0, dtype=dtype)
    cfg = (
        float(rtol),
        float(xi_start),
        float(xi_bound),
        int(max_steps),
        None if atol is None else float(atol),
    )
    interp, tail, xi_a, xi_t = _tidal_core(rhs, y0, args, W0, cfg, adjoint)
    return TidalPoissonSolution(
        interpolation=interp,
        tail=tail,
        xi_a=xi_a,
        W0=W0,
        xi_start=jnp.asarray(xi_start, dtype=dtype),
        xi_t=xi_t,
        state_t=tail.evaluate(xi_t),
        central_source=jnp.asarray(central_source, dtype=dtype),
        extra_powers=tuple(float(q) for q in extra_powers),
    )
