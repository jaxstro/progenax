"""Regular centre limits and the continuous solution of the King-radius spherical Poisson equation."""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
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
    event with a Newton root find to a few ulp); its parameter derivative follows by
    the implicit-function theorem through that solution. ``xi_bound`` is the radius
    past which the model is declared untruncated (an error), not an accuracy setting.
    The absolute tolerance defaults to ``1e-4 rtol W0``: the potential's own scale is
    W0, so shallow models (W0 << 1) keep the relative accuracy rtol.
    ``extra_powers`` gives, for each state after (W, W'), its leading power in xi at
    the centre (3 for a mass integral int rho xi^2 dxi); one per extra state.

    Use adjoint=None for reverse AD (default) or diffrax.ForwardMode() for forward
    AD; keep it static under JIT. The default reverse pass stores every step
    (``RecursiveCheckpointAdjoint(checkpoints=max_steps)``) instead of recomputing
    steps from a few checkpoints: with the tidal event, diffrax's recomputed steps do
    not reproduce the forward pass, and the gradient picked up a relative error that
    grew as the tolerance tightened (Michie W0 = 6, r_a = 5 r_c: d psi(1)/d W0 off by
    1.7e-8 at rtol 1e-10 and 1.3e-6 at 1e-12, against forward mode and a central
    difference; zero for King). Storing every step costs a few MB at the step
    capacity and makes reverse mode equal forward mode to rounding. Event-free solves
    are unaffected (bitwise equal either way). diffrax.DirectAdjoint() is not
    recommended: its reverse pass differs by up to 2e-7 on anisotropic multimass
    models (measured 2026-12-10).
    """
    if len(extra_powers) != jnp.shape(y0)[0] - 2:
        raise ValueError("extra_powers needs one leading power per extra ODE state")
    event = diffrax.Event(
        lambda t, y, args, **kw: y[0],
        optx.Newton(rtol=1e-14, atol=1e-14),
        direction=False,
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
        stepsize_controller=diffrax.PIDController(
            rtol=rtol, atol=1e-4 * rtol * W0 if atol is None else atol
        ),
        adjoint=diffrax.RecursiveCheckpointAdjoint(checkpoints=max_steps)
        if adjoint is None
        else adjoint,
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
        stepsize_controller=diffrax.PIDController(
            rtol=rtol, atol=1e-4 * rtol * W0 if atol is None else atol
        ),
        adjoint=diffrax.RecursiveCheckpointAdjoint(checkpoints=max_steps)
        if adjoint is None
        else adjoint,
        max_steps=max_steps,
    )
    dtype = jnp.result_type(float)
    return TidalPoissonSolution(
        interpolation=sol.interpolation,
        tail=tail.interpolation,
        xi_a=xi_a,
        W0=jnp.asarray(W0, dtype=dtype),
        xi_start=jnp.asarray(xi_start, dtype=dtype),
        xi_t=xi_t,
        state_t=tail.ys[-1],
        central_source=jnp.asarray(central_source, dtype=dtype),
        extra_powers=tuple(float(q) for q in extra_powers),
    )
