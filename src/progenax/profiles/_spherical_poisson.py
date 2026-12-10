"""Regular centre limits and node interpolation for the King-radius spherical Poisson equation."""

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


def _hermite_cell(xi, xi_grid, W_grid, dW_grid):
    """Bracketing cell, local coordinate and its four cubic-Hermite data."""
    n = xi_grid.shape[0]
    i = jnp.clip(jnp.searchsorted(xi_grid, xi, side="right") - 1, 0, n - 2)
    x0 = xi_grid[i]
    h = xi_grid[i + 1] - x0
    t = (xi - x0) / h
    return t, h, W_grid[i], W_grid[i + 1], dW_grid[i], dW_grid[i + 1]


def hermite_potential(xi, xi_grid, W_grid, dW_grid, W0, central_source=1.0):
    """Potential W(xi) between saved Poisson-ODE nodes, zero where no star is bound.

    The ODE state carries W and W' at every saved node, so the cubic Hermite
    interpolant through (W, W') is C^1 and fourth order in the node spacing (the
    piecewise-linear interpolant of W alone is second order: 0.8-2.9% density error
    at the King default spacing 0.15 r_c). Inside the first node the regular
    centre series W0 - (3/2) f(0) xi^2. ``W_grid`` is the UNCLAMPED solution,
    negative past the tidal radius, so the crossing cell is the ODE's own cubic;
    W <= 0 (beyond the tidal radius, or past the last node) returns 0.
    """
    t, h, w0, w1, d0, d1 = _hermite_cell(xi, xi_grid, W_grid, dW_grid)
    t2, t3 = t * t, t * t * t
    W = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * w0
        + (t3 - 2.0 * t2 + t) * h * d0
        + (-2.0 * t3 + 3.0 * t2) * w1
        + (t3 - t2) * h * d1
    )
    W = jnp.where(xi < xi_grid[0], W0 - 1.5 * central_source * xi**2, W)
    W = jnp.where(xi > xi_grid[-1], 0.0, W)
    return jnp.where(W > 0.0, W, 0.0)


def total_mass_from_exterior(xi_grid, dW_grid):
    """mu = int_0^xi_t f xi^2 dxi = -xi_end^2 W'(xi_end) / 9 at the last saved node.

    Gauss's theorem for (1/xi^2)(xi^2 W')' = -9 f: beyond the tidal radius f = 0,
    so xi^2 W' is constant there and the ODE state at any node past the crossing
    gives the enclosed mass exactly (to the ODE tolerance; measured independent of
    the output spacing). The caller must have checked that the solution crosses
    W = 0 inside the domain.
    """
    return -(xi_grid[-1] ** 2) * dW_grid[-1] / 9.0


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
    by the solver's event location. Inside ``xi_start`` the regular centre series
    holds; beyond ``xi_t`` the vacuum continuation holds: xi^2 W' is constant (Gauss)
    and the extra states are frozen.
    """

    interpolation: diffrax.DenseInterpolation
    W0: Float[Array, ""]
    xi_start: Float[Array, ""]
    xi_t: Float[Array, ""]
    state_t: Float[Array, " n_state"]
    central_source: Float[Array, ""]

    def _state_scalar(self, xi):
        inner = jnp.clip(xi, self.xi_start, self.xi_t)
        y = self.interpolation.evaluate(inner)
        n_extra = y.shape[0] - 2
        # centre series (regular): W0 - (3/2) f0 xi^2, W' = -3 f0 xi; extra states 0
        centre = jnp.concatenate(
            [
                jnp.stack(
                    [
                        self.W0 - 1.5 * self.central_source * xi**2,
                        -3.0 * self.central_source * xi,
                    ]
                ),
                jnp.zeros(n_extra, dtype=y.dtype),
            ]
        )
        # vacuum continuation: W' = C / xi^2, W = C (1/xi_t - 1/xi), C = xi_t^2 W'_t
        C = self.xi_t**2 * self.state_t[1]
        safe = jnp.where(xi > self.xi_t, xi, self.xi_t)
        exterior = jnp.concatenate(
            [
                jnp.stack([C * (1.0 / self.xi_t - 1.0 / safe), C / safe**2]),
                self.state_t[2:],
            ]
        )
        y = jnp.where(xi < self.xi_start, centre, y)
        return jnp.where(xi > self.xi_t, exterior, y)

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

    Use adjoint=None for checkpointed reverse AD (default), diffrax.ForwardMode() for
    forward AD, or diffrax.DirectAdjoint() for both; keep it static under JIT.
    """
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
        adjoint=diffrax.RecursiveCheckpointAdjoint() if adjoint is None else adjoint,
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
    dtype = jnp.result_type(float)
    return TidalPoissonSolution(
        interpolation=sol.interpolation,
        W0=jnp.asarray(W0, dtype=dtype),
        xi_start=jnp.asarray(xi_start, dtype=dtype),
        xi_t=sol.ts[-1],
        state_t=sol.ys[-1],
        central_source=jnp.asarray(central_source, dtype=dtype),
    )
