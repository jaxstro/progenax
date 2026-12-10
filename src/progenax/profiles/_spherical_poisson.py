"""Regular centre limits and node interpolation for the King-radius spherical Poisson equation."""

import jax.numpy as jnp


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
