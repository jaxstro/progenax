"""Eddington inversion + shared Osipkov-Merritt (Merritt 1985) sampling helpers.

Three differentiable, vmap/JIT-safe primitives reused by the velocity DFs:

- `eddington_invert`: the generic (dimensionless) Eddington inversion of a density
  rho(r) in a relative potential Psi(r), optionally Osipkov-Merritt anisotropic via
  the augmented density rho_Q = (1 + r^2/r_a^2) rho (Merritt 1985, Eqs. 9-11).

- `sample_speed_from_f_table`: draw a (dimensionless) speed s ~ s^2 f(Psi - s^2/2) on
  [0, sqrt(2 Psi)] via a tabulated inverse-CDF. Identical for isotropic and OM models;
  only the energy DF table (E_grid, f_grid) differs (augmented density for OM).
- `assign_om_directions`: turn per-particle speeds into Cartesian velocities. With
  anisotropy_radius=None this is isotropic (random 3-D direction); with r_a set it uses
  the "stretched isotropic" split that realises the Osipkov-Merritt anisotropy
  sigma_r^2/sigma_t^2 = 1 + r^2/r_a^2 exactly (Merritt 1985, Eq. 15):

      draw a global isotropic unit vector n and let y = position/r_a,
      h = sqrt(1 + y.y). Then v = s [n/h + y(y.n)/(h(h+1))].

  The radial eigenvalue is 1 and both tangential eigenvalues are 1/h.
  This representation is smooth at zero position for fixed s and finite r_a>0.

See docs/website/99-bibliography/per-paper/merritt-1985.md.
"""

import jax
import jax.numpy as jnp
from jaxstro.numerics.sampling import inverse_cdf_draw_checked
from jaxstro.quad import gauss_legendre_nodes
from jaxtyping import Array, Float, PRNGKeyArray

_EDD_NODES, _EDD_WEIGHTS = gauss_legendre_nodes(128)


def eddington_invert(
    r_grid: Float[Array, "n_r"],
    rho_grid: Float[Array, "n_r"],
    rho_x_grid: Float[Array, "n_r"],
    rho_xx_grid: Float[Array, "n_r"],
    Psi_grid: Float[Array, "n_r"],
    Psi_x_grid: Float[Array, "n_r"],
    Psi_xx_grid: Float[Array, "n_r"],
    r_a=None,
    n_e: int = 1000,
):
    """Eddington inversion in the variable ``x = r^2``; returns ``(E, sqrt(E) f(E))``.

    With ``h = d rho/dx`` and ``p = dPsi/dx`` (``p < 0``),

        d rho/dPsi = h / p,     d^2 rho/dPsi^2 = (h_x p - h p_x) / p^3,

    evaluated pointwise from the exact derivatives the caller supplies (closed-form
    density derivatives, cancellation-free Poisson terms): nothing is differentiated
    numerically, and ``p(0) = -2 pi G rho(0)/3`` is finite, so the centre needs no
    special case. With ``r_a`` the density is the Osipkov-Merritt augmented
    ``rho_Q = (1 + x/r_a^2) rho`` (Merritt 1985); the potential stays that of ``rho``.

    The table is ``F(E) = sqrt(E) f(E)`` on ``E = linspace(0, Psi0, n_e)``,

        F(E) = [ 2 E int_0^1 g(E (1 - t^2)) dt + (d rho/dPsi)_{Psi=0} ] / (sqrt(8) pi^2),

    finite at both ends: the truncation term gives ``f ~ E^{-1/2}`` at ``E -> 0``
    whenever ``d rho/dPsi`` is nonzero at the edge, and ``F(0)`` carries it exactly.
    ``g = d^2 rho/dPsi^2`` is interpolated linearly in ``Psi`` between grid nodes
    and integrated by 128-point Gauss-Legendre in ``t``. ``F`` is returned raw; a
    negative value means the model has no non-negative DF.
    """
    x = r_grid**2
    if r_a is None:
        h, h_x = rho_x_grid, rho_xx_grid
    else:
        r_a = jnp.asarray(r_a)
        finite = jnp.isfinite(r_a)
        inv_ra2 = jnp.where(finite, 1.0 / jnp.where(finite, r_a, 1.0) ** 2, 0.0)
        w = 1.0 + x * inv_ra2
        h = inv_ra2 * rho_grid + w * rho_x_grid
        h_x = 2.0 * inv_ra2 * rho_x_grid + w * rho_xx_grid
    p, p_x = Psi_x_grid, Psi_xx_grid
    d2 = (h_x * p - h * p_x) / p**3
    boundary = h[-1] / p[-1]

    Psi0 = Psi_grid[0]
    Psi_asc = Psi_grid[::-1]
    d2_asc = d2[::-1]
    E_grid = jnp.linspace(0.0, Psi0, n_e)
    t = (_EDD_NODES + 1.0) / 2.0
    wt = _EDD_WEIGHTS / 2.0

    def F_one(E):
        g = jnp.interp(E * (1.0 - t**2), Psi_asc, d2_asc)
        return (2.0 * E * jnp.sum(wt * g) + boundary) / (jnp.sqrt(8.0) * jnp.pi**2)

    return E_grid, jax.vmap(F_one)(E_grid)


def _interp_uniform(x, grid, values):
    """Linear lookup on an ascending uniform grid with at least two nodes.

    Uses stored knot coordinates to preserve the generic interpolant and its
    right-interval convention. Not valid for arbitrary nonuniform grids.
    """
    index = jnp.clip(
        jnp.floor((x - grid[0]) * (grid.size - 1) / (grid[-1] - grid[0])).astype(
            jnp.int32
        ),
        0,
        grid.size - 2,
    )
    # Resolve roundoff at exact linspace knots using the actual stored grid.
    index = jnp.where(
        x >= grid[index + 1], jnp.minimum(index + 1, grid.size - 2), index
    )
    index = jnp.where(x < grid[index], jnp.maximum(index - 1, 0), index)
    y = values[index] + (x - grid[index]) * (values[index + 1] - values[index]) / (
        grid[index + 1] - grid[index]
    )
    return jnp.where(x < grid[0], values[0], jnp.where(x > grid[-1], values[-1], y))


N_PHI = (
    257  # speed-angle nodes; the grid-doubling change is reported by speed_grid_error
)


def _phi_weight(psi, E_grid, F_grid, n_phi: int = N_PHI):
    """Speed density in the angle ``phi``, ``w = sqrt(2 Psi) sin(phi)``.

    ``w^2 f(Psi - w^2/2) dw = 2 sqrt(2) Psi sin^2(phi) F(Psi cos^2 phi) dphi`` with
    ``F = sqrt(E) f``: the ``E^{-1/2}`` edge singularity of a truncated model and
    the ``sqrt(2 Psi)`` speed limit are absorbed, so the weight is bounded and smooth
    for every ``Psi >= 0``. Returns the ``phi`` grid on ``[0, pi/2]`` and the weight
    up to the constant ``2 sqrt(2) Psi``.
    """
    phi = jnp.linspace(0.0, jnp.pi / 2.0, n_phi)
    return phi, jnp.sin(phi) ** 2 * _interp_uniform(
        psi * jnp.cos(phi) ** 2, E_grid, F_grid
    )


def _speed_scale(psi):
    """``sqrt(2 Psi)`` with an exact zero branch at ``Psi = 0`` (gradient-safe)."""
    pos = psi > 0.0
    return jnp.where(pos, jnp.sqrt(2.0 * jnp.where(pos, psi, 1.0)), 0.0)


def _sample_speed_from_f_table_uniform(
    u_speed: Float[Array, ""],
    Psi_r: Float[Array, ""],
    E_grid: Float[Array, "n_e"],
    F_grid: Float[Array, "n_e"],
    n_phi: int = N_PHI,
) -> Float[Array, ""]:
    """Speed ``w ~ w^2 f(Psi - w^2/2)`` on ``[0, sqrt(2 Psi)]`` from uniform ``u_speed``.

    Exact inverse-CDF draw of the piecewise-linear density in ``phi`` (see
    :func:`_phi_weight`); ``F_grid = sqrt(E) f(E)`` on the uniform ascending
    ``E_grid`` from :func:`eddington_invert`. ``Psi = 0`` (at and beyond the edge)
    gives speed 0. A table with negative weight gives NaN, never a repaired draw.
    """
    phi, weight = _phi_weight(Psi_r, E_grid, F_grid, n_phi)
    draw = inverse_cdf_draw_checked(weight, phi, u_speed)
    w = _speed_scale(Psi_r) * jnp.sin(draw.value)
    return jnp.where(Psi_r > 0.0, jnp.where(draw.valid, w, jnp.nan), 0.0)


def sample_speed_from_f_table(
    key: PRNGKeyArray,
    Psi_r: Float[Array, ""],
    E_grid: Float[Array, "n_e"],
    F_grid: Float[Array, "n_e"],
    n_phi: int = N_PHI,
) -> Float[Array, ""]:
    """Draw one speed from the ``sqrt(E) f(E)`` table (see the uniform-input form)."""
    return _sample_speed_from_f_table_uniform(
        jax.random.uniform(key), Psi_r, E_grid, F_grid, n_phi
    )


def _linear_sin2_moments(phi, weight):
    """Exact ``int p dphi`` and ``int p sin^2(phi) dphi`` for piecewise-linear ``p``."""
    a, b = phi[:-1], phi[1:]
    pa, pb = weight[:-1], weight[1:]
    slope = (pb - pa) / (b - a)
    c0 = pa - slope * a  # p = c0 + slope * phi on the cell

    def prim(k, x):
        # int (c0 + s x) cos(k x) dx, k > 0
        return (c0 + slope * x) * jnp.sin(k * x) / k + slope * jnp.cos(k * x) / k**2

    def poly(x):
        return c0 * x + slope * x**2 / 2

    m0 = jnp.sum(poly(b) - poly(a))
    c2 = jnp.sum(prim(2.0, b) - prim(2.0, a))
    return m0, (m0 - c2) / 2.0  # sin^2 = (1 - cos 2x)/2


def speed_moments(psi, E_grid, F_grid, n_phi: int = N_PHI):
    """Exact ``(int w^2 f dw, int w^4 f dw)`` of the distribution the sampler draws.

    The sampler's density is piecewise linear in ``phi``; its moments are integrated
    in closed form, so this oracle and the draw agree to rounding. Zero at ``Psi = 0``.
    """
    phi, weight = _phi_weight(psi, E_grid, F_grid, n_phi)
    m0, s2 = _linear_sin2_moments(phi, weight)
    c = 2.0 * jnp.sqrt(2.0) * psi
    return c * m0, c * 2.0 * psi * s2


def _df_speed_second_moment(psi, E_grid, F_grid, n_phi: int = N_PHI):
    """Conditional ``E[w^2 | Psi]`` of the drawn speed distribution (0 at ``Psi = 0``)."""
    phi, weight = _phi_weight(psi, E_grid, F_grid, n_phi)
    m0, s2 = _linear_sin2_moments(phi, weight)
    ok = m0 > 0.0
    return jnp.where(ok, 2.0 * psi * s2 / jnp.where(ok, m0, 1.0), 0.0)


def assign_om_directions(
    key: PRNGKeyArray,
    positions: Float[Array, "N 3"],
    speeds: Float[Array, "N"],
    r_a,
) -> Float[Array, "N 3"]:
    """Assign Cartesian velocities to per-particle speeds.

    r_a is None      -> isotropic (random 3-D direction; byte-identical to the
                        legacy path).
    r_a scalar       -> Osipkov-Merritt stretched split realising
                        beta(r) = r^2/(r^2 + r_a^2).
    r_a (N,) array   -> PER-STAR anisotropy radii (Engine B: r_a_j[component_id]);
                        the stretch broadcasts radii / r_a elementwise. Non-finite
                        entries (inf = isotropic component) give stretch exactly 1
                        via the finite/inf double-where (gradient-safe: no inf
                        enters the graph). A scalar is broadcast to per-star shape
                        first, so scalar == array-of-same-scalar bit-identically.
    The OM branch applies a smooth Cartesian stretch to a global isotropic
    direction. For fixed speeds and finite positive r_a, position derivatives
    exist at the origin. The speed sampler has its own differentiation contract.
    """
    N = positions.shape[0]
    dirs = jax.random.normal(key, shape=(N, 3))
    dirs = dirs / (jnp.linalg.norm(dirs, axis=1, keepdims=True) + 1e-30)
    if r_a is None:
        return speeds[:, None] * dirs

    ra_arr = jnp.broadcast_to(jnp.asarray(r_a), (N,))
    finite = jnp.isfinite(ra_arr)
    ra_safe = jnp.where(finite, ra_arr, 1.0)
    inverse_ra = jnp.where(finite, 1.0 / ra_safe, 0.0)
    y = positions * inverse_ra[:, None]
    h = jnp.sqrt(1.0 + jnp.sum(y**2, axis=1))
    # Equivalent to b I + (1-b) r_hat r_hat^T, without division by radius.
    projection = jnp.sum(y * dirs, axis=1)
    directions = dirs / h[:, None] + y * (projection / (h * (h + 1)))[:, None]
    return speeds[:, None] * directions


__all__ = [
    "eddington_invert",
    "sample_speed_from_f_table",
    "speed_moments",
    "assign_om_directions",
]
