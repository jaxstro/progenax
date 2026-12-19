# progenax/src/progenax/profiles/shared_poisson.py
"""Continuous shared potential of prescribed density components (Engine B, EFF DF).

The prescribed components (Plummer, EFF, King) are mass-normalized to their mass
fractions inside the cluster radius ``r_t`` and summed. Their enclosed masses, the
outer-shell integrals of the potential and the second radial moments come from one
error-controlled ODE solve (Tsit5, ``rtol = 1e-10``, dense output, steps landing on
every component edge) on ``[r_s, r_t]``, with ``r_s`` the smallest component scale,
integrated in ``u = r/r_s`` so that the step sequence does not depend on the length unit.

``r_t = inf`` is the untruncated cluster: no radius where the density is cut, so a
component whose density is nonzero at a finite edge cannot arise from the domain.
Every component must then have finite mass with ``rho = o(r^-4)`` (the Plummer
family). The solve runs in ``z = r_s/r`` from ``z = 0`` (``r = inf``) to ``z = 1``
and carries the TAILS ``T_m = 4 pi int_r^inf rho s^2 ds`` and
``T_n = 4 pi int_r^inf rho s ds``: then ``Psi = M/r + T_n`` and ``M = m_t - T_m`` are
sums of non-negative terms with no cancellation at large ``r``, where ``Psi`` falls
as ``M/r``. The second radial moment of such a component diverges (Plummer:
``rho r^4 ~ 1/r``), so ``component_r2`` refuses on this domain.
Inside ``r_s`` the mean-density integrals are taken in ``s = r'/r`` by 32-point
Gauss-Legendre: the core densities are analytic there, so the rule is exact to
rounding, and it avoids the centre's 0/0 (``M/r^3`` and ``(rho_bar - rho)/r^2``),
where the dense solution's relative accuracy is lost.

Units: ``G = 1`` and total mass 1. Every quantity is a continuous function of
radius, so nothing is interpolated from a table: the potential, its ``x = r^2``
derivatives (the Eddington inputs), each component's mass profile and the inverse
``r(Psi)``. Measured against closed forms (2026-12-10): truncated Plummer
``Psi`` and its ``x`` derivatives to 1e-10; a single King component reproduces
King's ``W(xi)`` to 3e-9.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import gauss_legendre_nodes
from jaxtyping import Array, Float

from progenax.numerics import (
    chebyshev_coefficients,
    chebyshev_evaluate,
    chebyshev_lobatto,
)
from progenax.profiles.density_poisson import _is_infinite, component_extent
from progenax.profiles.eff import EFFProfile
from progenax.profiles.king import KingProfile, king_lowered_maxwellian_density
from progenax.profiles.plummer import PlummerProfile

_SUPPORTED = "PlummerProfile, EFFProfile, KingProfile"

_GL_X, _GL_W = gauss_legendre_nodes(32)
_S = (np.asarray(_GL_X) + 1.0) / 2.0  # nodes on [0, 1]
_WS = np.asarray(_GL_W) / 2.0

_RTOL = 1e-10
_ATOL = 1e-30
_MAX_STEPS = 4096
# Chebyshev-Lobatto points of the core representations, in y = (r/r_s)^2 on [0, 1].
# The core functions are analytic in y (nearest singularity of Plummer's density at
# y = -1); their coefficients' tail is stored as ``core_error`` and checked.
_N_CORE = 33
_Y_CORE = (chebyshev_lobatto(_N_CORE) + 1.0) / 2.0


# =============================================================================
# Pointwise component densities and their derivatives in x = r^2
# =============================================================================


def component_scale(profile) -> Float[Array, ""]:
    """The core scale of a component: Plummer and EFF ``a``, King ``r_c``."""
    if isinstance(profile, (PlummerProfile, EFFProfile)):
        return profile.a
    if isinstance(profile, KingProfile):
        return profile.r_c
    raise TypeError(
        f"Engine B does not support {type(profile).__name__}; supported density "
        f"components are: {_SUPPORTED}."
    )


def _king_drho_dW(W):
    """``d rho_hat/dW = e^W erf(sqrt W) - 2 sqrt(W/pi)`` (0 for ``W <= 0``)."""
    pos = W > 0.0
    Wp = jnp.where(pos, W, 1.0)
    sq = jnp.sqrt(Wp)
    val = jnp.exp(Wp) * jax.scipy.special.erf(sq) - (2.0 / jnp.sqrt(jnp.pi)) * sq
    return jnp.where(pos, val, 0.0)


def _king_d2rho_dW2(W):
    """``d^2 rho_hat/dW^2 = e^W erf(sqrt W)`` (0 for ``W <= 0``)."""
    pos = W > 0.0
    Wp = jnp.where(pos, W, 1.0)
    return jnp.where(pos, jnp.exp(Wp) * jax.scipy.special.erf(jnp.sqrt(Wp)), 0.0)


def _king_W_Wy(profile, xi):
    """``W(xi)`` and ``W_y = dW/d(xi^2) = W'(xi)/(2 xi)`` from the King solution's own
    state (``W'`` is an ODE state, accurate relative to itself); ``W_y(0) = -3/2``."""
    st = profile.solution.state(xi)
    W = jnp.where(st[..., 0] > 0.0, st[..., 0], 0.0)
    pos = xi > 0.0
    Wy = jnp.where(pos, st[..., 1] / (2.0 * jnp.where(pos, xi, 1.0)), -1.5)
    return W, Wy


def _king_x(profile, r, order, wyy_core=None):
    """King ``(rho, rho_x[, rho_xx])`` in ``x = r^2``, ``rho(0) = 1``, zero beyond ``r_t``.

    ``W_yy`` (``y = xi^2``): Poisson gives ``(-9 rho - 6 W_y)/(4 y)``, which cancels
    toward the centre; for ``xi < 1`` it is ``-(9/2) int_0^1 rho_y(xi s) s^4 ds``
    (Gauss-Legendre, exact for the analytic core), the Poisson form beyond.
    """
    xi = r / profile.r_c
    rho0 = king_lowered_maxwellian_density(profile.W0)
    W, Wy = _king_W_Wy(profile, xi)
    rho = king_lowered_maxwellian_density(W) / rho0
    rho_W = _king_drho_dW(W) / rho0
    rc2 = profile.r_c**2
    out = [rho, rho_W * Wy / rc2]
    if order >= 2:
        small = xi < 1.0
        xs = jnp.where(small, xi, 1.0)
        if wyy_core is None:
            s = jnp.asarray(_S)
            Wn, Wyn = _king_W_Wy(profile, xs[..., None] * s)
            rho_yn = (_king_drho_dW(Wn) / rho0) * Wyn
            Wyy_core = -4.5 * jnp.sum(jnp.asarray(_WS) * rho_yn * s**4, axis=-1)
        else:
            Wyy_core = chebyshev_evaluate(wyy_core, 2.0 * xs**2 - 1.0)
        xl = jnp.where(small, 1.0, xi)
        Wyy = jnp.where(small, Wyy_core, (-9.0 * rho - 6.0 * Wy) / (4.0 * xl**2))
        rho_WW = _king_d2rho_dW2(W) / rho0
        out.append((rho_WW * Wy**2 + rho_W * Wyy) / rc2**2)
    inside = r <= profile.r_t
    return tuple(jnp.where(inside, q, 0.0) for q in out)


def density_x(profile, r, order: int = 2):
    """Unnormalized ``(rho, d rho/dx[, d^2 rho/dx^2])`` with ``x = r^2`` at radii ``r``.

    ``rho(0) = 1``; zero beyond a component's own extent. Closed forms for Plummer
    and EFF; King from its Poisson solution (see :func:`_king_x`). ``order`` 1
    returns the first two only (cheaper for King).
    """
    r = jnp.asarray(r)
    if isinstance(profile, PlummerProfile):
        a2 = profile.a**2
        base = 1.0 + r**2 / a2
        out = (base**-2.5, -2.5 / a2 * base**-3.5, 8.75 / a2**2 * base**-4.5)
        return out[: max(order, 1) + 1]
    if isinstance(profile, EFFProfile):
        a2, h = profile.a**2, profile.gamma / 2.0
        base = 1.0 + r**2 / a2
        out = (
            base**-h,
            -h / a2 * base ** (-h - 1.0),
            h * (h + 1.0) / a2**2 * base ** (-h - 2.0),
        )
        inside = r <= profile.r_t
        return tuple(jnp.where(inside, q, 0.0) for q in out[: max(order, 1) + 1])
    if isinstance(profile, KingProfile):
        return _king_x(profile, r, max(order, 1))
    raise TypeError(
        f"Engine B does not support {type(profile).__name__}; supported density "
        f"components are: {_SUPPORTED}."
    )


def _rho(profile, r):
    return density_x(profile, r, order=1)[0]


# =============================================================================
# The shared solve
# =============================================================================


def _rhs(profiles, r):
    """``d/dr`` of ``(m_hat_j, n_hat_j, q_hat_j) = 4 pi int rho_hat_j (r^2, r, r^4) dr``."""
    rho = jnp.stack([_rho(p, r) for p in profiles])
    c = 4.0 * jnp.pi * rho
    return jnp.concatenate([c * r**2, c * r, c * r**4])


def _rhs_tail(profiles, z, r_s):
    """``d/dz`` of the tails ``(T_m, T_n)_j = 4 pi int_r^inf rho_hat_j (s^2, s) ds`` at
    ``z = r_s/r``: ``4 pi rho r^4/r_s`` and ``4 pi rho r^3/r_s`` (``|dr/dz| = r^2/r_s``).

    At ``z = 0`` (``r = inf``) both are zero for a density ``o(r^-4)``, the condition
    of the untruncated domain. The products are formed one factor of ``r`` at a time
    from ``rho``, so an underflowed density gives 0, never ``0 * inf``.
    """
    pos = z > 0.0
    r = r_s / jnp.where(pos, z, 1.0)
    rho = jnp.stack([_rho(p, r) for p in profiles])
    c3 = 4.0 * jnp.pi * (((rho * r) * r) * r) / r_s
    return jnp.where(pos, jnp.concatenate([c3 * r, c3]), 0.0)


@jax.custom_jvp
def _dense(solution, r, r_s, profiles):
    """Dense state at ``r`` (the solve runs in ``u = r/r_s``); its ``r``-derivative
    is the exact integrand."""
    return solution.evaluate(r / r_s)


@_dense.defjvp
def _dense_jvp(primals, tangents):
    solution, r, r_s, profiles = primals
    d_solution, d_r, d_rs, _ = tangents
    # The stored solution is a function of u = r / r_s: the solution tangent is taken
    # at fixed u, and the shift of u (through r and r_s) by the exact integrand
    # dy/dr, never by differentiating the interpolant in time.
    y, dy = jax.jvp(lambda s: s.evaluate(r / r_s), (solution,), (d_solution,))
    return y, dy + _rhs(profiles, r) * (d_r - (r / r_s) * d_rs)


@jax.custom_jvp
def _dense_tail(solution, r, r_s, profiles):
    """Tail state at ``r >= r_s`` (the solve runs in ``z = r_s/r``; ``r = inf`` is
    ``z = 0``); its ``z``-derivative is the exact integrand."""
    return solution.evaluate(r_s / r)


@_dense_tail.defjvp
def _dense_tail_jvp(primals, tangents):
    solution, r, r_s, profiles = primals
    d_solution, d_r, d_rs, _ = tangents
    z = r_s / r
    # Solution tangent at fixed z, plus the shift of z = r_s/r by the exact
    # integrand: dz = (d_rs - z d_r)/r, which is 0 at r = inf.
    y, dy = jax.jvp(lambda s: s.evaluate(z), (solution,), (d_solution,))
    fin = jnp.isfinite(r)
    dz = jnp.where(fin, (d_rs - z * d_r) / jnp.where(fin, r, 1.0), 0.0)
    return y, dy + _rhs_tail(profiles, z, r_s) * dz


class SharedPoissonSolution(eqx.Module):
    """Continuous shared potential of mass-normalized prescribed components.

    ``rho_j = w_j rho_hat_j`` with ``w_j = f_j / m_hat_j(r_t)``, so each component
    holds its mass fraction ``f_j`` inside ``r_t`` and the total mass is 1 (``G = 1``).
    ``Psi(r) = M(r)/r - 1/r_t + int_r^{r_t} 4 pi rho s ds`` is the relative
    potential, zero at ``r_t``. ``r_t = inf`` (``infinite``) is the untruncated
    cluster (module docstring): ``Psi = M/r + int_r^inf 4 pi rho s ds``.

    Attributes:
        profiles: the prescribed component profiles.
        mass_fractions: ``f_j``, summing to 1.
        r_t: the cluster radius.
        r_s: the matching radius of the centre quadrature and the ODE solve.
        solution: dense solution of ``(m_hat_j, n_hat_j, q_hat_j)`` on ``[r_s, r_t]``;
            on the untruncated domain, of the tails ``(T_m, T_n)`` in ``z = r_s/r``.
        m_t, n_t, q_t: those integrals at ``r_t`` (``q_t = inf`` when untruncated).
        infinite: static; ``True`` for ``r_t = inf``.
    """

    profiles: tuple
    mass_fractions: Float[Array, " n_comp"]
    r_t: Float[Array, ""]
    r_s: Float[Array, ""]
    solution: diffrax.Solution
    m_t: Float[Array, " n_comp"]
    n_t: Float[Array, " n_comp"]
    q_t: Float[Array, " n_comp"]
    core: Float[Array, "3 n_comp n_core"]
    king_wyy: Float[Array, "n_comp n_core"]
    core_error: Float[Array, ""]
    infinite: bool = eqx.field(static=True)

    def __init__(self, profiles, mass_fractions, r_t):
        self.profiles = tuple(profiles)
        self.mass_fractions = jnp.asarray(mass_fractions, dtype=jnp.float64)
        self.infinite = _is_infinite(r_t)  # on the caller's value: see _is_infinite
        self.r_t = jnp.asarray(r_t, dtype=jnp.float64)
        self.r_s = jnp.minimum(
            jnp.min(jnp.stack([component_scale(p) for p in self.profiles])), self.r_t
        )
        r_s = self.r_s
        J = len(self.profiles)
        core_m = self._gl(r_s, 2) * r_s**3
        core_n = self._gl(r_s, 1) * r_s**2
        edges = [
            e for e in (component_extent(p) for p in self.profiles) if e is not None
        ]
        profs = self.profiles
        if self.infinite:
            bad = [
                type(p).__name__
                for p in self.profiles
                if not isinstance(p, PlummerProfile)
            ]
            if bad:
                raise ValueError(
                    "An untruncated Engine B cluster (r_t = inf) needs components with "
                    "finite mass and rho = o(r^-4) at large r; of the supported "
                    f"families that is PlummerProfile, not {', '.join(bad)}."
                )
            # Tails in z = r_s/r from z = 0 (r = inf) to z = 1 (r = r_s).
            self.solution = diffrax.diffeqsolve(
                diffrax.ODETerm(lambda z, y, args: _rhs_tail(profs, z, r_s)),
                diffrax.Tsit5(),
                t0=0.0,
                t1=1.0,
                dt0=None,
                y0=jnp.zeros(2 * J, dtype=jnp.float64),
                saveat=diffrax.SaveAt(t1=True, dense=True),
                stepsize_controller=diffrax.PIDController(rtol=_RTOL, atol=_ATOL),
                adjoint=diffrax.DirectAdjoint(),
                max_steps=_MAX_STEPS,
            )
            tail_s = self.solution.ys[-1]
            self.m_t = core_m + tail_s[:J]
            self.n_t = core_n + tail_s[J:]
            self.q_t = jnp.full((J,), jnp.inf, dtype=jnp.float64)
        else:
            y0 = jnp.concatenate([core_m, core_n, self._gl(r_s, 4) * r_s**5])
            controller = diffrax.PIDController(
                rtol=_RTOL,
                atol=_ATOL,
                jump_ts=jnp.stack(edges) / r_s if edges else None,
            )
            # Integrate in u = r / r_s so the solve is independent of the length
            # unit (diffrax's first-step rule compares |f|/|y|, an inverse length,
            # with absolute thresholds).
            self.solution = diffrax.diffeqsolve(
                diffrax.ODETerm(lambda u, y, args: r_s * _rhs(profs, r_s * u)),
                diffrax.Tsit5(),
                t0=1.0,
                t1=self.r_t / r_s,
                dt0=None,
                y0=y0,
                saveat=diffrax.SaveAt(t1=True, dense=True),
                stepsize_controller=controller,
                adjoint=diffrax.DirectAdjoint(),
                max_steps=_MAX_STEPS,
            )
            y_t = self.solution.ys[-1]
            self.m_t, self.n_t, self.q_t = y_t[:J], y_t[J : 2 * J], y_t[2 * J :]

        # Core representations on r < r_s (Chebyshev in y = (r/r_s)^2), built once
        # from the Gauss-Legendre integrals: m_hat/r^3, n_hat/r^2 and 4 pi K_hat/r^5;
        # and each King component's W_yy on xi < 1.
        r_core = r_s * jnp.sqrt(jnp.asarray(_Y_CORE))
        values = jnp.stack(
            [
                self._gl(r_core, 2),
                self._gl(r_core, 1),
                self._gl(r_core, 4, lambda p, x: density_x(p, x, order=1)[1]),
            ]
        )
        self.core = chebyshev_coefficients(values)
        rows = []
        for p in self.profiles:
            if isinstance(p, KingProfile):
                xi = jnp.sqrt(jnp.asarray(_Y_CORE))
                rho0 = king_lowered_maxwellian_density(p.W0)
                s = jnp.asarray(_S)
                Wn, Wyn = _king_W_Wy(p, xi[:, None] * s)
                rho_yn = (_king_drho_dW(Wn) / rho0) * Wyn
                rows.append(
                    chebyshev_coefficients(
                        -4.5 * jnp.sum(jnp.asarray(_WS) * rho_yn * s**4, axis=-1)
                    )
                )
            else:
                rows.append(jnp.zeros(_N_CORE))
        self.king_wyy = jnp.stack(rows)
        scale = jnp.maximum(
            jnp.max(jnp.abs(self.core), axis=-1, keepdims=True), jnp.finfo(float).tiny
        )
        self.core_error = jnp.max(jnp.abs(self.core[..., -2:]) / scale)

    # ---------------------------------------------------------------- helpers

    @property
    def n_comp(self) -> int:
        return len(self.profiles)

    @property
    def weights(self) -> Float[Array, " n_comp"]:
        """``w_j = f_j / m_hat_j(r_t)``: ``rho_j = w_j rho_hat_j``."""
        return self.mass_fractions / self.m_t

    def _gl(self, r, power, fn=_rho):
        """``4 pi int_0^1 fn(r s) s^power ds`` per component: shape ``(J,) + r.shape``."""
        r = jnp.asarray(r)
        s = jnp.asarray(_S)
        x = r[..., None] * s
        return jnp.stack(
            [
                4.0 * jnp.pi * jnp.sum(jnp.asarray(_WS) * fn(p, x) * s**power, axis=-1)
                for p in self.profiles
            ]
        )

    def _core(self, k, rs):
        """Core function ``k`` (0: m_hat/r^3, 1: n_hat/r^2, 2: 4 pi K_hat/r^5) per
        component at ``rs <= r_s``: shape ``(J,) + rs.shape``."""
        x = 2.0 * (rs / self.r_s) ** 2 - 1.0
        return chebyshev_evaluate(self.core[k][(slice(None),) + (None,) * x.ndim], x)

    def component_x(self, j: int, r, order: int = 2):
        """Unnormalized ``(rho_hat_j, d rho_hat_j/dx[, d^2 rho_hat_j/dx^2])`` at ``r``
        (King cores from the stored representation)."""
        p = self.profiles[j]
        if isinstance(p, KingProfile):
            return _king_x(p, jnp.asarray(r), max(order, 1), wyy_core=self.king_wyy[j])
        return density_x(p, r, order)

    def _state(self, r):
        """Dense state at ``r`` clipped to ``[r_s, r_t]``: shape ``r.shape + (3J,)``
        (untruncated domain: the tails ``(T_m, T_n)``, ``2J``)."""
        rr = jnp.clip(jnp.asarray(r, dtype=jnp.float64), self.r_s, self.r_t)
        dense = _dense_tail if self.infinite else _dense
        flat = jax.vmap(lambda q: dense(self.solution, q, self.r_s, self.profiles))(
            rr.reshape(-1)
        )
        return flat.reshape(rr.shape + flat.shape[-1:])

    def _outer(self, rl):
        """``(m_hat_j(r), 4 pi int_r^{r_t} rho_hat_j s ds)`` at ``r >= r_s``."""
        J = self.n_comp
        y = self._state(rl)
        if self.infinite:
            return self.m_t - y[..., :J], y[..., J:]
        return y[..., :J], self.n_t - y[..., J : 2 * J]

    def _split(self, r):
        r = jnp.asarray(r, dtype=jnp.float64)
        small = r < self.r_s
        return r, small, jnp.where(small, r, self.r_s), jnp.where(small, self.r_s, r)

    # ---------------------------------------------------------------- masses

    def component_mass(self, r) -> Float[Array, "... n_comp"]:
        """``M_j(<r)``, each component normalized to its mass fraction (``r <= r_t``)."""
        r, small, rs, rl = self._split(r)
        inner = jnp.moveaxis(self._core(0, rs), 0, -1) * rs[..., None] ** 3
        outer = self._outer(rl)[0]
        m_hat = jnp.where(small[..., None], inner, outer)
        beyond = r[..., None] >= self.r_t
        return jnp.where(beyond, self.mass_fractions, self.weights * m_hat)

    def component_cdf(self, r) -> Float[Array, "... n_comp"]:
        """Radial CDF of each component, ``M_j(<r)/f_j``."""
        return self.component_mass(r) / self.mass_fractions

    def component_r2(self) -> Float[Array, " n_comp"]:
        """Exact ``<r^2>`` of each component's mass distribution (finite domain)."""
        if self.infinite:
            raise ValueError(
                "<r^2> diverges for an untruncated component (Plummer: rho r^4 ~ 1/r "
                "at large r); r^2 moments are not defined on the r_t = inf domain."
            )
        return self.q_t / self.m_t

    def component_density(self, r) -> Float[Array, "... n_comp"]:
        """``rho_j(r)``, mass-normalized."""
        r = jnp.asarray(r, dtype=jnp.float64)
        rho = jnp.stack([_rho(p, r) for p in self.profiles], axis=-1)
        return self.weights * rho

    # ---------------------------------------------------------------- potential

    def potential_and_mass(self, r):
        """``(Psi(r), M(<r))`` for ``0 <= r <= r_t`` (what a root solve needs)."""
        r, small, rs, rl = self._split(r)
        w = self.weights
        m3_in = jnp.tensordot(w, self._core(0, rs), 1)  # M / r^3
        n_in = jnp.tensordot(w, self._core(1, rs), 1) * rs**2
        m_hat, tail_hat = self._outer(rl)
        m_out = m_hat @ w
        M = jnp.where(small, m3_in * r**3, m_out)
        M_over_r = jnp.where(small, m3_in * r**2, m_out / rl)
        tail = jnp.where(small, self.n_t @ w - n_in, tail_hat @ w)
        edge = 0.0 if self.infinite else 1.0 / self.r_t
        Psi = M_over_r - edge + tail
        return Psi, M

    def potential(self, r):
        """Relative potential ``Psi(r) >= 0`` (zero at and beyond ``r_t``)."""
        r = jnp.asarray(r, dtype=jnp.float64)
        Psi, _ = self.potential_and_mass(jnp.minimum(r, self.r_t))
        return jnp.where(r >= self.r_t, 0.0, Psi)

    @property
    def Psi0(self) -> Float[Array, ""]:
        """Central relative potential."""
        return self.potential(jnp.zeros(()))

    def dPsi_dr(self, r):
        """``dPsi/dr = -M(<r)/r^2`` (0 at the centre)."""
        r, small, rs, rl = self._split(r)
        m3_in = jnp.tensordot(self.weights, self._core(0, rs), 1)
        m_out = self._outer(rl)[0] @ self.weights
        return -jnp.where(small, m3_in * r, m_out / rl**2)

    def x_derivatives(self, r):
        """``(dPsi/dx, d^2Psi/dx^2)`` with ``x = r^2``: ``-M/(2 r^3)`` and
        ``-2 pi K/r^5``, ``K = int_0^r rho_x s^4 ds = (4 pi rho r^3 - 3 M)/(8 pi)``;
        both finite at the centre."""
        r, small, rs, rl = self._split(r)
        w = self.weights
        m3_in = jnp.tensordot(w, self._core(0, rs), 1)
        k5_in = jnp.tensordot(w, self._core(2, rs), 1) / (4.0 * jnp.pi)
        m_out = self._outer(rl)[0] @ w
        rho_out = jnp.tensordot(w, jnp.stack([_rho(p, rl) for p in self.profiles]), 1)
        m3_out = m_out / rl**3
        k5_out = (4.0 * jnp.pi * rho_out - 3.0 * m3_out) / (8.0 * jnp.pi * rl**2)
        m3 = jnp.where(small, m3_in, m3_out)
        k5 = jnp.where(small, k5_in, k5_out)
        return -0.5 * m3, -2.0 * jnp.pi * k5

    def radius_of_potential(self, Psi):
        """Certified inverse ``r(Psi)`` of the decreasing potential on ``[0, r_t]``.

        Solved in ``x = r^2``: near the centre ``Psi = Psi0 - (2 pi/3) rho_c r^2 +
        O(r^4)``, so ``dPsi/dr`` vanishes there and an inversion in ``r`` cannot
        resolve ``Psi`` within a few ulp of ``Psi0``, while ``dPsi/dx = -M/(2 r^3)``
        tends to ``-(2 pi/3) rho_c``, finite and nonzero, and the centre is a
        regular point. ``Psi >= Psi0`` is the centre exactly, and ``Psi = 0`` the
        tidal radius exactly, by the boundary condition (so ``r_t``'s own
        derivative is carried; the raw sum ``M/r - 1/r_t + ...`` can round to one
        unit above zero there, which would leave ``Psi = 0`` unbracketed).

        Untruncated domain: solved in ``s = r_s/sqrt(r_s^2 + r^2)`` on ``[0, 1]``,
        ``x = r_s^2 (1 - s)(1 + s)/s^2``, for ``Psi(s)/Psi0 = Psi/Psi0``. ``Psi`` is
        linear in ``1 - s`` at the centre and in ``s`` at infinity (``Psi -> M/r``,
        ``s -> r_s/r``), so both ends are regular points and a small ``Psi`` keeps
        its relative precision; ``Psi = 0`` is ``r = inf`` exactly.
        """
        if self.infinite:
            return self._radius_of_potential_untruncated(Psi)
        Psi0 = self.Psi0

        def radius(x):
            # sqrt with its derivative taken only where it exists (x > 0); x = 0
            # is the centre, returned exactly.
            pos = x > 0.0
            return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)

        # Psi0 travels in params: the implicit derivative must see its dependence.
        def cdf(x, params):
            sol, P0 = params
            return 1.0 - sol.potential(radius(x)) / P0

        def pdf(x, params):
            sol, P0 = params
            return -sol.x_derivatives(radius(x))[0] / P0

        u = 1.0 - jnp.asarray(Psi) / Psi0
        centre = u <= 0.0
        edge = u == 1.0
        x = certified_ppf(
            cdf,
            (self, Psi0),
            jnp.where(centre | edge, 0.5, u),
            0.0,
            self.r_t**2,
            pdf=pdf,
        )
        return jnp.where(centre, 0.0, jnp.where(edge, self.r_t, radius(x)))

    def _radius_of_potential_untruncated(self, Psi):
        Psi0 = self.Psi0

        def x_of(s, sol):
            pos = s > 0.0
            ss = jnp.where(pos, s, 1.0)
            return jnp.where(pos, sol.r_s**2 * (1.0 - ss) * (1.0 + ss) / ss**2, jnp.inf)

        def radius(x):
            pos = x > 0.0
            return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)

        def cdf(s, params):
            sol, P0 = params
            return sol.potential(radius(x_of(s, sol))) / P0

        def pdf(s, params):
            # dPsi/ds = (M/r^3) (r_s^2 + r^2)^{3/2}/r_s, written per end so that
            # neither r = 0 nor r = inf forms 0 * inf: M/r^3 is finite at the centre,
            # M (1 + r_s^2/r^2)^{3/2} at infinity.
            sol, P0 = params
            r = radius(x_of(s, sol))
            Psi_r, M = sol.potential_and_mass(r)
            far = r > sol.r_s
            rf = jnp.where(far, r, sol.r_s)
            rn = jnp.where(far, sol.r_s, r)
            outer = M * (1.0 + (sol.r_s / rf) ** 2) ** 1.5 / sol.r_s
            inner = (
                -2.0 * sol.x_derivatives(rn)[0] * (sol.r_s**2 + rn**2) ** 1.5 / sol.r_s
            )
            return jnp.where(far, outer, inner) / P0

        u = jnp.asarray(Psi, dtype=jnp.float64) / Psi0
        centre = u >= 1.0
        edge = u <= 0.0
        s = certified_ppf(
            cdf,
            (self, Psi0),
            jnp.where(centre | edge, 0.5, u),
            0.0,
            1.0,
            pdf=pdf,
        )
        return jnp.where(centre, 0.0, jnp.where(edge, jnp.inf, radius(x_of(s, self))))


__all__ = [
    "SharedPoissonSolution",
    "component_extent",
    "component_scale",
    "density_x",
]
