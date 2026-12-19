r"""Per-star likelihood of projected phase-space data under an Engine B model.

An observer of a spherical cluster measures, for each star, its projected radius
``R`` and its full velocity: two proper motions (on-sky radial ``v_R`` and
tangential ``v_T``, at a known distance) and the line-of-sight velocity ``v_z``.
The line-of-sight position ``z`` is not measured. For population ``j`` with
distribution function ``f_j(Q)`` (Osipkov-Merritt, ``Q = E - L^2/2 r_a^2``;
isotropic for ``r_a = inf``) in the shared potential, the density of one star in
``(R, v)`` is

.. math::
    p_j(R, \mathbf v) = \frac{2\pi R}{m_j (G M)^{3/2}}
        \int_{Q > 0} f_j\bigl(Q(z)\bigr)\, \mathrm dz, \qquad
    Q(z) = \Psi(r) - \tfrac12 s^2 - \frac{|\mathbf x \times \mathbf s|^2}{2 r_a^2},

with ``r^2 = R^2 + z^2``, ``x = (R, 0, z)``, ``s = v/sqrt(G M)`` and ``m_j`` the
population's mass fraction (so that ``p_j`` integrates to one over ``R`` and
``v``). The azimuth on the sky integrates to ``2 pi`` by spherical symmetry.

The line-of-sight integral runs over the stretch where a star with this velocity
is bound, ``Q > 0``. The distribution functions of untruncated models vanish
there as a power of ``Q`` (``Q^{3/2}`` for an Osipkov-Merritt Plummer), so the
integrand is continuous but not smooth at the ends: with the ends located, an
endpoint-clustered Gauss-Legendre rule (``z - z_a`` proportional to ``u^2``)
turns ``Q^{3/2}`` into ``u^3`` and converges spectrally, for the value and its
parameter derivatives alike. The ends are found once per parameter point, without
differentiation (:func:`sight_line_nodes`). For an isotropic population they are
exact, ``|z| = z_E`` with ``r_E = r(\Psi = s^2/2)``. For an anisotropic one ``Q(z)``
is represented by a Chebyshev series in ``z = w sinh(A x)`` (``w`` the star's own
scale, ``x`` in ``[-1, 1]``); every real root of the series is a candidate end
(colleague-matrix eigenvalues; Boyd 2002, SIAM J. Numer. Anal. 40, 1666), polished
by Newton's method on ``Q`` itself; the pieces where ``Q > 0`` between them are
integrated. The number of nodes per piece is chosen per star to a stated relative
accuracy. Because ``f_j`` vanishes
at the ends, moving them changes the integral only at second order (Leibniz), so
the derivatives of :func:`projected_log_density` at fixed nodes are exact.

Requires distribution functions that vanish at the escape energy (no boundary
term): the untruncated (``r_t = inf``) Engine B domain.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from progenax.numerics import chebyshev_coefficients, chebyshev_lobatto

__all__ = [
    "sight_line_nodes",
    "projected_log_density",
    "mixture_log_likelihood",
]


def _Q(pot, R, s, z, r_a):
    """``Q(z)`` along each sight line (broadcast over trailing ``z`` axes)."""
    r = jnp.sqrt(R**2 + z**2)
    s2 = jnp.sum(s**2, axis=-1)[..., None]
    # |x cross s|^2 for x = (R, 0, z), as a sum of squares: r^2 s^2 - (x.s)^2
    # would cancel for nearly radial orbits far out, and a compiled and an eager
    # evaluation would then disagree on the sign of Q near its zeros
    sR, sT, sz = s[..., 0:1], s[..., 1:2], s[..., 2:3]
    L2 = (z * sR - R * sz) ** 2 + (R**2 + z**2) * sT**2
    aniso = jnp.where(
        jnp.isfinite(r_a), L2 / jnp.where(jnp.isfinite(r_a), r_a, 1.0) ** 2, 0.0
    )
    return pot.potential(r) - 0.5 * s2 - 0.5 * aniso


def _colleague_roots(c):
    """All roots of the Chebyshev series ``sum c_k T_k`` (trailing axis) as the
    eigenvalues of its colleague matrix (Good 1961; Boyd 2002)."""
    n = c.shape[-1] - 1
    lead = c[..., -1:]
    lead = np.where(lead == 0.0, np.finfo(float).tiny, lead)
    C = np.zeros(c.shape[:-1] + (n, n))
    idx = np.arange(n - 1)
    C[..., idx, idx + 1] = 0.5
    C[..., idx + 1, idx] = 0.5
    C[..., 0, 1] = 1.0
    C[..., -1, :] -= c[..., :-1] / (2.0 * lead)
    return np.linalg.eigvals(C)


# Compiled once per shape, with the potential and DF as arguments: the node pass
# runs at every parameter point and must not recompile.
@eqx.filter_jit
def _radius_of(pot, Psi):
    return pot.radius_of_potential(Psi)


@eqx.filter_jit
def _Q_lines(pot, R, s, z, r_a):
    return _Q(pot, R[:, None], s, z, r_a)


@eqx.filter_jit
def _polish(pot, r_a, x_start, R, s, w, A):
    """Newton's method on ``Q(x) = 0`` per candidate; NaN where it fails."""

    def one(x0, RR, ss, ww, aa):
        def fn(x, args):
            z = (ww * jnp.sinh(aa * x))[None, None]
            return _Q(pot, RR, ss[None], z, r_a)[0, 0]

        sol = optx.root_find(
            fn,
            optx.Newton(rtol=_ROOT_TOL, atol=_ROOT_TOL),
            x0,
            max_steps=32,
            throw=False,
        )
        ok = (sol.result == optx.RESULTS.successful) & (jnp.abs(sol.value) < 1.0)
        return jnp.where(ok, sol.value, jnp.nan)

    return jax.vmap(one)(x_start, R, s, w, A)


#: Gauss-Legendre ladder per bound stretch: each star takes the first level whose
#: integral agrees with the next to ``rtol``; past the last, the call raises.
_LADDER = (24, 48, 96, 192, 384)

#: Newton tolerance on a crossing, in the mapped coordinate x (order one)
_ROOT_TOL = 1e-14


def sight_line_nodes(state, j, R, s, *, n_cheb: int = 64, rtol: float = 1e-8):
    """Quadrature nodes and weights in ``z`` for population ``j`` (no derivatives).

    Each sight line is cut where ``Q`` crosses zero, the ends of the bound
    stretches, where the integrand behaves as a power of ``Q`` that the
    endpoint-clustered rule absorbs. Inside a stretch the integrand is smooth to the
    model's own representation error: the DF's piecewise series meets at its panel
    energies with kinks of 1e-11 relative (Plummer), so the rule converges
    spectrally down to about 1e-10 and slowly below; ``rtol`` sits above that.

    Args:
        state: the Engine B state (``model.engine_b``) on the untruncated domain.
        j: population index.
        R: projected radii, shape ``(N,)``, in the model's length unit.
        s: velocities ``(v_R, v_T, v_z)/sqrt(G M)``, shape ``(N, 3)``.
        n_cheb: Chebyshev terms representing ``Q`` along each anisotropic sight
            line (the isotropic ends ``|z| = z_E`` are exact).
        rtol: relative accuracy of each star's line-of-sight integral. Each star
            takes the first level of ``_LADDER`` (nodes per stretch) whose integral
            agrees with the next level's to ``rtol`` and keeps the finer of the two.
            The model itself is accurate to about 1e-10 (the DF's inversion error;
            a few sight lines stall there), and a likelihood over ``N`` stars moves
            by at most ``N rtol``: 1e-8 keeps that below 1e-3 for 1e5 stars.

    Returns:
        ``dict(groups, n_pieces, cheb_error, levels)``. ``groups`` is a tuple of
        ``(index, z, w)``, one per level used: the stars ``index`` and their nodes
        and weights ``(n, K, n_gl)`` (``K`` the largest number of bound stretches; unused
        slots have weight 0). ``cheb_error`` is the largest ratio of the last two
        Chebyshev coefficients of ``Q`` to the series' largest, over the
        anisotropic sight lines; ``levels`` the nodes per stretch each star uses. A
        star with no bound stretch has zero weights (its density is zero).
    """
    pot = state.potential
    if not pot.infinite:
        raise ValueError(
            "sight_line_nodes needs the untruncated Engine B domain (r_t = inf): a "
            "truncated component's DF does not vanish at its escape energy."
        )
    df = state.component_df(j)
    if float(df.slope) != 0.0:
        raise ValueError("population %d's DF has a boundary term at escape" % j)
    r_a_j = jax.lax.stop_gradient(state.r_a_j[j])
    r_a = float(r_a_j)
    Psi0 = float(pot.Psi0)
    R = np.asarray(R, dtype=float)
    s = np.asarray(s, dtype=float)
    N = R.shape[0]
    s2 = np.sum(s**2, axis=1)
    rE = np.asarray(_radius_of(pot, jnp.asarray(np.minimum(s2 / 2, Psi0))))
    zE = np.sqrt(np.maximum(rE**2 - R**2, 0.0))
    w_scale = np.sqrt(R**2 + float(pot.r_s) ** 2)
    A = np.arcsinh(zE / w_scale)
    Ac = np.where(A > 0.0, A, 1.0)
    cheb_error = 0.0

    if not np.isfinite(r_a):
        # Q = E = Psi(r) - s^2/2 vanishes exactly at |z| = z_E, the ends x = +-1
        cand = np.empty((N, 0))
    else:
        xn = chebyshev_lobatto(n_cheb)  # descending
        zn = w_scale[:, None] * np.sinh(A[:, None] * xn[None])
        Qn = np.asarray(
            _Q_lines(pot, jnp.asarray(R), jnp.asarray(s), jnp.asarray(zn), r_a_j)
        )
        c = np.asarray(chebyshev_coefficients(jnp.asarray(Qn)))
        scale = np.max(np.abs(c), axis=1)
        cheb_error = float(np.max(np.max(np.abs(c[:, -2:]), axis=1) / scale))
        # the crossings Q = 0 inside (-1, 1): roots of the series, polished by
        # Newton's method on Q itself; the converged ones are kept (the real part
        # of a complex pair, with no crossing nearby, fails or lands on a real
        # crossing that is found anyway)
        roots = _colleague_roots(c)  # (N, n_cheb)
        x0 = np.where(np.abs(roots.real) < 1.0, roots.real, np.nan)
        ii, kk = np.nonzero(np.isfinite(x0))

        if ii.size:
            x0[ii, kk] = np.asarray(
                _polish(
                    pot,
                    r_a_j,
                    jnp.asarray(x0[ii, kk]),
                    jnp.asarray(R[ii]),
                    jnp.asarray(s[ii]),
                    jnp.asarray(w_scale[ii]),
                    jnp.asarray(Ac[ii]),
                )
            )
        cand = x0

    # pieces: between consecutive cuts, kept where Q > 0 at the midpoint
    pts = np.sort(
        np.concatenate([-np.ones((N, 1)), cand, np.ones((N, 1))], axis=1), axis=1
    )
    pts = np.where(np.isnan(pts), 1.0, pts)
    lo_all, hi_all = pts[:, :-1], pts[:, 1:]
    mid = 0.5 * (lo_all + hi_all)
    zmid = w_scale[:, None] * np.sinh(Ac[:, None] * mid)
    Qm = np.asarray(
        _Q_lines(pot, jnp.asarray(R), jnp.asarray(s), jnp.asarray(zmid), r_a_j)
    )
    keep = (Qm > 0.0) & (zE > 0.0)[:, None]
    # a bound stretch is a maximal run of kept pieces: a cut with Q > 0 on both
    # sides (one crossing reached from two starts, a few ulps apart) is no end
    starts = keep & ~np.concatenate([np.zeros((N, 1), bool), keep[:, :-1]], axis=1)
    stops = keep & ~np.concatenate([keep[:, 1:], np.zeros((N, 1), bool)], axis=1)
    n_pieces = starts.sum(axis=1)
    K = max(int(n_pieces.max()), 1)
    lo = np.zeros((N, K))
    hi = np.zeros((N, K))
    ii, kk = np.nonzero(starts)
    lo[ii, (np.cumsum(starts, axis=1) - 1)[ii, kk]] = lo_all[ii, kk]
    ii, kk = np.nonzero(stops)
    hi[ii, (np.cumsum(stops, axis=1) - 1)[ii, kk]] = hi_all[ii, kk]
    used = (np.arange(K) < n_pieces[:, None])[..., None]
    wc = w_scale[:, None, None]
    Ab = Ac[:, None, None]

    def nodes(n_gl):
        # Gauss-Legendre in u, clustered at both ends of each piece, in the star's
        # mapped coordinate: x = x_a + (x_b - x_a)(1 - cos(pi u))/2 (so a square-root
        # or Q^{3/2} end becomes smooth in u), then z = w sinh(A x), which resolves
        # the potential's core (scale w) and its tail out to z_E on the same nodes
        u, wu = np.polynomial.legendre.leggauss(n_gl)
        u, wu = (u + 1.0) / 2.0, wu / 2.0
        a, b = lo[..., None], hi[..., None]
        x = a + (b - a) * (1.0 - np.cos(np.pi * u)) / 2.0
        dx = (b - a) * np.pi * np.sin(np.pi * u) / 2.0 * wu
        z = np.where(used, wc * np.sinh(Ab * x), 0.0)
        w = np.where(used, dx * wc * Ab * np.cosh(Ab * x), 0.0)
        return z, w

    def integral(RR, ss, zz, ww):
        return _integral_compiled(pot, df, r_a_j, RR, ss, zz, ww)

    ladder = [nodes(n) for n in _LADDER]
    values = np.stack(
        [
            np.asarray(
                integral(jnp.asarray(R), jnp.asarray(s), jnp.asarray(z), jnp.asarray(w))
            )
            for z, w in ladder
        ]
    )  # (L, N)
    agree = np.abs(values[:-1] - values[1:]) <= rtol * np.abs(values[1:])
    if not np.all(np.any(agree, axis=0)):
        bad = int(np.sum(~np.any(agree, axis=0)))
        raise ValueError(
            f"{bad} sight lines did not converge to rtol = {rtol:g} with "
            f"{_LADDER[-1]} nodes per stretch"
        )
    level = np.argmax(agree, axis=0) + 1  # the finer of the first agreeing pair
    groups = tuple(
        (np.nonzero(level == k)[0], ladder[k][0][level == k], ladder[k][1][level == k])
        for k in range(1, len(_LADDER))
        if np.any(level == k)
    )
    return dict(
        groups=groups,
        n_pieces=n_pieces,
        cheb_error=cheb_error,
        levels=np.asarray(_LADDER)[level],
    )


def _integral(state, j, R, s, z, w):
    """``int f_j(Q) dz`` per star at the given nodes."""
    return _integral_with(
        state.potential, state.component_df(j), state.r_a_j[j], R, s, z, w
    )


def _integral_with(pot, df, r_a, R, s, z, w):
    N = R.shape[0]
    zf = jnp.asarray(z).reshape(N, -1)
    Q = _Q(pot, R[:, None], s, zf, r_a)
    pos = Q > 0.0
    Qs = jnp.where(pos, Q, 1.0)
    f = jnp.where(pos, df.F(Qs) / jnp.sqrt(Qs), 0.0)
    return jnp.sum(f * jnp.asarray(w).reshape(N, -1), axis=1)


_integral_compiled = eqx.filter_jit(_integral_with)


def projected_log_density(state, j, R, s, nodes):
    """``ln[2 pi R int f_j(Q) dz / m_j]`` per star at fixed nodes (differentiable).

    The density of ``(R, s)`` with ``s = v/sqrt(G M)``; add ``-1.5 ln(G M)`` for
    velocities in physical units. ``nodes`` from :func:`sight_line_nodes` at the same
    parameters. A star with no bound interval returns ``-inf``.
    """
    R = jnp.asarray(R)
    s = jnp.asarray(s)
    integral = jnp.zeros(R.shape, dtype=jnp.float64)
    parts = [
        (idx, _integral(state, j, R[idx], s[idx], jnp.asarray(z), jnp.asarray(w)))
        for idx, z, w in nodes["groups"]
    ]
    integral = functools.reduce(lambda acc, p: acc.at[p[0]].set(p[1]), parts, integral)
    m_j = state.potential.mass_fractions[j]
    safe = jnp.where(integral > 0.0, integral, 1.0)
    return jnp.where(
        integral > 0.0,
        jnp.log(2.0 * jnp.pi * R) + jnp.log(safe) - jnp.log(m_j),
        -jnp.inf,
    )


def mixture_log_likelihood(log_density, log_number_fraction, log_membership=None):
    """Per-star ``ln sum_j pi_j p_j(R, v) l_ij``.

    Args:
        log_density: ``(J, N)`` from :func:`projected_log_density` (plus the velocity
            Jacobian, if wanted).
        log_number_fraction: ``(J,)`` population number fractions ``ln pi_j``.
        log_membership: ``(N, J)`` per-star membership likelihoods ``ln p(c_i | j)``
            of independent data (colour, stellar mass); ``None`` for none. These are
            likelihoods, not posterior probabilities: the number fractions enter
            once, through ``pi_j``.
    """
    terms = log_density.T + log_number_fraction[None, :]
    if log_membership is not None:
        terms = terms + log_membership
    return jax.scipy.special.logsumexp(terms, axis=1)
