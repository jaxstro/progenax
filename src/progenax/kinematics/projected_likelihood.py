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

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx

from progenax.numerics import chebyshev_coefficients, chebyshev_lobatto

__all__ = [
    "sight_line_nodes",
    "sight_line_nodes_from",
    "projected_log_density",
    "projected_log_density_from",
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
_LADDER = (24, 48, 96, 192, 384, 768, 1536)

#: Newton tolerance on a crossing, in the mapped coordinate x (order one)
_ROOT_TOL = 1e-14


def sight_line_nodes(
    state, j, R, s, *, n_cheb: int = 64, rtol: float = 1e-8, start=None
):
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
        start: the result of a previous call for the same stars and population at
            a nearby parameter point: its stretch ends start Newton's method, and
            only stars whose crossing count no longer matches the sign changes of
            ``Q`` on the Chebyshev nodes get the full root search.
        rtol: relative accuracy of each star's line-of-sight integral. Each star
            takes the first level of ``_LADDER`` (nodes per stretch) whose integral
            agrees with the next level's to ``rtol`` and keeps the finer of the two.
            The model itself is accurate to about 1e-10 (the DF's inversion error;
            a few sight lines stall there), and a likelihood over ``N`` stars moves
            by at most ``N rtol``: 1e-8 keeps that below 1e-3 for 1e5 stars.

    Returns:
        ``dict(star, z, w, n_pieces, cheb_error, levels)``: one flat list of nodes
        over all stars (``star`` the star each belongs to, ``z`` and ``w`` its
        position and weight), padded with zero-weight nodes to a bucket length so
        that a compiled likelihood is reused from one parameter point and data set
        to the next. ``n_pieces`` is each star's number of bound stretches;
        ``cheb_error`` the largest ratio of the last two Chebyshev coefficients of
        ``Q`` to the series' largest, over the anisotropic sight lines; ``levels``
        the nodes per stretch each star uses. A star with no bound stretch has no
        nodes (its density is zero).
    """
    return sight_line_nodes_from(
        state.potential,
        state.component_df(j),
        state.r_a_j[j],
        R,
        s,
        n_cheb=n_cheb,
        rtol=rtol,
        start=start,
    )


def sight_line_nodes_from(
    pot, df, r_a, R, s, *, n_cheb: int = 64, rtol: float = 1e-8, start=None
):
    """:func:`sight_line_nodes` from the potential, the population's DF and its
    anisotropy radius, e.g. built once by a compiled function: building them
    eagerly costs far more than the node pass itself."""
    if not pot.infinite:
        raise ValueError(
            "sight_line_nodes needs the untruncated Engine B domain (r_t = inf): a "
            "truncated component's DF does not vanish at its escape energy."
        )
    if float(df.slope) != 0.0:
        raise ValueError("the population's DF has a boundary term at escape")
    r_a_j = jax.lax.stop_gradient(jnp.asarray(r_a))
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
        def polished(x0, rows):
            ii, kk = np.nonzero(np.isfinite(x0))
            if ii.size:
                # padded to a bucket length (repeating the first candidate) so the
                # compiled Newton solve is reused as the candidate count changes
                idx = np.concatenate(
                    [np.arange(ii.size), np.zeros(_bucket(ii.size) - ii.size, int)]
                )
                rr = rows[ii][idx]
                x0[ii, kk] = np.asarray(
                    _polish(
                        pot,
                        r_a_j,
                        jnp.asarray(x0[ii, kk][idx]),
                        jnp.asarray(R[rr]),
                        jnp.asarray(s[rr]),
                        jnp.asarray(w_scale[rr]),
                        jnp.asarray(Ac[rr]),
                    )
                )[: ii.size]
            return x0

        def search(rows):
            roots = _colleague_roots(c[rows])  # (n, n_cheb)
            return polished(
                np.where(np.abs(roots.real) < 1.0, roots.real, np.nan), rows
            )

        if start is None:
            cand = search(np.arange(N))
        else:
            # warm start (a Fisher step moves the parameters by a fraction of a
            # standard error): polish the previous crossings, mapped to this
            # point's coordinate; a star whose number of crossings differs from the
            # sign changes of Q on the Chebyshev nodes gets the full search
            ez = start["ends_z"]
            x_prev = np.arcsinh(ez / w_scale[:, None]) / Ac[:, None]
            x_prev = np.where(np.abs(x_prev) < 1.0, x_prev, np.nan)
            cand = polished(x_prev, np.arange(N))
            xs = np.sort(cand, axis=1)
            distinct = np.isfinite(xs) & ~np.concatenate(
                [np.zeros((N, 1), bool), np.diff(xs, axis=1) <= 8.0 * _ROOT_TOL], axis=1
            )
            pos_n = Qn > 0.0
            changes = np.sum(pos_n[:, 1:] != pos_n[:, :-1], axis=1)
            redo = np.nonzero(distinct.sum(axis=1) != changes)[0]
            if redo.size:
                full = search(redo)
                width = max(cand.shape[1], full.shape[1])
                cand = np.pad(
                    cand, ((0, 0), (0, width - cand.shape[1])), constant_values=np.nan
                )
                cand[redo] = np.nan
                cand[redo, : full.shape[1]] = full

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

    def nodes(n_gl, rows):
        # Gauss-Legendre in u, clustered at both ends of each piece, in the star's
        # mapped coordinate: x = x_a + (x_b - x_a)(1 - cos(pi u))/2 (so a square-root
        # or Q^{3/2} end becomes smooth in u), then z = w sinh(A x), which resolves
        # the potential's core (scale w) and its tail out to z_E on the same nodes
        u, wu = np.polynomial.legendre.leggauss(n_gl)
        u, wu = (u + 1.0) / 2.0, wu / 2.0
        a, b = lo[rows][..., None], hi[rows][..., None]
        x = a + (b - a) * (1.0 - np.cos(np.pi * u)) / 2.0
        dx = (b - a) * np.pi * np.sin(np.pi * u) / 2.0 * wu
        z = np.where(used[rows], wc[rows] * np.sinh(Ab[rows] * x), 0.0)
        w = np.where(used[rows], dx * wc[rows] * Ab[rows] * np.cosh(Ab[rows] * x), 0.0)
        return z, w

    def integral(k, rows):
        # rows padded to a bucket length (repeating the first) so the compiled
        # integral is reused as the number of unconverged stars shrinks
        idx = np.concatenate([rows, np.full(_bucket(rows.size) - rows.size, rows[0])])
        z, w = nodes(_LADDER[k], idx)
        out = _integral_compiled(
            pot,
            df,
            r_a_j,
            jnp.asarray(R[idx]),
            jnp.asarray(s[idx]),
            jnp.asarray(z),
            jnp.asarray(w),
        )
        return np.asarray(out)[: rows.size]

    # Progressive refinement: each star climbs the ladder (doubling the nodes per
    # stretch) until two successive levels agree to rtol; only the stars not yet
    # converged are evaluated at the next level, and the finer of the agreeing pair
    # is kept.
    L = len(_LADDER)
    values = np.full((L, N), np.nan)
    level = np.full(N, -1)
    everyone = np.arange(N)
    values[0] = integral(0, everyone)
    values[1] = integral(1, everyone)

    def climb(k, rows):
        ok = np.abs(values[k - 1, rows] - values[k, rows]) <= rtol * np.abs(
            values[k, rows]
        )
        level[rows[ok]] = k
        rest = rows[~ok]
        if rest.size and k + 1 < L:
            values[k + 1, rest] = integral(k + 1, rest)
            climb(k + 1, rest)

    climb(1, everyone)
    if np.any(level < 0):
        miss = np.nonzero(level < 0)[0]
        rel = np.abs(np.diff(values[:, miss], axis=0)) / np.abs(values[1:, miss])
        detail = "; ".join(
            f"star {i}: R = {R[i]:.4g}, |s| = {np.sqrt(s2[i]):.4g}, z_E = {zE[i]:.4g}, "
            f"stretches {n_pieces[i]}, successive differences "
            + " ".join(f"{x:.1e}" for x in rel[:, k])
            for k, i in enumerate(miss[:3])
        )
        raise ValueError(
            f"{miss.size} sight lines did not converge to rtol = {rtol:g} with "
            f"{_LADDER[-1]} nodes per stretch ({detail})"
        )
    # one flat node list over all stars (each at its own level), padded with
    # zero-weight nodes to a bucket length, so that a likelihood compiled for one
    # data set and parameter point serves the next unless the bucket changes
    ladder = {
        k: (np.nonzero(level == k)[0],) for k in range(1, L) if np.any(level == k)
    }
    parts = [
        (np.broadcast_to(rows[:, None, None], zw[0].shape), zw[0], zw[1])
        for rows, zw in (
            (ladder[k][0], nodes(_LADDER[k], ladder[k][0])) for k in sorted(ladder)
        )
    ]
    star, z, w = (np.concatenate([p[i].ravel() for p in parts]) for i in range(3))
    live = w > 0.0
    star, z, w = star[live], z[live], w[live]
    T = _bucket(star.size)
    pad = T - star.size
    return dict(
        star=np.concatenate([star, np.zeros(pad, int)]),
        z=np.concatenate([z, np.zeros(pad)]),
        w=np.concatenate([w, np.zeros(pad)]),
        n_pieces=n_pieces,
        # interior stretch ends in z (NaN at the domain ends +-z_E and in unused
        # slots): the start of the next node pass at a nearby parameter point
        ends_z=np.where(
            (np.abs(np.stack([lo, hi], axis=2)) < 1.0) & used,
            w_scale[:, None, None]
            * np.sinh(Ac[:, None, None] * np.stack([lo, hi], axis=2)),
            np.nan,
        ).reshape(N, -1),
        warm_redone=redo.size if start is not None and np.isfinite(r_a) else None,
        cheb_error=cheb_error,
        levels=np.asarray(_LADDER)[level],
    )


def _bucket(n):
    """The smallest of 2^k (1, 5/4, 3/2, 7/4) at or above n (at most 25% padding)."""
    k = max(int(np.ceil(np.log2(max(n, 1)))) - 1, 0)
    return int(min(m * 2**k for m in (1.0, 1.25, 1.5, 1.75, 2.0) if m * 2**k >= n))


def _integral_flat(pot, df, r_a, R, s, star, z, w):
    """``int f_j(Q) dz`` per star from a flat node list (star index, z, weight)."""
    Q = _Q(pot, R[star][:, None], s[star], z[:, None], r_a)[:, 0]
    pos = Q > 0.0
    Qs = jnp.where(pos, Q, 1.0)
    f = jnp.where(pos, df.F(Qs) / jnp.sqrt(Qs), 0.0)
    return jax.ops.segment_sum(f * w, star, num_segments=R.shape[0])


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
    return projected_log_density_from(
        state.potential,
        state.component_df(j),
        state.r_a_j[j],
        state.potential.mass_fractions[j],
        R,
        s,
        nodes,
    )


def projected_log_density_from(pot, df, r_a, m_j, R, s, nodes):
    """:func:`projected_log_density` from the potential, population ``j``'s DF, its
    anisotropy radius and mass fraction. Building these is the costly, data-free
    part of a likelihood: computing them (and their tangents) apart from the
    per-star sum keeps the compiled per-star part small."""
    R = jnp.asarray(R)
    s = jnp.asarray(s)
    integral = _integral_flat(
        pot,
        df,
        r_a,
        R,
        s,
        jnp.asarray(nodes["star"]),
        jnp.asarray(nodes["z"]),
        jnp.asarray(nodes["w"]),
    )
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
