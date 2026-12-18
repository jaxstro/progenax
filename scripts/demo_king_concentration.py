#!/usr/bin/env python
r"""B11 -- King structure and mass from projected star counts and velocities.

What each observable channel of a King cluster measures, and what it cannot:
projected star counts fix the structure (W0, r_c) but carry no information on the
mass; line-of-sight velocities fix the mass, but their own (W0, r_c) ellipse lies
along the same ridge as that of the counts, so adding them barely tightens the
structure.

Physics
-------
A King model (King 1966; the g = 1 limit of LIMEPY, Gieles & Zocchi 2015) is fixed
by W0 (the shape, and r_t/r_c), r_c (the scale) and M (the velocity scale through
the Poisson equation). The projected member density Sigma(R) depends on
(W0, r_c) only. The line-of-sight velocity distribution at R depends on (W0, r_c)
through its shape and on M through its width, sigma_los^2 = (G M / r_c) f(R/r_c; W0).

Data and likelihood
-------------------
Truth: King W0 = 7, r_c = 1 pc, M = 1e5 Msun, 1e4 members (Poisson); footprint
R <= r_t; a known uniform field that is 10% of the stars in the footprint. Counts
in 20 annuli (a disk to 0.05 r_c, then log-spaced to r_t), Poisson with expected
members mu_b plus field beta_b. 500 members chosen at random have line-of-sight
velocities with 1 km/s Gaussian errors; each contributes the error-convolved
projected LOSVD over Sigma at its radius (progenax.sky_projection, exact).
theta = (W0, r_c, ln A, ln M), A the member normalization.

Expected Fisher information: counts, F_c = sum_b dmu_b dmu_b^T / (mu_b + beta_b);
velocities, N_rv * int dR p(R) int dv s s^T L_e(v | R), s = d ln L_e / d theta,
by Gauss-Legendre in R (per count bin) and v (panels over the bulk of the LOSVD,
then panels no wider than the error across the escape speed).
Derivatives are forward mode through the Poisson solve and projections.
The fit is Fisher scoring with the forecast information of the design model, from
a start a few sigma away, stopping when every component of the step is below
1e-6 sigma; its error bars use the information at the estimate.

Gates (exit 0 = all pass):
  * quadrature: every reported sigma (counts only, velocities only, joint)
    changes by < 1e-6 (relative) when every node count doubles, and the LOSVD
    integrates to 1 within 1e-8 at every node radius;
  * the fit converges (step < 1e-6 sigma within 50 iterations);
  * recovery: joint chi^2_4 against the truth below the 0.999 quantile (18.5);
  * the counts carry no information on M: F_c[ln M] below 1e-12 of F_v[ln M].

Run record: the "Retained result" section of
docs/website/60-science-demos/king-concentration.md.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_king_concentration.py
"""

import os
import shutil
import sys
import time

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial.legendre import leggauss

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import KingProfile, KingVelocityDF, sky_projection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/demo_king_concentration.png"
G = STELLAR.G
KMS = 1.0 / STELLAR.velocity_scale_km_s  # pc/Myr per km/s

W0_TRUE, R_C_TRUE, M_TRUE = 7.0, 1.0, 1.0e5
N_MEM, F_FIELD, N_RV, EPS_KMS = 1.0e4, 0.10, 500, 1.0
N_BINS, R_IN_RC = 20, 0.05
N_GL_COUNTS, N_R_VEL, N_V = 8, 5, 8  # nodes per bin (counts, velocities); per v panel
CHUNK_R = 10  # R nodes per evaluation: one compiled shape for every node count
SEED = 0
STEP_TOL, MAX_ITER = 1e-6, 50
CHI2_4_Q999 = 18.467
NAMES = ("W0", "r_c", "ln A", "ln M")


def projection(theta):
    """Forward-mode adjoint: four tangents through the Poisson solve."""
    prof = KingProfile.from_W0_rc(W0=theta[0], r_c=theta[1], adjoint=diffrax.ForwardMode())
    return sky_projection(prof, jnp.exp(theta[3]), G, N=1.0)


def gl(n):
    x, w = leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def nodes_per_bin(edges, n):
    x, w = gl(n)
    lo, hi = edges[:-1], edges[1:]
    return (lo[:, None] + (hi - lo)[:, None] * x).ravel(), ((hi - lo)[:, None] * w).ravel()


def make_counts_model(edges, n_gl=N_GL_COUNTS):
    R, W = (jnp.asarray(a) for a in nodes_per_bin(edges, n_gl))

    def mu(theta):
        S = projection(theta).surface_density(R)[:, 0]
        per_node = jnp.exp(theta[2]) * 2.0 * jnp.pi * R * W * S
        return per_node.reshape(N_BINS, n_gl).sum(axis=1)

    return mu


def counts_fisher(mu, beta, theta):
    th = jnp.asarray(theta)
    m, J = np.asarray(mu(th)), np.asarray(jax.jacfwd(mu)(th))
    return (J.T / (m + beta)) @ J


def velocity_nodes(theta, edges, n_r, n_v):
    """(R, v) nodes and weights: p(R) dR on the count bins; v >= 0 (the
    error-convolved LOSVD is even in v) on four equal panels over [0, v_esc - 6e],
    where it varies on the scale of the dispersion, then 14 equal panels to
    v_esc + 8e, each at most e wide, across the escape speed where the true LOSVD
    ends and the Gaussian error of width e shapes it. ``n_v`` Gauss-Legendre nodes
    per panel. (Measured 2026-12-18: with 8 nodes per panel the LOSVD integrates
    to 1 within 5e-10 at every node radius; 4 nodes on a single panel over the
    bulk gave only 8e-5.)"""
    e = EPS_KMS * KMS
    P = projection(jnp.asarray(theta))
    R, WR = nodes_per_bin(edges, n_r)
    pR = 2.0 * np.pi * R * np.asarray(P.surface_density(jnp.asarray(R)))[:, 0] * WR
    pR /= pR.sum()
    vesc = np.sqrt(2.0 * np.asarray(P.psi(jnp.asarray(R))))
    a = np.maximum(vesc - 6.0 * e, 0.0)
    b = vesc + 8.0 * e
    smooth = a[:, None] * np.linspace(0.0, 1.0, 5)
    edge = a[:, None] + (b - a)[:, None] * np.linspace(0.0, 1.0, 15)[1:]
    pe = np.concatenate([smooth, edge], axis=1)
    x, w = gl(n_v)
    lo, hi = pe[:, :-1], pe[:, 1:]
    V = (lo[:, :, None] + (hi - lo)[:, :, None] * x).reshape(R.size, -1)
    WV = 2.0 * ((hi - lo)[:, :, None] * w).reshape(R.size, -1)
    return R, pR, V, WV


@jax.jit
def _lnLe_and_score(theta, R, V):
    """ln L_e(v | R) and its gradient at every (R, v) node."""
    e = EPS_KMS * KMS

    def lnLe(th):
        P = projection(th)
        dens = P.los_density(V.ravel(), jnp.repeat(R, V.shape[1]), error=e)[:, 0]
        return jnp.log(dens) - jnp.repeat(jnp.log(P.surface_density(R)[:, 0]), V.shape[1])

    return lnLe(theta), jax.jacfwd(lnLe)(theta)


def velocity_fisher(theta, edges, n_r, n_v):
    """Expected information of N_RV velocities, and the worst error in the
    normalization of L_e(v | R) on the nodes."""
    R, pR, V, WV = velocity_nodes(theta, edges, n_r, n_v)
    # evaluate in blocks of CHUNK_R radii x one base set of v nodes, so that every
    # node count reuses one compiled function
    vb = V.shape[1] * N_V // n_v
    th = jnp.asarray(theta)
    lnLe = np.empty(V.shape)
    s = np.empty(V.shape + (4,))
    for i in range(0, R.size, CHUNK_R):
        for j in range(0, V.shape[1], vb):
            a, b = _lnLe_and_score(th, jnp.asarray(R[i:i + CHUNK_R]),
                                   jnp.asarray(V[i:i + CHUNK_R, j:j + vb]))
            lnLe[i:i + CHUNK_R, j:j + vb] = np.asarray(a).reshape(-1, vb)
            s[i:i + CHUNK_R, j:j + vb] = np.asarray(b).reshape(-1, vb, 4)
    lnLe, s = lnLe.ravel(), s.reshape(-1, 4)
    Le = np.exp(lnLe)
    w = (pR[:, None] * WV).ravel() * Le
    norm = (WV.ravel() * Le).reshape(R.size, -1).sum(axis=1)
    return N_RV * (s.T * w) @ s, float(np.max(np.abs(norm - 1.0)))


def los_dispersion(theta, R):
    """sigma_los(R) of the members (no error), by Gauss-Legendre on [0, v_esc]."""
    P = projection(jnp.asarray(theta))
    vesc = np.sqrt(2.0 * np.asarray(P.psi(jnp.asarray(R))))
    x, w = gl(32)
    V, WV = vesc[:, None] * x, vesc[:, None] * w
    f = np.asarray(P.los_density(jnp.asarray(V.ravel()), jnp.asarray(np.repeat(R, 32))))[:, 0]
    S = np.asarray(P.surface_density(jnp.asarray(R)))[:, 0]
    return np.sqrt(2.0 * ((V**2 * WV).ravel() * f).reshape(R.size, 32).sum(axis=1) / S)


def reported_sigmas(Fc, Fv):
    """Every sigma the demo reports: counts only (W0, r_c), velocities only
    (W0, r_c, ln M), joint (all four)."""
    F = Fc + Fv
    return np.concatenate([
        np.sqrt(np.diag(np.linalg.inv(Fc[:3, :3])))[:2],
        np.sqrt(np.diag(np.linalg.inv(Fv[np.ix_([0, 1, 3], [0, 1, 3])]))),
        np.sqrt(np.diag(np.linalg.inv(F))),
    ])


def marginal(F, keep, pair=(0, 1)):
    """Covariance of ``pair`` with the parameters in ``keep`` fitted."""
    C = np.linalg.inv(F[np.ix_(keep, keep)])
    idx = [keep.index(p) for p in pair]
    return C[np.ix_(idx, idx)]


def draw(r_t, edges, beta):
    """Members (positions and velocities from the King DF), field uniform in area
    inside r_t, binned counts; 500 members with velocities plus 1 km/s errors."""
    prof = KingProfile.from_W0_rc(W0=W0_TRUE, r_c=R_C_TRUE)
    df = KingVelocityDF.from_profile(prof)
    rng = np.random.default_rng(SEED)
    kp, kv = jax.random.split(jax.random.PRNGKey(SEED))
    n = int(rng.poisson(N_MEM))
    m = jnp.full(n, M_TRUE / n)  # the velocity scale is set by sum(m) = M
    x = prof.sample_positions(m, kp)
    v = np.asarray(df.sample_velocities(x, m, kv, G))
    x = np.asarray(x)
    R = np.hypot(x[:, 0], x[:, 1])
    n_field = int(rng.poisson(beta.sum()))
    R_field = r_t * np.sqrt(rng.uniform(size=n_field))
    counts = np.histogram(np.concatenate([R, R_field]), bins=edges)[0]
    pick = rng.choice(n, size=N_RV, replace=False)
    v_obs = v[pick, 2] + EPS_KMS * KMS * rng.standard_normal(N_RV)
    return counts, R[pick], v_obs, n, n_field


def make_fit(mu, beta, counts, R_rv, v_rv, F):
    e = EPS_KMS * KMS
    cj, Rj, vj, bj = (jnp.asarray(a, dtype=jnp.float64) for a in (counts, R_rv, v_rv, beta))
    Finv = jnp.asarray(np.linalg.inv(F))
    sig = jnp.sqrt(jnp.diag(Finv))

    def lnL(theta):
        lam = mu(theta) + bj
        l_counts = jnp.sum(cj * jnp.log(lam) - lam)
        P = projection(theta)
        dens = P.los_density(vj, Rj, error=e)[:, 0]
        S = P.surface_density(Rj)[:, 0]
        inside = S > 0.0  # a velocity star beyond the trial r_t has probability 0
        l_star = jnp.log(jnp.where(inside, dens, 1.0)) - jnp.log(jnp.where(inside, S, 1.0))
        return l_counts + jnp.sum(jnp.where(inside, l_star, -jnp.inf))

    @jax.jit
    def fit(theta_start):
        def body(c):
            th, it, _ = c
            step = Finv @ jax.jacfwd(lnL)(th)
            return th + step, it + 1, jnp.max(jnp.abs(step) / sig)

        def cond(c):
            return (c[2] > STEP_TOL) & (c[1] < MAX_ITER)

        return jax.lax.while_loop(cond, body, (theta_start, 0, jnp.inf))

    return fit


def main():
    t0 = time.time()
    print("=" * 78)
    print("KING STRUCTURE AND MASS FROM PROJECTED COUNTS AND VELOCITIES (B11)")
    print("=" * 78)
    theta0 = np.array([W0_TRUE, R_C_TRUE, np.log(N_MEM), np.log(M_TRUE)])
    r_t = float(KingProfile.from_W0_rc(W0=W0_TRUE, r_c=R_C_TRUE).r_t)
    edges = np.concatenate([[0.0], np.geomspace(R_IN_RC * R_C_TRUE, r_t, N_BINS)])
    mu = make_counts_model(edges)
    mu0 = np.asarray(mu(jnp.asarray(theta0)))
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    beta = F_FIELD / (1.0 - F_FIELD) * mu0.sum() * area / area.sum()
    print(
        f"\n  truth: King W0={W0_TRUE}, r_c={R_C_TRUE} pc (r_t={r_t:.2f} pc), "
        f"M={M_TRUE:.0e} Msun; {N_MEM:.0f} members, field {F_FIELD:.0%} "
        f"({beta.sum():.0f} stars); {N_RV} velocities at {EPS_KMS} km/s"
    )

    # forecast per channel, and its quadrature convergence: every node count doubled
    t = time.time()
    Fc = counts_fisher(mu, beta, theta0)
    Fv, vnorm = velocity_fisher(theta0, edges, N_R_VEL, N_V)
    t_forecast = time.time() - t
    t = time.time()
    Fc2 = counts_fisher(make_counts_model(edges, 2 * N_GL_COUNTS), beta, theta0)
    Fv2, vnorm2 = velocity_fisher(theta0, edges, 2 * N_R_VEL, 2 * N_V)
    t_check = time.time() - t
    F = Fc + Fv
    sig = np.sqrt(np.diag(np.linalg.inv(F)))
    quad = float(np.max(np.abs(reported_sigmas(Fc2, Fv2) / reported_sigmas(Fc, Fv) - 1.0)))
    C_c = marginal(Fc, [0, 1, 2])
    C_v = marginal(Fv, [0, 1, 3])
    C_j = marginal(F, [0, 1, 2, 3])
    rho = {k: float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])) for k, C in
           (("counts", C_c), ("velocities", C_v), ("joint", C_j))}
    shrink = float(np.sqrt(np.linalg.det(C_c) / np.linalg.det(C_j)))
    sig_lnM_v = float(np.sqrt(marginal(Fv, [0, 1, 3], (3, 3))[0, 0]))
    m_ratio = abs(Fc[3, 3]) / Fv[3, 3]
    print("\n  forecast (W0, r_c):")
    for k, C in (("counts only", C_c), ("velocities only", C_v), ("counts + velocities", C_j)):
        kk = k.split()[0] if k != "counts + velocities" else "joint"
        print(
            f"    {k:20s} sigma(W0)={np.sqrt(C[0, 0]):.4f}  sigma(r_c)={np.sqrt(C[1, 1]):.4f} pc"
            f"  rho={rho[kk]:+.3f}"
        )
    print(f"    adding the velocities shrinks the (W0, r_c) ellipse area by {100 * (1 - 1 / shrink):.2f}%")
    print(f"    sigma(ln M): velocities only {sig_lnM_v:.4f}, joint {sig[3]:.4f}")
    print(f"  quadrature: doubling every node count changes the sigmas by {quad:.1e}; "
          f"LOSVD normalization error {max(vnorm, vnorm2):.1e}")
    print(f"  (forecast {t_forecast:.0f} s, doubled-node check {t_check:.0f} s)")
    print(f"  counts information on ln M / velocity information: {m_ratio:.1e}")

    # one mock and its fit
    counts, R_rv, v_rv, n_mem, n_field = draw(r_t, edges, beta)
    theta_start = theta0 + np.array([-2.0, 2.0, 1.0, -2.0]) * sig
    t = time.time()
    fit = make_fit(mu, beta, counts, R_rv, v_rv, F)
    th, it, last = fit(jnp.asarray(theta_start))
    t_fit = time.time() - t
    th, it, last = np.asarray(th), int(it), float(last)
    fit_ok = last < STEP_TOL and it < MAX_ITER
    Fh = counts_fisher(mu, beta, th) + velocity_fisher(th, edges, N_R_VEL, N_V)[0]
    sh = np.sqrt(np.diag(np.linalg.inv(Fh)))
    d = th - theta0
    chi2 = float(d @ F @ d)
    print(f"\n  mock: {n_mem} members, {n_field} field stars; fit in {it} scoring steps "
          f"(last step {last:.1e} sigma, {t_fit:.0f} s)")
    for name, t_, h_, s_ in zip(NAMES, theta0, th, sh):
        print(f"    {name:5s} truth {t_:9.4f}  fit {h_:9.4f} +- {s_:.4f}  pull {(h_ - t_) / s_:+.2f}")
    print(f"  joint chi2_4 = {chi2:.2f} (gate < {CHI2_4_Q999})")

    gates = [
        ("quadrature converged (< 1e-6) and LOSVD normalized (< 1e-8)",
         quad < 1e-6 and max(vnorm, vnorm2) < 1e-8),
        ("fit converged", fit_ok),
        ("recovery chi2_4 < 18.5", chi2 < CHI2_4_Q999),
        ("counts carry no information on M", m_ratio < 1e-12),
    ]
    print()
    for name, ok in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_ok = all(ok for _, ok in gates)

    make_figure(edges, counts, beta, R_rv, v_rv, th, sh, r_t, theta0, C_c, C_v, C_j)
    print(f"\n  wall {time.time() - t0:.0f} s")
    print("  KING CONCENTRATION DEMO: ALL PASS" if all_ok else "  KING CONCENTRATION DEMO: FAILED")
    return 0 if all_ok else 1


def make_figure(edges, counts, beta, R_rv, v_rv, th, sh, r_t, theta0, C_c, C_v, C_j):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) projected counts per area and the fitted members + field
    ax = axes[0]
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    cen = np.concatenate([[0.5 * edges[1]], np.sqrt(edges[1:-1] * edges[2:])])
    ax.errorbar(cen, counts / area, yerr=np.sqrt(counts) / area, fmt="o", ms=3,
                color=OI["black"], label="counts (members + field)", zorder=4)
    Rf = np.geomspace(0.5 * edges[1], r_t, 300)
    S = np.exp(th[2]) * np.asarray(projection(jnp.asarray(th)).surface_density(jnp.asarray(Rf)))[:, 0]
    sf = beta.sum() / (np.pi * r_t**2)
    ax.plot(Rf, S + sf, color=OI["vermilion"], lw=1.2, label="fit")
    ax.axhline(sf, color="0.4", ls=":", lw=0.9, label="field (known)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 3e3)
    ax.set_xlabel(r"$R$  [pc]")
    ax.set_ylabel(r"$\Sigma$  [stars pc$^{-2}$]")
    ax.legend(fontsize=6.5, loc="center left")
    panel_label(ax, "(a)", loc="upper right")

    # (b) the 500 velocities and the fitted dispersion profile
    ax = axes[1]
    v_kms = v_rv / KMS
    ax.plot(R_rv, v_kms, ".", ms=2.5, color="0.55", label="500 velocities")
    Rg = np.geomspace(0.05, 0.98 * r_t, 120)
    s_los = los_dispersion(th, Rg) / KMS
    s_err = np.sqrt(s_los**2 + EPS_KMS**2)
    ax.plot(Rg, s_err, color=OI["vermilion"], lw=1.2, label=r"fit $\pm\sigma$ (with error)")
    ax.plot(Rg, -s_err, color=OI["vermilion"], lw=1.2)
    ax.set_xscale("log")
    vmax = 1.1 * np.max(np.abs(v_kms))
    ax.set_ylim(-1.3 * vmax, vmax)
    ax.set_xlabel(r"$R$  [pc]")
    ax.set_ylabel(r"$v_{\rm los}$  [km s$^{-1}$]")
    ax.legend(fontsize=6.5, loc="lower left")
    panel_label(ax, "(b)", loc="upper right")

    # (c) the (W0, r_c) ellipses of the counts and of counts + velocities, and the
    # ridge of the velocity-only ellipse (about 30 times longer, off the panel)
    ax = axes[2]
    t = np.linspace(0, 2 * np.pi, 300)
    circle = np.vstack([np.cos(t), np.sin(t)])
    for C, lab, col, ls in ((C_c, "counts only", OI["orange"], "-"),
                            (C_j, "counts + velocities", OI["vermilion"], ":")):
        w, V = np.linalg.eigh(C)
        for k in (1.0, 2.0):
            xy = V @ (k * np.sqrt(w)[:, None] * circle)
            ax.plot(theta0[0] + xy[0], theta0[1] + xy[1], color=col, ls=ls, lw=1.1,
                    label=lab if k == 1.0 else None)
    w, V = np.linalg.eigh(C_v)
    major = V[:, 1]
    span = 3.0 * np.sqrt(C_c[0, 0]) / abs(major[0])
    ax.plot(theta0[0] + span * major[0] * np.array([-1, 1]),
            theta0[1] + span * major[1] * np.array([-1, 1]), color=OI["blue"], ls="--",
            lw=1.0, label="velocities only: ridge\n" + rf"($\sigma(W_0)={np.sqrt(C_v[0, 0]):.2f}$)")
    ax.plot([theta0[0]], [theta0[1]], marker="*", ms=9, color=OI["orange"], mec="k",
            mew=0.4, ls="none", label="truth")
    ax.errorbar([th[0]], [th[1]], xerr=[sh[0]], yerr=[sh[1]], fmt="o", ms=3.5,
                color=OI["black"], elinewidth=0.8, capsize=0, label="fit")
    ax.set_xlim(theta0[0] - 3.0 * np.sqrt(C_c[0, 0]), theta0[0] + 3.0 * np.sqrt(C_c[0, 0]))
    ax.set_ylim(theta0[1] - 3.0 * np.sqrt(C_c[1, 1]), theta0[1] + 3.0 * np.sqrt(C_c[1, 1]))
    ax.set_xlabel(r"$W_0$")
    ax.set_ylabel(r"$r_c$  [pc]")
    ax.legend(fontsize=6.0, loc="lower left")
    panel_label(ax, "(c)", loc="upper right")

    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_king_concentration")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_king_concentration.png", DOCS_FIGURE)


if __name__ == "__main__":
    sys.exit(main())
