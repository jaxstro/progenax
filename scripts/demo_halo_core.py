#!/usr/bin/env python
r"""B3 -- Halo + core: the mass split, anisotropy radius and halo size of a
two-population cluster from star counts and velocity second moments.

Truth (Engine B: prescribed densities -> one shared Poisson solve -> one Eddington DF
per population): an untruncated Plummer halo (r_h = 2 pc, Osipkov-Merritt r_a = 3 pc,
stellar mass 0.5 Msun) and an untruncated isotropic Plummer core (scale radius 0.8 pc,
1.0 Msun), the halo holding a fraction t = 0.6 of the mass. Untruncated (r_t = inf), so
the model is an equilibrium: each population's Eddington DF reproduces its whole
density and vanishes at escape. (Until 2026-12-19 both were cut at 9 pc; a density cut
while still nonzero has no DF behind its outer part, 5.5% of the halo's mass there.)
Fitted: theta = (t, r_a, r_h).

Data (clean 3-D mock, seed 0): N = 3e4 stars, each with its population j (0 halo,
1 core), radius r, radial velocity v_r and tangential speed v_t, about the sampler's
origin, no errors. Sixteen spherical shells with fixed edges, the radii that enclose
k/16 of the stars of the true model (fixed before the mock is drawn: shells at the
data's own quantiles would fix the shell totals and break the multinomial law of the
counts); the outermost shell runs to infinity. In each population j and shell k: the
count n_jk and the means
q_jk = (mean v_r^2, mean v_t^2).

Model. The population number fractions are pi_j = (f_j/m_j) / sum (f/m), f = (t, 1-t);
p_jk is population j's share of its stars in shell k (its exact mass profile), and
P_jk = pi_j p_jk. In the Osipkov-Merritt stretched frame u = (v_r, S v_t),
S^2 = 1 + r^2/r_a^2 (S = 1 in the isotropic core), the velocity distribution at radius r
is isotropic with speed density w^2 f_j(Psi - w^2/2), so with
<w^n> = int w^{n+2} f_j dw / int w^2 f_j dw:

    <v_r^2> = <w^2>/3,           <v_t^2> = 2<w^2>/(3 S^2),
    <v_r^4> = <w^4>/5,     <v_r^2 v_t^2> = 2<w^4>/(15 S^2),    <v_t^4> = 8<w^4>/(15 S^4),

times the velocity scale G M/(4 pi mu) (squared for the fourth moments), M the cluster
mass, the sum of the stellar masses, as in the sampler. Positions are drawn from the
prescribed rho_j, so the shell averages weight by r^2 rho_j(r) (Gauss-Legendre in each
shell; in the outermost, in z = r_K/r on (0, 1], where r^2 rho dr = rho r^4 dz/r_K is
smooth): the mean mu_jk and the per-star covariance
C_jk = <(v_r^2, v_t^2)(v_r^2, v_t^2)^T>_jk - mu_jk mu_jk^T.
beta = 1 - <v_t^2>/(2 <v_r^2>) is a function of the two means: its information is in
them and is not counted again.

Likelihood. Given the counts the shell means are independent, with mean mu_jk and
covariance C_jk/n_jk exactly, and Gaussian by the central limit theorem:

    -2 ln L = -2 sum n_jk ln P_jk + sum n_jk (q_jk - mu_jk)^T C_jk^{-1} (q_jk - mu_jk),

C taken at the current estimate and held fixed within each scoring step (iteratively
reweighted; at convergence C = C(theta_hat)). The score and its exact variance are

    U = sum n_jk d ln P_jk + sum n_jk J_jk^T C_jk^{-1} (q_jk - mu_jk),
    I = N sum P_jk (d ln P_jk)(d ln P_jk)^T + sum n_jk J_jk^T C_jk^{-1} J_jk,

J_jk = d mu_jk / d theta (forward mode). The score is unbiased in every shell, however
few its stars; the Gaussian form matters only for the chi^2 check.

Fit: Fisher scoring, theta <- theta + I^{-1} U, in one jitted lax.while_loop (the data
are arguments, so one compile serves every mock), started at the truth and stopped when
every step component is below 1e-10 of its Fisher standard error; 100 iterations
without that is a failure. Errors are I(theta_hat)^{-1/2}.

Prediction (written 2026-12-19 before the first run of the untruncated model). t from
the component split alone is binomial: sigma_t = sqrt(pi_0 (1 - pi_0)/N) / (d pi_0/dt)
= 0.0032. r_h from the halo's radii alone (unbinned untruncated Plummer: the score in
ln a is 2 - 5 a^2/(r^2 + a^2), variance 12/7 per star; 22,500 halo stars):
sigma(r_h) = 0.0102 pc, a few per cent more in 16 shells. r_a from the halo kinematics
with Gaussian velocities (4 <beta^2>/3 per star in ln r_a, <beta^2> = 0.205 over the
untruncated halo, 0.174 when it was cut at 9 pc): sigma(r_a) = 0.038 pc, somewhat less
for the lighter-tailed OM distribution. All scale as N^{-1/2}. The counts carry no
information on r_a and none coupling t to r_h.

Checks (frozen 2026-12-18, kept unchanged for the untruncated model; exit 0 = all pass):
  1. quadrature: shell means and covariances with 32 and 64 Gauss-Legendre nodes per
     shell agree to 1e-3 of the means' statistical errors, and the covariances to
     1e-3 of sqrt(C_aa C_bb);
  2. the sampler draws what the model predicts: at the truth, the counts' G statistic
     (31 dof) plus the shell means' chi^2 (2 per occupied cell) has p > 0.01;
  3. the fit converges;
  4. score at the truth: U^T I^{-1} U against chi^2_3, p > 0.01;
  5. recovery: (theta_hat - theta_0)^T I(theta_hat) (theta_hat - theta_0) against
     chi^2_3, p > 0.01.

Pull test (--pulls N; not run by default): mocks with seeds 1..N, each fitted from
the truth; pulls (theta_hat - theta_0)/sigma with sigma from the forecast information
at the truth (expected counts). Pass (frozen with the checks above): for each
parameter the mean pull within 3/sqrt(N) of 0, the standard deviation within
3/sqrt(2(N-1)) of 1, a Kolmogorov-Smirnov test against N(0, 1) with p > 0.01; a KS test
of the joint chi^2 against chi^2_3 with p > 0.01; every fit converges.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py --pulls 200
"""

import argparse
import json
import os
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

from jaxstro.quad import gauss_legendre_nodes
from jaxstro.units import STELLAR

from progenax import MultiComponentCluster, PlummerProfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/halo_core.png"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2
KMS = STELLAR.velocity_scale_km_s  # km/s per pc/Myr

T_TRUE, R_A_TRUE, R_H_TRUE = 0.6, 3.0, 2.0
THETA_TRUE = np.array([T_TRUE, R_A_TRUE, R_H_TRUE])
NAMES = ("t", "r_a", "r_h")
CORE_A = 0.8  # pc, the core's Plummer scale radius
R_H_CORE = CORE_A / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # its half-mass radius, 1.044 pc
R_PLOT = 30.0  # pc, outer limit of the figure's radius axes
M_J = (0.5, 1.0)
N_STARS = 30_000
N_SHELLS = 16
SEED = 0
N_GL = 32
STEP_TOL, MAX_ITER = 1e-10, 100
QUAD_TOL = 1e-3
P_MIN = 0.01
PREDICTED_SIGMA = dict(t=0.0032, r_a=0.038, r_h=0.0102)
# Gauss-Legendre nodes and weights on [-1, 1], computed once outside any trace
_GL = {
    n: tuple(np.asarray(a) for a in gauss_legendre_nodes(n)) for n in (N_GL, 2 * N_GL)
}


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build(theta):
    """The Engine-B cluster at theta = (t, r_a, r_h), untruncated (r_t = inf)."""
    t, r_a, r_h = theta[0], theta[1], theta[2]
    return MultiComponentCluster.from_density_profiles(
        [PlummerProfile(r_h=r_h), PlummerProfile(r_h=R_H_CORE)],
        jnp.stack([t, 1.0 - t]),
        m_j=jnp.asarray(M_J),
        r_a_j=jnp.stack([r_a, jnp.asarray(jnp.inf)]),
        r_t=jnp.inf,
    )


def local_moments(st, r, m_tot):
    """Per population at radii r: (<v_r^2>, <v_t^2>) and (<v_r^4>, <v_r^2 v_t^2>,
    <v_t^4>) in (pc/Myr)^2 and ^4; shapes (2,) + r.shape + (2,) and (3,)."""
    vs2 = G * m_tot / (4.0 * jnp.pi * st.mu)
    Psi = st.potential.potential(r)
    inv_s2 = (
        1.0 / (1.0 + (r / st.r_a_j[0]) ** 2),
        jnp.ones_like(r),
    )  # halo OM, core iso
    second, fourth = [], []
    for j in range(2):
        m0, m2, m4 = st.component_df(j).speed_moments(Psi, fourth=True)
        w2, w4, s = m2 / m0, m4 / m0, inv_s2[j]
        second.append(jnp.stack([w2 / 3.0, 2.0 * w2 * s / 3.0], axis=-1) * vs2)
        fourth.append(
            jnp.stack([w4 / 5.0, 2.0 * w4 * s / 15.0, 8.0 * w4 * s**2 / 15.0], axis=-1)
            * vs2**2
        )
    return jnp.stack(second), jnp.stack(fourth)


def shell_model(theta, m_tot, edges, n_gl=N_GL):
    """ln P_jk (2, K), shell means mu_jk (2, K, 2) and fourth moments (2, K, 3)."""
    st = build(theta).engine_b
    pot = st.potential
    p = jnp.diff(pot.component_cdf(edges), axis=0).T
    w = st.mass_fractions / jnp.asarray(M_J)
    lnP = jnp.log(w / jnp.sum(w))[:, None] + jnp.log(p)
    x, wx = _GL[n_gl]
    lo, hi = edges[:-2, None], edges[1:-1, None]
    z = (x + 1.0) / 2.0  # outermost shell [r_K, inf): r = r_K/z
    rq = jnp.concatenate([lo + (hi - lo) * z, (edges[-2] / z)[None]])
    wq = jnp.concatenate([(hi - lo) * wx / 2.0, (edges[-2] / z**2 * wx / 2.0)[None]])
    second, fourth = local_moments(st, rq, m_tot)
    weight = jnp.moveaxis(pot.component_density(rq), -1, 0) * rq**2 * wq
    norm = jnp.sum(weight, axis=-1)[..., None]
    mu = jnp.einsum("jkn,jknc->jkc", weight, second) / norm
    m4 = jnp.einsum("jkn,jknc->jkc", weight, fourth) / norm
    return lnP, mu, m4


def covariance(mu, m4):
    """Per-star covariance of (v_r^2, v_t^2) in each cell, (2, K, 2, 2)."""
    c_rr = m4[..., 0] - mu[..., 0] ** 2
    c_rt = m4[..., 1] - mu[..., 0] * mu[..., 1]
    c_tt = m4[..., 2] - mu[..., 1] ** 2
    return jnp.stack([jnp.stack([c_rr, c_rt], -1), jnp.stack([c_rt, c_tt], -1)], -2)


def make_info_and_score(edges):
    """theta, data -> score, information (counts and kinematic parts) and the model."""
    E = jnp.asarray(edges)

    def f(theta, m_tot):
        lnP, mu, m4 = shell_model(theta, m_tot, E)
        return (lnP, mu), (lnP, mu, m4)

    def info_and_score(theta, n, q, m_tot):
        (Jl, Jm), (lnP, mu, m4) = jax.jacfwd(f, has_aux=True)(theta, m_tot)
        C = covariance(mu, m4)
        Ci = jnp.linalg.inv(C)
        N = jnp.sum(n)
        I_counts = N * jnp.einsum("jk,jki,jkl->il", jnp.exp(lnP), Jl, Jl)
        I_kin = jnp.einsum("jk,jkci,jkcd,jkdl->il", n, Jm, Ci, Jm)
        U = jnp.einsum("jk,jki->i", n, Jl) + jnp.einsum(
            "jk,jkci,jkcd,jkd->i", n, Jm, Ci, q - mu
        )
        return dict(U=U, I_counts=I_counts, I_kin=I_kin, lnP=lnP, mu=mu, C=C)

    return info_and_score


def make_fitter(info_and_score):
    """Fisher scoring in one jitted while_loop; the data are arguments."""

    def fit(theta0, n, q, m_tot):
        def body(state):
            th, it, _ = state
            o = info_and_score(th, n, q, m_tot)
            I = o["I_counts"] + o["I_kin"]
            step = jnp.linalg.solve(I, o["U"])
            sig = jnp.sqrt(jnp.diag(jnp.linalg.inv(I)))
            return th + step, it + 1, jnp.max(jnp.abs(step) / sig)

        def cond(state):  # a NaN step ends the loop and is reported as non-convergence
            return (state[1] < MAX_ITER) & (state[2] > STEP_TOL)

        return jax.lax.while_loop(cond, body, (theta0, 0, jnp.inf))

    return jax.jit(fit)


def chi2_parts(lnP, mu, C, n, q):
    """Counts G statistic and the shell means' chi^2 (numpy)."""
    lnP, mu, C, n, q = (np.asarray(a) for a in (lnP, mu, C, n, q))
    N = n.sum()
    occ = n > 0
    G_counts = 2.0 * float(np.sum(n[occ] * (np.log(n[occ] / N) - lnP[occ])))
    r = q - mu
    means = float(np.einsum("jk,jkc,jkcd,jkd->", n, r, np.linalg.inv(C), r))
    return G_counts, means, int(2 * occ.sum())


# --------------------------------------------------------------------------- #
# Design and mock
# --------------------------------------------------------------------------- #
def shell_edges(model):
    """Radii enclosing k/16 of the true model's stars (both populations); the last
    shell runs to infinity (the bracket [1e-6, 1e6] pc holds every quantile k < 16)."""
    pot = model.engine_b.potential
    pi = np.asarray(model.N_frac_j)
    cdf = jax.jit(lambda r: pot.component_cdf(r) @ jnp.asarray(pi))
    inner = [
        optimize.brentq(lambda r: float(cdf(r)) - k / N_SHELLS, 1e-6, 1e6, xtol=1e-14)
        for k in range(1, N_SHELLS)
    ]
    return np.array([0.0, *inner, np.inf])


def draw(model, edges, seed):
    """Sample the cluster and reduce it to (n_jk, q_jk) and the cluster mass."""
    ic = model.sample_cluster(jax.random.PRNGKey(seed), n_stars=N_STARS, G=G)
    x, v = np.asarray(ic.positions), np.asarray(ic.velocities)
    c = np.asarray(ic.component_id)
    r = np.linalg.norm(x, axis=1)
    rhat = x / r[:, None]
    vr2 = np.sum(v * rhat, axis=1) ** 2
    vt2 = np.sum(np.cross(v, rhat) ** 2, axis=1)  # |v x r_hat|^2: no cancellation
    K = edges.size - 1
    k = np.searchsorted(edges[1:-1], r, side="right")
    cell = c * K + k
    n = np.bincount(cell, minlength=2 * K).reshape(2, K).astype(float)
    sums = np.stack(
        [
            np.bincount(cell, weights=w, minlength=2 * K).reshape(2, K)
            for w in (vr2, vt2)
        ],
        axis=-1,
    )
    q = np.where(n[..., None] > 0, sums / np.where(n > 0, n, 1.0)[..., None], 0.0)
    rbar = np.bincount(cell, weights=r, minlength=2 * K).reshape(2, K) / np.where(
        n > 0, n, 1.0
    )
    return dict(n=n, q=q, m_tot=float(np.sum(np.asarray(ic.masses))), rbar=rbar)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _ellipse(mean, cov, level):
    a = np.linspace(0.0, 2.0 * np.pi, 300)
    L = np.linalg.cholesky(cov)
    return mean[:, None] + np.sqrt(level) * (L @ np.stack([np.cos(a), np.sin(a)]))


def make_figure(edges, data, fit, profile, info):
    import matplotlib.pyplot as plt

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
    th, mu, C, n, q, rbar = (fit[k] for k in ("theta", "mu", "C", "n", "q", "rbar"))
    cols = {"r": OI["blue"], "t": OI["vermilion"]}
    lo = edges[:-1].copy()
    lo[0] = 0.5 * edges[1]
    hi = np.minimum(edges[1:], R_PLOT)
    rg, sec = profile["r"], profile["second"]

    for j, (ax, tag, name) in enumerate(
        zip(
            axes[0],
            ("(a)", "(b)"),
            (
                "halo (Plummer, OM)",
                r"core (Plummer, isotropic: model $\sigma_r = \sigma_t/\sqrt{2}$)",
            ),
        )
    ):
        for c, lab, scale in ((0, "r", 1.0), (1, "t", 0.5)):
            s_data = np.sqrt(scale * q[j, :, c]) * KMS
            err = (
                np.sqrt(scale * C[j, :, c, c] / n[j])
                / (2.0 * np.sqrt(scale * mu[j, :, c]))
                * KMS
            )
            s_mod = np.sqrt(scale * mu[j, :, c]) * KMS
            label = r"$\sigma_r$" if lab == "r" else r"$\sigma_t/\sqrt{2}$"
            ax.semilogx(
                rg,
                np.sqrt(scale * sec[j, :, c]) * KMS,
                color=cols[lab],
                lw=0.8,
                alpha=0.6,
            )
            ax.hlines(s_mod, lo, hi, color=cols[lab], lw=1.6, label=f"{label} model")
            ax.errorbar(
                rbar[j],
                s_data,
                yerr=err,
                fmt="o",
                ms=2.8,
                color=cols[lab],
                mfc="white",
                elinewidth=0.8,
                capsize=0,
                label=f"{label} mock",
            )
        ax.set_xlim(0.2, R_PLOT)
        ax.set_xlabel(r"$r$ [pc]")
        ax.set_ylabel(r"dispersion [km s$^{-1}$]")
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=6.5, loc="lower left", ncol=2)
        panel_label(ax, tag, loc="upper right")

    ax = axes[1, 0]
    for j, color, name in ((0, OI["blue"], "halo"), (1, OI["green"], "core")):
        b_data = 1.0 - q[j, :, 1] / (2.0 * q[j, :, 0])
        grad = np.stack(
            [q[j, :, 1] / (2.0 * q[j, :, 0] ** 2), -1.0 / (2.0 * q[j, :, 0])], -1
        )
        err = np.sqrt(np.einsum("ki,kij,kj->k", grad, C[j], grad) / n[j])
        b_mod = 1.0 - mu[j, :, 1] / (2.0 * mu[j, :, 0])
        ax.semilogx(
            rg,
            1.0 - sec[j, :, 1] / (2.0 * sec[j, :, 0]),
            color=color,
            lw=0.8,
            alpha=0.6,
        )
        ax.hlines(b_mod, lo, hi, color=color, lw=1.6, label=f"{name} model")
        ax.errorbar(
            rbar[j],
            b_data,
            yerr=err,
            fmt="o",
            ms=2.8,
            color=color,
            mfc="white",
            elinewidth=0.8,
            capsize=0,
            label=f"{name} mock",
        )
    ax.axhline(0.0, color="0.6", lw=0.6, ls=":")
    ax.set_xlim(0.2, R_PLOT)
    ax.set_xlabel(r"$r$ [pc]")
    ax.set_ylabel(r"$\beta = 1 - \langle v_t^2\rangle / 2\langle v_r^2\rangle$")
    ax.legend(fontsize=6.5, loc="upper left")
    panel_label(ax, "(c)", loc="lower right")

    # (t, r_h): 68% regions from the counts alone, the kinematics alone and both
    ax = axes[1, 1]
    level = stats.chi2.ppf(0.6827, 2)
    idx = np.ix_([0, 2], [0, 2])
    regions = (
        ("counts", np.linalg.inv(info["I_counts"][idx]), OI["orange"]),
        ("kinematics", np.linalg.inv(info["I_kin"])[idx], OI["sky"]),
        ("both", np.linalg.inv(info["I_counts"] + info["I_kin"])[idx], OI["black"]),
    )
    for name, cov, color in regions:
        xy = _ellipse(th[[0, 2]], cov, level)
        ax.plot(xy[0], xy[1], color=color, lw=1.5, label=name)
    ax.plot(
        T_TRUE,
        R_H_TRUE,
        "*",
        color=OI["vermilion"],
        ms=10,
        mec="k",
        mew=0.4,
        label="truth",
    )
    ax.plot(th[0], th[2], "o", color="k", ms=3)
    ax.margins(x=0.06, y=0.32)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel(r"$t$ (halo mass fraction)")
    ax.set_ylabel(r"$r_h$ [pc]")
    ax.legend(
        fontsize=6.5, loc="upper center", ncol=4, columnspacing=1.0, handlelength=1.5
    )
    panel_label(ax, "(d)", loc="lower left")

    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_halo_core")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_halo_core.png", DOCS_FIGURE)


# --------------------------------------------------------------------------- #
def report_errors(label, I):
    cov = np.linalg.inv(I)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    print(
        f"  {label}: sigma = "
        + ", ".join(f"{nm} {s:.4g}" for nm, s in zip(NAMES, sd))
        + f"; corr(t,r_a) {corr[0, 1]:+.3f}, corr(t,r_h) {corr[0, 2]:+.3f}, "
        f"corr(r_a,r_h) {corr[1, 2]:+.3f}"
    )
    return sd, corr


def pull_test(n_mocks, model, edges, fitter, F, out):
    """Seeds 1..n_mocks: fit each mock from the truth; pulls against the forecast F."""
    sig = np.sqrt(np.diag(np.linalg.inv(F)))
    rows = []
    t0 = time.perf_counter()
    for seed in range(1, n_mocks + 1):
        d = draw(model, edges, seed)
        th, it, last = fitter(
            jnp.asarray(THETA_TRUE),
            jnp.asarray(d["n"]),
            jnp.asarray(d["q"]),
            d["m_tot"],
        )
        th = np.asarray(th)
        dth = th - THETA_TRUE
        rows.append(
            dict(
                seed=seed,
                theta=th.tolist(),
                iterations=int(it),
                last=float(last),
                converged=bool(int(it) < MAX_ITER and float(last) <= STEP_TOL),
                chi2=float(dth @ F @ dth),
            )
        )
        if seed % 10 == 0:
            print(
                f"  pulls: {seed}/{n_mocks} ({time.perf_counter() - t0:.0f} s)",
                flush=True,
            )
    th_all = np.array([r["theta"] for r in rows])
    pulls = (th_all - THETA_TRUE) / sig
    chi2 = np.array([r["chi2"] for r in rows])
    N = n_mocks
    mean_tol, sd_tol = 3.0 / np.sqrt(N), 3.0 / np.sqrt(2.0 * (N - 1))
    summary, ok = {}, all(r["converged"] for r in rows)
    for i, nm in enumerate(NAMES):
        m, s = float(pulls[:, i].mean()), float(pulls[:, i].std(ddof=1))
        ks = float(stats.kstest(pulls[:, i], "norm").pvalue)
        good = abs(m) <= mean_tol and abs(s - 1.0) <= sd_tol and ks > P_MIN
        ok &= good
        summary[nm] = dict(mean=m, sd=s, ks_p=ks, pass_=good)
        print(
            f"  {nm}: mean pull {m:+.3f} (|.| <= {mean_tol:.3f}), sd {s:.3f} "
            f"(1 +- {sd_tol:.3f}), KS p {ks:.3f} [{'PASS' if good else 'FAIL'}]"
        )
    ks_chi2 = float(stats.kstest(chi2, stats.chi2(3).cdf).pvalue)
    ok &= ks_chi2 > P_MIN
    print(
        f"  joint chi2_3: mean {chi2.mean():.2f}, KS p {ks_chi2:.3f}; "
        f"{sum(r['converged'] for r in rows)}/{N} converged"
    )
    print(f"  PULL TEST: {'PASS' if ok else 'FAIL'}")
    with open(out, "w") as fh:
        json.dump(
            dict(
                forecast_sigma=sig.tolist(),
                mocks=rows,
                summary=summary,
                ks_chi2=ks_chi2,
                passed=bool(ok),
            ),
            fh,
            indent=1,
        )
    print(f"  -> {out}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulls", type=int, default=0, help="run the pull test on N mocks")
    ap.add_argument("--pulls-out", default=f"{OUTPUT_DIR}/demo_halo_core_pulls.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=" * 78)
    print("B3: HALO + CORE -- (t, r_a, r_h) FROM COUNTS AND VELOCITY SECOND MOMENTS")
    print("=" * 78)
    model = build(jnp.asarray(THETA_TRUE))
    pi = np.asarray(model.N_frac_j)
    edges = shell_edges(model)
    print(
        f"  truth t = {T_TRUE}, r_a = {R_A_TRUE} pc, r_h = {R_H_TRUE} pc; core Plummer "
        f"a = {CORE_A} pc (r_h = {R_H_CORE:.4f} pc), both untruncated; m_j = {M_J} Msun; "
        f"N = {N_STARS}; number fractions {np.round(pi, 4)}"
    )
    print(f"  f_min_j at the truth {np.asarray(model.engine_b.f_min_j)}")
    print("  shell edges [pc] " + " ".join(f"{e:.3f}" for e in edges))

    info_fn = jax.jit(make_info_and_score(edges))
    fitter = make_fitter(make_info_and_score(edges))
    E = jnp.asarray(edges)
    model_fn = {
        ng: jax.jit(lambda th, m, ng=ng: shell_model(th, m, E, ng))
        for ng in (N_GL, 2 * N_GL)
    }

    # forecast at the truth (expected counts and mass)
    m_exp = N_STARS * float(pi @ np.asarray(M_J))
    lnP_true = np.asarray(model_fn[N_GL](jnp.asarray(THETA_TRUE), m_exp)[0])
    n_exp = N_STARS * np.exp(lnP_true)
    print(
        "  expected counts per cell: halo "
        + " ".join(f"{x:.0f}" for x in n_exp[0])
        + "; core "
        + " ".join(f"{x:.0f}" for x in n_exp[1])
    )
    tf = time.perf_counter()
    o = info_fn(
        jnp.asarray(THETA_TRUE), jnp.asarray(n_exp), jnp.zeros((2, N_SHELLS, 2)), m_exp
    )
    print(
        f"\n  FORECAST at the truth (expected data; compile + run "
        f"{time.perf_counter() - tf:.1f} s)"
    )
    I_c, I_k = np.asarray(o["I_counts"]), np.asarray(o["I_kin"])
    sd_counts = np.sqrt(np.diag(np.linalg.inv(I_c[np.ix_([0, 2], [0, 2])])))
    print(
        f"  counts alone: sigma_t {sd_counts[0]:.4g}, sigma_r_h {sd_counts[1]:.4g} pc "
        f"(no information on r_a: I_counts[r_a, r_a] = {I_c[1, 1]:.1e})"
    )
    report_errors("kinematics alone", I_k)
    sd_fc, _ = report_errors("both", I_c + I_k)
    print("  prediction: " + ", ".join(f"{nm} {PREDICTED_SIGMA[nm]}" for nm in NAMES))

    # mock
    ts = time.perf_counter()
    data = draw(model, edges, SEED)
    t_draw = time.perf_counter() - ts
    n, q, m_tot = data["n"], data["q"], data["m_tot"]
    print(
        f"\n  MOCK (seed {SEED}, drawn in {t_draw:.1f} s): N_halo = {n[0].sum():.0f}, "
        f"N_core = {n[1].sum():.0f}, M = {m_tot:.1f} Msun; min cell count {n.min():.0f}"
    )

    # 1. quadrature
    ok = True
    lnP32, mu32, m432 = (
        np.asarray(a) for a in model_fn[N_GL](jnp.asarray(THETA_TRUE), m_tot)
    )
    _, mu64, m464 = (
        np.asarray(a) for a in model_fn[2 * N_GL](jnp.asarray(THETA_TRUE), m_tot)
    )
    C32 = np.asarray(covariance(mu32, m432))
    C64 = np.asarray(covariance(mu64, m464))
    se = np.sqrt(np.diagonal(C32, axis1=-2, axis2=-1) / n_exp[..., None])
    d_mu = float(np.max(np.abs(mu64 - mu32) / se))
    diag = np.diagonal(C32, axis1=-2, axis2=-1)
    scale = np.sqrt(diag[..., :, None] * diag[..., None, :])
    d_C = float(np.max(np.abs(C64 - C32) / scale))
    good = d_mu < QUAD_TOL and d_C < QUAD_TOL
    ok &= good
    print(
        f"\n  1. quadrature 32 vs 64 nodes: means {d_mu:.1e} of their errors, covariances "
        f"{d_C:.1e} relative (< {QUAD_TOL}) [{'PASS' if good else 'FAIL'}]"
    )

    # 2. the sampler draws what the model predicts
    G_c, X_m, dof_m = chi2_parts(lnP32, mu32, C32, n, q)
    dof = 2 * N_SHELLS - 1 + dof_m
    p_true = float(stats.chi2.sf(G_c + X_m, dof))
    good = p_true > P_MIN
    ok &= good
    print(
        f"  2. truth vs mock: counts G = {G_c:.1f} ({2 * N_SHELLS - 1} dof), means "
        f"chi2 = {X_m:.1f} ({dof_m} dof); total {G_c + X_m:.1f} on {dof}, p = {p_true:.3f} "
        f"[{'PASS' if good else 'FAIL'}]"
    )
    z = (q - mu32) / np.sqrt(np.diagonal(C32, axis1=-2, axis2=-1) / n[..., None])
    j_, k_, c_ = np.unravel_index(np.argmax(np.abs(z)), z.shape)
    z_max = float(np.abs(z).max())
    p_any = 1.0 - (1.0 - 2.0 * stats.norm.sf(z_max)) ** z.size
    print(
        f"     largest single mean residual: {('halo', 'core')[j_]} shell {k_} "
        f"{('v_r^2', 'v_t^2')[c_]}, z = {z[j_, k_, c_]:+.2f}; one at least this large among "
        f"{z.size} means has probability {p_any:.2f}"
    )
    print(
        "     shell  r_lo-r_hi [pc]   n_halo n_core   halo sigma_r, sigma_t/sqrt2 "
        "(mock | truth) [km/s]   core (mock | truth)"
    )
    for k in range(N_SHELLS):

        def s(j, src):
            return np.sqrt(src[j, k] * np.array([1.0, 0.5])) * KMS

        print(
            f"     {k:5d}  {edges[k]:5.3f}-{edges[k + 1]:5.3f}   {n[0, k]:6.0f} {n[1, k]:6.0f}"
            f"   {s(0, q)[0]:5.3f} {s(0, q)[1]:5.3f} | {s(0, mu32)[0]:5.3f} {s(0, mu32)[1]:5.3f}"
            f"   {s(1, q)[0]:5.3f} {s(1, q)[1]:5.3f} | {s(1, mu32)[0]:5.3f} {s(1, mu32)[1]:5.3f}"
        )

    # 3. fit
    tf = time.perf_counter()
    th, it, last = fitter(
        jnp.asarray(THETA_TRUE), jnp.asarray(n), jnp.asarray(q), m_tot
    )
    th = np.asarray(th)
    t_fit = time.perf_counter() - tf
    conv = int(it) < MAX_ITER and float(last) <= STEP_TOL
    ok &= conv
    print(
        f"\n  3. Fisher scoring from the truth: {int(it)} steps, last step {float(last):.1e} "
        f"sigma ({t_fit:.1f} s with compile) [{'PASS' if conv else 'FAIL'}]"
    )
    tf = time.perf_counter()
    jax.block_until_ready(
        fitter(jnp.asarray(THETA_TRUE), jnp.asarray(n), jnp.asarray(q), m_tot)
    )
    t_fit_warm = time.perf_counter() - tf
    print(
        f"     warm refit {t_fit_warm:.1f} s; one mock in the pull test ~ "
        f"{t_draw + t_fit_warm:.0f} s (draw + fit)"
    )

    oh = info_fn(jnp.asarray(th), jnp.asarray(n), jnp.asarray(q), m_tot)
    I_hat = np.asarray(oh["I_counts"] + oh["I_kin"])
    sd_hat, corr_hat = report_errors("mock, at theta_hat", I_hat)
    sd_c_hat = np.sqrt(
        np.diag(np.linalg.inv(np.asarray(oh["I_counts"])[np.ix_([0, 2], [0, 2])]))
    )
    print(f"     counts alone: sigma_t {sd_c_hat[0]:.4g}, sigma_r_h {sd_c_hat[1]:.4g}")
    report_errors("     kinematics alone", np.asarray(oh["I_kin"]))
    print(
        f"     score at theta_hat {np.asarray(oh['U'])} "
        f"(in sigma units {np.asarray(np.linalg.solve(I_hat, oh['U'])) / sd_hat})"
    )
    print(
        "     param   truth   theta_hat   sigma    pull    forecast sigma   predicted"
    )
    for i, nm in enumerate(NAMES):
        print(
            f"     {nm:5s} {THETA_TRUE[i]:7.3f} {th[i]:10.5f} {sd_hat[i]:8.5f} "
            f"{(th[i] - THETA_TRUE[i]) / sd_hat[i]:+7.2f}   {sd_fc[i]:10.5f}   "
            f"{PREDICTED_SIGMA[nm]:8.4f}"
        )
    G_h, X_h, _ = chi2_parts(oh["lnP"], oh["mu"], oh["C"], n, q)
    print(
        f"     at theta_hat: counts G = {G_h:.1f}, means chi2 = {X_h:.1f}; total "
        f"{G_h + X_h:.1f} on {dof - 3} dof, p = {stats.chi2.sf(G_h + X_h, dof - 3):.3f}"
    )
    st_hat = build(jnp.asarray(th)).engine_b
    print(f"     f_min_j at theta_hat {np.asarray(st_hat.f_min_j)}")

    # 4. score at the truth
    ot = info_fn(jnp.asarray(THETA_TRUE), jnp.asarray(n), jnp.asarray(q), m_tot)
    U0, I0 = np.asarray(ot["U"]), np.asarray(ot["I_counts"] + ot["I_kin"])
    S = float(U0 @ np.linalg.solve(I0, U0))
    p_S = float(stats.chi2.sf(S, 3))
    good = p_S > P_MIN
    ok &= good
    print(
        f"\n  4. score at the truth: U^T I^-1 U = {S:.2f} (chi2_3), p = {p_S:.3f} "
        f"[{'PASS' if good else 'FAIL'}]"
    )

    # 5. recovery
    d = th - THETA_TRUE
    W = float(d @ I_hat @ d)
    p_W = float(stats.chi2.sf(W, 3))
    good = p_W > P_MIN
    ok &= good
    print(
        f"  5. recovery: Wald (theta_hat - theta_0)^T I (theta_hat - theta_0) = {W:.2f} "
        f"(chi2_3), p = {p_W:.3f} [{'PASS' if good else 'FAIL'}]"
    )

    # figure
    st = build(jnp.asarray(th)).engine_b
    rg = np.geomspace(0.02, R_PLOT, 200)
    sec = np.asarray(jax.jit(lambda r: local_moments(st, r, m_tot)[0])(jnp.asarray(rg)))
    make_figure(
        edges,
        data,
        dict(
            theta=th,
            mu=np.asarray(oh["mu"]),
            C=np.asarray(oh["C"]),
            n=n,
            q=q,
            rbar=data["rbar"],
        ),
        dict(r=rg, second=sec),
        dict(I_counts=np.asarray(oh["I_counts"]), I_kin=np.asarray(oh["I_kin"])),
    )
    print(f"\n  figure -> {OUTPUT_DIR}/demo_halo_core.png, {DOCS_FIGURE}")

    if args.pulls:
        print(f"\n  PULL TEST ({args.pulls} mocks, seeds 1-{args.pulls})")
        ok &= pull_test(args.pulls, model, edges, fitter, I_c + I_k, args.pulls_out)

    print(f"\n  wall {time.perf_counter() - t0:.0f} s")
    print("  B3 DEMO: ALL PASS" if ok else "  B3 DEMO: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
