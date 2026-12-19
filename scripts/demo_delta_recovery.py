#!/usr/bin/env python
r"""B2 -- Recovering a cluster's IMF slope and equipartition from its stars.

Truth (Engine A, multimass LIMEPY; Gieles & Zocchi 2015): a Maschberger (2013) IMF
with high-mass slope alpha (mu = 0.2 Msun, beta = 1.4) on [0.1, 20] Msun, binned into
four log-spaced mass components j with representative masses m_j(alpha) (the IMF mean
mass in each bin) and number fractions pi_j(alpha); each component is a lowered
isothermal DF of order g = 1 (King) in one self-consistent potential, with velocity
scale s_j = s mu_j^-delta, mu_j = m_j / mbar (mbar the central-density-weighted mean
mass). r_c = 1 and G = 1 (model units: lengths in r_c, masses in Msun, velocities in
sqrt(G Msun / r_c)). Truth theta_0 = (alpha, delta, W0) = (2.3, 0.4, 5).

Data (clean 3-D mock, seed 0): N = 1e5 stars, each with its component label j, radius
r and speed^2 v^2 = |v|^2 about the sampler's origin, no errors. The stellar masses
are labels, not data: m_j(alpha) is a deterministic function of alpha, so reading it
off a star would measure alpha exactly. The sampler sets the velocity scale from the
mass of the stars it drew, s^2 = G M / (9 r_c mu_tot), M = sum_j n_j m_j(theta), and
the model does the same: conditional on the component counts n_j, M(theta) follows
the trial IMF.

Why not the exact unbinned likelihood. Each star's DF value is computable:
ln p(x, v | j) = ln E_gamma(g, x) - ln N_j with x = W_j(r) - v^2 / (2 s_j^2) and
N_j = 16 pi^2 r_c^3 s_j^3 sqrt(pi/2) nu_j rho0_j from the solve. But for g = 1 the
DF vanishes linearly at the escape energy, E_gamma(1, x) = e^x - 1 ~ x, and every
parameter moves the escape energy s^2 W(r) at fixed (r, v). A star at distance x
from the edge has score ~ (dx/dtheta)/x and the stars' density near the edge is ~ x,
so the Fisher information ~ int dx/x diverges logarithmically: the problem is not
regular (the MLE converges as (N ln N)^-1/2), and neither a Fisher forecast nor the
chi^2 checks below exist for it. Here the edge is not a tail: the light components
sit in a shallow well (central depth W0 / w_j^2 = 0.35 for j = 0), and in the seed-0
mock 43 per cent of the stars have x < 0.1 (scratch probe, 2026-12-18). This demo
therefore uses the regular construction of B3 below, whose information is finite and
does not rest on the sharpness of the King truncation.

Cells. For each component j, sixteen spherical shells whose edges enclose k/16 of
that component's stars in the true model (fixed before the mock is drawn; shells at
the mock's own quantiles would fix the cell totals and break the multinomial law of
the counts). The outermost shell runs to the model's own tidal radius r_t(theta), so
the 64 cells partition the catalogue for every theta. In each cell the data are the
count n_jk and the mean q_jk of v^2.

Model of the cells. P_jk = pi_j p_jk, p_jk the share of component j's stars in shell
k from the solve's mass states nu_j(<r) (exact to the Poisson tolerance). The local
speed moments of a lowered isothermal follow from
int_0^W E_gamma(a, W - y) y^(b-1) dy = Gamma(b) E_gamma(a + b, W):

    <u^2>_j = 3 E_gamma(g + 5/2, W_j) / E_gamma(g + 3/2, W_j),
    <u^4>_j = 15 E_gamma(g + 7/2, W_j) / E_gamma(g + 3/2, W_j),

u = v / s_j, W_j = W / w_j^2. Shell averages weight by r^2 rho_j ~ r^2 E_gamma(g+3/2,
W_j) (32-point Gauss-Legendre per shell): mu_jk = s_j^2 <u^2>_jk and the per-star
variance C_jk = s_j^4 <u^4>_jk - mu_jk^2, which includes the spread of <v^2>(r) across
the shell. The shell means of <u^2> are also the ratios of the solve's kinetic and
mass states, an independent check of the quadrature.

Likelihood. The counts are multinomial. Given the counts, the shell means are
independent with mean mu_jk and variance C_jk / n_jk exactly, Gaussian by the central
limit theorem:

    -2 ln L = -2 sum n_jk ln P_jk + sum n_jk (q_jk - mu_jk)^2 / C_jk,

C at the current estimate, held fixed within each scoring step (at convergence
C = C(theta_hat)). Score and its exact variance:

    U = sum n_jk d ln P_jk + sum n_jk J_jk (q_jk - mu_jk) / C_jk,
    I = N sum P_jk (d ln P_jk)(d ln P_jk)^T + sum n_jk J_jk J_jk^T / C_jk,

J_jk = d mu_jk / d theta at fixed counts, by forward-mode AD through the IMF binning,
the central-fraction solve (implicit) and the Poisson solve. The score has zero mean
in every cell however few its stars; the Gaussian form enters only the chi^2 checks.

Fit: Fisher scoring theta <- theta + I^-1 U in one jitted lax.while_loop (the data are
arguments of fixed shape, so one compile serves every mock), started at the truth and
stopped when every step component is below 1e-10 of its Fisher standard error; 100
iterations without that is a failure. Forecast: I^-1 at the truth for the expected
data. Quoted errors: the observed information H = -dU/dtheta at theta_hat, by central
differences of the AD score at steps sigma and sigma/2, Richardson-extrapolated
(second derivatives through the central-fraction solve are not qualified for AD).

Prediction (written 2026-12-18 before the first run of this script).
  alpha: the component split alone is a multinomial measurement of alpha; with
    d pi_j / d alpha = (0.269, -0.116, -0.115, -0.038) and pi = (0.655, 0.271, 0.062,
    0.0117) (the truth model), I = N sum (d pi_j)^2 / pi_j = 0.498 N, sigma = 0.0045.
    The velocities add little: alpha enters them only through M(alpha) and mu_j,
    d ln M / d alpha ~ -0.15. Predicted sigma(alpha) = 0.0044.
  delta: carried by the two heavy components (7,450 stars). The light ones barely
    see it: for W_j < 1, <v^2> -> (6/7) s^2 W(r) and rho_j ~ W(r)^(5/2), both free of
    delta (their velocity scale is set by the escape speed, not by equipartition).
    For the heavy ones d ln W_j / d delta = 2 ln mu_j ~ -1.6 and +1.0, and the score
    of a star's radius is about 2 ln mu_j (W_j - <W_j>), order 1 per star:
    sigma(delta) ~ 1 / sqrt(7450) = 0.012.
  W0: with r_c fixed, W0 sets r_t / r_c (d ln r_t / d W0 ~ 0.5 for King models near
    W0 = 5); a scale parameter of a cluster profile carries ~1.6 per star in its
    logarithm, so I ~ 1.6 x 0.25 N and sigma(W0) ~ 0.005, inflated by the
    correlation with delta to ~0.007.
  All three scale as N^-1/2.

Checks (frozen 2026-12-18 before the first run; exit 0 = all pass):
  1. likelihood convergence at the truth with the mock data: doubling the
     quadrature nodes (32 -> 64) and tightening the Poisson and central-fraction
     tolerances (1e-10 -> 1e-12) each change -2 ln L by less than 1e-3; the
     quadrature shell means of v^2 agree with the solve's kinetic/mass states to
     1e-3 of their statistical errors;
  2. the sampler draws what the model predicts: at the truth, the counts' G
     statistic (63 dof) plus the shell means' chi^2 (64 dof) has p > 0.01;
  3. the fit converges;
  4. score at the truth: U^T I^-1 U against chi^2_3, p > 0.01;
  5. recovery: Wald (theta_hat - theta_0)^T H (theta_hat - theta_0) against
     chi^2_3, p > 0.01;
  6. goodness of fit at theta_hat: G + chi^2 on 124 dof, p > 0.01;
  7. one compile: a second mock (seed 1) is fitted by the same executable (cache
     size 1) and converges.

Pull test (--pulls N; not run by default): mocks with seeds 1..N, each fitted from
the truth; pulls (theta_hat - theta_0)/sigma with sigma from the forecast. Pass (frozen
with the checks above): for each parameter the mean pull within 3/sqrt(N) of 0, the
standard deviation within 3/sqrt(2(N-1)) of 1, a Kolmogorov-Smirnov test against
N(0, 1) with p > 0.01; a KS test of the joint chi^2 against chi^2_3 with p > 0.01;
every fit converges.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery.py
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery.py --pulls 400
"""

import argparse
import json
import os
import shutil
import sys
import time

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.imf.smooth import Maschberger
from progenax.profiles.limepy import lowered_exponential

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/imf_equip_fit.png"

ALPHA_TRUE, DELTA_TRUE, W0_TRUE = 2.3, 0.4, 5.0
THETA_TRUE = np.array([ALPHA_TRUE, DELTA_TRUE, W0_TRUE])
NAMES = ("alpha", "delta", "W0")
G_MODEL = 1.0  # model units, the same G in the sampler and the model
G_ORDER = 1.0  # lowered-isothermal order g (King)
N_COMP = 4
M_RANGE = (0.1, 20.0)
N_STARS = 100_000
K_SHELLS = 16
SEED = 0
N_GL = 32
RTOL, RTOL_CHECK = 1e-10, 1e-12
STEP_TOL, MAX_ITER = 1e-10, 100
LNL_TOL, QUAD_TOL = 1e-3, 1e-3
P_MIN = 0.01
PREDICTED_SIGMA = dict(alpha=0.0044, delta=0.012, W0=0.007)
_GL = {n: np.polynomial.legendre.leggauss(n) for n in (N_GL, 2 * N_GL)}
_COMP = np.arange(N_COMP)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build(theta, rtol=RTOL):
    """The multimass LIMEPY cluster at theta = (alpha, delta, W0); forward-mode ODE."""
    imf = Maschberger(alpha=theta[0], m_min=M_RANGE[0], m_max=M_RANGE[1])
    return MultiComponentCluster.from_imf(
        imf, N_COMP, theta[2], g=G_ORDER, delta=theta[1], m_range=M_RANGE,
        rtol=rtol, fit_tol=rtol, adjoint=diffrax.ForwardMode(),
    )


def scales(model, n_j):
    """Per-component s_j^2 with M = sum_j n_j m_j (the sampler's convention)."""
    s2 = G_MODEL * jnp.dot(n_j, model.m_j) / (9.0 * model.r_c * model.mu_tot)
    return s2 * model.w_j**2


def shell_model(theta, n_j, e_in, n_gl=N_GL, rtol=RTOL):
    """ln P_jk, mu_jk = <v^2>_jk, per-star variance C_jk (quadrature) and mu_jk from
    the solve's kinetic/mass states, all (N_COMP, K); e_in (N_COMP, K-1) inner edges."""
    m = build(theta, rtol)
    sol = m.solution
    sj2 = scales(m, n_j)
    xi_in = e_in / m.r_c
    # p_jk from the mass states nu_j(<xi); the last shell runs to r_t(theta)
    nu_in = sol.component_mass(xi_in)[_COMP, :, _COMP]  # (J, K-1)
    tau_in = sol.component_kinetic(xi_in)[_COMP, :, _COMP]
    nu_cum = jnp.concatenate([jnp.zeros((N_COMP, 1)), nu_in, sol.nu_j[:, None]], axis=1)
    tau_cum = jnp.concatenate([jnp.zeros((N_COMP, 1)), tau_in, sol.tau_j[:, None]], axis=1)
    d_nu, d_tau = jnp.diff(nu_cum, axis=1), jnp.diff(tau_cum, axis=1)
    lnP = jnp.log(m.N_frac_j)[:, None] + jnp.log(d_nu / sol.nu_j[:, None])
    # Gauss-Legendre shell averages of <u^2> and <u^4>, weighted by r^2 rho_j
    x, wx = (jnp.asarray(a) for a in _GL[n_gl])
    lo = jnp.concatenate([jnp.zeros((N_COMP, 1)), e_in], axis=1)
    hi = jnp.concatenate([e_in, jnp.full((N_COMP, 1), m.r_t)], axis=1)
    rq = lo[..., None] + (hi - lo)[..., None] * (x + 1.0) / 2.0
    wq = (hi - lo)[..., None] * wx / 2.0 * rq**2
    Wj = m.rescale_j[:, None, None] * sol.potential(rq / m.r_c)
    e3, e5, e7 = (lowered_exponential(G_ORDER + a, Wj) for a in (1.5, 2.5, 3.5))
    norm = jnp.sum(wq * e3, axis=-1)
    u2 = 3.0 * jnp.sum(wq * e5, axis=-1) / norm
    u4 = 15.0 * jnp.sum(wq * e7, axis=-1) / norm
    mu = sj2[:, None] * u2
    m4 = sj2[:, None] ** 2 * u4
    mu_ode = sj2[:, None] * d_tau / d_nu
    return dict(lnP=lnP, mu=mu, C=m4 - mu**2, mu_ode=mu_ode)


def make_info_and_score(e_in):
    """theta, data -> score, information (counts and kinematic parts) and the model."""
    E = jnp.asarray(e_in)

    def f(theta, n_j):
        o = shell_model(theta, n_j, E)
        return (o["lnP"], o["mu"]), o

    def info_and_score(theta, n, q):
        n_j = jnp.sum(n, axis=1)
        (Jl, Jm), o = jax.jacfwd(f, has_aux=True)(theta, n_j)
        lnP, mu, C = o["lnP"], o["mu"], o["C"]
        N = jnp.sum(n)
        I_counts = N * jnp.einsum("jk,jki,jkl->il", jnp.exp(lnP), Jl, Jl)
        I_kin = jnp.einsum("jk,jki,jkl->il", n / C, Jm, Jm)
        U = jnp.einsum("jk,jki->i", n, Jl) + jnp.einsum("jk,jki->i", n * (q - mu) / C, Jm)
        return dict(U=U, I_counts=I_counts, I_kin=I_kin, lnP=lnP, mu=mu, C=C)

    return info_and_score


def make_fitter(info_and_score):
    """Fisher scoring in one jitted while_loop; the data are arguments."""

    def fit(theta0, n, q):
        def body(state):
            th, it, _ = state
            o = info_and_score(th, n, q)
            I = o["I_counts"] + o["I_kin"]
            step = jnp.linalg.solve(I, o["U"])
            sig = jnp.sqrt(jnp.diag(jnp.linalg.inv(I)))
            return th + step, it + 1, jnp.max(jnp.abs(step) / sig)

        def cond(state):  # a NaN step ends the loop and is reported as non-convergence
            return (state[1] < MAX_ITER) & (state[2] > STEP_TOL)

        return jax.lax.while_loop(cond, body, (theta0, 0, jnp.inf))

    return jax.jit(fit)


def minus2lnL(lnP, mu, C, n, q):
    """-2 ln L (multinomial counts + Gaussian means, without constants), numpy."""
    lnP, mu, C = (np.asarray(a) for a in (lnP, mu, C))
    return float(-2.0 * np.sum(n * lnP) + np.sum(n * (q - mu) ** 2 / C))


def chi2_parts(lnP, mu, C, n, q):
    """Counts G statistic and the shell means' chi^2 (numpy)."""
    lnP, mu, C = (np.asarray(a) for a in (lnP, mu, C))
    N = n.sum()
    occ = n > 0
    G_counts = 2.0 * float(np.sum(n[occ] * (np.log(n[occ] / N) - lnP[occ])))
    means = float(np.sum(n * (q - mu) ** 2 / C))
    return G_counts, means, int(occ.sum())


# --------------------------------------------------------------------------- #
# Design and mock
# --------------------------------------------------------------------------- #
def inner_edges(model):
    """(N_COMP, K-1): the radii enclosing k/K of each component's stars (truth)."""
    sol = model.solution
    r_c, r_t = float(model.r_c), float(model.r_t)
    cdf = jax.jit(lambda r: sol.component_mass(r / r_c) / sol.nu_j)
    return np.array([
        [optimize.brentq(lambda r, j=j, k=k: float(cdf(r)[j]) - k / K_SHELLS, 0.0, r_t,
                         xtol=1e-14) for k in range(1, K_SHELLS)]
        for j in range(N_COMP)
    ])


def draw(model, e_in, seed):
    """Sample the cluster and reduce it to the cell counts n_jk and means q_jk of v^2."""
    ic = model.sample_cluster(jax.random.PRNGKey(seed), n_stars=N_STARS, G=G_MODEL)
    x, v = np.asarray(ic.positions), np.asarray(ic.velocities)
    c = np.asarray(ic.component_id)
    r = np.linalg.norm(x, axis=1)
    v2 = np.sum(v * v, axis=1)
    k = np.sum(r[:, None] >= e_in[c], axis=1)
    cell = c * K_SHELLS + k
    shape = (N_COMP, K_SHELLS)
    n = np.bincount(cell, minlength=N_COMP * K_SHELLS).reshape(shape).astype(float)
    sums = np.bincount(cell, weights=v2, minlength=N_COMP * K_SHELLS).reshape(shape)
    rsum = np.bincount(cell, weights=r, minlength=N_COMP * K_SHELLS).reshape(shape)
    q = np.divide(sums, n, out=np.zeros(shape), where=n > 0)
    rbar = np.divide(rsum, n, out=np.zeros(shape), where=n > 0)
    return dict(n=n, q=q, rbar=rbar, m_tot=float(np.sum(np.asarray(ic.masses))),
                r_max=float(r.max()))


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _ellipse(mean, cov, level):
    a = np.linspace(0.0, 2.0 * np.pi, 300)
    L = np.linalg.cholesky(cov)
    return mean[:, None] + np.sqrt(level) * (L @ np.stack([np.cos(a), np.sin(a)]))


COLORS = (OI["sky"], OI["green"], OI["orange"], OI["vermilion"])


def make_figure(e_in, data, fit, prof, info):
    import matplotlib.pyplot as plt

    apply_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.6))
    th, mu, C, r_t = (fit[k] for k in ("theta", "mu", "C", "r_t"))
    n, q, rbar = data["n"], data["q"], data["rbar"]
    lo = np.concatenate([np.full((N_COMP, 1), 0.0), e_in], axis=1)
    hi = np.concatenate([e_in, np.full((N_COMP, 1), r_t)], axis=1)
    lo[:, 0] = 0.5 * e_in[:, 0]

    # (a) 1-D dispersion sqrt(<v^2>/3) per component: mock shells, model shells, profile
    ax = axes[0, 0]
    for j in range(N_COMP):
        s_data = np.sqrt(q[j] / 3.0)
        err = np.sqrt(C[j] / n[j]) / (2.0 * np.sqrt(3.0 * mu[j]))
        ax.semilogx(prof["r"], prof["sigma"][j], color=COLORS[j], lw=0.8, alpha=0.6)
        ax.hlines(np.sqrt(mu[j] / 3.0), lo[j], hi[j], color=COLORS[j], lw=1.5)
        ax.errorbar(rbar[j], s_data, yerr=err, fmt="o", ms=2.6, color=COLORS[j],
                    mfc="white", elinewidth=0.8, capsize=0,
                    label=rf"$m_{j} = {fit['m_j'][j]:.2f}\,M_\odot$")
    ax.set_xlim(0.03, 1.2 * r_t)
    ax.set_xlabel(r"$r/r_c$")
    ax.set_ylabel(r"$\sigma_{\rm 1D} = (\langle v^2\rangle/3)^{1/2}$ [model units]")
    ax.legend(fontsize=6.5, loc="lower left")
    panel_label(ax, "(a)", loc="upper right")

    # (b) the fraction of each component's stars inside r: mock at the shell edges, model
    ax = axes[0, 1]
    frac = np.cumsum(n, axis=1)[:, :-1] / n.sum(axis=1, keepdims=True)
    for j in range(N_COMP):
        err = np.sqrt(frac[j] * (1.0 - frac[j]) / n[j].sum())
        ax.semilogx(prof["r"], prof["cdf"][j], color=COLORS[j], lw=1.2)
        ax.errorbar(e_in[j], frac[j], yerr=err, fmt="o", ms=2.6, color=COLORS[j],
                    mfc="white", elinewidth=0.8, capsize=0)
    ax.set_xlim(0.03, 1.2 * r_t)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$r/r_c$")
    ax.set_ylabel(r"fraction of component $j$ inside $r$")
    panel_label(ax, "(b)", loc="lower right")

    # (c, d) 68% regions from the counts alone, the velocities alone and both
    level = stats.chi2.ppf(0.6827, 2)
    lab = {0: r"$\alpha$ (IMF slope)", 1: r"$\delta$ (equipartition)",
           2: r"$W_0$ (concentration)"}
    for ax, pair, tag in ((axes[1, 0], [1, 2], "(c)"), (axes[1, 1], [0, 1], "(d)")):
        idx = np.ix_(pair, pair)
        for name, I, color in (("counts", info["I_counts"], OI["orange"]),
                               ("velocities", info["I_kin"], OI["sky"]),
                               ("both", info["I_counts"] + info["I_kin"], OI["black"])):
            xy = _ellipse(th[pair], np.linalg.inv(I)[idx], level)
            ax.plot(xy[0], xy[1], color=color, lw=1.5, label=name)
        ax.plot(*THETA_TRUE[pair], "*", color=OI["vermilion"], ms=10, mec="k",
                mew=0.4, label="truth")
        ax.plot(*th[pair], "o", color="k", ms=3)
        ax.set_xlabel(lab[pair[0]])
        ax.set_ylabel(lab[pair[1]])
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.legend(fontsize=6.5, loc="upper left")
        panel_label(ax, tag, loc="lower left")

    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_delta_recovery")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_delta_recovery.png", DOCS_FIGURE)


# --------------------------------------------------------------------------- #
def report_errors(label, I):
    cov = np.linalg.inv(I)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    print(f"  {label}: sigma = " + ", ".join(f"{nm} {s:.4g}" for nm, s in zip(NAMES, sd))
          + f"; corr(alpha,delta) {corr[0, 1]:+.3f}, corr(alpha,W0) {corr[0, 2]:+.3f}, "
          f"corr(delta,W0) {corr[1, 2]:+.3f}")
    return sd, corr


def observed_information(info_fn, theta, n, q, h):
    """H = -dU/dtheta at theta: central differences of the AD score at steps h and
    h/2, Richardson-extrapolated; returns H (symmetrised), its asymmetry and the
    h vs h/2 difference, both relative to sqrt(H_ii H_jj)."""
    def D(step):
        cols = [
            (np.asarray(info_fn(jnp.asarray(theta + s * e), n, q)["U"])
             - np.asarray(info_fn(jnp.asarray(theta - s * e), n, q)["U"])) / (2.0 * s)
            for s, e in zip(step, np.eye(theta.size))
        ]
        return -np.stack(cols, axis=1)

    D1, D2 = D(h), D(h / 2.0)
    H = (4.0 * D2 - D1) / 3.0
    scale = np.sqrt(np.outer(np.diag(H), np.diag(H)))
    asym = float(np.max(np.abs(H - H.T) / scale))
    rich = float(np.max(np.abs(D2 - D1) / scale))
    return 0.5 * (H + H.T), asym, rich


def pull_test(n_mocks, model, e_in, fitter, F, out):
    """Seeds 1..n_mocks: fit each mock from the truth; pulls against the forecast F."""
    sig = np.sqrt(np.diag(np.linalg.inv(F)))
    rows = []
    t0 = time.perf_counter()
    for seed in range(1, n_mocks + 1):
        d = draw(model, e_in, seed)
        th, it, last = fitter(jnp.asarray(THETA_TRUE), jnp.asarray(d["n"]), jnp.asarray(d["q"]))
        th = np.asarray(th)
        dth = th - THETA_TRUE
        rows.append(dict(seed=seed, theta=th.tolist(), iterations=int(it), last=float(last),
                         converged=bool(int(it) < MAX_ITER and float(last) <= STEP_TOL),
                         chi2=float(dth @ F @ dth)))
        if seed % 10 == 0:
            print(f"  pulls: {seed}/{n_mocks} ({time.perf_counter() - t0:.0f} s)", flush=True)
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
        print(f"  {nm}: mean pull {m:+.3f} (|.| <= {mean_tol:.3f}), sd {s:.3f} "
              f"(1 +- {sd_tol:.3f}), KS p {ks:.3f} [{'PASS' if good else 'FAIL'}]")
    ks_chi2 = float(stats.kstest(chi2, stats.chi2(3).cdf).pvalue)
    ok &= ks_chi2 > P_MIN
    print(f"  joint chi2_3: mean {chi2.mean():.2f}, KS p {ks_chi2:.3f}; "
          f"{sum(r['converged'] for r in rows)}/{N} converged")
    print(f"  PULL TEST: {'PASS' if ok else 'FAIL'}")
    with open(out, "w") as fh:
        json.dump(dict(forecast_sigma=sig.tolist(), mocks=rows, summary=summary,
                       ks_chi2=ks_chi2, passed=bool(ok)), fh, indent=1)
    print(f"  -> {out}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pulls", type=int, default=0, help="run the pull test on N mocks")
    ap.add_argument("--pulls-out", default=f"{OUTPUT_DIR}/demo_delta_recovery_pulls.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=" * 78)
    print("B2: IMF SLOPE, EQUIPARTITION AND CONCENTRATION FROM COUNTS AND <v^2>")
    print("=" * 78)
    model = build(jnp.asarray(THETA_TRUE))
    pi = np.asarray(model.N_frac_j)
    m_j = np.asarray(model.m_j)
    e_in = inner_edges(model)
    print(f"  truth alpha = {ALPHA_TRUE}, delta = {DELTA_TRUE}, W0 = {W0_TRUE}; g = {G_ORDER}, "
          f"N = {N_STARS}, r_c = {float(model.r_c)}, r_t = {float(model.r_t):.4f}")
    print(f"  m_j = {np.round(m_j, 4)} Msun; pi_j = {np.round(pi, 5)}; w_j = s_j/s = "
          f"{np.round(np.asarray(model.w_j), 4)}; central depth W0/w_j^2 = "
          f"{np.round(W0_TRUE / np.asarray(model.w_j) ** 2, 3)}; mu_tot = "
          f"{float(model.mu_tot):.5f}; central-fraction residual {float(model.residual):.1e}")
    for j in range(N_COMP):
        print(f"  shell edges, component {j} [r_c]: " + " ".join(f"{e:.3f}" for e in e_in[j]))

    info_fn = jax.jit(make_info_and_score(e_in))
    fitter = make_fitter(make_info_and_score(e_in))
    E = jnp.asarray(e_in)
    model_fn = {
        (ng, rt): jax.jit(lambda th, nj, ng=ng, rt=rt: shell_model(th, nj, E, ng, rt))
        for ng, rt in ((N_GL, RTOL), (2 * N_GL, RTOL), (N_GL, RTOL_CHECK))
    }

    # forecast at the truth (expected counts; M from the expected counts)
    n_j_exp = N_STARS * pi
    lnP0 = np.asarray(model_fn[N_GL, RTOL](jnp.asarray(THETA_TRUE), jnp.asarray(n_j_exp))["lnP"])
    n_exp = N_STARS * np.exp(lnP0)
    tf = time.perf_counter()
    o = info_fn(jnp.asarray(THETA_TRUE), jnp.asarray(n_exp), jnp.zeros((N_COMP, K_SHELLS)))
    I_c, I_k = np.asarray(o["I_counts"]), np.asarray(o["I_kin"])
    print(f"\n  FORECAST at the truth (expected data; compile + run {time.perf_counter() - tf:.1f} s)")
    print("  expected stars per shell: " + "; ".join(f"j={j} {n_exp[j, 0]:.0f}" for j in range(N_COMP)))
    report_errors("counts alone", I_c)
    report_errors("velocities alone", I_k)
    sd_fc, corr_fc = report_errors("both", I_c + I_k)
    print("  predicted: " + ", ".join(f"{nm} {PREDICTED_SIGMA[nm]}" for nm in NAMES))
    print(f"  per-star information (both)/N, diagonal: {np.round(np.diag(I_c + I_k) / N_STARS, 4)}")

    # mock
    ts = time.perf_counter()
    data = draw(model, e_in, SEED)
    t_draw_cold = time.perf_counter() - ts
    n, q = data["n"], data["q"]
    n_j = n.sum(axis=1)
    print(f"\n  MOCK (seed {SEED}, drawn in {t_draw_cold:.1f} s with compile): counts "
          f"{n_j.astype(int)}, M = {data['m_tot']:.3f} Msun (= sum n_j m_j: {float(n_j @ m_j):.3f}); "
          f"emptiest cell {n.min():.0f} stars; largest r {data['r_max']:.4f} "
          f"(r_t {float(model.r_t):.4f})")

    # 1. likelihood convergence at the truth
    ok = True
    th0 = jnp.asarray(THETA_TRUE)
    o32, o64, o12 = (model_fn[key](th0, jnp.asarray(n_j))
                     for key in ((N_GL, RTOL), (2 * N_GL, RTOL), (N_GL, RTOL_CHECK)))
    L32, L64, L12 = (minus2lnL(oo["lnP"], oo["mu"], oo["C"], n, q) for oo in (o32, o64, o12))
    se = np.sqrt(np.asarray(o32["C"]) / n_exp)
    d_ode = float(np.max(np.abs(np.asarray(o32["mu"]) - np.asarray(o32["mu_ode"])) / se))
    d_mu64 = float(np.max(np.abs(np.asarray(o64["mu"]) - np.asarray(o32["mu"])) / se))
    d_C64 = float(np.max(np.abs(np.asarray(o64["C"]) / np.asarray(o32["C"]) - 1.0)))
    good = abs(L64 - L32) < LNL_TOL and abs(L12 - L32) < LNL_TOL and d_ode < QUAD_TOL
    ok &= good
    print(f"\n  1. -2 ln L at the truth {L32:.6f}: 64 nodes changes it by {L64 - L32:+.1e}, "
          f"tolerance 1e-12 by {L12 - L32:+.1e} (< {LNL_TOL}); quadrature vs solve-state "
          f"shell means {d_ode:.1e} of their errors (< {QUAD_TOL}) "
          f"[{'PASS' if good else 'FAIL'}]")
    print(f"     (64 vs 32 nodes: means {d_mu64:.1e} of their errors, variances "
          f"{d_C64:.1e} relative)")

    # 2. the sampler draws what the model predicts
    G_c, X_m, dof_m = chi2_parts(o32["lnP"], o32["mu"], o32["C"], n, q)
    dof = N_COMP * K_SHELLS - 1 + dof_m
    p_true = float(stats.chi2.sf(G_c + X_m, dof))
    good = p_true > P_MIN
    ok &= good
    print(f"  2. truth vs mock: counts G = {G_c:.1f} ({N_COMP * K_SHELLS - 1} dof), means "
          f"chi2 = {X_m:.1f} ({dof_m} dof); total {G_c + X_m:.1f} on {dof}, p = {p_true:.3f} "
          f"[{'PASS' if good else 'FAIL'}]")
    z = (q - np.asarray(o32["mu"])) / np.sqrt(np.asarray(o32["C"]) / n)
    j_, k_ = np.unravel_index(np.argmax(np.abs(z)), z.shape)
    z_max = float(np.abs(z).max())
    p_any = 1.0 - (1.0 - 2.0 * stats.norm.sf(z_max)) ** z.size
    print(f"     largest mean residual: component {j_} shell {k_}, z = {z[j_, k_]:+.2f}; one at "
          f"least this large among {z.size} has probability {p_any:.2f}")
    G_lab = 2.0 * float(np.sum(n_j * np.log(n_j / N_STARS / pi)))
    print(f"     component split alone: G = {G_lab:.2f} (3 dof), p = {stats.chi2.sf(G_lab, 3):.3f}")

    # 3. fit
    tf = time.perf_counter()
    th, it, last = fitter(th0, jnp.asarray(n), jnp.asarray(q))
    th = np.asarray(th)
    t_fit = time.perf_counter() - tf
    conv = int(it) < MAX_ITER and float(last) <= STEP_TOL
    ok &= conv
    print(f"\n  3. Fisher scoring from the truth: {int(it)} steps, last step {float(last):.1e} "
          f"sigma ({t_fit:.1f} s with compile) [{'PASS' if conv else 'FAIL'}]")

    oh = info_fn(jnp.asarray(th), jnp.asarray(n), jnp.asarray(q))
    I_hat = np.asarray(oh["I_counts"] + oh["I_kin"])
    sd_I, _ = report_errors("expected information at theta_hat", I_hat)
    th_ = time.perf_counter()
    H, asym, rich = observed_information(info_fn, th, jnp.asarray(n), jnp.asarray(q), sd_fc)
    print(f"     observed information H = -dU/dtheta ({time.perf_counter() - th_:.1f} s): "
          f"asymmetry {asym:.1e}, Richardson correction {rich:.1e} of H")
    sd_hat, corr_hat = report_errors("observed information at theta_hat (quoted)", H)
    print(f"     H vs I(theta_hat): sigma differ by at most "
          f"{float(np.max(np.abs(sd_hat / sd_I - 1.0))):.2%}")
    report_errors("     counts alone at theta_hat", np.asarray(oh["I_counts"]))
    report_errors("     velocities alone at theta_hat", np.asarray(oh["I_kin"]))
    print("     param   truth    theta_hat     sigma      pull   forecast sigma   predicted")
    for i, nm in enumerate(NAMES):
        print(f"     {nm:6s} {THETA_TRUE[i]:6.3f} {th[i]:11.6f} {sd_hat[i]:9.6f} "
              f"{(th[i] - THETA_TRUE[i]) / sd_hat[i]:+7.2f}   {sd_fc[i]:10.6f}   "
              f"{PREDICTED_SIGMA[nm]:8.4f}")

    # 4. score at the truth
    ot = info_fn(th0, jnp.asarray(n), jnp.asarray(q))
    U0, I0 = np.asarray(ot["U"]), np.asarray(ot["I_counts"] + ot["I_kin"])
    S = float(U0 @ np.linalg.solve(I0, U0))
    p_S = float(stats.chi2.sf(S, 3))
    good = p_S > P_MIN
    ok &= good
    print(f"\n  4. score at the truth: U^T I^-1 U = {S:.2f} (chi2_3), p = {p_S:.3f} "
          f"[{'PASS' if good else 'FAIL'}]")

    # 5. recovery
    d = th - THETA_TRUE
    W = float(d @ H @ d)
    p_W = float(stats.chi2.sf(W, 3))
    good = p_W > P_MIN
    ok &= good
    print(f"  5. recovery: Wald (theta_hat - theta_0)^T H (theta_hat - theta_0) = {W:.2f} "
          f"(chi2_3), p = {p_W:.3f} [{'PASS' if good else 'FAIL'}]")

    # 6. goodness of fit at theta_hat
    G_h, X_h, _ = chi2_parts(oh["lnP"], oh["mu"], oh["C"], n, q)
    p_h = float(stats.chi2.sf(G_h + X_h, dof - 3))
    good = p_h > P_MIN
    ok &= good
    print(f"  6. at theta_hat: counts G = {G_h:.1f}, means chi2 = {X_h:.1f}; total "
          f"{G_h + X_h:.1f} on {dof - 3} dof, p = {p_h:.3f} [{'PASS' if good else 'FAIL'}]")

    # 7. one compile serves the next mock; warm per-mock cost
    ts = time.perf_counter()
    d1 = draw(model, e_in, 1)
    t_draw = time.perf_counter() - ts
    tf = time.perf_counter()
    th1, it1, last1 = fitter(th0, jnp.asarray(d1["n"]), jnp.asarray(d1["q"]))
    jax.block_until_ready(th1)
    t_fit_warm = time.perf_counter() - tf
    n_exec = fitter._cache_size()
    conv1 = int(it1) < MAX_ITER and float(last1) <= STEP_TOL
    good = conv1 and n_exec == 1
    ok &= good
    print(f"  7. second mock (seed 1): {int(it1)} steps, last {float(last1):.1e} sigma; fitter "
          f"executables {n_exec}; draw {t_draw:.1f} s + fit {t_fit_warm:.1f} s = "
          f"{t_draw + t_fit_warm:.1f} s per mock warm [{'PASS' if good else 'FAIL'}]")

    # figure
    m_hat = build(jnp.asarray(th))
    sol = m_hat.solution
    r_t_hat = float(m_hat.r_t)
    rg = np.geomspace(0.02, 0.999 * r_t_hat, 240)
    sj2 = np.asarray(scales(m_hat, jnp.asarray(n_j)))
    u2 = np.asarray(sol.mean_square_speed_components(jnp.asarray(rg) / m_hat.r_c)).T
    cdf = np.asarray(sol.component_mass(jnp.asarray(rg) / m_hat.r_c) / sol.nu_j).T
    make_figure(e_in, data,
                dict(theta=th, mu=np.asarray(oh["mu"]), C=np.asarray(oh["C"]), r_t=r_t_hat,
                     m_j=np.asarray(m_hat.m_j)),
                dict(r=rg, sigma=np.sqrt(sj2[:, None] * u2 / 3.0), cdf=cdf),
                dict(I_counts=np.asarray(oh["I_counts"]), I_kin=np.asarray(oh["I_kin"])))
    print(f"\n  figure -> {OUTPUT_DIR}/demo_delta_recovery.png, {DOCS_FIGURE}")

    if args.pulls:
        print(f"\n  PULL TEST ({args.pulls} mocks, seeds 1-{args.pulls})")
        ok &= pull_test(args.pulls, model, e_in, fitter, I_c + I_k, args.pulls_out)

    print(f"\n  wall {time.perf_counter() - t0:.0f} s")
    print("  B2 DEMO: ALL PASS" if ok else "  B2 DEMO: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
