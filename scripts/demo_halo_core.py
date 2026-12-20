#!/usr/bin/env python
r"""B3 -- Halo + core: the mass split, halo anisotropy radius, halo size and cluster
mass of a two-population cluster from projected positions and 3-D velocities, with
population membership unknown, noisy or known.

Truth (Engine B: prescribed densities -> one shared Poisson solve -> one Eddington DF
per population): an untruncated Plummer halo (r_h = 2 pc, Osipkov-Merritt r_a = 3 pc,
stellar mass 0.5 Msun) and an untruncated isotropic Plummer core (scale radius 0.8 pc,
1.0 Msun), the halo holding a fraction t = 0.6 of the mass. Untruncated (r_t = inf), so
the model is an equilibrium: each population's DF reproduces its whole density and
vanishes at escape. Fitted: theta = (t, r_a, r_h, M), M the cluster mass.

Data (one mock per seed, N stars, no measurement errors): for each star the projected
radius R from the cluster centre and the velocity (v_R, v_T, v_los): two proper-motion
components (on-sky radial and tangential, at a known distance) and the line-of-sight
velocity. The line-of-sight position is not observed. Three cases on the same stars:
  none    -- no membership information: each star is a mixture of the populations;
  colour  -- a colour c_i drawn from N(mu_j, sigma_c) with mu_1 - mu_0 = 2 sigma_c
             (Anna, 2026-12-19): at equal numbers 16% of stars sit on the wrong side;
  labels  -- each star's population known.

Likelihood (per star, unbinned; progenax.kinematics.projected_likelihood):

    ln L = sum_i ln sum_j pi_j p_j(R_i, v_i) l_ij,
    p_j(R, v) = 2 pi R int f_j(Q) dz / (m_j (G M)^{3/2}),
    Q = Psi(r) - s^2/2 - |x cross s|^2/(2 r_a^2),   s = v/sqrt(G M),

pi_j the number fractions (f_j/m_j normalized, f = (t, 1 - t)), l_ij = p(c_i | j) the
membership likelihood (1 for none; the Gaussian colour density; 0 or 1 for labels). The
line-of-sight integral runs over the bound stretches Q > 0, found once per parameter
point and certified per star to 1e-8; the derivatives at fixed nodes are exact because
f vanishes at the stretch ends. The number of stars N is fixed: the likelihood is
conditional on it, and M is measured by the velocities through G M alone.

Fit: BFGS on -ln L, started from the outer-product-of-gradients information
I = sum_i g_i g_i^T, g_i = d ln L_i/d theta (forward mode) and updated with each step's
change in the score U; the nodes found again at every step (warm-started from the
previous step's); started at the truth, stopped when every component of the next step
is below 1e-3 of its standard error, at most 30 steps (4 to 7 at 3,000 stars). The
numerical floor sits below that: each star's ln p is certified to 1e-8, and re-finding
the nodes moves the maximum by about sqrt(2 N 1e-8) sigma at most, 0.008 sigma for
3,000 stars if every error pointed the same way. Errors are I(theta_hat)^{-1/2}.

Prediction (written 2026-12-19 before the first fit, from the score test at the truth
on a 3,000-star mock: outer-product information at the truth). sigma(t, r_a, r_h, M):
none (0.053, 0.11 pc, 0.074 pc, 31 Msun); labels (0.0096, 0.095 pc, 0.034 pc, 24 Msun).
Colour in between and closer to labels for t: a 2 sigma_c colour gap classifies 84% of
stars correctly on its own, so sigma_t(colour) about 0.02 to 0.03. M is measured by the
velocity scale of all stars, members or not, so it barely depends on the case; r_a
comes from the halo's velocity anisotropy, which the kinematics also use to separate the
populations, so it gains little from labels. All errors scale as N^{-1/2}.

Checks (frozen 2026-12-19 before the first run; exit 0 = all pass):
  1. every sight line's integral is certified to 1e-8 (the node pass raises otherwise);
  2. score at the truth, each case: U^T I^{-1} U against chi^2_4, p > 0.01;
  3. each fit converges;
  4. recovery, each case: (theta_hat - theta_0)^T I(theta_hat) (theta_hat - theta_0)
     against chi^2_4, p > 0.01, with M_0 the mock's realized mass;
  5. information order: sigma_t(labels) < sigma_t(colour) < sigma_t(none).

Pull test (--pulls K; not run by default): mocks with seeds 1..K, each fitted in all
three cases from the truth; pulls (theta_hat - theta_0)/sigma_hat with each fit's own
errors. Pass (frozen with the checks above): for each case and parameter the mean pull
within 3/sqrt(K) of 0, the standard deviation within 3/sqrt(2(K-1)) of 1, a
Kolmogorov-Smirnov test against N(0, 1) with p > 0.01; a KS test of the joint chi^2
against chi^2_4 with p > 0.01; every fit converges.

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

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import MultiComponentCluster, PlummerProfile
from progenax.kinematics.projected_likelihood import (
    mixture_log_likelihood,
    projected_log_density_from,
    sight_line_nodes_from,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/halo_core.png"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2
KMS = STELLAR.velocity_scale_km_s  # km/s per pc/Myr

T_TRUE, R_A_TRUE, R_H_TRUE = 0.6, 3.0, 2.0
NAMES = ("t", "r_a", "r_h", "M")
UNITS = ("", " pc", " pc", " Msun")
CORE_A = 0.8  # pc, the core's Plummer scale radius
R_H_CORE = CORE_A / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # its half-mass radius, 1.044 pc
M_J = (0.5, 1.0)
N_STARS = 3_000
SEED = 0
COLOUR_GAP = 2.0  # (mu_1 - mu_0)/sigma_c
CASES = ("none", "colour", "labels")
STEP_TOL, MAX_ITER = 1e-3, 30
P_MIN = 0.01
VERBOSE = False


# --------------------------------------------------------------------------- #
# Model and data
# --------------------------------------------------------------------------- #
def build(theta3):
    """The Engine-B cluster at (t, r_a, r_h), untruncated (r_t = inf)."""
    t, r_a, r_h = theta3[0], theta3[1], theta3[2]
    return MultiComponentCluster.from_density_profiles(
        [PlummerProfile(r_h=r_h), PlummerProfile(r_h=R_H_CORE)],
        jnp.stack([t, 1.0 - t]),
        m_j=jnp.asarray(M_J),
        r_a_j=jnp.stack([r_a, jnp.asarray(jnp.inf)]),
        r_t=jnp.inf,
    )


def mock(model, seed, n_stars):
    """Projected positions and velocities, populations, colours; the realized mass."""
    ic = model.sample_cluster(jax.random.PRNGKey(seed), n_stars=n_stars, G=G)
    x, v = np.asarray(ic.positions), np.asarray(ic.velocities)
    comp = np.asarray(ic.component_id)
    R = np.hypot(x[:, 0], x[:, 1])
    e = x[:, :2] / R[:, None]
    V = np.stack(
        [
            v[:, 0] * e[:, 0] + v[:, 1] * e[:, 1],
            -v[:, 0] * e[:, 1] + v[:, 1] * e[:, 0],
            v[:, 2],
        ],
        axis=1,
    )
    rng = np.random.default_rng(10_000 + seed)
    colour = COLOUR_GAP * comp + rng.standard_normal(comp.size)  # units of sigma_c
    lm = {
        "none": None,
        "colour": -0.5 * (colour[:, None] - COLOUR_GAP * np.arange(2)[None]) ** 2,
        "labels": np.where(np.arange(2)[None] == comp[:, None], 0.0, -np.inf),
    }
    return dict(
        R=R,
        V=V,
        comp=comp,
        colour=colour,
        log_membership=lm,
        M=float(np.sum(np.asarray(ic.masses))),
    )


def nodes_at(theta, d, start=None, parts=None):
    """Bound-stretch nodes per population; ``start``: the nodes of the previous
    Fisher step (warm start); ``parts``: the model at theta if already built."""
    if parts is None:
        parts = model_parts_jit(jnp.asarray(theta[:3]))
    pot, dfs, r_a_j, _, _ = parts
    s = d["V"] / np.sqrt(G * theta[3])
    return [
        sight_line_nodes_from(
            pot, dfs[j], r_a_j[j], d["R"], s, start=None if start is None else start[j]
        )
        for j in range(2)
    ]


def model_parts(theta3):
    """The data-free part of the likelihood at (t, r_a, r_h): the shared potential,
    each population's DF, anisotropy radius, mass fraction, and the number
    fractions. The costly part (one Poisson solve, two Eddington inversions)."""
    model = build(theta3)
    st = model.engine_b
    return (
        st.potential,
        tuple(st.component_df(j) for j in range(2)),
        st.r_a_j,
        st.potential.mass_fractions,
        model.N_frac_j,
    )


model_parts_jit = eqx.filter_jit(model_parts)


@eqx.filter_jit
def parts_and_tangents(theta3):
    """The parts and their derivatives along t, r_a, r_h (forward mode), compiled
    once: nothing here depends on the data or on the nodes."""
    eye = jnp.eye(3)
    p = model_parts(theta3)
    dp = eqx.filter_vmap(lambda e: eqx.filter_jvp(model_parts, (theta3,), (e,))[1])(eye)
    return p, dp


def _per_star(parts, M, R, V, nodes, log_membership):
    pot, dfs, r_a_j, m_j, n_frac = parts
    lnGM = jnp.log(G * M)
    s = V * jnp.exp(-0.5 * lnGM)
    lp = (
        jnp.stack(
            [
                projected_log_density_from(
                    pot, dfs[j], r_a_j[j], m_j[j], R, s, nodes[j]
                )
                for j in range(2)
            ]
        )
        - 1.5 * lnGM
    )
    return mixture_log_likelihood(lp, jnp.log(n_frac), log_membership)


@eqx.filter_jit
def per_star_and_jac(parts, dparts, M, R, V, nodes, log_membership):
    """Per-star ln L and its derivatives in (t, r_a, r_h, M): forward mode through
    the per-star sum only, with the parts' tangents supplied (compiled per node
    bucket, small)."""

    def f(p, m):
        return _per_star(p, m, R, V, nodes, log_membership)

    val = f(parts, M)
    jac3 = eqx.filter_vmap(lambda dp: eqx.filter_jvp(f, (parts, M), (dp, 0.0))[1])(
        dparts
    )
    zero = jax.tree.map(jnp.zeros_like, eqx.filter(parts, eqx.is_inexact_array))
    jacM = eqx.filter_jvp(f, (parts, M), (zero, jnp.ones_like(M)))[1]
    return val, jnp.concatenate([jac3, jacM[None]]).T


def _jnodes(nodes):
    return [{k: jnp.asarray(n[k]) for k in ("star", "z", "w")} for n in nodes]


def info_and_score(theta, d, case, start=None):
    parts, dparts = parts_and_tangents(jnp.asarray(theta[:3]))
    raw = nodes_at(theta, d, start, parts)
    nodes = _jnodes(raw)
    lm = d["log_membership"][case]
    lm = None if lm is None else jnp.asarray(lm)
    val, J = per_star_and_jac(
        parts,
        dparts,
        jnp.asarray(theta[3]),
        jnp.asarray(d["R"]),
        jnp.asarray(d["V"]),
        nodes,
        lm,
    )
    J = np.asarray(J)
    return J.T @ J, J.sum(axis=0), float(np.sum(np.asarray(val))), raw


def fit(theta0, d, case, it=1, start=None, prev=None):
    """Maximum likelihood by BFGS on -ln L, started from the outer-product
    information I (the scoring matrix) and updated with each step's change in the
    score; nodes re-found each step, warm-started from the previous step's.

    Stops when every component of the next step is below STEP_TOL of its standard
    error, and returns that point with the information there (the maximum lies
    within STEP_TOL sigma of it). Recursion on the host: one call per step, at
    most MAX_ITER.
    """
    th = np.array(theta0, dtype=float)
    I, U, lnL, raw = info_and_score(th, d, case, start)
    if prev is None:
        B = I
    else:
        ds, U_prev, B_prev = prev
        y = U_prev - U  # change in the gradient of -ln L
        Bs = B_prev @ ds
        # the BFGS update keeps B positive definite when y.ds > 0, which holds
        # wherever ln L is concave along the step; otherwise the update is skipped
        B = (
            B_prev + np.outer(y, y) / (y @ ds) - np.outer(Bs, Bs) / (ds @ Bs)
            if y @ ds > 0.0
            else B_prev
        )
    step = np.linalg.solve(B, U)
    rel = float(np.max(np.abs(step) / np.sqrt(np.diag(np.linalg.inv(I)))))
    if VERBOSE:
        print(
            f"    step {it}: max |step|/sigma {rel:.2e} ({time.perf_counter():.1f})",
            flush=True,
        )
    if rel >= STEP_TOL and it < MAX_ITER:
        return fit(th + step, d, case, it + 1, raw, (step, U, B))
    return dict(
        theta=th,
        I=I,
        U=U,
        lnL=lnL,
        iterations=it,
        last=rel,
        converged=bool(rel < STEP_TOL),
    )


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
def _ellipse(mean, cov, level):
    a = np.linspace(0.0, 2.0 * np.pi, 300)
    L = np.linalg.cholesky(cov)
    return mean[:, None] + np.sqrt(level) * (L @ np.stack([np.cos(a), np.sin(a)]))


def make_figure(d, fits, theta0, post):
    import matplotlib.pyplot as plt

    apply_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.5))
    col = {"none": OI["vermilion"], "colour": OI["green"], "labels": OI["blue"]}
    lvl = stats.chi2(2).ppf(stats.chi2(1).cdf(1.0))  # 1-sigma for each 2-D marginal

    ax = axes[0]
    halo = d["comp"] == 0

    def scatter(case, mk):
        p = post[case]
        ax.scatter(
            d["R"][halo],
            p[halo],
            s=3,
            marker=mk,
            color=col[case],
            alpha=0.35,
            lw=0,
            label=f"{case}: halo stars",
        )
        ax.scatter(
            d["R"][~halo],
            p[~halo],
            s=3,
            marker=mk,
            color=OI["black"],
            alpha=0.25,
            lw=0,
            label=f"{case}: core stars" if case == "none" else None,
        )

    [scatter(c, m) for c, m in (("none", "o"), ("colour", "s"))]
    ax.set_xscale("log")
    ax.set_xlabel(r"projected radius $R$ (pc)")
    ax.set_ylabel(r"$P(\mathrm{halo}\mid R, \mathbf{v}, c)$ at $\hat\theta$")
    ax.legend(fontsize=6.5, loc="lower right", markerscale=3)
    panel_label(ax, "(a)")

    lab = (
        r"$t$ (halo mass fraction)",
        r"$r_a$ (pc)",
        r"$r_h$ (pc)",
        r"$M$ ($M_\odot$)",
    )

    def ellipse(ax, case, i, k):
        f = fits[case]
        cov = np.linalg.inv(f["I"])[np.ix_([i, k], [i, k])]
        e = _ellipse(f["theta"][[i, k]], cov, lvl)
        ax.plot(e[0], e[1], color=col[case], lw=1.2, label=case)
        ax.plot(*f["theta"][[i, k]], "o", color=col[case], ms=3)

    def panel(ax, i, k, tag):
        [ellipse(ax, c, i, k) for c in CASES]
        ax.plot(theta0[i], theta0[k], "k+", ms=9, mew=1.4, label="truth")
        ax.set_xlabel(lab[i])
        ax.set_ylabel(lab[k])
        panel_label(ax, tag)

    panel(axes[1], 0, 2, "(b)")
    panel(axes[2], 1, 3, "(c)")
    axes[1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_halo_core")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_halo_core.png", DOCS_FIGURE)


def halo_posterior(theta, d, case):
    """P(halo | R, v, c) per star at theta."""
    nodes = _jnodes(nodes_at(theta, d))
    pot, dfs, r_a_j, m_j, n_frac = model_parts_jit(jnp.asarray(theta[:3]))
    s = jnp.asarray(d["V"]) / jnp.sqrt(G * theta[3])
    R = jnp.asarray(d["R"])
    lp = (
        np.stack(
            [
                np.asarray(
                    projected_log_density_from(
                        pot, dfs[j], r_a_j[j], m_j[j], R, s, nodes[j]
                    )
                )
                for j in range(2)
            ],
            axis=1,
        )
        + np.log(np.asarray(n_frac))[None]
    )
    lm = d["log_membership"][case]
    if lm is not None:
        lp = lp + lm
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p[:, 0] / p.sum(axis=1)


# --------------------------------------------------------------------------- #
# Pull test
# --------------------------------------------------------------------------- #
def pull_test(n_mocks, model, n_stars, out):
    rows = fit_mocks(range(1, n_mocks + 1), model, n_stars, out)
    return summarize_pulls(rows, out)


def fit_mocks(seeds, model, n_stars, out):
    """Fit each seed's mock in all cases; rows saved to ``out`` as they come."""
    rows = []
    t0 = time.perf_counter()
    seeds = list(seeds)

    def one_case(d, th0, case, start):
        f = fit(th0, d, case, start=start)
        sig = np.sqrt(np.diag(np.linalg.inv(f["I"])))
        dth = f["theta"] - th0
        return dict(
            theta=f["theta"].tolist(),
            sigma=sig.tolist(),
            pull=(dth / sig).tolist(),
            chi2=float(dth @ f["I"] @ dth),
            iterations=f["iterations"],
            converged=f["converged"],
        )

    def one_mock(seed):
        d = mock(model, seed, n_stars)
        th0 = np.array([T_TRUE, R_A_TRUE, R_H_TRUE, d["M"]])
        # the three fits start at the same point: one full root search serves all
        start = nodes_at(th0, d)
        rows.append(
            dict(
                seed=seed,
                M_true=d["M"],
                **{c: one_case(d, th0, c, start) for c in CASES},
            )
        )
        print(
            f"  pulls: seed {seed}, {len(rows)}/{len(seeds)} "
            f"({time.perf_counter() - t0:.0f} s)",
            flush=True,
        )
        with open(out, "w") as fh:
            json.dump(dict(mocks=rows, partial=True), fh)

    [one_mock(seed) for seed in seeds]
    return rows


def summarize_pulls(rows, out):
    """Pull statistics per case and parameter against the frozen criteria."""
    rows = sorted(rows, key=lambda r: r["seed"])
    K = len(rows)
    mean_tol, sd_tol = 3.0 / np.sqrt(K), 3.0 / np.sqrt(2.0 * (K - 1))

    def parameter(case, pulls, i, nm):
        m, s = float(pulls[:, i].mean()), float(pulls[:, i].std(ddof=1))
        ks = float(stats.kstest(pulls[:, i], "norm").pvalue)
        good = abs(m) <= mean_tol and abs(s - 1.0) <= sd_tol and ks > P_MIN
        print(
            f"  [{case}] {nm}: mean pull {m:+.3f} (|.| <= {mean_tol:.3f}), "
            f"sd {s:.3f} (1 +- {sd_tol:.3f}), KS p {ks:.3f} "
            f"[{'PASS' if good else 'FAIL'}]"
        )
        return dict(mean=m, sd=s, ks_p=ks, pass_=good)

    def case_summary(case):
        pulls = np.array([r[case]["pull"] for r in rows])
        chi2 = np.array([r[case]["chi2"] for r in rows])
        conv = all(r[case]["converged"] for r in rows)
        out_ = {nm: parameter(case, pulls, i, nm) for i, nm in enumerate(NAMES)}
        ks_chi2 = float(stats.kstest(chi2, stats.chi2(4).cdf).pvalue)
        print(
            f"  [{case}] joint chi2_4: mean {chi2.mean():.2f}, KS p {ks_chi2:.3f}; "
            f"{'all' if conv else 'NOT all'} converged"
        )
        out_["ks_chi2"] = ks_chi2
        out_["pass_"] = (
            conv and ks_chi2 > P_MIN and all(out_[nm]["pass_"] for nm in NAMES)
        )
        return out_

    summary = {c: case_summary(c) for c in CASES}
    ok = all(summary[c]["pass_"] for c in CASES)
    print(f"  PULL TEST: {'PASS' if ok else 'FAIL'}")
    with open(out, "w") as fh:
        json.dump(dict(mocks=rows, summary=summary, passed=bool(ok)), fh, indent=1)
    print(f"  -> {out}")
    return ok


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-stars", type=int, default=N_STARS)
    ap.add_argument("--pulls", type=int, default=0, help="run the pull test on K mocks")
    ap.add_argument("--pulls-out", default=f"{OUTPUT_DIR}/demo_halo_core_pulls.json")
    ap.add_argument(
        "--pull-seeds",
        default=None,
        help="worker: fit the mocks with seeds A..B (inclusive, 'A:B') and save rows "
        "to --pulls-out; nothing else runs",
    )
    ap.add_argument(
        "--pulls-merge",
        nargs="+",
        default=None,
        help="summarize the rows of worker files (must cover seeds 1..K once each) "
        "into --pulls-out",
    )
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print every Fisher step")
    args = ap.parse_args()
    global VERBOSE
    VERBOSE = args.verbose
    if args.pull_seeds:
        a, b = (int(x) for x in args.pull_seeds.split(":"))
        model = build(jnp.asarray([T_TRUE, R_A_TRUE, R_H_TRUE]))
        fit_mocks(range(a, b + 1), model, args.n_stars, args.pulls_out)
        return 0
    if args.pulls_merge:
        rows = [r for f in args.pulls_merge for r in json.load(open(f))["mocks"]]
        seeds = sorted(r["seed"] for r in rows)
        if seeds != list(range(1, len(seeds) + 1)):
            raise ValueError(f"worker files do not cover seeds 1..K once: {seeds}")
        print(
            f"\n  PULL TEST ({len(rows)} mocks, seeds 1-{len(rows)}, three cases each)"
        )
        return 0 if summarize_pulls(rows, args.pulls_out) else 1

    t0 = time.perf_counter()
    print("=" * 78)
    print(
        "B3: HALO + CORE -- (t, r_a, r_h, M) FROM PROJECTED POSITIONS AND 3-D VELOCITIES"
    )
    print("=" * 78)
    model = build(jnp.asarray([T_TRUE, R_A_TRUE, R_H_TRUE]))
    pi = np.asarray(model.N_frac_j)
    d = mock(model, SEED, args.n_stars)
    theta0 = np.array([T_TRUE, R_A_TRUE, R_H_TRUE, d["M"]])
    print(
        f"  truth t = {T_TRUE}, r_a = {R_A_TRUE} pc, r_h = {R_H_TRUE} pc; core Plummer "
        f"a = {CORE_A} pc; m_j = {M_J} Msun; number fractions {np.round(pi, 4)}"
    )
    print(
        f"  mock seed {SEED}: N = {args.n_stars}, halo stars {int(np.sum(d['comp'] == 0))}, "
        f"realized M = {d['M']:.1f} Msun; colour gap {COLOUR_GAP} sigma_c"
    )
    ok = True

    nd = nodes_at(theta0, d)  # check 1: raises unless every sight line is certified

    def node_report(j, n):
        lv, ct = np.unique(n["levels"], return_counts=True)
        print(
            f"  [1] population {j}: nodes per stretch {dict(zip(lv.tolist(), ct.tolist()))}; "
            f"at most {int(n['n_pieces'].max())} bound stretches; "
            f"Chebyshev tail {n['cheb_error']:.1e}  [PASS]"
        )

    [node_report(j, n) for j, n in enumerate(nd)]

    def run_case(case):
        I0, U0, _, _ = info_and_score(theta0, d, case)
        q = float(U0 @ np.linalg.solve(I0, U0))
        p = float(stats.chi2(4).sf(q))
        good_score = p > P_MIN
        print(f"\n  [{case}]")
        print(
            f"  [2] score at the truth: U^T I^-1 U = {q:.2f} (chi2_4), p = {p:.3f} "
            f"[{'PASS' if good_score else 'FAIL'}]"
        )
        tf = time.perf_counter()
        f = fit(theta0, d, case)
        print(
            f"  [3] fit: {f['iterations']} steps, last step {f['last']:.1e} sigma, "
            f"{time.perf_counter() - tf:.0f} s [{'PASS' if f['converged'] else 'FAIL'}]"
        )
        cov = np.linalg.inv(f["I"])
        sig = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sig, sig)
        dth = f["theta"] - theta0
        q = float(dth @ f["I"] @ dth)
        p = float(stats.chi2(4).sf(q))
        good = p > P_MIN
        print(
            "  "
            + "; ".join(
                f"{nm} = {v:.4f} +- {s:.4f}{u} (pull {(v - v0) / s:+.2f})"
                for nm, v, s, u, v0 in zip(NAMES, f["theta"], sig, UNITS, theta0)
            )
        )
        print(
            f"  correlations: t-r_h {corr[0, 2]:+.3f}, t-M {corr[0, 3]:+.3f}, "
            f"r_a-r_h {corr[1, 2]:+.3f}, r_a-M {corr[1, 3]:+.3f}, r_h-M {corr[2, 3]:+.3f}"
        )
        print(
            f"  [4] recovery: chi2_4 = {q:.2f}, p = {p:.3f} [{'PASS' if good else 'FAIL'}]"
        )
        return f, sig, bool(good_score and f["converged"] and good)

    results = {c: run_case(c) for c in CASES}
    fits = {c: results[c][0] for c in CASES}
    sigmas = {c: results[c][1] for c in CASES}
    ok &= all(results[c][2] for c in CASES)

    order = sigmas["labels"][0] < sigmas["colour"][0] < sigmas["none"][0]
    ok &= order
    print(
        f"\n  [5] sigma_t: labels {sigmas['labels'][0]:.4f} < colour "
        f"{sigmas['colour'][0]:.4f} < none {sigmas['none'][0]:.4f} "
        f"[{'PASS' if order else 'FAIL'}]"
    )

    if not args.no_figure:
        post = {c: halo_posterior(fits[c]["theta"], d, c) for c in ("none", "colour")}
        make_figure(d, fits, theta0, post)
        print(f"\n  figure -> {OUTPUT_DIR}/demo_halo_core.png, {DOCS_FIGURE}")

    if args.pulls:
        print(
            f"\n  PULL TEST ({args.pulls} mocks, seeds 1-{args.pulls}, three cases each)"
        )
        ok &= pull_test(args.pulls, model, args.n_stars, args.pulls_out)

    print(f"\n  wall {time.perf_counter() - t0:.0f} s")
    print("  B3 DEMO: ALL PASS" if ok else "  B3 DEMO: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
