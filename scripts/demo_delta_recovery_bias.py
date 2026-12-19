#!/usr/bin/env python
r"""B2d -- What a wrong IMF slope does to the inferred equipartition.

The B2 model and likelihood (``demo_delta_recovery.py``: multimass LIMEPY, alpha =
2.3, delta = 0.4, W0 = 5, g = 1, N = 1e5; cell counts and shell means of v^2). An
observer freezes the IMF slope at a wrong value alpha_a and fits (delta, W0). Their
estimate converges, as N grows, to the pseudo-true point (delta*, W0*)(alpha_a): the
root of the expected score in (delta, W0) under the truth,

    E_0[U_eta(alpha_a, eta)] = sum_jk N P0_jk d_eta ln P_jk
                             + sum_jk N P0_jk J_jk (mu0_jk - mu_jk) / C_jk = 0,

eta = (delta, W0), which is the fit to the noise-free expected data (n = N P0,
q = mu0; B6's construction), not an average over mocks. M(theta) = sum_j n_j m_j(theta)
with the expected counts n_j = N pi0_j.

Reported, for alpha_a on [1.9, 2.7]:
  * the bias curve delta*(alpha_a), W0*(alpha_a), and its slope at the truth by the
    implicit-function theorem, d eta* / d alpha = -I_eta,eta^-1 I_eta,alpha (I the
    expected information at the truth);
  * the bias non-centrality per star lambda_1 = (delta* - delta_0)^2 / v_delta, with
    v_delta = N [I_eta,eta^-1]_delta,delta the per-star variance of delta with alpha
    frozen: the bias reaches 3 sigma at N_3sigma = 9 / lambda_1; the same for W0
    (added after the first run, when the W0 bias proved the larger);
  * what the data say about the wrong slope: the per-star expected excess of
    -2 ln L at the pseudo-true point over the truth, split into the component split
    (label counts: 2 sum pi0 ln(pi0/pi)), and the radii and velocities
    (2 sum P0 ln(p0/p) + sum P0 (mu0 - mu)^2 / C). Each is the non-centrality of the
    one-degree-of-freedom test that frees alpha, so 9 / Lambda_1 is the number of stars
    at which that part of the data rejects alpha_a at 3 sigma.

Fit: Newton's method on the (delta, W0) score in one jitted lax.while_loop, the
Hessian H = -dU/d eta by central differences of the AD score at steps of one
conditional standard error (second derivatives through the central-fraction solve
are not qualified for AD), stopped when every step is below 1e-10 of its standard
error. The first run (2026-12-18) used Fisher scoring, eta <- eta + I^-1 U, as the B2
fit does; it failed check 1 at alpha_a = 2.10 (100 steps) and needed 10-35 steps
elsewhere. Scoring converges at the rate of the spectral radius of 1 - I^-1 H, which
is about N^-1/2 for a correct model but set by the misfit for a wrong one; the run
prints that rate at each pseudo-true point.

Prediction (written 2026-12-18 before the first run of this script). A wrong alpha
changes the model's velocity scale through M(alpha) (d ln M / d alpha ~ -0.15) and
barely changes the mass ratios mu_j; the fit absorbs the scale mainly in W0, which
sets mu_tot, and through their -0.7 correlation in delta. Predicted
|d delta* / d alpha| ~ 0.1-0.3 and |d W0* / d alpha| ~ 0.3-1, so for
|alpha_a - alpha_0| = 0.1 the delta bias reaches 3 sigma at N ~ 1e5-1e6. The
component split, which measures alpha to 0.0045 at N = 1e5, rejects that alpha_a at
N ~ 9 / (0.5 x 0.01) ~ 2e3.

Checks (frozen 2026-12-18 before the first run; exit 0 = all pass):
  1. every pseudo-true fit converges (Fisher scoring on (delta, W0) from the
     previous grid point, every step below 1e-10 of its standard error within 100
     iterations; Newton's method since the second run, criterion unchanged);
  2. at alpha_a = alpha_0 the pseudo-true point is the truth to 1e-6 of sigma;
  3. the slope by the implicit-function theorem agrees with central differences of
     the pseudo-true points at alpha_0 +- 0.01: the difference, times sigma(alpha),
     below 1e-3 of the conditional sigma (delta and W0);
  4. mock check at alpha_a = 2.4: 20 mocks (seeds 1-20) fitted with alpha frozen;
     the mean of (delta_hat, W0_hat) against (delta*, W0*) by Hotelling's T^2 with
     the mocks' own covariance, p > 0.01.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery_bias.py
"""

import os
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import demo_delta_recovery as b2  # noqa: E402
from _plotstyle import OI, apply_pub_style, panel_label, save_fig  # noqa: E402

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/imf_equip_bias.png"
ALPHA_GRID = np.round(np.arange(1.9, 2.7001, 0.05), 10)
H_FD = 0.01
ALPHA_CHECK, N_CHECK = 2.4, 20
SLOPE_TOL = 1e-3
P_MIN = 0.01


def make_conditional_newton(info_and_score, h):
    """Newton's method on the (delta, W0) score with alpha = theta0[0] frozen, in one
    jitted while_loop; the data are arguments. H = -dU_eta/d eta by central differences
    of the AD score at steps h (one per parameter, evaluated in sequence by lax.map).
    Returns theta, steps, last step in sigma, and H and I at the last iterate."""
    hv = jnp.asarray(h)
    shifts = jnp.concatenate([jnp.eye(3)[1:] * hv[:, None], -jnp.eye(3)[1:] * hv[:, None]])

    def fit(theta0, n, q):
        def U_eta(th):
            return info_and_score(th, n, q)["U"][1:]

        def body(state):
            th, it, _, _, _ = state
            o = info_and_score(th, n, q)
            I = (o["I_counts"] + o["I_kin"])[1:, 1:]
            Us = jax.lax.map(lambda d: U_eta(th + d), shifts)
            H = -((Us[:2] - Us[2:]) / (2.0 * hv[:, None])).T
            step = jnp.linalg.solve(H, o["U"][1:])
            sig = jnp.sqrt(jnp.diag(jnp.linalg.inv(I)))
            return th.at[1:].add(step), it + 1, jnp.max(jnp.abs(step) / sig), H, I

        def cond(state):
            return (state[1] < b2.MAX_ITER) & (state[2] > b2.STEP_TOL)

        init = (theta0, 0, jnp.inf, jnp.eye(2), jnp.eye(2))
        return jax.lax.while_loop(cond, body, init)

    return jax.jit(fit)


def misfit_per_star(o_star, P0, mu0):
    """Per-star expected excess of -2 ln L at a pseudo-true point: label split, radii,
    velocities."""
    lnP, mu, C = (np.asarray(o_star[k]) for k in ("lnP", "mu", "C"))
    pi0, pi = P0.sum(axis=1), np.exp(lnP).sum(axis=1)
    p0, p = P0 / pi0[:, None], np.exp(lnP) / pi[:, None]
    lab = 2.0 * float(np.sum(pi0 * np.log(pi0 / pi)))
    rad = 2.0 * float(np.sum(P0 * np.log(p0 / p)))
    kin = float(np.sum(P0 * (mu0 - mu) ** 2 / C))
    return lab, rad, kin


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("B2d: PSEUDO-TRUE (delta, W0) WHEN THE IMF SLOPE IS FROZEN AT A WRONG VALUE")
    print("=" * 78)
    N = b2.N_STARS
    model = b2.build(jnp.asarray(b2.THETA_TRUE))
    pi0 = np.asarray(model.N_frac_j)
    e_in = b2.inner_edges(model)
    E = jnp.asarray(e_in)
    info_fn = jax.jit(b2.make_info_and_score(e_in))
    model_fn = jax.jit(lambda th, nj: b2.shell_model(th, nj, E))

    # expected data at the truth
    th0 = jnp.asarray(b2.THETA_TRUE)
    n_j0 = N * pi0
    o0 = model_fn(th0, jnp.asarray(n_j0))
    P0, mu0 = np.exp(np.asarray(o0["lnP"])), np.asarray(o0["mu"])
    n_exp, q_exp = jnp.asarray(N * P0), jnp.asarray(mu0)
    oi = info_fn(th0, n_exp, q_exp)
    I = np.asarray(oi["I_counts"] + oi["I_kin"])
    Inn, Ina = I[1:, 1:], I[1:, 0]
    cov_c = np.linalg.inv(Inn)
    sig_c = np.sqrt(np.diag(cov_c))  # (delta, W0) with alpha frozen
    sig_a = float(np.sqrt(np.linalg.inv(I)[0, 0]))  # alpha, delta and W0 free
    slope_ift = -np.linalg.solve(Inn, Ina)
    v_delta, v_w0 = N * cov_c[0, 0], N * cov_c[1, 1]
    fitter = make_conditional_newton(b2.make_info_and_score(e_in), sig_c)
    print(f"  N = {N}: sigma(alpha) = {sig_a:.5f}; alpha frozen: sigma(delta) = "
          f"{sig_c[0]:.5f}, sigma(W0) = {sig_c[1]:.5f}")
    print(f"  slope at the truth (implicit function): d delta*/d alpha = {slope_ift[0]:+.5f}, "
          f"d W0*/d alpha = {slope_ift[1]:+.5f}")
    for name, sl, v in (("delta", slope_ift[0], v_delta), ("W0", slope_ift[1], v_w0)):
        lam_slope = sl**2 / v
        print(f"  small-offset {name} bias non-centrality: lambda_1 = {lam_slope:.4e} "
              f"(alpha_a - alpha_0)^2 per star; N_3sigma = {9.0 / lam_slope:.4e} / "
              f"(alpha_a - alpha_0)^2")
    lam_split = float(np.sum(np.asarray(jax.jacfwd(lambda a: b2.build(
        jnp.asarray([a, *b2.THETA_TRUE[1:]])).N_frac_j)(b2.ALPHA_TRUE)) ** 2 / pi0))
    print(f"  small-offset component-split non-centrality: {lam_split:.4f} (alpha_a - alpha_0)^2 "
          f"per star; N_3sigma = {9.0 / lam_split:.2f} / (alpha_a - alpha_0)^2")

    # the bias curve: continuation outward from the truth in both directions
    ok = True
    i0 = int(np.argmin(np.abs(ALPHA_GRID - b2.ALPHA_TRUE)))
    order = list(range(i0, ALPHA_GRID.size)) + list(range(i0 - 1, -1, -1))
    res = {}
    tf = time.perf_counter()
    for i in order:
        a = ALPHA_GRID[i]
        start = res[i - 1 if i > i0 else i + 1]["theta"] if i != i0 else b2.THETA_TRUE
        th, it, last, H, Ii = fitter(jnp.asarray([a, start[1], start[2]]), n_exp, q_exp)
        th = np.asarray(th)
        conv = int(it) < b2.MAX_ITER and float(last) <= b2.STEP_TOL
        rho = float(np.max(np.abs(np.linalg.eigvals(np.eye(2) - np.linalg.solve(Ii, H)))))
        res[i] = dict(theta=th, it=int(it), last=float(last), conv=conv, rho=rho,
                      misfit=misfit_per_star(model_fn(jnp.asarray(th), jnp.asarray(n_j0)), P0, mu0))
    print(f"  {len(order)} pseudo-true fits in {time.perf_counter() - tf:.1f} s (with compile)")
    print("   alpha_a   delta*     W0*    Newton  scoring rate  (delta*-d0)/sig  (W0*-W0)/sig  "
          "N3sig(delta)  N3sig(W0)  N3sig(label split)  N3sig(radii+vel)")
    rows = []
    for i, a in enumerate(ALPHA_GRID):
        r = res[i]
        ok &= r["conv"]
        d_del, d_w0 = r["theta"][1] - b2.DELTA_TRUE, r["theta"][2] - b2.W0_TRUE
        lab, rad, kin = r["misfit"]
        lam, lam_w = d_del**2 / v_delta, d_w0**2 / v_w0
        n3 = tuple(9.0 / x if x > 0 else np.inf for x in (lam, lam_w, lab, rad + kin))
        rows.append(dict(alpha=a, delta=r["theta"][1], W0=r["theta"][2], lam=lam, lab=lab,
                         rad=rad, kin=kin, n3=n3, conv=r["conv"]))
        print(f"   {a:6.2f}  {r['theta'][1]:8.5f}  {r['theta'][2]:8.5f}  {r['it']:3d}{'' if r['conv'] else ' NC'}"
              f"     {r['rho']:8.3f}     {d_del / sig_c[0]:+9.2f}   {d_w0 / sig_c[1]:+9.2f}   "
              f"{n3[0]:11.3e} {n3[1]:11.3e}   {n3[2]:11.3e}   {n3[3]:11.3e}")
    print(f"  1. every pseudo-true fit converged: {all(r['conv'] for r in res.values())} "
          f"[{'PASS' if all(r['conv'] for r in res.values()) else 'FAIL'}]")

    # 2. the truth is its own pseudo-true point
    dev = np.abs(res[i0]["theta"][1:] - b2.THETA_TRUE[1:]) / sig_c
    good = bool(np.all(dev < 1e-6))
    ok &= good
    print(f"  2. at alpha_a = alpha_0: |eta* - eta_0| = {dev[0]:.1e}, {dev[1]:.1e} sigma "
          f"(< 1e-6) [{'PASS' if good else 'FAIL'}]")

    # 3. slope: implicit function vs central differences
    pts = {}
    for s in (+1.0, -1.0):
        th, it, last, _, _ = fitter(jnp.asarray([b2.ALPHA_TRUE + s * H_FD, *b2.THETA_TRUE[1:]]),
                                    n_exp, q_exp)
        pts[s] = np.asarray(th)[1:]
        ok &= int(it) < b2.MAX_ITER and float(last) <= b2.STEP_TOL
    slope_fd = (pts[1.0] - pts[-1.0]) / (2.0 * H_FD)
    err = np.abs(slope_fd - slope_ift) * sig_a / sig_c
    good = bool(np.all(err < SLOPE_TOL))
    ok &= good
    print(f"  3. slope by central differences: d delta*/d alpha = {slope_fd[0]:+.5f}, "
          f"d W0*/d alpha = {slope_fd[1]:+.5f}; difference x sigma(alpha) = "
          f"{err[0]:.1e}, {err[1]:.1e} of the conditional sigma (< {SLOPE_TOL}) "
          f"[{'PASS' if good else 'FAIL'}]")

    # 4. mocks at alpha_a = ALPHA_CHECK
    i_chk = int(np.argmin(np.abs(ALPHA_GRID - ALPHA_CHECK)))
    eta_star = res[i_chk]["theta"][1:]
    tm = time.perf_counter()
    fits = []
    for seed in range(1, N_CHECK + 1):
        d = b2.draw(model, e_in, seed)
        th, it, last, _, _ = fitter(jnp.asarray([ALPHA_CHECK, *eta_star]), jnp.asarray(d["n"]),
                                    jnp.asarray(d["q"]))
        fits.append(np.asarray(th)[1:])
        ok &= int(it) < b2.MAX_ITER and float(last) <= b2.STEP_TOL
    fits = np.array(fits)
    dm = fits.mean(axis=0) - eta_star
    S = np.cov(fits.T)
    T2 = float(N_CHECK * dm @ np.linalg.solve(S, dm))
    F = T2 * (N_CHECK - 2) / (2.0 * (N_CHECK - 1))
    p_T2 = float(stats.f.sf(F, 2, N_CHECK - 2))
    good = p_T2 > P_MIN
    ok &= good
    sd = np.sqrt(np.diag(S))
    print(f"  4. {N_CHECK} mocks at alpha_a = {ALPHA_CHECK} ({time.perf_counter() - tm:.0f} s): "
          f"mean delta_hat {fits[:, 0].mean():.5f} vs delta* {eta_star[0]:.5f}, mean W0_hat "
          f"{fits[:, 1].mean():.5f} vs W0* {eta_star[1]:.5f}; T^2 = {T2:.2f}, p = {p_T2:.3f} "
          f"[{'PASS' if good else 'FAIL'}]")
    print(f"     mock scatter: sd(delta_hat) {sd[0]:.5f}, sd(W0_hat) {sd[1]:.5f} "
          f"(Fisher, alpha frozen: {sig_c[0]:.5f}, {sig_c[1]:.5f})")

    make_figure(rows, sig_c, i_chk, fits)
    print(f"\n  figure -> {OUTPUT_DIR}/demo_delta_recovery_bias.png, {DOCS_FIGURE}")
    print(f"  wall {time.perf_counter() - t0:.0f} s")
    print("  B2d BIAS: ALL PASS" if ok else "  B2d BIAS: FAILED")
    return 0 if ok else 1


def make_figure(rows, sig_c, i_chk, fits):
    import matplotlib.pyplot as plt

    apply_pub_style()
    a = np.array([r["alpha"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, key, true, sig, lab, tag, col in (
        (axes[0], "delta", b2.DELTA_TRUE, sig_c[0], r"$\delta^*$", "(a)", 0),
        (axes[1], "W0", b2.W0_TRUE, sig_c[1], r"$W_0^*$", "(b)", 1),
    ):
        y = np.array([r[key] for r in rows])
        ax.axhspan(true - sig, true + sig, color="0.85", lw=0)
        ax.axhline(true, color="0.5", lw=0.6, ls=":")
        ax.axvline(b2.ALPHA_TRUE, color="0.5", lw=0.6, ls=":")
        ax.plot(a, y, color=OI["blue"], lw=1.5)
        ax.errorbar([a[i_chk]], [fits[:, col].mean()],
                    yerr=[fits[:, col].std(ddof=1) / np.sqrt(len(fits))], fmt="o", ms=3.5,
                    color=OI["vermilion"], mfc="white", capsize=0, label="20 mocks")
        ax.set_xlabel(r"assumed $\alpha_a$")
        ax.set_ylabel(lab)
        ax.legend(fontsize=6.5, loc="best")
        panel_label(ax, tag, loc="lower left" if col == 0 else "upper left")
    ax = axes[2]
    n3 = np.array([r["n3"] for r in rows])
    keep = np.abs(a - b2.ALPHA_TRUE) > 1e-9
    for k, name, color in ((0, r"$3\sigma$ bias in $\delta$", OI["blue"]),
                           (1, r"$3\sigma$ bias in $W_0$", OI["green"]),
                           (2, "split rejects $\\alpha_a$", OI["orange"]),
                           (3, "radii, $v^2$ reject $\\alpha_a$", OI["sky"])):
        ax.semilogy(a[keep & (a < b2.ALPHA_TRUE)], n3[keep & (a < b2.ALPHA_TRUE), k],
                    color=color, lw=1.5, label=name)
        ax.semilogy(a[keep & (a > b2.ALPHA_TRUE)], n3[keep & (a > b2.ALPHA_TRUE), k],
                    color=color, lw=1.5)
    ax.axhline(b2.N_STARS, color="0.5", lw=0.6, ls="--")
    ax.axvline(b2.ALPHA_TRUE, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel(r"assumed $\alpha_a$")
    ax.set_ylabel(r"stars for $3\sigma$")
    ax.set_ylim(10.0, 1e7)
    ax.legend(fontsize=6, loc="upper right", ncol=2)
    panel_label(ax, "(c)", loc="lower left")
    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_delta_recovery_bias")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_delta_recovery_bias.png", DOCS_FIGURE)


if __name__ == "__main__":
    sys.exit(main())
