#!/usr/bin/env python
r"""B5 -- Birth-environment archaeology: what the birth-mass function says about the
star-formation efficiency, and which external priors it needs.

The forward model
-----------------
The environment-dependent IMF of Marks et al. (2012) and Jerabkova et al. (2018)
(``env_to_imf_params``, model "jerabkova_generalized") sets the high-mass slope from
the birth environment e = ([Fe/H], log10 M_ecl, log10 eps):

    x       = -0.14 [Fe/H] + 0.6039 log10(M_ecl / 1e6 Msun) + 0.2161 - 0.99 log10(eps / 0.33)
    alpha_3 = 1.94 - 0.41 x          (x >= -0.87; canonical 2.3 below)

The lower slopes are the canonical Kroupa values. alpha_3 is LINEAR in e on the
top-heavy branch, so the birth-mass likelihood constrains exactly one combination of
the three birth parameters, g . e with g = d alpha_3 / d e: the environment Fisher
matrix g g^T / sigma(alpha_3)^2 has rank one. That is a property of the model, a
capability check here, not a finding.

The measurement
---------------
The finding is the prior sweep. With Gaussian external priors of widths sigma_F on
[Fe/H] and sigma_L on log10 M_ecl and a flat prior on log10 eps, the posterior on
log10 eps is Gaussian (the model is linear) with

    sigma(log10 eps)^2 = [ sigma(alpha_3)^2 + g_F^2 sigma_F^2 + g_L^2 sigma_L^2 ] / g_eps^2,

exact for this model. The only stochastic input is sigma(alpha_3), the Cramer-Rao
bound of the alpha_3 maximum-likelihood estimate from N birth masses, which the demo
measures with a Monte Carlo pull test.

Method
------
* alpha_3 per catalogue: exact maximum likelihood of the four-segment IMF
  (``log_prob_masses``), Newton's method on the concave log-likelihood from the
  canonical slope, stopped when the step is below 1e-10 of the forecast error.
* sigma(alpha_3): expected per-star Fisher information
  I_1 = int p(m) [d ln p(m) / d alpha_3]^2 dm, Gauss-Legendre in ln m on the four IMF
  segments (64 and 128 nodes per segment compared).
* g by automatic differentiation of ``env_to_imf_params``, checked against the
  closed form 0.41 x (0.14, -0.6039, 0.99).
* The sweep formula checked against the inverse of (F_env + prior precision).

Gates (frozen before the run; exit 0 = all pass)
------------------------------------------------
* alpha_3 pulls of M_PULL catalogues of N_PULL stars, with the error at the truth:
  KS against N(0, 1) p > 0.01; |mean| < 3 / sqrt(M); |sd - 1| < 3 / sqrt(2 (M - 1)).
* every Newton fit converged (step below 1e-10 of the forecast error).
* AD gradient equals the closed form to 1e-12 (relative).
* the sweep formula equals the matrix inverse to 1e-10 (relative) on the whole grid.
* the truth lies on the top-heavy branch with margin: x - (-0.87) above 10 sigma(x).

Assumptions (stated, not tested): a complete census of exact birth masses (zero age,
no evolution, no selection, no unresolved binaries); the Jerabkova relation with its
density-consistent constant 0.2161 (see ``progenax.imf.environment.coefficients``).

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_birth_environment.py
"""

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

from progenax.imf.differentiable import log_prob_masses, sample_masses_from_params
from progenax.imf.environment import BirthEnvironment, env_to_imf_params
from progenax.imf.environment.coefficients import JERABKOVA_COEFFICIENTS
from progenax.imf.environment.mapping import (
    ALPHA3_LOG_RHO6_MAX,
    compute_log_rho_cl_6,
    x_jerabkova_generalized,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/demo_birth_environment.png"

# Truth: a metal-poor, massive, top-heavy birth environment.
FEH_TRUE, LOGM_TRUE, SFE_TRUE = -1.5, 6.5, 0.3
E_TRUE = jnp.array([FEH_TRUE, LOGM_TRUE, np.log10(SFE_TRUE)])
ALPHA3_CANON = 2.3
N_STARS = 100_000  # the fiducial catalogue
N_PULL, M_PULL = 10_000, 400  # pull test: M catalogues of N stars
SEED = 0
P_MIN = 0.01
STEP_TOL = 1e-10  # Newton stop: step below this fraction of the forecast error
C = JERABKOVA_COEFFICIENTS
G_CLOSED = C["alpha3_slope"] * jnp.array([C["FeH_coeff"], C["logMecl_coeff"], -0.99])


def env(e):
    return BirthEnvironment(metallicity=e[0], log_mecl=e[1], sfe=10.0 ** e[2])


def a3_of_env(e):
    return env_to_imf_params(env(e)).alpha3


PARAMS_TRUE = env_to_imf_params(env(E_TRUE))
ALPHA3_TRUE = float(PARAMS_TRUE.alpha3)


def params_a3(a3):
    return eqx.tree_at(lambda p: p.alpha3, PARAMS_TRUE, a3)


def lnp(m, a3):
    return log_prob_masses(m, params_a3(a3))


# --- expected per-star Fisher information --------------------------------- #
def fisher_per_star(a3, n_gl=64):
    p = params_a3(a3)
    seg = jnp.array([p.m_min, p.m_break0, p.m_break1, p.m_break2, p.m_max])
    xg, wg = (jnp.asarray(v) for v in np.polynomial.legendre.leggauss(n_gl))
    lo, hi = jnp.log(seg[:-1])[:, None], jnp.log(seg[1:])[:, None]
    lnm = (lo + 0.5 * (hi - lo) * (xg[None] + 1.0)).ravel()
    w = (0.5 * (hi - lo) * wg[None]).ravel()
    m = jnp.exp(lnm)
    score = jax.jacfwd(lambda a: lnp(m, a))(a3)
    dens = jnp.exp(lnp(m, a3)) * m  # p(m) dm = p(m) m dln m
    norm = jnp.sum(w * dens)
    return jnp.sum(w * dens * score**2), norm


def fisher_high_mass_only(a3, n_gl=64):
    """Information per catalogue star when only the stars above m_break2 are used
    (likelihood of m given m > m_break2): f_hi Var(ln m | m > m_break2). The rest of
    the complete-census information is the count of stars above the break."""
    p = params_a3(a3)
    xg, wg = (jnp.asarray(v) for v in np.polynomial.legendre.leggauss(n_gl))
    lo, hi = jnp.log(p.m_break2), jnp.log(p.m_max)
    lnm = lo + 0.5 * (hi - lo) * (xg + 1.0)
    w = 0.5 * (hi - lo) * wg
    dens = jnp.exp(lnp(jnp.exp(lnm), a3)) * jnp.exp(lnm)
    f_hi = jnp.sum(w * dens)
    mean = jnp.sum(w * dens * lnm) / f_hi
    var = jnp.sum(w * dens * (lnm - mean) ** 2) / f_hi
    return f_hi * var, f_hi


# --- exact maximum likelihood of alpha_3 ---------------------------------- #
def newton_fit(masses, sigma_forecast):
    """Newton's method on the concave log-likelihood, from the canonical slope."""
    ll = lambda a: jnp.sum(lnp(masses, a))
    g1, g2 = jax.grad(ll), jax.grad(jax.grad(ll))

    def cond(s):
        return (jnp.abs(s[1]) > STEP_TOL * sigma_forecast) & (s[2] < 100)

    def body(s):
        a, _, k = s
        step = -g1(a) / g2(a)
        return a + step, step, k + 1

    a, step, k = jax.lax.while_loop(cond, body, (jnp.asarray(ALPHA3_CANON), jnp.inf, 0))
    return a, jnp.abs(step) <= STEP_TOL * sigma_forecast, k, -g2(a)


def sweep_sigma(sF, sL, sig_a, g):
    return jnp.sqrt(sig_a**2 + (g[0] * sF) ** 2 + (g[1] * sL) ** 2) / jnp.abs(g[2])


def sweep_sigma_matrix(sF, sL, sig_a, g):
    F = jnp.outer(g, g) / sig_a**2 + jnp.diag(jnp.array([1.0 / sF**2, 1.0 / sL**2, 0.0]))
    return jnp.sqrt(jnp.linalg.inv(F)[2, 2])


# --------------------------------------------------------------------------- #
def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("BIRTH ENVIRONMENT (B5): the high-mass slope and the priors sfe needs")
    print("=" * 78)
    x_true = float(x_jerabkova_generalized(FEH_TRUE, 10.0**LOGM_TRUE, SFE_TRUE))
    print(f"  truth [Fe/H] = {FEH_TRUE}, log10 M_ecl = {LOGM_TRUE}, eps = {SFE_TRUE}: "
          f"x = {x_true:.4f}, alpha_3 = {ALPHA3_TRUE:.4f} (canonical {ALPHA3_CANON}); "
          f"log10 rho_cl/1e6 = {float(compute_log_rho_cl_6(10.0**LOGM_TRUE, SFE_TRUE)):.3f} "
          f"(domain <= {ALPHA3_LOG_RHO6_MAX:.3f})")

    # Fisher information per star, and its quadrature check
    I1, norm = fisher_per_star(jnp.asarray(ALPHA3_TRUE))
    I1b, _ = fisher_per_star(jnp.asarray(ALPHA3_TRUE), n_gl=128)
    print(f"  per-star Fisher I_1 = {float(I1):.6e} (128 nodes: rel. change "
          f"{abs(float(I1b / I1) - 1):.1e}); IMF normalisation {float(norm):.15f}")
    sig_fid, sig_pull = 1.0 / np.sqrt(N_STARS * float(I1)), 1.0 / np.sqrt(N_PULL * float(I1))
    I_hi, f_hi = fisher_high_mass_only(jnp.asarray(ALPHA3_TRUE))
    print(f"  of it, the shape above 1 Msun carries {float(I_hi):.4e} per star "
          f"({float(I_hi / I1) * 100:.0f} per cent; fraction above 1 Msun {float(f_hi):.4f}); "
          f"the count above 1 Msun carries the rest. sigma(alpha_3) at N = {N_STARS}: "
          f"complete census {1 / np.sqrt(N_STARS * float(I1)):.4f}, shape above 1 Msun only "
          f"{1 / np.sqrt(N_STARS * float(I_hi)):.4f}")

    # fiducial catalogue
    u = jax.random.uniform(jax.random.PRNGKey(SEED), (N_STARS,))
    masses = sample_masses_from_params(PARAMS_TRUE, u)
    a_hat, ok_fid, k_fid, info_obs = jax.jit(newton_fit)(masses, sig_fid)
    n_hi = int(jnp.sum(masses > 1.0))
    print(f"  fiducial N = {N_STARS} ({n_hi} above 1 Msun): alpha_3 = {float(a_hat):.4f} "
          f"+- {sig_fid:.4f} (observed-information error {1 / np.sqrt(float(info_obs)):.4f}); "
          f"pull {(float(a_hat) - ALPHA3_TRUE) / sig_fid:+.2f}; {int(k_fid)} Newton steps")

    # pull test
    t0 = time.perf_counter()
    keys = jax.random.split(jax.random.PRNGKey(SEED + 1), M_PULL)
    us = jax.vmap(lambda k: jax.random.uniform(k, (N_PULL,)))(keys)
    ms = jax.vmap(lambda uu: sample_masses_from_params(PARAMS_TRUE, uu))(us)
    fit_all = jax.jit(jax.vmap(newton_fit, in_axes=(0, None)))
    a_fits, oks, ks, _ = fit_all(ms, sig_pull)
    a_fits = np.asarray(a_fits)
    pulls = (a_fits - ALPHA3_TRUE) / sig_pull
    ks_p = stats.kstest(pulls, "norm").pvalue
    mean_p, sd_p = float(pulls.mean()), float(pulls.std(ddof=1))
    print(f"  pull test: {M_PULL} catalogues of {N_PULL} stars, {time.perf_counter() - t0:.1f} s; "
          f"pull mean {mean_p:+.3f} (gate {3 / np.sqrt(M_PULL):.3f}), sd {sd_p:.3f} "
          f"(gate {3 / np.sqrt(2 * (M_PULL - 1)):.3f}); KS p = {ks_p:.3f}; "
          f"Newton steps {int(np.min(ks))}-{int(np.max(ks))}")
    print(f"  sigma(alpha_3) at N = {N_PULL}: forecast {sig_pull:.4f}, measured "
          f"{float(np.std(a_fits, ddof=1)):.4f}")

    # environment gradient and rank
    g = jax.grad(a3_of_env)(E_TRUE)
    g_err = float(jnp.max(jnp.abs(g / G_CLOSED - 1.0)))
    print(f"  d alpha_3 / d([Fe/H], log10 M_ecl, log10 eps) = {np.asarray(g)} "
          f"(closed form, max rel. difference {g_err:.1e})")
    F_env = np.outer(np.asarray(g), np.asarray(g)) / sig_fid**2
    ev = np.linalg.eigvalsh(F_env)
    print(f"  environment Fisher eigenvalues at N = {N_STARS}: {ev[2]:.4e} and two of "
          f"{max(abs(ev[0]), abs(ev[1])) / ev[2]:.1e} of it (rank one)")
    print(f"  iso-alpha_3 directions: d log10 M_ecl / d[Fe/H] = {float(-g[0] / g[1]):+.4f}, "
          f"d log10 eps / d log10 M_ecl = {float(-g[1] / g[2]):+.4f}")
    sig_x = sig_fid / abs(C["alpha3_slope"])
    margin = (x_true - C["x_threshold"]) / sig_x
    print(f"  top-heavy branch margin: x - (-0.87) = {x_true - C['x_threshold']:.3f} "
          f"= {margin:.0f} sigma(x); the branch is left at |d log10 eps| = "
          f"{(x_true - C['x_threshold']) / 0.99:.2f} dex")

    # prior sweep
    sF = np.geomspace(0.01, 1.0, 61)
    sL = np.geomspace(0.01, 1.0, 61)
    SF, SL = np.meshgrid(sF, sL)
    S = np.asarray(sweep_sigma(SF, SL, sig_fid, g))
    Sm = np.asarray(jax.vmap(jax.vmap(lambda a, b: sweep_sigma_matrix(a, b, sig_fid, g)))(
        jnp.asarray(SF), jnp.asarray(SL)))
    sweep_err = float(np.max(np.abs(Sm / S - 1.0)))
    floor = sig_fid / abs(float(g[2]))
    gF, gL, ge = (abs(float(v)) for v in g)
    print(f"  sweep: sigma(log10 eps) floor (exact priors) {floor:.4f} dex at N = {N_STARS}; "
          f"formula vs matrix inverse max rel. difference {sweep_err:.1e}")
    print(f"    one dex of prior width costs {gF / ge:.3f} dex in log10 eps for [Fe/H], "
          f"{gL / ge:.3f} dex for log10 M_ecl")
    ex_F = np.array([0.1, 0.1, 0.1, 0.2, 0.1])
    ex_L = np.array([0.1, 0.2, 0.3, 0.3, 0.5])
    ex_S = np.asarray(sweep_sigma(ex_F, ex_L, sig_fid, g))
    print("\n".join(map(
        lambda t: f"    sigma_[Fe/H] = {t[0]:.1f}, sigma_logM = {t[1]:.1f} dex -> "
                  f"sigma(log10 eps) = {t[2]:.3f} dex (eps known to a factor {10**t[2]:.2f})",
        zip(ex_F, ex_L, ex_S))))
    need = np.sqrt((0.1 * ge) ** 2 - sig_fid**2 - (gF * 0.1) ** 2) / gL
    print(f"    sigma(log10 eps) = 0.1 dex needs sigma_logM <= {need:.3f} dex "
          f"(with sigma_[Fe/H] = 0.1 dex)")

    # gates
    checks = [
        ("alpha_3 pulls ~ N(0,1) (KS)", f"p = {ks_p:.3f}", ks_p > P_MIN),
        ("pull mean", f"{mean_p:+.3f}", abs(mean_p) < 3 / np.sqrt(M_PULL)),
        ("pull sd", f"{sd_p:.3f}", abs(sd_p - 1) < 3 / np.sqrt(2 * (M_PULL - 1))),
        ("every Newton fit converged", f"{int(np.sum(oks)) + int(ok_fid)}/{M_PULL + 1}",
         bool(np.all(oks)) and bool(ok_fid)),
        ("AD gradient = closed form (rel.)", f"{g_err:.1e}", g_err < 1e-12),
        ("sweep formula = matrix inverse (rel.)", f"{sweep_err:.1e}", sweep_err < 1e-10),
        ("truth on the top-heavy branch (sigma(x))", f"{margin:.0f}", margin > 10),
    ]
    print("-" * 78)
    all_ok = all(map(lambda c: c[2], checks))
    print("\n".join(map(lambda c: f"  [{'PASS' if c[2] else 'FAIL'}] {c[0]:<44s} {c[1]:>12s}",
                        checks)))
    print("-" * 78)

    make_figure(float(a_hat), sig_fid, pulls, a_fits, SF, SL, S, floor, float(I1))
    print(f"  wall {time.perf_counter() - t_start:.0f} s")
    print("  B5 DEMO: ALL PASS" if all_ok else "  B5 DEMO: FAILED")
    return 0 if all_ok else 1


def make_figure(a_hat, sig_fid, pulls, a_fits, SF, SL, S, floor, I1):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))

    # (a) iso-alpha_3 lines in (log10 M_ecl, log10 eps) at the true [Fe/H]
    ax = axes[0, 0]
    lm = np.linspace(4.5, 7.5, 241)
    le = np.linspace(np.log10(0.05), 0.0, 241)
    LM, LE = np.meshgrid(lm, le)
    x = np.asarray(x_jerabkova_generalized(FEH_TRUE, 10.0**LM, 10.0**LE))
    a3 = np.where(x >= C["x_threshold"], C["alpha3_slope"] * x + C["alpha3_intercept"],
                  C["alpha3_canonical"])
    rho = np.asarray(compute_log_rho_cl_6(10.0**LM, 10.0**LE))
    a3 = np.where(rho <= ALPHA3_LOG_RHO6_MAX, a3, np.nan)
    cs = ax.contour(LM, LE, a3, levels=np.arange(1.2, 2.31, 0.1), colors="0.55",
                    linewidths=0.7)
    ax.clabel(cs, fmt=lambda v: rf"${v:.1f}$", fontsize=6)
    band = (np.abs(a3 - a_hat) <= sig_fid).astype(float)
    ax.contourf(LM, LE, band, levels=[0.5, 1.5], colors=[OI["vermilion"]], alpha=0.6)
    ax.plot([LOGM_TRUE], [np.log10(SFE_TRUE)], "*", color="k", ms=10)
    ax.set_xlabel(r"$\log_{10}(M_{\rm ecl}/M_\odot)$")
    ax.set_ylabel(r"$\log_{10}\epsilon$")
    ax.text(0.97, 0.04, rf"$[{{\rm Fe/H}}] = {FEH_TRUE}$; band: $\hat\alpha_3 \pm 1\sigma$, "
            rf"$N = 10^5$", transform=ax.transAxes, fontsize=6.5, ha="right",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    panel_label(ax, "(a)", loc="upper left")

    # (b) the prior sweep
    ax = axes[0, 1]
    levels = [0.05, 0.1, 0.2, 0.3]
    cf = ax.contourf(SF, SL, S, levels=40, cmap="viridis")
    cs = ax.contour(SF, SL, S, levels=levels, colors="w", linewidths=0.9)
    ax.clabel(cs, fmt=lambda v: rf"${v:g}$", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"prior width $\sigma_{[{\rm Fe/H}]}$ [dex]")
    ax.set_ylabel(r"prior width $\sigma_{\log M_{\rm ecl}}$ [dex]")
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label(r"$\sigma(\log_{10}\epsilon)$ [dex]")
    ticks = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
    cb.ax.set_yticklabels(list(map(lambda v: rf"${v:.1f}$", ticks)))
    ax.text(0.03, 0.04, rf"floor ${floor:.3f}$ dex", transform=ax.transAxes, fontsize=7,
            color="w")
    panel_label(ax, "(b)", loc="upper left")

    # (c) pulls
    ax = axes[1, 0]
    ax.hist(pulls, bins=24, density=True, color=OI["blue"], alpha=0.6,
            label=f"${pulls.size}$ catalogues\nof $N = 10^4$ stars")
    xx = np.linspace(-4, 4, 200)
    ax.plot(xx, stats.norm.pdf(xx), color="k", lw=1.2, label=r"$\mathcal{N}(0,1)$")
    ax.set_xlabel(r"$(\hat\alpha_3 - \alpha_3)/\sigma_{\rm CRLB}$")
    ax.set_ylabel("density")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    panel_label(ax, "(c)", loc="upper left")

    # (d) sigma(alpha_3) against N
    ax = axes[1, 1]
    n = np.geomspace(1e1, 1e7, 61)
    ax.loglog(n, 1.0 / np.sqrt(n * I1), color=OI["green"], label="Cramér–Rao bound")
    sd = np.std(a_fits, ddof=1)
    ax.errorbar([N_PULL], [sd], yerr=[sd / np.sqrt(2 * (a_fits.size - 1))], fmt="s",
                color="k", ms=4, label="pull test")
    ax.axhline(abs(ALPHA3_TRUE - ALPHA3_CANON) / 3.0, color=OI["vermilion"], ls="--",
               label=r"$|\alpha_3 - 2.3|/3$")
    ax.set_xlim(1e1, 1e7)
    ax.set_ylim(2e-4, 1.0)
    ax.set_xlabel(r"stars in the catalogue $N$")
    ax.set_ylabel(r"$\sigma(\alpha_3)$")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    panel_label(ax, "(d)", loc="upper right")

    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_birth_environment")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_birth_environment.png", DOCS_FIGURE)


if __name__ == "__main__":
    sys.exit(main())
