#!/usr/bin/env python
r"""B7 -- Tidal radius from the outskirts of a lowered-isothermal cluster.

The truncation radius r_t of a King-like cluster is measured from the on-sky
positions of its stars, against a uniform field, with the shape of the edge
(LIMEPY truncation parameter g; Gieles & Zocchi 2015) fitted at the same time.

Physics
-------
Near the edge of a lowered isothermal model rho ~ Psi^(g + 3/2), with Psi
vanishing linearly at r_t, so the projected density vanishes as
(r_t - R)^(g + 2): smoothly, for every g >= 0. The information a star carries
about r_t is then finite, r_t is a regular parameter, and its error falls as
N^(-1/2). (A profile cut sharply at r_t, such as a truncated EFF law, is not
regular: the per-star information on r_t diverges at the cut, and a binned fit
returns an error set by the bin width, not by the stars.)

How sharp the edge is matters as much as where it is. Fitting r_t with g held at
the truth assumes the edge shape is known; with g free, a softer edge (larger g)
trades against a larger r_t, and the error on r_t grows.

Data and likelihood
-------------------
Truth: isotropic King (g = 1), W0 = 7 (r_t/r_c = 33.7), r_c = 1 pc, 1e4 members;
field stars uniform in area, 10% of the stars inside r_t; every star's projected
radius R is kept out to R_max = 2 r_t (unbinned). theta = (W0, r_c, g, ln N,
ln Sigma_f). Poisson point process with intensity
    lambda(R) = 2 pi R [N Sigma_hat(R) + Sigma_f],
    ln L = sum_i ln lambda(R_i) - (N + pi R_max^2 Sigma_f)   (r_t <= R_max),
Sigma_hat the member surface density per star (progenax.sky_projection).

Fisher information F = int_0^R_max dlambda dlambda^T / lambda dR, by
Gauss-Legendre panels graded towards the centre and towards r_t (field only
beyond r_t, exact). r_t is a derived parameter: its derivatives come through the
Poisson solve (forward mode), sigma(r_t)^2 = J F^-1 J^T, J = dr_t/dtheta.
The fit is Fisher scoring with the forecast information of the design model,
from a start a few sigma away, stopping when every component of the step
F^-1 grad ln L is below 1e-6 sigma; its error bar uses F at the estimate.

Gates (exit 0 = all pass):
  * quadrature: sigma(r_t) changes by < 1e-6 (relative) when the Gauss-Legendre
    order per panel doubles;
  * the fit converges (step < 1e-6 sigma within 50 iterations), with the fitted
    r_t inside the footprint;
  * recovery: joint chi^2_5 of the fit against the truth below the 0.999
    quantile (20.5);
  * Jacobi: R_gal round-trips through jacobi_radius to 1e-12.

Run record: the "Retained result" section of
docs/website/60-science-demos/tidal-radius.md.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_tidal_radius.py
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

from progenax import LIMEPYProfile, jacobi_radius, sky_projection

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/demo_tidal_radius.png"
G = STELLAR.G

# truth: King (g = 1) at W0 = 7, r_t/r_c = 33.7
W0_TRUE, R_C_TRUE, G_TRUE = 7.0, 1.0, 1.0
N_MEM = 1.0e4
FIELD_FRACTION = 0.1  # of the stars inside r_t
X_MAX = 2.0  # footprint R_max / r_t
M_CL = 1.0e5  # Msun: velocity scale (does not enter positions) and Jacobi step
M_GALAXY = 5.0e10  # Msun inside the orbit, point-mass host, for the Jacobi step
SEED = 0

N_PANELS, N_GL = 24, 8
STEP_TOL, MAX_ITER = 1e-6, 50
CHI2_5_Q999 = 20.515


def profile(W0, r_c, g):
    """Forward-mode adjoint: the tangents go through the Poisson solve."""
    return LIMEPYProfile.from_W0_rc(W0, g, r_c, adjoint=diffrax.ForwardMode())


def sigma_hat(W0, r_c, g, R):
    """Member surface density per star (unit total) [pc^-2] at on-sky radii R."""
    return sky_projection(profile(W0, r_c, g), M_CL, G, N=1.0).surface_density(R)[:, 0]


def r_t_of(theta):
    return profile(theta[0], theta[1], theta[2]).r_t


def intensity(theta, R):
    """lambda(R) = 2 pi R [N Sigma_hat(R) + Sigma_f], stars per pc of radius."""
    S = sigma_hat(theta[0], theta[1], theta[2], R)
    return 2.0 * jnp.pi * R * (jnp.exp(theta[3]) * S + jnp.exp(theta[4]))


def quadrature(r_t, n_gl):
    """Gauss-Legendre nodes on [0, r_t]: panels geometric towards the core and
    towards r_t, where Sigma falls as (r_t - R)^(g + 2)."""
    core = np.geomspace(1e-3, 0.5, N_PANELS // 2) * r_t
    edge = r_t - np.geomspace(0.5, 1e-4, N_PANELS // 2) * r_t
    e = np.unique(np.concatenate([[0.0], core, edge[1:], [r_t]]))
    x, w = leggauss(n_gl)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    lo, hi = e[:-1], e[1:]
    return (lo[:, None] + (hi - lo)[:, None] * x).ravel(), ((hi - lo)[:, None] * w).ravel()


def fisher(theta, R_max, n_gl):
    """Information density on [0, r_t] (per pc) and the total F; the field-only
    annulus r_t < R <= R_max adds pi Sigma_f (R_max^2 - r_t^2) to F[ln Sigma_f]."""
    theta = jnp.asarray(theta)
    r_t = float(r_t_of(theta))
    R, W = quadrature(r_t, n_gl)
    Rj = jnp.asarray(R)
    lam, dlam = jax.jit(lambda th: (intensity(th, Rj), jax.jacfwd(intensity)(th, Rj)))(theta)
    lam, dlam = np.asarray(lam), np.asarray(dlam)
    density = dlam[:, :, None] * dlam[:, None, :] / lam[:, None, None]
    F = np.einsum("i,ijk->jk", W, density)
    sigma_f = float(np.exp(theta[4]))
    F[4, 4] += np.pi * sigma_f * (R_max**2 - r_t**2)
    J = np.zeros(5)
    J[:3] = np.asarray(jax.jacfwd(r_t_of)(theta))[:3]
    return dict(F=F, R=R, W=W, density=density, r_t=r_t, J=J, sigma_f=sigma_f)


def sigma_rt(F, J, free=(0, 1, 2, 3, 4)):
    """sigma(r_t) with the parameters ``free`` fitted (the rest held known)."""
    k = list(free)
    C = np.linalg.inv(F[np.ix_(k, k)])
    j = J[k]
    return float(np.sqrt(j @ C @ j))


def footprint_curve(theta, fi, X_grid, n_gl):
    """sigma(r_t)/r_t when the data stop at R = X r_t (g fitted and g known).

    The member information is integrated over [0, min(X, 1) r_t] with the panels of
    ``quadrature`` cut at that radius (a panel beyond it gets zero width), so every
    footprint has its own Gauss-Legendre rule ending exactly at its edge; beyond r_t
    the field-only annulus adds pi Sigma_f (X^2 - 1) r_t^2 to F[ln Sigma_f]."""
    r_t = fi["r_t"]
    core = np.geomspace(1e-3, 0.5, N_PANELS // 2) * r_t
    edge = r_t - np.geomspace(0.5, 1e-4, N_PANELS // 2) * r_t
    e = np.unique(np.concatenate([[0.0], core, edge[1:], [r_t]]))
    x, w = leggauss(n_gl)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    cut = np.minimum(X_grid, 1.0)[:, None] * r_t
    lo, hi = np.minimum(e[None, :-1], cut), np.minimum(e[None, 1:], cut)
    R = (lo[..., None] + (hi - lo)[..., None] * x).reshape(X_grid.size, -1)
    W = ((hi - lo)[..., None] * w).reshape(X_grid.size, -1)
    Rj = jnp.asarray(R.ravel())
    lam, dlam = jax.jit(lambda th: (intensity(th, Rj), jax.jacfwd(intensity)(th, Rj)))(
        jnp.asarray(theta)
    )
    lam, dlam = np.asarray(lam).reshape(R.shape), np.asarray(dlam).reshape(*R.shape, -1)
    FX = np.einsum("xi,xij,xik->xjk", W / lam, dlam, dlam)
    FX[:, 4, 4] += np.pi * fi["sigma_f"] * (np.maximum(X_grid, 1.0) ** 2 - 1.0) * r_t**2  # annulus r_t..max(X,1) r_t

    def sig(free):
        k = np.asarray(free)
        C = np.linalg.inv(FX[:, k][:, :, k])
        j = fi["J"][k]
        return np.sqrt(np.einsum("j,xjk,k->x", j, C, j)) / r_t

    return {"free": sig((0, 1, 2, 3, 4)), "g_known": sig((0, 1, 3, 4))}


def draw_catalogue(sigma_f, R_max):
    """Members from the model (Poisson number), field uniform in area inside R_max."""
    rng = np.random.default_rng(SEED)
    n_mem = int(rng.poisson(N_MEM))
    x = profile(W0_TRUE, R_C_TRUE, G_TRUE).sample_positions(
        jnp.ones(n_mem), jax.random.PRNGKey(SEED)
    )
    R_mem = np.hypot(np.asarray(x[:, 0]), np.asarray(x[:, 1]))
    n_field = int(rng.poisson(sigma_f * np.pi * R_max**2))
    R_field = R_max * np.sqrt(rng.uniform(size=n_field))
    return np.concatenate([R_mem, R_field]), n_mem, n_field


def make_fit(R_data, R_max, F):
    """Fisher scoring with the design-model information F, stopping when every
    component of the step is below STEP_TOL sigma."""
    Rj = jnp.asarray(R_data)
    Finv = jnp.asarray(np.linalg.inv(F))
    sig = jnp.sqrt(jnp.diag(Finv))

    def lnL(theta):
        return jnp.sum(jnp.log(intensity(theta, Rj))) - (
            jnp.exp(theta[3]) + jnp.pi * R_max**2 * jnp.exp(theta[4])
        )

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
    print("TIDAL RADIUS FROM THE OUTSKIRTS: LIMEPY EDGE, g FREE (B7)")
    print("=" * 78)

    r_t = float(r_t_of(jnp.array([W0_TRUE, R_C_TRUE, G_TRUE])))
    R_max = X_MAX * r_t
    sigma_f = FIELD_FRACTION / (1.0 - FIELD_FRACTION) * N_MEM / (np.pi * r_t**2)
    theta0 = np.array([W0_TRUE, R_C_TRUE, G_TRUE, np.log(N_MEM), np.log(sigma_f)])
    print(
        f"\n  truth: King g=1, W0={W0_TRUE}, r_c={R_C_TRUE} pc -> r_t={r_t:.3f} pc "
        f"(r_t/r_c={r_t / R_C_TRUE:.2f}); N={N_MEM:.0f}; field {FIELD_FRACTION:.0%} "
        f"inside r_t (Sigma_f={sigma_f:.4f} pc^-2); R_max={R_max:.1f} pc"
    )

    # forecast, and its quadrature convergence
    fi = fisher(theta0, R_max, N_GL)
    fi2 = fisher(theta0, R_max, 2 * N_GL)
    s_free, s_free2 = sigma_rt(fi["F"], fi["J"]), sigma_rt(fi2["F"], fi2["J"])
    quad_change = abs(s_free2 / s_free - 1.0)
    s_known = sigma_rt(fi["F"], fi["J"], (0, 1, 3, 4))
    C = np.linalg.inv(fi["F"])
    sig_theta = np.sqrt(np.diag(C))
    A = np.vstack([fi["J"], np.eye(5)[2]])  # (r_t, g)
    C_rtg = A @ C @ A.T
    rho_rtg = float(C_rtg[0, 1] / np.sqrt(C_rtg[0, 0] * C_rtg[1, 1]))
    print(
        f"\n  forecast sigma(r_t)/r_t: {100 * s_free / r_t:.2f}% with g fitted, "
        f"{100 * s_known / r_t:.2f}% with g known; sigma(g)={sig_theta[2]:.3f}, "
        f"rho(r_t, g)={rho_rtg:+.3f}"
    )
    print(f"  quadrature: doubling the order changes sigma(r_t) by {quad_change:.1e}")
    X_grid = np.array([0.25, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 1.75, 2.0])
    fp = footprint_curve(theta0, fi, X_grid, N_GL)
    fp2 = footprint_curve(theta0, fi, X_grid, 2 * N_GL)
    fp_change = float(np.max(np.abs(np.concatenate(
        [fp2["free"] / fp["free"], fp2["g_known"] / fp["g_known"]]) - 1.0)))
    print(f"  footprint curve: doubling the order changes it by at most {fp_change:.1e}")
    for X, a, b in zip(X_grid, fp["free"], fp["g_known"]):
        print(
            f"    data to R = {X:4.2f} r_t: sigma(r_t)/r_t = {100 * a:6.2f}% "
            f"(g known {100 * b:5.2f}%)"
        )

    # one mock catalogue and its fit
    R_data, n_mem, n_field = draw_catalogue(sigma_f, R_max)
    outer = R_data > 0.75 * R_max  # an observer's field estimate: the outer annulus
    sf_start = outer.sum() / (np.pi * R_max**2 * (1.0 - 0.75**2))
    theta_start = np.array(
        [6.8, 1.05, 1.2, np.log(R_data.size - sf_start * np.pi * R_max**2), np.log(sf_start)]
    )
    print(
        f"\n  mock: {n_mem} members + {n_field} field stars; start pulls "
        f"{np.round((theta_start - theta0) / sig_theta, 2)}"
    )
    fit = make_fit(R_data, R_max, fi["F"])
    th, it, last = fit(jnp.asarray(theta_start))
    th, it, last = np.asarray(th), int(it), float(last)
    fit_ok = (last < STEP_TOL) and it < MAX_ITER
    fh = fisher(th, R_max, N_GL)  # error bar from the information at the estimate
    rt_hat, s_hat = fh["r_t"], sigma_rt(fh["F"], fh["J"])
    inside = rt_hat < R_max
    d = th - theta0
    chi2 = float(d @ fi["F"] @ d)
    print(
        f"  fit: {it} scoring steps, last step {last:.1e} sigma; r_t = {rt_hat:.3f} +- "
        f"{s_hat:.3f} pc (truth {r_t:.3f}, pull {(rt_hat - r_t) / s_hat:+.2f}); "
        f"g = {th[2]:.3f} +- {np.sqrt(np.linalg.inv(fh['F'])[2, 2]):.3f}"
    )
    print(
        f"  pulls {np.round(d / sig_theta, 2)}; joint chi2_5 = {chi2:.2f} "
        f"(gate < {CHI2_5_Q999})"
    )

    # conditional Jacobi conversion
    fac = (3.0 * M_GALAXY / M_CL) ** (1.0 / 3.0)
    R_gal, s_Rgal = rt_hat * fac, s_hat * fac
    rt_check = float(jacobi_radius(M_CL, M_GALAXY, R_gal))
    jacobi_ok = abs(rt_check / rt_hat - 1.0) < 1e-12
    print(
        f"\n  Jacobi (circular orbit, point-mass host {M_GALAXY:.0e} Msun, "
        f"M_cl={M_CL:.0e} Msun): R_gal = {R_gal / 1e3:.2f} +- {s_Rgal / 1e3:.2f} kpc; "
        f"round trip r_t = {rt_check:.6f}"
    )

    gates = [
        ("quadrature converged (< 1e-6)", quad_change < 1e-6),
        ("footprint-curve quadrature converged (< 1e-6)", fp_change < 1e-6),
        ("fit converged, r_t inside footprint", fit_ok and inside),
        ("recovery chi2_5 < 20.5", chi2 < CHI2_5_Q999),
        ("Jacobi round trip", jacobi_ok),
    ]
    print()
    for name, ok in gates:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    all_ok = all(ok for _, ok in gates)

    make_figure(R_data, R_max, th, rt_hat, s_hat, X_grid, fp, C_rtg, r_t)
    print(f"\n  wall {time.time() - t0:.0f} s")
    print("  TIDAL RADIUS DEMO: ALL PASS" if all_ok else "  TIDAL RADIUS DEMO: FAILED")
    return 0 if all_ok else 1


def make_figure(R_data, R_max, th, rt_hat, s_hat, X_grid, fp, C_rtg, r_t):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) binned surface density of the mock (display only) and the fitted model
    ax = axes[0]
    e = np.geomspace(0.05, R_max, 33)
    cnt = np.histogram(R_data, bins=e)[0]
    area = np.pi * (e[1:] ** 2 - e[:-1] ** 2)
    cen = np.sqrt(e[:-1] * e[1:])
    pop = cnt > 0
    ax.errorbar(cen[pop], (cnt / area)[pop], yerr=(np.sqrt(cnt) / area)[pop], fmt="o",
                ms=3, color=OI["black"], label="mock (binned for display)", zorder=4)
    Rf = np.geomspace(0.05, R_max, 400)
    model = np.exp(th[3]) * np.asarray(sigma_hat(th[0], th[1], th[2], jnp.asarray(Rf)))
    ax.plot(Rf, model + np.exp(th[4]), color=OI["vermilion"], lw=1.2,
            label="fit: members + field")
    ax.axhline(np.exp(th[4]), color="0.4", ls=":", lw=0.9, label="fitted field")
    ax.axvline(rt_hat, color=OI["green"], ls="--", lw=1.0,
               label=rf"$\hat r_t={rt_hat:.1f}\pm{s_hat:.1f}$ pc")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 5e3)
    ax.set_xlabel(r"$R$  [pc]")
    ax.set_ylabel(r"$\Sigma$  [stars pc$^{-2}$]")
    ax.legend(fontsize=6.5, loc="lower left")
    panel_label(ax, "(a)", loc="upper right")

    # (b) how far out the survey must reach
    ax = axes[1]
    ax.semilogy(X_grid, 100 * fp["free"], "o-", ms=3.5, color=OI["blue"], label=r"$g$ fitted")
    ax.semilogy(X_grid, 100 * fp["g_known"], "s--", ms=3.5, color=OI["orange"],
                label=r"$g$ known")
    ax.axvline(1.0, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel(r"survey edge $R_{\max}/r_t$")
    ax.set_ylabel(r"$\sigma(r_t)/r_t$  [%]")
    ax.legend(fontsize=7, loc="center right")
    panel_label(ax, "(b)", loc="upper right")

    # (c) the r_t - g degeneracy: forecast ellipses at the truth, and the fit
    ax = axes[2]
    w, V = np.linalg.eigh(C_rtg)
    t = np.linspace(0, 2 * np.pi, 200)
    for k, ls in ((1.0, "-"), (2.0, "--")):
        xy = V @ (k * np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
        ax.plot(r_t + xy[0], G_TRUE + xy[1], color=OI["blue"], ls=ls, lw=1.0,
                label=rf"forecast {k:.0f}$\sigma$")
    ax.plot([r_t], [G_TRUE], marker="*", ms=9, color=OI["orange"], mec="k", mew=0.4,
            ls="none", label="truth")
    ax.plot([rt_hat], [th[2]], "o", ms=4, color=OI["vermilion"], ls="none", label="fit")
    ax.set_xlabel(r"$r_t$  [pc]")
    ax.set_ylabel(r"$g$")
    ax.legend(fontsize=6.5, loc="upper left")
    panel_label(ax, "(c)", loc="lower right")

    fig.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_tidal_radius")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_tidal_radius.png", DOCS_FIGURE)


if __name__ == "__main__":
    sys.exit(main())
