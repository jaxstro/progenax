#!/usr/bin/env python
r"""B8 -- Rotation, projection, and the lambda-inclination degeneracy.

A rotating cluster is viewed at an inclination; the mean line-of-sight velocity
along the sky x-axis measures the PRODUCT lambda * sin(i), not the rotation
strength lambda alone.

Physics
-------
Lynden-Bell (1960) rotation about the cluster z-axis: the azimuthal velocity of
each retrograde star is reversed with probability lam, sampling
f = f_2 [1 + lam Sgn(L_z)], an equilibrium with the density of f_2. Its mean
velocity is lam <|v_phi|> phi_hat, and for each star the conditional mean of
|v_phi| given its speed is |v|/2 (isotropic f_2).

Viewed at inclination i (tilt about the sky x-axis, observer along lab z), the
line of sight in the body frame is l = (0, sin i, cos i), so
phi_hat . l = x sin(i) / R with R the BODY cylindrical radius, and sky_x = x.
Binned in sky x alone, the mean is therefore

    <v_los>(x_sky) = lam sin(i) g(x_sky),   g(x) = < |v| x / (2 R) | x >,

where the stars in a sky-x bin do not depend on i (sky x is a body coordinate of
a spherical cluster). lam and i enter only through A = lam sin(i): the (lam, i)
Fisher of this channel is exactly rank 1. A 2D map binned also in sky y would
not be exactly degenerate (sky y = y cos i - z sin i assigns stars to bins in an
i-dependent way); that channel is not measured here.

Physical bound: lam <= 1, so the measured A gives a LOWER limit on the
inclination, sin(i) >= A.

Channels & method: build_cluster(rotation=lam) for the truth; ``project_los`` ->
<v_los> in 16 equal-count sky-x bins with per-bin standard errors; the template g
from an independent model sample (N_MODEL stars, Rao-Blackwellized with |v|/2).
Both the binned means and the template carry sampling noise, so A is the
maximum-likelihood estimate for Gaussian errors in both,

    chi2(A) = sum_k (vbar_k - A g_k)^2 / (se_k^2 + A^2 se_g,k^2),

minimized in one dimension, with sigma(A)^2 = 2 / chi2''(A_hat).

Gates (exit 0 = all pass):
  * the model at the true A describes the binned <v_los>: chi2_16(A_true), p > 0.01;
  * A = lam sin(i) recovered: two-sided p of the pull > 0.01;
  * DEGENERACY: on the model sample, two (lam, i) with the same lam sin(i) give
    the same sky-x profile to the rounding of the bin sums, (n - 1) eps.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_rotation.py
"""

import os
import shutil
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import PlummerProfile, build_cluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"

R_H = 1.0  # pc
LAM_TRUE = 0.6  # reversal probability (0 = no rotation, 1 = maximal)
INCL_TRUE = np.pi / 3.0  # 60 deg inclination
N_STARS = 20_000
N_MODEL = 400_000  # template sample: its standard error is 0.22 of the data's
SEED = 0

K_BINS = 16
P_MIN = 0.01  # significance level of each statistical gate
KMS = STELLAR.velocity_scale_km_s  # km/s per pc/Myr
EPS = np.finfo(np.float64).eps


def project_los(pos, vel, incl):
    """Project to the sky at inclination ``incl`` (tilt about sky-x; observer +z).

    Tilt R_x(i): (x,y,z) -> (x, y cos i - z sin i, y sin i + z cos i). The sky plane
    is lab (x, y); the line-of-sight velocity is the lab-z velocity component."""
    ci, si = np.cos(incl), np.sin(incl)
    sky_x = np.asarray(pos[:, 0])
    sky_y = np.asarray(pos[:, 1]) * ci - np.asarray(pos[:, 2]) * si
    v_los = np.asarray(vel[:, 1]) * si + np.asarray(vel[:, 2]) * ci
    return sky_x, sky_y, v_los


def _bin(sky_x, values, edges):
    """Mean, standard error of the mean, and count in each sky-x bin. The interior
    edges assign every star (the outer edges are the sample extremes)."""
    idx = np.searchsorted(edges[1:-1], sky_x, side="right")
    mean, se, n = [], [], []
    for k in range(K_BINS):
        sel = idx == k
        n.append(int(sel.sum()))
        mean.append(float(np.mean(values[sel])))
        se.append(float(np.std(values[sel], ddof=1) / np.sqrt(n[-1])))
    return np.array(mean), np.array(se), np.array(n)


def build_truth_data():
    """Lynden-Bell rotating Plummer, projected at INCL_TRUE -> binned <v_los>(x_sky)."""
    ic = build_cluster(
        PlummerProfile(r_h=R_H),
        masses=jnp.ones(N_STARS),
        key=jax.random.PRNGKey(SEED),
        rotation=LAM_TRUE,
    )
    sky_x, _sky_y, v_los = project_los(ic.positions, ic.velocities, INCL_TRUE)
    edges = np.quantile(sky_x, np.linspace(0, 1, K_BINS + 1))
    x_mid, _, _ = _bin(sky_x, sky_x, edges)
    vbar, se, _ = _bin(sky_x, v_los, edges)
    return edges, x_mid, vbar, se, ic.positions, ic.velocities


def build_template(edges):
    """g(x) = <|v| x/(2R) | x> from an independent non-rotating model sample."""
    ic = build_cluster(
        PlummerProfile(r_h=R_H),
        # same total mass as the truth cluster (1 Msun stars), so the same speed scale
        masses=jnp.full(N_MODEL, N_STARS / N_MODEL),
        key=jax.random.PRNGKey(SEED + 1),
    )
    pos, vel = np.asarray(ic.positions), np.asarray(ic.velocities)
    R = np.hypot(pos[:, 0], pos[:, 1])
    per_star = 0.5 * np.linalg.norm(vel, axis=1) * pos[:, 0] / R
    g, g_se, _ = _bin(pos[:, 0], per_star, edges)
    return g, g_se, pos, vel


def predicted_maps(pos, vel, lam, incl, x_edges, y_edges):
    """Expected <v_los> per star, (lam/2)|v| phi_hat . l(i), projected at ``incl``
    and binned (a) in sky x and (b) in (sky x, sky y)."""
    R = np.hypot(pos[:, 0], pos[:, 1])
    phi_hat = np.stack([-pos[:, 1] / R, pos[:, 0] / R, np.zeros_like(R)], axis=1)
    los = np.array([0.0, np.sin(incl), np.cos(incl)])
    per_star = 0.5 * lam * np.linalg.norm(vel, axis=1) * (phi_hat @ los)
    sky_x, sky_y, _ = project_los(pos, vel, incl)
    one_d, _, n = _bin(sky_x, per_star, x_edges)
    two_d = (
        np.histogram2d(sky_x, sky_y, [x_edges, y_edges], weights=per_star)[0]
        / (np.histogram2d(sky_x, sky_y, [x_edges, y_edges])[0])
    )
    return one_d, two_d, int(n.max())


def chi2_amplitude(A, vbar, se, g, g_se):
    return jnp.sum((vbar - A * g) ** 2 / (se**2 + (A * g_se) ** 2))


def main():
    print("=" * 78)
    print("ROTATION, PROJECTION, AND THE lambda-i DEGENERACY (B8)")
    print("=" * 78)
    A_true = LAM_TRUE * np.sin(INCL_TRUE)
    print(
        f"\n  truth: lam={LAM_TRUE}, i={np.degrees(INCL_TRUE):.0f} deg "
        f"-> amplitude A = lam sin(i) = {A_true:.4f}"
    )

    edges, x_mid, vbar, se, pos, vel = build_truth_data()
    g, g_se, mpos, mvel = build_template(edges)

    # The degeneracy is a property of the channel, checked on the model sample:
    # two (lam, i) with the same lam sin(i) give the same sky-x profile.
    lam_b = 0.9
    incl_b = float(np.arcsin(A_true / lam_b))
    y_edges = np.quantile(project_los(mpos, mvel, INCL_TRUE)[1], np.linspace(0, 1, 5))
    a1, a2, n_max = predicted_maps(mpos, mvel, LAM_TRUE, INCL_TRUE, edges, y_edges)
    b1, b2, _ = predicted_maps(mpos, mvel, lam_b, incl_b, edges, y_edges)
    d1 = float(np.max(np.abs(a1 - b1)) / np.max(np.abs(a1)))
    d1_bound = (n_max - 1) * EPS
    print(
        f"\n  same A, (lam,i)=({LAM_TRUE},{np.degrees(INCL_TRUE):.0f}) vs "
        f"({lam_b},{np.degrees(incl_b):.1f} deg): sky-x profile max rel diff {d1:.1e} "
        f"(rounding bound {d1_bound:.1e})"
    )
    d2 = np.abs(a2 - b2)
    print(
        "  for contrast, binned also in sky y (16 x 4): max diff "
        f"{float(np.max(d2)) * KMS:.3f} km/s, i.e. {float(np.max(d2) / (2.0 * np.median(se))):.1f} "
        "standard errors of a 2D bin (a quarter of the stars, twice the 1D SE) at N = 2e4"
    )

    # the model at the true amplitude, both noise sources included
    args = (jnp.asarray(vbar), jnp.asarray(se), jnp.asarray(g), jnp.asarray(g_se))
    chi2_true = float(chi2_amplitude(A_true, *args))
    p_true = float(stats.chi2.sf(chi2_true, K_BINS))
    print(f"\n  model at the true A: chi2_{K_BINS} = {chi2_true:.1f}, p = {p_true:.3f}")

    # maximum likelihood for A with errors in both the data and the template
    res = optimize.minimize_scalar(
        lambda A: float(chi2_amplitude(A, *args)), bracket=(0.0, 0.5, 1.0),
        method="brent", tol=1e-12,
    )
    A_hat = float(res.x)
    curv = float(jax.grad(jax.grad(chi2_amplitude))(A_hat, *args))
    sig_A = float(np.sqrt(2.0 / curv))
    pull = (A_hat - A_true) / sig_A
    p_pull = float(2.0 * stats.norm.sf(abs(pull)))
    print(f"  amplitude: A = {A_hat:.4f} +- {sig_A:.4f} (pull {pull:+.2f}, p = {p_pull:.3f}); "
          f"chi2_min = {res.fun:.1f} for {K_BINS - 1} dof")
    i_min = float(np.degrees(np.arcsin(A_hat)))
    print(f"  lam <= 1 -> sin(i) >= A: inclination lower limit i > {i_min:.1f} deg")
    print(f"  dA/d(lam, i) = ({np.sin(INCL_TRUE):.3f}, {LAM_TRUE * np.cos(INCL_TRUE):.3f}): "
          "one direction in (lam, i) is measured, the other not at all")

    make_figure(pos, vel, x_mid, vbar, se, g, A_hat, i_min)

    rows = [
        (f"model at true A (chi2_{K_BINS})", p_true > P_MIN, f"p = {p_true:.3f}"),
        ("A = lam sin(i) recovery (pull)", p_pull > P_MIN, f"p = {p_pull:.3f}"),
        ("(lam,i) degenerate in sky x", d1 <= d1_bound, f"{d1:.1e} <= {d1_bound:.0e}"),
    ]
    print("\n" + "-" * 78)
    all_ok = True
    for name, ok, val in rows:
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:40s} {val}")
    print("-" * 78)
    print("  ROTATION DEMO: ALL PASS" if all_ok else "  ROTATION DEMO: FAILED")
    return 0 if all_ok else 1


def make_figure(pos, vel, x_mid, vbar, se, g, A_hat, i_min):
    import matplotlib.pyplot as plt

    sky_x, sky_y, v_los = project_los(pos, vel, INCL_TRUE)
    v_los = v_los * KMS
    x_mid = np.asarray(x_mid)
    vbar = np.asarray(vbar) * KMS
    se = np.asarray(se) * KMS
    g = np.asarray(g) * KMS
    m = np.ones(x_mid.size, dtype=bool)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) the projected sky map coloured by v_los -- the rotation dipole.
    ax = axes[0]
    sub = np.random.default_rng(0).choice(len(sky_x), size=3000, replace=False)
    vmax = np.percentile(np.abs(v_los), 95)
    sc = ax.scatter(
        sky_x[sub], sky_y[sub], c=v_los[sub], s=4, cmap="RdBu_r", vmin=-vmax, vmax=vmax
    )
    fig.colorbar(sc, ax=ax, label=r"$v_{\rm los}$ [km s$^{-1}$]", fraction=0.046)
    lim = float(np.percentile(np.abs(np.concatenate([sky_x, sky_y])), 96))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"sky $x$  [pc]")
    ax.set_ylabel(r"sky $y$  [pc]")
    ax.set_aspect("equal")
    panel_label(ax, "(a)")

    # (b) the rotation curve <v_los>(x_sky) + the recovered slope.
    ax = axes[1]
    ax.errorbar(
        x_mid[m],
        vbar[m],
        yerr=se[m],
        fmt="o",
        ms=3.5,
        color=OI["black"],
        label=r"$\langle v_{\rm los}\rangle$",
        zorder=4,
    )
    ax.plot(
        x_mid[m],
        A_hat * np.asarray(g)[m],
        "-",
        color=OI["vermilion"],
        label=rf"$\hat A\,g(x)$, $\hat A={A_hat:.3f}$",
    )
    ax.set_xlabel(r"sky $x$  [pc]")
    ax.set_ylabel(r"$\langle v_{\rm los}\rangle$  [km s$^{-1}$]")
    ax.legend(fontsize=7)
    panel_label(ax, "(b)")

    # (c) the lam-i degeneracy: lam = A/sin(i), cut at the physical bound lam <= 1.
    ax = axes[2]
    incl = np.linspace(np.radians(i_min), np.radians(90), 200)
    ax.plot(
        np.degrees(incl),
        A_hat / np.sin(incl),
        "-",
        color=OI["purple"],
        label=r"$\lambda=\hat A/\sin i$",
    )
    ax.axhline(1.0, color="0.5", ls=":", lw=1.0)
    ax.axvline(i_min, color="0.5", ls="--", lw=1.0)
    ax.text(i_min + 1.5, 0.15, rf"$i>{i_min:.0f}^\circ$", color="0.3", fontsize=8)
    ax.scatter(
        [np.degrees(INCL_TRUE)],
        [LAM_TRUE],
        marker="*",
        s=110,
        color=OI["blue"],
        zorder=5,
        label="truth",
    )
    ax.set_xlabel(r"inclination $i$  [deg]")
    ax.set_ylabel(r"reversal probability $\lambda$")
    ax.set_xlim(0, 90)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, loc="lower right")
    panel_label(ax, "(c)")

    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_rotation")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_rotation.png",
                    "docs/website/60-science-demos/figures/demo_rotation.png")


if __name__ == "__main__":
    sys.exit(main())
