#!/usr/bin/env python
"""
Lynden-Bell rotation + Osipkov-Merritt anisotropy validation figures.

Five publication-quality figures anchored to passing tests in
``tests/validation/test_rotation_anisotropy_physics.py`` and
``tests/unit/kinematics/test_rotation.py``, each printing expected-vs-measured.

Two kinematic structures, both equilibria:
  - ROTATION (Lynden-Bell 1960): reversing v_phi of retrograde stars with
    probability lam samples f = f_2 [1 + lam Sgn(L_z)], whose density is that of
    f_2. First moment <v_phi>(R) = lam <|v_phi|>(R); second moments unchanged.
    Oracle: the lam = 1 Plummer mean L_z = 2048/(49 99 sqrt 2) sqrt(G M a).
  - OSIPKOV-MERRITT ANISOTROPY: the `anisotropy_radius` r_a realizes
    beta(r) = r^2/(r^2+r_a^2) via the OM DF (Merritt 1985).

Figures (-> anchoring tests):
  1. rotation_moments.png          <v_phi>(R) vs lam <|v_phi|>(R); mean L_z(lam) vs Lynden-Bell
  2. rotation_second_moments.png   OM beta(r) and azimuthal dispersion before/after reversal
  3. om_anisotropy_beta.png        Plummer & EFF beta(r) vs exact OM target
  4. rotation_gradient.png         r_h through the reversal (AD vs FD); lam by label replacement; r_a
  5. rotation_velocity_field.png   face-on (x,y): isotropic vs lam = 1

References:
    Lynden-Bell (1960), MNRAS 120, 204; Merritt (1985), AJ 90, 1027.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/validate_rotation_anisotropy.py
"""

import os
import sys

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

jax.config.update("jax_enable_x64", True)

from progenax import build_cluster
from progenax.kinematics import EFFVelocityDF, PlummerVelocityDF
from progenax.kinematics.rotation import (
    apply_lynden_bell_rotation,
    lynden_bell_rotation_surrogate,
    specific_angular_momentum_z,
)
from progenax.profiles import EFFProfile, PlummerProfile

LB60_COEFF = 2048.0 / (49.0 * 99.0 * np.sqrt(2.0))  # Lynden-Bell (1960) p. 207

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
G = 1.0
ZAXIS = jnp.array([0.0, 0.0, 1.0])
N_SAMPLES = 60_000
SEED = 42


def _cyl(pos, vel):
    x, y = np.asarray(pos[:, 0]), np.asarray(pos[:, 1])
    R = np.sqrt(x**2 + y**2)
    v_phi = (x * np.asarray(vel[:, 1]) - y * np.asarray(vel[:, 0])) / (R + 1e-30)
    return R, v_phi


def _isotropic_ic(n=N_SAMPLES, seed=0):
    prof = PlummerProfile(r_h=1.0)
    df = PlummerVelocityDF(r_h=1.0)
    m = jnp.ones(n)
    kp, kv = jax.random.split(jax.random.PRNGKey(seed))
    pos = prof.sample_positions(m, kp)
    vel = df.sample_velocities(pos, m, kv, G=G)
    return m, pos, vel


def _beta_binned(pos, vel, edges):
    radii = np.linalg.norm(np.asarray(pos), axis=1)
    r_hat = np.asarray(pos) / (radii[:, None] + 1e-30)
    v_r = np.sum(np.asarray(vel) * r_hat, axis=1)
    v_t = np.linalg.norm(np.asarray(vel) - v_r[:, None] * r_hat, axis=1)
    mids, beta = [], []
    for lo, hi in edges:
        mm = (radii >= lo) & (radii < hi)
        if mm.sum() < 200:
            continue
        mids.append(0.5 * (lo + hi))
        beta.append(1.0 - np.mean(v_t[mm] ** 2) / (2.0 * np.mean(v_r[mm] ** 2)))
    return np.array(mids), np.array(beta)


# ============================================================================
# Figure 1 -- first moment of the Lynden-Bell family
# ============================================================================
def fig_moments(output_dir):
    print("\n" + "=" * 60)
    print("FIG 1: <v_phi>(R) = lam <|v_phi|>(R); mean L_z(lam) vs Lynden-Bell (1960)")
    print("=" * 60)
    m, pos, vel = _isotropic_ic()
    n = pos.shape[0]
    u = jax.random.uniform(jax.random.PRNGKey(4), (n,))
    R, vphi0 = _cyl(pos, vel)
    edges = np.quantile(R[R < 4.0], np.linspace(0.0, 1.0, 11))
    mids = 0.5 * (edges[:-1] + edges[1:])
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    worst = 0.0
    for lam, col in zip((0.3, 0.6, 1.0), (OI["sky"], OI["blue"], OI["vermilion"])):
        _, vphi1 = _cyl(pos, apply_lynden_bell_rotation(vel, pos, u, lam, ZAXIS))
        meas, pred, se = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (R >= lo) & (R < hi)
            meas.append(np.mean(vphi1[sel]))
            pred.append(lam * np.mean(np.abs(vphi0[sel])))
            se.append(np.std(vphi1[sel]) / np.sqrt(sel.sum()))
        meas, pred, se = map(np.asarray, (meas, pred, se))
        pull = np.max(np.abs(meas - pred) / se)
        worst = max(worst, pull)
        print(
            f"  lam={lam}: max |<v_phi> - lam<|v_phi|>| / SE over 10 bins = {pull:.2f}"
        )
        axA.plot(mids, pred, "-", color=col, lw=1.6)
        axA.errorbar(
            mids, meas, se, fmt="o", color=col, ms=3.5, label=rf"$\lambda={lam}$"
        )
    axA.set_xlabel(r"cylindrical $R$ [pc]")
    axA.set_ylabel(r"$\langle v_\phi\rangle$")
    axA.legend(loc="upper right", title=r"line: $\lambda\langle|v_\phi|\rangle$")
    panel_label(axA, "(a)", loc="upper left")

    lz0 = specific_angular_momentum_z(vel, pos, ZAXIS)
    lams = np.linspace(0.0, 1.0, 6)
    a_pl = float(PlummerProfile(r_h=1.0).a)
    oracle = LB60_COEFF * np.sqrt(G * float(jnp.sum(m)) * a_pl)
    mean_lz = [
        float(
            jnp.mean(
                specific_angular_momentum_z(
                    apply_lynden_bell_rotation(vel, pos, u, lam, ZAXIS), pos, ZAXIS
                )
            )
        )
        for lam in lams
    ]
    sem = float(jnp.std(lz0)) / np.sqrt(n)
    rel = mean_lz[-1] / oracle - 1.0
    print(
        f"  lam=1 mean L_z = {mean_lz[-1]:.5f} vs Lynden-Bell {oracle:.5f}: "
        f"rel {rel:+.2e} ({(mean_lz[-1] - oracle) / sem:+.2f} SE)"
    )
    axB.plot(
        lams,
        lams * oracle,
        "-",
        color=OI["black"],
        lw=1.6,
        label=r"$\lambda\,\frac{2048}{49\cdot99\sqrt{2}}\sqrt{GMa}$",
    )
    axB.errorbar(
        lams, mean_lz, sem, fmt="o", color=OI["vermilion"], ms=4, label="sampled"
    )
    axB.set_xlabel(r"$\lambda$")
    axB.set_ylabel(r"$\langle L_z\rangle$ per unit mass")
    axB.legend(loc="upper left", fontsize=7.5)
    panel_label(axB, "(b)", loc="lower right")
    fig.tight_layout(pad=0.4)
    save_fig(fig, output_dir, "rotation_moments")
    passed = worst < 4.0 and abs(mean_lz[-1] - oracle) < 4.0 * sem
    print(f"  -> {'PASS' if passed else 'FAIL'}")
    return passed


# ============================================================================
# Figure 2 -- second moments unchanged by the reversal
# ============================================================================
def fig_second_moments(output_dir):
    print("\n" + "=" * 60)
    print("FIG 2: OM beta(r) unchanged; sigma_phi^2 = <v_phi^2> - lam^2 <|v_phi|>^2")
    print("=" * 60)
    r_a, lam = 1.5, 1.0
    m = jnp.ones(N_SAMPLES)
    kp, kv = jax.random.split(jax.random.PRNGKey(SEED))
    pos = PlummerProfile(r_h=1.0).sample_positions(m, kp)
    vel = PlummerVelocityDF(r_h=1.0, anisotropy_radius=r_a).sample_velocities(
        pos, m, kv, G=G
    )
    u = jax.random.uniform(jax.random.PRNGKey(5), (N_SAMPLES,))
    rot = apply_lynden_bell_rotation(vel, pos, u, lam, ZAXIS)
    edges = [(0.3, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 3.5)]
    mb, b0 = _beta_binned(pos, vel, edges)
    _, b1 = _beta_binned(pos, rot, edges)
    dbeta = float(np.max(np.abs(b1 - b0)))
    print(f"  max |beta_after - beta_before| = {dbeta:.1e} (star-by-star invariant)")
    R, vp0 = _cyl(pos, vel)
    _, vp1 = _cyl(pos, rot)
    qe = np.quantile(R[R < 4.0], np.linspace(0, 1, 9))
    mids, s_meas, s_pred = [], [], []
    for lo, hi in zip(qe[:-1], qe[1:]):
        sel = (R >= lo) & (R < hi)
        mids.append(np.mean(R[sel]))
        s_meas.append(np.std(vp1[sel]))
        s_pred.append(
            np.sqrt(np.mean(vp0[sel] ** 2) - lam**2 * np.mean(np.abs(vp0[sel])) ** 2)
        )
    dsig = float(np.max(np.abs(np.asarray(s_meas) / np.asarray(s_pred) - 1.0)))
    print(f"  sigma_phi about the mean vs prediction: max rel dev {dsig:.1e}")
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    rr = np.linspace(0.1, 3.5, 200)
    axA.plot(
        rr, rr**2 / (rr**2 + r_a**2), "-", color=OI["black"], lw=1.6, label="OM target"
    )
    axA.plot(mb, b0, "o", color=OI["blue"], ms=5, label="before")
    axA.plot(mb, b1, "x", color=OI["vermilion"], ms=6, label=r"after ($\lambda=1$)")
    axA.set_xlabel(r"$r$ [pc]")
    axA.set_ylabel(r"$\beta(r)$")
    axA.legend(loc="lower right")
    panel_label(axA, "(a)", loc="upper left")
    axB.plot(
        mids,
        [np.std(vp0[(R >= lo) & (R < hi)]) for lo, hi in zip(qe[:-1], qe[1:])],
        "o-",
        color=OI["blue"],
        ms=4,
        label=r"$\sigma_\phi$ before",
    )
    axB.plot(
        mids,
        s_pred,
        "-",
        color=OI["black"],
        lw=1.4,
        label=r"$\sqrt{\langle v_\phi^2\rangle-\lambda^2\langle|v_\phi|\rangle^2}$",
    )
    axB.plot(
        mids, s_meas, "s", color=OI["vermilion"], ms=4, label=r"$\sigma_\phi$ after"
    )
    axB.set_xlabel(r"cylindrical $R$ [pc]")
    axB.set_ylabel(r"$\sigma_\phi$")
    axB.legend(loc="upper right", fontsize=7)
    panel_label(axB, "(b)", loc="lower left")
    fig.tight_layout(pad=0.4)
    save_fig(fig, output_dir, "rotation_second_moments")
    passed = dbeta < 1e-10 and dsig < 1e-10
    print(f"  -> {'PASS' if passed else 'FAIL'}")
    return passed


# ============================================================================
# Figure 3 -- Osipkov-Merritt anisotropy beta(r)
# ============================================================================
def fig_om_anisotropy(output_dir):
    print("\n" + "=" * 60)
    print("FIG 3: Osipkov-Merritt anisotropy beta(r) = r^2/(r^2+r_a^2)")
    print("=" * 60)

    r_a = 1.5
    edges = [(0.3, 0.6), (0.6, 0.9), (0.9, 1.3), (1.3, 1.8), (1.8, 2.5), (2.5, 3.5)]
    m = jnp.ones(N_SAMPLES)

    prof_p = PlummerProfile(r_h=1.0)
    df_p = PlummerVelocityDF(r_h=1.0, anisotropy_radius=r_a)
    kp, kv = jax.random.split(jax.random.PRNGKey(SEED))
    pos_p = prof_p.sample_positions(m, kp)
    vel_p = df_p.sample_velocities(pos_p, m, kv, G=G)
    mp, bp = _beta_binned(pos_p, vel_p, edges)

    prof_e = EFFProfile(a=1.0, gamma=4.0, r_t=15.0)
    df_e = EFFVelocityDF(a=1.0, gamma=4.0, r_t=15.0, anisotropy_radius=r_a)
    kp2, kv2 = jax.random.split(jax.random.PRNGKey(SEED + 1))
    pos_e = prof_e.sample_positions(m, kp2)
    vel_e = df_e.sample_velocities(pos_e, m, kv2, G=G)
    me, be = _beta_binned(pos_e, vel_e, edges)

    tp = mp**2 / (mp**2 + r_a**2)
    te = me**2 / (me**2 + r_a**2)
    dev_p = float(np.max(np.abs(bp - tp)))
    dev_e = float(np.max(np.abs(be - te)))
    passed = dev_p < 0.04 and dev_e < 0.05
    print(
        f"  Plummer OM beta vs target: max dev = {dev_p:.3f} (tol 0.04)  "
        f"-> {'PASS' if dev_p < 0.04 else 'FAIL'}"
    )
    print(
        f"  EFF OM beta vs target:     max dev = {dev_e:.3f} (tol 0.05)  "
        f"-> {'PASS' if dev_e < 0.05 else 'FAIL'}"
    )

    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    rr = np.linspace(0.1, 3.5, 200)
    ax.plot(
        rr,
        rr**2 / (rr**2 + r_a**2),
        "-",
        color=OI["black"],
        lw=2.0,
        label=r"exact OM $\frac{r^2}{r^2+r_a^2}$",
    )
    ax.plot(
        mp,
        bp,
        "o",
        color=OI["blue"],
        ms=5,
        mec="white",
        mew=0.5,
        label="Plummer (sampled)",
    )
    ax.plot(
        me,
        be,
        "s",
        color=OI["vermilion"],
        ms=5,
        mec="white",
        mew=0.5,
        label="EFF (sampled)",
    )
    ax.axvline(r_a, color="0.5", ls=":", lw=1.0)
    ax.text(r_a + 0.05, 0.05, r"$r_a$", color="0.4", fontsize=8.5)
    ax.set_xlabel(r"$r$ [pc]")
    ax.set_ylabel(r"anisotropy $\beta(r)$")
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right")
    ax.text(
        0.04,
        0.96,
        "direction-stretch\n→ exact OM\n(cf. Michie: suppressed)",
        transform=ax.transAxes,
        fontsize=7.5,
        va="top",
    )
    fig.tight_layout(pad=0.4)
    save_fig(fig, output_dir, "om_anisotropy_beta")
    print("  saved om_anisotropy_beta.{png,pdf}")
    return passed


# ============================================================================
# Figure 4 -- gradient validation
# ============================================================================
def _grad_sweep(loss, xs, h):
    ad = np.array([float(jax.grad(loss)(float(x))) for x in xs])
    fd = np.array(
        [float((loss(float(x) + h) - loss(float(x) - h)) / (2 * h)) for x in xs]
    )
    rel = np.abs(ad - fd) / (np.abs(ad) + np.abs(fd) + 1e-30)
    return ad, fd, rel


def _lam_panel(ax, m, pos, vel, n_draws=2048):
    """lam enters through which stars are reversed. The label-replacement
    surrogate's lam-gradient, averaged over draws, against the exact
    d/dlam E[g] for g = <L_z>^2: each retrograde star adds d_i = 2|L_z,i|/N
    independently with probability lam, so
    E[g] = (m0 + lam S)^2 + lam (1 - lam) V, S = sum d_i, V = sum d_i^2."""
    # The surrogate evaluates g once per retrograde star, so its cost is O(N^2)
    # per draw; 400 stars and sequential draws keep memory small.
    pos, vel = pos[:400], vel[:400]
    n = pos.shape[0]
    lz = specific_angular_momentum_z(vel, pos, ZAXIS)
    d = jnp.where(lz < 0.0, -2.0 * lz, 0.0) / n
    m0, S, V = float(jnp.mean(lz)), float(jnp.sum(d)), float(jnp.sum(d * d))

    def obs(v):
        return jnp.mean(specific_angular_momentum_z(v, pos, ZAXIS)) ** 2

    lams = np.linspace(0.1, 0.9, 5)
    means, ses, exact = [], [], []
    keys = jax.random.split(jax.random.PRNGKey(9), n_draws)
    for lam in lams:

        def one(k, lam=lam):
            u = jax.random.uniform(k, (n,))
            return jax.grad(
                lambda l: lynden_bell_rotation_surrogate(obs, vel, pos, u, l, ZAXIS)
            )(lam)

        g = jax.lax.map(jax.jit(one), keys, batch_size=64)
        means.append(float(jnp.mean(g)))
        ses.append(float(jnp.std(g)) / np.sqrt(n_draws))
        exact.append(2.0 * (m0 + lam * S) * S + (1.0 - 2.0 * lam) * V)
    means, ses, exact = map(np.asarray, (means, ses, exact))
    pull = float(np.max(np.abs(means - exact) / ses))
    print(f"  d E[<L_z>^2]/d lam, label replacement vs exact: max pull {pull:.2f} SE")
    ax.plot(lams, exact, "-", color=OI["blue"], lw=1.8, label="exact")
    ax.errorbar(
        lams,
        means,
        ses,
        fmt="o",
        color=OI["vermilion"],
        ms=4,
        mfc="none",
        label="label replacement",
    )
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$\partial\,\mathbb{E}[\langle L_z\rangle^2] / \partial\lambda$")
    ax.legend(loc="best")
    panel_label(ax, "(b)", loc="upper left")
    return pull < 4.0


def fig_gradient(output_dir):
    print("\n" + "=" * 60)
    print("FIG 4: gradient validation (autodiff vs finite difference)")
    print("=" * 60)
    m, pos, vel = _isotropic_ic(n=3000)

    def mean_lz_rh(r_h):
        # Pathwise through the reflection: r_h rescales positions and velocities
        # self-similarly, so no star crosses L_z = 0 and the map is smooth.
        ic = build_cluster(
            PlummerProfile(r_h=r_h), masses=m, key=jax.random.PRNGKey(2), rotation=0.6
        )
        return jnp.mean(specific_angular_momentum_z(ic.velocities, ic.positions, ZAXIS))

    # r_a anisotropy: with a fixed PRNG key the OM stretch makes <v_r^2> a smooth,
    # deterministic function of r_a (the random draws are fixed, then r_a-scaled).
    prof_p = PlummerProfile(r_h=1.0)
    kfix = jax.random.PRNGKey(7)
    pos_fix = prof_p.sample_positions(jnp.ones(3000), jax.random.PRNGKey(8))

    def mean_vr2(r_a):
        df = PlummerVelocityDF(r_h=1.0, anisotropy_radius=r_a)
        v = df.sample_velocities(pos_fix, jnp.ones(3000), kfix, G=G)
        radii = jnp.linalg.norm(pos_fix, axis=1)
        r_hat = pos_fix / (radii[:, None] + 1e-30)
        v_r = jnp.sum(v * r_hat, axis=1)
        return jnp.mean(v_r**2)

    specs = [
        (
            "r_h",
            r"$r_h$ [pc]",
            r"$\partial\,\langle L_z\rangle / \partial r_h$ ($\lambda=0.6$)",
            mean_lz_rh,
            np.linspace(0.7, 1.5, 9),
            1e-5,
        ),
        (
            "r_a",
            r"$r_a$ [pc]",
            r"$\partial\,\langle v_r^2\rangle / \partial r_a$",
            mean_vr2,
            np.linspace(1.0, 3.0, 9),
            1e-4,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    worst = 0.0
    lam_ok = _lam_panel(axes[1], m, pos, vel)
    for ax, (key, xlab, ylab, loss, xs, h), tag in zip(axes[[0, 2]], specs, "ac"):
        ad, fd, rel = _grad_sweep(loss, xs, h)
        worst = max(worst, float(np.max(rel)))
        ax.plot(xs, ad, "-", color=OI["blue"], lw=1.8, label="autodiff", zorder=2)
        ax.plot(
            xs,
            fd,
            "o",
            color=OI["vermilion"],
            ms=4.5,
            mfc="none",
            mew=1.2,
            label="finite diff",
            zorder=3,
        )
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.legend(loc="best")
        ax.text(
            0.5,
            0.05,
            rf"max rel err $={np.max(rel):.0e}$",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5),
        )
        panel_label(ax, f"({tag})", loc="upper left")
        print(
            f"  d(loss)/d{key:6}: max rel err {np.max(rel):.2e}  "
            f"-> {'DIFFERENTIABLE' if np.max(rel) < 1e-3 else 'CHECK'}"
        )

    passed = worst < 1e-3 and lam_ok
    print(f"  overall worst rel err {worst:.2e}  -> {'PASS' if passed else 'FAIL'}")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save_fig(fig, output_dir, "rotation_gradient")
    print("  saved rotation_gradient.{png,pdf}")
    return passed


# ============================================================================
# Figure 5 -- face-on velocity field: isotropic vs Lynden-Bell lam = 1
# ============================================================================
def fig_velocity_field(output_dir):
    print("\n" + "=" * 60)
    print("FIG 5: face-on velocity field (isotropic vs lam = 1)")
    print("=" * 60)

    m, pos, vel = _isotropic_ic(n=20_000, seed=3)
    x, y, z = np.asarray(pos[:, 0]), np.asarray(pos[:, 1]), np.asarray(pos[:, 2])
    R = np.sqrt(x**2 + y**2)
    slab = (np.abs(z) < 0.4) & (R < 2.5) & (R > 0.15)
    idx = np.where(slab)[0]
    rng = np.random.default_rng(0)
    if len(idx) > 280:
        idx = rng.choice(idx, 280, replace=False)

    vx, vy = np.asarray(vel[:, 0]), np.asarray(vel[:, 1])
    # in-plane velocity directions (unit) before and after the reversal
    norm_i = np.hypot(vx[idx], vy[idx]) + 1e-30
    u = jax.random.uniform(jax.random.PRNGKey(6), (pos.shape[0],))
    vrot = apply_lynden_bell_rotation(vel, pos, u, 1.0, ZAXIS)
    sx, sy = np.asarray(vrot[:, 0]), np.asarray(vrot[:, 1])
    norm_s = np.hypot(sx[idx], sy[idx]) + 1e-30
    vphi = (x[idx] * sy[idx] - y[idx] * sx[idx]) / (R[idx] + 1e-30)
    coherent = bool(np.all(vphi >= 0))  # lam = 1: every star prograde
    print(
        f"  lam=1: every star prograde (v_phi>=0): {coherent}; "
        f"<v_phi>={float(np.mean(vphi)):.3f}  -> {'PASS' if coherent else 'FAIL'}"
    )

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(6.8, 3.4), sharex=True, sharey=True)
    axA.quiver(
        x[idx],
        y[idx],
        vx[idx] / norm_i,
        vy[idx] / norm_i,
        color=OI["sky"],
        scale=22,
        width=0.005,
        alpha=0.85,
    )
    axA.set_title("isotropic IC", fontsize=9)
    axA.set_xlabel(r"$x$ [pc]")
    axA.set_ylabel(r"$y$ [pc]")
    panel_label(axA, "(a)", loc="upper left")

    axB.quiver(
        x[idx],
        y[idx],
        sx[idx] / norm_s,
        sy[idx] / norm_s,
        vphi,
        cmap="viridis",
        scale=22,
        width=0.005,
    )
    axB.set_title(r"Lynden-Bell, $\lambda=1$", fontsize=9)
    axB.set_xlabel(r"$x$ [pc]")
    panel_label(axB, "(b)", loc="upper left")
    for ax in (axA, axB):
        ax.set_aspect("equal")
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.6, 2.6)

    fig.tight_layout(pad=0.4, w_pad=0.6)
    save_fig(fig, output_dir, "rotation_velocity_field")
    print("  saved rotation_velocity_field.{png,pdf}")
    return coherent


def main():
    print("\n" + "=" * 70)
    print("PROGENAX ROTATION + OSIPKOV-MERRITT ANISOTROPY VALIDATION FIGURES")
    print("=" * 70)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = {
        "Fig 1  Lynden-Bell first moment": fig_moments(OUTPUT_DIR),
        "Fig 2  second moments unchanged": fig_second_moments(OUTPUT_DIR),
        "Fig 3  Osipkov-Merritt anisotropy": fig_om_anisotropy(OUTPUT_DIR),
        "Fig 4  gradient validation (AD vs FD)": fig_gradient(OUTPUT_DIR),
        "Fig 5  face-on velocity field": fig_velocity_field(OUTPUT_DIR),
    }

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    all_ok = all(results.values())
    print("=" * 70)
    print(
        "  ALL ROTATION/ANISOTROPY FIGURES PASS" if all_ok else "  SOME FIGURES FAILED"
    )
    print("=" * 70)
    print(f"\nFigures written to {OUTPUT_DIR}/")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
