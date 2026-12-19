#!/usr/bin/env python
r"""B9 -- Binary energy budget: the cluster's virial balance and its binaries' binding.

A cluster with primordial binaries carries two energies. ``build_binary_cluster``
treats each binary as a point mass at its centre of mass (COM), virializes those
system COMs to Q = 1/2, and then places the two stars on their Kepler orbit about
the COM. The orbital binding of the binaries is therefore a separate store that
the virial scaling never touches. This demo checks that separation exactly and
explains the virial ratio of the resolved stars.

Exact identities (gate: the float64 rounding bound of each sum, (n - 1) eps for a
sum of n terms):
  * Q_com = T_com/|W_com| reconstructed from the resolved stars equals the
    requested 1/2;
  * the kinetic energy splits exactly, T = T_com + sum_b mu_b v_rel,b^2 / 2;
  * the same random key lays identical binaries into two different clusters
    (EFF and King): E_internal agrees to the rounding of the stars' separations,
    stored as differences of absolute positions.

Statistical tests of the population, recovered from each binary's phase-space
state alone (gate p > 0.01 each):
  * periods P = 2 pi sqrt(a^3 / G M_b), a from the orbital energy: log-uniform in
    the band each was drawn from (KS, pooled over the 10 sweep clusters);
  * eccentricities from the Runge-Lenz vector: thermal below each pair's Roche
    ceiling e_max(P, m1, m2) = 1 - max_i R_i / (r_L(q_i) a), the eccentricity at
    which either ZAMS star fills its Eggleton (1983) lobe at pericentre, so
    (e/e_max)^2 is uniform (KS), with P and the masses also recovered;
  * mass ratios: uniform on [0.3, 1] (KS);
  * number of binaries: binomial with the requested f_b (chi^2 over the sweeps;
    f_b = 1 must give every system a companion);
  * the resolved virial ratio Q_res = T/|W| of all the stars is what random
    orbital phases give: each binary is in virial balance only on time average
    (<T_b> = |<W_b>|/2) and is caught at a random mean anomaly, so Q_res scatters
    about 1/2 with a spread set by the few most bound binaries. For every cluster,
    holding everything but the phases fixed, we redraw the mean anomalies, solve
    Kepler's equation, and place the observed Q_res in that distribution; the 11
    independent placements must be uniform (KS).

Reported, not gated: the fraction of binaries whose ZAMS stars would touch at
pericentre, a(1 - e) < R_1 + R_2; the tidal (quadrupole) remainder E - E_com - E_internal,
and the ratio |E_internal|/|W_com|, which at fixed radius and population scales
as 1/N_sys (E_internal grows as N, W_com as N^2), so its value belongs to this
N_sys = 2000 cluster only.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_binary_energy_budget.py
"""

import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

from jaxstro.constants import RSUN_CM
from jaxstro.units import STELLAR

from progenax import (
    EFFProfile,
    EFFVelocityDF,
    KingProfile,
    KingVelocityDF,
    ThermalEccentricity,
    compute_kinetic_energy,
    compute_potential_energy,
)
from progenax.binaries import (
    IndependentCompanions,
    MoeCompanions,
    binary_energy_budget,
)
from progenax.binaries.period import LogUniformPeriod
from progenax.builders import Systems, build_binary_cluster
from progenax.imf import Maschberger
from progenax.imf.binary import ConstantBinaryFraction, FlatMassRatio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIG = "docs/website/60-science-demos/figures"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2 -> lengths pc, masses Msun, velocities pc/Myr
ERG = STELLAR.mass_scale_cgs * STELLAR.velocity_scale_cgs**2  # erg per Msun pc^2 Myr^-2
DAYS_PER_TIME_UNIT = STELLAR.time_scale_cgs / 86400.0
KMS_PER_PC_MYR = STELLAR.velocity_scale_cgs / 1.0e5  # km s^-1 per pc Myr^-1
EPS = np.finfo(np.float64).eps
RSUN = RSUN_CM / STELLAR.length_scale_cgs  # pc

# --- cluster + population configuration ------------------------------------- #
N_SYSTEMS = 2000  # system COMs (resolved stars up to ~2N at f_b=1)
SEED = 0

# EFF young-cluster profile (extended power-law halo; gamma ~ 2.5 is YMC-typical).
EFF_A, EFF_GAMMA, EFF_RT = 1.0, 2.5, 15.0
# King GC-like comparison (concentrated; r_t derived self-consistently from W0).
KING_W0, KING_RC = 7.0, 1.0

# Maschberger (smooth, differentiable) primary IMF over the stellar range.
PRIMARY_IMF = Maschberger(alpha=2.3, m_min=0.08, m_max=100.0)
Q_MIN = 0.3
Q_DIST = FlatMassRatio(q_min=Q_MIN)
ECC_DIST = ThermalEccentricity()

# Period sweep (EFF, f_b=0.5): log10(P/day) band centres, tight -> wide.
LOGP_CENTERS = [1.5, 2.5, 3.5, 4.5, 5.5]
LOGP_BAND = 0.25  # half-width of the log-uniform period band [dex]
HARDNESS_FB = 0.5

# Binary-fraction sweep (EFF, fixed broad Opik period band).
FB_VALUES = [0.1, 0.3, 0.5, 0.7, 1.0]
FB_LOGP = (1.5, 5.5)
FB_SWEEP_PERIOD = LogUniformPeriod(log_P_min=FB_LOGP[0], log_P_max=FB_LOGP[1])

P_MIN = 0.01  # significance level of every statistical test
K_PHASE = 2000  # orbital-phase redraws per cluster


def _eff():
    return EFFProfile(a=EFF_A, gamma=EFF_GAMMA, r_t=EFF_RT), EFFVelocityDF(
        a=EFF_A, gamma=EFF_GAMMA, r_t=EFF_RT
    )


def _king():
    prof = KingProfile.from_W0_rc(W0=KING_W0, r_c=KING_RC)
    df = KingVelocityDF(W0=KING_W0, r_c=KING_RC)  # solves its own ODE; r_t derived
    return prof, df


def _indep(fbin, period_dist):
    return IndependentCompanions(
        binary_fraction=ConstantBinaryFraction(fbin),
        q_distribution=Q_DIST,
        period_distribution=period_dist,
        eccentricity_distribution=ECC_DIST,
    )


BUILD_SECONDS = []


def _build(profile, df, companion_model, key):
    t0 = time.perf_counter()
    ic = build_binary_cluster(
        profile=profile,
        velocity_df=df,
        primary_imf=PRIMARY_IMF,
        companion_model=companion_model,
        target=Systems(N_SYSTEMS),
        key=key,
        units=STELLAR,
        Q=0.5,
    )
    jax.block_until_ready(ic.positions)
    BUILD_SECONDS.append(time.perf_counter() - t0)
    return ic


def _half_mass_radius(ic):
    """Radius enclosing half the total mass (the cluster's physical size)."""
    r = np.asarray(jnp.linalg.norm(ic.positions, axis=1))
    m = np.asarray(ic.masses)
    order = np.argsort(r)
    cum = np.cumsum(m[order])
    half = 0.5 * cum[-1]
    return float(r[order][np.searchsorted(cum, half)])


# --------------------------------------------------------------------------- #
# Sweeps
# --------------------------------------------------------------------------- #
def hardness_sweep():
    """EFF, f_b=0.5: vary the period-band centre (tight -> wide)."""
    prof, df = _eff()
    out = []
    for i, c in enumerate(LOGP_CENTERS):
        period = LogUniformPeriod(log_P_min=c - LOGP_BAND, log_P_max=c + LOGP_BAND)
        ic = _build(prof, df, _indep(HARDNESS_FB, period), jax.random.PRNGKey(SEED + i))
        out.append(analyse(ic, (c - LOGP_BAND, c + LOGP_BAND), HARDNESS_FB, 10 + i))
    return out


def fb_sweep():
    """EFF, fixed broad period band: vary the binary fraction."""
    prof, df = _eff()
    out = []
    for i, fb in enumerate(FB_VALUES):
        ic = _build(
            prof, df, _indep(fb, FB_SWEEP_PERIOD), jax.random.PRNGKey(SEED + 100 + i)
        )
        out.append(analyse(ic, FB_LOGP, fb, 20 + i))
    return out


def environment_point():
    """SAME Moe population (same key -> identical E_internal) in EFF vs King."""
    moe = MoeCompanions()
    key = jax.random.PRNGKey(SEED + 200)
    eff_prof, eff_df = _eff()
    king_prof, king_df = _king()
    ic_eff = _build(eff_prof, eff_df, moe, key)
    ic_king = _build(king_prof, king_df, moe, key)
    return analyse(ic_eff, None, None, 30), analyse(ic_king, None, None, 31)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Per-binary state and the phase test
# --------------------------------------------------------------------------- #
def binary_state(ic):
    """Internal orbit of every two-member system, from its stars' positions and
    velocities alone: energy, semi-major axis, period, eccentricity, mass ratio."""
    sid = np.asarray(ic.primordial_system_id)
    m = np.asarray(ic.masses)
    x = np.asarray(ic.positions)
    v = np.asarray(ic.velocities)
    order = np.argsort(sid, kind="stable")
    _, start, count = np.unique(sid[order], return_index=True, return_counts=True)
    pair = count == 2
    i1, i2 = order[start[pair]], order[start[pair] + 1]
    m1, m2 = m[i1], m[i2]
    r = x[i2] - x[i1]
    u = v[i2] - v[i1]
    mu = m1 * m2 / (m1 + m2)
    GM = G * (m1 + m2)
    rr = np.linalg.norm(r, axis=1)
    uu = np.linalg.norm(u, axis=1)
    E = 0.5 * mu * uu**2 - G * m1 * m2 / rr
    a = G * m1 * m2 / (2.0 * np.abs(E))
    e_vec = (uu[:, None] ** 2 * r - np.sum(r * u, axis=1)[:, None] * u) / GM[:, None] - r / rr[:, None]
    P_days = 2.0 * np.pi * np.sqrt(a**3 / GM) * DAYS_PER_TIME_UNIT
    radii = np.asarray(ic.stellar_radii) * RSUN
    contact = a * (1.0 - np.linalg.norm(e_vec, axis=1)) < radii[i1] + radii[i2]
    xmag = np.maximum(np.linalg.norm(x[i1], axis=1), np.linalg.norm(x[i2], axis=1))
    vmag = np.maximum(np.linalg.norm(v[i1], axis=1), np.linalg.norm(v[i2], axis=1))
    # rounding of E_b from storing each star's absolute position and velocity:
    # the separation carries eps |x| absolute error, the relative speed eps |v|
    E_round = 4.0 * EPS * (G * m1 * m2 / rr * xmag / rr + mu * uu * vmag)
    return dict(
        m1=m1, m2=m2, mu=mu, k=G * m1 * m2, E=E, a=a, e=np.linalg.norm(e_vec, axis=1),
        logP=np.log10(P_days), q=np.minimum(m1, m2) / np.maximum(m1, m2),
        T_int=0.5 * mu * uu**2, W_int=-G * m1 * m2 / rr, E_round=E_round,
        contact=contact,
    )


def tidal_energy(ic, chunk=100):
    """Tidal (quadrupole and higher) energy, computed directly: the sum over pairs of
    systems (a, b), at least one a binary, of sum_{i in a, j in b} -G m_i m_j / r_ij
    + G M_a M_b / R_ab. Each pair's difference is (separation/R)^2 of its own size,
    so this keeps the digits that E - E_com - E_internal loses to cancellation.
    Returns the energy and a rounding bound for it."""
    sid = np.asarray(ic.primordial_system_id)
    m = np.asarray(ic.masses)
    x = np.asarray(ic.positions)
    order = np.argsort(sid, kind="stable")
    _, start, count = np.unique(sid[order], return_index=True, return_counts=True)
    i1 = order[start]
    i2 = order[start + (count - 1)]  # = i1 for a single star (given zero mass below)
    P = np.stack([x[i1], x[i2]], axis=1)  # (S, 2, 3)
    Mm = np.stack([m[i1], np.where(count == 2, m[i2], 0.0)], axis=1)  # (S, 2)
    Ms = Mm.sum(axis=1)
    X = np.einsum("sk,skc->sc", Mm, P) / Ms[:, None]
    binary = count == 2
    S = Ms.size
    total, bound = 0.0, 0.0
    starts = np.arange(0, S, chunk)
    for a0 in starts:
        A = np.arange(a0, min(a0 + chunk, S))
        keep = (np.arange(S)[None, :] > A[:, None]) & (binary[A][:, None] | binary[None, :])
        d = P[A][:, :, None, None, :] - P[None, None, :, :, :]  # (c, 2, S, 2, 3)
        r = np.linalg.norm(d, axis=-1)
        r = np.where(keep[:, None, :, None], r, 1.0)  # pairs outside the sum: never used
        stars = np.einsum("ci,sj,cisj->cs", Mm[A], Mm, 1.0 / r)
        Rab = np.linalg.norm(X[A][:, None, :] - X[None, :, :], axis=-1)
        Rab = np.where(keep, Rab, 1.0)
        com = Ms[A][:, None] * Ms[None, :] / Rab
        diff = np.where(keep, -G * (stars - com), 0.0)
        total += float(diff.sum())
        # each pair: rounding of its five terms, eps times their size, plus the sum
        bound += float(np.where(keep, 6.0 * EPS * G * com, 0.0).sum())
    return total, bound + EPS * S * abs(total)


def solve_kepler(M, e):
    """Eccentric anomaly for mean anomaly M in [0, pi]. Newton from E = pi: on
    [0, pi] the residual E - e sin E - M is increasing and convex and is >= 0 at
    pi, so the iterates decrease monotonically to the root."""
    Ecc = np.full_like(M, np.pi)
    for _ in range(200):
        step = (Ecc - e * np.sin(Ecc) - M) / (1.0 - e * np.cos(Ecc))
        Ecc = Ecc - step
        if np.max(np.abs(step)) < 1e-15:
            break
    resid = np.max(np.abs(Ecc - e * np.sin(Ecc) - M))
    assert resid < 1e-12, f"Kepler solve did not converge: {resid:.1e}"
    return Ecc


def phase_distribution(b, T_com, W_rest, seed):
    """Q_res over random orbital phases with masses, orbits and COM state fixed.

    r/a = 1 - e cos E depends on the mean anomaly only through cos E, which is
    symmetric about pi, so drawing M uniform on [0, pi] gives the time-averaged
    distribution of every separation. T_b = E_b - W_b, W_b = -G m1 m2 / r.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(K_PHASE)
    chunk = 250
    for j in range(0, K_PHASE, chunk):
        M = rng.uniform(0.0, np.pi, (chunk, b["E"].size))
        Ecc = solve_kepler(M, b["e"])
        Wb = -b["k"] / (b["a"] * (1.0 - b["e"] * np.cos(Ecc)))
        Tb = b["E"] - Wb
        out[j:j + chunk] = (T_com + Tb.sum(axis=1)) / np.abs(W_rest + Wb.sum(axis=1))
    return out


def analyse(ic, band, f_b, seed):
    bud = binary_energy_budget(ic.positions, ic.velocities, ic.masses,
                               ic.primordial_system_id, G=G)
    b = binary_state(ic)
    T_res = float(compute_kinetic_energy(ic.velocities, ic.masses))
    W_res = float(compute_potential_energy(ic.positions, ic.masses, G=G))
    T_com, W_com = float(bud.T_com), float(bud.W_com)
    E_int = float(np.sum(b["E"]))
    n_res = int(np.asarray(ic.masses).size)
    W_rest = W_res - float(np.sum(b["W_int"]))  # COM + tidal, held fixed over phases
    Qdist = phase_distribution(b, T_com, W_rest, seed)
    Q_res = T_res / abs(W_res)
    W_tidal, W_tidal_bound = tidal_energy(ic)
    # Heggie (1975) hardness: |E_b| against kT, the mean kinetic energy per system
    # (the particles a binary meets are systems): (3/2) kT = T_com / N_sys
    kT = 2.0 * T_com / (3.0 * N_SYSTEMS)
    m_all = np.asarray(ic.masses)
    return dict(
        bud=bud, b=b, band=band, f_b=f_b, n_bin=int(b["E"].size),
        Q_com=float(bud.Q_com), Q_res=Q_res, T_com=T_com, W_com=W_com, E_int=E_int,
        E_int_budget=float(bud.E_internal),
        T_split=abs(T_res - T_com - float(np.sum(b["T_int"]))) / T_res,
        T_split_tol=(n_res - 1) * EPS,
        Q_com_tol=(N_SYSTEMS * (N_SYSTEMS - 1) // 2) * EPS,
        tidal=W_tidal / abs(W_com),
        tidal_by_subtraction=((T_res + W_res) - (T_com + W_com) - E_int) / abs(W_com),
        tidal_subtraction_bound=(float(np.sum(b["E_round"])) + W_tidal_bound
                                 + n_res * EPS * (abs(T_res) + abs(W_res))) / abs(W_com),
        Q_pit=float(np.mean(Qdist <= Q_res)),
        Q_band=np.percentile(Qdist, [2.5, 16, 50, 84, 97.5]),
        N_eff=float(np.sum(np.abs(b["E"])) ** 2 / np.sum(b["E"] ** 2)),
        M_tot=float(np.sum(np.asarray(ic.masses))),
        r_h=_half_mass_radius(ic),
        soft_frac=float(np.mean(np.abs(b["E"]) < kT)),
        sigma_1d_kms=float(np.sqrt(2.0 * T_com / (3.0 * np.sum(m_all)))) * KMS_PER_PC_MYR,
    )


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _q_panel(ax, xs, pts, xlabel):
    ax.axhline(0.5, color="0.7", lw=0.8, ls=":")
    band = np.array([p["Q_band"] for p in pts])
    dx = 0.02 * (xs.max() - xs.min())
    ax.vlines(xs + dx, band[:, 0], band[:, 4], color="0.55", lw=0.9)
    ax.vlines(xs + dx, band[:, 1], band[:, 3], color="0.35", lw=3.0,
              label="random orbital phases (68%, 95%)")
    ax.plot(xs, [p["Q_com"] for p in pts], "o", color=OI["blue"], ms=4.5,
            label=r"$Q_{\rm com}$ (system centres)")
    ax.plot(xs, [p["Q_res"] for p in pts], "s", color=OI["vermilion"], ms=4.5,
            label=r"$Q_{\rm res}$ (resolved stars)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"virial ratio $T/|W|$")


def make_sweep_figure(hardness, fbs, moe_eff):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    logp = np.array(LOGP_CENTERS)
    _q_panel(axes[0, 0], logp, hardness,
             r"period band centre $\log_{10}(P/{\rm day})$ (tight $\rightarrow$ wide)")
    axes[0, 0].legend(fontsize=6.5, loc="lower left", frameon=False)
    panel_label(axes[0, 0], "(a)", loc="upper right")

    ax = axes[0, 1]
    ax.semilogy(logp, [abs(p["E_int"]) * ERG for p in hardness], "o-", color=OI["green"],
                label=r"$|E_{\rm int}|$ (binary orbits)")
    ax.semilogy(logp, [abs(p["W_com"]) * ERG for p in hardness], "^-", color=OI["purple"],
                label=r"$|W_{\rm com}|$ (cluster)")
    ax.set_xlabel(r"period band centre $\log_{10}(P/{\rm day})$")
    ax.set_ylabel(r"energy [erg]")
    ax.set_ylim(5e45, 2e50)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    panel_label(ax, "(b)", loc="upper left")

    fb = np.array([p["f_b"] for p in fbs])
    _q_panel(axes[1, 0], fb, fbs, r"binary fraction $f_b$")
    panel_label(axes[1, 0], "(c)", loc="upper right")

    ax = axes[1, 1]
    ax.semilogy(fb, [abs(p["E_int"] / p["W_com"]) for p in fbs], "o-", color=OI["orange"],
                label=r"independent $P$, $q$, $e$ ($\log P = 1.5$–$5.5$)")
    ax.scatter([moe_eff["n_bin"] / N_SYSTEMS], [abs(moe_eff["E_int"] / moe_eff["W_com"])],
               marker="*", s=90, color=OI["black"], zorder=5,
               label="Moe & Di Stefano (2017)")
    ax.set_xlabel(r"binary fraction $f_b$")
    ax.set_ylabel(r"$|E_{\rm int}|/|W_{\rm com}|$ at $N_{\rm sys}=2000$")
    ax.set_ylim(100.0, 5000.0)
    ticks = [100, 200, 500, 1000, 2000, 5000]
    ax.set_yticks(ticks)
    ax.set_yticklabels([rf"${t}$" for t in ticks])
    ax.legend(fontsize=7, frameon=False, loc="center right")
    panel_label(ax, "(d)", loc="upper left")

    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_binary_energy_budget")


def make_environment_figure(eff, king):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.arange(2)
    labels = [f"EFF\n$r_h={eff['r_h']:.2f}$ pc", f"King $W_0=7$\n$r_h={king['r_h']:.2f}$ pc"]
    eint = [abs(eff["E_int"]) * ERG, abs(king["E_int"]) * ERG]
    wcom = [abs(eff["W_com"]) * ERG, abs(king["W_com"]) * ERG]
    ax = axes[0]
    ax.bar(x - 0.18, eint, 0.36, color=OI["green"], label=r"$|E_{\rm int}|$")
    ax.bar(x + 0.18, wcom, 0.36, color=OI["purple"], label=r"$|W_{\rm com}|$")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"energy [erg]")
    ax.set_ylim(5e45, 3e50)
    ax.legend(frameon=False, loc="upper center")
    panel_label(ax, "(a)", loc="upper right")
    ax = axes[1]
    ratio = [eint[0] / wcom[0], eint[1] / wcom[1]]
    ax.bar(x, ratio, 0.5, color=[OI["blue"], OI["vermilion"]])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"$|E_{\rm int}|/|W_{\rm com}|$ at $N_{\rm sys}=2000$")
    panel_label(ax, "(b)", loc="upper right")
    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_binary_energy_budget_environment")


# --------------------------------------------------------------------------- #
def main():
    t_start = time.perf_counter()
    print("=" * 78)
    print("BINARY ENERGY BUDGET (B9): cluster virial balance and binary binding")
    print("=" * 78)
    print(f"  EFF a={EFF_A} pc, gamma={EFF_GAMMA}, r_t={EFF_RT} pc; N_sys={N_SYSTEMS}; "
          f"Maschberger alpha=2.3 [{PRIMARY_IMF.m_min}, {PRIMARY_IMF.m_max}] Msun")
    hardness = hardness_sweep()
    fbs = fb_sweep()
    eff, king = environment_point()
    sweeps = hardness + fbs
    every = sweeps + [eff, king]

    hdr = (f"  {'cluster':>14s} {'n_bin':>5s} {'Q_com-1/2':>10s} {'Q_res':>7s} "
           f"{'Q_res|phase 68%':>16s} {'N_eff':>6s} {'|E_int| erg':>11s} "
           f"{'|W_com| erg':>11s} {'ratio':>7s} {'tidal':>8s}")
    print("\n" + hdr)
    names = ([f"logP={c:.1f}" for c in LOGP_CENTERS] + [f"f_b={f:.1f}" for f in FB_VALUES]
             + ["EFF (Moe)", "King (Moe)"])
    for nm, p in zip(names, every):
        lo, hi = p["Q_band"][1], p["Q_band"][3]
        print(f"  {nm:>14s} {p['n_bin']:>5d} {p['Q_com'] - 0.5:>10.1e} {p['Q_res']:>7.4f} "
              f"{lo:>7.3f}-{hi:<8.3f} {p['N_eff']:>6.1f} {abs(p['E_int']) * ERG:>11.3e} "
              f"{abs(p['W_com']) * ERG:>11.3e} {abs(p['E_int'] / p['W_com']):>7.1f} "
              f"{p['tidal']:>8.1e}")
    print("  soft binaries, |E_b| < kT with (3/2) kT = T_com / N_sys: "
          + ", ".join(f"{100 * p['soft_frac']:.1f}%" for p in every)
          + f"; sigma_1D {min(p['sigma_1d_kms'] for p in every):.2f}-"
          f"{max(p['sigma_1d_kms'] for p in every):.2f} km/s")
    print("  binaries whose stars touch at pericentre, a(1-e) < R_1 + R_2: "
          + ", ".join(f"{100 * np.mean(p['b']['contact']):.1f}%" for p in every))
    print(f"  M_tot = {eff['M_tot']:.0f} Msun (EFF, Moe); r_h EFF {eff['r_h']:.2f} pc, "
          f"King {king['r_h']:.2f} pc; build times {min(BUILD_SECONDS):.1f}-"
          f"{max(BUILD_SECONDS):.1f} s")

    checks = []
    # --- exact identities ---
    worst = max(abs(p["Q_com"] - 0.5) / p["Q_com_tol"] for p in every)
    checks.append(("Q_com = 1/2 (12 clusters), in units of its rounding bound", worst, worst <= 1.0))
    worst = max(p["T_split"] / p["T_split_tol"] for p in every)
    checks.append(("T = T_com + T_int, in units of its rounding bound", worst, worst <= 1.0))
    same_m = np.array_equal(eff["b"]["m1"], king["b"]["m1"]) and np.array_equal(
        eff["b"]["m2"], king["b"]["m2"])
    dE = abs(eff["E_int"] - king["E_int"])
    bound = float(np.sum(eff["b"]["E_round"]) + np.sum(king["b"]["E_round"]))
    checks.append(("same key: E_int(EFF) = E_int(King), units of rounding bound",
                   dE / bound, same_m and dE <= bound))
    dbud = max(abs(p["E_int_budget"] - p["E_int"]) / float(np.sum(p["b"]["E_round"])) for p in every)
    checks.append(("budget E_internal = sum of per-binary energies (rounding units)", dbud, dbud <= 1.0))
    worst = max(float(np.max(p["b"]["E"])) for p in every)
    checks.append(("every binary bound: max E_b [Msun pc^2 Myr^-2]", worst, worst < 0.0))
    worst = max(abs(p["tidal_by_subtraction"] - p["tidal"]) / p["tidal_subtraction_bound"]
                for p in every)
    checks.append(("E - E_com - E_int = direct tidal energy (rounding units)", worst, worst <= 1.0))

    # --- statistical tests ---
    u = np.concatenate([(p["b"]["logP"] - p["band"][0]) / (p["band"][1] - p["band"][0])
                        for p in sweeps])
    pP = float(stats.kstest(u, "uniform").pvalue)
    e_all = np.concatenate([p["b"]["e"] for p in sweeps])
    cap = np.concatenate([np.asarray(ECC_DIST.e_max(jnp.asarray(10.0 ** p["b"]["logP"]),
                                                    jnp.asarray(p["b"]["m1"]),
                                                    jnp.asarray(p["b"]["m2"])))
                          for p in sweeps])
    detached = cap > 0.0  # a pair that overfills a lobe even when circular is drawn circular
    e2 = (e_all[detached] / cap[detached]) ** 2
    pe = float(stats.kstest(e2, "uniform").pvalue)
    print(f"  Roche ceilings e_max = {cap.min():.3f}-{cap.max():.4f}; "
          f"{int((~detached).sum())} pairs in contact when circular "
          f"(all circular to 1e-9: {bool(np.all(e_all[~detached] < 1e-9))})")
    q = np.concatenate([p["b"]["q"] for p in sweeps])
    pq = float(stats.kstest(q, "uniform", args=(Q_MIN, 1.0 - Q_MIN)).pvalue)
    z = [(p["n_bin"] - N_SYSTEMS * p["f_b"]) / np.sqrt(N_SYSTEMS * p["f_b"] * (1 - p["f_b"]))
         for p in sweeps if p["f_b"] < 1.0]
    chi2_fb = float(np.sum(np.square(z)))
    pfb = float(stats.chi2.sf(chi2_fb, len(z)))
    full = all(p["n_bin"] == N_SYSTEMS for p in sweeps if p["f_b"] == 1.0)
    pits = np.array([p["Q_pit"] for p in sweeps + [eff]])
    pQ = float(stats.kstest(pits, "uniform").pvalue)
    print(f"\n  pooled: {u.size} binaries; log P outside band by at most "
          f"{max(-u.min(), u.max() - 1, 0.0):.1e} of the band width")
    print(f"  Q_res placements in their phase distributions: "
          f"{', '.join(f'{x:.2f}' for x in pits)}")
    tests = [
        ("log P uniform in its band (KS)", pP),
        ("(e/e_max)^2 uniform below each pair's Roche ceiling (KS)", pe),
        (f"q uniform on [{Q_MIN}, 1] (KS)", pq),
        (f"n_bin binomial (chi2_{len(z)} = {chi2_fb:.1f}); f_b=1 full: {full}", pfb if full else 0.0),
        ("Q_res explained by orbital phases (KS of 11)", pQ),
    ]

    print("\n" + "-" * 78)
    all_ok = True
    for name, val, ok in checks:
        all_ok &= bool(ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:62s} {val:.2e}")
    for name, pv in tests:
        ok = pv > P_MIN
        all_ok &= ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:62s} p = {pv:.3f}")
    print("-" * 78)

    make_sweep_figure(hardness, fbs, eff)
    make_environment_figure(eff, king)
    import shutil
    for nm in ("demo_binary_energy_budget", "demo_binary_energy_budget_environment"):
        shutil.copyfile(f"{OUTPUT_DIR}/{nm}.png", f"{DOCS_FIG}/{nm}.png")
    print(f"  wall {time.perf_counter() - t_start:.0f} s")
    print("  BINARY ENERGY BUDGET DEMO: ALL PASS" if all_ok else "  BINARY ENERGY BUDGET DEMO: FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
