#!/usr/bin/env python
"""Validation + figure for Engine B: prescribed-density shared-Psi Eddington equilibria.

Engine B (`MultiComponentCluster.from_density_profiles`) builds Plummer/EFF/King
density components into ONE shared self-consistent potential (one error-controlled
Poisson solve with dense output), Eddington-inverts each component's DF in that
shared Psi (optionally Osipkov-Merritt per component) into a certified smooth
representation, and samples a true equilibrium with NO external virial rescale. This script re-runs the Task 5/6 physics anchors as
a standalone PASS/FAIL gate + one 5-panel figure:

  (a) King A-vs-B: the SAME physical model by two INDEPENDENT engines (A:
      lowered-isothermal DF + coupled ODE; B: prescribed King density +
      shared Poisson solve + Eddington inversion) -- sampled sigma_1d(r) and
      radial CDF must agree. THE cross-engine trust anchor.
  (b) Plummer analytic DF: the inverted DF against the exact DF of the truncated
      Plummer model (closed form, including the edge term), r_t = 100 a.
  (c) Plummer halo + EFF core headline: theory Q_j = 0.5 (exact-quadrature
      oracle), sampled global Q = 0.5 unscaled, and the sampled per-component
      Q_j against the hybrid predict-the-offset quadrature expectation (the
      hard-truncated halo plateaus BELOW 0.5 -- verified physics, not bias).
  (d) Osipkov-Merritt: sampled beta_halo(r) tracks r^2/(r^2 + r_a^2).
  (e) Differentiability: AD == FD through the full build (3 parameters).

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/validate_multicomponent_eddington.py
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import EFFProfile, KingProfile, PlummerProfile, compute_potential_energy
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.dynamics.virial import _accelerations
from progenax.kinematics.eddington_df import DF_RTOL, EddingtonDF, component_edge
from progenax.profiles.shared_poisson import SharedPoissonSolution

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2 -> lengths pc, velocities pc/Myr


# ---------------------------------------------------------------------------
# helpers (mirrors of tests/validation/test_engine_b_physics.py)
# ---------------------------------------------------------------------------


def _headline_model(**kw):
    """Plummer halo + EFF(gamma=5) core (a=0.8 is a REALIZABILITY constraint)."""
    cfg = dict(
        profiles=[PlummerProfile(r_h=2.0), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
        mass_fractions=jnp.array([0.6, 0.4]),
        m_j=jnp.array([0.5, 1.0]),
    )
    cfg.update(kw)
    return MultiComponentCluster.from_density_profiles(**cfg)


def _com_arrays(ic):
    p = np.asarray(ic.positions - jnp.average(ic.positions, axis=0, weights=ic.masses))
    v = np.asarray(
        ic.velocities - jnp.average(ic.velocities, axis=0, weights=ic.masses)
    )
    return p, v, np.asarray(ic.masses)


def _sampled_component_Q(model, seed, n_stars):
    """Sampled per-component Q_j = T_j/|W_j| (Clausius in the total field).

    Accelerations come from the library's memory-bounded blocked kernel
    (progenax.dynamics.virial._accelerations, O(block*N)); the local numpy
    mirror existed only because the dense kernel used to OOM.
    """
    ic = model.sample_cluster(jax.random.PRNGKey(seed), n_stars=n_stars, G=G)
    p, v, mass = _com_arrays(ic)
    cid = np.asarray(ic.component_id)
    a = np.asarray(_accelerations(jnp.asarray(p), jnp.asarray(mass), G))
    T_i = 0.5 * mass * np.sum(v**2, axis=1)
    W_i = mass * np.sum(p * a, axis=1)
    return np.array(
        [
            T_i[cid == j].sum() / abs(W_i[cid == j].sum())
            for j in range(int(cid.max()) + 1)
        ]
    )


def _predicted_component_Q(model):
    """Exact-quadrature HYBRID expectation of the sampled estimator: rho_presc
    weights x DF speed moments x prescribed-total Clausius field (the
    continuum limit of what Engine B's hybrid sampler realizes). The speed
    moments are the DF's exact moments of the drawn distribution, integrated
    over each component's extent by adaptive Gauss-Kronrod to 1e-10."""
    from jaxstro import quad

    st = model.engine_b
    pot = st.potential
    out = []
    for j in range(st.n_comp):
        finite = jnp.isfinite(st.r_a_j[j])
        ra_safe = jnp.where(finite, st.r_a_j[j], 1.0)

        def integrand(r, df_j, j=j, finite=finite, ra_safe=ra_safe):
            Psi, M = pot.potential_and_mass(r)
            v2 = df_j.speed_second_moment(Psi) * (
                1.0 / 3.0
                + (2.0 / 3.0) * jnp.where(finite, 1.0 / (1.0 + (r / ra_safe) ** 2), 1.0)
            )
            rho_p = pot.component_density(r)[..., j]
            shell = 4.0 * jnp.pi * r**2
            return jnp.stack([0.5 * rho_p * v2 * shell, -rho_p * M / r * shell], -1)

        res = quad.integrate(
            integrand,
            quad.Interval(jnp.zeros(()), component_edge(pot, j)),
            args=st.component_df(j),
            method=quad.GaussKronrod(21),
            epsabs=0.0,
            epsrel=1e-10,
            max_evaluations=21 * 3 * 256,
            max_regions=256,
        )
        if res.status != quad.QuadStatus.CONVERGED:
            raise RuntimeError(f"hybrid Q quadrature unconverged for component {j}")
        T, W = np.asarray(res.value)
        out.append(float(T / abs(W)))
    return np.array(out)


def _plummer_exact_F(E, rt):
    """sqrt(E) f(E) of the unit-mass Plummer (scale radius 1) truncated at r_t:
    rho = (Psi/A + c)^5/M_t, c = (1 + r_t^2)^{-1/2}, A = (4 pi/3)/M_t, so the
    Eddington integral is a finite beta-function sum (edge term included)."""
    from scipy.special import beta, binom

    E = np.asarray(E, dtype=float)
    Mt = 4.0 * np.pi / 3.0 * rt**3 / (1.0 + rt**2) ** 1.5
    c = 1.0 / np.sqrt(1.0 + rt**2)
    A = (4.0 * np.pi / 3.0) / Mt
    integral = sum(
        binom(3, j) * c ** (3 - j) * A**-j * E ** (j + 0.5) * beta(j + 1, 0.5)
        for j in range(4)
    )
    second = 20.0 / (A**2 * Mt) * integral
    edge = 5.0 * c**4 / (A * Mt)
    return (np.sqrt(E) * second + edge) / (np.sqrt(8.0) * np.pi**2), A, Mt


# ---------------------------------------------------------------------------
# sections (each prints its block and returns (rows, plot payload))
# ---------------------------------------------------------------------------


def section_king(ax):
    """(a) King A-vs-B: sampled sigma_1d(r) + radial KS."""
    print("\n[a] King A-vs-B (W0=5, r_c=1 pc): two independent engines")
    king = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
    mB = MultiComponentCluster.from_density_profiles(
        [king], jnp.array([1.0]), m_j=jnp.array([1.0])
    )
    mA = MultiComponentCluster.from_components(
        alpha_j=jnp.array([1.0]),
        w_j=jnp.array([1.0]),
        m_j=jnp.array([1.0]),
        W0=5.0,
        g=1.0,
        r_c=1.0,
    )

    N = 20000
    key = jax.random.PRNGKey(0)
    icA = mA.sample_cluster(key, n_stars=N, G=G)
    icB = mB.sample_cluster(key, n_stars=N, G=G)
    _, vA, _ = _com_arrays(icA)
    _, vB, _ = _com_arrays(icB)
    rA = np.asarray(jnp.linalg.norm(icA.positions, axis=1))
    rB = np.asarray(jnp.linalg.norm(icB.positions, axis=1))
    v2A, v2B = np.sum(vA**2, axis=1), np.sum(vB**2, axis=1)

    grid = np.sort(np.concatenate([rA, rB]))
    ks = float(
        np.max(
            np.abs(
                np.searchsorted(np.sort(rA), grid, side="right") / N
                - np.searchsorted(np.sort(rB), grid, side="right") / N
            )
        )
    )

    edges = np.quantile(rA, np.linspace(0.05, 0.90, 7))
    centers, sigA, sigB = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sA = (rA >= lo) & (rA < hi)
        sB = (rB >= lo) & (rB < hi)
        centers.append(0.5 * (lo + hi))
        sigA.append(np.sqrt(v2A[sA].mean() / 3.0))
        sigB.append(np.sqrt(v2B[sB].mean() / 3.0))
    centers, sigA, sigB = map(np.array, (centers, sigA, sigB))
    max_dev = float(np.max(np.abs(sigB / sigA - 1.0)))
    del icA, icB, vA, vB, rA, rB, v2A, v2B, grid  # free the 2x20k samples
    print(f"    radial KS distance          = {ks:.4f}  (gate < 0.02)")
    print(f"    max |sigma_B/sigma_A - 1|   = {max_dev:.4f}  (gate < 0.02)")

    ax.plot(
        centers,
        sigA,
        color=OI["blue"],
        lw=1.7,
        marker="o",
        ms=4,
        label="Engine A (ODE + lowered DF)",
    )
    ax.plot(
        centers,
        sigB,
        color=OI["vermilion"],
        lw=1.7,
        marker="s",
        ms=4,
        mfc="white",
        ls="--",
        label="Engine B (Eddington)",
    )
    ax.set_xlabel(r"$r$ [pc]")
    ax.set_ylabel(r"$\sigma_{1d}$ [pc Myr$^{-1}$]")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(r"King W$_0$=5: A vs B $\sigma(r)$ overlay", fontsize=9)
    return [
        ("King A-vs-B radial KS", f"{ks:.4f}", "< 0.02", ks < 0.02),
        ("King A-vs-B max sigma dev", f"{max_dev:.4f}", "< 0.02", max_dev < 0.02),
    ]


def section_plummer(ax):
    """(b) Plummer analytic DF: truncated closed form and the untruncated E^{7/2} law."""
    print("\n[b] Plummer analytic DF (EddingtonDF, G = 1, unit mass)")
    rt = 100.0
    a_pl = 1.0 / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # r_h giving scale radius 1
    pot = SharedPoissonSolution([PlummerProfile(r_h=a_pl)], [1.0], rt)
    df = EddingtonDF(pot, 0)
    Psi0 = float(pot.Psi0)
    E_n = np.linspace(0.0, Psi0, 401)
    F_inv = np.asarray(df.F(jnp.asarray(E_n)))
    F_exact, A, Mt = _plummer_exact_F(E_n, rt)
    err_cf = np.abs(F_inv / F_exact - 1.0)
    max_cf = float(np.max(err_cf))
    print(
        f"    max rel err vs truncated closed form (all E)   = {max_cf:.2e}"
        f"  (gate < {DF_RTOL:.0e})"
    )

    pos = E_n > 0
    f_inv = F_inv[pos] / np.sqrt(E_n[pos])
    f_ex = F_exact[pos] / np.sqrt(E_n[pos])
    k = 1.0 / (A**5 * Mt)  # rho = k Psi^5 without the truncation shift
    ax.loglog(E_n[pos], f_inv, color=OI["blue"], lw=1.7, label=r"$f(E)$ (inverted)")
    ax.loglog(
        E_n[pos], f_ex, color=OI["green"], lw=1.2, ls=":", label="exact (truncated)"
    )
    ax.loglog(
        E_n[pos],
        k * 32.0 * np.sqrt(2.0) / (7.0 * np.pi**2) * E_n[pos] ** 3.5,
        color=OI["orange"],
        lw=1.0,
        ls="--",
        label=r"untruncated $\propto E^{7/2}$",
    )
    ax.set_xlabel(r"$E$ (model units, $G=1$)")
    ax.set_ylabel(r"$f(E)$ (model units)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title(r"Plummer DF, $r_t = 100a$", fontsize=9)
    ins = ax.inset_axes([0.56, 0.12, 0.40, 0.32])
    nz = err_cf > 0.0  # an exact match cannot sit on a log axis
    ins.semilogy(E_n[nz] / Psi0, err_cf[nz], color=OI["green"], lw=1.0)
    ins.set_xlabel(r"$E/\Psi_0$", fontsize=6)
    ins.set_ylabel(r"|rel err|", fontsize=6)
    ins.tick_params(labelsize=5)
    return [
        (
            "Plummer f vs trunc closed form",
            f"{max_cf:.2e}",
            f"< {DF_RTOL:.0e}",
            max_cf < DF_RTOL,
        ),
    ]


def section_headline(ax_rho, ax_q):
    """(c) halo+core headline: theory Q_j, global Q, predict-the-offset Q_j."""
    print("\n[c] Headline mix: Plummer halo (r_h=2 pc) + EFF gamma=5 core (a=0.8 pc)")
    m = _headline_model()

    Qj = np.asarray(m.component_virial_ratios())
    dev_th = float(np.max(np.abs(Qj - 0.5)))
    print(
        f"    theory Q_j (DF-weighted oracle)  = [{Qj[0]:.5f}, {Qj[1]:.5f}]"
        f"  (gate 0.5 +- 1e-8)"
    )

    ic = m.sample_cluster(jax.random.PRNGKey(0), n_stars=30000, G=G)
    p, v, mass = _com_arrays(ic)
    T = 0.5 * float(np.sum(mass * np.sum(v**2, axis=1)))
    # Library blocked kernel (O(block*N) memory) -- the numpy mirror is gone.
    V = float(compute_potential_energy(jnp.asarray(p), jnp.asarray(mass), G=G))
    Q_glob = T / abs(V)
    print(f"    sampled global Q (N=30k, unscaled) = {Q_glob:.4f}  (gate 0.5 +- 0.02)")
    del ic, p, v, mass  # free the 30k sample before the per-seed Q_j passes

    Q_pred = _predicted_component_Q(m)
    seeds = tuple(range(1, 19))  # 18 seeds: the per-seed scatter is ~0.006-0.008
    Q_seeds = np.stack([_sampled_component_Q(m, sd, 16000) for sd in seeds])
    Q_meas = Q_seeds.mean(axis=0)
    Q_sem = Q_seeds.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    dev_pred = float(np.max(np.abs(Q_meas - Q_pred) / Q_sem))
    print(
        f"    predicted hybrid Q_j  = [{Q_pred[0]:.4f}, {Q_pred[1]:.4f}]"
        f"  (halo plateaus BELOW 0.5: truncation-edge physics)"
    )
    print(
        f"    sampled Q_j ({len(seeds)} seeds x 16k) = "
        f"[{Q_meas[0]:.4f} +- {Q_sem[0]:.4f}, {Q_meas[1]:.4f} +- {Q_sem[1]:.4f}]"
        f"  (gate |sampled - predicted| < 4 sem)"
    )

    # Panel 3: rho_DF,j vs rho_presc,j (truncation-consistent form, both comps).
    st = m.engine_b
    pot = st.potential
    for j, (col, lab) in enumerate([(OI["blue"], "halo"), (OI["vermilion"], "core")]):
        edge = float(component_edge(pot, j))
        r = np.geomspace(0.02, 0.999 * edge, 300)
        m0, _ = st.component_df(j).speed_moments(pot.potential(jnp.asarray(r)))
        rho_df = 4.0 * np.pi * np.asarray(m0)
        rho_presc = np.asarray(pot.component_density(jnp.asarray(r))[:, j])
        # the DF represents rho(Psi) - rho(Psi_e), Psi_e at the component's edge
        target = rho_presc - float(pot.component_density(jnp.asarray(edge))[j])
        ax_rho.loglog(
            r,
            target,
            color=col,
            lw=1.7,
            label=rf"{lab} $\rho_{{\rm presc}} - \rho({{\rm edge}})$",
        )
        ax_rho.loglog(
            r[::20],
            rho_df[::20],
            color=col,
            ls="none",
            marker="o",
            ms=3,
            mfc="white",
            label=rf"{lab} $\rho_{{\rm DF}}$",
        )
    ax_rho.set_xlabel(r"$r$ [pc]")
    ax_rho.set_ylabel(r"$\hat\rho_j$ (model units, $M_{\rm tot}=1$)")
    ax_rho.legend(frameon=False, fontsize=6.5)
    ax_rho.set_title(
        r"DF integrates back to $\rho_{\rm presc}$ (trunc.-consistent)", fontsize=9
    )

    # Panel 5: Q_j summary (theory, predicted-hybrid, sampled +- sem).
    x = np.arange(2)
    ax_q.axhline(0.5, color="0.6", ls="--", lw=1.0, label=r"virial $Q=0.5$")
    ax_q.plot(
        x - 0.18,
        Qj,
        ls="none",
        marker="^",
        ms=7,
        color=OI["green"],
        label="theory (DF oracle)",
    )
    ax_q.plot(
        x,
        Q_pred,
        ls="none",
        marker="D",
        ms=6,
        mfc="white",
        color=OI["orange"],
        label="predicted hybrid",
    )
    ax_q.errorbar(
        x + 0.18,
        Q_meas,
        yerr=Q_sem,
        ls="none",
        marker="o",
        ms=6,
        color=OI["blue"],
        capsize=3,
        label=rf"sampled ({len(seeds)} seeds $\times$ 16k)",
    )
    ax_q.set_xticks(x)
    ax_q.set_xticklabels(["halo (Plummer)", "core (EFF)"])
    ax_q.set_xlim(-0.6, 1.6)
    ax_q.set_ylim(min(0.48, float(np.min(Q_meas - Q_sem)) - 0.001), 0.515)
    ax_q.set_ylabel(r"$Q_j = T_j/|W_j|$")
    ax_q.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax_q.set_title("per-component virial: predict-the-offset", fontsize=9)
    return [
        ("Headline theory max|Q_j - 0.5|", f"{dev_th:.1e}", "< 1e-8", dev_th < 1e-8),
        (
            "Headline global Q (N=30k)",
            f"{Q_glob:.4f}",
            "0.5 +- 0.02",
            abs(Q_glob - 0.5) < 0.02,
        ),
        ("Headline max|Q_j - Q_pred|/sem", f"{dev_pred:.2f}", "< 4", dev_pred < 4.0),
    ]


def section_om(ax):
    """(d) OM anisotropy: sampled beta_halo(r) vs r^2/(r^2 + r_a^2)."""
    print("\n[d] Osipkov-Merritt: r_a = 3 pc on the halo (core isotropic)")
    r_a = 3.0
    m = _headline_model(r_a_j=jnp.array([r_a, jnp.inf]))
    n_seeds = 4
    r_l, vr2_l, vt2_l, cid_l = [], [], [], []
    for sd in range(n_seeds):
        ic = m.sample_cluster(jax.random.PRNGKey(sd), n_stars=20000, G=G)
        pos, vel = np.asarray(ic.positions), np.asarray(ic.velocities)
        r = np.linalg.norm(pos, axis=1)
        v_r = np.sum(pos * vel, axis=1) / r  # r > 0 with probability one
        r_l.append(r)
        vr2_l.append(v_r**2)
        vt2_l.append(np.sum(vel**2, axis=1) - v_r**2)
        cid_l.append(np.asarray(ic.component_id))
    r = np.concatenate(r_l)
    vr2, vt2, cid = np.concatenate(vr2_l), np.concatenate(vt2_l), np.concatenate(cid_l)
    del r_l, vr2_l, vt2_l, cid_l

    halo = cid == 0
    edges = np.quantile(r[halo], np.linspace(0.05, 0.95, 9))
    centers, beta_s, beta_om = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = halo & (r >= lo) & (r < hi)
        centers.append(float(np.mean(r[s])))
        beta_s.append(1.0 - vt2[s].mean() / (2.0 * vr2[s].mean()))
        beta_om.append(float(np.mean(r[s] ** 2 / (r[s] ** 2 + r_a**2))))
    centers, beta_s, beta_om = map(np.array, (centers, beta_s, beta_om))
    max_dev = float(np.max(np.abs(beta_s - beta_om)))
    del r, vr2, vt2, cid, halo  # free the pooled 4x20k kinematics arrays
    print(f"    pooled {n_seeds} seeds x 20k stars; 8 interior halo bins")
    print(f"    max |beta_sampled - beta_OM|  = {max_dev:.4f}  (gate < 0.05)")

    rr = np.linspace(0.05, float(m.r_t), 200)
    ax.plot(
        rr,
        rr**2 / (rr**2 + r_a**2),
        color=OI["orange"],
        lw=1.7,
        label=r"OM: $r^2/(r^2 + r_a^2)$",
    )
    ax.plot(
        centers,
        beta_s,
        ls="none",
        marker="o",
        ms=5,
        mfc="white",
        color=OI["blue"],
        label=rf"sampled halo ({n_seeds} seeds)",
    )
    ax.axhline(0.0, color="0.6", ls="--", lw=1.0)
    ax.set_xlabel(r"$r$ [pc]")
    ax.set_ylabel(r"$\beta(r) = 1 - \sigma_t^2 / 2\sigma_r^2$")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title(rf"OM anisotropy realized ($r_a = {r_a:.0f}$ pc)", fontsize=9)
    return [("OM max |beta - OM curve|", f"{max_dev:.4f}", "< 0.05", max_dev < 0.05)]


def section_gradients():
    """(e) AD-vs-FD through the full Engine B build (3 Task-6 configs)."""
    print("\n[e] Gradients: AD vs central FD through the full build")
    from progenax.cluster.eddington_engine import build_engine_b_state

    king = KingProfile.from_W0_rc(W0=5.0, r_c=1.0)
    radii = jnp.array([0.3, 1.0, 3.0])

    def scalar(state):
        pot = state.potential
        return jnp.mean(pot.potential(radii)) + state.component_df(0).F(0.5 * pot.Psi0)

    def loss_rh(x):
        state = build_engine_b_state(
            [PlummerProfile(r_h=x), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
            jnp.array([0.6, 0.4]),
            jnp.array([jnp.inf, jnp.inf]),
            None,
            0.995,
        )
        return scalar(state)

    def loss_t(t):
        state = build_engine_b_state(
            [king, PlummerProfile(r_h=2.0)],
            jnp.stack([t, 1.0 - t]),
            jnp.array([3.0, jnp.inf]),
            None,
            0.995,
        )
        return scalar(state)

    def loss_ra(ra):
        state = build_engine_b_state(
            [king, PlummerProfile(r_h=2.0)],
            jnp.array([0.5, 0.5]),
            jnp.stack([ra, jnp.inf]),
            None,
            0.995,
        )
        return scalar(state)

    rows = []
    for name, loss, x0 in (
        ("halo r_h", loss_rh, 2.0),
        ("mass fraction t", loss_t, 0.5),
        ("r_a_j[0]", loss_ra, 3.0),
    ):
        ad = float(jax.grad(loss)(jnp.asarray(x0)))
        h = 1e-4 * abs(x0)
        fd = (float(loss(jnp.asarray(x0 + h))) - float(loss(jnp.asarray(x0 - h)))) / (
            2.0 * h
        )
        rel = abs(ad - fd) / abs(fd)
        print(f"    {name:<16s} AD = {ad:+.8e}  FD = {fd:+.8e}  rel = {rel:.2e}")
        rows.append((f"grad {name} AD-vs-FD", f"{rel:.2e}", "< 1e-5", rel < 1e-5))
    return rows


def main():
    print("=" * 78)
    print("ENGINE B VALIDATION: prescribed-density shared-Psi Eddington equilibria")
    print("(units: STELLAR -- lengths pc, masses Msun, velocities pc/Myr)")
    print("=" * 78)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6))
    (axA, axB, axC), (axD, axE, axF) = axes
    axF.set_axis_off()

    rows = []
    rows += section_king(axA)
    rows += section_plummer(axB)
    rows += section_headline(axC, axE)
    rows += section_om(axD)
    rows += section_gradients()

    for ax, tag in (
        (axA, "(a)"),
        (axB, "(b)"),
        (axC, "(c)"),
        (axD, "(d)"),
        (axE, "(e)"),
    ):
        loc = "upper right" if ax in (axB, axD, axE) else "upper left"
        panel_label(ax, tag, loc=loc)

    fig.tight_layout(pad=0.7)
    save_fig(fig, OUTPUT_DIR, "engine_b_eddington")

    print("\n" + "-" * 78)
    print(f"  {'CHECK':<36s} {'measured':>12s} {'gate':>12s}   status")
    print("-" * 78)
    all_ok = True
    for name, measured, gate, ok in rows:
        all_ok &= ok
        print(f"  {name:<36s} {measured:>12s} {gate:>12s}   {'PASS' if ok else 'FAIL'}")
    print("-" * 78)
    print(f"  saved {OUTPUT_DIR}/engine_b_eddington.{{png,pdf}}")
    print("=" * 78)
    print(
        "  ENGINE B VALIDATION: ALL PASS" if all_ok else "  ENGINE B VALIDATION: FAILED"
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
