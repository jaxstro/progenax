#!/usr/bin/env python
r"""B6 -- Fitting Osipkov-Merritt anisotropy to a Michie cluster.

Anisotropy comes in different forms. The Osipkov-Merritt (OM) model makes the DF a
function of Q = E - L^2 / (2 r_a^2) only, so beta(r) = r^2 / (r^2 + r_a^2) for any
density. The Michie (1963) anisotropic King DF, f ~ exp(-L^2 / (2 r_a^2 s^2))
[exp(E/s^2) - 1], is not of that form: its beta(r) rises from the centre, peaks
and falls back to 0 at the tidal radius. The two r_a are different parameters:
the Michie r_a = 6 pc of the truth gives beta = 1/2 at r = 9.99 pc, while the OM
r_a is by definition the radius where beta = 1/2. This demo asks what an observer
who fits the OM form to a Michie cluster infers about the anisotropy profile: the
radius r_1/2 where orbits turn from isotropic to radial (beta = 1/2), the profile
beta(r) where the stars are, and when the data reveal that the OM form is wrong.

Truth: Michie DF, W0 = 7, r_c = 1 pc, r_a = 6 pc, M = 1e5 Msun.
Data (design of the methods paper, chosen 2026-12-15): N_mem = 1e4 member
positions in 11 on-sky annuli out to the true r_t; line-of-sight velocities for
N_rv = 500 of them and proper-motion pairs (v_R, v_T) for N_pm = 2000 others,
each component with a Gaussian error of 1 km/s; distance known. In each annulus
the observer forms the mean of v_los^2 (RV stars) and of (v_R^2, v_T^2) (PM
stars); their expectations are the model's bin moments plus e^2, and their
sampling covariances follow from the exact fourth moments.

Likelihood (-2 ln L up to a constant):
    -2 sum_b n_b ln p_b(theta) + sum_b (qbar_b - mu_b(theta))^T W_b (qbar_b - mu_b(theta)),
multinomial member counts plus Gaussian bin means, W_b the number of stars of each
channel in the bin times the per-star inverse covariance of the true model.

Fits:
  * headline:    OM on a King density, theta = (W0, ln r_c, ln r_a, ln M);
  * attribution: OM on the true Michie density, theta = (ln r_a, ln M), which
    isolates the anisotropy form.
The pseudo-true parameters minimise the expected excess of -2 ln L over the true
model, the non-centrality lambda(theta) (the fit to the noise-free expected data).
All fits are Fisher scoring inside one jitted while_loop, stopped when every
step component is below 1e-6 of its standard error.

Errors of a wrong model: the sampling covariance of the fitted parameters is the
sandwich H^-1 K H^-1 (H the expected Hessian of -2 ln L at the pseudo-true point,
K the variance of its gradient under the truth), which equals F^-1 only for a
correct model. H needs second derivatives of the model: they are exact, forward
over forward mode through the King and Jeans solves (diffrax.ForwardMode adjoint).
The fit itself uses the reverse-mode Jacobian.

The proper-motion scan refits the pseudo-true point of the attribution fit for
N_pm from 200 to 1e5 (500 RVs throughout). A 3 sigma misfit is the N_pm at which
the median goodness-of-fit chi^2 (non-central, lambda) exceeds the 3 sigma point
of the central chi^2.

One mock catalogue is drawn from the Michie DF and fitted with both models.

Prediction (written before the rebuilt run, from the previous run's pseudo-true
points, which this design does not change): OM r_a = 11.03 pc on the Michie density
and 10.27 pc on the King density against r_1/2 = 9.99 pc, i.e. +0.83 and +0.26
sandwich sigma; beta(r) within about 1 sigma of the truth at the radii holding 10
to 90 per cent of the mass, and far from it beyond the Michie peak near 55 pc,
where few stars are.

Gates (exit 0 = all pass):
  * every fit converges (step < 1e-6 sigma within 100 iterations);
  * the true model describes the mock: chi^2_43 of counts and bin means, p > 0.01.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_anisotropy.py
"""

import os
import shutil
import sys
import time

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import optimize, stats

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import KingProfile
from progenax.kinematics.binned_moments import (
    binned_sky_moments,
    jeans_moment_source,
    michie_moment_source,
)
from progenax.kinematics.michie_df import MichieVelocityDF
from progenax.profiles.michie import MichieProfile, michie_velocity_moments

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/demo_anisotropy.png"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2
KMS = STELLAR.velocity_scale_km_s  # km/s per pc/Myr

W0_TRUE, R_C_TRUE, R_A_TRUE, M_TRUE = 7.0, 1.0, 6.0, 1.0e5
N_MEM, N_RV, N_PM, EPS_KMS = 1.0e4, 500.0, 2000.0, 1.0
SEED = 0
STEP_TOL, MAX_ITER = 1e-6, 100
P_MIN = 0.01
P_3SIGMA = 2.0 * stats.norm.sf(3.0)
N_PM_GRID = np.geomspace(200.0, 1.0e5, 28)


def bin_edges(r_t):
    """The annuli of the paper's design (pc): finer in the core, out to r_t."""
    return np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5, 9.0, 13.0, r_t])


# --------------------------------------------------------------------------- #
# Truth: exact bin moments and per-star covariances of the Michie DF
# --------------------------------------------------------------------------- #
def truth(prof, edges):
    t = binned_sky_moments(michie_moment_source(prof, M_TRUE, G, N=1.0), jnp.asarray(edges))
    e2 = (EPS_KMS / KMS) ** 2
    p = np.asarray(t.number) / float(np.sum(t.number))
    s2, f = np.asarray(t.second), np.asarray(t.fourth)
    mu = s2 + e2
    v4 = f[:, :3] + 6.0 * s2 * e2 + 3.0 * e2**2  # <(v + e)^4>, Gaussian e
    C = np.zeros((p.size, 3, 3))  # per-star covariance of (v_los^2, v_R^2, v_T^2)
    C[:, 0, 0] = v4[:, 0] - mu[:, 0] ** 2
    C[:, 1, 1] = v4[:, 1] - mu[:, 1] ** 2
    C[:, 2, 2] = v4[:, 2] - mu[:, 2] ** 2
    cross = f[:, 5] + e2 * (s2[:, 1] + s2[:, 2]) + e2**2  # <(v_R+e)^2 (v_T+e')^2>
    C[:, 1, 2] = C[:, 2, 1] = cross - mu[:, 1] * mu[:, 2]
    W1 = np.zeros_like(C)  # per-star inverse covariance, block-diagonal (RV | PM)
    W1[:, 0, 0] = 1.0 / C[:, 0, 0]
    W1[:, 1:, 1:] = np.linalg.inv(C[:, 1:, 1:])
    return dict(p=p, mu=mu, e2=e2, W1=W1)


def weight(W1, n_rv, n_pm):
    """W_b = per-star inverse covariance times the stars of each channel in bin b."""
    nmat = np.zeros_like(W1)
    nmat[:, 0, 0] = n_rv
    nmat[:, 1:, 1:] = n_pm[:, None, None]
    return W1 * nmat


def make_model(kind, prof_true, edges, e2, adjoint=None):
    """theta -> (ln p_b, mu_b) of an OM model: King density or the true Michie density.

    adjoint=None differentiates the ODE solves in reverse mode (the fit);
    diffrax.ForwardMode() in forward mode, which nests for exact second derivatives
    (the sandwich)."""
    E = jnp.asarray(edges)

    def model(theta):
        if kind == "king":
            W0, ln_rc, ln_ra, ln_M = theta
            prof = KingProfile.from_W0_rc(W0=W0, r_c=jnp.exp(ln_rc), adjoint=adjoint)
        else:
            ln_ra, ln_M = theta
            prof = prof_true
        m = binned_sky_moments(
            jeans_moment_source(prof, jnp.exp(ln_ra), jnp.exp(ln_M), G, N=1.0,
                                adjoint=adjoint), E
        )
        return jnp.log(m.number) - jnp.log(jnp.sum(m.number)), m.second + e2

    return model


def objective(model, theta, n_mem, q, Wn):
    """The three parts of -2 ln L: counts, line-of-sight means, proper-motion means."""
    lnp, mu = model(theta)
    r = q - mu
    counts = -2.0 * jnp.sum(n_mem * lnp)
    los = jnp.sum(Wn[:, 0, 0] * r[:, 0] ** 2)
    pm = jnp.einsum("bi,bij,bj->", r[:, 1:], Wn[:, 1:, 1:], r[:, 1:])
    return counts, los, pm


def make_fitter(model):
    """Fisher scoring in one jitted while_loop; the data are arguments, so one
    compile serves the expected data and every mock."""

    def info_and_score(theta, n_mem, q, Wn):
        Jl, Jm = jax.jacrev(model)(theta)
        lnp, mu = model(theta)
        N = jnp.sum(n_mem)
        F = N * jnp.einsum("b,bi,bj->ij", jnp.exp(lnp), Jl, Jl)
        F = F + jnp.einsum("bci,bcd,bdj->ij", Jm, Wn, Jm)
        score = jnp.einsum("b,bi->i", n_mem, Jl) + jnp.einsum("bci,bcd,bd->i", Jm, Wn, q - mu)
        return F, score

    def fit(theta0, n_mem, q, Wn):
        def body(state):
            th, it, _ = state
            F, score = info_and_score(th, n_mem, q, Wn)
            step = jnp.linalg.solve(F, score)
            sig = jnp.sqrt(jnp.diag(jnp.linalg.inv(F)))
            return th + step, it + 1, jnp.max(jnp.abs(step) / sig)

        def cond(state):
            return (state[1] < MAX_ITER) & (state[2] > STEP_TOL)

        th, it, last = jax.lax.while_loop(cond, body, (theta0, 0, jnp.inf))
        F, _ = info_and_score(th, n_mem, q, Wn)
        return th, it, last, F

    return jax.jit(fit)


# --------------------------------------------------------------------------- #
# Sandwich covariance of a misspecified fit
# --------------------------------------------------------------------------- #
def sandwich(model, theta, tr):
    """H^-1 K H^-1 at the pseudo-true point, with the H pieces per channel.

    -2 ln L = -2 sum n_b ln p_b + sum r_b^T W_b r_b. Under the truth the member
    numbers are multinomial (N_mem, p), the RV and PM stars independent
    multinomial subsets (N_rv, p) and (N_pm, p) of them, and r_b = d_b + noise of
    covariance C_b / n_b. With a_b = grad ln p_b, g_cb = J_cb^T W1_cb d_cb and
    V(x, y) = sum p x y^T - (sum p x)(sum p y)^T:
      K/4 = N_mem V(a,a) + sum_c N_c [V(g_c,g_c) + V(a,g_c) + V(g_c,a)
                                       + sum_b p_b J_cb^T W1_cb J_cb],
      H   = -2 N_mem sum_b p_b d2 ln p_b
            + 2 sum_c N_c sum_b p_b [J^T W1 J - (W1 d) . d2 mu]_cb.
    For a correct model (d = 0, p_hat = p) these are 4F and 2F. ``model`` must be
    the forward-mode model: J and d2 are jacfwd and jacfwd(jacfwd), both exact.
    """
    jac = jax.jacfwd(model)
    Jl, Jm = (np.asarray(x) for x in jax.jit(jac)(theta))
    D2l, D2m = (np.asarray(x) for x in jax.jit(jax.jacfwd(jac))(theta))
    _, mu = jax.jit(model)(theta)
    p, W1 = tr["p"], tr["W1"]
    d = tr["mu"] - np.asarray(mu)
    channels = (("los", N_RV, slice(0, 1)), ("pm", N_PM, slice(1, 3)))

    def pieces(D2l, D2m):
        H = {"counts": -2.0 * N_MEM * np.einsum("b,bij->ij", p, D2l)}
        for name, Nc, s in channels:
            J, W, dd = Jm[:, s], W1[:, s, s], d[:, s]
            JWJ = np.einsum("b,bci,bcd,bdj->ij", p, J, W, J)
            Wd = np.einsum("bcd,bd->bc", W, dd)
            H[name] = 2.0 * Nc * (JWJ - np.einsum("b,bc,bcij->ij", p, Wd, D2m[:, s]))
        return H

    def V(x, y):
        return np.einsum("b,bi,bj->ij", p, x, y) - np.outer(p @ x, p @ y)

    K = N_MEM * V(Jl, Jl)
    for _, Nc, s in channels:
        g = np.einsum("bci,bcd,bd->bi", Jm[:, s], W1[:, s, s], d[:, s])
        JWJ = np.einsum("b,bci,bcd,bdj->ij", p, Jm[:, s], W1[:, s, s], Jm[:, s])
        K = K + Nc * (V(g, g) + V(Jl, g) + V(g, Jl) + JWJ)
    K = 4.0 * K

    H = pieces(D2l, D2m)
    Hi = np.linalg.inv(sum(H.values()))
    cov = Hi @ K @ Hi
    # One scale for both arrays: with the density fixed (the Michie-density model)
    # the counts do not depend on theta and D2l is exactly zero.
    sym = max(float(np.max(np.abs(x - np.swapaxes(x, -1, -2)))) for x in (D2l, D2m)) / max(
        float(np.max(np.abs(x))) for x in (D2l, D2m))
    return dict(cov=cov, sd=np.sqrt(np.diag(cov)), H=H, d=d, Jm=Jm, hess_asym=sym)


# --------------------------------------------------------------------------- #
# Mock catalogue
# --------------------------------------------------------------------------- #
def draw(prof, edges, tr, seed):
    n = int(N_MEM)
    kp, kv = jax.random.split(jax.random.PRNGKey(seed))
    m = jnp.full(n, M_TRUE / n)  # the sampler takes the velocity scale from sum(m)
    x = prof.sample_positions(m, kp)
    v = np.asarray(MichieVelocityDF.from_profile(prof).sample_velocities(x, m, kv, G))
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    e = EPS_KMS / KMS
    R = np.hypot(x[:, 0], x[:, 1])
    v_los = v[:, 2] + e * rng.standard_normal(n)
    v_R = (x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]) / R + e * rng.standard_normal(n)
    v_T = (x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]) / R + e * rng.standard_normal(n)
    nb = len(edges) - 1
    idx = np.searchsorted(edges[1:-1], R, side="right")  # every R lies in [0, r_t]
    order = rng.permutation(n)
    rv, pm = order[: int(N_RV)], order[int(N_RV): int(N_RV) + int(N_PM)]
    n_mem = np.bincount(idx, minlength=nb).astype(float)
    n_rv = np.bincount(idx[rv], minlength=nb).astype(float)
    n_pm = np.bincount(idx[pm], minlength=nb).astype(float)
    sums = np.stack([np.bincount(idx[rv], weights=v_los[rv] ** 2, minlength=nb),
                     np.bincount(idx[pm], weights=v_R[pm] ** 2, minlength=nb),
                     np.bincount(idx[pm], weights=v_T[pm] ** 2, minlength=nb)], axis=1)
    counts = np.stack([n_rv, n_pm, n_pm], axis=1)
    assert np.all(counts > 0), "a bin has no RV or PM star"
    return dict(n_mem=n_mem, n_rv=n_rv, n_pm=n_pm, q=sums / counts,
                Wn=weight(tr["W1"], n_rv, n_pm))


# --------------------------------------------------------------------------- #
@eqx.filter_jit
def _beta_michie(prof, r):
    W = prof.potential(r / prof.r_c)
    ur2, ut2 = jnp.vectorize(michie_velocity_moments)(W, r / prof.r_a)
    return 1.0 - ut2 / (2.0 * ur2)


def beta_michie(prof, r):
    """Binney beta(r) of the Michie DF from its exact second moments."""
    return np.asarray(_beta_michie(prof, jnp.asarray(r)))


_dbeta_dr = eqx.filter_jit(jax.vmap(jax.grad(lambda r, prof: _beta_michie(prof, r)), in_axes=(0, None)))


def beta_om(r, ln_ra):
    """OM beta(r) = r^2 / (r^2 + r_a^2) and its derivative in ln r_a."""
    b = r**2 / (r**2 + np.exp(2.0 * ln_ra))
    return b, -2.0 * b * (1.0 - b)


def tex_sci(x, digits=2):
    """x as LaTeX m \\times 10^{e} with `digits` significant figures."""
    e = int(np.floor(np.log10(abs(x))))
    m = round(x / 10.0**e, digits - 1)
    if m >= 10.0:
        m, e = m / 10.0, e + 1
    return rf"{m:.{digits - 1}f}\times10^{{{e}}}"


def make_figure(prof, edges, tr, fits, mock, scan, radii):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(7.4, 6.8))
    outer = GridSpec(2, 2, hspace=0.36, wspace=0.34, figure=fig)
    R1, R2 = edges[:-1], edges[1:]
    Rc = np.sqrt(R1 * R2)
    Rc[0] = 0.5 * R2[0]
    e2 = tr["e2"]
    colors = {"king": OI["vermilion"], "michie": OI["blue"]}
    labels = {"king": "OM, King density", "michie": "OM, true Michie density"}

    ax = fig.add_subplot(outer[0, 0])
    r = np.geomspace(0.05, 0.995 * float(prof.r_t), 300)
    ax.axvspan(radii["r10"], radii["r90"], color="0.92", lw=0)
    ax.semilogx(r, beta_michie(prof, r), color="k", lw=1.8,
                label=r"Michie truth" + "\n" + rf"$\beta=1/2$ at ${radii['r_half']:.2f}$ pc")
    for kind, f in fits.items():
        b, db = beta_om(r, f["theta"][-2])
        sd = f["sw"]["sd"][-2]
        ax.fill_between(r, b - db * sd, b + db * sd, color=colors[kind], alpha=0.18, lw=0)
        ax.semilogx(r, b, color=colors[kind], lw=1.4, ls="--",
                    label=f"{labels[kind]}\n$r_a={np.exp(f['theta'][-2]):.1f}$ pc")
    ax.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax.axvline(radii["r_half"], color="0.4", lw=0.8, ls=":")
    ax.set_xlabel(r"$r$ [pc]")
    ax.set_ylabel(r"$\beta(r)$")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(fontsize=6.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9),
              labelspacing=0.9)
    panel_label(ax, "(a)", loc="upper left")

    def channel_panel(cell, tag, value, err, n_exp, n_mock, ylabel):
        inner = cell.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
        ax = fig.add_subplot(inner[0])
        res = fig.add_subplot(inner[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        tv = value(tr["mu"])
        ax.semilogx(Rc, tv, "k-", lw=1.6, label="Michie truth")
        for kind, f in fits.items():
            mv = value(f["mu"])
            ax.semilogx(Rc, mv, "--", color=colors[kind], lw=1.3, label=labels[kind])
            res.semilogx(Rc, (mv - tv) / err, "o-", color=colors[kind], ms=3, lw=1.0)
        ax.errorbar(Rc, value(mock["q"]), yerr=err * np.sqrt(n_exp / n_mock), fmt="o", ms=3,
                    color="0.35", mfc="white", elinewidth=0.8, label="one mock")
        ax.set_ylabel(ylabel)
        res.axhline(0.0, color="0.6", lw=0.8, ls=":")
        res.set_ylabel(r"$\Delta/\sigma_{\rm bin}$", fontsize=7)
        res.set_xlabel(r"$R$ [pc]")
        panel_label(ax, tag, loc="upper right")
        return ax

    # line-of-sight dispersion sqrt(<v_los^2> - e^2) in km/s, error of the bin mean
    n_rv_exp, n_pm_exp = N_RV * tr["p"], N_PM * tr["p"]
    sig_los = np.sqrt(tr["mu"][:, 0] - e2)
    err_los = np.sqrt(1.0 / tr["W1"][:, 0, 0] / n_rv_exp) / (2.0 * sig_los) * KMS
    ax = channel_panel(outer[0, 1], "(b)", lambda m: np.sqrt(m[:, 0] - e2) * KMS, err_los,
                       n_rv_exp, mock["n_rv"], r"$\sigma_{\rm los}$ [km s$^{-1}$]")
    ax.legend(fontsize=6.0, frameon=False, loc="lower left")

    # proper-motion ratio sigma_T / sigma_R, error by the delta method
    C_pm = np.linalg.inv(tr["W1"][:, 1:, 1:])

    def ratio(m):
        return np.sqrt((m[:, 2] - e2) / (m[:, 1] - e2))

    rt, sR2, sT2 = ratio(tr["mu"]), tr["mu"][:, 1] - e2, tr["mu"][:, 2] - e2
    grad = np.stack([-0.5 * rt / sR2, 0.5 * rt / sT2], axis=1)
    err_ratio = np.sqrt(np.einsum("bi,bij,bj->b", grad, C_pm, grad) / n_pm_exp)
    channel_panel(outer[1, 0], "(c)", ratio, err_ratio, n_pm_exp, mock["n_pm"],
                  r"$\sigma_T/\sigma_R$")

    ax = fig.add_subplot(outer[1, 1])
    ax.loglog(N_PM_GRID, scan["lam"], color=OI["blue"], lw=1.6,
              label=r"OM on the Michie density")
    ax.axhline(scan["lam_3sig"], color="0.4", ls="--", lw=1.0,
               label=r"$3\sigma$ misfit in half of surveys")
    ax.axvline(N_PM, color="0.6", ls=":", lw=1.0)
    ax.axvline(scan["N_3sig"], color=OI["vermilion"], lw=1.0)
    ax.text(scan["N_3sig"] / 1.1, scan["lam_3sig"] * 1.25,
            rf"$N_{{\rm PM}} = {tex_sci(scan['N_3sig'])}$", color=OI["vermilion"], fontsize=7,
            ha="right")
    ax.set_xlabel(r"$N_{\rm PM}$ (500 RVs)")
    ax.set_ylabel(r"non-centrality $\lambda$")
    ax.legend(fontsize=6.3, frameon=False, loc="upper left")
    panel_label(ax, "(d)", loc="lower right")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_anisotropy")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_anisotropy.png", DOCS_FIGURE)


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("B6: OSIPKOV-MERRITT FITTED TO A MICHIE CLUSTER")
    print("=" * 78)
    prof = MichieProfile.from_W0_rc(W0_TRUE, R_C_TRUE, R_A_TRUE)
    edges = bin_edges(float(prof.r_t))
    tr = truth(prof, edges)
    print(f"  truth: Michie W0={W0_TRUE}, r_c={R_C_TRUE} pc, r_a={R_A_TRUE} pc, "
          f"M={M_TRUE:.0e} Msun; r_t = {float(prof.r_t):.2f} pc; {edges.size - 1} annuli; "
          f"p_b = {np.array2string(tr['p'], precision=3)}")
    rg = np.geomspace(1e-2, float(prof.r_t) * (1 - 1e-6), 4000)
    bg = beta_michie(prof, rg)
    i_pk = int(np.argmax(bg))
    r_half = optimize.brentq(lambda r: float(beta_michie(prof, np.array([r]))[0]) - 0.5,
                             rg[0], rg[i_pk], xtol=1e-13, rtol=1e-14)
    r_peak = optimize.brentq(lambda r: float(_dbeta_dr(jnp.array([r]), prof)[0]),
                             rg[i_pk - 1], rg[i_pk + 1], xtol=1e-13, rtol=1e-14)
    b_peak = float(beta_michie(prof, np.array([r_peak]))[0])
    rmass = {f"r{int(100 * q)}": optimize.brentq(lambda r: float(prof.cdf(jnp.asarray(r))) - q,
                                                 1e-3, float(prof.r_t), xtol=1e-13, rtol=1e-14)
             for q in (0.1, 0.5, 0.9)}
    radii = dict(r_half=r_half, r_peak=r_peak, **rmass)
    print(f"  Michie beta(r): 1/2 at r_1/2 = {r_half:.3f} pc (its own parameter r_a = "
          f"{R_A_TRUE} pc; OM: beta = 1/2 at r = r_a); peak {b_peak:.3f} at r = {r_peak:.2f} pc "
          f"(d beta/dr = 0); 0 at r_t")
    print(f"  mass inside r: 10% at {rmass['r10']:.2f} pc, 50% at {rmass['r50']:.2f} pc, "
          f"90% at {rmass['r90']:.2f} pc")
    n_exp = N_MEM * tr["p"]
    Wn_exp = weight(tr["W1"], N_RV * tr["p"], N_PM * tr["p"])
    obj_true_counts = -2.0 * np.sum(n_exp * np.log(tr["p"]))
    dof = (edges.size - 2) + 3 * (edges.size - 1)  # counts (sum fixed) + 3 means per bin

    ln = np.log
    starts = {"king": np.array([W0_TRUE, ln(R_C_TRUE), ln(R_A_TRUE), ln(M_TRUE)]),
              "michie": np.array([ln(R_A_TRUE), ln(M_TRUE)])}
    names = {"king": ["W0", "ln r_c", "ln r_a", "ln M"], "michie": ["ln r_a", "ln M"]}
    models, fitters, objs, fits = {}, {}, {}, {}
    ok = True
    for kind in ("king", "michie"):
        models[kind] = make_model(kind, prof, edges, tr["e2"])
        fitters[kind] = make_fitter(models[kind])
        objs[kind] = jax.jit(lambda th, n, q, W, m=models[kind]: objective(m, th, n, q, W))
        th, it, last, F = fitters[kind](jnp.asarray(starts[kind]), jnp.asarray(n_exp),
                                        jnp.asarray(tr["mu"]), jnp.asarray(Wn_exp))
        conv = int(it) < MAX_ITER and float(last) <= STEP_TOL
        ok &= conv
        c, lo, pm = (float(x) for x in objs[kind](th, jnp.asarray(n_exp),
                                                  jnp.asarray(tr["mu"]), jnp.asarray(Wn_exp)))
        lam = dict(counts=c - obj_true_counts, los=lo, pm=pm)
        lam["total"] = sum(lam.values())
        sw = sandwich(make_model(kind, prof, edges, tr["e2"], diffrax.ForwardMode()), th, tr)
        th = np.asarray(th)
        fits[kind] = dict(theta=th, F=np.asarray(F), lam=lam, sw=sw, k=th.size,
                          mu=tr["mu"] - sw["d"])
        sd_f = np.sqrt(np.diag(np.linalg.inv(np.asarray(F))))
        print(f"\n  pseudo-true, {kind} density: {int(it)} scoring steps, last "
              f"{float(last):.1e} sigma [{'PASS' if conv else 'FAIL'}]  "
              f"({time.perf_counter() - t0:.0f} s)")
        for nm, v, a, b in zip(names[kind], th, sd_f, sw["sd"]):
            print(f"    {nm:7s} {v:9.4f}   Fisher sd {a:.4f}   sandwich sd {b:.4f}")
        print(f"    exact second derivatives: asymmetry {sw['hess_asym']:.1e} of their size")
        print(f"    lambda = {lam['total']:.2f} (counts {lam['counts']:.2f}, los {lam['los']:.2f}, "
              f"pm {lam['pm']:.2f}); expected chi2 = {dof - th.size + lam['total']:.1f} "
              f"for {dof - th.size} dof")

    print("\n  the radius where orbits turn radial, and beta(r) where the stars are:")
    r_cmp = np.array([rmass["r10"], rmass["r50"], rmass["r90"], r_half, r_peak])
    b_true = beta_michie(prof, r_cmp)
    for kind in ("king", "michie"):
        f = fits[kind]
        i = names[kind].index("ln r_a")
        sd = f["sw"]["sd"][i]
        dln = f["theta"][i] - ln(r_half)
        f["half_pull"] = dln / sd
        print(f"  OM on the {kind} density: r_a = {np.exp(f['theta'][i]):.2f} +- "
              f"{np.exp(f['theta'][i]) * sd:.2f} pc (sandwich) vs r_1/2 = {r_half:.2f} pc: "
              f"ln offset {dln:+.4f} = {dln / np.sqrt(np.linalg.inv(f['F'])[i, i]):+.2f} Fisher "
              f"sigma, {dln / sd:+.2f} sandwich sigma")
        b, db = beta_om(r_cmp, f["theta"][i])
        print("    beta at r10, r50, r90, r_1/2, r_peak: "
              + ", ".join(f"{bt:.3f} vs {bo:.3f} +- {abs(d) * sd:.3f} ({(bo - bt) / (abs(d) * sd):+.1f})"
                          for bt, bo, d in zip(b_true, b, db)))
    mi = fits["michie"]
    print(f"  OM on the Michie density: lambda per PM star {mi['lam']['pm'] / N_PM:.2e}, "
          f"per RV star {mi['lam']['los'] / N_RV:.2e}")

    # proper-motion scan: refit the pseudo-true point at each N_PM (one compile)
    nu = dof - mi["k"]
    lam_grid, ra_grid = [], []
    for N in N_PM_GRID:
        Wn = jnp.asarray(weight(tr["W1"], N_RV * tr["p"], N * tr["p"]))
        th, it, last, _ = fitters["michie"](jnp.asarray(mi["theta"]), jnp.asarray(n_exp),
                                            jnp.asarray(tr["mu"]), Wn)
        ok &= int(it) < MAX_ITER and float(last) <= STEP_TOL
        c, lo, pm = (float(x) for x in objs["michie"](th, jnp.asarray(n_exp),
                                                      jnp.asarray(tr["mu"]), Wn))
        lam_grid.append(c - obj_true_counts + lo + pm)
        ra_grid.append(float(np.exp(th[0])))
    lam_grid = np.array(lam_grid)
    print(f"  scan N_PM = {N_PM_GRID[0]:.0f}-{N_PM_GRID[-1]:.0e}: lambda = "
          + ", ".join(f"{lam:.2f} at {N:.0f}" for N, lam in zip(N_PM_GRID[::4], lam_grid[::4]))
          + f"; pseudo-true r_a {min(ra_grid):.2f}-{max(ra_grid):.2f} pc")
    crit = stats.chi2.isf(P_3SIGMA, nu)
    lam_3sig = optimize.brentq(lambda L: stats.ncx2.median(nu, L) - crit, 1e-6, 1e3)
    N_3sig = float(np.exp(np.interp(lam_3sig, lam_grid, np.log(N_PM_GRID))))
    print(f"  a 3 sigma misfit in half of surveys (median chi2_{nu} > {crit:.1f}) needs "
          f"lambda = {lam_3sig:.1f}: N_PM = {N_3sig:.3g} with 500 RVs")
    scan = dict(lam=lam_grid, lam_3sig=lam_3sig, N_3sig=N_3sig)
    print(f"  ({time.perf_counter() - t0:.0f} s)")

    # one mock catalogue
    mock = draw(prof, edges, tr, SEED)
    print(f"  mock drawn ({time.perf_counter() - t0:.0f} s)")
    r_true = mock["q"] - tr["mu"]
    nm_ = mock["n_mem"]
    G_counts = 2.0 * float(np.sum(nm_[nm_ > 0] * np.log(nm_[nm_ > 0] / (N_MEM * tr["p"][nm_ > 0]))))
    kin = float(np.einsum("bi,bij,bj->", r_true, mock["Wn"], r_true))
    chi2_true = G_counts + kin
    p_true = float(stats.chi2.sf(chi2_true, dof))
    ok &= p_true > P_MIN
    obj_true_mock = -2.0 * float(np.sum(nm_ * np.log(tr["p"]))) + kin
    print(f"\n  mock (seed {SEED}): truth chi2_{dof} = {chi2_true:.1f} (counts {G_counts:.1f}, "
          f"means {kin:.1f}), p = {p_true:.3f} [{'PASS' if p_true > P_MIN else 'FAIL'}]")
    for kind in ("king", "michie"):
        th, it, last, F = fitters[kind](jnp.asarray(fits[kind]["theta"]), jnp.asarray(nm_),
                                        jnp.asarray(mock["q"]), jnp.asarray(mock["Wn"]))
        conv = int(it) < MAX_ITER and float(last) <= STEP_TOL
        ok &= conv
        val = sum(float(x) for x in objs[kind](th, jnp.asarray(nm_),
                                               jnp.asarray(mock["q"]), jnp.asarray(mock["Wn"])))
        th = np.asarray(th)
        i = names[kind].index("ln r_a")
        print(f"    {kind} density: {int(it)} steps [{'PASS' if conv else 'FAIL'}]; r_a = "
              f"{np.exp(th[i]):.2f} pc; -2 ln L above the truth by {val - obj_true_mock:+.2f} "
              f"(lambda {fits[kind]['lam']['total']:.2f})")

    print(f"  ({time.perf_counter() - t0:.0f} s)")
    make_figure(prof, edges, tr, fits, mock, scan, radii)
    print(f"\n  wall {time.perf_counter() - t0:.0f} s")
    print("  B6 DEMO: ALL PASS" if ok else "  B6 DEMO: FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
