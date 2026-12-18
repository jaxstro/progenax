#!/usr/bin/env python
r"""Cross-engine agreement demo (B1): one King model built twice, two engines agree.

We build one King model (W0 = 5, g = 1, r_c = 1 pc) by two constructions that
start from opposite ends and compare what they predict:

  * Engine A starts from the distribution function (the lowered isothermal DF)
    and solves the coupled Poisson ODE for the density it implies.
  * Engine B starts from the prescribed King density, solves Poisson's equation
    for the potential, and recovers the DF by Eddington inversion.

Analytic comparisons (no sampling). Each engine is solved to a requested relative
accuracy: Engine A's ODE and Engine B's potential to 1e-10, Engine B's DF to
DF_RTOL = 1e-9 and its virial integrals to 1e-9. Two correct engines must
therefore agree to the loosest of these, 1e-9, and that is the gate for every
analytic comparison:
  * tidal radius r_t (relative);
  * enclosed-mass fraction M(<r)/M (absolute, both engines' exact profiles);
  * density rho(r), in units of its central value (0.02-0.98 r_t);
  * sigma_1d(r): Engine A's closed form s sqrt(E_g(g+5/2, W)/E_g(g+3/2, W)) against
    Engine B's DF speed moment sqrt(<w^2>/3), in units of the central value;
Profiles are compared in units of their central values, not point by point
relative to themselves: both vanish at r_t (rho as (r_t - r)^(g+3/2)), so a
relative difference near the edge is the 1e-11 difference in r_t amplified by
r_t/(r_t - r), not an error of either engine.
  * f(E): Engine A's lowered exponential against Engine B's Eddington f on the
    common dimensionless energy E_hat = (W0/Psi_0) E, both normalized at the
    centre (absolute, in units of the central value);
  * virial ratio Q = T/|W| = 1/2 of each engine (absolute).

Sampling checks (N = 2e4 stars from each engine, independent keys; statistical
tests, each must have p > 0.01):
  * one-sample Kolmogorov-Smirnov test of each engine's radii against its own
    analytic M(<r)/M;
  * chi^2 test of the binned mean v^2 against 3 sigma_1d^2(r) of its own oracle,
    averaged over the stars in each of 10 equal-count bins, with the standard
    error of the mean from the sample.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_cross_engine.py
"""

import os
import shutil
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats

jax.config.update("jax_enable_x64", True)

from jaxstro.units import STELLAR

from progenax import KingProfile
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.kinematics.eddington_df import DF_RTOL
from progenax.profiles.limepy import lowered_exponential

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"
DOCS_FIGURE = "docs/website/60-science-demos/figures/cross_engine.png"
G = STELLAR.G  # pc^3 Msun^-1 Myr^-2 -> lengths pc, velocities pc/Myr
N_SAMPLE = 20000
W0, GG, R_C = 5.0, 1.0, 1.0
TOL = DF_RTOL  # the loosest accuracy either construction is asked for (see docstring)
P_MIN = 0.01  # significance level of each sampling test
N_SIG_BINS = 10


def build_models():
    """The same King(W0=5, g=1, r_c=1) by two constructions.

    Engine B: prescribed King density -> Poisson solve -> Eddington inversion.
    Engine A: lowered-isothermal DF -> coupled Poisson ODE.
    """
    king = KingProfile.from_W0_rc(W0=W0, r_c=R_C)
    mB = MultiComponentCluster.from_density_profiles(
        [king], jnp.array([1.0]), m_j=jnp.array([1.0])
    )
    mA = MultiComponentCluster.from_components(
        alpha_j=jnp.array([1.0]), w_j=jnp.array([1.0]), m_j=jnp.array([1.0]),
        W0=W0, g=GG, r_c=R_C,
    )
    return king, mA, mB


def sigma_engine_a(mA, r, m_total):
    """Engine A sigma_1d(r) = s sqrt(E_g(g+5/2, W) / E_g(g+3/2, W)), the closed-form
    speed moment of the lowered DF, with s^2 = G M / (9 r_c mu) and W(r) the ODE
    potential (0 beyond r_t). ``m_total`` is the mass that sets the sampled
    velocity scale."""
    s = jnp.sqrt(G * m_total / (9.0 * mA.r_c * mA.mu_tot)) * mA.w_j[0]
    W = mA.rescale_j[0] * mA.solution.potential(jnp.asarray(r) / mA.r_c)
    inside = W > 0.0
    Ws = jnp.where(inside, W, 1.0)
    ratio = lowered_exponential(mA.g + 2.5, Ws) / lowered_exponential(mA.g + 1.5, Ws)
    return np.asarray(jnp.where(inside, s * jnp.sqrt(ratio), jnp.nan))


def sigma_engine_b(mB, r, m_total):
    """Engine B sigma_1d(r) = v_scale sqrt(<w^2>/3) from the Eddington DF's exact
    speed moments in the shared potential; v_scale = sqrt(G M / (4 pi mu))."""
    st = mB.engine_b
    v_scale = jnp.sqrt(G * m_total / (4.0 * jnp.pi * st.mu))
    Psi = st.potential.potential(jnp.asarray(r))
    w2 = st.component_df(0).speed_second_moment(Psi)
    return np.asarray(jnp.where(Psi > 0.0, v_scale * jnp.sqrt(w2 / 3.0), jnp.nan))


def f_on_common_axis(mA, mB, n=2001):
    """Both DFs on E_hat = (W0/Psi_0) E in (0, W0], each divided by its central value."""
    st = mB.engine_b
    Psi0 = float(st.potential.Psi0)
    E = np.linspace(0.0, Psi0, n)[1:]
    E_hat = E * (W0 / Psi0)
    f_B = np.asarray(st.component_df(0).F(jnp.asarray(E))) / np.sqrt(E)
    f_A = np.asarray(lowered_exponential(mA.g, jnp.asarray(E_hat)))
    return E_hat, f_A / f_A[-1], f_B / f_B[-1]


def analytic_comparisons(king, mA, mB, m_total):
    r_t = float(mA.r_t)
    r = np.linspace(0.02 * r_t, 0.98 * r_t, 400)
    rho_A = np.asarray(mA.total_density(jnp.asarray(r)))
    rho_B = np.asarray(king.density(jnp.asarray(r)))
    nA, nB = rho_A / rho_A[0], rho_B / rho_B[0]
    cdf_A = np.asarray(mA.component_cdf(jnp.asarray(r)))[:, 0]
    cdf_B = np.asarray(mB.component_cdf(jnp.asarray(r)))[:, 0]
    rs = np.linspace(0.02 * r_t, 0.98 * r_t, 300)
    sA, sB = sigma_engine_a(mA, rs, m_total), sigma_engine_b(mB, rs, m_total)
    E_hat, fA, fB = f_on_common_axis(mA, mB)
    QA = float(np.asarray(mA.component_virial_ratios())[0])
    QB = float(np.asarray(mB.component_virial_ratios())[0])
    rows = [
        ("tidal radius r_t (relative)", abs(float(mB.r_t) / r_t - 1.0)),
        ("enclosed mass fraction (absolute)", float(np.max(np.abs(cdf_B - cdf_A)))),
        ("density, in units of the central density", float(np.max(np.abs(nB - nA)))),
        ("sigma_1d(r), in units of its central value",
         float(np.nanmax(np.abs(sB - sA)) / sA[0])),
        ("f(E) (absolute, central units)", float(np.max(np.abs(fB - fA)))),
        ("virial ratio, Engine A |Q - 1/2|", abs(QA - 0.5)),
        ("virial ratio, Engine B |Q - 1/2|", abs(QB - 0.5)),
    ]
    curves = dict(r=r, rho_A=rho_A, rho_B=rho_B, rs=rs, sA=sA, sB=sB, E_hat=E_hat,
                  fA=fA, fB=fB, r_t=r_t)
    return rows, curves


def sample(model, key):
    ic = model.sample_cluster(key, n_stars=N_SAMPLE, G=G)
    m = np.asarray(ic.masses)
    x = np.asarray(ic.positions) - np.average(np.asarray(ic.positions), axis=0, weights=m)
    v = np.asarray(ic.velocities) - np.average(np.asarray(ic.velocities), axis=0, weights=m)
    return np.linalg.norm(x, axis=1), np.sum(v**2, axis=1), float(m.sum())


def sampling_tests(model, r, v2, sigma_fn, m_total):
    """KS of the radii against the model's own M(<r)/M; chi^2 of binned <v^2>
    against the mean of 3 sigma_1d^2 over the same stars."""
    cdf = lambda x: np.asarray(model.component_cdf(jnp.asarray(x)))[:, 0]  # noqa: E731
    p_ks = float(stats.kstest(r, cdf).pvalue)
    order = np.argsort(r)
    bins = np.array_split(order, N_SIG_BINS)
    s2 = sigma_fn(r, m_total) ** 2
    z, cen, mean_s, se_s, ora_s = [], [], [], [], []
    for b in bins:
        mv, se = v2[b].mean(), v2[b].std(ddof=1) / np.sqrt(b.size)
        pred = 3.0 * np.mean(s2[b])
        z.append((mv - pred) / se)
        cen.append(np.median(r[b]))
        mean_s.append(np.sqrt(mv / 3.0))
        se_s.append(se / (6.0 * np.sqrt(mv / 3.0)))
        ora_s.append(np.sqrt(pred / 3.0))
    chi2 = float(np.sum(np.square(z)))
    p_chi2 = float(stats.chi2.sf(chi2, N_SIG_BINS))
    return p_ks, chi2, p_chi2, (np.array(cen), np.array(mean_s), np.array(se_s))


def make_figure(c, binsA, binsB):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(6.6, 10.0))
    outer = GridSpec(3, 1, hspace=0.32, figure=fig)
    axes = []
    for k in range(3):
        inner = outer[k].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.06)
        top = fig.add_subplot(inner[0])
        axes += [top, fig.add_subplot(inner[1], sharex=top)]
    for ax in axes[::2]:
        ax.tick_params(labelbottom=False)
    for ax in axes[1::2]:
        ax.axhline(0.0, color="0.6", lw=0.8, ls=":")

    def residual(ax, x, y, name):
        """Residual strip in units of 10^k, k from its largest value."""
        k = int(np.floor(np.log10(np.nanmax(np.abs(y)))))
        ax.plot(x, y / 10.0**k, color=OI["green"], lw=1.1)
        ax.set_ylabel(name + rf" [$10^{{{k}}}$]", fontsize=7)

    ax, res = axes[0], axes[1]
    ax.semilogy(c["r"], c["rho_A"], color=OI["blue"], lw=1.7, label="Engine A (DF, Poisson ODE)")
    ax.semilogy(c["r"], c["rho_B"], color=OI["vermilion"], lw=1.5, ls="--",
                label="Engine B (prescribed King density)")
    ax.set_ylabel(r"$\rho(r)/\rho_0$")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    nA, nB = c["rho_A"] / c["rho_A"][0], c["rho_B"] / c["rho_B"][0]
    residual(res, c["r"], nB - nA, r"$\Delta\rho/\rho_0$")
    res.set_xlabel(r"$r$ [pc]")

    ax, res = axes[2], axes[3]
    kms = STELLAR.velocity_scale_km_s
    ax.plot(c["rs"], c["sA"] * kms, color=OI["blue"], lw=1.7, label="Engine A closed form")
    ax.plot(c["rs"], c["sB"] * kms, color=OI["vermilion"], lw=1.5, ls="--",
            label="Engine B DF moment")
    for (cen, ms, se), col, mk, lab in ((binsA, OI["blue"], "o", "sampled A"),
                                        (binsB, OI["vermilion"], "s", "sampled B")):
        ax.errorbar(cen, ms * kms, yerr=se * kms, fmt=mk, ms=3.5, color=col, mfc="white",
                    elinewidth=0.8, capsize=0, label=rf"{lab} ($N=2\times10^4$)")
    ax.set_ylabel(r"$\sigma_{1\rm D}$ [km s$^{-1}$]")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    residual(res, c["rs"], (c["sB"] - c["sA"]) / c["sA"][0], r"$\Delta\sigma/\sigma_0$")
    res.set_xlabel(r"$r$ [pc]")

    ax, res = axes[4], axes[5]
    ax.semilogy(c["E_hat"], c["fA"], color=OI["blue"], lw=1.7, label=r"Engine A: $e^{\hat E}-1$")
    ax.semilogy(c["E_hat"], c["fB"], color=OI["vermilion"], lw=1.5, ls="--",
                label="Engine B: Eddington inversion")
    ax.set_ylabel(r"$f(\hat E)/f(W_0)$")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    residual(res, c["E_hat"], c["fB"] - c["fA"], r"$\Delta f/f(W_0)$")
    res.set_xlabel(r"$\hat E = (W_0/\Psi_0)\,E$")

    for ax, tag in ((axes[0], "(a)"), (axes[2], "(b)"), (axes[4], "(c)")):
        panel_label(ax, tag, loc={"(a)": "upper right", "(b)": "lower left", "(c)": "upper left"}[tag])

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_fig(fig, OUTPUT_DIR, "demo_cross_engine")
    shutil.copyfile(f"{OUTPUT_DIR}/demo_cross_engine.png", DOCS_FIGURE)


def main():
    print("=" * 78)
    print("CROSS-ENGINE AGREEMENT (B1): King W0=5, r_c=1 pc built two ways")
    print("=" * 78)
    king, mA, mB = build_models()
    key = jax.random.PRNGKey(0)
    rA, v2A, m_total = sample(mA, key)
    rB0, v2B0, _ = sample(mB, key)  # same key: star-by-star comparison
    rB, v2B, m_total_B = sample(mB, jax.random.PRNGKey(1))  # independent draw: tests
    assert m_total == m_total_B

    rows, curves = analytic_comparisons(king, mA, mB, m_total)
    print(f"\n  r_t = {curves['r_t']:.6f} pc; analytic comparisons (gate <= {TOL:.0e}):")
    analytic_ok = True
    for name, val in rows:
        ok = val <= TOL
        analytic_ok &= ok
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:36s} {val:.2e}")

    p_ksA, chi2A, p_chi2A, binsA = sampling_tests(mA, rA, v2A, lambda r, M: sigma_engine_a(mA, r, M), m_total)
    p_ksB, chi2B, p_chi2B, binsB = sampling_tests(mB, rB, v2B, lambda r, M: sigma_engine_b(mB, r, M), m_total)
    tests = [
        ("Engine A radii vs its M(<r) (KS)", p_ksA),
        ("Engine B radii vs its M(<r) (KS)", p_ksB),
        (f"Engine A <v^2> in {N_SIG_BINS} bins (chi2 = {chi2A:.1f})", p_chi2A),
        (f"Engine B <v^2> in {N_SIG_BINS} bins (chi2 = {chi2B:.1f})", p_chi2B),
    ]
    print(f"\n  sampling tests, N = {N_SAMPLE} per engine (gate p > {P_MIN}):")
    sampling_ok = True
    for name, p in tests:
        ok = p > P_MIN
        sampling_ok &= ok
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:44s} p = {p:.3f}")
    print(
        f"\n  same key, star by star: max |r_B/r_A - 1| = {np.max(np.abs(rB0 / rA - 1)):.1e}, "
        f"max |v2_B/v2_A - 1| = {np.max(np.abs(v2B0 / v2A - 1)):.1e} (diagnostic)"
    )
    make_figure(curves, binsA, binsB)
    all_ok = analytic_ok and sampling_ok
    print("\n  CROSS-ENGINE DEMO: ALL PASS" if all_ok else "\n  CROSS-ENGINE DEMO: FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
