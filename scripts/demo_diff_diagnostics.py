#!/usr/bin/env python
r"""B10 -- Exact, differentiable structure diagnostics: Q and Lambda_MSR.

progenax computes the Cartwright & Whitworth (2004) substructure parameter Q and the
Allison et al. (2009) mass-segregation ratio Lambda_MSR exactly, in JAX
(``progenax.diagnostics.mst``). The MST edge set is piecewise constant in the
positions; away from ties (measure zero) the tree length is a sum of smooth edge
lengths over a fixed edge set, so the statistics have exact derivatives.

Panels / gates
--------------
(a) **Q, two implementations.** On a concentration/substructure sequence (clumpy ->
    uniform sphere -> r^-2), the JAX ``q_parameter`` equals the SciPy
    ``compute_q_parameter`` draw by draw to within the floating-point summation
    bound gamma_n = n eps / (1 - n eps), n = N(N-1) + N + 8 operations.
(b) **Lambda_MSR.** The JAX MST length equals SciPy's on the massive set and on
    every random set (bound gamma_{n_mst+2}); Lambda_MSR rises as the massive stars
    concentrate (core scale 1 -> 0.05).
(c) **Derivatives.** Q(p) = Q(u^p D) at p = 0.5 and Lambda(s) at core scale
    s = 0.25 (fixed random sets): with the MST edge sets checked unchanged on
    [x - h, x + h] (as undirected edge sets), AD agrees with the central difference D_{h/2} within that
    difference's own truncation estimate |D_{h/2} - R| (R the Richardson value from
    h and h/2) plus its rounding bound 2 gamma_n |f| / h.

The substructure end uses a simple Gaussian-clump generator, not the experimental
``gravoturb`` fractal field.

Usage:
    env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_diff_diagnostics.py
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from progenax.diagnostics.mst import lambda_msr, mst_edges, mst_length, q_parameter
from progenax.diagnostics.substructure import compute_q_parameter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _plotstyle import OI, apply_pub_style, panel_label, save_fig

apply_pub_style()

OUTPUT_DIR = "validation/plots"

N_POINTS = 400
N_SEEDS = 6
N_MASSIVE = 20
N_RANDOM = 200
EPS = np.finfo(np.float64).eps


def gamma(n):
    """Higham's summation bound gamma_n = n eps / (1 - n eps)."""
    return n * EPS / (1 - n * EPS)


Q_OPS = N_POINTS * (N_POINTS - 1) + N_POINTS + 8  # pair sum, MST sum, scalar ops


# --------------------------------------------------------------------------- #
# Substructure-sequence generators (verbatim from the Q validation suite)
# --------------------------------------------------------------------------- #
def _uniform_sphere(n, seed):
    rng = np.random.default_rng(seed)
    r = rng.uniform(0, 1, n) ** (1 / 3)
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t]
    )


def _concentrated(n, seed):
    """r^-2 number density (CW04 '3D2', Q ~ 0.93)."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0, 1, n)
    cos_t = rng.uniform(-1, 1, n)
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [r * sin_t * np.cos(phi), r * sin_t * np.sin(phi), r * cos_t]
    )


def _clumpy(n, seed, k=8, spread=0.06):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1, 1, (k, 3))
    centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-9)
    centers *= rng.uniform(0.2, 1.0, (k, 1))
    which = rng.integers(0, k, n)
    return centers[which] + rng.normal(0, spread, (n, 3))


# clumpy (Q~0.41) -> uniform sphere (Q~0.79, CW04 anchor) -> r^-2 concentrated (Q~0.92).
Q_GENERATORS = [
    ("clumpy", _clumpy, OI["vermilion"]),
    ("uniform", _uniform_sphere, OI["orange"]),
    (r"$r^{-2}$", _concentrated, OI["blue"]),
]


def _seg_cluster(seed, n=400, n_massive=20, core_scale=1.0):
    """Bimodal-mass cluster; core_scale 1.0 ~ unsegregated, small => segregated."""
    rng = np.random.default_rng(seed)
    halo = rng.normal(0, 1.0, (n - n_massive, 3))
    special = rng.normal(0, core_scale, (n_massive, 3))
    positions = np.concatenate([halo, special], axis=0)
    masses = np.concatenate([np.full(n - n_massive, 0.5), np.full(n_massive, 10.0)])
    return positions, masses


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def q_agreement():
    """Per generator: exact Q (JAX and SciPy) and the largest relative difference."""
    rows = []
    for name, gen, color in Q_GENERATORS:
        qj, qs = [], []
        for s in range(N_SEEDS):
            pos = gen(N_POINTS, s)
            qj.append(float(q_parameter(jnp.asarray(pos))))
            qs.append(compute_q_parameter(pos))
        qj, qs = np.array(qj), np.array(qs)
        rows.append((name, color, qj, qs, float(np.max(np.abs(qj / qs - 1)))))
    return rows


def _scipy_mst_length(x):
    return float(minimum_spanning_tree(squareform(pdist(x))).sum())


def lambda_sweep():
    """Lambda_MSR (JAX, exact) vs core scale; worst MST-length mismatch with SciPy."""
    core_scales = [1.0, 0.6, 0.4, 0.25, 0.15, 0.08, 0.05]
    rows, worst = [], 0.0
    for cs in core_scales:
        lam = []
        for s in range(N_SEEDS):
            pos, m = _seg_cluster(s, core_scale=cs)
            key = jax.random.PRNGKey(s)
            lam.append(
                float(
                    lambda_msr(
                        jnp.asarray(pos),
                        jnp.asarray(m),
                        N_MASSIVE,
                        key,
                        n_random=N_RANDOM,
                    )["lambda"]
                )
            )
            massive = np.argsort(-m)[:N_MASSIVE]
            sets = [massive] + list(
                np.asarray(
                    jax.vmap(
                        lambda k: jax.random.choice(
                            k, pos.shape[0], (N_MASSIVE,), replace=False
                        )
                    )(jax.random.split(key, N_RANDOM))
                )[:20]
            )
            for idx in sets:
                lj = float(mst_length(jnp.asarray(pos[idx])))
                worst = max(worst, abs(lj / _scipy_mst_length(pos[idx]) - 1))
        rows.append((cs, np.mean(lam), np.std(lam, ddof=1)))
    return rows, worst


def _tree(edges):
    """Canonical edge sets of one or more trees: undirected pairs, sorted (Prim's
    insertion order and edge orientation are not properties of the tree)."""
    e = np.asarray(edges)
    e = np.sort(e.reshape(-1, e.shape[-2], 2), axis=-1)
    return [t[np.lexsort((t[:, 1], t[:, 0]))] for t in e]


def _same_trees(a, b):
    return all(np.array_equal(x, y) for x, y in zip(_tree(a), _tree(b)))


def _derivative_check(f, x0, h, edge_sets):
    """AD vs central differences at h and h/2, with the MST edge sets checked fixed."""
    e0 = edge_sets(x0)
    same = all(_same_trees(edge_sets(x0 + k * h), e0) for k in (-1, -0.5, 0.5, 1))
    ad = float(jax.grad(f)(x0))
    d1 = float((f(x0 + h) - f(x0 - h)) / (2 * h))
    d2 = float((f(x0 + h / 2) - f(x0 - h / 2)) / h)
    rich = (4 * d2 - d1) / 3
    bound = abs(d2 - rich) + 2 * gamma(Q_OPS) * abs(float(f(x0))) / (h / 2)
    return dict(
        f0=float(f(x0)),
        ad=ad,
        fd=d2,
        rich=rich,
        bound=bound,
        err=abs(ad - d2),
        edges_fixed=same,
    )


def derivatives():
    rng = np.random.default_rng(3)
    dirs = rng.normal(0, 1, (N_POINTS, 3))
    D = jnp.asarray(dirs / np.linalg.norm(dirs, axis=1, keepdims=True))
    u = jnp.asarray(rng.uniform(0.02, 1.0, N_POINTS))

    def q_of_p(p):
        return q_parameter((u**p)[:, None] * D)

    q_check = _derivative_check(
        q_of_p, 0.5, 1e-4, lambda p: mst_edges(((u**p)[:, None] * D)[:, :2])
    )
    ps = np.linspace(0.3, 1.6, 53)
    q_curve = np.array([float(q_of_p(p)) for p in ps])

    pos0, m = _seg_cluster(0, core_scale=1.0)
    halo = jnp.asarray(pos0[:-N_MASSIVE])
    z = jnp.asarray(pos0[-N_MASSIVE:])
    key = jax.random.PRNGKey(11)
    subsets = jax.vmap(
        lambda k: jax.random.choice(k, N_POINTS, (N_MASSIVE,), replace=False)
    )(jax.random.split(key, N_RANDOM))

    def positions(s):
        return jnp.concatenate([halo, s * z], axis=0)

    def lam_of_s(s):
        return lambda_msr(
            positions(s), jnp.asarray(m), N_MASSIVE, key, n_random=N_RANDOM
        )["lambda"]

    def lam_edges(s):
        x = positions(s)
        massive = mst_edges(x[-N_MASSIVE:])[None]
        return jnp.concatenate(
            [massive, jax.vmap(lambda i: mst_edges(x[i]))(subsets)], 0
        )

    lam_check = _derivative_check(lam_of_s, 0.25, 1e-4, lam_edges)
    return ps, q_curve, q_check, lam_check


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #
CW04_TABLE1 = {"uniform": 0.79, r"$r^{-2}$": 0.93}  # 3D0 and 3D2, projected


def _tex(x):
    """A number as mantissa x 10^exponent for a LaTeX label."""
    m, e = f"{x:.1e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def make_figure(q_rows, lam_rows, mst_worst, deriv):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2))

    # (a) Exact Q per draw: JAX (filled) and SciPy (open), CW04 Table 1 anchors.
    ax = axes[0]
    worst_q = max(r[4] for r in q_rows)
    for k, (name, color, qj, qs, _) in enumerate(q_rows):
        xk = k + np.linspace(-0.15, 0.15, qj.size)
        ax.plot(xk, qj, "o", ms=4, color=color, label=name)
        ax.plot(xk, qs, "o", ms=8, mfc="none", mec="k", mew=0.6)
        if name in CW04_TABLE1:
            ax.hlines(
                CW04_TABLE1[name], k - 0.3, k + 0.3, colors="0.4", linestyles="--"
            )
    ax.set_xticks(range(len(q_rows)), [r[0] for r in q_rows])
    ax.set_ylabel(r"$\mathcal{Q}$ (exact MST)")
    ax.text(
        0.97,
        0.05,
        rf"max $|\Delta\mathcal{{Q}}|/\mathcal{{Q}}={_tex(worst_q)}$"
        "\n"
        rf"bound $\gamma_n={_tex(gamma(Q_OPS))}$",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.5,
    )
    panel_label(ax, "(a)")

    # (b) Lambda_MSR vs core scale.
    ax = axes[1]
    cs = np.array([r[0] for r in lam_rows])
    lam = np.array([r[1] for r in lam_rows])
    lam_s = np.array([r[2] for r in lam_rows])
    ax.axhline(1.0, color="0.7", lw=0.8, ls=":")
    ax.errorbar(cs, lam, yerr=lam_s, fmt="s-", color=OI["blue"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"core scale (segregated $\rightarrow$)")
    ax.set_ylabel(r"$\Lambda_{\rm MSR}$ (exact MST)")
    ax.text(
        0.97,
        0.12,
        rf"MST length vs SciPy: ${_tex(mst_worst)}$"
        "\n"
        rf"bound $\gamma_{{{N_MASSIVE + 2}}}={_tex(gamma(N_MASSIVE + 2))}$",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7.5,
    )
    panel_label(ax, "(b)")

    # (c) Q(p) with the AD tangent at p = 0.5.
    ax = axes[2]
    ps, q_curve, qc, lc = deriv
    ax.plot(ps, q_curve, "-", color=OI["purple"])
    q05 = qc["f0"]
    t = np.array([0.35, 0.65])
    ax.plot(t, q05 + qc["ad"] * (t - 0.5), "k--", lw=0.9)
    ax.set_xlabel(r"concentration exponent $p$")
    ax.set_ylabel(r"$\mathcal{Q}(u^p\hat{n})$")
    ax.text(
        0.97,
        0.05,
        rf"$d\mathcal{{Q}}/dp$: AD$-$FD $={_tex(qc['err'])}$"
        "\n"
        rf"(bound ${_tex(qc['bound'])}$)"
        "\n"
        rf"$d\Lambda/ds$: AD$-$FD $={_tex(lc['err'])}$"
        "\n"
        rf"(bound ${_tex(lc['bound'])}$)",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=7,
    )
    panel_label(ax, "(c)")

    fig.tight_layout()
    save_fig(fig, OUTPUT_DIR, "demo_diff_diagnostics")


# --------------------------------------------------------------------------- #
def main():
    print("=" * 78)
    print("EXACT DIFFERENTIABLE STRUCTURE DIAGNOSTICS (B10): Q and Lambda_MSR")
    print("=" * 78)

    q_rows = q_agreement()
    print(f"\n  Q, JAX vs SciPy (N = {N_POINTS}, {N_SEEDS} draws):")
    for name, _, qj, qs, rel in q_rows:
        print(
            f"  {name:>12s}  Q = {qj.mean():.4f} +- {qj.std(ddof=1):.4f}  max rel diff {rel:.2e}"
        )
    q_bound = gamma(Q_OPS)
    q_ok = max(r[4] for r in q_rows) <= q_bound
    means = [r[2].mean() for r in q_rows]
    order_ok = bool(np.all(np.diff(means) > 0))

    lam_rows, mst_worst = lambda_sweep()
    print("\n  Lambda_MSR (exact) vs core scale:")
    for cs, lam, lam_s in lam_rows:
        print(f"  {cs:>6.2f}  {lam:8.3f} +- {lam_s:.3f}")
    mst_ok = mst_worst <= gamma(N_MASSIVE + 2)
    print(
        f"  MST length JAX vs SciPy: max rel diff {mst_worst:.2e} (bound {gamma(N_MASSIVE + 2):.2e})"
    )

    deriv = derivatives()
    _, _, qc, lc = deriv
    for lab, c in (("dQ/dp at p=0.5", qc), ("dLambda/ds at s=0.25", lc)):
        print(
            f"\n  {lab}: AD {c['ad']:.10f}  FD(h/2) {c['fd']:.10f}  Richardson {c['rich']:.10f}"
            f"\n    |AD-FD| {c['err']:.2e}  bound {c['bound']:.2e}  edge sets fixed: {c['edges_fixed']}"
        )
    qd_ok = qc["edges_fixed"] and qc["err"] <= qc["bound"]
    ld_ok = lc["edges_fixed"] and lc["err"] <= lc["bound"]

    make_figure(q_rows, lam_rows, mst_worst, deriv)

    rows = [
        ("Q: JAX = SciPy", q_ok, f"<= {q_bound:.1e}"),
        ("Q ordering clumpy<unif<r^-2", order_ok, "CW04"),
        ("MST length: JAX = SciPy", mst_ok, f"<= {gamma(N_MASSIVE + 2):.1e}"),
        ("dQ/dp: AD vs FD", qd_ok, "trunc + round"),
        ("dLambda/ds: AD vs FD", ld_ok, "trunc + round"),
    ]
    print("\n" + "-" * 78)
    all_ok = True
    for name, ok, gate in rows:
        all_ok &= bool(ok)
        print(f"  {name:<32s} {'PASS' if ok else 'FAIL':>6s} {gate:>16s}")
    print("-" * 78)
    print(f"  saved {OUTPUT_DIR}/demo_diff_diagnostics.{{png,pdf}}")
    print("  B10: ALL PASS" if all_ok else "  B10: FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
