"""P3 qualification of the production expectation estimator (fix plan rev 1, sec. E).

Tests ``progenax.cluster.rqmc_expectation_and_gradient`` (pathwise + label
replacement + RQMC across realizations; control variates off, the default) on
catalogues of N = 64 stars, the Fig 4b configuration, in four equilibrium domains:

    engine_a_isotropic    two-component LIMEPY (Fig 4b model), theta = (a, r_c)
    engine_a_anisotropic  the same with r_a/r_c = 5 for both components
    engine_b_isotropic    Plummer halo + EFF core, theta = (f_halo, r_h, a_core)
    engine_b_anisotropic  the same with Osipkov-Merritt r_a = 3 for the halo

Value and gradient references
-----------------------------
mean r^2, 2T, W and the mass-weighted <r^2> have exact finite-N expectations that
use only the component mass profiles (``scripts/expectation_references.py``):
no star is drawn and no distribution function is evaluated, so they do not share
the estimator's random-variate maps. Their theta-derivatives are forward-mode AD
of those integrals. 2T/|W| has no such expectation; its derivative reference is a
central finite difference of the estimator's own value with common random numbers
(the same scramblings at theta +- h), Richardson-extrapolated from h and h/2.

Criteria (frozen before the run)
--------------------------------
1. References: radial panel doubling changes each value by <= 1e-9 (relative);
   reference AD agrees with a central difference of the reference to 1e-6.
2. Unbiasedness: every value and gradient cell has |t| <= t_crit, where
   t = (estimate - reference) / SE with SE from R independent scramblings and
   t_crit the Student-t quantile with R - 1 degrees of freedom at two-sided
   family-wise alpha = 0.01, Bonferroni-split over all cells of the run.
   For 2T/|W| the test is paired: per scrambling, AD minus the Richardson FD.
3. Power: t_crit * SE <= 1% of |reference| in every cell with an exact nonzero
   reference, and in the 2T/|W| cells of the continuous parameters, so a 1% bias
   could not pass criterion 2. Not gated (detectable bias reported instead): the
   2T/|W| derivative in the number-fraction parameter theta0, whose
   common-random-number difference carries a 1/h variance from label flips
   (pilot: per-scrambling scatter 0.056 at h = 3% of theta0 against a derivative
   of -0.007), and derivatives that vanish by symmetry. The label term itself is
   tested with full power on the pair observable W and the ratio observable
   mass-weighted <r^2>, both with exact references.
4. Finite-difference truncation (2T/|W|): |mean(D_h - D_{h/2})| <= SE of the
   paired difference; h is chosen per parameter by a pilot (``--pilot``) that
   measures the FD scatter and the truncation estimate over h.
"""

# ruff: noqa: E402
import argparse
import json
import subprocess
import time
import zlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import diffrax
import jax.numpy as jnp
import numpy as np
from expectation_references import reference_values
from jaxstro.units import STELLAR
from scipy import stats

from progenax.cluster import MultiComponentCluster, rqmc_expectation_and_gradient
from progenax.profiles import EFFProfile, PlummerProfile

N = 64
LEVEL = 6
N_PROBES = 32
ALPHA = 0.01
EXACT = ("mean_r2", "twice_kinetic", "potential_energy", "mass_weighted_r2")


def engine_a(ra_hat=None):
    def build(th, adjoint=None):
        return MultiComponentCluster.from_components(
            alpha_j=jnp.stack([th[0], 1.0 - th[0]]),
            w_j=jnp.array([1.0, 0.9]),
            m_j=jnp.array([1.0, 2.0]),
            W0=5.0,
            g=1.0,
            r_c=th[1],
            ra_hat_j=None if ra_hat is None else jnp.array([ra_hat, ra_hat]),
            adjoint=adjoint,
        )

    return build


def engine_b(r_a_halo=None):
    def build(th, adjoint=None):
        return MultiComponentCluster.from_density_profiles(
            profiles=[
                PlummerProfile(r_h=th[1]),
                EFFProfile(a=th[2], gamma=5.0, r_t=9.0),
            ],
            mass_fractions=jnp.stack([th[0], 1.0 - th[0]]),
            m_j=jnp.array([0.5, 1.0]),
            r_a_j=None if r_a_halo is None else jnp.array([r_a_halo, jnp.inf]),
        )

    return build


DOMAINS = {
    "engine_a_isotropic": (engine_a(), jnp.array([0.6, 1.0]), STELLAR.G),
    "engine_a_anisotropic": (engine_a(5.0), jnp.array([0.6, 1.0]), STELLAR.G),
    "engine_b_isotropic": (engine_b(), jnp.array([0.4, 2.0, 1.0]), 1.0),
    "engine_b_anisotropic": (engine_b(3.0), jnp.array([0.4, 2.0, 1.0]), 1.0),
}


def observables(G):
    eye = jnp.eye(N)

    def mean_r2(ic):
        return jnp.mean(jnp.sum(ic.positions**2, axis=1))

    def potential_energy(ic):
        d = ic.positions[:, None] - ic.positions[None]
        r = jnp.sqrt(jnp.sum(d**2, -1) + eye)
        pair = ic.masses[:, None] * ic.masses[None] / r
        return -0.5 * G * jnp.sum(jnp.where(eye > 0, 0.0, pair))

    def twice_kinetic(ic):
        return jnp.sum(ic.masses * jnp.sum(ic.velocities**2, axis=1))

    def mass_weighted_r2(ic):
        r2 = jnp.sum(ic.positions**2, axis=1)
        return jnp.sum(ic.masses * r2) / jnp.sum(ic.masses)

    def virial_ratio(ic):
        return twice_kinetic(ic) / jnp.abs(potential_energy(ic))

    return {
        "mean_r2": mean_r2,
        "twice_kinetic": twice_kinetic,
        "potential_energy": potential_energy,
        "mass_weighted_r2": mass_weighted_r2,
        "virial_ratio": virial_ratio,
    }


def estimate(build, th, obs, key, G, replicates):
    v, g = rqmc_expectation_and_gradient(
        build,
        th,
        obs,
        key,
        N,
        G,
        level=LEVEL,
        replicates=replicates,
        n_probes=N_PROBES,
    )
    return (
        np.asarray(v.replicate_means),  # (R,)
        np.asarray(g.replicate_means),  # (R, n_theta)
    )


def check_references(build, th, G):
    fwd = lambda t: build(t, adjoint=diffrax.ForwardMode())  # noqa: E731
    ref = lambda t, n: jnp.stack(  # noqa: E731
        [reference_values(fwd(t), N, G, n)[k] for k in EXACT]
    )
    v64, v128 = ref(th, 64), ref(th, 128)
    jac = jax.jacfwd(lambda t: ref(t, 64))(th)
    h = 1e-5 * jnp.maximum(jnp.abs(th), 1.0)
    fd = jnp.stack(
        [
            (ref(th + h[i] * e, 64) - ref(th - h[i] * e, 64)) / (2 * h[i])
            for i, e in enumerate(jnp.eye(th.size))
        ],
        axis=1,
    )
    nz = jnp.abs(jac) > 1e-12 * jnp.abs(v64)[:, None]
    ad_fd = jnp.where(nz, jnp.abs(jac / jnp.where(nz, fd, 1.0) - 1.0), 0.0)
    return dict(
        values=np.asarray(v64).tolist(),
        jacobian=np.asarray(jac).tolist(),
        panel_doubling=np.asarray(jnp.abs(v64 / v128 - 1)).tolist(),
        ad_fd=np.asarray(ad_fd).tolist(),
        passed=bool(
            jnp.all(jnp.abs(v64 / v128 - 1) <= 1e-9) and jnp.all(ad_fd <= 1e-6)
        ),
    )


def fd_columns(build, th, obs, key, G, replicates, steps):
    """Per-replicate central differences at each step, common random numbers."""
    out = {}
    for i in range(th.size):
        e = jnp.eye(th.size)[i]
        for h in steps[i]:
            vp, _ = estimate(build, th + h * e, obs, key, G, replicates)
            vm, _ = estimate(build, th - h * e, obs, key, G, replicates)
            out[(i, h)] = (vp - vm) / (2 * h)
    return out


def pilot(args):
    """FD scatter and truncation of 2T/|W| over h, for the label-moving parameter.

    Only the number-fraction parameters (theta0: a in Engine A, f_halo in Engine
    B) move component labels at fixed uniforms, so only their common-random-number
    differences carry a 1/h variance from label flips. The other parameters move
    continuous maps only; their step is set by truncation alone.
    """
    report = {}
    rel = [3e-2, 1e-2, 3e-3, 1e-3, 3e-4]
    for name in ("engine_a_isotropic", "engine_b_isotropic"):
        build, th, G = DOMAINS[name]
        obs = observables(G)["virial_ratio"]
        key = jax.random.PRNGKey(7)
        steps = [r * float(jnp.abs(th[0])) for r in rel]
        cols = fd_columns(
            build,
            th,
            obs,
            key,
            G,
            args.replicates,
            {0: steps, **{j: [] for j in range(1, th.size)}},
        )
        rows = [
            dict(
                h_relative=r,
                h=h,
                mean=float(cols[(0, h)].mean()),
                sd=float(cols[(0, h)].std(ddof=1)),
            )
            for r, h in zip(rel, steps)
        ]
        report[name] = rows
        print(name, json.dumps(rows), flush=True)
    return report


def qualify(args, steps_rel):
    results = {}
    cells = []
    # Per-domain checkpoints: a crash or restart loses at most the domain in flight.
    # A checkpoint is reused only if it was written at the same commit and settings.
    ckpt_dir = args.output.with_suffix(".partial")
    ckpt_dir.mkdir(exist_ok=True)
    for name, (build, th, G) in DOMAINS.items():
        ckpt = ckpt_dir / f"{name}.json"
        if ckpt.exists():
            saved = json.loads(ckpt.read_text())
            if saved["key"] == args.checkpoint_key:
                results[name] = saved["rec"]
                cells.extend(
                    (c[0], c[1], c[2], np.asarray(c[3]), c[4], c[5])
                    for c in saved["cells"]
                )
                print(name, "loaded from checkpoint", flush=True)
                continue
        n_before = len(cells)
        t0 = time.perf_counter()
        obs_all = observables(G)
        refs = check_references(build, th, G)
        rec = dict(theta=np.asarray(th).tolist(), G=G, references=refs, observables={})
        model = build(th, adjoint=diffrax.ForwardMode())
        exact = reference_values(model, N, G, 64)
        exact_grad = np.asarray(refs["jacobian"])
        for k, oname in enumerate(EXACT + ("virial_ratio",)):
            if oname == "mass_weighted_r2" and model.m_j.shape[0] != 2:
                continue
            key = jax.random.fold_in(
                jax.random.PRNGKey(2026), zlib.crc32((name + oname).encode()) % 2**31
            )
            v, g = estimate(build, th, obs_all[oname], key, G, args.replicates)
            R = v.shape[0]
            o = dict(value_replicates=v.tolist(), gradient_replicates=g.tolist())
            if oname in EXACT:
                ref_v = float(exact[oname])
                ref_g = exact_grad[EXACT.index(oname)]
                o.update(reference_value=ref_v, reference_gradient=ref_g.tolist())
                cells.append((name, oname, "value", v - ref_v, ref_v, ref_v != 0))
                for i in range(th.size):
                    cells.append(
                        (
                            name,
                            oname,
                            f"d/dtheta{i}",
                            g[:, i] - ref_g[i],
                            ref_g[i],
                            ref_g[i] != 0,
                        )
                    )
            else:
                hs = [
                    steps_rel[name][i] * float(jnp.abs(th[i])) for i in range(th.size)
                ]
                cols = fd_columns(
                    build,
                    th,
                    obs_all[oname],
                    key,
                    G,
                    args.replicates,
                    {i: [hs[i], hs[i] / 2] for i in range(th.size)},
                )
                trunc = []
                for i in range(th.size):
                    d1, d2 = cols[(i, hs[i])], cols[(i, hs[i] / 2)]
                    rich = (4 * d2 - d1) / 3
                    diff = g[:, i] - rich
                    se = diff.std(ddof=1) / np.sqrt(R)
                    trunc.append(
                        dict(
                            h=hs[i],
                            truncation=float(abs((d1 - d2).mean())),
                            se=float(se),
                            passed=bool(abs((d1 - d2).mean()) <= se),
                        )
                    )
                    gmean = float(g[:, i].mean())
                    # Power is gated only where the FD reference can carry it: not
                    # for theta0 (labels flip at fixed uniforms, so the CRN
                    # difference has a 1/h variance), nor for derivatives that
                    # vanish by symmetry (|d| < 1e-8 |value|, e.g. 2T/|W| in r_c).
                    gated = i != 0 and abs(gmean) > 1e-8 * abs(float(v.mean()))
                    cells.append((name, oname, f"d/dtheta{i}", diff, gmean, gated))
                o.update(fd_truncation=trunc)
            rec["observables"][oname] = o
            print(name, oname, f"{time.perf_counter() - t0:.0f}s", flush=True)
        rec["seconds"] = time.perf_counter() - t0
        results[name] = rec
        mine = [
            [c[0], c[1], c[2], np.asarray(c[3]).tolist(), float(c[4]), bool(c[5])]
            for c in cells[n_before:]
        ]
        ckpt.write_text(
            json.dumps(dict(key=args.checkpoint_key, rec=rec, cells=mine)) + "\n"
        )

    n_cells = len(cells)
    R = args.replicates
    t_crit = float(stats.t.ppf(1 - ALPHA / (2 * n_cells), R - 1))
    table = []
    for name, oname, what, x, scale, gated in cells:
        se = float(x.std(ddof=1) / np.sqrt(R))
        t = float(x.mean() / se) if se > 0 else 0.0
        power = (not gated) or t_crit * se <= 0.01 * abs(scale)
        table.append(
            dict(
                domain=name,
                observable=oname,
                cell=what,
                mean_difference=float(x.mean()),
                se=se,
                t=t,
                unbiased_pass=abs(t) <= t_crit,
                detectable_relative_bias=(t_crit * se / abs(scale)) if scale else None,
                power_gated=bool(gated),
                power_pass=bool(power),
            )
        )
    return results, table, t_crit, n_cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=64)
    p.add_argument("--pilot", action="store_true")
    p.add_argument(
        "--steps", type=Path, help="JSON: domain -> relative h per parameter"
    )
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    assert jax.config.jax_enable_x64
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "src"], text=True
    ).strip()
    head = dict(
        progenax_sha=sha,
        src_dirty=bool(dirty),
        n_stars=N,
        level=LEVEL,
        n_probes=N_PROBES,
        replicates=args.replicates,
        alpha_family=ALPHA,
    )
    args.checkpoint_key = dict(
        progenax_sha=sha,
        src_dirty=bool(dirty),
        replicates=args.replicates,
        steps=None if args.steps is None else json.loads(args.steps.read_text()),
    )
    if args.pilot:
        out = dict(head, pilot=pilot(args))
    else:
        steps = json.loads(args.steps.read_text())
        results, table, t_crit, n_cells = qualify(args, steps)
        out = dict(
            head,
            steps_relative=steps,
            t_crit=t_crit,
            n_cells=n_cells,
            domains=results,
            cells=table,
            references_pass=all(r["references"]["passed"] for r in results.values()),
            unbiased_pass=all(c["unbiased_pass"] for c in table),
            power_pass=all(c["power_pass"] for c in table),
            truncation_pass=all(
                t["passed"]
                for r in results.values()
                for o in r["observables"].values()
                for t in o.get("fd_truncation", [])
            ),
        )
        out["all_pass"] = all(
            out[k]
            for k in (
                "references_pass",
                "unbiased_pass",
                "power_pass",
                "truncation_pass",
            )
        )
    args.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k.endswith("pass")}), flush=True)


if __name__ == "__main__":
    main()
