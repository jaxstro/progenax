"""Extended Rung-4 qualification for coupled antithetic expectation estimation.

Covers:
1. Engine A isotropic non-additive observables (``radial_concentration``
   at N=100,000 and direct-sum virial ratio ``Q`` at N=1,000).
2. Engine A anisotropic model (N=100,000, M^2 and 2T/N vs conditional oracle).
3. Engine B isotropic and OM-anisotropic Plummer/EFF models (N=10,000, M^2 and
   2T/N vs deterministic Eddington moment oracle).
"""

import argparse
import json
import resource
import subprocess
import time
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from diagnose_anisotropic_population_moments import THETA as THETA_ANISO
from diagnose_anisotropic_population_moments import model as build_aniso_model
from diagnose_population_moments import THETA as THETA_ISO
from diagnose_population_moments import build_model as build_iso_model

from progenax.diagnostics.segregation import radial_concentration
from progenax.dynamics.virial import compute_virial_ratio

G = 1.0
R = 4
N_BATCHES = 8
THETA_B = jnp.array([0.4, 2.0, 1.0])


def build_engine_b_model(theta, *, r_a_j=None):
    """Plummer halo + EFF core Engine B pair (the retained configuration)."""
    from progenax.cluster.multicomponent import MultiComponentCluster
    from progenax.profiles import EFFProfile, PlummerProfile

    fraction, half_mass_radius, core_scale = theta
    return MultiComponentCluster.from_density_profiles(
        profiles=[
            PlummerProfile(r_h=half_mass_radius),
            EFFProfile(a=core_scale, gamma=5.0, r_t=9.0),
        ],
        mass_fractions=jnp.array([fraction, 1 - fraction]),
        m_j=jnp.array([0.5, 1.0]),
        r_a_j=r_a_j,
    )


def obs_mass_squared(ic):
    """M^2 in squared model mass units."""
    return jnp.sum(ic.masses) ** 2


def obs_kinetic(ic):
    """2T/N in model mass * velocity^2 units."""
    return jnp.mean(ic.masses * jnp.sum(ic.velocities**2, axis=1))


def obs_radial_concentration(ic):
    """Projected radial concentration of stars above a hard mass cut."""
    return radial_concentration(ic.positions, ic.masses, m_cut=2.0)


def obs_virial_ratio(ic):
    """Direct N-body virial ratio Q = T / |W|."""
    return compute_virial_ratio(ic.positions, ic.velocities, ic.masses, G=G)


def _qualify_against_oracle(
    name: str,
    build_fn,
    theta0: jax.Array,
    n_stars: int,
    *,
    ref_draws_per_component: int,
    ref_realizations: int,
    se_gate: float = 0.0025,
    disc_gate: float = 0.01,
    ad_fd_gate: float = 0.003,
) -> dict:
    """Qualify M^2 and 2T/N against ``estimate_mass_squared_and_kinetic``."""
    t_start = time.perf_counter()
    n_dim = int(theta0.size)

    def _make_ref(realizations: int, draws: int):
        def ref_vec(t):
            res = build_fn(
                t, adjoint=diffrax.ForwardMode()
            ).estimate_mass_squared_and_kinetic(
                jax.random.PRNGKey(0),
                n_stars,
                G=G,
                n_realizations=realizations,
                draws_per_component=draws,
            )
            return jnp.array(
                [res["total_mass_squared"], res["twice_kinetic_energy_per_star"]]
            )

        return jax.jit(lambda t: (ref_vec(t), jax.jacfwd(ref_vec)(t)))

    ref_fn = _make_ref(ref_realizations, ref_draws_per_component)
    ref_val, ref_grad = jax.block_until_ready(ref_fn(theta0))
    ref_grad_np = np.asarray(ref_grad)

    fd_draws = min(ref_draws_per_component, 10_000)
    ref_fd_fn = (
        ref_fn
        if (ref_realizations == 1 and ref_draws_per_component == fd_draws)
        else _make_ref(1, fd_draws)
    )
    _, ref_ad_1 = jax.block_until_ready(ref_fd_fn(theta0))
    ref_ad_1_np = np.asarray(ref_ad_1)
    h = 1e-4
    ref_fd = np.asarray(
        jnp.stack(
            [
                (ref_fd_fn(theta0 + h * e)[0] - ref_fd_fn(theta0 - h * e)[0]) / (2 * h)
                for e in jnp.eye(n_dim)
            ],
            axis=1,
        )
    )

    scale = np.abs(np.asarray(theta0))[None, :] / np.abs(np.asarray(ref_val))[:, None]
    zero_mask = (np.abs(ref_grad_np) * scale) <= 1e-8
    ref_err = np.abs(ref_ad_1_np - ref_fd)
    ref_ad_fd_ok = np.where(
        zero_mask,
        ref_err * scale <= 1e-8,
        np.isclose(ref_ad_1_np, ref_fd, rtol=ad_fd_gate, atol=1e-8),
    )

    prepare = eqx.filter_jit(
        lambda t, d: eqx.filter_jvp(
            lambda x: build_fn(x, adjoint=diffrax.ForwardMode()), (t,), (d,)
        )
    )
    prepared = [
        jax.block_until_ready(prepare(theta0, jnp.eye(n_dim)[d])) for d in range(n_dim)
    ]

    sample = eqx.filter_jit(
        lambda m, d, k: eqx.filter_jvp(
            lambda cur: jnp.stack(
                [
                    cur.estimate_expectation(
                        obs_mass_squared, k, n_stars, G=G, n_realizations=R
                    ),
                    cur.estimate_expectation(
                        obs_kinetic, k, n_stars, G=G, n_realizations=R
                    ),
                ]
            ),
            (m,),
            (d,),
        )
    )

    batches_val = []
    batches_grad = []
    for seed in range(1, N_BATCHES + 1):
        key = jax.random.PRNGKey(seed)
        cols = []
        vals = None
        for d in range(n_dim):
            mod, mod_dot = prepared[d]
            val, col = jax.block_until_ready(sample(mod, mod_dot, key))
            vals = np.asarray(val)
            cols.append(np.asarray(col))
        batches_val.append(vals)
        batches_grad.append(np.stack(cols, axis=1))

    arr_grad = np.asarray(batches_grad)
    mean_grad = arr_grad.mean(axis=0)
    se_grad = arr_grad.std(axis=0, ddof=1) / np.sqrt(N_BATCHES)
    disc = np.abs(mean_grad - ref_grad_np)

    def rev_obj(t, w):
        cur = build_fn(t, adjoint=None)
        est = jnp.stack(
            [
                cur.estimate_expectation(
                    obs_mass_squared,
                    jax.random.PRNGKey(1),
                    n_stars,
                    G=G,
                    n_realizations=R,
                ),
                cur.estimate_expectation(
                    obs_kinetic, jax.random.PRNGKey(1), n_stars, G=G, n_realizations=R
                ),
            ]
        )
        return est @ w

    rev_fn = jax.jit(jax.grad(rev_obj))
    rev_grad = np.asarray(
        jnp.stack(
            [jax.block_until_ready(rev_fn(theta0, jnp.eye(2)[i])) for i in range(2)],
            axis=0,
        )
    )
    fwd_rev_ok = np.where(
        zero_mask,
        np.abs(rev_grad - arr_grad[0]) * scale <= 1e-8,
        np.isclose(rev_grad, arr_grad[0], rtol=ad_fd_gate, atol=1e-8),
    )

    rel_se = np.where(zero_mask, 0.0, se_grad / np.maximum(np.abs(ref_grad_np), 1e-30))
    rel_disc = np.where(zero_mask, 0.0, disc / np.maximum(np.abs(ref_grad_np), 1e-30))
    stat_pass = np.where(
        zero_mask,
        np.maximum(np.abs(arr_grad).max(axis=0), ref_err) * scale <= 1e-8,
        (rel_disc <= disc_gate)
        & (rel_se <= se_gate)
        & (disc <= 3.0 * se_grad + ref_err + 1e-8),
    )

    passed = bool(ref_ad_fd_ok.all() and fwd_rev_ok.all() and stat_pass.all())
    elapsed = time.perf_counter() - t_start
    print(f"completed {name}: all_pass={passed} ({elapsed:.1f}s)", flush=True)
    return {
        "name": name,
        "n_stars": n_stars,
        "theta": np.asarray(theta0).tolist(),
        "reference_values": np.asarray(ref_val).tolist(),
        "reference_derivatives": ref_grad_np.tolist(),
        "derivative_mean": mean_grad.tolist(),
        "standard_error": se_grad.tolist(),
        "relative_standard_error": rel_se.tolist(),
        "relative_discrepancy": rel_disc.tolist(),
        "ref_ad_fd_pass": ref_ad_fd_ok.tolist(),
        "reverse_forward_pass": fwd_rev_ok.tolist(),
        "statistical_pass": stat_pass.tolist(),
        "all_pass": passed,
        "elapsed_seconds": elapsed,
    }


def _qualify_non_additive(
    name: str, obs_fn, n_stars: int, fd_step: float = 0.01
) -> dict:
    """Qualify non-additive scalar observable (jacfwd/jacrev, 8-batch SE, AD vs FD)."""
    t_start = time.perf_counter()
    theta0 = THETA_ISO
    n_dim = int(theta0.size)

    prepare = eqx.filter_jit(
        lambda t, d: eqx.filter_jvp(
            lambda x: build_iso_model(
                x, adjoint=diffrax.ForwardMode(), fit_tol=1e-10, n_iter=60
            ),
            (t,),
            (d,),
        )
    )
    prepare_primal = eqx.filter_jit(
        lambda t: build_iso_model(t, adjoint=None, fit_tol=1e-10, n_iter=60)
    )
    prepared = [
        jax.block_until_ready(prepare(theta0, jnp.eye(n_dim)[d])) for d in range(n_dim)
    ]
    fd_models = [
        (
            jax.block_until_ready(prepare_primal(theta0 + fd_step * jnp.eye(n_dim)[d])),
            jax.block_until_ready(prepare_primal(theta0 - fd_step * jnp.eye(n_dim)[d])),
        )
        for d in range(n_dim)
    ]

    sample = eqx.filter_jit(
        lambda m, d, k: eqx.filter_jvp(
            lambda cur: cur.estimate_expectation(
                obs_fn, k, n_stars, G=G, n_realizations=R
            ),
            (m,),
            (d,),
        )
    )
    eval_primal = eqx.filter_jit(
        lambda m, k: m.estimate_expectation(obs_fn, k, n_stars, G=G, n_realizations=R)
    )

    batches_val = []
    batches_grad = []
    batches_fd = []
    for seed in range(1, N_BATCHES + 1):
        key = jax.random.PRNGKey(seed)
        cols = []
        val_scalar = None
        for d in range(n_dim):
            mod, mod_dot = prepared[d]
            v, col = jax.block_until_ready(sample(mod, mod_dot, key))
            val_scalar = float(v)
            cols.append(float(col))
        batches_val.append(val_scalar)
        batches_grad.append(cols)

        fd_cols = []
        for d in range(n_dim):
            mp, mm = fd_models[d]
            vp = float(
                jax.block_until_ready(eval_primal(mp, jax.random.fold_in(key, 10 + d)))
            )
            vm = float(
                jax.block_until_ready(eval_primal(mm, jax.random.fold_in(key, 20 + d)))
            )
            fd_cols.append((vp - vm) / (2.0 * fd_step))
        batches_fd.append(fd_cols)

    arr_val = np.asarray(batches_val)
    arr_grad = np.asarray(batches_grad)
    arr_fd = np.asarray(batches_fd)
    mean_val = float(arr_val.mean())
    se_val = float(arr_val.std(ddof=1) / np.sqrt(N_BATCHES))
    mean_grad = arr_grad.mean(axis=0)
    se_grad = arr_grad.std(axis=0, ddof=1) / np.sqrt(N_BATCHES)
    mean_fd = arr_fd.mean(axis=0)
    se_fd = arr_fd.std(axis=0, ddof=1) / np.sqrt(N_BATCHES)

    rev_grad_fn = jax.jit(
        jax.grad(
            lambda t: build_iso_model(
                t, adjoint=None, fit_tol=1e-10, n_iter=60
            ).estimate_expectation(
                obs_fn, jax.random.PRNGKey(1), n_stars, G=G, n_realizations=R
            )
        )
    )
    rev_grad = np.asarray(jax.block_until_ready(rev_grad_fn(theta0)))
    fwd_rev_ok = np.isclose(rev_grad, arr_grad[0], rtol=0.003, atol=1e-10)
    ad_fd_consistent = (
        np.abs(mean_grad - mean_fd) <= 3.0 * np.sqrt(se_grad**2 + se_fd**2) + 1e-3
    )

    passed = bool(
        fwd_rev_ok.all() and ad_fd_consistent.all() and np.all(np.isfinite(mean_grad))
    )
    elapsed = time.perf_counter() - t_start
    print(f"completed {name}: all_pass={passed} ({elapsed:.1f}s)", flush=True)
    return {
        "name": name,
        "n_stars": n_stars,
        "value_mean": mean_val,
        "value_se": se_val,
        "derivative_mean": mean_grad.tolist(),
        "derivative_se": se_grad.tolist(),
        "fd_mean": mean_fd.tolist(),
        "fd_se": se_fd.tolist(),
        "reverse_forward_pass": fwd_rev_ok.tolist(),
        "ad_fd_consistent": ad_fd_consistent.tolist(),
        "all_pass": passed,
        "elapsed_seconds": elapsed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Retain existing exposure: {args.output}")
    assert jax.config.jax_enable_x64

    report = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "non_additive": [],
        "domains": [],
    }

    def save():
        report["process_high_water_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    for args_na in (
        ("engine_a_iso_radial_concentration", obs_radial_concentration, 100_000),
        ("engine_a_iso_virial_ratio_direct", obs_virial_ratio, 1_000),
    ):
        report["non_additive"].append(_qualify_non_additive(*args_na))
        save()

    for args_dom in (
        (
            "engine_a_anisotropic",
            lambda t, adjoint: build_aniso_model(t, adjoint=adjoint),
            THETA_ANISO,
            100_000,
            dict(ref_draws_per_component=25_000, ref_realizations=4),
        ),
        (
            "engine_b_isotropic",
            lambda t, adjoint: build_engine_b_model(t, r_a_j=None),
            THETA_B,
            10_000,
            dict(ref_draws_per_component=1, ref_realizations=1),
        ),
        (
            "engine_b_anisotropic",
            lambda t, adjoint: build_engine_b_model(t, r_a_j=jnp.array([3.0, jnp.inf])),
            THETA_B,
            10_000,
            dict(ref_draws_per_component=1, ref_realizations=1),
        ),
    ):
        name, build_fn, theta0, n_stars, kwargs = args_dom
        report["domains"].append(
            _qualify_against_oracle(name, build_fn, theta0, n_stars, **kwargs)
        )
        save()

    report["all_pass"] = all(
        r["all_pass"] for r in report["non_additive"] + report["domains"]
    )
    save()
    print(
        json.dumps(
            {k: report[k] for k in ("all_pass", "process_high_water_rss_bytes")},
            indent=2,
        )
    )
    if not report["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
