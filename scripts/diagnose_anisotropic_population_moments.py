"""Approved anisotropic Engine A reference gate and four-realization pilot."""

import hashlib
import json
import subprocess
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
from diagnose_population_moments import timed

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.sampling import _estimate_population_moments
from progenax.imf.smooth import Maschberger

OUT = Path(
    "docs/reviews/plummer-om-artifacts/population-moment-anisotropic-mapped-pilot-exact.json"
)
THETA = jnp.array([2.3, 0.4, 5.0, 10.0])


def model(t, *, adjoint=diffrax.ForwardMode()):
    alpha, delta, w0, ra = t
    return MultiComponentCluster.from_imf(
        Maschberger(alpha=alpha, m_min=0.1, m_max=20.0),
        4,
        w0,
        g=1.0,
        delta=delta,
        m_range=(0.1, 20.0),
        r_a=ra,
        eta=0.0,
        fit_tol=1e-10,
        n_iter=60,
        adjoint=adjoint,
    )


def reference(t):
    """Mean squared speed of a 100,000-star population from the solve's states.

    q_j = w_j^2 tau_j / nu_j is exact to the ODE tolerance (the anisotropic
    kinetic source is the speed-angle quadrature of the DF); independent of the
    speed-CDF table used by the sampler.
    """
    m = model(t)
    sol = m.solution
    q = m.w_j**2 * sol.tau_j / sol.nu_j
    pi = m.N_frac_j / jnp.sum(m.N_frac_j)
    mean_mass = pi @ m.m_j
    return jnp.sum(pi * q * (m.m_j + 99999 * mean_mass)) / (
        9 * m.r_c * m.mu_tot
    ), m.residual


def main():
    assert jax.config.jax_enable_x64
    if OUT.exists():
        raise FileExistsError(OUT)
    record = dict(
        status="references running",
        revision=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol=dict(
            theta=THETA.tolist(),
            g=1.0,
            eta=0.0,
            fit_tol=1e-10,
            n_iter=60,
            target_stars=100000,
            draws_per_component=25000,
            realizations=4,
            seed=0,
            fd_steps=[1e-4, 1e-5],
            relative_gate=0.003,
            reference="kinetic and mass ODE states of the coupled solve; independent of speed-CDF table",
            scope="diagnostic pilot; no stochastic precision verdict",
        ),
        references=[],
    )

    def save():
        OUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")

    save()
    fn = lambda t: reference(t)[0]
    evaluate = jax.jit(lambda t, e: jax.jvp(fn, (t,), (e,)))
    columns, durations = [], []
    for direction in jnp.eye(4):
        (value, column), seconds = timed(
            "reference direction", lambda: evaluate(THETA, direction)
        )
        columns.append(column)
        durations.append(seconds)
    derivative = jnp.stack(columns)
    residual = jax.jit(lambda t: model(t).residual)(THETA)
    record["references"].append(
        dict(
            value=float(value),
            residual=float(residual),
            derivative=derivative.tolist(),
            seconds=sum(durations),
        )
    )
    save()
    fn = jax.jit(fn)
    errors = []
    for h in [1e-4, 1e-5]:
        fd = jnp.stack(
            [(fn(THETA + h * e) - fn(THETA - h * e)) / (2 * h) for e in jnp.eye(4)]
        )
        record[f"fd_{h}"] = fd.tolist()
        errors.append(abs(np.array(fd) - np.array(derivative)))
        save()
    error = np.maximum.reduce(errors)
    record["relative_reference_error"] = (error / abs(np.array(derivative))).tolist()
    record["reference_pass"] = bool(np.all(error <= 0.003 * abs(np.array(derivative))))
    record["fit_pass"] = all(x["residual"] <= 1e-10 for x in record["references"])
    if not (record["reference_pass"] and record["fit_pass"]):
        record["status"] = "reference gate failed; sampling not started"
        save()
        return
    jax.clear_caches()

    def sample(t, key):
        return _estimate_population_moments(model(t), key, 100000, 1.0, 1, 25000)[
            "mean_speed_squared"
        ]

    evaluate = jax.jit(lambda t, e, k: jax.jvp(lambda tt: sample(tt, k), (t,), (e,)))
    record["pilot"] = []
    record["status"] = "pilot running"
    for key in jax.random.split(jax.random.PRNGKey(0), 4):
        columns = []
        times = []
        for e in jnp.eye(4):
            (value, d), seconds = timed(
                "pilot direction", lambda: evaluate(THETA, e, key)
            )
            columns.append(float(d))
            times.append(seconds)
        record["pilot"].append(
            dict(value=float(value), derivative=columns, seconds=times)
        )
        save()
    record["status"] = "pilot completed; precision unqualified"
    save()


if __name__ == "__main__":
    main()
