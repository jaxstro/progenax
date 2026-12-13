"""P3 revision-2 addendum: corrected reference-error gate for the four Engine B
continuous-parameter 2T/|W| cells (paper repo
reviews/2026-12-12-p3-qualification-rev2-preregistration.md, addendum 2026-12-13).

Finite differences at h, h/2, h/4, h/8 on the revision-2 scramblings (first 64,
same keys); AD replicates from the revision-2 receipt. R2 = Rich(h/2, h/4),
R3 = Rich(h/4, h/8); criterion 4: |mean(R2 - R3)|/15 <= SE(g - R3); criterion 2:
|t| <= t_crit (revision-2 value) with t from g - R3.
"""

# ruff: noqa: E402
import argparse
import json
import subprocess
import zlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import qualify_expectation_estimator as q

CELLS = [(d, i) for d in ("engine_b_isotropic", "engine_b_anisotropic") for i in (1, 2)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rec = json.loads(args.receipt.read_text())
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    t_crit = rec["t_crit"][str(q.R_FD)]
    steps = rec["steps_relative"]
    out = dict(
        progenax_sha=sha, receipt_sha=rec["progenax_sha"], t_crit=t_crit, cells=[]
    )
    for name, i in CELLS:
        build, th, G = q.DOMAINS[name]
        obs = q.observables(G)["virial_ratio"]
        key = jax.random.fold_in(
            jax.random.PRNGKey(2026),
            zlib.crc32((name + "virial_ratio").encode()) % 2**31,
        )
        h = steps[name][i] * float(jnp.abs(th[i]))
        cols = q.fd_columns(
            build,
            th,
            obs,
            key,
            G,
            q.R_FD,
            {j: ([h, h / 2, h / 4, h / 8] if j == i else []) for j in range(th.size)},
        )
        d1, d2, d4, d8 = (cols[(i, h / k)] for k in (1, 2, 4, 8))
        r1, r2, r3 = (4 * d2 - d1) / 3, (4 * d4 - d2) / 3, (4 * d8 - d4) / 3
        g = np.asarray(
            rec["domains"][name]["observables"]["virial_ratio"]["gradient_replicates"]
        )[: q.R_FD, i]
        old = next(
            t
            for t in rec["domains"][name]["observables"]["virial_ratio"][
                "fd_truncation"
            ]
            if t["parameter"] == i
        )
        r12 = float(abs((r1 - r2).mean()))
        diff = g - r3
        se = float(diff.std(ddof=1) / np.sqrt(q.R_FD))
        t = float(diff.mean() / se)
        err_r3 = float(abs((r2 - r3).mean())) / 15.0
        cell = dict(
            domain=name,
            parameter=i,
            h=h,
            consistency=abs(r12 / old["richardson_residual"] - 1.0),
            R1_minus_R2=r12,
            R2_minus_R3=float(abs((r2 - r3).mean())),
            reference_error_R3=err_r3,
            se=se,
            t=t,
            derivative=float(g.mean()),
            reference_error_pass=bool(err_r3 <= se),
            unbiased_pass=bool(abs(t) <= t_crit),
        )
        out["cells"].append(cell)
        print(json.dumps(cell), flush=True)
    out["consistency_pass"] = all(c["consistency"] <= 1e-12 for c in out["cells"])
    out["all_pass"] = out["consistency_pass"] and all(
        c["reference_error_pass"] and c["unbiased_pass"] for c in out["cells"]
    )
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("consistency_pass", "all_pass")}))


if __name__ == "__main__":
    main()
