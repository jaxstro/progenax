"""Fit DifferentiableBinaryModel.moe2017 to the stellar-companion law.

Target: StellarCompanionJoint (Moe & Di Stefano 2017 from 0.8 Msun; Duchene & Kraus
2013 below; companions m2 >= 0.08 Msun). 60 primary masses log-spaced on
0.085-28 Msun (28 Msun: Moe & Di Stefano's O-star evaluation mass; the model holds
its statistics above it).

Step 1: gamma(m) = c + d log10 m minimises the mean KL divergence from the law's
period-integrated p(q | M1) (equivalently maximises the expected log-likelihood).
Step 2: with gamma fixed, logit MF(m) = a + b log10 m + c' log10^2 m minimises the
squared error of f_b(m) = MF(m) S(m) against the law's companion probability.

Run: uv run python scripts/fit_differentiable_binary.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares, minimize

jax.config.update("jax_enable_x64", True)

from progenax.imf.binary import (  # noqa: E402
    MassDependentBinaryFraction,
    StellarCompanionMassRatio,
)
from progenax.imf.differentiable_binary import (  # noqa: E402
    DifferentiableBinaryFraction,
    DifferentiableBinaryModel,
)


def main():
    masses = np.exp(np.linspace(np.log(0.085), np.log(28.0), 60))
    law = StellarCompanionMassRatio()
    t = np.linspace(0.0, 1.0, 801)
    Q, P = [], []
    for m in masses:
        lo = max(0.1, 0.08 / m)
        q = lo + (1.0 - lo) * t
        p = np.array(law.pdf_given_primary(jnp.asarray(q), m))
        Q.append(q)
        P.append(p / np.trapezoid(p, q))
    Q, P = jnp.asarray(np.array(Q)), jnp.asarray(np.array(P))
    f_target = MassDependentBinaryFraction()(jnp.asarray(masses))
    m1 = jnp.asarray(masses)

    def model(th_g, th_f=(0.0, 0.0, 0.0)):
        return DifferentiableBinaryModel(
            binary_fraction=DifferentiableBinaryFraction(*th_f),
            gamma_intercept=th_g[0],
            gamma_slope=th_g[1],
        )

    def neg_loglike(th_g):
        mod = model(th_g)
        g = mod._gamma(m1)[:, None]
        e = g + 1.0
        lo = Q[:, :1]
        # normalised q^g on [lo, 1]: Z = (1 - lo^e)/e
        log_p = g * jnp.log(Q) - jnp.log((1.0 - lo**e) / e)
        return -jnp.mean(jnp.trapezoid(P * log_p, Q, axis=1))

    vg = jax.jit(jax.value_and_grad(neg_loglike))
    r = minimize(
        lambda th: tuple(map(np.asarray, vg(jnp.asarray(th)))),
        np.array([0.1, 0.1]),
        jac=True,
        method="BFGS",
        options=dict(gtol=1e-12),
    )
    th_g = r.x

    def resid(th_f):
        return model(th_g, th_f).binary_probability(m1) - f_target

    rj = jax.jit(lambda a: resid(tuple(a)))
    jj = jax.jit(jax.jacfwd(lambda a: resid(tuple(a))))
    th_f = least_squares(
        lambda a: np.asarray(rj(jnp.asarray(a))),
        np.zeros(3),
        jac=lambda a: np.asarray(jj(jnp.asarray(a))),
        xtol=1e-14,
        ftol=1e-14,
    ).x

    g = np.asarray(model(th_g)._gamma(m1))[:, None]
    lo = np.asarray(Q[:, :1])
    cm = (np.asarray(Q) ** (g + 1) - lo ** (g + 1)) / (1 - lo ** (g + 1))
    ct = np.concatenate(
        [
            np.zeros((len(masses), 1)),
            np.cumsum(0.5 * (P[:, 1:] + P[:, :-1]) * np.diff(Q, axis=1), 1),
        ],
        1,
    )
    ks = np.max(np.abs(cm - ct), 1)
    df = np.abs(np.asarray(resid(tuple(th_f))))
    print(f"gamma (c, d)      = ({th_g[0]:.4f}, {th_g[1]:.4f})")
    print(f"logit (a, b, c)   = ({th_f[0]:.4f}, {th_f[1]:.4f}, {th_f[2]:.4f})")
    print(
        f"q law KS: median {np.median(ks):.3f}, max {ks.max():.3f} at {masses[ks.argmax()]:.3f} Msun"
    )
    print(f"max |f_b - f| = {df.max():.3f} at {masses[df.argmax()]:.3f} Msun")


if __name__ == "__main__":
    main()
