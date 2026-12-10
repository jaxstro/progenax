"""DifferentiableBinaryModel.moe2017 reproduces the stellar-companion law it was fitted to.

Target: StellarCompanionJoint (Moe & Di Stefano 2017 ApJS 230, 15 from 0.8 Msun;
Duchene & Kraus 2013 ARA&A 51 below; m2 >= 0.08 Msun). Fit by
scripts/fit_differentiable_binary.py; measured agreement (docstring): |f_b - f| <= 0.048,
q-law KS median 0.058, max 0.123.
"""

import jax
import jax.numpy as jnp
import numpy as np

import progenax  # noqa: F401  (enables float64)
from progenax.imf.binary import MassDependentBinaryFraction, StellarCompanionMassRatio
from progenax.imf.differentiable_binary import (
    DifferentiableBinaryFraction,
    DifferentiableBinaryModel,
)

MASSES = np.exp(np.linspace(np.log(0.085), np.log(28.0), 24))


def test_factory_multiplicity_is_the_model_fraction():
    model = DifferentiableBinaryModel.moe2017()
    bf = DifferentiableBinaryFraction.from_moe2017()
    assert (
        model.binary_fraction.a,
        model.binary_fraction.b,
        model.binary_fraction.c,
    ) == (bf.a, bf.b, bf.c)


def test_companion_probability_tracks_the_law():
    model = DifferentiableBinaryModel.moe2017()
    m = jnp.asarray(MASSES)
    df = jnp.abs(model.binary_probability(m) - MassDependentBinaryFraction()(m))
    assert float(jnp.max(df)) < 0.05
    # no stellar companion is possible at the hydrogen-burning limit
    assert float(model.binary_probability(jnp.array([0.08]))[0]) == 0.0


def test_mass_ratio_law_tracks_the_law():
    model = DifferentiableBinaryModel.moe2017()
    law = StellarCompanionMassRatio()
    u = jnp.linspace(0.0, 1.0, 801)
    ks = []
    for m in MASSES:
        q_model = model.mass_ratio(jnp.full(u.shape, m), u)  # model CDF^{-1}(u)
        lo = max(0.1, 0.08 / m)
        q = jnp.linspace(lo, 1.0, 1601)
        p = law.pdf_given_primary(q, m)
        c = jnp.concatenate(
            [jnp.zeros(1), jnp.cumsum(0.5 * (p[1:] + p[:-1]) * jnp.diff(q))]
        )
        c = c / c[-1]
        ks.append(float(jnp.max(jnp.abs(jnp.interp(q_model, q, c) - u))))
    assert np.median(ks) < 0.07 and max(ks) < 0.13


def test_gradients_finite_at_the_stellar_limit():
    model = DifferentiableBinaryModel.moe2017()

    def f(intercept):
        mod = DifferentiableBinaryModel(
            model.binary_fraction, intercept, model.gamma_slope
        )
        m = jnp.array([0.08, 0.1, 1.0, 50.0])
        return jnp.sum(mod.binary_probability(m)) + jnp.sum(
            mod.mass_ratio(m, jnp.full(4, 0.4))
        )

    assert bool(jnp.isfinite(jax.grad(f)(model.gamma_intercept)))
