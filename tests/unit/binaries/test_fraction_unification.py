"""Unified binary-fraction protocol (Batch 4h).

All binary-fraction models conform to one `BinaryFractionModel` protocol:
`probability(masses) -> f_bin`. A radial binary fraction comes from the equilibrium
model in progenax.cluster.binary_population (tests/unit/cluster/test_binary_population.py).
"""

import jax.numpy as jnp

from progenax.imf.binary import ConstantBinaryFraction, MassDependentBinaryFraction
from progenax.imf.differentiable_binary import DifferentiableBinaryFraction

MASSES = jnp.array([0.3, 1.0, 5.0, 20.0])


class TestBinaryFractionProtocol:
    def test_all_models_conform(self):
        from progenax.protocols import BinaryFractionModel

        for model in (
            ConstantBinaryFraction(0.5),
            MassDependentBinaryFraction(),
            DifferentiableBinaryFraction(a=0.0, b=0.5, c=0.0),
        ):
            assert isinstance(model, BinaryFractionModel), type(model)

    def test_mass_probability_matches_call(self):
        c = ConstantBinaryFraction(0.42)
        assert jnp.allclose(c.probability(MASSES), 0.42)
        md = MassDependentBinaryFraction()
        assert jnp.allclose(md.probability(MASSES), md(MASSES))
