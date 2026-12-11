"""Wisdom & Hernandez (2015) Eq.5 versus the production semi-major-axis inversion."""

import jax.numpy as jnp
import pytest
from jaxstro.registry import load_source

from progenax.binaries.kepler_inverse import orbital_elements_from_state
from progenax.registry import registry_root

from ._helpers import equation, value


def test_pinned():
    s = load_source(registry_root(), "wisdom2015universalkepler").source
    assert s.pdf_sha256.startswith("01281595") and s.verification == "cross-verified"


def test_beta_gives_production_semimajor_axis_and_boundedness():
    eq = equation("wisdom2015universalkepler", "EQ-WISDOM2015-BETA")
    G, M = 4.4985e-3, 3.0
    r = jnp.array([0.4, 0.0, 0.1])
    for v in (jnp.array([0.0, 0.2, 0.01]), jnp.array([0.0, 0.05, 0.0])):
        a, *_ = orbital_elements_from_state(r, v, M, G)
        k = G * M
        beta = value(
            eq, k_kepler=k, r_kepler=float(jnp.linalg.norm(r)), v_kepler_sq=float(v @ v)
        )
        assert beta > 0
        assert float(a) == pytest.approx(k / beta, rel=1e-12)
    vesc = jnp.array([0.0, 1.0, 0.0])  # unbound: beta<0, production a=+inf
    a, *_ = orbital_elements_from_state(r, vesc, M, G)
    assert (
        value(eq, k_kepler=G * M, r_kepler=float(jnp.linalg.norm(r)), v_kepler_sq=1.0)
        < 0
    )
    assert jnp.isinf(a)
