"""Eggleton (1983): Eq.2 and Table 1 (transcribed from the render of printed p.368)
against production eggleton_roche_lobe_radius and the Roche eccentricity ceiling."""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.registry import load_source

from progenax.binaries import eggleton_roche_lobe_radius
from progenax.registry import registry_root

from ._helpers import equation, fn

SRC = "eggleton1983"
PDF = Path("/Users/anna/brain/knowledge/library/eggleton1983.pdf")
Q = ["1000", "100", "10", "2.5", "1", "0.4", "0.1", "0.01", "0.001"]


def _bundle():
    return load_source(registry_root(), SRC)


def _column(tag):
    co = _bundle().coefficients
    return np.array([co[f"EGGLETON1983-T1-{tag}-{q}"].value for q in Q])


def test_source_is_pinned():
    s = _bundle().source
    assert s.pdf_sha256.startswith("dadec822")
    if PDF.exists():
        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == s.pdf_sha256


def test_registry_links_resolve():
    from jaxstro.registry.links import _link_failures, load_registry

    failures = _link_failures(load_registry(registry_root()))
    assert [x for x in failures if "EGGLETON" in x or "q_rl" in x] == []


def test_production_is_eq2():
    rl = fn(equation(SRC, "EQ-EGGLETON1983-RL"), "q_rl")
    q = np.array([1e-4, 1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 1e3, 1e5])
    got = np.asarray(eggleton_roche_lobe_radius(jnp.asarray(q)))
    np.testing.assert_allclose(got, [float(rl(x)) for x in q], rtol=1e-14)


def test_production_reproduces_table1_column_d():
    """Eq.2 as the author evaluated it, to the four printed decimals."""
    got = np.asarray(eggleton_roche_lobe_radius(jnp.asarray([float(q) for q in Q])))
    assert np.max(np.abs(got - _column("EQ2"))) <= 5e-5


def test_eq2_within_one_percent_of_integrated_lobes():
    """The paper's accuracy claim, against its own integrations (column a)."""
    got = np.asarray(eggleton_roche_lobe_radius(jnp.asarray([float(q) for q in Q])))
    assert np.max(np.abs(got / _column("INT") - 1.0)) < 0.01


@pytest.mark.parametrize("q", [1e-3, 0.3, 1.0, 3.0, 1e3])
def test_lobes_of_the_two_stars_fill_less_than_the_separation(q):
    """r_L(q) + r_L(1/q) < 1: the two lobes meet at the inner Lagrange point."""
    s = float(eggleton_roche_lobe_radius(jnp.asarray(q)))
    s += float(eggleton_roche_lobe_radius(jnp.asarray(1.0 / q)))
    assert s < 1.0
