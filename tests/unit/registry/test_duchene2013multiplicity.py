"""Duchene & Kraus (2013) Table 1 low-mass rows (preprint p.19) and the q^gamma law
(p.2) against production StellarCompanionJoint below 0.8 Msun."""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation

from progenax.imf.binary import stellar_companions as sc
from progenax.registry import registry_root

SRC = "duchene2013multiplicity"
PDF = Path("/Users/anna/brain/knowledge/library/duchene2013multiplicity.pdf")
# Kepler's third law in CGS, independently of production's constant
AU, G, MSUN, DAY = 1.495978707e13, 6.6743e-8, 1.98840987e33, 86400.0


def b():
    return load_source(registry_root(), SRC)


def val(cid):
    return b().coefficients[cid].value


def test_source_is_pinned():
    s = b().source
    assert s.verification == "cross-verified" and s.pdf_sha256.startswith("2aac4515")
    if PDF.exists():
        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == s.pdf_sha256


def test_registry_links_resolve():
    from jaxstro.registry.links import _link_failures, load_registry

    assert [
        x for x in _link_failures(load_registry(registry_root())) if "DK13" in x
    ] == []


def test_production_arrays_equal_table1():
    for arr, stem in [
        (sc._DK_MULTIPLICITY, "MF"),
        (sc._DK_GAMMA, "GAMMA"),
        (10.0**sc._DK_LOG_A_PEAK_AU, "ABAR"),
        (sc._DK_SIGMA_LOGP, "SIGLOGP"),
    ]:
        ref = [val(f"DK13-T1-{stem}-VLM"), val(f"DK13-T1-{stem}-MD")]
        np.testing.assert_allclose(np.asarray(arr), ref, rtol=1e-15)


def _window(m1, q, abar, sig):
    """P(0.2 < log P < 8) of the log-normal centred on Kepler(abar, M1(1+q))."""
    mu = mp.log10(
        2 * mp.pi * mp.sqrt((abar * AU) ** 3 / (G * MSUN * m1 * (1 + q))) / DAY
    )
    return mp.ncdf((8 - mu) / sig) - mp.ncdf((mp.mpf("0.2") - mu) / sig)


@pytest.mark.parametrize("node", [0, 1])
def test_production_dk_branch_is_registered_qlaw(node):
    """At each node the mixture weight of Moe & Di Stefano is 0 (it is 0 up to 0.224 Msun),
    so the companion law is pure Duchene & Kraus."""
    stem = ["VLM", "MD"][node]
    m1 = float(10.0 ** sc._DK_NODES_LOG[node])
    g, mf = val(f"DK13-T1-GAMMA-{stem}"), val(f"DK13-T1-MF-{stem}")
    abar, sig = val(f"DK13-T1-ABAR-{stem}"), val(f"DK13-T1-SIGLOGP-{stem}")
    e = build_equation(b(), "EQ-DK13-QLAW")
    law = sp.lambdify(
        [e.symbols["q_dk"], e.symbols["gamma_dk"]], e.expression, "mpmath"
    )
    q_lo = max(0.1, 0.08 / m1)
    dens = lambda q: (g + 1) * law(q, g) * _window(m1, q, abar, sig)  # noqa: E731
    fb = mf * mp.quad(dens, [q_lo, 1])
    joint = sc.StellarCompanionJoint.default()
    assert float(joint.binary_probability(jnp.array([m1]))[0]) == pytest.approx(
        float(fb), rel=1e-9
    )
    qs = np.array([q_lo + 0.01, 0.5 * (q_lo + 1), 0.98])
    got = np.asarray(joint.q_marginal_pdf(jnp.asarray(qs), m1))
    ref = np.array([float(mf * dens(q) / fb) for q in qs])
    np.testing.assert_allclose(got, ref, rtol=1e-9)


def test_period_window_loss():
    """Departure (d): the log-normal is cut to 0.2<log P<8 without renormalization.
    Measured fraction of companions lost at each node (q=0.5)."""
    loss = []
    for node, stem in enumerate(["VLM", "MD"]):
        m1 = float(10.0 ** sc._DK_NODES_LOG[node])
        w = _window(
            m1, 0.5, val(f"DK13-T1-ABAR-{stem}"), val(f"DK13-T1-SIGLOGP-{stem}")
        )
        loss.append(float(1 - w))
    print("DK window loss at q=0.5:", loss)
    assert loss[0] < 1e-6 and 0.0 < loss[1] < 0.05
