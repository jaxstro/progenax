"""Kroupa (2001) broken power law: registered exponents versus production PowerLawIMF.kroupa."""

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.imf.power_law import PowerLawIMF
from progenax.registry import registry_root

from ._helpers import equation, fn

SRC = "kroupa2001imf"
BREAKS = (0.08, 0.5)


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "agent-verified" and s.pdf_sha256.startswith("e1993dc7")


def test_log_form_relation():
    """xi_L(m) = ln10 m xi(m): the registered log-form (Eq.2 text) maps dN/dm to dN/dlog10 m."""
    e = equation(SRC, "EQ-KROUPA-LOG-FORM")
    m, xi = e.symbols["m_imf"], e.symbols["xi_imf"]
    assert sp.simplify(e.expression - xi * sp.log(10) * m) == 0


def _registered_unnormalized(m_lo):
    """Continuous broken power law built from the registered exponents (continuity at breaks)."""
    ex = fn(equation(SRC, "EQ-KROUPA-EXPONENTS"), "m_imf", modules="mpmath")
    alphas = [ex(mp.mpf(m)) for m in (0.05, 0.2, 2.0)]
    assert [float(a) for a in alphas] == [0.3, 1.3, 2.3]
    c = [mp.mpf(1)]
    for k, b in enumerate(BREAKS):
        c.append(c[-1] * mp.mpf(b) ** (alphas[k + 1] - alphas[k]))

    def f(m):
        i = 0 if m < BREAKS[0] else (1 if m < BREAKS[1] else 2)
        return c[i] * mp.mpf(m) ** (-alphas[i])

    return f


@pytest.mark.parametrize("m_min", [0.01, 0.08])
def test_production_pdf_matches_registered_exponents(m_min):
    """pdf ∝ continuous m^-alpha_i with alpha=(0.3,1.3,2.3) for (<0.08, 0.08-0.5, >0.5);
    at the production default m_min=0.08 the alpha_0 segment has zero width."""
    f = _registered_unnormalized(m_min)
    mp.mp.dps = 30
    pts = [m_min] + [b for b in BREAKS if b > m_min] + [100.0]
    Z = mp.quad(f, pts)
    imf = PowerLawIMF.kroupa(m_min=m_min, m_max=100.0)
    for m in (0.0123, 0.05, 0.079, 0.081, 0.3, 0.499, 0.501, 2.0, 50.0):
        if m < m_min:
            continue
        got = float(jnp.exp(imf.logpdf(jnp.asarray(m))))
        assert got == pytest.approx(float(f(m) / Z), rel=1e-12)
    for m in (0.3, 7.0):
        assert float(imf.cdf(jnp.asarray(m))) == pytest.approx(
            float(mp.quad(f, [p for p in pts if p < m] + [m]) / Z), rel=1e-12
        )


def test_registered_exponent_edges_follow_eq2_intervals():
    """alpha changes exactly at 0.08 and 0.5 Msun (left-closed upper intervals)."""
    ex = fn(equation(SRC, "EQ-KROUPA-EXPONENTS"), "m_imf", modules="mpmath")
    assert float(ex(0.0799999)) == 0.3 and float(ex(0.08)) == 1.3
    assert float(ex(0.4999999)) == 1.3 and float(ex(0.5)) == 2.3
