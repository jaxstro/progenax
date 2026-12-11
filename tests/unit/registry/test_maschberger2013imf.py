"""Maschberger (2013) L3 function: registered pdf/cdf/quantile versus production Maschberger."""

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.imf.smooth import Maschberger
from progenax.registry import registry_root

from ._helpers import equation, fn

SRC = "maschberger2013imf"
NAMES = ("m_imf", "alpha_imf", "beta_ma", "mu_ma", "m_lo_ma", "m_hi_ma")
CASES = [
    (0.2, 2.3, 1.4, 0.08, 100.0),
    (0.2, 2.3, 1.4, 0.01, 150.0),
    (0.3, 2.35, 1.6, 0.08, 120.0),
]


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "agent-verified" and s.pdf_sha256.startswith("71270a11")


def test_pdf_is_derivative_of_cdf_and_normalized():
    cdf, pdf = equation(SRC, "EQ-MASCHBERGER-CDF"), equation(SRC, "EQ-MASCHBERGER-PDF")
    m = cdf.symbols["m_imf"]
    assert (
        sp.simplify(
            sp.diff(cdf.expression, m)
            - pdf.expression.subs({pdf.symbols[k]: cdf.symbols[k] for k in NAMES})
        )
        == 0
    )
    s = cdf.symbols
    assert sp.simplify(cdf.expression.subs(m, s["m_lo_ma"])) == 0
    assert sp.simplify(cdf.expression.subs(m, s["m_hi_ma"])) == 1


def test_lowmass_exponent_definition():
    e = equation(SRC, "EQ-MASCHBERGER-LOWMASS-EXPONENT")
    a, b = e.symbols["alpha_imf"], e.symbols["beta_ma"]
    assert e.expression.subs({a: 2.3, b: 1.4}) == pytest.approx(0.48, abs=1e-14)


@pytest.mark.parametrize("mu,alpha,beta,lo,hi", CASES)
def test_production_pdf_cdf_ppf_match_registered(mu, alpha, beta, lo, hi):
    imf = Maschberger(mu=mu, alpha=alpha, beta=beta, m_min=lo, m_max=hi)
    pdf = fn(equation(SRC, "EQ-MASCHBERGER-PDF"), *NAMES)
    cdf = fn(equation(SRC, "EQ-MASCHBERGER-CDF"), *NAMES)
    q = equation(SRC, "EQ-MASCHBERGER-QUANTILE")
    quant = fn(q, "u", *NAMES[1:])
    args = (alpha, beta, mu, lo, hi)
    for m in (lo * 1.001, 0.1, 0.5, 2.0, 30.0, hi * 0.999):
        if not lo <= m <= hi:
            continue
        assert float(jnp.exp(imf.logpdf(jnp.asarray(m)))) == pytest.approx(
            float(pdf(m, *args)), rel=1e-10
        )
        assert float(imf.cdf(jnp.asarray(m))) == pytest.approx(
            float(cdf(m, *args)), rel=1e-10, abs=1e-14
        )
    for u in (1e-4, 0.1, 0.5, 0.9, 0.9999):
        assert float(imf.ppf(jnp.asarray(u))) == pytest.approx(
            float(quant(u, *args)), rel=1e-9
        )
