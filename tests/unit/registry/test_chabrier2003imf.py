"""Chabrier (2003) disk lognormal + power-law IMF: registered Table 1 constants versus
production ChabrierIMF, including the documented code-vs-paper departures."""

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.imf.chabrier import ChabrierIMF
from progenax.registry import registry_root

from ._helpers import equation

SRC = "chabrier2003imf"


def coeff(name):
    b = load_source(registry_root(), SRC)
    return float(next(c for c in b.coefficients.values() if c.symbol == name).value)


def reg(eid):
    """Registered expression as a mpmath callable of m with the bundle's coefficient values bound."""
    e = equation(SRC, eid)
    sub = {e.symbols[k]: v for k, v in e.coefficient_values.items()}
    return sp.lambdify(e.symbols["m_imf"], e.expression.subs(sub), modules="mpmath")


def pdf(imf, m):
    return float(jnp.exp(imf.logpdf(jnp.asarray(m))))


def test_pinned_and_table1_values():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "agent-verified" and s.pdf_sha256.startswith("b2411d0f")
    assert (
        coeff("A_ch"),
        coeff("mc_ch"),
        coeff("sig_ch"),
        coeff("At_ch"),
        coeff("x_ch"),
    ) == (0.158, 0.079, 0.69, 0.0443, 1.3)
    assert (coeff("As_ch"), coeff("mcs_ch"), coeff("sigs_ch")) == (0.086, 0.22, 0.57)


def test_registered_lognormal_has_peak_at_mc_and_log_width_sigma():
    e = equation(SRC, "EQ-CHABRIER-DISK-LOGNORMAL")
    f = reg("EQ-CHABRIER-DISK-LOGNORMAL")
    mc, sig, A = coeff("mc_ch"), coeff("sig_ch"), coeff("A_ch")
    assert float(f(mc)) == pytest.approx(A, rel=1e-14)
    assert float(f(mc * 10**sig)) == pytest.approx(A * np.exp(-0.5), rel=1e-13)


def test_production_with_paper_mc_equals_registered_lognormal_and_tail_exponent():
    """At m_c=0.079 (paper) the production density is the registered xi(log m)/(m ln10) below
    1 Msun (ratio at two masses) and m^-2.3 above it (registered tail slope x=1.3 => alpha=2.3)."""
    imf = ChabrierIMF(m_c=coeff("mc_ch"), sigma=coeff("sig_ch"), A_ln=coeff("A_ch"))
    ln = reg("EQ-CHABRIER-DISK-LOGNORMAL")
    tail = reg("EQ-CHABRIER-DISK-POWERLAW")
    mass_space = lambda m: ln(m) / (m * np.log(10.0))
    for a, b in [(0.1, 0.6), (0.09, 0.95)]:
        assert pdf(imf, a) / pdf(imf, b) == pytest.approx(
            float(mass_space(a) / mass_space(b)), rel=1e-12
        )
    # tail xi(log m)=A m^-x -> dN/dm = A m^-(x+1)/ln10 ratio
    t = lambda m: tail(m) / (m * np.log(10.0))
    for a, b in [(1.5, 10.0), (2.0, 80.0)]:
        assert pdf(imf, a) / pdf(imf, b) == pytest.approx(float(t(a) / t(b)), rel=1e-12)
    assert imf.alpha == pytest.approx(coeff("x_ch") + 1.0, abs=1e-14)


def test_departure_paper_tail_amplitude_is_not_continuity_with_own_lognormal():
    """Paper: xi_ln(log 1)=4.410e-2 vs tail A=4.43e-2 (0.46 per cent below): a small jump."""
    ln = reg("EQ-CHABRIER-DISK-LOGNORMAL")
    at1 = float(ln(1.0))
    assert at1 == pytest.approx(4.410e-2, abs=1e-5)
    assert at1 / coeff("At_ch") - 1.0 == pytest.approx(-0.0046, abs=1e-4)


def test_departure_production_defaults_m_c_and_continuity_amplitude():
    """Defaults: m_c=0.08 (paper 0.079); A_pl from continuity = 4.466e-2, +0.80 per cent above 4.43e-2;
    lognormal at 1 Msun 1.3 per cent above the paper-m_c value."""
    d = ChabrierIMF()
    assert d.m_c == 0.08 and d.sigma == coeff("sig_ch") and d.A_ln == coeff("A_ch")
    assert float(d.A_pl) * np.log(10.0) == pytest.approx(4.4656e-2, abs=2e-6)
    assert float(d.A_pl) * np.log(10.0) / coeff("At_ch") - 1.0 == pytest.approx(
        0.0080, abs=1e-4
    )
    paper = ChabrierIMF(m_c=coeff("mc_ch"))
    ratio = float(
        d._lognormal_pdf_unnorm(jnp.asarray(1.0))
        / paper._lognormal_pdf_unnorm(jnp.asarray(1.0))
    )
    assert ratio - 1.0 == pytest.approx(0.0126, abs=2e-4)
    # production density is continuous at the break by construction (A_pl)
    eps = 1e-9
    assert pdf(d, 1.0 - eps) == pytest.approx(pdf(d, 1.0 + eps), rel=1e-8)
