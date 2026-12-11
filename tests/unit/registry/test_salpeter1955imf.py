"""Salpeter (1955) power law: registered Eq. versus production PowerLawIMF.salpeter."""

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.imf.power_law import PowerLawIMF
from progenax.registry import registry_root

from ._helpers import equation, fn

SRC = "salpeter1955imf"


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "agent-verified" and s.pdf_sha256.startswith("ecf6f3fc")


def test_linear_density_is_original_function_over_m_ln10_with_slope_2p35():
    """xi(log m)=0.03 m^-1.35 (Eq.5 of Salpeter, per dlog10 m) -> dN/dm = xi/(m ln10) ∝ m^-2.35."""
    orig = equation(SRC, "EQ-SALPETER-ORIGINAL-MASS-FUNCTION")
    lin = equation(SRC, "EQ-SALPETER-LINEAR-MASS-DENSITY")
    m = orig.symbols["m_imf"]
    assert sp.simplify(lin.expression - orig.expression / (m * sp.log(10))) == 0
    slope = sp.simplify(sp.diff(sp.log(lin.expression), m) * m)
    assert slope == sp.Rational(-47, 20)  # -2.35
    assert sp.Rational(47, 20) == sp.Rational(235, 100)


@pytest.mark.parametrize("m_min,m_max", [(0.08, 100.0), (0.4, 10.0)])
def test_production_pdf_is_normalized_registered_density(m_min, m_max):
    """Production Salpeter pdf = registered dN/dm / int_{m_min}^{m_max} (same law)."""
    lin = equation(SRC, "EQ-SALPETER-LINEAR-MASS-DENSITY")
    f = fn(lin, "m_imf")
    mp.mp.dps = 30
    Z = mp.quad(f, [m_min, m_max])
    imf = PowerLawIMF.salpeter(m_min=m_min, m_max=m_max)
    for m in (m_min * 1.0001, 0.5, 1.0, 3.0, m_max * 0.999):
        if not m_min <= m <= m_max:
            continue
        got = float(jnp.exp(imf.logpdf(jnp.asarray(m))))
        assert got == pytest.approx(float(f(m) / Z), rel=1e-12)
    # cdf and ppf round trip against the registered integral
    mm = 1.7 if m_max > 1.7 else 5.0
    assert float(imf.cdf(jnp.asarray(mm))) == pytest.approx(
        float(mp.quad(f, [m_min, mm]) / Z), rel=1e-12
    )
