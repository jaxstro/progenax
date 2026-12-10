"""IMF expectations by Gauss-Legendre in ln m on panels split at the integrand's breaks.

Convergence under doubling of the panel count (the rule's own error estimate) and
agreement with scipy adaptive quadrature split at the same breaks.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

import progenax  # noqa: F401  (float64)
from progenax.imf import (
    BinaryIMF,
    ChabrierIMF,
    Maschberger,
    PowerLawIMF,
    Schechter,
    TaperedPowerLaw,
    TruncatedIMF,
)
from progenax.imf.binary.stellar_companions import COMPANION_LAW_MASS_BREAKS
from progenax.numerics import ln_mass_expectation


@pytest.mark.parametrize(
    "imf",
    [
        Maschberger(),
        ChabrierIMF(),
        Schechter(),
        TaperedPowerLaw(),
        TruncatedIMF(ChabrierIMF(), 0.1, 50.0),
    ],
    ids=lambda i: type(i).__name__,
)
def test_mean_mass_converged_under_panel_doubling(imf):
    """16 vs 64 panels: measured change <= 1.6e-15 relative."""
    coarse = float(imf.mean_mass())
    fine = float(
        ln_mass_expectation(
            lambda m: jnp.exp(imf.logpdf(m)),
            lambda m: m,
            imf.m_min,
            imf.m_max,
            imf.mass_breaks,
            n_panels=64,
        )
    )
    assert abs(coarse / fine - 1.0) < 1e-14


@pytest.fixture(scope="module")
def kroupa_binaries():
    return BinaryIMF(primary_imf=PowerLawIMF.kroupa())


def _quad_ln_m(fn, imf):
    lo, hi = float(imf.m_min), float(imf.m_max)
    brk = sorted(
        {
            float(b)
            for b in tuple(imf.breakpoints) + COMPANION_LAW_MASS_BREAKS
            if lo < b < hi
        }
    )
    return quad(
        lambda lm: fn(np.exp(lm)) * np.exp(lm),
        np.log(lo),
        np.log(hi),
        points=np.log(brk),
        epsabs=0.0,
        epsrel=1e-12,
        limit=400,
    )[0]


def test_population_binary_fraction_is_exact(kroupa_binaries):
    """E[f(M1)] over Kroupa equals adaptive quadrature split at the companion-law
    kinks (measured 7e-16 relative; before the q-floor crossings of q = 0.3 and
    0.95 were panel edges the rule converged only algebraically, 7e-9 at 16 panels)."""
    b = kroupa_binaries
    imf = b.primary_imf

    def fn(m):
        mm = jnp.array([m])
        return float(b._get_binary_fraction(mm)[0] * jnp.exp(imf.logpdf(mm))[0])

    ref = _quad_ln_m(fn, imf)
    assert abs(float(b.binary_fraction_overall()) / ref - 1.0) < 1e-12


def test_mean_system_mass_is_exact(kroupa_binaries):
    """E[M1 + m2] equals E[M1] + quadrature of f(M1) M1 E[q|M1] (measured 0)."""
    b = kroupa_binaries
    imf = b.primary_imf

    def fn(m):
        mm = jnp.array([m])
        val = b._get_binary_fraction(mm) * mm * b._mean_q(mm) * jnp.exp(imf.logpdf(mm))
        return float(val[0])

    ref = float(imf.mean_mass()) + _quad_ln_m(fn, imf)
    assert abs(float(b.mean_system_mass()) / ref - 1.0) < 1e-12
