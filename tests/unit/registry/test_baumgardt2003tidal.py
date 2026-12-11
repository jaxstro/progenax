"""Baumgardt & Makino (2003) Eq.1 versus King Eq.7 for a logarithmic potential and production."""

import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.registry import registry_root
from progenax.tidal import jacobi_radius_isothermal

from ._helpers import equation, value

SRC = "baumgardt2003tidal"


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "cross-verified" and s.pdf_sha256.startswith("8049c4bf")


def test_eq1_is_king_eq7_for_flat_rotation_curve():
    """V = V_G^2 ln R: omega^2 = V_G^2/R^2, d2V/dR2 = -V_G^2/R^2 -> omega^2 - V'' = 2 V_G^2/R^2."""
    bm = equation(SRC, "EQ-BM2003-TIDAL-RADIUS")
    king = equation("king1962structure", "EQ-KING1962-RLIM-GENERAL")
    Vg, R = bm.symbols["V_circ"], bm.symbols["R_gc"]
    sub = {
        king.symbols["omega_sq"]: Vg**2 / R**2,
        king.symbols["d2V_dR2"]: -(Vg**2) / R**2,
    }
    ratio = (king.expression.subs(sub) / bm.expression) ** 3
    assert sp.simplify(ratio - 1) == 0


@pytest.mark.parametrize("M,V,R", [(1e5, 0.2249, 8500.0), (2e4, 0.15, 3000.0)])
def test_production_isothermal_jacobi_radius(M, V, R):
    """V in pc/Myr with G in pc^3 Msun^-1 Myr^-2 (STELLAR-like)."""
    G = 4.4985e-3
    ref = value(equation(SRC, "EQ-BM2003-TIDAL-RADIUS"), G=G, M=M, V_circ=V, R_gc=R)
    assert float(jacobi_radius_isothermal(M, V, R, G)) == pytest.approx(ref, rel=1e-12)
