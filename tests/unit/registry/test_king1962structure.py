"""King (1962) tidal-limit relations versus derivation and production jacobi_radius."""

import pytest
import sympy as sp
from jaxstro.registry import load_source

from progenax.registry import registry_root
from progenax.tidal import jacobi_radius

from ._helpers import equation, value

SRC = "king1962structure"


def test_pinned():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "cross-verified" and s.pdf_sha256.startswith("5f17189f")


def test_eq11_follows_from_eqs_7_to_10():
    """Eq.7 with Eq.8 (d2V/dR2=-2GMg/R^3), Eq.9 (omega^2=G Mg a(1-e^2)/R^4), Eq.10 (R=a(1-e))."""
    gen = equation(SRC, "EQ-KING1962-RLIM-GENERAL")
    e11 = equation(SRC, "EQ-KING1962-RLIM-POINTMASS-ECCENTRIC")
    G, M, om, d2 = (gen.symbols[n] for n in ("G", "M", "omega_sq", "d2V_dR2"))
    Rp, Mg, e = (e11.symbols[n] for n in ("R_gc", "M_gal", "e_orb"))
    a = Rp / (1 - e)
    sub = {om: G * Mg * a * (1 - e**2) / Rp**4, d2: -2 * G * Mg / Rp**3}
    assert sp.simplify((gen.expression.subs(sub) / e11.expression) ** 3 - 1) == 0


@pytest.mark.parametrize(
    "M,Mg,R", [(1e4, 1e11, 8500.0), (3e5, 5e10, 2000.0), (50.0, 1e9, 30.0)]
)
def test_production_jacobi_radius_is_eq11_at_zero_eccentricity(M, Mg, R):
    e11 = equation(SRC, "EQ-KING1962-RLIM-POINTMASS-ECCENTRIC")
    ref = value(e11, R_gc=R, M=M, M_gal=Mg, e_orb=0)
    assert float(jacobi_radius(M, Mg, R)) == pytest.approx(ref, rel=1e-13)
    # eccentric perigalactic limit is smaller: (3+e) > 3
    assert value(e11, R_gc=R, M=M, M_gal=Mg, e_orb=0.5) < ref
