"""Kepler two-body local derivations: symbolic conservation identities and production agreement."""

import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp

from progenax.binaries.kepler import KeplerElements
from progenax.binaries.kepler_period import compute_period, period_to_semimajor_axis

from ._helpers import equation, value

SRC = "progenaxkepler"


def eq(n):
    return equation(SRC, n)


def test_third_law_mean_motion_and_inverse_identities():
    P, A, n = (
        eq("EQ-KEPLER-PERIOD"),
        eq("EQ-KEPLER-SEMIMAJOR-FROM-PERIOD"),
        eq("EQ-KEPLER-MEAN-MOTION"),
    )
    a, G, M = (P.symbols[k] for k in ("a", "G", "M"))
    assert sp.simplify(n.expression * P.expression - 2 * sp.pi) == 0
    assert sp.simplify(n.expression**2 * a**3 - G * M) == 0
    Ps = A.symbols["P_orb"]
    assert sp.simplify(A.expression.subs(Ps, P.expression) - a) == 0


def test_perifocal_orbit_conserves_energy_and_angular_momentum():
    X, Y, VX, VY = (eq(f"EQ-KEPLER-PERIFOCAL-{k}") for k in ("X", "Y", "VX", "VY"))
    n, e_ = eq("EQ-KEPLER-MEAN-MOTION"), X.symbols["e_orb"]
    a, G, M = X.symbols["a"], n.symbols["G"], n.symbols["M"]
    c, s = X.symbols["cos_E"], Y.symbols["sin_E"]
    nm = VX.symbols["n_mean"]
    sub_n = {nm: n.expression}
    x, y, vx, vy = (
        X.expression,
        Y.expression,
        VX.expression.subs(sub_n),
        VY.expression.subs(sub_n),
    )
    sc = {s: sp.sqrt(1 - c**2)}
    r2 = (x**2 + y**2).subs(sc)
    assert sp.simplify(r2 - a**2 * (1 - e_ * c) ** 2) == 0
    r = a * (1 - e_ * c)
    energy = ((vx**2 + vy**2) / 2 - G * M / r).subs(sc)
    assert sp.simplify(energy + G * M / (2 * a)) == 0
    h = (x * vy - y * vx).subs(sc)
    assert sp.simplify(h**2 - G * M * a * (1 - e_**2)) == 0


def test_rotation_rows_are_Rz_Rx_Rz():
    X, Y, Z = (eq(f"EQ-KEPLER-ROTATE-{k}") for k in "XYZ")
    s = X.symbols
    Om, i, w = sp.symbols("Om i w", real=True)
    Rz = lambda t: sp.Matrix(
        [[sp.cos(t), -sp.sin(t), 0], [sp.sin(t), sp.cos(t), 0], [0, 0, 1]]
    )
    Rx = lambda t: sp.Matrix(
        [[1, 0, 0], [0, sp.cos(t), -sp.sin(t)], [0, sp.sin(t), sp.cos(t)]]
    )
    R = Rz(Om) * Rx(i) * Rz(w)
    xp, yp = s["x_peri"], s["y_peri"]
    trig = {
        s["cos_Om"]: sp.cos(Om),
        s["sin_Om"]: sp.sin(Om),
        s["cos_inc"]: sp.cos(i),
        s["cos_w"]: sp.cos(w),
        s["sin_w"]: sp.sin(w),
        Z.symbols["sin_inc"]: sp.sin(i),
    }
    for eqn, row in zip((X, Y, Z), range(3)):
        want = R[row, 0] * xp + R[row, 1] * yp
        assert sp.simplify(eqn.expression.subs(trig) - want) == 0


@pytest.mark.parametrize("a,M", [(1.0, 1.0), (1e-6, 3.0), (250.0, 1e4)])
def test_production_third_law(a, M):
    G = 4.4985e-3
    P = value(eq("EQ-KEPLER-PERIOD"), a=a, G=G, M=M)
    assert float(compute_period(a, M, G)) == pytest.approx(P, rel=1e-13)
    assert float(period_to_semimajor_axis(P, M, G)) == pytest.approx(a, rel=1e-12)


@pytest.mark.parametrize("e", [0.0, 0.3, 0.9, 0.99])
@pytest.mark.parametrize("M0", [0.0, 0.7, 3.1, 5.9, 8.0])
def test_production_kepler_equation_inverse(e, M0):
    E = float(KeplerElements._solve_kepler_equation(jnp.asarray(M0), jnp.asarray(e)))
    mean = value(eq("EQ-KEPLER-EQUATION"), E_anom=E, e_orb=e, sin_E=float(np.sin(E)))
    assert mean == pytest.approx(M0 % (2 * np.pi), abs=1e-12)


@pytest.mark.parametrize(
    "e,inc,Om,w,M0",
    [(0.0, 0.0, 0.0, 0.0, 0.0), (0.45, 0.9, 1.2, 2.5, 4.0), (0.9, 2.5, 5.0, 0.3, 1.0)],
)
def test_production_to_state_matches_registered_chain(e, inc, Om, w, M0):
    a, G, M = 0.7, 4.4985e-3, 2.5
    st = KeplerElements(a=a, e=e, i=inc, Omega=Om, omega=w, M0=M0).to_state(
        M_total=M, G=G
    )
    E = float(KeplerElements._solve_kepler_equation(jnp.asarray(M0), jnp.asarray(e)))
    sE, cE = float(np.sin(E)), float(np.cos(E))
    n = value(eq("EQ-KEPLER-MEAN-MOTION"), G=G, M=M, a=a)
    kw = dict(a=a, e_orb=e, sin_E=sE, cos_E=cE, n_mean=n)
    xp, yp = (
        value(eq("EQ-KEPLER-PERIFOCAL-X"), a=a, e_orb=e, cos_E=cE),
        value(eq("EQ-KEPLER-PERIFOCAL-Y"), a=a, e_orb=e, sin_E=sE),
    )
    vxp, vyp = (
        value(eq("EQ-KEPLER-PERIFOCAL-VX"), **kw),
        value(eq("EQ-KEPLER-PERIFOCAL-VY"), a=a, e_orb=e, cos_E=cE, n_mean=n),
    )
    rot = dict(
        cos_Om=np.cos(Om),
        sin_Om=np.sin(Om),
        cos_inc=np.cos(inc),
        cos_w=np.cos(w),
        sin_w=np.sin(w),
    )
    zrot = dict(sin_inc=np.sin(inc), cos_w=np.cos(w), sin_w=np.sin(w))
    pos = [
        value(eq("EQ-KEPLER-ROTATE-X"), x_peri=xp, y_peri=yp, **rot),
        value(eq("EQ-KEPLER-ROTATE-Y"), x_peri=xp, y_peri=yp, **rot),
        value(eq("EQ-KEPLER-ROTATE-Z"), x_peri=xp, y_peri=yp, **zrot),
    ]
    vel = [
        value(eq("EQ-KEPLER-ROTATE-X"), x_peri=vxp, y_peri=vyp, **rot),
        value(eq("EQ-KEPLER-ROTATE-Y"), x_peri=vxp, y_peri=vyp, **rot),
        value(eq("EQ-KEPLER-ROTATE-Z"), x_peri=vxp, y_peri=vyp, **zrot),
    ]
    np.testing.assert_allclose(np.asarray(st.position), pos, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(np.asarray(st.velocity), vel, rtol=1e-11, atol=1e-15)


def test_barycentric_split_matches_production_and_conserves_com():
    R1, R2 = eq("EQ-KEPLER-BARYCENTRIC-R1"), eq("EQ-KEPLER-BARYCENTRIC-R2")
    m1, m2, rr = R1.symbols["m1_bin"], R1.symbols["m2_bin"], R1.symbols["rrel_bin"]
    assert sp.simplify(m1 * R1.expression + m2 * R2.expression) == 0
    assert sp.simplify(R2.expression.subs({}) - R1.expression - rr) == 0
    G, ma, mb = 4.4985e-3, 3.0, 0.4
    el = KeplerElements(a=0.5, e=0.4, i=0.3, Omega=1.0, omega=2.0, M0=1.5)
    rel = np.asarray(el.to_state(M_total=ma + mb, G=G).position)
    r1, _, r2, _ = el.to_binary_state(m1=ma, m2=mb, G=G)
    for k in range(3):
        assert float(r1[k]) == pytest.approx(
            value(R1, m1_bin=ma, m2_bin=mb, rrel_bin=rel[k]), rel=1e-13, abs=1e-15
        )
        assert float(r2[k]) == pytest.approx(
            value(R2, m1_bin=ma, m2_bin=mb, rrel_bin=rel[k]), rel=1e-13, abs=1e-15
        )
