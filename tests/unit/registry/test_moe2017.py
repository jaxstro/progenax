"""Moe & Di Stefano (2017): Table 13 (transcribed cell by cell from the render of printed
p.52) against the paper's own analytic fits (Eqs.5-7, 9-11, 13-15, 17-18), against
the identities Eqs.28-29, and against production (moe_di_stefano.py,
stellar_companions.py, eccentricity.py). Departures are measured, not hidden."""

import hashlib
from pathlib import Path

import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation

from progenax.binaries import MoeEccentricity
from progenax.imf.binary import moe_di_stefano as md
from progenax.imf.binary.stellar_companions import StellarCompanionJoint
from progenax.registry import registry_root

SRC = "moe2017"
PDF = Path("/Users/anna/brain/knowledge/library/moe2017.pdf")
COLS = ["SOL", "ALB", "MIDB", "EARLYB", "O"]
MASSES = [1.0, 3.5, 7.0, 12.0, 28.0]  # Sec.9.1, printed p.36
LOGP = [1, 3, 5, 7]


def bundle():
    return load_source(registry_root(), SRC)


def cell(row, col):
    """(value, sigma, is_upper_limit) of one Table 13 cell."""
    co = bundle().coefficients
    if f"MOE2017-T13-{row}-{col}" in co:
        c = co[f"MOE2017-T13-{row}-{col}"]
        return c.value, c.sigma, False
    c = co[f"MOE2017-T13-{row}-{col}-UL"]
    return c.value, None, True


def row(name):
    return np.array([cell(name, c)[0] for c in COLS])


def f(eid, *names):
    e = build_equation(bundle(), eid)
    return sp.lambdify([e.symbols[n] for n in names], e.expression, modules="mpmath")


def test_source_is_pinned():
    s = bundle().source
    assert s.verification == "cross-verified" and s.pdf_sha256.startswith("4328746e")
    if PDF.exists():
        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == s.pdf_sha256


def test_registry_links_resolve():
    from jaxstro.registry.links import _link_failures, load_registry

    assert [
        x for x in _link_failures(load_registry(registry_root())) if "MOE" in x
    ] == []


# ---------------------------------------------------------------- Table 13 internal
def test_table13_has_115_cells_and_12_upper_limits():
    b = bundle()
    t = b.equations["EQ-MOE-TABLE13"]
    assert len(t.coefficient_ids) == 115 == len(set(t.coefficient_ids))
    assert sum(i.endswith("-UL") for i in t.coefficient_ids) == 12
    assert all(
        b.coefficients[i].source_ids == ("moe2017",)
        or b.coefficients[i].source_ids == ["moe2017"]
        for i in t.coefficient_ids
    )


def test_table13_multiplicity_fractions_sum_to_one_eq29():
    total = row("FN0") + row("FN1") + row("FN2P")
    np.testing.assert_allclose(total, 1.0, atol=1e-12)
    single = f("EQ-MOE-SINGLE-FRACTION", "Fn1_md", "Fn2_md", "Fn3_md")
    for j in range(5):  # F_n>=2 lumped into the n=2 slot for Eq.29
        assert float(single(row("FN1")[j], row("FN2P")[j], 0)) == pytest.approx(
            row("FN0")[j], abs=1e-12
        )


@pytest.mark.parametrize("j", [2, 3, 4])
def test_early_type_fn0_from_truncated_poisson_eq28(j):
    """p.43: early-type F_n from a Poisson law truncated to n=0..3 whose mean (Eq.28)
    reproduces f_mult;q>0.1. Its F_n=0 lies within the printed uncertainty."""
    fmult = row("FMULT")[j]
    mean = lambda lam: (
        sum(n * lam**n / mp.factorial(n) for n in range(4))
        / sum(  # noqa: E731
            lam**n / mp.factorial(n) for n in range(4)
        )
    )
    lam = mp.findroot(lambda x: mean(x) - fmult, 1.0)
    Z = sum(lam**n / mp.factorial(n) for n in range(4))
    Fn = [lam**n / mp.factorial(n) / Z for n in range(4)]
    eq28 = f("EQ-MOE-MULT-FREQ-Q01", "Fn1_md", "Fn2_md", "Fn3_md")
    assert float(eq28(*Fn[1:])) == pytest.approx(fmult, rel=1e-12)
    v, s, _ = cell("FN0", COLS[j])
    assert abs(float(Fn[0]) - v) <= s


# ---------------------------------------------------------------- Table 13 vs the fits
def _ftwin_fit(m1, logp):
    short = float(f("EQ-MOE-FTWIN-SHORT", "M1_md")(m1))
    lpt = float(f("EQ-MOE-LOGPTWIN", "M1_md")(m1))
    return float(
        f("EQ-MOE-FTWIN", "logP_md", "Ftwinshort_md", "logPtwin_md")(logp, short, lpt)
    )


def test_table13_ftwin_cells_follow_eqs5_to_7():
    for i, lp in enumerate(LOGP):
        for j, (col, m1) in enumerate(zip(COLS, MASSES)):
            v, _, ul = cell(f"FTWIN{lp}", col)
            fit = _ftwin_fit(m1, lp)
            if ul:
                assert fit == 0.0  # every "<0.03" cell is exactly 0 in Eq.5
            elif (col, lp) == ("ALB", 3):
                assert (
                    fit == pytest.approx(0.0935, abs=1e-4) and v == 0.10
                )  # the one mismatch
            else:
                assert round(fit, 2) == pytest.approx(v, abs=0.006)


def _gl_fit(m1, lp):
    if m1 == 1.0:
        return float(f("EQ-MOE-GLARGEQ-SOLAR", "logP_md")(lp))
    if m1 == 3.5:
        return float(f("EQ-MOE-GLARGEQ-AB", "logP_md")(lp))
    return float(f("EQ-MOE-GLARGEQ-EARLY", "logP_md")(lp))


def _gs_fit(m1, lp):
    if m1 == 1.0:
        return float(f("EQ-MOE-GSMALLQ-SOLAR", "logP_md")(lp))
    if m1 == 3.5:
        return float(f("EQ-MOE-GSMALLQ-AB", "logP_md")(lp))
    return float(f("EQ-MOE-GSMALLQ-EARLY", "logP_md")(lp))


def test_table13_gamma_cells_follow_eqs9_to_15():
    for lp in LOGP:
        for col, m1 in zip(COLS, MASSES):
            assert _gl_fit(m1, lp) == pytest.approx(cell(f"GL{lp}", col)[0], abs=1e-12)
            # Eq.14 at 3.5 Msun gives 0.05 (log P=3) and -0.55 (log P=5): printed 0.1, -0.5
            assert _gs_fit(m1, lp) == pytest.approx(cell(f"GS{lp}", col)[0], abs=0.051)


def test_table13_eta_cells_vs_eqs17_18_as_production_applies_them():
    ecc = MoeEccentricity()
    worst = 0.0
    for lp in (2, 4):
        for col, m1 in zip(COLS, MASSES):
            v, s, _ = cell(f"ETA{lp}", col)
            got = float(ecc.eta(jnp.array([10.0**lp]), jnp.array([m1]))[0])
            worst = max(worst, abs(got - v))
            assert abs(got - v) <= s
    assert worst == pytest.approx(
        0.6 + 1 / 6 - 0.6, abs=1e-3
    )  # mid-B log P=2: 0.767 vs 0.6


# ---------------------------------------------------------------- production grids
def test_production_table_grids_equal_table13_cells():
    """The statistics production still reads from Table 13: companion frequency per
    dex and the multiplicity fraction 1 - F_n=0."""
    for i, lp in enumerate(LOGP):
        np.testing.assert_array_equal(
            np.asarray(md._COMPANION_FREQ[i]), row(f"FLOGP{lp}")
        )
    np.testing.assert_allclose(
        np.asarray(md._MULTIPLICITY_FRACTION), 1 - row("FN0"), atol=1e-15
    )
    assert md._MOE_EVAL_MASSES == tuple(MASSES)


def _bridge(m1, solar, ab, early):
    """The paper's M1 prescription (pp.36-37): solar fit to 1.2 Msun, linear in M1 to
    the A/late-B fit at 3.5, linear to the early-type fit at 6.0, early above."""
    if m1 <= 1.2:
        return solar
    if m1 <= 3.5:
        w = (m1 - 1.2) / 2.3
        return (1 - w) * solar + w * ab
    if m1 <= 6.0:
        w = (m1 - 3.5) / 2.5
        return (1 - w) * ab + w * early
    return early


@pytest.mark.parametrize("m1", [0.9, 1.2, 2.0, 3.5, 4.7, 6.0, 6.4, 7.0, 15.0, 28.0])
@pytest.mark.parametrize("logp", [0.3, 1.0, 1.25, 2.0, 2.7, 3.0, 4.2, 5.0, 5.55, 6.8])
def test_production_q_law_parameters_are_the_registered_fits(m1, logp):
    q = md.MoeDiStefano2017Full()
    P, M = jnp.array([10.0**logp]), jnp.array([m1])
    eq = {
        k: f(k, "logP_md")
        for k in (
            "EQ-MOE-GLARGEQ-SOLAR",
            "EQ-MOE-GLARGEQ-AB",
            "EQ-MOE-GLARGEQ-EARLY",
            "EQ-MOE-GSMALLQ-SOLAR",
            "EQ-MOE-GSMALLQ-AB",
            "EQ-MOE-GSMALLQ-EARLY",
        )
    }
    gl = _bridge(
        m1, *(float(eq[f"EQ-MOE-GLARGEQ-{s}"](logp)) for s in ("SOLAR", "AB", "EARLY"))
    )
    gs = _bridge(
        m1, *(float(eq[f"EQ-MOE-GSMALLQ-{s}"](logp)) for s in ("SOLAR", "AB", "EARLY"))
    )
    assert float(q.gamma_largeq(P, M)[0]) == pytest.approx(gl, abs=1e-13)
    assert float(q.gamma_smallq(P, M)[0]) == pytest.approx(gs, abs=1e-13)
    assert float(q.f_twin(P, M)[0]) == pytest.approx(_ftwin_fit(m1, logp), abs=1e-13)


def test_between_nodes_production_follows_the_fits_not_the_table():
    """Two points where linear interpolation of Table 13 would be off the fits."""
    q = md.MoeDiStefano2017Full()
    gl = float(q.gamma_largeq(jnp.array([100.0]), jnp.array([12.0]))[0])
    assert gl == pytest.approx(-1.4, abs=1e-12)  # Eq. 11; table interpolation -1.1
    ft = float(q.f_twin(jnp.array([10**1.25]), jnp.array([7.0]))[0])
    assert ft == pytest.approx(_ftwin_fit(7.0, 1.25), abs=1e-13)  # 0.0866; table 0.149


def test_period_shape_integral_reproduces_fmult():
    """Eq.1 analogue for q>0.1: the trapezoid integral of production's f_logP shape
    over 0.2<log P<8 matches Table 13 f_mult;q>0.1 within its printed uncertainty."""
    p = md.MoePeriod()
    for col, m1 in zip(COLS, MASSES):
        v, s, _ = cell("FMULT", col)
        assert abs(float(p.shape_integral(8.0, jnp.asarray(m1))) - v) <= s


# ---------------------------------------------------------------- production q law
@pytest.mark.parametrize(
    "m1,logp", [(1.0, 1.0), (3.5, 3.0), (7.0, 1.0), (28.0, 6.0), (2.0, 2.2)]
)
def test_production_pdf_is_eq2_plus_twin_excess(m1, logp):
    q = md.MoeDiStefano2017Full()
    P, M = jnp.array([10.0**logp]), jnp.array([m1])
    gs, gl, ft = (float(x(P, M)[0]) for x in (q.gamma_smallq, q.gamma_largeq, q.f_twin))
    law = f("EQ-MOE-QLAW", "q_md", "gs_md", "gl_md")
    n_large = mp.quad(lambda x: law(x, gs, gl), [0.3, 1.0])
    n_small = mp.quad(lambda x: law(x, gs, gl), [0.1, 0.3])
    n_twin = ft / (1 - ft) * n_large
    twin = f("EQ-MOE-TWIN-DEFINITION", "Ntwin_md", "Nlarge_md")
    assert float(twin(n_twin, n_large)) == pytest.approx(ft, abs=1e-15)
    Z = n_small + n_large + n_twin
    for qv in (0.12, 0.29, 0.31, 0.7, 0.96, 0.999):
        ref = (law(qv, gs, gl) + (n_twin / 0.05 if qv >= 0.95 else 0)) / Z
        got = float(q.pdf(jnp.asarray(qv), M, P)[0])
        assert got == pytest.approx(float(ref), rel=1e-12)
    # realized twin fraction of the q>0.3 population equals F_twin (Table 1 definition)
    above = 1 - float(q.cdf(jnp.asarray(0.3), M, P)[0])
    pl_twin_window = float(mp.quad(lambda x: law(x, gs, gl), [0.95, 1.0]) / Z)
    excess = 1 - float(q.cdf(jnp.asarray(0.95), M, P)[0]) - pl_twin_window
    assert excess / above == pytest.approx(ft, abs=1e-12)


def test_binary_probability_is_one_minus_fn0():
    """Eq.29: above 0.8 Msun the stellar-companion probability is 1-F_n=0;q>0.1 at the
    evaluation masses (q floor max(0.1, 0.08/M1)=0.1 there), linear in log M1 between."""
    j = StellarCompanionJoint.default()
    got = np.asarray(j.binary_probability(jnp.array(MASSES + [2.0])))
    np.testing.assert_allclose(got[:5], 1 - row("FN0"), rtol=1e-12)
    w = np.log10(2.0 / 1.0) / np.log10(3.5)
    assert got[5] == pytest.approx((1 - w) * 0.40 + w * 0.59, rel=1e-12)


# ---------------------------------------------------------------- eccentricity
def test_production_emax_is_eq3():
    emax = f("EQ-MOE-EMAX", "P_md")
    P = np.array([2.5, 10.0, 100.0, 1e4, 1e8])
    got = np.asarray(MoeEccentricity().e_max_of_period(jnp.asarray(P)))
    np.testing.assert_allclose(got, [float(emax(p)) for p in P], rtol=1e-14)
    assert float(MoeEccentricity().e_max_of_period(jnp.array([2.0, 1.0]))[1]) == 0.0


@pytest.mark.parametrize("m1", [0.5, 1.0, 3.0, 4.0, 5.5, 7.0, 30.0])
def test_production_eta_is_eqs17_18_with_linear_m1_bridge(m1):
    late, early = f("EQ-MOE-ETA-LATE", "logP_md"), f("EQ-MOE-ETA-EARLY", "logP_md")
    w = min(max((m1 - 3.0) / 4.0, 0.0), 1.0)  # production's choice: linear in M1
    for lp in (0.7, 1.5, 3.0, 5.5, 8.0):
        ref = (1 - w) * float(late(lp)) + w * float(early(lp))
        got = float(MoeEccentricity().eta(jnp.array([10.0**lp]), jnp.array([m1]))[0])
        assert got == pytest.approx(ref, rel=1e-13)
    assert (
        float(MoeEccentricity().eta(jnp.array([10**0.4]), jnp.array([m1]))[0])
        == -np.inf
    )
