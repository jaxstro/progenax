"""Cartwright and Whitworth (2004) s-bar, m-bar and Q versus production, with Table 1 anchors."""

import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.registry import load_source
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from progenax.diagnostics.mst import q_parameter
from progenax.diagnostics.substructure import compute_q_parameter
from progenax.registry import registry_root

from ._helpers import equation, value

SRC = "cartwright2004structure"
LOCAL = "progenaxstructurediag"


def _coef(name):
    return load_source(registry_root(), SRC).coefficients[name]


def test_pinned_and_table1_transcription():
    b = load_source(registry_root(), SRC)
    assert (
        b.source.pdf_sha256.startswith("b6d75d34")
        and b.source.verification == "cross-verified"
    )
    got = {k: (c.value, c.sigma) for k, c in b.coefficients.items()}
    want = {  # re-read from the rendered Table 1 (printed p.590)
        "CW04-Q-2D0": (0.74, 0.02),
        "CW04-Q-2D1": (0.85, 0.03),
        "CW04-Q-3D2": (0.93, 0.03),
        "CW04-Q-3D1": (0.84, 0.02),
        "CW04-Q-3D0": (0.79, 0.02),
        "CW04-Q-F25": (0.73, 0.06),
        "CW04-Q-F20": (0.61, 0.08),
        "CW04-Q-F15": (0.45, 0.09),
        "CW04-SBAR-2D0": (0.88, 0.03),
        "CW04-MBAR-2D0": (0.65, 0.02),
        "CW04-SBAR-3D0": (0.80, 0.02),
        "CW04-MBAR-3D0": (0.63, 0.02),
    }
    assert got == want


def test_table1_internal_consistency():
    """Q=m/s from the tabulated means agrees with the tabulated Q to the rounding of the table."""
    q = equation(SRC, "EQ-CW04-Q")
    for tag in ("2D0", "3D0"):
        qq = value(
            q,
            mbar_cw=_coef(f"CW04-MBAR-{tag}").value,
            sbar_cw=_coef(f"CW04-SBAR-{tag}").value,
        )
        assert abs(qq - _coef(f"CW04-Q-{tag}").value) < 0.02


def _mst_len(x):
    return minimum_spanning_tree(squareform(pdist(x))).sum()


def _registered_q(xy):
    """s-bar, m-bar, Q for 2D points, built from the registered equations with A=pi R^2."""
    sbar_eq = equation(SRC, "EQ-CW04-S-BAR")
    mbar_eq = equation(SRC, "EQ-CW04-M-BAR")
    q_eq = equation(SRC, "EQ-CW04-Q")
    area_eq = equation(LOCAL, "EQ-PROGENAX-Q-CLUSTER-AREA")
    n = len(xy)
    R = np.linalg.norm(xy - xy.mean(0), axis=1).max()
    sbar = value(sbar_eq, sep_cw=float(pdist(xy).mean()), Rcl_cw=float(R))
    A = value(area_eq, Rcl_cw=float(R))
    mbar = value(mbar_eq, Lmst_cw=float(_mst_len(xy)), Ncl_cw=n, Acl_cw=A)
    return sbar, mbar, value(q_eq, mbar_cw=mbar, sbar_cw=sbar)


def _sphere(rng, n, alpha):  # CW04 Eq.2
    r = ((3 - alpha) * rng.random(n) / 3) ** (1 / (3 - alpha))
    th, ph = np.arccos(2 * rng.random(n) - 1), 2 * np.pi * rng.random(n)
    return np.c_[
        r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)
    ]


def _disc(rng, n, alpha):  # CW04 Eq.1
    r = ((2 - alpha) * rng.random(n) / 2) ** (1 / (2 - alpha))
    ph = 2 * np.pi * rng.random(n)
    return np.c_[r * np.cos(ph), r * np.sin(ph)]


def test_production_equals_registered_decomposition_numpy_and_jax():
    rng = np.random.default_rng(3)
    x3 = _sphere(rng, 180, 1.0)
    _, _, q_ref = _registered_q(x3[:, :2])
    np.testing.assert_allclose(compute_q_parameter(x3), q_ref, rtol=1e-12)
    np.testing.assert_allclose(float(q_parameter(jnp.asarray(x3))), q_ref, rtol=1e-10)
    # 2D input is used as given
    x2 = _disc(rng, 150, 0.0)
    np.testing.assert_allclose(
        compute_q_parameter(x2), _registered_q(x2)[2], rtol=1e-12
    )


def test_production_3d_extension_matches_registered_normalisation():
    mbar3 = equation(LOCAL, "EQ-PROGENAX-Q3D-MBAR")
    sbar_eq = equation(SRC, "EQ-CW04-S-BAR")
    q_eq = equation(SRC, "EQ-CW04-Q")
    x = _sphere(np.random.default_rng(8), 160, 0.0)
    n = len(x)
    R = np.linalg.norm(x - x.mean(0), axis=1).max()
    V = 4 * np.pi * R**3 / 3
    m = value(mbar3, Lmst_cw=float(_mst_len(x)), Ncl_cw=n, Vcl_cw=V)
    s = value(sbar_eq, sep_cw=float(pdist(x).mean()), Rcl_cw=float(R))
    ref = value(q_eq, mbar_cw=m, sbar_cw=s)
    np.testing.assert_allclose(
        float(q_parameter(jnp.asarray(x), project=False)), ref, rtol=1e-10
    )


def test_degenerate_input_raises():
    """Q is undefined for fewer than 3 stars; the numpy version raises (the former 0.79
    placeholder, not in the paper, was removed 2026-12-13)."""
    with pytest.raises(ValueError, match="at least 3"):
        compute_q_parameter(np.array([[0.0, 0.0], [1.0, 0.0]]))


def test_production_reproduces_table1_anchors():
    """Mean Q over 100 clusters of 100-300 stars against Table 1, within the paper's own scatter.

    Measured offsets (seed 1, 2026-12-11): 2D0 -0.004, 2D1 -0.003, 3D0 -0.009, 3D1 -0.011, 3D2 -0.012:
    the 2D anchors agree within 0.005, the 3D radial anchors sit about 0.01 low (well inside the
    quoted standard deviations 0.02-0.03).
    """
    rng = np.random.default_rng(1)
    cases = [
        ("2D0", _disc, 0.0),
        ("2D1", _disc, 1.0),
        ("3D0", _sphere, 0.0),
        ("3D1", _sphere, 1.0),
        ("3D2", _sphere, 2.0),
    ]
    for tag, gen, alpha in cases:
        q = [
            compute_q_parameter(gen(rng, int(rng.integers(100, 301)), alpha))
            for _ in range(100)
        ]
        ref = _coef(f"CW04-Q-{tag}")
        assert abs(np.mean(q) - ref.value) < ref.sigma, (tag, np.mean(q), ref.value)


def test_table1_sbar_mbar_for_3d0_and_2d0():
    rng = np.random.default_rng(9)
    for tag, gen in (("2D0", _disc), ("3D0", _sphere)):
        sb, mb = [], []
        for _ in range(100):
            x = gen(rng, int(rng.integers(100, 301)), 0.0)[:, :2]
            s, m, _ = _registered_q(x)
            sb.append(s)
            mb.append(m)
        assert (
            abs(np.mean(sb) - _coef(f"CW04-SBAR-{tag}").value)
            < _coef(f"CW04-SBAR-{tag}").sigma
        )
        assert (
            abs(np.mean(mb) - _coef(f"CW04-MBAR-{tag}").value)
            < _coef(f"CW04-MBAR-{tag}").sigma
        )
