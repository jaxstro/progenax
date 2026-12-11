"""Streaming-rotation velocity fields: registered local relations versus production.

The production docstrings cite Lynden-Bell (1960) and Binney and Tremaine (2008), neither held;
the bundle is a local construction (self-verified, pdf_unavailable), and these tests pin the
relations and the production code to each other.
"""

import jax.numpy as jnp
import numpy as np
import sympy as sp
from jaxstro.registry import load_source

from progenax.kinematics.rotation import (
    apply_differential_rotation,
    apply_solid_body_rotation,
)
from progenax.registry import registry_root

from ._helpers import equation, value

SRC = "progenaxrotation"


def test_source_is_local_and_declares_unread_references():
    s = load_source(registry_root(), SRC).source
    assert s.verification == "self-verified" and s.pdf_sha256 is None
    assert "not held" in s.pdf_unavailable and "Lynden-Bell" in s.pdf_unavailable


def _cyl(positions, axis):
    n = np.asarray(axis) / np.linalg.norm(axis)
    r = np.asarray(positions)
    z = r @ n
    perp = r - np.outer(z, n)
    return n, np.linalg.norm(perp, axis=1), perp


def _setup():
    rng = np.random.default_rng(7)
    pos = rng.normal(size=(40, 3)) * 2.0
    axis = np.array([0.3, -0.5, 2.0])  # not normalised: production normalises
    return pos, axis


def test_solid_body_matches_registered_vphi_and_is_azimuthal():
    eq = equation(SRC, "EQ-ROTATION-SOLIDBODY-VPHI")
    pos, axis = _setup()
    omega = 0.37
    v = np.asarray(
        apply_solid_body_rotation(
            jnp.zeros_like(pos), jnp.asarray(pos), omega, jnp.asarray(axis)
        )
    )
    n, R, perp = _cyl(pos, axis)
    expected = np.array([value(eq, omega_rot=omega, Rcyl_rot=float(r)) for r in R])
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), expected, rtol=1e-12)
    # purely azimuthal: no component along the axis or the cylindrical radial direction
    np.testing.assert_allclose(v @ n, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(v * perp, axis=1), 0.0, atol=1e-10)
    # sense: omega x r with omega along +axis
    np.testing.assert_allclose(v, np.cross(omega * n, pos), atol=1e-12)


def test_peaked_curve_matches_registered_vphi_and_is_azimuthal():
    eq = equation(SRC, "EQ-ROTATION-PEAKED-VPHI")
    pos, axis = _setup()
    vp, Rp = 1.7, 1.9
    v = np.asarray(
        apply_differential_rotation(
            jnp.zeros_like(pos), jnp.asarray(pos), vp, Rp, jnp.asarray(axis)
        )
    )
    n, R, perp = _cyl(pos, axis)
    expected = np.array(
        [value(eq, vpeak_rot=vp, Rpeak_rot=Rp, Rcyl_rot=float(r)) for r in R]
    )
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), expected, rtol=1e-12)
    np.testing.assert_allclose(v @ n, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(v * perp, axis=1), 0.0, atol=1e-10)
    # sense: counter-clockwise about +axis, v_phi_hat = axis x r / R
    phi_hat = np.cross(n, pos) / R[:, None]
    np.testing.assert_allclose(np.sum(v * phi_hat, axis=1), expected, rtol=1e-10)


def test_peaked_curve_shape_identities():
    eq = equation(SRC, "EQ-ROTATION-PEAKED-VPHI")
    v, R, vp, Rp = (
        eq.symbols[n] for n in ("vpeak_rot", "Rcyl_rot", "vpeak_rot", "Rpeak_rot")
    )
    f = eq.expression
    d1 = sp.diff(f, R)
    d2 = sp.diff(f, R, 2)
    assert sp.simplify(f.subs(R, 0)) == 0  # no rotation on the axis
    assert sp.simplify(f.subs(R, Rp) - vp) == 0  # v_phi(R_peak)=v_peak
    assert sp.simplify(d1.subs(R, Rp)) == 0  # stationary there
    assert sp.simplify(d2.subs(R, Rp)) == -vp / Rp**2  # a maximum
    assert sp.limit(f, R, sp.oo) == 0  # decays at large R
