"""Tout et al. (1996) ZAMS radius fit: transcribed Table 2 and Eqs.2 and 4 versus production zams_radius."""

import jax.numpy as jnp
import numpy as np
import pytest
from jaxstro.registry import load_source

from progenax import stellar
from progenax.registry import registry_root

from ._helpers import equation, fn

SRC = "tout1996"
ROWS = ("THETA", "IOTA", "KAPPA", "LAMBDA", "MU", "NU", "XI", "OMICRON", "PI")


def _bundle():
    return load_source(registry_root(), SRC)


def test_pinned():
    s = _bundle().source
    assert s.pdf_sha256.startswith("3394aa62") and s.verification == "cross-verified"


def test_every_table2_cell_is_registered_and_equals_production():
    b = _bundle()
    table = b.equations["EQ-TOUT1996-RADIUS-COEFFICIENT-TABLE"]
    assert len(table.coefficient_ids) == 45 and set(table.coefficient_ids) <= set(
        b.coefficients
    )
    prod = {  # production tuple row order: theta, iota, kappa, lambda, mu, xi, omicron, pi (nu separate)
        "THETA": stellar._TOUT_R_COEFFS[0],
        "IOTA": stellar._TOUT_R_COEFFS[1],
        "KAPPA": stellar._TOUT_R_COEFFS[2],
        "LAMBDA": stellar._TOUT_R_COEFFS[3],
        "MU": stellar._TOUT_R_COEFFS[4],
        "XI": stellar._TOUT_R_COEFFS[5],
        "OMICRON": stellar._TOUT_R_COEFFS[6],
        "PI": stellar._TOUT_R_COEFFS[7],
        "NU": (stellar._TOUT_R_NU, 0.0, 0.0, 0.0, 0.0),
    }
    for row in ROWS:
        for col, pv in zip("ABCDE", prod[row]):
            reg = b.coefficients[f"TOUT1996-R-{row}-{col}"].value
            assert reg == pv, (row, col, reg, pv)
    assert b.coefficients["TOUT1996-ZSUN"].value == stellar._Z_SUN == 0.02


def test_known_printed_cells_spot_check_against_the_render():
    """Cells re-read from the 200 dpi render of printed p.258 (independent of the generator)."""
    c = _bundle().coefficients
    assert c["TOUT1996-R-KAPPA-B"].value == -7.11727086
    assert c["TOUT1996-R-OMICRON-D"].value == -40.05386135
    assert c["TOUT1996-R-PI-E"].value == -0.00007671
    assert c["TOUT1996-R-NU-A"].value == 0.01077422
    assert c["TOUT1996-R-LAMBDA-C"].value == -0.00923418


def _coeffs_at(Z):
    """Eq.4 for each row, evaluated from the registered coefficients (nu held at its a' value)."""
    b = _bundle()
    poly = equation(SRC, "EQ-TOUT1996-RADIUS-COEFFICIENT-POLY")
    f = fn(poly, "a_t", "b_t", "c_t", "d_t", "e_t", "Z_t", "Zsun_t")
    zs = b.coefficients["TOUT1996-ZSUN"].value
    out = {}
    for row in ROWS:
        v = [b.coefficients[f"TOUT1996-R-{row}-{col}"].value for col in "ABCDE"]
        out[row] = v[0] if row == "NU" else float(f(*v, Z, zs))
    return out


@pytest.mark.parametrize("Z", [1e-4, 3e-4, 1e-3, 4e-3, 0.01, 0.02, 0.03])
def test_production_zams_radius_equals_registered_eq2_with_eq4_coefficients(Z):
    rad = equation(SRC, "EQ-TOUT1996-RADIUS")
    f = fn(
        rad,
        "M_t",
        "theta_t",
        "iota_t",
        "kappa_t",
        "lambda_t",
        "mu_t",
        "nu_t",
        "xi_t",
        "omicron_t",
        "pi_t",
    )
    c = _coeffs_at(Z)
    masses = np.array(
        [0.08, 0.1, 0.3, 0.52, 1.0, 1.33, 2.0, 5.0, 20.0, 60.0, 100.0, 150.0]
    )
    ref = np.array(
        [
            float(
                f(
                    m,
                    c["THETA"],
                    c["IOTA"],
                    c["KAPPA"],
                    c["LAMBDA"],
                    c["MU"],
                    c["NU"],
                    c["XI"],
                    c["OMICRON"],
                    c["PI"],
                )
            )
            for m in masses
        ]
    )
    got = np.asarray(stellar.zams_radius(jnp.asarray(masses), Z))
    np.testing.assert_allclose(got, ref, rtol=1e-11)


def test_at_solar_z_the_coefficients_are_the_a_column():
    c = _coeffs_at(0.02)
    for row in ROWS:
        assert c[row] == _bundle().coefficients[f"TOUT1996-R-{row}-A"].value


def test_denominator_positive_over_the_fitted_z_range_and_eq2_structure():
    """The paper requires positive coefficients for analyticity (p.258); check it across Z and M."""
    for Z in np.geomspace(1e-4, 0.03, 25):
        c = _coeffs_at(float(Z))
        assert all(v > 0 for v in c.values()), (Z, c)  # all nine coefficients positive
        M = np.geomspace(0.01, 500, 400)
        den = (
            c["NU"]
            + c["XI"] * M**2
            + c["OMICRON"] * M**8.5
            + M**18.5
            + c["PI"] * M**19.5
        )
        assert np.all(den > 0), Z
        assert np.all(np.asarray(stellar.zams_radius(jnp.asarray(M), float(Z))) > 0), Z


def test_mass_extrapolation_is_performed_and_metallicity_extrapolation_raises():
    # Anna 2026-12-11: extrapolate in mass with provenance. Production does so below 0.1 and above 100 Msun.
    r = np.asarray(stellar.zams_radius(jnp.asarray([0.08, 0.1, 100.0, 150.0]), 0.02))
    assert np.all(np.isfinite(r)) and np.all(r > 0)
    eq = equation(SRC, "EQ-TOUT1996-RADIUS")
    lim = eq.record.validity.limits
    assert (lim["M_t"].lower, lim["M_t"].upper) == (0.1, 100.0)
    assert (lim["Z_t"].lower, lim["Z_t"].upper) == (1e-4, 0.03)
    for bad in (
        5e-5,
        0.04,
    ):  # the paper forbids metallicity extrapolation 'at all costs' (p.262)
        with pytest.raises(Exception):
            stellar.zams_radius(jnp.asarray([1.0]), bad)
