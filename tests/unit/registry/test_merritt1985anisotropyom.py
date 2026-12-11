"""Merritt (1985) Eddington inversion and Osipkov-Merritt (Type I) relations: registered
expressions versus independent numerical evaluation, Merritt's own Plummer results (Eqs.42,
45 in the sibling bundle) and the production Engine-B Eddington DF and OM velocity stretch.

The registered operators contain Derivative(Integral(...)); sympy's own ``doit`` of that
integral has a sign error for symbols declared negative (checked: it returned
+256/63 (-E)^(9/2) for -5U^4/sqrt(U-E), whose integral is negative), so the registered
operator is applied numerically with mpmath, reading prefactor, integrand and limits from
the registered sympy tree.
"""

import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
import sympy as sp
from jaxstro.registry import load_source
from jaxstro.registry.symbolic import build_equation

from progenax.kinematics.eddington import assign_om_directions
from progenax.kinematics.eddington_df import EddingtonDF
from progenax.profiles import PlummerProfile
from progenax.profiles.shared_poisson import SharedPoissonSolution
from progenax.registry import registry_root

SRC = "merritt1985anisotropyom"
PDF = Path("/Users/anna/brain/knowledge/library/merritt1985anisotropy.pdf")
mp.mp.dps = 50


def eq(eid, src=SRC):
    return build_equation(load_source(registry_root(), src), eid)


def apply_operator(eid, rho_of_U, energies):
    """Registered Eddington-type operator (Eq.2 or Eq.11) applied to rho(U) at Merritt
    energies E<0, by quadrature of the registered integrand and a numerical E-derivative."""
    e = eq(eid)
    outer = next(
        d for d in e.expression.atoms(sp.Derivative) if isinstance(d.expr, sp.Integral)
    )
    prefactor = mp.mpf(sp.N(sp.simplify(e.expression / outer), 50))
    integral = outer.expr
    ((var, lo, hi),) = integral.limits
    energy = outer.variables[0]
    undefined = next(iter(integral.function.atoms(sp.core.function.AppliedUndef))).func
    integrand = integral.function.replace(
        undefined, sp.Lambda(var, rho_of_U(var))
    ).doit()
    f_integrand = sp.lambdify([var, energy], integrand, "mpmath")
    f_lo = sp.lambdify([energy], lo, "mpmath")
    f_hi = sp.lambdify([energy], hi, "mpmath")

    def inner(E):
        return mp.quad(lambda u: f_integrand(u, E), [f_lo(E), f_hi(E)])

    return [
        prefactor * mp.diff(inner, mp.mpf(E), h=mp.mpf(10) ** -12) for E in energies
    ]


def flt(x):
    return sp.Float(x, 50)


def test_source_is_pinned():
    source = load_source(registry_root(), SRC).source
    assert source.verification == "agent-verified"
    assert source.pdf_sha256.startswith("5086be05a1c28ce3")
    if PDF.exists():
        assert hashlib.sha256(PDF.read_bytes()).hexdigest() == source.pdf_sha256


# ---------------------------------------------------------------------------------------
# Eddington inversion: identities and Merritt's own Plummer DF
# ---------------------------------------------------------------------------------------


def test_eq2_inverts_eq1_for_a_power_law_in_potential():
    """rho=(-U)^5: f(E) from the registered Eq.2 (numerically) is 32 sqrt2/(7 pi^2) (-E)^(7/2),
    and the registered Eq.1 maps that f back onto rho (round trip, no clip)."""
    energies = [-0.3, -1.0, -2.5]
    f_reg = apply_operator("EQ-MERRITT1985-INV-EDDINGTON", lambda U: -(U**5), energies)
    analytic = lambda E: 32 * mp.sqrt(2) / (7 * mp.pi**2) * (-E) ** mp.mpf(3.5)
    for E, f in zip(energies, f_reg):
        assert float(f / analytic(mp.mpf(E)) - 1) == pytest.approx(0.0, abs=1e-12)
    # Eq.1: rho(U) = 4 pi int_U^0 dE sqrt(2 (E-U)) f(E)
    e1 = eq("EQ-MERRITT1985-INV-ISO-DENSITY")
    integrand = sp.lambdify(
        [e1.symbols["E_neg"], e1.symbols["U_pot"]],
        e1.expression.atoms(sp.Integral)
        .pop()
        .function.replace(
            sp.Function("f_df"),
            sp.Lambda(
                e1.symbols["E_neg"],
                32
                * sp.sqrt(2)
                / (7 * sp.pi**2)
                * (-e1.symbols["E_neg"]) ** sp.Rational(7, 2),
            ),
        ),
        "mpmath",
    )
    for U in (-0.4, -1.7):
        rho = 4 * mp.pi * mp.quad(lambda E: integrand(E, mp.mpf(U)), [mp.mpf(U), 0])
        assert float(rho / (-mp.mpf(U)) ** 5 - 1) == pytest.approx(0.0, abs=1e-12)


@pytest.fixture(scope="module")
def merritt_plummer():
    """Merritt (1985) Eqs.39-42 and 45 from the sibling bundle (skipped if absent)."""
    try:
        src = load_source(registry_root(), "merritt1985anisotropy")
        return {
            k: build_equation(src, k)
            for k in (
                "EQ-MERRITT1985-PLUMMER-DENSITY",
                "EQ-MERRITT1985-PLUMMER-POTENTIAL",
                "EQ-MERRITT1985-PLUMMER-DF-ISO",
                "EQ-MERRITT1985-OM-DF",
            )
        }
    except Exception as error:  # pragma: no cover - depends on the sibling bundle
        pytest.skip(f"sibling bundle merritt1985anisotropy unavailable: {error}")


def _plummer_rho_of_U(eqs, G=1.0, s0=1.0, r0=1.0):
    """rho(U) from Merritt's Eq.39 (density) and Eq.40 (potential, U=-6 s0^2 (1+r^2/r0^2)^(-1/2))
    by eliminating r: (1+r^2/r0^2)^(-1/2) = -U/(6 s0^2)."""
    dens, pot = (
        eqs["EQ-MERRITT1985-PLUMMER-DENSITY"],
        eqs["EQ-MERRITT1985-PLUMMER-POTENTIAL"],
    )
    r = dens.symbols["r"]
    # Eq.40 consistency: U at r=0 is -6 s0^2
    assert (
        pot.expression.subs({pot.symbols["sigma_0"]: s0, pot.symbols["r"]: 0})
        == -6 * s0**2
    )
    sub = {dens.symbols["G"]: G, dens.symbols["sigma_0"]: s0, dens.symbols["r_0"]: r0}
    rho_r = dens.expression.subs(sub)

    def rho_of_U(Uvar):
        r2 = r0**2 * ((6 * s0**2 / (-Uvar)) ** 2 - 1)
        return rho_r.subs(r, sp.sqrt(r2))

    return rho_of_U


def test_eq2_of_merritt_plummer_density_is_merritt_eq42(merritt_plummer):
    """The registered Eq.2 applied to Merritt's Plummer rho(U) gives his printed f(E), Eq.42."""
    rho_of_U = _plummer_rho_of_U(merritt_plummer)
    df = merritt_plummer["EQ-MERRITT1985-PLUMMER-DF-ISO"]
    energies = [-0.5, -2.0, -4.5, -5.9]
    ref = apply_operator("EQ-MERRITT1985-INV-EDDINGTON", rho_of_U, energies)
    f = sp.lambdify(
        [df.symbols[n] for n in ("G", "r_0", "sigma_0", "E_neg")],
        df.expression,
        "mpmath",
    )
    for E, got in zip(energies, ref):
        assert float(got / f(1, 1, 1, mp.mpf(E)) - 1) == pytest.approx(0.0, abs=1e-11)


@pytest.mark.parametrize("r_a", [1.2, 3.0])
def test_eq11_of_merritt_plummer_is_merritt_eq45(merritt_plummer, r_a):
    """Type I inversion (Eq.9 augmented density, Eq.11) of the Plummer sphere equals
    Merritt's printed OM distribution function, Eq.45 (r_a >= 3 r_0/4 keeps it positive)."""
    rho_iso = _plummer_rho_of_U(merritt_plummer)
    aug = eq("EQ-MERRITT1985-INV-OM-AUGMENTED-DENSITY")

    def rho_I(Uvar):
        r2 = (6 / (-Uvar)) ** 2 - 1  # (1+r^2)^(-1/2) = -U/6
        return aug.expression.subs(
            {
                aug.symbols["rho_aug"]: rho_iso(Uvar),
                aug.symbols["r"]: sp.sqrt(r2),
                aug.symbols["r_a"]: r_a,
            }
        )

    f45 = merritt_plummer["EQ-MERRITT1985-OM-DF"]
    energies = [-0.8, -2.0, -4.0, -5.5]
    ref = apply_operator("EQ-MERRITT1985-INV-OM-INVERSION", rho_I, energies)
    f = sp.lambdify(
        [f45.symbols[n] for n in ("G", "r_0", "sigma_0", "r_a", "Q_neg")],
        f45.expression,
        "mpmath",
    )
    for E, got in zip(energies, ref):
        assert float(got / f(1, 1, 1, r_a, mp.mpf(E)) - 1) == pytest.approx(
            0.0, abs=1e-11
        )


# ---------------------------------------------------------------------------------------
# production Engine B (EddingtonDF) against the registered inversion
# ---------------------------------------------------------------------------------------

_RT = 10.0
_A_PLUMMER = 1.0 / np.sqrt(2.0 ** (2.0 / 3.0) - 1.0)  # r_h giving scale radius 1


@pytest.fixture(scope="module")
def plummer_pot():
    return SharedPoissonSolution([PlummerProfile(r_h=_A_PLUMMER)], [1.0], _RT)


def _closed_forms():
    """Truncated Plummer (scale radius 1, G=1, unit truncated mass), potential zero at r_t:
    Psi=A[(1+r^2)^(-1/2)-c], rho=(1+r^2)^(-5/2)/Mt; so s=(Psi/A+c)=(1+r^2)^(-1/2)."""
    Mt = 4.0 * np.pi / 3.0 * _RT**3 / (1.0 + _RT**2) ** 1.5
    return Mt, 1.0 / np.sqrt(1.0 + _RT**2), (4.0 * np.pi / 3.0) / Mt


def test_closed_forms_match_the_production_shared_solution(plummer_pot):
    Mt, c, A = _closed_forms()
    r = np.array([0.05, 0.5, 1.0, 3.0, 8.0])
    psi = np.asarray(plummer_pot.potential(jnp.asarray(r)))
    rho = np.asarray(plummer_pot.component_density(jnp.asarray(r))[:, 0])
    np.testing.assert_allclose(psi, A * ((1.0 + r**2) ** -0.5 - c), rtol=1e-9)
    np.testing.assert_allclose(rho, (1.0 + r**2) ** -2.5 / Mt, rtol=1e-9)
    assert float(plummer_pot.Psi0) == pytest.approx(A * (1.0 - c), rel=1e-12)


def _energies(pot):
    return np.array([1e-3, 0.05, 0.3, 0.6, 0.9, float(pot.Psi0)])


def test_production_isotropic_df_is_registered_eq2(plummer_pot):
    """EddingtonDF.F = sqrt(e) f(e) with f from the registered Eq.2 applied to the exact
    truncated-Plummer rho(Psi); production certifies DF_RTOL=1e-9 (measured 3e-10)."""
    Mt, c, A = _closed_forms()
    rho = lambda U: ((-U) / flt(A) + flt(c)) ** 5 / flt(Mt)
    es = _energies(plummer_pot)
    ref = apply_operator("EQ-MERRITT1985-INV-EDDINGTON", rho, -es)
    df = EddingtonDF(plummer_pot, 0)
    got = np.asarray(df.F(jnp.asarray(es)))
    want = np.sqrt(es) * np.array([float(x) for x in ref])
    np.testing.assert_allclose(got, want, rtol=1e-9)
    # r_a = inf is the isotropic component exactly (stretch 1, rho_Q = rho)
    inf = EddingtonDF(plummer_pot, 0, np.inf)
    np.testing.assert_array_equal(np.asarray(inf.coeffs), np.asarray(df.coeffs))


def test_production_om_df_is_registered_eq9_eq11(plummer_pot):
    """EddingtonDF(r_a=3) = Eq.11 applied to rho_I=(1+r^2/r_a^2) rho (Eq.9) as a function of
    Psi through r^2=s^-2-1; E_prod=-Q_+."""
    Mt, c, A = _closed_forms()
    r_a = 3.0
    aug = eq("EQ-MERRITT1985-INV-OM-AUGMENTED-DENSITY")

    def rho_I(U):
        s = (-U) / flt(A) + flt(c)
        return aug.expression.subs(
            {
                aug.symbols["rho_aug"]: s**5 / flt(Mt),
                aug.symbols["r"]: sp.sqrt(s**-2 - 1),
                aug.symbols["r_a"]: r_a,
            }
        )

    es = _energies(plummer_pot)
    ref = apply_operator("EQ-MERRITT1985-INV-OM-INVERSION", rho_I, -es)
    df = EddingtonDF(plummer_pot, 0, r_a)
    got = np.asarray(df.F(jnp.asarray(es)))
    want = np.sqrt(es) * np.array([float(x) for x in ref])
    np.testing.assert_allclose(got, want, rtol=1e-9)
    assert float(df.margin) >= 0.0


# ---------------------------------------------------------------------------------------
# Osipkov-Merritt velocity construction
# ---------------------------------------------------------------------------------------


def test_registered_q_forms_agree():
    """Eq.4a with E=(v_r^2+v_t^2)/2+U and J=r v_t is Eq.4b."""
    qa, qb = eq("EQ-MERRITT1985-INV-OM-Q"), eq("EQ-MERRITT1985-INV-OM-Q-SPHEROID")
    vr, vt, U, r, ra = (qb.symbols[n] for n in ("vr_me", "vt_me", "U_pot", "r", "r_a"))
    q4a = qa.expression.subs(
        {
            qa.symbols["E_neg"]: (vr**2 + vt**2) / 2 + U,
            qa.symbols["Jsq_ang"]: r**2 * vt**2,
        }
    )
    assert sp.simplify(q4a - qb.expression) == 0


def test_beta_follows_from_the_dispersion_ratio():
    ratio, beta = (
        eq("EQ-MERRITT1985-INV-OM-DISPERSION-RATIO"),
        eq("EQ-MERRITT1985-INV-OM-BETA"),
    )
    r, ra = ratio.symbols["r"], ratio.symbols["r_a"]
    # beta = 1 - sigma_t^2/sigma_r^2 = 1 - 1/ratio
    assert (
        sp.simplify(
            1
            - 1 / ratio.expression
            - beta.expression.subs({beta.symbols["r"]: r, beta.symbols["r_a"]: ra})
        )
        == 0
    )
    assert beta.expression.subs(beta.symbols["r"], 0) == 0
    assert sp.limit(beta.expression, beta.symbols["r"], sp.oo) == 1


@pytest.mark.parametrize("r_a", [0.7, 3.0])
@pytest.mark.parametrize("radius", [0.0, 0.3, 3.0, 40.0])
def test_assign_om_directions_realizes_spheroid_and_dispersion_ratio(
    monkeypatch, r_a, radius
):
    """For every direction, v_r^2+(1+r^2/r_a^2) v_t^2 = s^2 (registered Eq.4b with 2(Q-U)=s^2);
    averaging over an orthonormal triad (the exact isotropic second moment) gives
    <v_r^2>/(<v_t^2>/2) = 1+r^2/r_a^2 (registered Eq.15)."""
    monkeypatch.setattr(jax.random, "normal", lambda key, shape: jnp.eye(3))
    speed = 1.7
    positions = jnp.tile(jnp.array([0.0, radius, 0.0]), (3, 1))
    v = np.asarray(
        assign_om_directions(jax.random.PRNGKey(0), positions, jnp.full(3, speed), r_a)
    )
    rhat = np.array([0.0, 1.0, 0.0])
    vr = v @ rhat
    vt2 = np.sum(v**2, axis=1) - vr**2
    qb = eq("EQ-MERRITT1985-INV-OM-Q-SPHEROID")
    for vr_i, vt2_i in zip(vr, vt2):
        two_q_minus_u = 2 * float(
            qb.expression.subs(
                {
                    qb.symbols["vr_me"]: vr_i,
                    qb.symbols["vt_me"]: np.sqrt(vt2_i),
                    qb.symbols["U_pot"]: 0,
                    qb.symbols["r"]: radius,
                    qb.symbols["r_a"]: r_a,
                }
            )
        )
        assert two_q_minus_u == pytest.approx(speed**2, rel=1e-13)
    ratio = eq("EQ-MERRITT1985-INV-OM-DISPERSION-RATIO")
    want = float(
        ratio.expression.subs({ratio.symbols["r"]: radius, ratio.symbols["r_a"]: r_a})
    )
    assert np.mean(vr**2) / (0.5 * np.mean(vt2)) == pytest.approx(want, rel=1e-13)
