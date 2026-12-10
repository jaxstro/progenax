"""Stellar companions 0.08 Msun to O stars: Duchene & Kraus (2013) joined to Moe & Di Stefano (2017)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import progenax  # noqa: F401  (float64)
import progenax.imf.binary.stellar_companions as sc
from progenax.imf.binary import MoeJointOrbit, StellarCompanionJoint


@pytest.fixture(scope="module")
def joint():
    return StellarCompanionJoint.default()


def test_binary_probability_sources(joint):
    m = jnp.array([0.05, 0.08, 1.0, 3.5, 7.0, 12.0, 28.0, 100.0])
    f = np.asarray(joint.binary_probability(m))
    # no stellar companion is possible at or below 0.08 Msun
    assert f[0] == 0.0 and f[1] == 0.0
    # Moe & Di Stefano Table 13, 1 - F_{n=0}, at their evaluation masses; O value held
    np.testing.assert_allclose(f[2:], [0.40, 0.59, 0.76, 0.84, 0.94, 0.94], atol=1e-12)


@pytest.mark.parametrize(
    "m1, mf, gamma, a0, sig",
    [
        (np.sqrt(0.08 * 0.1), 0.22, 4.2, 4.5, 0.5),
        (np.sqrt(0.1 * 0.5), 0.26, 0.4, 5.3, 1.3),
    ],
)
def test_duchene_kraus_nodes_keep_only_stellar_companions(
    joint, m1, mf, gamma, a0, sig
):
    """f = MF * int_{0.08/M1}^1 (g+1) q^g P(0.2 < log P < 8 | q) dq, log P | q Gaussian
    about Kepler's P(a0, M1(1+q)); independent scipy quadrature with the CGS constants."""
    from jaxstro.constants import AU_CM, G_CGS, MSUN_G
    from scipy.integrate import quad
    from scipy.stats import norm

    def mu(q):
        a = a0 * AU_CM
        return np.log10(
            2 * np.pi * np.sqrt(a**3 / (G_CGS * MSUN_G * m1 * (1 + q))) / 86400.0
        )

    integrand = lambda q: (
        (gamma + 1)
        * q**gamma
        * (  # noqa: E731
            norm.cdf((8.0 - mu(q)) / sig) - norm.cdf((0.2 - mu(q)) / sig)
        )
    )
    pred = mf * quad(integrand, 0.08 / m1, 1.0, epsabs=1e-13, epsrel=1e-12)[0]
    f = float(joint.binary_probability(jnp.array([m1]))[0])
    # closed-form log P window and Gauss-Legendre in q: rounding-level agreement
    assert abs(f - pred) < 1e-13


def test_continuous_through_bridge_and_mds_edge(joint):
    m = jnp.exp(jnp.linspace(jnp.log(0.0894), jnp.log(2.0), 400))
    f = np.asarray(joint.binary_probability(m))
    assert np.max(np.abs(np.diff(f))) < 5e-3


def test_gauss_legendre_converged(joint, monkeypatch):
    m = jnp.array([0.0894, 0.15, 0.3, 0.6])
    ref = joint.binary_probability(m)
    x, w = np.polynomial.legendre.leggauss(64)
    monkeypatch.setattr(sc, "_GL_X", x)
    monkeypatch.setattr(sc, "_GL_W", w)
    np.testing.assert_allclose(joint.binary_probability(m), ref, atol=1e-14)


def test_q_law_at_m_dwarf_and_companion_floor(joint):
    n = 40000
    m1 = 0.15
    P, q, e = joint.sample(jax.random.PRNGKey(0), jnp.full(n, m1))
    gam = float(sc._interp_dk(jnp.log10(m1), sc._DK_GAMMA))
    x = 0.08 / m1
    qs = np.sort(np.asarray(q))
    ana = (qs ** (gam + 1) - x ** (gam + 1)) / (1 - x ** (gam + 1))
    assert np.max(np.abs(np.arange(1, n + 1) / n - ana)) < 1.63 / np.sqrt(n)
    assert float(jnp.min(q * m1)) >= 0.08 * (1 - 1e-12)
    sig = float(sc._interp_dk(jnp.log10(m1), sc._DK_SIGMA_LOGP))
    assert abs(float(jnp.std(jnp.log10(P))) - sig) < 0.05


def test_reproduces_moe_joint_law_above_0p8(joint):
    n = 40000
    for m1 in (1.0, 5.0):
        P1, q1, _ = joint.sample(jax.random.PRNGKey(3), jnp.full(n, m1))
        P2, q2, _ = MoeJointOrbit.default().sample(
            jax.random.PRNGKey(4), jnp.full(n, m1)
        )
        for a, b in ((jnp.log10(P1), jnp.log10(P2)), (q1, q2)):
            a, b = np.sort(np.asarray(a)), np.sort(np.asarray(b))
            z = np.concatenate([a, b])
            ks = (
                np.max(
                    np.abs(
                        np.searchsorted(a, z, "right") - np.searchsorted(b, z, "right")
                    )
                )
                / n
            )
            assert ks < 1.63 * np.sqrt(2 / n)


def test_no_companion_draws_stay_finite(joint):
    out = joint.sample(jax.random.PRNGKey(1), jnp.full(4, 0.05))
    assert all(bool(jnp.all(jnp.isfinite(o))) for o in out)
    g = jax.grad(lambda m: jnp.sum(joint.sample(jax.random.PRNGKey(1), m)[1]))(
        jnp.array([0.05, 0.3, 2.0])
    )
    assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize("m1", [0.15, 0.6, 1.0, 5.0, 40.0])
def test_draws_invert_the_exact_cdfs_to_rounding(joint, m1):
    """log P and q | log P are certified inverses of the exact CDFs: the CDF at the
    draw returns the uniform to rounding (measured <= 1.3e-15)."""
    n = 64
    key = jax.random.PRNGKey(7)
    P, q, _ = joint.sample(key, jnp.full(n, m1))
    k_P, k_q, _ = jax.random.split(key, 3)
    u_p = jax.random.uniform(k_P, (n,))
    u_q = jax.random.uniform(k_q, (n,))
    st = joint._star(jnp.asarray(m1))
    hi = joint.period.logP_max
    lp = jnp.log10(P)
    fp = jax.vmap(lambda x: joint._logp_cumulative(st, x))(lp) / joint._logp_cumulative(
        st, hi
    )
    fq = jax.vmap(
        lambda qq, x: joint._q_cumulative(st, qq, x) / joint._q_cumulative(st, 1.0, x)
    )(q, lp)
    assert float(jnp.max(jnp.abs(fp - u_p))) < 4e-15
    assert float(jnp.max(jnp.abs(fq - u_q))) < 4e-15


@pytest.mark.parametrize("m1", [0.15, 0.6])
def test_companion_probability_equals_quadrature_of_log_p_density(joint, m1):
    """f(M1) from the closed-form/panel CDF equals scipy quadrature of the log P
    density on the Table 13 panels (measured agreement 1e-16 relative)."""
    from scipy.integrate import quad

    st = joint._star(jnp.asarray(m1))
    ex = quad(
        lambda t: float(joint._logp_density(st, jnp.asarray(t))),
        joint.period.logP_min,
        joint.period.logP_max,
        points=[1.0, 3.0, 5.0, 7.0],
        epsabs=0.0,
        epsrel=1e-13,
        limit=200,
    )[0]
    f = float(joint.binary_probability(jnp.array([m1]))[0])
    assert abs(f / ex - 1.0) < 1e-12


def test_sampled_q_derivative_matches_finite_difference(joint):
    """d(sum q)/d(mass scale) through both implicit inverses vs a fourth-order central
    difference (measured 8e-11)."""
    m1 = jnp.exp(jnp.linspace(jnp.log(0.1), jnp.log(30.0), 40))
    key = jax.random.PRNGKey(2)

    def total_q(s):
        return jnp.sum(joint.sample(key, m1 * s)[1])

    ad = float(jax.grad(total_q)(1.0))
    h = 1e-5
    fd = float(
        (
            -total_q(1 + 2 * h)
            + 8 * total_q(1 + h)
            - 8 * total_q(1 - h)
            + total_q(1 - 2 * h)
        )
        / (12 * h)
    )
    assert abs(ad / fd - 1.0) < 1e-8


@pytest.mark.parametrize("m1", [0.15, 0.6, 5.0])
def test_mean_q_and_marginal_pdf_are_exact(joint, m1):
    """The q marginal integrates to 1 and its first moment equals mean_q (scipy
    quadrature split at the q-law breaks 0.3 and 0.95)."""
    from scipy.integrate import quad

    st = joint._star(jnp.asarray(m1))
    lo = float(st.q_lo)
    pdf = lambda x: float(joint.q_marginal_pdf(jnp.array([x]), m1)[0])  # noqa: E731
    pts = [p for p in (0.3, 0.95) if lo < p < 1.0]
    kw = dict(points=pts or None, epsabs=0.0, epsrel=1e-12, limit=200)
    norm = quad(pdf, lo, 1.0, **kw)[0]
    mean = quad(lambda x: x * pdf(x), lo, 1.0, **kw)[0]
    assert abs(norm - 1.0) < 1e-11
    assert abs(float(joint.mean_q(jnp.array([m1]))[0]) - mean) < 1e-11
