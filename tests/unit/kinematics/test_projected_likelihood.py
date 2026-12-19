"""Per-star projected likelihood (line-of-sight integral of an Engine B DF).

References are independent of the module: the closed-form Osipkov-Merritt Plummer
DF (G = M = a = 1) integrated by adaptive quadrature between bisected roots of Q,
and the Plummer surface density for the velocity normalization.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, optimize, special

from progenax import MultiComponentCluster, PlummerProfile
from progenax.kinematics.projected_likelihood import (
    mixture_log_likelihood,
    projected_log_density,
    sight_line_nodes,
)

A_RH = 1.0 / np.sqrt(2 ** (2 / 3) - 1)  # r_h of a Plummer with a = 1


def _state(r_a):
    m = MultiComponentCluster.from_density_profiles(
        [PlummerProfile(r_h=A_RH)],
        jnp.asarray([1.0]),
        m_j=jnp.asarray([1.0]),
        r_a_j=jnp.asarray([r_a]),
        r_t=jnp.inf,
    )
    return m.engine_b


def _f_closed(Q, r_a):
    """OM Plummer: rho_Q = (3/4 pi)[(1 - 1/r_a^2) Psi^5 + Psi^3/r_a^2]."""
    aniso = np.isfinite(r_a)
    terms = (
        (3 / (4 * np.pi) * ((1 - 1 / r_a**2) if aniso else 1.0), 5),
        (3 / (4 * np.pi) / r_a**2 if aniso else 0.0, 3),
    )
    return sum(
        c
        * n
        * (n - 0.5)
        * special.beta(n, 0.5)
        * Q ** (n - 1.5)
        / (np.sqrt(8) * np.pi**2)
        for c, n in terms
    )


def _reference(R, s, r_a):
    s2 = s @ s

    def Q(z):
        r2 = R**2 + z**2
        L2 = (z * s[0] - R * s[2]) ** 2 + r2 * s[1] ** 2
        return (
            1 / np.sqrt(1 + r2)
            - s2 / 2
            - (L2 / (2 * r_a**2) if np.isfinite(r_a) else 0)
        )

    zE = np.sqrt(max(4 / s2**2 - 1 - R**2, 0.0))
    zs = np.linspace(-zE, zE, 4001)
    pos = np.nonzero(np.array([Q(z) for z in zs]) > 0)[0]
    a = (
        optimize.brentq(Q, zs[max(pos[0] - 1, 0)], zs[pos[0]], xtol=1e-15)
        if pos[0]
        else -zE
    )
    b = (
        optimize.brentq(Q, zs[pos[-1]], zs[min(pos[-1] + 1, 4000)], xtol=1e-15)
        if pos[-1] < 4000
        else zE
    )
    g = lambda z: _f_closed(Q(z), r_a) if Q(z) > 0 else 0.0  # noqa: E731
    val = integrate.quad(g, a, b, epsabs=0, epsrel=1e-12, limit=400)[0]
    return np.log(2 * np.pi * R * val)


@pytest.mark.parametrize("r_a", [2.0, np.inf])
def test_matches_closed_form_plummer(r_a):
    rng = np.random.default_rng(3)
    N = 12
    R = rng.uniform(0.1, 2.5, N)
    smax = np.sqrt(2 / np.sqrt(1 + R**2))
    s = rng.normal(size=(N, 3))
    s *= (smax * rng.uniform(0.1, 0.6, N) / np.linalg.norm(s, axis=1))[:, None]
    st = _state(r_a)
    nd = sight_line_nodes(st, 0, R, s)
    lp = np.asarray(projected_log_density(st, 0, jnp.asarray(R), jnp.asarray(s), nd))
    ref = np.array([_reference(R[i], s[i], r_a) for i in range(N)])
    # the DF's own inversion error is 1e-10; the nodes are certified to 1e-8
    np.testing.assert_allclose(lp, ref, rtol=0, atol=2e-8)


def test_velocity_integral_is_surface_density():
    """int p(R, s) d^3s = 2 pi R Sigma(R), Sigma = 1/(pi (1 + R^2)^2)."""
    R0 = 0.7
    smax = np.sqrt(2 / np.sqrt(1 + R0**2))
    x, wx = np.polynomial.legendre.leggauss(40)
    sp, ws = (x + 1) / 2 * smax, wx / 2 * smax
    c, wc = np.polynomial.legendre.leggauss(12)
    ph = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    S, C, P = np.meshgrid(sp, c, ph, indexing="ij")
    W = np.einsum("i,j->ij", ws * sp**2, wc)[..., None] * np.full(12, 2 * np.pi / 12)
    sn = np.sqrt(1 - C**2)
    vel = np.stack([S * sn * np.cos(P), S * sn * np.sin(P), S * C], -1).reshape(-1, 3)
    RR = np.full(vel.shape[0], R0)
    st = _state(np.inf)
    nd = sight_line_nodes(st, 0, RR, vel)
    lp = np.asarray(projected_log_density(st, 0, jnp.asarray(RR), jnp.asarray(vel), nd))
    total = np.sum(np.exp(lp) * W.reshape(-1))
    assert abs(total / (2 * R0 / (1 + R0**2) ** 2) - 1) < 1e-9


def test_derivative_at_fixed_nodes_matches_difference():
    """Leibniz: f vanishes at the ends, so d ln p/d r_a at fixed nodes is exact."""
    R = np.array([0.8, 1.6])
    s = np.array([[0.3, 0.2, -0.4], [0.1, -0.35, 0.25]])

    def lp(r_a, nodes=None):
        st = _state(r_a)
        nd = nodes if nodes is not None else sight_line_nodes(st, 0, R, s)
        return projected_log_density(st, 0, jnp.asarray(R), jnp.asarray(s), nd)

    nd = sight_line_nodes(_state(2.0), 0, R, s)
    g = np.asarray(jax.jacfwd(lambda r: lp(r, nd))(2.0))
    h = 1e-3
    fd = (
        np.asarray(lp(2 - 2 * h))
        - 8 * np.asarray(lp(2 - h))
        + 8 * np.asarray(lp(2 + h))
        - np.asarray(lp(2 + 2 * h))
    ) / (12 * h)
    # the difference re-finds the nodes at each r_a: ln p moves by ~1e-10 with
    # the nodes, so the difference carries ~1e-10/h of noise
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=5e-9)


def test_mixture_with_labels_selects_the_population():
    ld = jnp.log(jnp.asarray([[0.2, 0.5], [0.3, 0.1]]))
    lpi = jnp.log(jnp.asarray([0.4, 0.6]))
    labels = jnp.asarray([[0.0, -jnp.inf], [-jnp.inf, 0.0]])
    out = np.asarray(mixture_log_likelihood(ld, lpi, labels))
    np.testing.assert_allclose(out, np.log([0.4 * 0.2, 0.6 * 0.1]), rtol=1e-14)
    free = np.asarray(mixture_log_likelihood(ld, lpi))
    np.testing.assert_allclose(
        free, np.log([0.4 * 0.2 + 0.6 * 0.3, 0.4 * 0.5 + 0.6 * 0.1]), rtol=1e-14
    )
