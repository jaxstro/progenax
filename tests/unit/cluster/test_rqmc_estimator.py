"""Four-part population estimator: RQMC + pathwise + label replacement + controls."""

import jax
import jax.numpy as jnp
import pytest
from jaxstro.units import STELLAR

from progenax.cluster import (
    MultiComponentCluster,
    exact_control_means,
    rqmc_expectation_and_gradient,
)
from progenax.profiles import EFFProfile, PlummerProfile

jax.config.update("jax_enable_x64", True)
G = STELLAR.G
N = 32


def _build_a(th):
    return MultiComponentCluster.from_components(
        alpha_j=jnp.stack([th["a"], 1.0 - th["a"]]),
        w_j=jnp.array([1.0, 0.9]),
        m_j=jnp.array([1.0, 2.0]),
        W0=5.0,
        g=1.0,
        r_c=th["r_c"],
        n_ode_points=1500,
        n_grid=600,
    )


_TH = {"a": jnp.asarray(0.6), "r_c": jnp.asarray(1.0)}


def _r2(ic):
    return jnp.mean(jnp.sum(ic.positions**2, axis=1))


def _potential_energy(ic):
    d = ic.positions[:, None] - ic.positions[None]
    r = jnp.sqrt(jnp.sum(d**2, -1) + jnp.eye(N))
    pair = ic.masses[:, None] * ic.masses[None] / r
    return -0.5 * G * jnp.sum(jnp.where(jnp.eye(N) > 0, 0.0, pair))


def _run(obs, cv, key=0, build=_build_a, th=_TH):
    return rqmc_expectation_and_gradient(
        build, th, obs, jax.random.PRNGKey(key), N, G,
        level=4, replicates=16, n_probes=8, control_variates=cv,
    )


@pytest.fixture(scope="module")
def r2_plain():
    return _run(_r2, cv=False)


def test_mean_square_radius_value_and_gradient_unbiased(r2_plain):
    value, grad = r2_plain
    exact = exact_control_means(_build_a(_TH))[1]
    g_exact = jax.grad(lambda t: exact_control_means(_build_a(t))[1])(_TH)
    assert abs(float(value.mean - exact)) < 4 * float(value.stderr)
    for k in ("a", "r_c"):
        assert abs(float(grad.mean[k] - g_exact[k])) < 4 * float(grad.stderr[k]), k


def test_control_variate_makes_a_control_observable_exact():
    # O = mean r^2 is itself a control: the corrected estimate has zero variance.
    value, grad = _run(_r2, cv=True)
    exact = exact_control_means(_build_a(_TH))[1]
    g_exact = jax.grad(lambda t: exact_control_means(_build_a(t))[1])(_TH)
    assert float(value.mean) == pytest.approx(float(exact), rel=1e-10)
    for k in ("a", "r_c"):
        assert float(grad.mean[k]) == pytest.approx(float(g_exact[k]), rel=1e-8), k


def test_label_gradient_of_additive_observable_is_exact():
    # O = mean m^2: replacing one star changes O by (m_j^2 - m_I^2)/N, so the label
    # term equals d(pi . m^2) for every catalogue (zero variance).
    def m2(ic):
        return jnp.mean(ic.masses**2)

    def exact_fn(t):
        model = _build_a(t)
        pi = jax.nn.softmax(jnp.log(model.N_frac_j + 1e-30))
        return pi @ model.m_j**2

    _, grad = _run(m2, cv=False)
    assert float(grad.mean["a"]) == pytest.approx(float(jax.grad(exact_fn)(_TH)["a"]), rel=1e-10)
    assert float(grad.stderr["a"]) < 1e-10


def test_potential_energy_scaling_gradient_exact():
    # W scales as 1/length at fixed masses: dE[W]/dr_c = -E[W]/r_c catalogue by catalogue.
    value, grad = _run(_potential_energy, cv=False, key=3)
    assert float(grad.mean["r_c"]) == pytest.approx(-float(value.mean), rel=1e-10)


def test_engine_b_value_unbiased():
    def build_b(th):
        return MultiComponentCluster.from_density_profiles(
            profiles=[PlummerProfile(r_h=th["r_h"]), EFFProfile(a=1.0, gamma=5.0, r_t=9.0)],
            mass_fractions=jnp.array([0.4, 0.6]),
            m_j=jnp.array([0.5, 1.0]),
            n_r=1500,
            n_e=400,
            n_grid=400,
        )

    th = {"r_h": jnp.asarray(1.5)}
    value, grad = _run(_r2, cv=False, build=build_b, th=th)
    exact = exact_control_means(build_b(th))[1]
    g_exact = jax.grad(lambda t: exact_control_means(build_b(t))[1])(th)
    assert abs(float(value.mean - exact)) < 4 * float(value.stderr)
    assert abs(float(grad.mean["r_h"] - g_exact["r_h"])) < 4 * float(grad.stderr["r_h"])


def test_probe_net_is_a_shifted_net_with_uniform_points():
    """Each 1-D projection of the 16-point probe net has one point per 1/16 cell
    for any shift, and averaging over shifts gives each point a uniform mean."""
    from progenax.cluster.rqmc import _probe_net

    shifts = jax.random.uniform(jax.random.PRNGKey(3), (512, 6))
    nets = jax.vmap(lambda s: _probe_net(s, 16))(shifts)  # (512, 16, 6)
    cells = jnp.sort(jnp.floor(nets * 16), axis=1)
    assert jnp.all(cells == jnp.arange(16.0)[None, :, None])
    # mean of each point over shifts: uniform mean 1/2, SE 1/sqrt(12*512) = 0.0128
    assert jnp.max(jnp.abs(nets.mean(axis=0) - 0.5)) < 5 * 0.0128


def test_n_probes_must_be_power_of_two():
    from progenax.cluster.rqmc import rqmc_expectation_and_gradient

    with pytest.raises(ValueError, match="power of two"):
        rqmc_expectation_and_gradient(None, {}, None, jax.random.PRNGKey(0), 8, 1.0,
                                      n_probes=12)
