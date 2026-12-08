"""First-order mixture gradients: coupled single-star replacement, score, and analytic moments."""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax import EFFProfile, PlummerProfile
from progenax.cluster._qmc import scrambled_sobol_6d, sobol_integer_points_6d
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.cluster.sampling import (
    _expectation_with_score,
    _sample_cluster_arrays_given_components,
)
from progenax.diagnostics.segregation_approx import radial_concentration_approx
from progenax.dynamics.virial import compute_virial_ratio

LABELS = jnp.array(list(itertools.product(range(2), repeat=2)))
PAIRS = jnp.array(list(itertools.product(range(4), repeat=2)))


@pytest.fixture(scope="module")
def two_comp_engine_a_iso():
    """Shared small two-component isotropic Engine A model (reuses compiles)."""
    return MultiComponentCluster.from_components(
        W0=5.0,
        g=1.0,
        alpha_j=jnp.array([0.5, 0.5]),
        m_j=jnp.array([1.0, 2.0]),
        w_j=jnp.array([1.0, 0.9]),
        n_ode_points=1500,
        n_grid=600,
        xi_max=800.0,
    )


@pytest.fixture(scope="module")
def two_comp_engine_a_aniso():
    """Shared small two-component anisotropic Engine A model (reuses compiles)."""
    return MultiComponentCluster.from_components(
        W0=5.0,
        g=1.0,
        alpha_j=jnp.array([0.5, 0.5]),
        m_j=jnp.array([1.0, 2.0]),
        w_j=jnp.array([1.0, 0.9]),
        ra_hat_j=jnp.array([10.0, 12.0]),
        n_ode_points=1500,
        n_grid=600,
        xi_max=800.0,
    )


@pytest.fixture(scope="module")
def two_comp_engine_b_pair():
    """Shared isotropic and anisotropic Engine B Plummer/EFF pairs."""
    kwargs = dict(
        profiles=[PlummerProfile(r_h=1.5), EFFProfile(a=1.0, gamma=5.0, r_t=9.0)],
        mass_fractions=jnp.array([0.4, 0.6]),
        m_j=jnp.array([0.5, 1.0]),
        n_r=1500,
        n_e=400,
        n_grid=400,
    )
    iso = MultiComponentCluster.from_density_profiles(**kwargs, r_a_j=None)
    aniso = MultiComponentCluster.from_density_profiles(
        **kwargs, r_a_j=jnp.array([3.0, jnp.inf])
    )
    return iso, aniso


def test_qmc_sobol_parity_and_2d_stratification():
    """Catches Sobol polynomial/direction bugs or defective LMS digital scrambling."""
    from jaxstro.quad._sobol import sobol_integer_points

    ours = sobol_integer_points_6d(64)
    ref = sobol_integer_points(6, 6, bits=53)
    np.testing.assert_array_equal(np.asarray(ours), np.asarray(ref))

    pts = jax.jit(lambda k: scrambled_sobol_6d(k, 64))(jax.random.PRNGKey(42))
    assert pts.shape == (64, 6)
    assert pts.dtype == jnp.float64
    assert bool(jnp.all((pts > 0.0) & (pts < 1.0)))

    # An LMS-scrambled 64-point (t, 6, 6)-net projects to an exact 8x8 Latin net in 2D.
    bins = np.floor(np.asarray(pts[:, :2]) * 8).astype(int)
    unique_cells = {(int(r), int(c)) for r, c in bins}
    assert len(unique_cells) == 64

    means = jax.jit(
        lambda keys: jax.vmap(lambda k: jnp.mean(scrambled_sobol_6d(k, 64), axis=0))(
            keys
        )
    )(jax.random.split(jax.random.PRNGKey(7), 16))
    overall_mean = np.mean(np.asarray(means), axis=0)
    np.testing.assert_allclose(overall_mean, 0.5, atol=0.02)


def _enumerated_score(theta, values_fn):
    values, log_p = values_fn(theta)
    # Freeze only the outer enumeration weights: they represent the sampling
    # distribution under which the estimator's derivative is averaged.
    pair_p = jax.lax.stop_gradient(jnp.exp(jnp.sum(log_p[PAIRS], axis=1)))
    estimates = jax.vmap(_expectation_with_score)(values[PAIRS], log_p[PAIRS])
    return jnp.sum(pair_p * estimates)


@pytest.mark.parametrize("mode", [jax.jacfwd, jax.jacrev])
def test_score_and_pathwise_identity_with_leave_one_out(mode):
    """Catches regression in leave-one-out score baseline or pathwise AD."""

    def values_fn(theta):
        pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        masses = jnp.array([1.0, jnp.exp(theta[1])])
        total = jnp.sum(masses[LABELS], axis=1)
        return total**2, jnp.sum(jnp.log(pi)[LABELS], axis=1)

    def exact(theta):
        values, log_p = values_fn(theta)
        return jnp.sum(jnp.exp(log_p) * values)

    theta = jnp.array([0.3, 0.7])
    expected = mode(exact)(theta)
    actual = mode(lambda t: _enumerated_score(t, values_fn))(theta)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(expected[0])) > 1.0
    np.testing.assert_allclose(_enumerated_score(theta, values_fn), exact(theta))


@pytest.mark.parametrize("mass_weighted", [False, True])
def test_real_conditional_sampler_expectation_matches_enumeration(
    two_comp_engine_a_iso, mass_weighted
):
    """Catches score bias or mismatch between sample_cluster and estimate_expectation."""
    model = two_comp_engine_a_iso
    key = jax.random.PRNGKey(13)

    def values_fn(theta):
        pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        masses = jnp.array([1.0, jnp.exp(theta[1])])
        current = eqx.tree_at(lambda m: (m.N_frac_j, m.m_j), model, (pi, masses))

        def value(labels):
            _, vel, _, _, _ = _sample_cluster_arrays_given_components(
                current, key, labels, 1.0
            )
            weight = current.m_j[labels] if mass_weighted else 1.0
            return jnp.mean(weight * jnp.sum(vel**2, axis=1))

        return jax.vmap(value)(LABELS), jnp.sum(jnp.log(pi + 1e-30)[LABELS], axis=1)

    def exact(theta):
        values, log_p = values_fn(theta)
        return jnp.sum(jnp.exp(log_p) * values)

    theta = jnp.array([0.3, 0.7])
    forward = jax.jit(jax.jacfwd(lambda t: _enumerated_score(t, values_fn)))(theta)
    reverse = jax.jit(jax.jacrev(lambda t: _enumerated_score(t, values_fn)))(theta)
    f = jax.jit(exact)
    fd = jnp.array([(f(theta + d) - f(theta - d)) / 2e-5 for d in jnp.eye(2) * 1e-5])
    np.testing.assert_allclose(forward, reverse, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(forward, fd, rtol=0.003, atol=0.0)

    observable = lambda ic: jnp.mean(ic.masses)
    keys = jax.random.split(key, 4)
    ordinary = jnp.mean(
        jax.vmap(lambda k: observable(model.sample_cluster(k, 2, G=1.0)))(keys)
    )
    estimate_score = model.estimate_expectation(
        observable, key, 2, G=1.0, n_realizations=4, method="score"
    )
    estimate_coupled = model.estimate_expectation(
        observable,
        key,
        2,
        G=1.0,
        n_realizations=4,
        method="coupled",
        n_probes=4,
        antithetic=False,
    )
    np.testing.assert_array_equal(estimate_score, ordinary)
    np.testing.assert_array_equal(estimate_coupled, ordinary)

    def public_score(t):
        current = eqx.tree_at(
            lambda m: (m.N_frac_j, m.m_j),
            model,
            (jax.nn.softmax(jnp.array([t[0], 0.0])), jnp.array([1.0, jnp.exp(t[1])])),
        )
        return current.estimate_expectation(
            observable, key, 2, G=1.0, n_realizations=4, method="score"
        )

    pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
    counts = jax.vmap(
        lambda k: jnp.sum(
            jax.random.categorical(
                jax.random.split(k, 5)[0], jnp.log(pi + 1e-30), shape=(2,)
            )
        )
    )(keys)
    expected = jnp.array(
        [
            -(jnp.exp(theta[1]) - 1.0) * jnp.var(counts, ddof=1) / 2.0,
            jnp.exp(theta[1]) * jnp.mean(counts) / 2.0,
        ]
    )
    np.testing.assert_allclose(
        jax.jacfwd(public_score)(theta), expected, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.jacrev(public_score)(theta), expected, rtol=1e-12, atol=1e-12
    )


def test_coupled_exact_zero_variance_and_nonlinear_enumeration(two_comp_engine_a_iso):
    """Catches finite-N/R/M bias or missing mass-rescaling in coupled estimator."""
    model = two_comp_engine_a_iso
    key = jax.random.PRNGKey(21)
    theta = jnp.array([0.3, 0.7])
    pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
    masses = jnp.array([1.0, jnp.exp(theta[1])])

    def mean_mass_call(t):
        current = eqx.tree_at(
            lambda m: (m.N_frac_j, m.m_j),
            model,
            (jax.nn.softmax(jnp.array([t[0], 0.0])), jnp.array([1.0, jnp.exp(t[1])])),
        )
        return current.estimate_expectation(
            lambda ic: jnp.mean(ic.masses),
            key,
            n_stars=5,
            G=1.0,
            n_realizations=1,
            method="coupled",
            n_probes=1,
        )

    # For mean(m), coupled replacement gives pi_0 * pi_1 * (m_1 - m_0) with zero noise
    # even at n_realizations=1, n_probes=1!
    draw_key = jax.random.split(key, 1)[0]
    c0 = jax.random.categorical(
        jax.random.split(draw_key, 5)[0], jnp.log(pi + 1e-30), shape=(5,)
    )
    expected_mean_grad = jnp.array(
        [
            pi[0] * pi[1] * (masses[0] - masses[1]),
            jnp.exp(theta[1]) * jnp.mean((c0 == 1).astype(jnp.float64)),
        ]
    )
    for mode in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(mode(mean_mass_call))(theta),
            expected_mean_grad,
            rtol=1e-12,
            atol=1e-12,
        )

    # Non-symmetric observable: ic.masses[0] -- unbiased over stratified slots when n_probes == n_stars.
    def star0_call(t):
        current = eqx.tree_at(
            lambda m: (m.N_frac_j, m.m_j),
            model,
            (jax.nn.softmax(jnp.array([t[0], 0.0])), jnp.array([1.0, jnp.exp(t[1])])),
        )
        return current.estimate_expectation(
            lambda ic: ic.masses[0],
            key,
            n_stars=2,
            G=1.0,
            n_realizations=1,
            method="coupled",
            n_probes=2,
        )

    c_pair = jax.random.categorical(
        jax.random.split(draw_key, 5)[0], jnp.log(pi + 1e-30), shape=(2,)
    )
    expected_star0 = jnp.array(
        [
            pi[0] * pi[1] * (masses[0] - masses[1]),
            jnp.exp(theta[1]) * float(c_pair[0] == 1),
        ]
    )
    for mode in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(mode(star0_call))(theta), expected_star0, rtol=1e-12, atol=1e-12
        )

    # Nonlinear M^2 on N=2, K=2: average exact coupled derivative over all 4 outer assignments.
    from progenax.builders import ICResult
    from progenax.cluster.sampling import _coupled_discrete_gradient_term

    def m_sq_exact(t):
        p = jax.nn.softmax(jnp.array([t[0], 0.0]))
        m = jnp.array([1.0, jnp.exp(t[1])])
        return 2.0 * (p @ m**2) + 2.0 * (p @ m) ** 2

    def enumerated_coupled_m_sq(t):
        p = jax.nn.softmax(jnp.array([t[0], 0.0]))
        m = jnp.array([1.0, jnp.exp(t[1])])
        current = eqx.tree_at(lambda mod: (mod.N_frac_j, mod.m_j), model, (p, m))
        weights = jax.lax.stop_gradient(jnp.prod(p[LABELS], axis=1))
        obs = lambda ic: jnp.sum(ic.masses) ** 2

        def one(labels):
            pos, vel, mas, rad, lab = _sample_cluster_arrays_given_components(
                current, key, labels, 1.0
            )
            val = obs(
                ICResult(
                    positions=pos,
                    velocities=vel,
                    masses=mas,
                    stellar_radii=rad,
                    component_id=lab,
                )
            )
            d_k = _coupled_discrete_gradient_term(
                current, obs, key, 1.0, None, pos, vel, mas, rad, lab, p, n_probes=2
            )
            return val + jnp.sum((p - jax.lax.stop_gradient(p)) * d_k)

        return jnp.sum(weights * jax.vmap(one)(LABELS))

    expected_m2 = jax.jacfwd(m_sq_exact)(theta)
    for mode in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            jax.jit(mode(enumerated_coupled_m_sq))(theta),
            expected_m2,
            rtol=1e-12,
            atol=1e-12,
        )


def test_coupled_kinetic_enumeration_matches_fd(two_comp_engine_a_iso):
    """Catches broken M_new velocity scaling in coupled probe perturbations."""
    model = two_comp_engine_a_iso
    key = jax.random.PRNGKey(19)
    obs = lambda ic: jnp.mean(ic.masses * jnp.sum(ic.velocities**2, axis=1))

    def ref_kin(theta):
        p = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        m = jnp.array([1.0, jnp.exp(theta[1])])
        current = eqx.tree_at(lambda mod: (mod.N_frac_j, mod.m_j), model, (p, m))
        return current.estimate_mass_squared_and_kinetic(
            key, 2, G=1.0, n_realizations=4, draws_per_component=10000
        )["twice_kinetic_energy_per_star"]

    def coupled_kin(theta):
        p = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        m = jnp.array([1.0, jnp.exp(theta[1])])
        current = eqx.tree_at(lambda mod: (mod.N_frac_j, mod.m_j), model, (p, m))
        return current.estimate_expectation(
            obs,
            key,
            n_stars=2,
            G=1.0,
            n_realizations=256,
            method="coupled",
            n_probes=16,
        )

    theta = jnp.array([0.3, 0.7])
    fwd_one = jax.jit(jax.jacfwd(coupled_kin))(theta)
    rev_one = jax.jit(jax.jacrev(coupled_kin))(theta)
    np.testing.assert_allclose(fwd_one, rev_one, rtol=1e-10, atol=1e-12)

    def coupled_batch(seed):
        def call(t):
            p = jax.nn.softmax(jnp.array([t[0], 0.0]))
            m = jnp.array([1.0, jnp.exp(t[1])])
            current = eqx.tree_at(lambda mod: (mod.N_frac_j, mod.m_j), model, (p, m))
            return current.estimate_expectation(
                obs,
                seed,
                n_stars=2,
                G=1.0,
                n_realizations=128,
                method="coupled",
                n_probes=16,
            )

        return jax.jacfwd(call)(theta)

    batch_grads = np.asarray(jax.jit(jax.vmap(coupled_batch))(jax.random.split(key, 8)))
    mean_grad = batch_grads.mean(axis=0)
    se_grad = batch_grads.std(axis=0, ddof=1) / np.sqrt(8)

    f_ref = jax.jit(ref_kin)
    fd_ref = np.asarray(
        [(f_ref(theta + d) - f_ref(theta - d)) / 2e-5 for d in jnp.eye(2) * 1e-5]
    )
    ad_ref = np.asarray(jax.jit(jax.jacfwd(ref_kin))(theta))
    np.testing.assert_allclose(ad_ref, fd_ref, rtol=1e-3, atol=1e-6)
    assert bool(np.all(np.abs(mean_grad - fd_ref) <= 3.0 * se_grad + 2e-3))


def test_coupled_estimator_all_paths_and_non_additive_observables(
    two_comp_engine_a_iso, two_comp_engine_a_aniso, two_comp_engine_b_pair
):
    """Catches forward/reverse mismatch or Engine A aniso / Engine B dispatch failures."""
    obs_kin = lambda ic: jnp.mean(ic.masses * jnp.sum(ic.velocities**2, axis=1))
    obs_q = lambda ic: compute_virial_ratio(
        ic.positions, ic.velocities, ic.masses, G=1.0
    )
    obs_rc = lambda ic: radial_concentration_approx(
        ic.positions, ic.masses, m_cut=1.5, tau=0.25, project_to_2d=True
    )

    key = jax.random.PRNGKey(99)
    theta_a = jnp.array([0.4, 0.5])

    # Engine A isotropic: kinetic, direct Q, and radial_concentration_approx
    for obs in (obs_kin, obs_q, obs_rc):

        def fn_a_iso(t, _obs=obs):
            current = eqx.tree_at(
                lambda m: (m.N_frac_j, m.m_j),
                two_comp_engine_a_iso,
                (
                    jax.nn.softmax(jnp.array([t[0], 0.0])),
                    jnp.array([1.0, jnp.exp(t[1])]),
                ),
            )
            return current.estimate_expectation(
                _obs, key, n_stars=64, G=1.0, n_realizations=2, n_probes=16
            )

        g_fwd = jax.jit(jax.jacfwd(fn_a_iso))(theta_a)
        g_rev = jax.jit(jax.jacrev(fn_a_iso))(theta_a)
        np.testing.assert_allclose(g_fwd, g_rev, rtol=1e-10, atol=1e-12)
        assert bool(jnp.all(jnp.isfinite(g_fwd)))
        assert float(jnp.linalg.norm(g_fwd)) > 1e-4

    # Engine A anisotropic: coupled matches analytic mass-squared & kinetic moments
    def fn_a_aniso(t):
        current = eqx.tree_at(
            lambda m: (m.N_frac_j, m.m_j),
            two_comp_engine_a_aniso,
            (jax.nn.softmax(jnp.array([t[0], 0.0])), jnp.array([1.0, jnp.exp(t[1])])),
        )
        return current.estimate_expectation(
            obs_kin, key, n_stars=64, G=1.0, n_realizations=2, n_probes=16
        )

    g_fwd = jax.jit(jax.jacfwd(fn_a_aniso))(theta_a)
    g_rev = jax.jit(jax.jacrev(fn_a_aniso))(theta_a)
    np.testing.assert_allclose(g_fwd, g_rev, rtol=1e-10, atol=1e-12)

    # Engine B isotropic and anisotropic
    theta_b = jnp.array([0.4, 0.2])
    for model_b in two_comp_engine_b_pair:

        def fn_b(t, _m=model_b):
            current = eqx.tree_at(
                lambda m: (m.N_frac_j, m.m_j),
                _m,
                (
                    jax.nn.softmax(jnp.array([t[0], 0.0])),
                    jnp.array([0.5, jnp.exp(t[1])]),
                ),
            )
            return current.estimate_expectation(
                obs_kin, key, n_stars=64, G=1.0, n_realizations=2, n_probes=16
            )

        def ref_b(t, _m=model_b):
            current = eqx.tree_at(
                lambda m: (m.N_frac_j, m.m_j),
                _m,
                (
                    jax.nn.softmax(jnp.array([t[0], 0.0])),
                    jnp.array([0.5, jnp.exp(t[1])]),
                ),
            )
            return current.estimate_mass_squared_and_kinetic(
                key, 64, G=1.0, n_realizations=1, draws_per_component=1
            )["twice_kinetic_energy_per_star"]

        g_b_fwd = jax.jit(jax.jacfwd(fn_b))(theta_b)
        g_b_rev = jax.jit(jax.jacrev(fn_b))(theta_b)
        g_ref = jax.jit(jax.jacfwd(ref_b))(theta_b)
        np.testing.assert_allclose(g_b_fwd, g_b_rev, rtol=1e-10, atol=1e-12)
        assert bool(jnp.all(jnp.isfinite(g_b_fwd))) and bool(
            jnp.all(jnp.isfinite(g_ref))
        )


def test_coupled_variance_dominates_score_on_small_cluster(two_comp_engine_a_iso):
    """Catches missing variance reduction between method='coupled' and method='score'."""
    model = two_comp_engine_a_iso
    seeds = jax.random.split(jax.random.PRNGKey(5), 8)
    obs_m2 = lambda ic: jnp.sum(ic.masses) ** 2
    obs_kin = lambda ic: jnp.mean(ic.masses * jnp.sum(ic.velocities**2, axis=1))

    for obs in (obs_m2, obs_kin):

        def grads(method):
            def single(seed):
                def call(logit0):
                    pi = jax.nn.softmax(jnp.array([logit0, 0.0]))
                    current = eqx.tree_at(lambda m: m.N_frac_j, model, pi)
                    return current.estimate_expectation(
                        obs, seed, n_stars=200, G=1.0, n_realizations=4, method=method
                    )

                return jax.grad(call)(0.2)

            return jax.jit(jax.vmap(single))(seeds)

        g_coupled = np.asarray(grads("coupled"))
        g_score = np.asarray(grads("score"))
        se_coupled = np.std(g_coupled, ddof=1) / np.sqrt(8)
        se_score = np.std(g_score, ddof=1) / np.sqrt(8)
        assert se_coupled < 0.1 * se_score


def test_antithetic_pairing_parity_odd_even_and_variance_reduction(
    two_comp_engine_a_iso, two_comp_engine_a_aniso, two_comp_engine_b_pair
):
    """Catches odd-R, Engine A aniso / Engine B, or variance bugs in antithetic pairing."""
    obs_m2 = lambda ic: jnp.sum(ic.masses) ** 2
    obs_kin = lambda ic: jnp.mean(ic.masses * jnp.sum(ic.velocities**2, axis=1))
    key = jax.random.PRNGKey(37)
    theta_a = jnp.array([0.4, 0.5])

    for n_realizations in (3, 4):
        for model in (two_comp_engine_a_iso, two_comp_engine_a_aniso):

            def fn_a(t, _m=model, _r=n_realizations):
                current = eqx.tree_at(
                    lambda m: (m.N_frac_j, m.m_j),
                    _m,
                    (
                        jax.nn.softmax(jnp.array([t[0], 0.0])),
                        jnp.array([1.0, jnp.exp(t[1])]),
                    ),
                )
                return current.estimate_expectation(
                    obs_kin,
                    key,
                    n_stars=32,
                    G=1.0,
                    n_realizations=_r,
                    n_probes=8,
                    antithetic=True,
                )

            g_fwd = jax.jit(jax.jacfwd(fn_a))(theta_a)
            g_rev = jax.jit(jax.jacrev(fn_a))(theta_a)
            np.testing.assert_allclose(g_fwd, g_rev, rtol=1e-10, atol=1e-12)

        _, model_b_aniso = two_comp_engine_b_pair

        def fn_b(t, _r=n_realizations):
            current = eqx.tree_at(
                lambda m: (m.N_frac_j, m.m_j),
                model_b_aniso,
                (
                    jax.nn.softmax(jnp.array([t[0], 0.0])),
                    jnp.array([0.5, jnp.exp(t[1])]),
                ),
            )
            return current.estimate_expectation(
                obs_kin,
                key,
                n_stars=32,
                G=1.0,
                n_realizations=_r,
                n_probes=8,
                antithetic=True,
            )

        g_b_fwd = jax.jit(jax.jacfwd(fn_b))(jnp.array([0.4, 0.2]))
        g_b_rev = jax.jit(jax.jacrev(fn_b))(jnp.array([0.4, 0.2]))
        np.testing.assert_allclose(g_b_fwd, g_b_rev, rtol=1e-10, atol=1e-12)

    seeds = jax.random.split(jax.random.PRNGKey(11), 32)
    for obs in (obs_m2, obs_kin):

        def mass_grads(use_antithetic):
            def single(seed):
                def call(log_m1):
                    current = eqx.tree_at(
                        lambda m: m.m_j,
                        two_comp_engine_a_iso,
                        jnp.array([1.0, jnp.exp(log_m1)]),
                    )
                    return current.estimate_expectation(
                        obs,
                        seed,
                        n_stars=200,
                        G=1.0,
                        n_realizations=4,
                        n_probes=8,
                        antithetic=use_antithetic,
                    )

                return jax.grad(call)(0.7)

            return jax.jit(jax.vmap(single))(seeds)

        se_anti = np.std(np.asarray(mass_grads(True)), ddof=1) / np.sqrt(32)
        se_iid = np.std(np.asarray(mass_grads(False)), ddof=1) / np.sqrt(32)
        assert se_anti < 0.8 * se_iid


def test_expectation_input_validation(two_comp_engine_a_iso):
    """Catches missing input validation on method, antithetic, n_realizations, n_probes, scalar output."""
    model = two_comp_engine_a_iso
    key = jax.random.PRNGKey(0)
    obs = lambda ic: jnp.mean(ic.masses)

    # coupled accepts n_realizations=1; score rejects it
    val = model.estimate_expectation(
        obs, key, 4, G=1.0, n_realizations=1, method="coupled", n_probes=2
    )
    assert np.isfinite(float(val))
    with pytest.raises(ValueError, match="at least 2"):
        model.estimate_expectation(obs, key, 4, G=1.0, n_realizations=1, method="score")
    with pytest.raises(ValueError, match="method"):
        model.estimate_expectation(
            obs, key, 4, G=1.0, n_realizations=2, method="invalid"
        )
    with pytest.raises(ValueError, match="antithetic"):
        model.estimate_expectation(
            obs, key, 4, G=1.0, n_realizations=2, method="score", antithetic=True
        )
    with pytest.raises(ValueError, match="antithetic"):
        model.estimate_expectation(
            obs,
            key,
            4,
            G=1.0,
            n_realizations=2,
            antithetic=1,  # type: ignore[arg-type]
        )
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_probes"):
            model.estimate_expectation(
                obs, key, 4, G=1.0, n_realizations=2, n_probes=invalid
            )
    with pytest.raises(ValueError, match="scalar"):
        model.estimate_expectation(
            lambda ic: ic.masses, key, 4, G=1.0, n_realizations=2
        )


@pytest.mark.parametrize("n_stars", [1, 2, 4])
def test_mass_squared_and_kinetic_references_against_all_assignments(n_stars):
    """Catches finite-N weight/covariance errors against exact enumeration."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from jaxstro.registry import load_source
    from jaxstro.registry.symbolic import build_equation, lambdify_jax
    from qualify_general_observables import mixture_references

    from progenax.registry import registry_root

    source = load_source(registry_root(), "progenaxderivations")
    mass_oracle = lambdify_jax(build_equation(source, "EQ-CATALOGUE-MASS-SQUARED"))
    kinetic_oracle = lambdify_jax(
        build_equation(source, "EQ-CATALOGUE-KINETIC-PER-STAR")
    )

    assignments = jnp.array(list(itertools.product(range(2), repeat=n_stars)))

    def exact(theta):
        pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        masses = jnp.array([1.0, jnp.exp(theta[1])])
        q = jnp.array([0.7, jnp.exp(theta[2])])
        sampled_mass = masses[assignments]
        total = sampled_mass.sum(axis=1)
        weights = jnp.prod(pi[assignments], axis=1)
        kinetic = 0.3 * total * jnp.mean(sampled_mass * q[assignments], axis=1)
        return jnp.array([weights @ total**2, weights @ kinetic])

    def reference(theta):
        pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        masses = jnp.array([1.0, jnp.exp(theta[1])])
        q = jnp.array([0.7, jnp.exp(theta[2])])
        return mixture_references(pi, masses, q, 0.3, n_stars)

    def registered(theta):
        pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
        masses = jnp.array([1.0, jnp.exp(theta[1])])
        q = jnp.array([0.7, jnp.exp(theta[2])])
        mean = pi @ masses
        return jnp.array(
            [
                mass_oracle(N_pop=n_stars, mu1_pop=mean, mu2_pop=pi @ masses**2),
                kinetic_oracle(
                    N_pop=n_stars,
                    mu1_pop=mean,
                    K1_pop=pi @ (masses * q),
                    K2_pop=pi @ (masses**2 * q),
                    A0_pop=0.3,
                ),
            ]
        )

    theta = jnp.array([0.3, 0.7, 0.4])
    for oracle in (reference, registered):
        np.testing.assert_allclose(oracle(theta), exact(theta), rtol=1e-12)
        for mode in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(
                mode(oracle)(theta), mode(exact)(theta), rtol=1e-12, atol=1e-12
            )
    pi = jax.nn.softmax(jnp.array([theta[0], 0.0]))
    masses = jnp.array([1.0, jnp.exp(theta[1])])
    q = jnp.array([0.7, jnp.exp(theta[2])])
    independent_mass = 0.3 * n_stars * (pi @ masses) * (pi @ (masses * q))
    assert abs(float(reference(theta)[1] - independent_mass)) > 0.01


def test_named_mass_kinetic_contract_and_single_component_homology():
    """Catches input validation bugs or single-component scaling violations on Engine A/B."""
    from types import SimpleNamespace

    call = MultiComponentCluster.estimate_mass_squared_and_kinetic
    for name in ("n_stars", "n_realizations", "draws_per_component"):
        for invalid in (0, -1, 1.5, True):
            args = dict(n_stars=10, n_realizations=2, draws_per_component=10)
            args[name] = invalid
            with pytest.raises(ValueError, match=name):
                call(SimpleNamespace(engine="A"), None, G=1.0, **args)

    model_a = MultiComponentCluster.from_components(
        W0=5.0,
        g=1.0,
        alpha_j=jnp.array([1.0]),
        m_j=jnp.array([1.7]),
        w_j=jnp.array([1.0]),
        n_ode_points=1500,
        n_grid=600,
        xi_max=800.0,
    )
    model_b = MultiComponentCluster.from_density_profiles(
        profiles=[PlummerProfile(r_h=1.2)],
        mass_fractions=jnp.array([1.0]),
        m_j=jnp.array([1.7]),
        r_a_j=jnp.array([3.0]),
        n_r=1500,
        n_e=400,
        n_grid=400,
    )
    key = jax.random.PRNGKey(31)

    for model in (model_a, model_b):

        def values(mass, _m=model):
            current = eqx.tree_at(lambda m: m.m_j, _m, jnp.array([mass]))
            result = current.estimate_mass_squared_and_kinetic(
                key,
                1200,
                G=1.0,
                n_realizations=2,
                draws_per_component=200,
            )
            return jnp.array(
                [result["total_mass_squared"], result["twice_kinetic_energy_per_star"]]
            )

        measured = values(1.7)
        baseline = model.estimate_population_moments(
            key,
            1200,
            G=1.0,
            n_realizations=2,
            draws_per_component=200,
        )
        np.testing.assert_allclose(measured[0], (1200 * 1.7) ** 2, rtol=1e-12)
        np.testing.assert_allclose(
            measured[1], 1.7 * baseline["mean_speed_squared"], rtol=1e-12
        )
        for mode in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(
                mode(values)(1.7), 2 * measured / 1.7, rtol=1e-12
            )


@pytest.mark.parametrize("target_stars", [1, 2])
def test_named_kinetic_finite_count_correction_against_label_enumeration(
    two_comp_engine_a_iso, two_comp_engine_b_pair, target_stars
):
    """Catches finite-N mass covariance omission on Engine A and Engine B."""
    from progenax.cluster.sampling import (
        _engine_b_component_speed_moments,
        _sample_cluster_arrays_given_components,
    )

    model_a = two_comp_engine_a_iso
    key = jax.random.PRNGKey(15)
    draws = 64
    labels = jnp.repeat(jnp.arange(2), draws)
    _, velocity, _, _, _ = _sample_cluster_arrays_given_components(
        model_a, jax.random.split(key, 1)[0], labels, 1.0
    )
    conditional = jnp.mean(jnp.sum(velocity**2, axis=1).reshape(2, draws), axis=1)
    per_total_mass_a = conditional / (draws * jnp.sum(model_a.m_j))

    assignments = jnp.array(list(itertools.product(range(2), repeat=target_stars)))
    pi_a = jax.nn.softmax(jnp.log(model_a.N_frac_j + 1e-30))
    weights_a = jnp.prod(pi_a[assignments], axis=1)
    masses_a = model_a.m_j[assignments]
    total_a = jnp.sum(masses_a, axis=1)
    expected_a = weights_a @ (
        total_a * jnp.mean(masses_a * per_total_mass_a[assignments], axis=1)
    )
    result_a = model_a.estimate_mass_squared_and_kinetic(
        key, target_stars, G=1.0, n_realizations=1, draws_per_component=draws
    )
    np.testing.assert_allclose(
        result_a["total_mass_squared"], weights_a @ total_a**2, rtol=1e-12
    )
    np.testing.assert_allclose(
        result_a["twice_kinetic_energy_per_star"], expected_a, rtol=1e-12
    )
    independent_a = (
        target_stars * (pi_a @ model_a.m_j) * (pi_a @ (model_a.m_j * per_total_mass_a))
    )
    assert abs(float(expected_a - independent_a)) > 1e-5

    # Engine B anisotropic kinetic check against finite-N label enumeration
    _, model_b = two_comp_engine_b_pair
    comp_b = _engine_b_component_speed_moments(model_b) / (
        4.0 * jnp.pi * model_b.engine_b.mu
    )
    pi_b = jax.nn.softmax(jnp.log(model_b.N_frac_j + 1e-30))
    weights_b = jnp.prod(pi_b[assignments], axis=1)
    masses_b = model_b.m_j[assignments]
    total_b = jnp.sum(masses_b, axis=1)
    expected_b = weights_b @ (
        total_b * jnp.mean(masses_b * comp_b[assignments], axis=1)
    )
    result_b = model_b.estimate_mass_squared_and_kinetic(
        key, target_stars, G=1.0, n_realizations=1, draws_per_component=1
    )
    np.testing.assert_allclose(
        result_b["total_mass_squared"], weights_b @ total_b**2, rtol=1e-12
    )
    np.testing.assert_allclose(
        result_b["twice_kinetic_energy_per_star"], expected_b, rtol=1e-12
    )
    independent_b = (
        target_stars * (pi_b @ model_b.m_j) * (pi_b @ (model_b.m_j * comp_b))
    )
    assert abs(float(expected_b - independent_b)) > 1e-5
