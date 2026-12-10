"""One Poisson tolerance must cover the IMF fit, implicit AD and final solve."""

import inspect

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import progenax.cluster.multicomponent as cluster
import progenax.profiles.limepy_multimass as solver
from progenax.imf import Maschberger


def _model(alpha, *, r_a=None, adjoint=None, **kwargs):
    return cluster.MultiComponentCluster.from_imf(
        Maschberger(alpha=alpha, m_min=0.1, m_max=20.0),
        n_comp=2,
        W0=5.0,
        g=1.0,
        delta=0.4,
        m_range=(0.1, 20.0),
        r_a=r_a,
        n_iter=60,
        adjoint=adjoint,
        **kwargs,
    )


def test_tolerance_is_keyword_only_with_existing_default():
    for function in (
        cluster.MultiComponentCluster.from_imf,
        solver.find_alpha_for_masses,
        solver.solve_multimass_limepy,
    ):
        parameters = inspect.signature(function).parameters
        assert "atol" not in parameters  # absolute tolerance is 1e-4 rtol W0
        assert parameters["rtol"].kind == inspect.Parameter.KEYWORD_ONLY
        assert parameters["rtol"].default == 1e-10


def test_omitted_and_explicit_defaults_are_identical():
    implicit = _model(jnp.array(2.3))
    explicit = _model(jnp.array(2.3), rtol=1e-10)
    for actual, expected in zip(jax.tree.leaves(implicit), jax.tree.leaves(explicit)):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("r_a", [None, 10.0], ids=["isotropic", "anisotropic"])
@pytest.mark.parametrize("mode", ["jit", "forward", "reverse"])
def test_tighter_tolerances_reach_every_poisson_solve(monkeypatch, r_a, mode):
    """Trace every ODE call, including the implicit residual Jacobian."""
    calls = []
    original = solver.solve_multicomponent_limepy

    def recorded(*args, **kwargs):
        calls.append(kwargs.get("rtol"))
        return original(*args, **kwargs)

    monkeypatch.setattr(solver, "solve_multicomponent_limepy", recorded)
    monkeypatch.setattr(cluster, "solve_multicomponent_limepy", recorded)
    adjoint = diffrax.ForwardMode() if mode == "forward" else None

    def evaluate(alpha):
        model = _model(alpha, r_a=r_a, adjoint=adjoint, fit_tol=1e-9, rtol=1e-11)
        return jnp.sum(model.alpha_j * model.m_j) + model.mu_tot

    transform = {"jit": lambda f: f, "forward": jax.jacfwd, "reverse": jax.jacrev}[mode]
    value = jax.block_until_ready(jax.jit(transform(evaluate))(jnp.array(2.3)))
    assert jnp.isfinite(value)
    assert calls and set(calls) == {1e-11}


def test_default_fit_matches_the_poisson_tolerance():
    """The central-fraction fit stops at 1e-10 in mass fraction by default (Anna,
    2026-12-10): component masses as accurate as the potential. Kroupa, 10 bins,
    W0 = 5 took 30 iterations (2026-12-10), well inside the 200 cap."""
    from progenax.imf.power_law import PowerLawIMF

    for function, name in (
        (cluster.MultiComponentCluster.from_imf, "fit_tol"),
        (solver.find_alpha_for_masses, "tol"),
    ):
        parameters = inspect.signature(function).parameters
        assert parameters[name].default == 1e-10
        assert parameters["n_iter"].default == 200
    model = cluster.MultiComponentCluster.from_imf(
        PowerLawIMF.kroupa(0.08, 100.0), 10, 5.0, 1.0, 0.5, m_range=(0.08, 100.0)
    )
    assert float(model.residual) <= 1e-10
