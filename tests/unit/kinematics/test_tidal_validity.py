"""Standalone lowered-DF consumers must reject unresolved raw ODE domains.

Four cheap mocked programs per family cover transformed guard retention and
batching. Three physical programs per family cover scale values and both AD
modes, with one shared W0/grid configuration and no velocity draws or tables.
"""

from functools import partial

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.kinematics import king_df, limepy_df, michie_df

_FAMILIES = ("king", "michie", "limepy")
# King W0=3 velocity scale sigma = (9 mu)^(-1/2) (G = M = r_c = 1) and its W0
# derivative from an independent SciPy DOP853 solve (rtol 3e-12; central step 1e-4),
# ``_independent_reference`` in tests/unit/profiles/test_king_normalization_chain.py.
_DOP853_SIGMA = 0.5189254086706881
_DOP853_DSIGMA = -0.13156568817729308


def _linear_solve(W0, *args, xi_max, n_points, **kwargs):
    del args, kwargs
    xi = jnp.linspace(0.0, xi_max, n_points)
    raw = W0 - xi
    return xi, jnp.maximum(raw, 0.0), raw, -jnp.ones_like(xi)


def _make_df(w, endpoint, *, family, n_points=5, forward=False):
    kwargs = dict(
        xi_max=endpoint,
        n_ode_points=n_points,
        speed_method="quadrature",
        adjoint=diffrax.ForwardMode() if forward else None,
    )
    if family == "king":
        return king_df.KingVelocityDF(w, 1.0, **kwargs)
    if family == "michie":
        return michie_df.MichieVelocityDF(w, 1.0, 100.0, **kwargs)
    return limepy_df.LIMEPYVelocityDF(w, 1.0, 1.0, **kwargs)


def _unrelated_field(w, endpoint, *, family):
    return _make_df(w, endpoint, family=family).W0


_compiled_value = jax.jit(_unrelated_field, static_argnames="family")
_compiled_forward = jax.jit(jax.jacfwd(_unrelated_field), static_argnames="family")
_compiled_reverse = jax.jit(jax.grad(_unrelated_field), static_argnames="family")


@partial(jax.jit, static_argnames="family")
def _compiled_batch(w, endpoints, *, family):
    return jax.vmap(lambda endpoint: _unrelated_field(w, endpoint, family=family))(
        endpoints
    )


@pytest.fixture
def linear_solvers(monkeypatch):
    for module, name in (
        (king_df, "solve_king_profile"),
        (michie_df, "solve_michie_profile"),
        (limepy_df, "solve_limepy_profile"),
    ):
        monkeypatch.setattr(module, name, _linear_solve)


@pytest.mark.parametrize("family", _FAMILIES)
def test_standalone_df_rejects_partial_domain_in_eager_jit_and_ad(
    linear_solvers, family
):
    """Catch standalone DF normalization bypassing the profile-factory guard."""
    # The independent linear potential W0-xi has root 3: endpoint 4 brackets
    # it, endpoint 2 cannot. W0's derivative is constant, so all primals may die.
    for function, expected in zip(
        (_unrelated_field, _compiled_value, _compiled_forward, _compiled_reverse),
        (3.0, 3.0, 1.0, 1.0),
        strict=True,
    ):
        assert float(function(3.0, 4.0, family=family)) == expected
        with pytest.raises(Exception, match="tidal crossing"):
            jax.block_until_ready(function(3.0, 2.0, family=family))


@pytest.mark.parametrize("family", _FAMILIES)
def test_standalone_df_batch_rejects_only_invalid_members(linear_solvers, family):
    """Catch a vmapped conditional callback refusing even an all-valid batch."""
    np.testing.assert_array_equal(
        _compiled_batch(3.0, jnp.array([4.0, 5.0]), family=family), [3.0, 3.0]
    )
    with pytest.raises(Exception, match="tidal crossing"):
        jax.block_until_ready(
            _compiled_batch(3.0, jnp.array([4.0, 2.0]), family=family)
        )


def _scale(w, endpoint, *, family, forward=False):
    df = _make_df(w, endpoint, family=family, n_points=128, forward=forward)
    if family == "king":
        return df._sigma(1.0, 1.0)
    if family == "michie":
        return jnp.sqrt(1.0 / (9.0 * df.r_c * df.mu))
    return df._s(1.0, 1.0)


_physical_scale = jax.jit(_scale, static_argnames="family")


@partial(jax.jit, static_argnames=("family", "forward"))
def _physical_scale_derivative(w, endpoint, *, family, forward):
    function = lambda x: _scale(x, endpoint, family=family, forward=forward)
    return jax.jacfwd(function)(w) if forward else jax.grad(function)(w)


@pytest.mark.parametrize(
    "family,baseline",
    zip(
        _FAMILIES,
        (
            (0.518925408748365, -0.13156563354091072, -0.131565633540911),
            (0.5189257302568843, -0.13156517774403936, -0.1315651777354359),
            (0.5189254087483786, -0.1315656335478756, -0.13156563354787568),
        ),
        strict=True,
    ),
)
def test_physical_df_preserves_scale_and_ad_and_rejects_short_domain(family, baseline):
    """Catch changed resolved velocity scales or incomplete-domain normalization."""
    # Values with mu = -xi^2 W'/9 from the ODE state beyond r_t: W0=3, r_c=1,
    # Michie r_a=100, LIMEPY g=1 isotropic, xi_max=20, 128 ODE nodes, G=M_total=1.
    # A 16-eps regression bound permits compiler roundoff. King and LIMEPY g=1
    # are also checked against DOP853: measured 1.5e-10 and 4.2e-7 for the
    # derivative at rtol 1e-10 (1.2e-8 and 1.4e-6 at rtol 1e-8; the old
    # trapezoid mass gave 1.1e-7 and 1.2e-5).
    value = _physical_scale(3.0, 20.0, family=family)
    np.testing.assert_allclose(
        value, baseline[0], rtol=16 * np.finfo(float).eps, atol=0
    )
    if family != "michie":
        np.testing.assert_allclose(value, _DOP853_SIGMA, rtol=1e-9, atol=0)
    with pytest.raises(Exception, match="tidal crossing"):
        jax.block_until_ready(_physical_scale(3.0, 0.1, family=family))
    for forward, expected in zip((True, False), baseline[1:], strict=True):
        actual = _physical_scale_derivative(3.0, 20.0, family=family, forward=forward)
        np.testing.assert_allclose(
            actual, expected, rtol=16 * np.finfo(float).eps, atol=0
        )
        if family != "michie":
            np.testing.assert_allclose(actual, _DOP853_DSIGMA, rtol=1e-6, atol=0)
        # The retained root is xi~4.7, while W(.1)=3-.015+O(.1^4)>0.
        with pytest.raises(Exception, match="tidal crossing"):
            jax.block_until_ready(
                _physical_scale_derivative(3.0, 0.1, family=family, forward=forward)
            )
