"""Lowered-DF velocity scales from the continuous Poisson solution.

The velocity scale sigma = (G M / 9 r_c mu)^(1/2) uses mu = -xi_t^2 W'(xi_t)/9 at
the tidal root of the solver's continuous solution. Values and forward/reverse
derivatives are checked against an independent DOP853 solve; a model with no
finite tidal radius is refused before normalization, eagerly and under JIT.
"""

from functools import partial

import diffrax
import jax
import numpy as np
import pytest

from progenax.kinematics import king_df, limepy_df, michie_df

_FAMILIES = ("king", "michie", "limepy")
# King W0=3 velocity scale sigma = (9 mu)^(-1/2) (G = M = r_c = 1) and its W0
# derivative from an independent SciPy DOP853 solve (rtol 3e-12; central step 1e-4),
# ``_independent_reference`` in tests/unit/profiles/test_king_normalization_chain.py.
_DOP853_SIGMA = 0.5189254086706881
_DOP853_DSIGMA = -0.13156568817729308


def _make_df(w, *, family, forward=False):
    kwargs = dict(
        speed_method="quadrature",
        adjoint=diffrax.ForwardMode() if forward else None,
    )
    if family == "king":
        return king_df.KingVelocityDF(w, 1.0, **kwargs)
    if family == "michie":
        return michie_df.MichieVelocityDF(w, 1.0, 100.0, **kwargs)
    return limepy_df.LIMEPYVelocityDF(w, 1.0, 1.0, **kwargs)


def _scale(w, *, family, forward=False):
    df = _make_df(w, family=family, forward=forward)
    if family == "king":
        return df._sigma(1.0, 1.0)
    if family == "michie":
        return (9.0 * df.r_c * df.mu) ** -0.5
    return df._s(1.0, 1.0)


_physical_scale = jax.jit(_scale, static_argnames="family")


@partial(jax.jit, static_argnames=("family", "forward"))
def _physical_scale_derivative(w, *, family, forward):
    def function(x):
        return _scale(x, family=family, forward=forward)

    return jax.jacfwd(function)(w) if forward else jax.grad(function)(w)


@pytest.mark.parametrize("family", ["king", "limepy"])
def test_velocity_scale_and_derivative_match_independent_solve(family):
    """King and LIMEPY g=1 at W0 = 3 (the derivative's reference is a central
    difference with error ~1e-7)."""
    np.testing.assert_allclose(
        _physical_scale(3.0, family=family), _DOP853_SIGMA, rtol=1e-9
    )
    for forward in (True, False):
        np.testing.assert_allclose(
            _physical_scale_derivative(3.0, family=family, forward=forward),
            _DOP853_DSIGMA,
            rtol=1e-6,
        )


def test_michie_velocity_scale_matches_limepy_g1():
    """Michie-King and anisotropic LIMEPY g=1 share sigma and its W0 derivative."""

    def lim_scale(w):
        return limepy_df.LIMEPYVelocityDF(
            w, 1.0, 1.0, 100.0, speed_method="quadrature"
        )._s(1.0, 1.0)

    np.testing.assert_allclose(
        _physical_scale(3.0, family="michie"), lim_scale(3.0), rtol=1e-10
    )
    # Different density quadratures, different adaptive steps: the derivatives
    # agree to their discretization error (measured 1.5e-8; King vs DOP853 4e-7).
    expected = jax.grad(lim_scale)(3.0)
    for forward in (True, False):
        np.testing.assert_allclose(
            _physical_scale_derivative(3.0, family="michie", forward=forward),
            expected,
            rtol=2e-7,
        )


@pytest.mark.parametrize("family", ["michie", "limepy"])
def test_untruncated_df_refused_before_normalization(family):
    """Michie r_a = 2 r_c at W0 = 7 and LIMEPY g = 3.6 have no tidal radius."""

    def build(w):
        if family == "michie":
            return michie_df.MichieVelocityDF(w, 1.0, 2.0, speed_method="quadrature").mu
        return limepy_df.LIMEPYVelocityDF(w, 3.6, 1.0, speed_method="quadrature").mu

    w = 7.0 if family == "michie" else 5.0
    with pytest.raises(ValueError, match="did not reach zero"):
        build(w)
    with pytest.raises(Exception, match="did not reach zero"):
        jax.block_until_ready(jax.jit(build)(w))
