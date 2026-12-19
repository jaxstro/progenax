"""Tidal-radius contract of the continuous Poisson solution.

The solve stops where W = 0, located on the solver's continuous solution; a model
whose potential never reaches zero is refused, eagerly, under JIT, in forward and
reverse AD, and per member under vmap. Valid roots are checked against an
independent DOP853 solve and their length-scale homology.
"""

from functools import partial

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.profiles import king, limepy, michie
from progenax.profiles._spherical_poisson import (
    regular_center_state,
    solve_to_tidal_radius,
)

_FAMILIES = ("king", "michie", "limepy")
# King W0=3 tidal root and its W0 derivative from an independent SciPy DOP853
# solve (rtol 3e-12; ``_independent_reference`` in test_king_normalization_chain).
_DOP853_XI_T = 4.699407432758886
_DOP853_DXI_T = 1.7688732227050252


def _source_scaled_king(xi, y, args):
    """King's Poisson equation with its source scaled by c: c = 1 is King at
    W0 = 3; c = 0 is source free, W stays at W0 and never reaches zero."""
    (c,) = args
    rho = king.king_lowered_maxwellian_density(y[0])
    rho0 = king.king_lowered_maxwellian_density(jnp.asarray(3.0))
    return jnp.array([y[1], -2.0 * y[1] / xi - 9.0 * c * rho / rho0])


def _xi_t(c, adjoint=None):
    return solve_to_tidal_radius(
        _source_scaled_king,
        regular_center_state(3.0, 1e-6, c),
        (c,),
        3.0,
        central_source=c,
        adjoint=adjoint,
    ).xi_t


def test_untruncated_solution_rejected_in_eager_jit_ad_and_vmap():
    """A potential that never reaches zero is refused on every transformation path;
    a truncating member of the same batch is not."""
    assert float(_xi_t(1.0)) == pytest.approx(_DOP853_XI_T, rel=1e-10)
    for function in (
        _xi_t,
        jax.jit(_xi_t),
        jax.jit(jax.jacfwd(lambda c: _xi_t(c, diffrax.ForwardMode()))),
        jax.jit(jax.grad(_xi_t)),
    ):
        with pytest.raises(Exception, match="did not reach zero"):
            jax.block_until_ready(function(0.0))
    batch = jax.jit(jax.vmap(_xi_t))
    np.testing.assert_allclose(batch(jnp.array([1.0, 1.0])), _DOP853_XI_T, rtol=1e-10)
    with pytest.raises(Exception, match="did not reach zero"):
        jax.block_until_ready(batch(jnp.array([1.0, 0.0])))


def _make_profile(w, r_c=1.0, *, family, forward=False):
    adjoint = diffrax.ForwardMode() if forward else None
    if family == "king":
        return king.KingProfile.from_W0_rc(w, r_c, adjoint=adjoint)
    if family == "michie":
        return michie.MichieProfile.from_W0_rc(w, r_c, 100.0 * r_c, adjoint=adjoint)
    return limepy.LIMEPYProfile.from_W0_rc(w, 1.0, r_c, adjoint=adjoint)


@partial(jax.jit, static_argnames="family")
def _root_and_scale_derivatives(w, *, family):
    def radius(r_c, forward=False):
        return _make_profile(w, r_c, family=family, forward=forward).r_t

    return (
        radius(2.0),
        jax.jvp(lambda r: radius(r, True), (2.0,), (1.0,)),
        jax.value_and_grad(radius)(2.0),
    )


@pytest.mark.parametrize("family", _FAMILIES)
def test_root_and_unit_homology(family):
    """r_t = r_c xi_t and d r_t / d r_c = xi_t (the root is found in xi; Michie's
    anisotropy radius scales with r_c here, so xi_t is independent of r_c).

    A differentiated solve integrates the sensitivities with the state under one
    step control, so its xi_t may differ from the undifferentiated one within the
    ODE tolerance (Michie, whose anisotropy radius is then traced: 1.2e-11); the
    homology holds exactly within each."""
    value, (v_fwd, forward), (v_rev, reverse) = _root_and_scale_derivatives(
        3.0, family=family
    )
    xi_t = float(_make_profile(3.0, family=family).r_t)
    np.testing.assert_allclose(value, 2.0 * xi_t, rtol=1e-14, atol=0)
    np.testing.assert_allclose([v_fwd, v_rev], value, rtol=1e-10, atol=0)
    np.testing.assert_allclose(
        [forward, reverse], [v_fwd / 2.0, v_rev / 2.0], rtol=1e-12, atol=0
    )


@partial(jax.jit, static_argnames=("family", "forward"))
def _root_derivative(w, *, family, forward):
    def radius(value):
        return _make_profile(value, family=family, forward=forward).r_t

    return jax.jacfwd(radius)(w) if forward else jax.grad(radius)(w)


@pytest.mark.parametrize("family", ["king", "limepy"])
def test_root_and_derivative_match_independent_solve(family):
    """King and LIMEPY g=1 at W0 = 3 against an independent DOP853 root and a
    central difference of it (step 1e-4, error ~1e-7): the root by event location
    on the continuous solution, its derivative by the implicit-function theorem."""
    np.testing.assert_allclose(
        _make_profile(3.0, family=family).r_t, _DOP853_XI_T, rtol=1e-10
    )
    for forward in (True, False):
        np.testing.assert_allclose(
            _root_derivative(3.0, family=family, forward=forward),
            _DOP853_DXI_T,
            rtol=3e-7,
        )


def test_michie_root_and_derivative_match_limepy_g1():
    """Michie-King equals anisotropic LIMEPY g=1 (independent density quadratures)."""
    mic = michie.MichieProfile.from_W0_rc(3.0, 1.0, 100.0)
    lim = limepy.LIMEPYProfile.from_W0_rc(3.0, 1.0, 1.0, r_a=100.0)
    np.testing.assert_allclose(mic.r_t, lim.r_t, rtol=1e-10)

    def lim_radius(w):
        return limepy.LIMEPYProfile.from_W0_rc(w, 1.0, 1.0, r_a=100.0).r_t

    # Two solves with different density quadratures take different adaptive steps;
    # their discrete derivatives agree to the derivative's discretization error
    # (measured 2.1e-8; King's against DOP853 is 4e-7).
    expected = jax.grad(lim_radius)(3.0)
    for forward in (True, False):
        np.testing.assert_allclose(
            _root_derivative(3.0, family="michie", forward=forward),
            expected,
            rtol=2e-7,
        )


@pytest.mark.parametrize(
    "family,args", [("michie", (7.0, 1.0, 2.0)), ("limepy", (5.0, 3.6, 1.0))]
)
def test_untruncated_family_models_raise(family, args):
    """Strong radial anisotropy (Michie r_a = 2 r_c at W0 = 7) and g >= 3.5 LIMEPY
    have no finite truncation radius: refused eagerly and under JIT."""
    cls = michie.MichieProfile if family == "michie" else limepy.LIMEPYProfile
    with pytest.raises(ValueError, match="did not reach zero"):
        cls.from_W0_rc(*args)
    traced = jax.jit(lambda w: cls.from_W0_rc(w, *args[1:]).r_t)
    with pytest.raises(Exception, match="did not reach zero"):
        jax.block_until_ready(traced(args[0]))
