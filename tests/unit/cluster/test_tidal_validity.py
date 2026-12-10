"""Engine A models must have a finite tidal radius, and keep r_t = r_c xi_t exactly.

The coupled Poisson solve stops where the potential reaches zero. A model whose
potential never does (here g = 3.4 at W0 = 5, which the single-mass LIMEPY family
also leaves untruncated out to 1e8 core radii) has no tidal radius and must be
refused on every path: eager, JIT, forward and reverse AD, for both constructors.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.imf import Maschberger


def _model(w0, r_c, *, factory, g, adjoint):
    settings = dict(W0=w0, g=g, r_c=r_c, adjoint=adjoint)
    if factory == "components":
        return MultiComponentCluster.from_components(
            alpha_j=jnp.array([0.5, 0.5]),
            w_j=jnp.ones(2),
            m_j=jnp.array([1.0, 2.0]),
            **settings,
        )
    # At delta=0 all component density laws coincide, so the initial target
    # fractions already satisfy the fit.
    return MultiComponentCluster.from_imf(
        Maschberger(alpha=2.3, m_min=0.1, m_max=20.0),
        n_comp=2,
        delta=0.0,
        n_iter=0,
        **settings,
    )


def _unrelated_field(w0, *, factory, adjoint):
    model = _model(w0, 1.0, factory=factory, g=3.4, adjoint=adjoint)
    return model.m_j if factory == "components" else model.r_c


_unrelated_jit = eqx.filter_jit(_unrelated_field)
_unrelated_forward = eqx.filter_jit(eqx.filter_jacfwd(_unrelated_field))
_unrelated_reverse = eqx.filter_jit(eqx.filter_jacrev(_unrelated_field))


@pytest.mark.parametrize("factory", ["components", "imf"])
@pytest.mark.parametrize("mode", ["eager", "jit", "forward", "reverse"])
def test_untruncated_model_is_refused(factory, mode):
    evaluate = {
        "eager": _unrelated_field,
        "jit": _unrelated_jit,
        "forward": _unrelated_forward,
        "reverse": _unrelated_reverse,
    }[mode]
    adjoint = diffrax.ForwardMode() if mode == "forward" else None
    with pytest.raises(Exception, match="did not reach zero"):
        jax.block_until_ready(
            evaluate(jnp.array(5.0), factory=factory, adjoint=adjoint)
        )


def _resolved_radius(r_c, *, factory, adjoint):
    return _model(jnp.array(5.0), r_c, factory=factory, g=1.0, adjoint=adjoint).r_t


_radius_jit = eqx.filter_jit(_resolved_radius)
_radius_forward = eqx.filter_jit(eqx.filter_jacfwd(_resolved_radius))
_radius_reverse = eqx.filter_jit(eqx.filter_jacrev(_resolved_radius))


@pytest.mark.parametrize("factory", ["components", "imf"])
def test_resolved_model_retains_radius_homology_and_both_derivatives(factory):
    """r_t = r_c xi_t with xi_t independent of r_c: value and both AD modes."""
    unit_radius = _radius_jit(jnp.array(1.0), factory=factory, adjoint=None)
    scaled = _radius_jit(jnp.array(1.5), factory=factory, adjoint=None)
    forward = _radius_forward(
        jnp.array(1.5), factory=factory, adjoint=diffrax.ForwardMode()
    )
    reverse = _radius_reverse(jnp.array(1.5), factory=factory, adjoint=None)
    np.testing.assert_allclose(scaled, 1.5 * unit_radius, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(forward, unit_radius, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(reverse, unit_radius, rtol=1e-12, atol=0.0)
