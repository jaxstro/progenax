"""Exact radial concentration of the massive stars (hard selection)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.diagnostics import radial_concentration

jax.config.update("jax_enable_x64", True)


def _oracle(pos, m, sel_mask, project=True):
    x = pos[:, :2] if project else pos
    c = x[sel_mask].mean(axis=0)
    r = np.linalg.norm(x - c, axis=1)
    return r[sel_mask].mean() / r.mean()


def _cluster(n=400, seed=0, segregated=False):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3))
    m = rng.pareto(1.35, size=n) + 0.5
    if segregated:
        order = np.argsort(np.linalg.norm(pos, axis=1))
        m = np.sort(m)[::-1][np.argsort(order)]
    return pos, m


@pytest.mark.parametrize("project", [True, False])
def test_matches_numpy_oracle_by_cut_and_by_count(project):
    pos, m = _cluster()
    m_cut = np.quantile(m, 0.95)
    sel = m > m_cut
    ref = _oracle(pos, m, sel, project)
    by_cut = radial_concentration(jnp.asarray(pos), jnp.asarray(m), m_cut=m_cut, project=project)
    by_n = radial_concentration(
        jnp.asarray(pos), jnp.asarray(m), n_massive=int(sel.sum()), project=project
    )
    np.testing.assert_allclose(float(by_cut), ref, rtol=1e-13)
    np.testing.assert_allclose(float(by_n), ref, rtol=1e-13)


def test_scale_invariant_cgs():
    pos, m = _cluster(seed=1)
    pc, msun = 3.0857e18, 1.989e33
    a = radial_concentration(jnp.asarray(pos), jnp.asarray(m), n_massive=20)
    b = radial_concentration(jnp.asarray(pos * pc), jnp.asarray(m * msun), n_massive=20)
    np.testing.assert_allclose(float(a), float(b), rtol=1e-12)


def test_segregated_below_one_unsegregated_near_one():
    pos, m = _cluster(n=2000, seed=2, segregated=True)
    c_seg = float(radial_concentration(jnp.asarray(pos), jnp.asarray(m), n_massive=50))
    pos, m = _cluster(n=2000, seed=2, segregated=False)
    c_rand = float(radial_concentration(jnp.asarray(pos), jnp.asarray(m), n_massive=50))
    assert c_seg < 0.4
    # 50 random stars in a projected Gaussian: <r> scatter ~ 0.52/sqrt(50) ~ 0.07
    assert abs(c_rand - 1.0) < 0.25


def test_position_gradient_matches_central_differences():
    pos, m = _cluster(n=200, seed=3)
    pos = jnp.asarray(pos)
    f = lambda p: radial_concentration(p, jnp.asarray(m), n_massive=10)
    g = jax.grad(f)(pos)
    rng = np.random.default_rng(4)
    for _ in range(5):
        d = jnp.asarray(rng.normal(size=pos.shape))
        h = 1e-6
        fd = (f(pos + h * d) - f(pos - h * d)) / (2 * h)
        np.testing.assert_allclose(float(jnp.vdot(g, d)), float(fd), rtol=1e-7, atol=1e-10)


def test_mass_gradient_is_zero_selection_is_piecewise_constant():
    pos, m = _cluster(n=100, seed=5)
    g = jax.grad(lambda mm: radial_concentration(jnp.asarray(pos), mm, m_cut=2.0))(jnp.asarray(m))
    assert float(jnp.max(jnp.abs(g))) == 0.0


def test_requires_exactly_one_selection():
    pos, m = _cluster(n=10)
    with pytest.raises(ValueError):
        radial_concentration(jnp.asarray(pos), jnp.asarray(m))
    with pytest.raises(ValueError):
        radial_concentration(jnp.asarray(pos), jnp.asarray(m), m_cut=1.0, n_massive=3)
