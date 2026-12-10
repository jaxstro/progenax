# progenax/src/progenax/cluster/rqmc.py
"""Population expectations and their parameter gradients by randomized QMC.

For a cluster model built from parameters ``theta`` and a scalar observable ``O``
of one catalogue, estimate ``E_theta[O]`` and ``grad_theta E_theta[O]`` with
standard errors. Four parts (2026-12-09 design):

1. **Pathwise derivatives** of every continuous draw (radius, speed, angles) at
   fixed uniforms.
2. **Measure-valued derivatives** of the discrete component labels: single-star
   replacement, ``sum_j (dpi_j) N (E[O | c_I = j] - E[O])``, unbiased for any
   observable (pair statistics included).
3. **Randomized QMC across realizations.** One catalogue is one point of a
   scrambled Sobol net in the space of all its ``7 N + 7`` uniforms; the stars
   inside a catalogue remain independent draws. Standard errors come from
   independent scramblings (``jaxstro.numerics.gradient_estimators``). The ``P``
   replacement probes of a catalogue are a 6-D Sobol net, digitally shifted by six
   of those uniforms (one more picks the slot offset): each probe is exactly
   uniform, so the replacement term stays unbiased, while the net integrates the
   replaced star's phase space at the QMC rate. For the Fig 4b model (N = 64,
   P = 16) this cuts the probe variance of the d<2T>/da label term 32x relative
   to independent probes (paper repo scripts/decompose_label_term.py).
4. **Control variates with exact means.** The catalogue mean stellar mass and mean
   squared radius have exact expectations under the sampler (component weights
   and the radial sampler's own second moments); their estimates, and those of
   their gradients, are subtracted with cross-fitted coefficients.

Gradients are taken with respect to the model's arrays per catalogue, averaged,
and pulled back to ``theta`` once per replicate through the constructor's VJP
(the map is linear, so averaging first is exact).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxstro.numerics.gradient_estimators import (
    ExpectationEstimate,
    control_variate_estimate,
    rqmc_expectation,
)

from progenax.builders import ICResult
from progenax.cluster._qmc import _SOBOL_BITS, sobol_integer_points_6d
from progenax.cluster._radial_cdf import (
    inverse_cdf_second_moments,
    radial_second_moments,
)
from progenax.cluster.sampling import (
    _build_engine_a_speed_table,
    _cluster_from_uniforms,
    _coupled_discrete_term_from_uniforms,
)

_STAR_COORDS = 7  # radius, label, speed, angle, tangential azimuth, pos cos, pos azimuth
_PROBE_COORDS = 7  # six digital-shift coordinates of the probe net, one slot offset


def _component_weights(model):
    return jax.nn.softmax(jnp.log(model.N_frac_j + 1e-30))


def exact_control_means(model):
    """Exact ``E[mean stellar mass]`` and ``E[mean r^2]`` of one catalogue."""
    pi = _component_weights(model)
    r2_j = (
        radial_second_moments(model._r_grid, model.engine_a.radial_pdf_j)
        if model.engine == "A"
        else inverse_cdf_second_moments(model._r_grid, model._cdf_j)
    )
    return jnp.stack([pi @ model.m_j, pi @ r2_j])


def _probe_net(shift, n_probes):
    """First ``n_probes`` 6-D Sobol points, digitally shifted (XOR) by ``shift``.

    A digital shift by a uniform vector makes every point exactly uniform on the
    ``2^-53`` grid and keeps the point set a net, so the probe average is unbiased.
    """
    scale = float(1 << _SOBOL_BITS)
    base = sobol_integer_points_6d(n_probes)
    sh = jnp.floor(shift * scale).astype(jnp.uint64)
    return (jnp.bitwise_xor(base, sh[None, :]).astype(jnp.float64) + 0.5) / scale


def _split_uniforms(u, n_stars, n_probes):
    star = u[: _STAR_COORDS * n_stars].reshape(_STAR_COORDS, n_stars)
    u_rad, u_cat = star[0], star[1]
    u6 = jnp.stack([u_rad, star[2], star[3], star[4], star[5], star[6]], axis=1)
    rest = u[_STAR_COORDS * n_stars : _STAR_COORDS * n_stars + _PROBE_COORDS]
    u_probes = _probe_net(rest[:6], n_probes)
    offset = jnp.floor(rest[6] * n_stars).astype(jnp.int32) % n_stars
    return u_cat, u6, u_probes, offset


def _catalogue_surrogate(model, table, u, observable, n_stars, n_probes, G):
    """Vector ``[O, mean m, mean r^2]`` whose first derivative is the estimator."""
    u_cat, u6, u_probes, offset = _split_uniforms(u, n_stars, n_probes)
    pos, vel, masses, radii, labels = _cluster_from_uniforms(model, u_cat, u6, G, table)

    def vector_observable(ic):
        value = jnp.asarray(observable(ic))
        if value.ndim != 0:
            raise ValueError("observable must return a scalar")
        return jnp.stack(
            [value, jnp.mean(ic.masses), jnp.mean(jnp.sum(ic.positions**2, axis=1))]
        )

    ic = ICResult(
        positions=pos,
        velocities=vel,
        masses=masses,
        stellar_radii=radii,
        component_id=labels,
    )
    y = vector_observable(ic)
    pi = _component_weights(model)
    delta = _coupled_discrete_term_from_uniforms(
        model, vector_observable, u_probes, offset, G, table,
        pos, vel, masses, radii, labels, pi,
    )
    return y + jnp.tensordot(pi - jax.lax.stop_gradient(pi), delta, axes=1)


def rqmc_expectation_and_gradient(
    build,
    theta,
    observable,
    key,
    n_stars: int,
    G: float,
    *,
    level: int = 6,
    replicates: int = 16,
    n_probes: int = 32,
    control_variates: bool = False,
):
    """Estimate ``E_theta[observable]`` and its gradient in ``theta`` with errors.

    Args:
        build: ``theta -> MultiComponentCluster`` (differentiable constructor).
        theta: Parameter pytree.
        observable: ``ICResult -> scalar``; differentiable at fixed labels.
        key: JAX key (scramblings and padding).
        n_stars: Stars per catalogue (static).
        G: Gravitational constant in the model's units.
        level: ``2^level`` catalogues per replicate.
        replicates: Independent scramblings (at least 5 with control variates).
        n_probes: Replacement probes per catalogue, a power of two (a Sobol net).
        control_variates: Subtract the exact-mean controls (mean mass, mean r^2) with a
            cross-fitted coefficient (default False). Under RQMC these controls explain
            R^2 = 0.01-0.15 of the residual scatter of W, 2T, Q and mass-weighted r^2,
            so the standard error changes by 0.95-1.04x at 64 replicates and rises up
            to ~1.2x at 16 (paper repo scripts/diagnose_control_variates.py). They make
            observables built from mass or r^2 alone exact.

    Returns:
        ``(value, gradient)``, each an ``ExpectationEstimate``; ``gradient.mean`` has
        the structure of ``theta``.
    """
    if n_probes < 1 or n_probes & (n_probes - 1):
        raise ValueError(f"n_probes must be a power of two, got {n_probes}")
    model, ctor_vjp = eqx.filter_vjp(build, theta)
    table = _build_engine_a_speed_table(model)
    dim = _STAR_COORDS * n_stars + _PROBE_COORDS

    def per_catalogue(u):
        f = lambda mt: _catalogue_surrogate(  # noqa: E731
            mt[0], mt[1], u, observable, n_stars, n_probes, G
        )
        y, vjp = eqx.filter_vjp(f, (model, table))
        grads = jax.vmap(lambda ct: vjp(ct)[0])(jnp.eye(3, dtype=y.dtype))
        return jax.lax.stop_gradient(y), grads

    est = rqmc_expectation(per_catalogue, dim, key=key, level=level, replicates=replicates)
    y_reps, mt_reps = est.replicate_means  # (R, 3), pytree with leading (R, 3)

    if table is None:
        def pull(model_bar, _table_bar):
            return ctor_vjp(model_bar)[0]
    else:
        _, table_vjp = eqx.filter_vjp(_build_engine_a_speed_table, model)

        def pull(model_bar, table_bar):
            extra = table_vjp(table_bar)[0]
            total = jax.tree.map(
                lambda a, b: b if a is None else (a if b is None else a + b),
                model_bar,
                extra,
                is_leaf=lambda x: x is None,
            )
            return ctor_vjp(total)[0]

    def pull_rep(mt_r):
        return jax.vmap(lambda m_b, t_b: ravel_pytree(pull(m_b, t_b))[0])(*mt_r)

    theta_flat, unravel = ravel_pytree(theta)
    g_reps = jax.lax.map(pull_rep, mt_reps)  # (R, 3, n_theta)

    if not control_variates:
        value = ExpectationEstimate(
            jnp.mean(y_reps[:, 0]),
            jnp.std(y_reps[:, 0], ddof=1) / jnp.sqrt(replicates),
            y_reps[:, 0],
        )
        g = g_reps[:, 0, :]
        grad = ExpectationEstimate(
            unravel(jnp.mean(g, axis=0)),
            unravel(jnp.std(g, axis=0, ddof=1) / jnp.sqrt(replicates)),
            g,
        )
        return value, grad

    mu, mu_vjp = jax.vjp(lambda th: exact_control_means(build(th)), theta)
    grad_mu = jnp.stack([ravel_pytree(mu_vjp(e)[0])[0] for e in jnp.eye(2)])  # (2, n)
    value = control_variate_estimate(y_reps[:, 0], y_reps[:, 1:], mu)

    def cv_component(k):
        return control_variate_estimate(
            g_reps[:, 0, k], g_reps[:, 1:, k], grad_mu[:, k]
        )

    comps = [cv_component(k) for k in range(theta_flat.shape[0])]
    grad = ExpectationEstimate(
        unravel(jnp.stack([c.mean for c in comps])),
        unravel(jnp.stack([c.stderr for c in comps])),
        jnp.stack([c.replicate_means for c in comps], axis=1),
    )
    return value, grad


__all__ = ["exact_control_means", "rqmc_expectation_and_gradient"]
