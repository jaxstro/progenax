# progenax/src/progenax/cluster/sampling.py
"""Cluster sampling and first-order population-expectation estimation.

Construction and equilibrium oracles live in ``multicomponent``. This module
owns categorical assignment, conditional phase-space draws, and first-order
population expectation gradients.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.quad import gauss_legendre_nodes
from jaxtyping import PRNGKeyArray

from progenax.builders import ICResult
from progenax.cluster._qmc import scrambled_sobol_6d
from progenax.cluster._radial_cdf import inverse_cdf_second_moments
from progenax.cluster.eddington_engine import engine_b_star_velocities
from progenax.kinematics._speed_kernels import (
    _N_C,
    _sample_costheta_given_u,
    _sample_costheta_given_u_uniform,
)
from progenax.kinematics.eddington import (
    _df_speed_second_moment,
    _sample_speed_from_f_table_uniform,
    assign_om_directions,
)
from progenax.profiles.limepy_multimass import _isotropic_dirs
from progenax.profiles.limepy_tables import AnisoSpeedCDFTable, SpeedCDFTable
from progenax.stellar import zams_radius

_PROBE_TAG = 0xC0B1ED01


def _engine_a_radii(model, probabilities, components):
    """Engine A radii: certified inverse of component j's mass profile nu_j(<r)/nu_j.

    The profile is an ODE state of the coupled solve (exact to its tolerance);
    the derivative of each radius follows from the implicit-function theorem.
    """
    solution = model.engine_a.solution
    n_comp = model.m_j.shape[0]
    selector = jax.nn.one_hot(components, n_comp, dtype=jnp.float64)

    def cdf(r, params):
        sol, r_c, pick = params
        return jnp.sum(pick * sol.component_mass(r / r_c) / sol.nu_j)

    zero = jnp.zeros((), dtype=jnp.float64)
    return jax.vmap(
        lambda u, pick: certified_ppf(
            cdf, (solution, model.r_c, pick), u, zero, model.r_t
        )
    )(probabilities, selector)


def _engine_a_potential(model, radii, components):
    """Component potential W_j(r) = rescale_j W(r) >= 0 on the continuous solution."""
    return model.rescale_j[components] * model.engine_a.solution.potential(
        radii / model.r_c
    )


def _build_engine_a_speed_table(model):
    """Build the shared Engine A speed-CDF table once, or None for Engine B."""
    if model.engine != "A":
        return None
    w_max = jnp.max(model.rescale_j) * model.W0
    if model.is_aniso:
        p_box = jnp.maximum((model.r_t / model.r_c) / jnp.min(model.ra_hat_j), 1e-3)
        return AnisoSpeedCDFTable.build(w_max, p_box, model.g)
    return SpeedCDFTable.build(w_max, model.g)


@eqx.filter_jit
def _sample_cluster_arrays(
    model, key: PRNGKeyArray, n_stars: int, G: float, *, _speed_table=None
):
    """Return positions, velocities, masses, stellar radii, and component labels.

    Engine and anisotropy branches are static under JIT. The key sequence is
    shared with the conditional sampler used for discrete-mixture validation.
    """
    k_assign = jax.random.split(key, 5)[0]
    c = jax.random.categorical(
        k_assign, jnp.log(model.N_frac_j), shape=(n_stars,)
    )
    return _sample_cluster_arrays_given_components(
        model, key, c, G, _speed_table=_speed_table
    )


@eqx.filter_jit
def _sample_cluster_arrays_given_components(
    model, key, c, G, *, radial_probabilities=None, _speed_table=None
):
    """Conditional sampler with the public sampler's unchanged key splitting.

    Optional radial probabilities expose the existing inverse for stratified
    validation; ordinary cluster draws use the original uniform key sequence.
    """
    n_stars = c.shape[0]
    _, k_pos, k_pdir, k_speed, k_vdir = jax.random.split(key, 5)
    m_i = model.m_j[c]
    M_total = jnp.sum(m_i)  # the cluster mass IS the sum of its stars

    # Engine A inverts integrated linear radial density; Engine B retains its CDF.
    u = (
        jax.random.uniform(k_pos, (n_stars,))
        if radial_probabilities is None
        else radial_probabilities
    )
    if model.engine == "A":
        radii = _engine_a_radii(model, u, c)
    else:
        radii = jax.vmap(
            lambda uu, cc: jnp.interp(uu, model._cdf_j[cc], model._r_grid)
        )(u, c)
    p_dirs = _isotropic_dirs(k_pdir, n_stars)
    pos = radii[:, None] * p_dirs
    speed_keys = jax.random.split(k_speed, n_stars)

    if model.engine == "B":
        # Engine B (static Python branch -- compiled per engine, zero runtime
        # dispatch): per-star Psi on the shared sampler grid, dimensionless
        # speed from the star's component Eddington row, physical scale
        # sqrt(G M_sampled / (4 pi mu)) from the ACTUAL sampled mass, OM
        # stretched directions with per-star r_a_j[c] (inf -> isotropic).
        vel = engine_b_star_velocities(
            model.engine_b, speed_keys, k_vdir, pos, radii, model._r_grid, c, G, M_total
        )
        return pos, vel, m_i, zams_radius(m_i), c

    # Engine A: per-star rescaled potential W_j(r) = psi(r)/w_j^2 and velocity
    # scale s_i = s w_j[c] (shared by the iso/aniso paths below).
    s = jnp.sqrt(G * M_total / (9.0 * model.r_c * model.mu_tot))
    s_i = s * model.w_j[c]
    W_i = _engine_a_potential(model, radii, c)
    table = _build_engine_a_speed_table(model) if _speed_table is None else _speed_table

    if model.is_aniso:
        # Anisotropic: the speed u comes from ONE precomputed 3-D speed-MARGINAL
        # CDF table (Task 6) replacing the per-star 256-point quadrature of
        # _sample_speed_angle; the angular conditional cos(theta)|u stays EXACT
        # (_sample_costheta_given_u -- the same code _sample_speed_angle calls).
        p_i = (radii / model.r_c) / model.ra_hat_j[c]
        ku_kc = jax.vmap(jax.random.split)(speed_keys)
        unif = jax.vmap(lambda kk: jax.random.uniform(kk))(ku_kc[:, 0])
        u_sp = jax.vmap(table.inverse)(W_i, p_i, unif)
        cos_t = jax.vmap(lambda kk, uu, pp: _sample_costheta_given_u(kk, uu, pp, _N_C))(
            ku_kc[:, 1], u_sp, p_i
        )
        u_r = u_sp * cos_t
        u_t = u_sp * jnp.sqrt((1.0 - cos_t) * (1.0 + cos_t))
        v_r, v_t = s_i * u_r, s_i * u_t
        # v_r along r_hat (signed); v_t in a random azimuth perpendicular to r_hat.
        # r_hat is the position direction itself (defined at r = 0 too); t_hat is
        # a Gaussian vector's part normal to it, nonzero with probability one.
        r_hat = p_dirs
        rand = jax.random.normal(k_vdir, (n_stars, 3))
        rand = rand - jnp.sum(rand * r_hat, axis=1, keepdims=True) * r_hat
        t_hat = rand / jnp.linalg.norm(rand, axis=1, keepdims=True)
        vel = v_r[:, None] * r_hat + v_t[:, None] * t_hat
    else:
        # Isotropic: ONE precomputed speed-CDF table replaces per-star quadrature.
        unif = jax.vmap(lambda kk: jax.random.uniform(kk))(speed_keys)
        u_speed = jax.vmap(table.inverse)(W_i, unif)
        vel = (s_i * u_speed)[:, None] * _isotropic_dirs(k_vdir, n_stars)

    return pos, vel, m_i, zams_radius(m_i), c


def _sample_cluster_arrays_from_uniforms(
    model,
    u_cat,
    u_rad,
    u_speed,
    u_ang,
    k_pdir: PRNGKeyArray,
    k_vdir: PRNGKeyArray,
    G,
    speed_table,
    *,
    flip_dirs: bool = False,
):
    """Sample one cluster realization from explicit unit uniforms in ``(0, 1)``."""
    n_stars = u_cat.shape[0]
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    order = jnp.argsort(model.m_j)
    cdf_sorted = jnp.cumsum(pi[order])
    c = order[
        jnp.clip(
            jnp.searchsorted(cdf_sorted, u_cat, side="right"),
            0,
            model.m_j.shape[0] - 1,
        )
    ]
    m_i = model.m_j[c]
    M_total = jnp.sum(m_i)

    if model.engine == "A":
        radii = _engine_a_radii(model, u_rad, c)
    else:
        radii = jax.vmap(
            lambda uu, cc: jnp.interp(uu, model._cdf_j[cc], model._r_grid)
        )(u_rad, c)

    p_dirs = _isotropic_dirs(k_pdir, n_stars)
    if flip_dirs:
        p_dirs = -p_dirs
    pos = radii[:, None] * p_dirs

    if model.engine == "B":
        state = model.engine_b
        psi_i = jnp.interp(radii, model._r_grid, state.Psi_grid)

        @jax.checkpoint
        def sample_one(args):
            u_s, psi, comp = args
            return _sample_speed_from_f_table_uniform(
                u_s,
                psi,
                state.E_grid,
                state.F_j_grid[comp],
            )

        s = jax.lax.map(sample_one, (u_speed, psi_i, c), batch_size=32)
        speeds = jnp.sqrt(G * M_total / (4.0 * jnp.pi * state.mu)) * s
        vel = assign_om_directions(k_vdir, pos, speeds, state.r_a_j[c])
        return pos, vel, m_i, zams_radius(m_i), c

    s = jnp.sqrt(G * M_total / (9.0 * model.r_c * model.mu_tot))
    s_i = s * model.w_j[c]
    W_i = _engine_a_potential(model, radii, c)
    table = _build_engine_a_speed_table(model) if speed_table is None else speed_table
    if model.is_aniso:
        p_i = (radii / model.r_c) / model.ra_hat_j[c]
        u_sp = jax.vmap(table.inverse)(W_i, p_i, u_speed)
        cos_t = jax.vmap(
            lambda ua, uu, pp: _sample_costheta_given_u_uniform(ua, uu, pp, _N_C)
        )(u_ang, u_sp, p_i)
        v_r = s_i * u_sp * cos_t
        v_t = s_i * u_sp * jnp.sqrt((1.0 - cos_t) * (1.0 + cos_t))
        # r_hat is the position direction itself (defined at r = 0 too); t_hat is
        # a Gaussian vector's part normal to it, nonzero with probability one.
        r_hat = p_dirs
        rand = jax.random.normal(k_vdir, (n_stars, 3))
        rand = rand - jnp.sum(rand * r_hat, axis=1, keepdims=True) * r_hat
        t_hat = rand / jnp.linalg.norm(rand, axis=1, keepdims=True)
        vel = v_r[:, None] * r_hat + v_t[:, None] * t_hat
    else:
        u_sp = jax.vmap(table.inverse)(W_i, u_speed)
        v_dirs = _isotropic_dirs(k_vdir, n_stars)
        if flip_dirs:
            v_dirs = -v_dirs
        vel = (s_i * u_sp)[:, None] * v_dirs

    return pos, vel, m_i, zams_radius(m_i), c


def _phase_space_from_uniforms(model, comp, u6, G, speed_table):
    """Map per-star component labels ``(N,)`` and unit uniforms ``(N, 6)`` to
    ``(pos, v_unit)``; ``v_unit`` is velocity divided by ``sqrt(M_total)``.

    Uniform layout per star: radial quantile, speed quantile, angular quantile
    (velocity polar cosine about r_hat, or the anisotropic angle conditional),
    tangential azimuth, position polar cosine, position azimuth. Directions are
    built from uniforms, so a realization is a deterministic function of its
    uniforms (the form randomized QMC needs).
    """
    u_rad, u_speed, u_ang = u6[:, 0], u6[:, 1], u6[:, 2]
    u_phi_v, u_cos_r, u_phi_r = u6[:, 3], u6[:, 4], u6[:, 5]

    cos_tr = 2.0 * u_cos_r - 1.0
    sin_tr = jnp.sqrt((1.0 - cos_tr) * (1.0 + cos_tr))
    phi_r = 2.0 * jnp.pi * u_phi_r
    cos_pr = jnp.cos(phi_r)
    sin_pr = jnp.sin(phi_r)
    r_hat = jnp.stack((sin_tr * cos_pr, sin_tr * sin_pr, cos_tr), axis=-1)
    e_theta = jnp.stack((cos_tr * cos_pr, cos_tr * sin_pr, -sin_tr), axis=-1)
    e_phi = jnp.stack((-sin_pr, cos_pr, jnp.zeros_like(phi_r)), axis=-1)
    phi_v = 2.0 * jnp.pi * u_phi_v
    t_hat = jnp.cos(phi_v)[:, None] * e_theta + jnp.sin(phi_v)[:, None] * e_phi

    if model.engine == "B":
        state = model.engine_b
        r = jax.vmap(lambda uu, cc: jnp.interp(uu, model._cdf_j[cc], model._r_grid))(
            u_rad, comp
        )
        psi = jnp.interp(r, model._r_grid, state.Psi_grid)

        @jax.checkpoint
        def sample_b_speed(args):
            u_s, psi_i, cc = args
            return _sample_speed_from_f_table_uniform(
                u_s,
                psi_i,
                state.E_grid,
                state.F_j_grid[cc],
            )

        s = jax.lax.map(sample_b_speed, (u_speed, psi, comp), batch_size=32)
        s_unit = jnp.sqrt(G / (4.0 * jnp.pi * state.mu)) * s
        ra = state.r_a_j[comp]
        finite = jnp.isfinite(ra)
        ra_safe = jnp.where(finite, ra, 1.0)
        h = jnp.where(finite, jnp.sqrt(1.0 + (r / ra_safe) ** 2), 1.0)
        mu_v = 2.0 * u_ang - 1.0
        sin_v = jnp.sqrt((1.0 - mu_v) * (1.0 + mu_v))
        dirs = mu_v[:, None] * r_hat + (sin_v / h)[:, None] * t_hat
        return r[:, None] * r_hat, s_unit[:, None] * dirs

    r = _engine_a_radii(model, u_rad, comp)
    W = _engine_a_potential(model, r, comp)
    s_unit = jnp.sqrt(G / (9.0 * model.r_c * model.mu_tot)) * model.w_j[comp]
    table = _build_engine_a_speed_table(model) if speed_table is None else speed_table
    if model.is_aniso:
        p = (r / model.r_c) / model.ra_hat_j[comp]
        u_sp = jax.vmap(table.inverse)(W, p, u_speed)
        cos_t = jax.vmap(
            lambda ua, uu, pp: _sample_costheta_given_u_uniform(ua, uu, pp, _N_C)
        )(u_ang, u_sp, p)
        u_r = u_sp * cos_t
        u_t = u_sp * jnp.sqrt((1.0 - cos_t) * (1.0 + cos_t))
        v_unit = s_unit[:, None] * (u_r[:, None] * r_hat + u_t[:, None] * t_hat)
        return r[:, None] * r_hat, v_unit
    u_sp = jax.vmap(table.inverse)(W, u_speed)
    mu_v = 2.0 * u_ang - 1.0
    sin_v = jnp.sqrt((1.0 - mu_v) * (1.0 + mu_v))
    dirs = mu_v[:, None] * r_hat + sin_v[:, None] * t_hat
    return r[:, None] * r_hat, (s_unit * u_sp)[:, None] * dirs


def _sample_probe_stars(model, u_probes, G, speed_table):
    """Map 6-D unit uniforms (M, 6) to per-component probe ``(pos, v_unit)``,
    shapes ``(M, n_comp, 3)``: every probe drawn from every component with the
    same uniforms (common random numbers across the replacement candidates).
    """
    n_probes = u_probes.shape[0]
    n_comp = model.m_j.shape[0]
    pos, v_unit = jax.vmap(
        lambda k: _phase_space_from_uniforms(
            model, jnp.full((n_probes,), k), u_probes, G, speed_table
        )
    )(jnp.arange(n_comp))
    return jnp.swapaxes(pos, 0, 1), jnp.swapaxes(v_unit, 0, 1)


def _labels_from_uniforms(model, u_cat):
    """Inverse categorical CDF over components ordered by mass."""
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    order = jnp.argsort(model.m_j)
    cdf_sorted = jnp.cumsum(pi[order])
    return order[
        jnp.clip(
            jnp.searchsorted(cdf_sorted, u_cat, side="right"),
            0,
            model.m_j.shape[0] - 1,
        )
    ]


def _cluster_from_uniforms(model, u_cat, u6, G, speed_table):
    """One cluster realization as a deterministic function of its uniforms.

    ``u_cat`` ``(N,)`` assigns components; ``u6`` ``(N, 6)`` follows the layout of
    :func:`_phase_space_from_uniforms`. Velocities scale with the realized mass.
    """
    c = _labels_from_uniforms(model, u_cat)
    m_i = model.m_j[c]
    pos, v_unit = _phase_space_from_uniforms(model, c, u6, G, speed_table)
    vel = jnp.sqrt(jnp.sum(m_i)) * v_unit
    return pos, vel, m_i, zams_radius(m_i), c


def _stop_inexact(tree):
    return jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if eqx.is_inexact_array(x) else x,
        tree,
    )


def _coupled_discrete_gradient_term(
    model,
    observable,
    probe_key: PRNGKeyArray,
    G,
    speed_table,
    pos,
    vel,
    masses,
    radii,
    labels,
    pi,
    *,
    n_probes: int,
):
    """Centered single-star replacement sensitivity ``N (E[F | c_I=j] - E[F])``."""
    k_sobol, k_offset = jax.random.split(probe_key)
    u_probes = scrambled_sobol_6d(k_sobol, n_probes)
    offset = jax.random.randint(k_offset, (), 0, masses.shape[0])
    return _coupled_discrete_term_from_uniforms(
        model, observable, u_probes, offset, G, speed_table,
        pos, vel, masses, radii, labels, pi,
    )


def _coupled_discrete_term_from_uniforms(
    model, observable, u_probes, offset, G, speed_table,
    pos, vel, masses, radii, labels, pi,
):
    """Replacement term from explicit probe uniforms ``(P, 6)`` and slot offset.

    Probe ``k`` replaces star ``(offset + floor(k N / P)) mod N`` (systematic slots)
    by a fresh star of each component drawn with the probe's uniforms; the result
    ``N (F_j - sum_l pi_l F_l)`` averaged over probes is unbiased for the centered
    single-star replacement sensitivity. ``observable`` may return a scalar or a
    vector; the term has shape ``(n_comp,) + observable_shape``. Stop-gradiented.
    """
    n_comp = model.m_j.shape[0]
    n_stars = masses.shape[0]
    n_probes = u_probes.shape[0]
    (
        model_sg,
        G_sg,
        speed_table_sg,
        pos_sg,
        vel_sg,
        masses_sg,
        radii_sg,
        pi_sg,
    ) = _stop_inexact((model, G, speed_table, pos, vel, masses, radii, pi))
    out_shape = jax.eval_shape(
        lambda: jnp.asarray(
            observable(
                ICResult(
                    positions=pos_sg,
                    velocities=vel_sg,
                    masses=masses_sg,
                    stellar_radii=radii_sg,
                    component_id=labels,
                )
            )
        )
    )
    if n_comp == 1:
        return jnp.zeros((1,) + out_shape.shape, dtype=masses.dtype)

    slots = (offset + (jnp.arange(n_probes) * n_stars) // n_probes) % n_stars
    pos_probe, v_unit_probe = _sample_probe_stars(
        model_sg, u_probes, G_sg, speed_table_sg
    )
    zams_radii_j = zams_radius(model_sg.m_j)
    M_total = jnp.sum(masses_sg)

    def probe_step(_, idx_and_probe):
        idx, pos_k, v_unit_k = idx_and_probe
        base_mass = masses_sg[idx]
        f_list = []
        for j in range(n_comp):
            M_new = M_total - base_mass + model_sg.m_j[j]
            scale = jnp.sqrt(M_new / M_total)
            val_j = jnp.asarray(
                observable(
                    ICResult(
                        positions=pos_sg.at[idx].set(pos_k[j]),
                        velocities=(vel_sg * scale)
                        .at[idx]
                        .set(jnp.sqrt(M_new) * v_unit_k[j]),
                        masses=masses_sg.at[idx].set(model_sg.m_j[j]),
                        stellar_radii=radii_sg.at[idx].set(zams_radii_j[j]),
                        component_id=labels.at[idx].set(j),
                    )
                )
            )
            f_list.append(val_j)
        f_k = jnp.stack(f_list)
        f_mean = jnp.tensordot(pi_sg, f_k, axes=1)
        return None, n_stars * (f_k - f_mean)

    _, deltas = jax.lax.scan(probe_step, None, (slots, pos_probe, v_unit_probe))
    return jax.lax.stop_gradient(jnp.mean(deltas, axis=0))


def _expectation_with_score(values, log_probabilities):
    """Sample mean with a first-order categorical score and leave-one-out baseline.

    Each row must be an independent realization. The stopped baseline excludes
    that row, so its product with the row's probability score has zero expectation.
    The zero-valued correction preserves the ordinary Monte Carlo estimate.
    Its AD rule is intended for first derivatives only.
    """
    baseline = (jnp.sum(values) - values) / (values.shape[0] - 1)
    advantage = jax.lax.stop_gradient(values - baseline)
    score = log_probabilities - jax.lax.stop_gradient(log_probabilities)
    return jnp.mean(values + advantage * score)


@eqx.filter_jit
def _estimate_expectation(
    model,
    observable,
    key,
    n_stars,
    G,
    n_realizations,
    *,
    method="coupled",
    n_probes=64,
    antithetic=False,
):
    """Apply the scalar observable to independent (default) or antithetically paired draws."""
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    log_pi = jnp.log(model.N_frac_j) - jnp.log(jnp.sum(model.N_frac_j))
    speed_table = _build_engine_a_speed_table(model)
    use_antithetic = antithetic

    def eval_from_arrays(pos, vel, masses, radii, labels, probe_key):
        value = jnp.asarray(
            observable(
                ICResult(
                    positions=pos,
                    velocities=vel,
                    masses=masses,
                    stellar_radii=radii,
                    component_id=labels,
                )
            )
        )
        if value.ndim != 0:
            raise ValueError("observable must return a scalar")
        discrete_grad = _coupled_discrete_gradient_term(
            model,
            observable,
            probe_key,
            G,
            speed_table,
            pos,
            vel,
            masses,
            radii,
            labels,
            pi,
            n_probes=n_probes,
        )
        return value, discrete_grad

    def draw(draw_key):
        pos, vel, masses, radii, labels = _sample_cluster_arrays(
            model, draw_key, n_stars, G, _speed_table=speed_table
        )
        if method == "score":
            value = jnp.asarray(
                observable(
                    ICResult(
                        positions=pos,
                        velocities=vel,
                        masses=masses,
                        stellar_radii=radii,
                        component_id=labels,
                    )
                )
            )
            if value.ndim != 0:
                raise ValueError("observable must return a scalar")
            return value, jnp.sum(log_pi[labels])
        return eval_from_arrays(
            pos, vel, masses, radii, labels, jax.random.fold_in(draw_key, _PROBE_TAG)
        )

    if method == "score":
        values, log_probabilities = jax.vmap(draw)(
            jax.random.split(key, n_realizations)
        )
        return _expectation_with_score(values, log_probabilities)

    if not use_antithetic or n_realizations == 1:
        values, discrete_grads = jax.vmap(draw)(jax.random.split(key, n_realizations))
        mean_val = jnp.mean(values)
        mean_discrete_grad = jax.lax.stop_gradient(jnp.mean(discrete_grads, axis=0))
    else:
        n_pairs = n_realizations // 2
        has_odd = n_realizations % 2 == 1
        all_keys = jax.random.split(key, n_pairs + (1 if has_odd else 0))
        pair_keys = all_keys[:n_pairs]

        def draw_pair(pair_key):
            k_cat, k_rad, k_sp, k_ang, k_pdir, k_vdir_a, k_vdir_b = jax.random.split(
                pair_key, 7
            )
            u_cat = jax.random.uniform(k_cat, (n_stars,))
            u_rad = jax.random.uniform(k_rad, (n_stars,))
            u_speed = jax.random.uniform(k_sp, (n_stars,))
            u_ang = jax.random.uniform(k_ang, (n_stars,))
            arr_a = _sample_cluster_arrays_from_uniforms(
                model,
                u_cat,
                u_rad,
                u_speed,
                u_ang,
                k_pdir,
                k_vdir_a,
                G,
                speed_table,
                flip_dirs=False,
            )
            arr_b = _sample_cluster_arrays_from_uniforms(
                model,
                1.0 - u_cat,
                1.0 - u_rad,
                1.0 - u_speed,
                1.0 - u_ang,
                k_pdir,
                k_vdir_b,
                G,
                speed_table,
                flip_dirs=True,
            )
            val_a, d_a = eval_from_arrays(
                *arr_a, jax.random.fold_in(pair_key, _PROBE_TAG)
            )
            val_b, d_b = eval_from_arrays(
                *arr_b, jax.random.fold_in(pair_key, _PROBE_TAG + 1)
            )
            return val_a + val_b, d_a + d_b

        pair_vals, pair_ds = jax.vmap(draw_pair)(pair_keys)
        if has_odd:
            odd_val, odd_d = draw(all_keys[-1])
            mean_val = (jnp.sum(pair_vals) + odd_val) / n_realizations
            mean_discrete_grad = jax.lax.stop_gradient(
                (jnp.sum(pair_ds, axis=0) + odd_d) / n_realizations
            )
        else:
            mean_val = jnp.sum(pair_vals) / n_realizations
            mean_discrete_grad = jax.lax.stop_gradient(
                jnp.sum(pair_ds, axis=0) / n_realizations
            )

    return mean_val + jnp.sum((pi - jax.lax.stop_gradient(pi)) * mean_discrete_grad)


_RADIAL_MOMENT_NODES, _RADIAL_MOMENT_WEIGHTS = gauss_legendre_nodes(4)


def _engine_b_component_speed_moments(model):
    """Return dimensionless conditional ``E[s^2 | j]`` per component (Engine B)."""
    state = model.engine_b
    r = model._r_grid
    quadrature_radii = (
        (r[1:] + r[:-1])[:, None] / 2
        + (r[1:] - r[:-1])[:, None] / 2 * _RADIAL_MOMENT_NODES
    ).ravel()
    radii = jnp.concatenate((quadrature_radii, r[:1], r[-1:]))
    potential = jnp.interp(radii, r, state.Psi_grid)
    components = []
    for j in range(model.m_j.size):

        @jax.checkpoint
        def local(psi):
            return _df_speed_second_moment(psi, state.E_grid, state.F_j_grid[j])

        second = jax.lax.map(local, potential, batch_size=32)
        finite = jnp.isfinite(state.r_a_j[j])
        radius = jnp.where(finite, state.r_a_j[j], 1.0)
        angular = 1 / 3 + 2 / 3 * jnp.where(
            finite, 1 / (1 + (radii / radius) ** 2), 1.0
        )
        moment = second * angular
        interval_mean = moment[:-2].reshape((-1, 4)) @ _RADIAL_MOMENT_WEIGHTS / 2
        cdf = model._cdf_j[j]
        components.append(
            jnp.sum(jnp.diff(cdf) * interval_mean)
            + cdf[0] * moment[-2]
            + (1 - cdf[-1]) * moment[-1]
        )
    return jnp.stack(components)


def _engine_b_population_speed_moment(model, n_stars, G):
    """Integrate conditional DF moments over the sampler's radial distribution."""
    components = _engine_b_component_speed_moments(model)
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    total_mass_given_component = model.m_j + (n_stars - 1) * (pi @ model.m_j)
    return (
        G
        * jnp.sum(pi * components * total_mass_given_component)
        / (4 * jnp.pi * model.engine_b.mu)
    )


def _estimate_population_moments(
    model, key, n_stars, G, n_realizations, draws_per_component
):
    """Analytic mass/radius moments and conditionally averaged speed moment."""
    n_components = model.m_j.shape[0]
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    mean_mass = pi @ model.m_j
    component_radius_squared = (
        model.r_c**2 * model.solution.kappa_j / model.solution.nu_j
        if model.engine == "A"
        else inverse_cdf_second_moments(model._r_grid, model._cdf_j)
    )
    mean_radius_squared = pi @ component_radius_squared
    if model.engine == "B":
        return {
            "mean_mass": mean_mass,
            "mean_radius_squared": mean_radius_squared,
            "mean_speed_squared": _engine_b_population_speed_moment(model, n_stars, G),
        }
    speed_table = _build_engine_a_speed_table(model)
    labels = jnp.repeat(jnp.arange(n_components), draws_per_component)
    integration_mass = draws_per_component * jnp.sum(model.m_j)
    correction = (model.m_j + (n_stars - 1) * mean_mass) / integration_mass

    def draw(draw_key):
        _, velocities, _, _, _ = _sample_cluster_arrays_given_components(
            model, draw_key, labels, G, _speed_table=speed_table
        )
        component_speed_squared = jnp.mean(
            jnp.sum(velocities**2, axis=1).reshape(n_components, draws_per_component),
            axis=1,
        )
        return pi @ (component_speed_squared * correction)

    speed_squared = jax.lax.map(draw, jax.random.split(key, n_realizations))
    return {
        "mean_mass": mean_mass,
        "mean_radius_squared": mean_radius_squared,
        "mean_speed_squared": jnp.mean(speed_squared),
    }


def _estimate_mass_squared_and_kinetic(
    model, key, n_stars, G, n_realizations, draws_per_component
):
    """Conditionally average two finite-population mass/kinetic observables.

    Engine A draws equal component occupancies (not a physical catalogue) and
    applies exact label weights retaining the correlation between a star's mass
    and the catalogue mass setting velocity normalization. Engine B integrates
    the clipped Eddington speed moments deterministically.
    """
    pi = model.N_frac_j / jnp.sum(model.N_frac_j)
    mean_mass = pi @ model.m_j
    mass_squared = (
        n_stars * (pi @ model.m_j**2) + n_stars * (n_stars - 1) * mean_mass**2
    )
    if model.engine == "B":
        components = _engine_b_component_speed_moments(model)
        total_mass_given_component = model.m_j + (n_stars - 1) * mean_mass
        kinetic = (
            G
            * jnp.sum(pi * model.m_j * components * total_mass_given_component)
            / (4 * jnp.pi * model.engine_b.mu)
        )
        return {
            "total_mass_squared": mass_squared,
            "twice_kinetic_energy_per_star": kinetic,
        }
    speed_table = _build_engine_a_speed_table(model)
    labels = jnp.repeat(jnp.arange(model.m_j.size), draws_per_component)
    integration_mass = draws_per_component * jnp.sum(model.m_j)
    correction = (model.m_j + (n_stars - 1) * mean_mass) / integration_mass

    def draw(draw_key):
        _, velocities, _, _, _ = _sample_cluster_arrays_given_components(
            model, draw_key, labels, G, _speed_table=speed_table
        )
        speed = jnp.mean(
            jnp.sum(velocities**2, axis=1).reshape(model.m_j.size, -1), axis=1
        )
        return jnp.sum(pi * model.m_j * speed * correction)

    kinetic = jnp.mean(jax.lax.map(draw, jax.random.split(key, n_realizations)))
    return {
        "total_mass_squared": mass_squared,
        "twice_kinetic_energy_per_star": kinetic,
    }


__all__ = ["_sample_cluster_arrays"]
