"""Sampler-independent references for catalogue expectations (P3 qualification).

Every reference here uses only the model's component mass profiles
``c_j(r) = M_j(<r)/M_j`` (``component_cdf``) and number fractions ``pi_j``. None
draws a star or evaluates a distribution function, so it does not share the
random-variate maps (radius, speed, angle inverses) that the estimators under
test use. It shares the equilibrium solution itself.

Conventions (``_cluster_from_uniforms``): a catalogue of ``N`` stars has labels
drawn independently with probabilities ``pi_j``; star masses ``m_j``; positions
independent given labels; velocities ``v = sqrt(M_cat) v_unit``, with ``v_unit``
drawn from the model normalized to unit total mass in the caller's ``G``.

Kinetic energy without the speed sampler (Engine A; Engine B, whose truncated
components have rho_j(r_t) > 0, is in ``edge_subtracted_speed_squared``). For a
steady-state component in the
shared potential, the scalar virial theorem per component (surface term zero
since rho_j(r_t) = 0) gives 2 T_j = -W_j = int rho_j r dPhi/dr dV, for any
anisotropy. With unit total mass, dPhi/dr = G C(r)/r^2, C = sum_j f_j c_j the
total enclosed mass fraction, so

    <v_unit^2>_j = G int_0^{r_t} c_j'(r) C(r) / r dr.

Pair separations without sampling (shell theorem): for independent x ~ j and
y ~ l, E[1/|x - y|] = int int c_j'(r) c_l'(s) / max(r, s) dr ds.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

_X, _W = np.polynomial.legendre.leggauss(24)


def radial_rule(model, n_panels):
    """Composite Gauss-Legendre nodes and weights on [0, r_t] (24 nodes/panel).

    Panels are uniform in sqrt(r / r_t), which concentrates nodes toward the
    centre where the profiles curve most.
    """
    r_t = model.r_t
    edges = jnp.linspace(0.0, 1.0, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    s = 0.5 * (b - a) * jnp.asarray(_X)[None, :] + 0.5 * (a + b)
    ws = 0.5 * (b - a) * jnp.asarray(_W)[None, :]
    r = r_t * s.ravel() ** 2
    w = (2.0 * r_t * s * ws).ravel()  # dr = 2 r_t s ds
    return r, w


def _profiles(model, r):
    """c_j(r), c_j'(r) at nodes r, shapes (n, J)."""

    def cdf(x):
        return model.component_cdf(x)

    c, dc = jax.jvp(cdf, (r,), (jnp.ones_like(r),))
    return c, dc


def number_fractions(model):
    return model.N_frac_j / jnp.sum(model.N_frac_j)


def mass_fractions(model):
    pi = number_fractions(model)
    return pi * model.m_j / jnp.sum(pi * model.m_j)


def unit_speed_squared(model, G, n_panels=64):
    """<v_unit^2>_j from the per-component virial theorem, shape (J,)."""
    r, w = radial_rule(model, n_panels)
    c, dc = _profiles(model, r)
    C = c @ mass_fractions(model)
    return G * jnp.einsum("n,nj,n->j", w, dc, C / r)


def edge_subtracted_speed_squared(model, G, n_panels=64):
    """<v_unit^2>_j for Engine B, whose component DFs carry rho_Q - rho_Q(r_t), shape (J,).

    An Eddington (or Osipkov-Merritt) DF has a density that falls continuously to zero
    at the edge energy, so a component truncated with rho_j(r_t) > 0 is sampled with
    velocities from the DF of rho~_Q = A rho_j - A(r_t) rho_j(r_t), A = 1 + r^2/r_a^2,
    while its positions follow rho_j itself. The virial theorem of
    ``unit_speed_squared`` (no surface term) then does not hold. From mass profiles
    alone, the Osipkov-Merritt Jeans equation of rho~ gives

        sigma_r^2(r) = G int_r^{r_t} rho~_Q(s) C(s)/s^2 ds / rho~_Q(r),
        <v^2>(r) = sigma_r^2 (3 - 2 beta),  beta = r^2/(r^2 + r_a^2),

    and <v_unit^2>_j = int c_j'(r) <v^2>(r) dr. Isotropic components have r_a = inf.
    Requires every component edge at r_t (``check_edges``), so the inner integrand
    has no kink inside the rule.
    """
    pot = model.engine_b.potential
    r_t = model.r_t
    f = pot.mass_fractions
    inv_ra2 = jnp.where(
        jnp.isfinite(model.engine_b.r_a_j), 1.0 / model.engine_b.r_a_j**2, 0.0
    )

    def rho(x):  # per unit component mass, shape x.shape + (J,)
        return pot.component_density(x) / f

    def A(x):
        return 1.0 + x[..., None] ** 2 * inv_ra2

    rhoQ_e = A(r_t) * rho(r_t)

    def rho_tilde_Q(x):
        return A(x) * rho(x) - rhoQ_e

    r, w = radial_rule(model, n_panels)
    # Inner rule on [r, r_t]: n_panels // 16 panels uniform in sqrt((s - r)/(r_t - r)).
    k = max(n_panels // 16, 1)
    edges = jnp.linspace(0.0, 1.0, k + 1)
    ua, ub = edges[:-1, None], edges[1:, None]
    u = (0.5 * (ub - ua) * jnp.asarray(_X)[None] + 0.5 * (ua + ub)).ravel()
    wu = (0.5 * (ub - ua) * jnp.asarray(_W)[None]).ravel()
    span = (r_t - r)[:, None]
    s = r[:, None] + span * u[None] ** 2
    ws = 2.0 * span * u[None] * wu[None]
    C = pot.potential_and_mass(s)[1]
    P = jnp.einsum("ni,nij->nj", ws, rho_tilde_Q(s) * (C / s**2)[..., None])
    beta = r[:, None] ** 2 * inv_ra2 / (1.0 + r[:, None] ** 2 * inv_ra2)
    v2 = G * P / rho_tilde_Q(r) * (3.0 - 2.0 * beta)
    dc = 4.0 * jnp.pi * r[:, None] ** 2 * rho(r)
    return jnp.einsum("n,nj->j", w, dc * v2)


def check_edges(model):
    """Raise unless every Engine B component ends at r_t (concrete model)."""
    from progenax.profiles.shared_poisson import component_extent

    for p in model.engine_b.potential.profiles:
        e = component_extent(p)
        if e is not None and float(e) != float(model.r_t):
            raise NotImplementedError(f"component edge {float(e)} inside r_t")


def inverse_separation(model, n_panels=64):
    """E[1/|x_j - y_l|] for independent stars of components j, l, shape (J, J)."""
    r, w = radial_rule(model, n_panels)
    c, dc = _profiles(model, r)
    # K_l(r) = int_r^{r_t} c_l'(s)/s ds by the same rule restricted to s > r is not
    # a quadrature of a smooth integrand; use the identity
    #   int int c_j' c_l' / max(r,s) = int c_j'(r) [c_l(r)/r + K_l(r)] dr,
    #   int c_j'(r) K_l(r) dr = int c_l'(s) c_j(s)/s ds   (swap the order),
    # so E = int (c_j' c_l + c_l' c_j)/r dr, a single smooth integral.
    a = jnp.einsum("n,nj,nl->jl", w / r, dc, c)
    return a + a.T


def mean_radius_squared(model, n_panels=64):
    """<r^2>_j, shape (J,)."""
    r, w = radial_rule(model, n_panels)
    _, dc = _profiles(model, r)
    return jnp.einsum("n,nj->j", w * r**2, dc)


def reference_values(model, n_stars, G, n_panels=64):
    """Exact catalogue expectations for N = ``n_stars``; dict of scalars.

    mean_r2            E[(1/N) sum r_i^2]
    twice_kinetic      E[sum m_i |v_i|^2]
    potential_energy   E[-G sum_{i<k} m_i m_k / r_ik]
    mass_weighted_r2   E[sum m_i r_i^2 / sum m_i]   (two components only)
    """
    N = n_stars
    pi = number_fractions(model)
    m = model.m_j
    mbar = pi @ m
    r2 = mean_radius_squared(model, n_panels)
    v2 = (
        edge_subtracted_speed_squared(model, G, n_panels)
        if model.engine == "B"
        else unit_speed_squared(model, G, n_panels)
    )
    inv = inverse_separation(model, n_panels)
    out = {
        "mean_r2": pi @ r2,
        "twice_kinetic": N * jnp.sum(pi * m * v2 * (m + (N - 1) * mbar)),
        "potential_energy": -0.5 * G * N * (N - 1) * ((pi * m) @ inv @ (pi * m)),
    }
    if m.shape[0] == 2:
        # Exact over the binomial count k of component-1 stars.
        k = jnp.arange(N + 1, dtype=jnp.float64)
        logc = (
            jax.scipy.special.gammaln(N + 1.0)
            - jax.scipy.special.gammaln(k + 1.0)
            - jax.scipy.special.gammaln(N - k + 1.0)
        )
        pmf = jnp.exp(logc + (N - k) * jnp.log(pi[0]) + k * jnp.log(pi[1]))
        num = (N - k) * m[0] * r2[0] + k * m[1] * r2[1]
        den = (N - k) * m[0] + k * m[1]
        out["mass_weighted_r2"] = jnp.sum(pmf * num / den)
    return out
