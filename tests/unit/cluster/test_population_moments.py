"""Explicit population-moment contract and the Engine B moment integrals."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from progenax.cluster.multicomponent import MultiComponentCluster


def test_population_moment_contract_rejects_unsupported_inputs():
    # Contract checks precede numerical work; no equilibrium solve is needed.
    from types import SimpleNamespace

    call = MultiComponentCluster.estimate_population_moments
    for field in ["n_stars", "n_realizations", "draws_per_component"]:
        for invalid in [0, -1, 1.5, True]:
            args = dict(n_stars=10, n_realizations=2, draws_per_component=10)
            args[field] = invalid
            with pytest.raises(ValueError, match=field):
                call(SimpleNamespace(engine="A", is_aniso=False), None, G=1.0, **args)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_engine_b_population_moments_against_polynomial_df(anisotropic):
    # Unit oracle: uniform radial probability on [0, 1] (rho_j = f_j/(4 pi r^2)),
    # constant potential Psi = 0.7, and power-law DFs f ~ E^alpha (alpha = -1/2 and
    # 1/2) whose conditional speed moment is exact, <w^2> = 3 Psi/(alpha + 5/2).
    # Stand-ins for the shared solution and the per-component DFs supply them.
    # This is an integration test fixture, not an equilibrium; the DF moments
    # themselves are tested against exact DFs in test_eddington_df.
    from types import SimpleNamespace

    import equinox as eqx

    from progenax.profiles import PlummerProfile

    class PowerLawDF(eqx.Module):
        alpha: jax.Array

        def speed_second_moment(self, Psi):
            return 3.0 * Psi / (self.alpha + 2.5)

    alphas = jnp.array([-0.5, 0.5])
    w2 = [0.7 * 3 / 2, 0.7 * 1.0]

    def evaluate(theta):
        probability, radius, gravity = theta
        fractions = jnp.array([0.4, 0.6])
        potential = SimpleNamespace(
            profiles=(PlummerProfile(r_h=1.0), PlummerProfile(r_h=1.0)),
            r_t=jnp.asarray(1.0),
            infinite=False,
            mass_fractions=fractions,
            potential=lambda r: jnp.full_like(r, 0.7),
            component_density=lambda r: fractions / (4 * jnp.pi * r[..., None] ** 2),
            component_r2=lambda: jnp.full(2, 1 / 3),
        )
        model = SimpleNamespace(
            engine="B",
            m_j=jnp.array([0.5, 1.5]),
            N_frac_j=jnp.array([probability, 1 - probability]),
            engine_b=SimpleNamespace(
                potential=potential,
                component_df=lambda j: PowerLawDF(alphas[j]),
                r_a_j=jnp.array([radius if anisotropic else jnp.inf, jnp.inf]),
                mu=1 / (4 * jnp.pi),
            ),
        )
        result = MultiComponentCluster.estimate_population_moments(
            model,
            jax.random.PRNGKey(0),
            1000,
            gravity,
            n_realizations=1,
            draws_per_component=1,
        )
        return jnp.array(
            [
                result["mean_mass"],
                result["mean_radius_squared"],
                result["mean_speed_squared"],
            ]
        )

    def reference(theta):
        probability, radius, gravity = theta
        pi = jnp.array([probability, 1 - probability])
        mass = jnp.array([0.5, 1.5])
        mean_mass = pi @ mass
        angular = (
            1 / 3 + 2 / 3 * radius * jnp.arctan(1 / radius) if anisotropic else 1.0
        )
        speed = jnp.array([w2[0] * angular, w2[1]])
        return jnp.array(
            [mean_mass, 1 / 3, gravity * jnp.sum(pi * speed * (mass + 999 * mean_mass))]
        )

    theta = jnp.array([0.3, 3.0, 1.0])
    np.testing.assert_allclose(
        jax.jit(evaluate)(theta), reference(theta), rtol=1e-12, atol=1e-12
    )
    for transform in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(
            transform(evaluate)(theta),
            transform(reference)(theta),
            rtol=1e-12,
            atol=1e-12,
        )
