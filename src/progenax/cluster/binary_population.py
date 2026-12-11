"""Binary systems and single stars in one equilibrium: the radial binary fraction.

A binary much tighter than the cluster moves through the cluster potential as one
point mass m1 + m2. Two physical origins of a radially varying binary fraction
f_b(r) are modelled, both as exact equilibria in one self-consistent potential.

Dynamical segregation (``from_mass_segregation``, Engine A). In a lowered-isothermal
multimass model (Gieles & Zocchi 2015) the velocity scale of a component of mean
mass m_j goes as s_j ~ m_j^(-delta), so heavier components are more centrally
concentrated. Each binary system enters as one heavy body, so binaries concentrate
relative to single stars of the same primary mass with no parameter beyond those
of the multimass model. Primary masses are binned into n_comp log-spaced bins;
each bin gives a single-star component (probability 1 - f(m1) of no companion)
and a binary-system component, with exact number and mass budgets integrated over
the primary IMF, the companion probability f(m1) and the mean mass ratio <q>(m1)
of the companion model (``_bin_binary_population``).

Primordial concentration (``from_density_profiles``, Engine B). Singles and
binaries are two populations with prescribed density profiles sharing one
potential, each with its own Eddington distribution function. The concentration
ratio is a free choice of the profiles (a young cluster can be born with
concentrated binaries before any relaxation); profile pairs with a negative
distribution function raise.

Sampling. Each system's position and velocity come from its component. Its primary
mass is drawn from the IMF weighted by f (binaries) or 1 - f (singles) within its
bin (the whole mass range for Engine B), by the certified inverse of the exact
in-bin CDF; a binary's (q, P, e) come from the companion model's joint law given
that primary, so correlations such as Moe & Di Stefano's P-q relation are kept.
The mean of m1 (1 + q) over these draws equals the component's mass m_j exactly,
so total mass and virial balance hold on average. In Engine A an individual
system's mass differs from its component's dynamical mass m_j by at most the bin
width, the discretization error of the binned model, which falls as n_comp
grows; Engine B dynamics does not depend on the individual masses. Binaries are
then resolved into their two stars about the system's centre of mass
(``resolve_binary_components``).

References:
    Gieles & Zocchi (2015), MNRAS 454, 576 - LIMEPY multimass family
    Moe & Di Stefano (2017), ApJS 230, 15 - joint (P, q, e) companion law
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxstro.numerics.rootfinding import certified_ppf
from jaxstro.units import STELLAR
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from progenax.binaries.assembly import resolve_binary_components
from progenax.builders import _SECONDS_PER_DAY, ICResult
from progenax.cluster.multicomponent import MultiComponentCluster
from progenax.profiles.limepy_multimass import _bin_binary_population
from progenax.stellar import zams_radius

_GL_X, _GL_W = (jnp.asarray(a) for a in np.polynomial.legendre.leggauss(16))


class _InBinMasses(eqx.Module):
    """Primary-mass law within one bin, weighted by f (binaries) or 1 - f (singles).

    Works in x = ln m1 on panels whose edges are the bin's uniform ln-m steps plus
    every IMF break and companion-law kink inside the bin, so the integrand
    w(m) xi(m) m is smooth on each panel. The cumulative at the panel edges is
    stored; inside a panel the CDF adds a 16-node Gauss-Legendre integral from the
    panel's lower edge, the rule that integrates the whole panel to rounding.
    """

    primary_imf: Any
    companions: Any

    def density(self, x, is_binary):
        """w(m) xi(m) m at x = ln m (unnormalized density in ln m)."""
        m = jnp.exp(x)
        f = self.companions.companion_probability(m.ravel()).reshape(m.shape)
        w = jnp.where(is_binary, f, 1.0 - f)
        return w * jnp.exp(self.primary_imf.logpdf(m)) * m

    def integral(self, a, b, is_binary):
        """int_a^b density dx, 16-node Gauss-Legendre."""
        x = a + 0.5 * (b - a) * (_GL_X + 1.0)
        return 0.5 * (b - a) * jnp.sum(_GL_W * self.density(x, is_binary))


def _panel_edges(ln_lo, ln_hi, breaks, n_sub=16):
    """Panel edges in ln m: n_sub uniform steps plus the breaks clipped to the bin."""
    uniform = ln_lo + (ln_hi - ln_lo) * np.arange(n_sub + 1) / n_sub
    clipped = np.clip(np.log(np.asarray(breaks, float)), ln_lo, ln_hi)
    return np.sort(np.concatenate([uniform, clipped]))


def _ppf_cdf(x, args):
    law, a, c0, is_binary, norm = args
    return (c0 + law.integral(a, x, is_binary)) / norm


def _ppf_pdf(x, args):
    law, a, c0, is_binary, norm = args
    return law.density(x, is_binary) / norm


def _mass_laws(primary_imf, companions, bin_edges, is_binary_j):
    """Panel edges and stored cumulatives of each component's in-bin mass law."""
    from progenax.imf.binary.stellar_companions import COMPANION_LAW_MASS_BREAKS

    breaks = (
        tuple(float(b) for b in getattr(primary_imf, "mass_breaks", ()))
        + tuple(float(b) for b in getattr(primary_imf, "breakpoints", ()))
        + tuple(float(b) for b in COMPANION_LAW_MASS_BREAKS)
    )
    law = _InBinMasses(primary_imf, companions)
    ln_edges = np.log(bin_edges)
    n_bins = len(bin_edges) - 1
    panels = jnp.asarray(
        np.stack(
            [_panel_edges(ln_edges[k], ln_edges[k + 1], breaks) for k in range(n_bins)]
            * 2
        )
    )

    def cumulative(e, is_binary):
        pieces = jax.vmap(lambda a, b: law.integral(a, b, is_binary))(e[:-1], e[1:])
        return jnp.concatenate([jnp.zeros(1, e.dtype), jnp.cumsum(pieces)])

    return panels, jax.vmap(cumulative)(panels, jnp.asarray(is_binary_j))


class BinaryPopulationCluster(eqx.Module):
    """Single stars and binary systems in one shared-potential equilibrium.

    Two constructors, for the two physical origins of a radial binary fraction:

    * :meth:`from_mass_segregation` (dynamical segregation, Engine A): each binary
      moves as one body of mass m1 + m2 in a multimass lowered-isothermal model;
      binaries concentrate through the model's mass segregation, with no extra
      parameter. ``model`` has 2 n_comp components: singles in 0..n_comp-1,
      binary systems in n_comp..2 n_comp-1, both ordered by primary-mass bin.
    * :meth:`from_density_profiles` (primordial concentration, Engine B): singles
      and binaries are two populations with prescribed density profiles in one
      self-consistent potential, each with its own Eddington distribution
      function; the concentration ratio is set by the profiles. ``model`` has
      two components, singles (0) and binaries (1).

    The radial binary fraction is :meth:`binary_fraction_profile`; see the module
    docstring for sampling.
    """

    model: MultiComponentCluster
    primary_imf: Any
    companions: Any
    is_binary_j: Bool[Array, "n_comp2"]
    panel_edges_j: Float[Array, "n_comp2 n_edges"]
    panel_cumulative_j: Float[Array, "n_comp2 n_edges"]
    n_comp: int = eqx.field(static=True)

    @classmethod
    def from_mass_segregation(
        cls,
        primary_imf,
        companions,
        n_comp,
        W0,
        g,
        delta,
        m_range=None,
        r_c=1.0,
        r_a=None,
        eta=0.0,
        n_iter: int = 200,
        *,
        rtol: float = 1e-10,
        adjoint=None,
        fit_tol: float = 1e-10,
    ):
        """Binaries as single heavy bodies in a multimass model (dynamical segregation).

        Args:
            primary_imf: IMF of primary stars [Msun], with ``logpdf``.
            companions: companion model with ``companion_probability(m1)``,
                ``mean_mass_ratio(m1)`` and ``sample_given_binary`` (e.g.
                ``MoeCompanions``, ``IndependentCompanions``).
            n_comp: number of primary-mass bins (2 n_comp model components).
            W0, g, delta, r_c, r_a, eta, n_iter, rtol, adjoint, fit_tol: as in
                ``MultiComponentCluster.from_imf``.
            m_range: primary-mass range [Msun]; default the IMF's own range.
        """
        if m_range is None:
            m_range = (float(primary_imf.m_min), float(primary_imf.m_max))
        m_j, M_j, is_binary_j, edges = _bin_binary_population(
            primary_imf, companions, n_comp, m_range
        )
        model = MultiComponentCluster._from_mass_budgets(
            m_j,
            M_j,
            W0,
            g,
            delta,
            r_c=r_c,
            r_a=r_a,
            eta=eta,
            n_iter=n_iter,
            rtol=rtol,
            adjoint=adjoint,
            fit_tol=fit_tol,
        )
        panels, cum = _mass_laws(primary_imf, companions, edges, is_binary_j)
        return cls(
            model,
            primary_imf,
            companions,
            jnp.asarray(is_binary_j),
            panels,
            cum,
            n_comp,
        )

    @classmethod
    def from_density_profiles(
        cls,
        primary_imf,
        companions,
        single_profile,
        binary_profile,
        r_a_j=None,
        r_t=None,
        f_enc: float = 0.995,
        m_range=None,
    ):
        """Singles and binaries with their own density profiles (primordial concentration).

        The two populations share one self-consistent potential; each gets its
        Eddington distribution function there (Osipkov-Merritt with ``r_a_j``,
        one radius per population). Mass fractions are the populations' exact
        mass budgets over the primary IMF: singles int (1 - f) m1 xi dm1, binary
        systems int f m1 (1 + <q>) xi dm1. A pair of profiles whose distribution
        function would be negative raises, naming the population.

        Args:
            primary_imf, companions: as in :meth:`from_mass_segregation`.
            single_profile, binary_profile: PlummerProfile, EFFProfile or
                KingProfile shapes of the two populations' mass densities.
            r_a_j, r_t, f_enc: as in ``MultiComponentCluster.from_density_profiles``.
            m_range: primary-mass range [Msun]; default the IMF's own range.
        """
        if m_range is None:
            m_range = (float(primary_imf.m_min), float(primary_imf.m_max))
        m_j, M_j, is_binary_j, edges = _bin_binary_population(
            primary_imf, companions, 1, m_range
        )
        model = MultiComponentCluster.from_density_profiles(
            (single_profile, binary_profile),
            M_j / jnp.sum(M_j),
            m_j,
            r_a_j=r_a_j,
            r_t=r_t,
            f_enc=f_enc,
        )
        panels, cum = _mass_laws(primary_imf, companions, edges, is_binary_j)
        return cls(
            model, primary_imf, companions, jnp.asarray(is_binary_j), panels, cum, 1
        )

    def binary_fraction_profile(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Fraction of systems at radius r that are binaries, f_b(r).

        The binary components' number density over the total,
        f_b = sum_binary rho_j / m_j / sum_all rho_j / m_j, with rho_j each
        component's mass density in the shared potential and m_j its mean system
        mass. Its number-weighted mean over the cluster is the global binary
        fraction. r in the model's length unit, inside r_t.
        """
        mdl = self.model
        r = jnp.asarray(r, dtype=jnp.float64)
        if mdl.engine == "B":
            rho_j = mdl.engine_b.potential.component_density(r)
        else:
            rho_j = mdl.alpha_j * mdl.solution.density_components(r / mdl.r_c)
        n_j = rho_j / mdl.m_j
        return jnp.sum(jnp.where(self.is_binary_j, n_j, 0.0), axis=-1) / jnp.sum(
            n_j, axis=-1
        )

    def _draw_primaries(self, key, component):
        """Primary mass of each system from the f- or (1-f)-weighted IMF in its bin.

        u ~ U(0, 1) picks the panel whose stored cumulative brackets u N_j; the
        certified inverse of the in-panel CDF then gives ln m1 exactly to rounding,
        differentiable in the IMF and companion-law parameters.
        """
        law = _InBinMasses(self.primary_imf, self.companions)
        u = jax.random.uniform(key, component.shape)

        def one(u_i, c):
            edges = self.panel_edges_j[c]
            cum = self.panel_cumulative_j[c]
            norm = cum[-1]
            k = jnp.clip(
                jnp.searchsorted(cum, u_i * norm, side="right") - 1,
                0,
                edges.shape[0] - 2,
            )
            a, b = edges[k], edges[k + 1]
            args = (law, a, cum[k], self.is_binary_j[c], norm)
            return certified_ppf(_ppf_cdf, args, u_i, a, b, pdf=_ppf_pdf)

        # Batched: each star's in-panel inverse evaluates the companion law at its
        # quadrature nodes, so a full vmap holds ~1 MB of intermediates per star.
        return jnp.exp(jax.lax.map(lambda a: one(*a), (u, component), batch_size=1024))

    def sample_cluster(self, key: PRNGKeyArray, n_systems: int, *, units) -> ICResult:
        """Sample n_systems single and binary systems, binaries resolved into stars.

        Returns an eagerly compacted ``ICResult`` (real stars only) with
        ``component_id`` (the generating component of each star's system),
        ``primordial_system_id`` and ``is_primordial_secondary``. Masses are in
        the dynamical mass unit of ``units``; stellar radii in R_sun.
        """
        mass_scale_to_msun = units.mass_scale_cgs / STELLAR.mass_scale_cgs
        day_in_time_units = _SECONDS_PER_DAY / units.time_scale_cgs
        G_msun = units.G / mass_scale_to_msun
        k_sys, k_m1, k_comp = jax.random.split(key, 3)

        systems = self.model.sample_cluster(k_sys, n_systems, G_msun)
        component = systems.component_id
        is_binary = self.is_binary_j[component]
        m1 = self._draw_primaries(k_m1, component)
        comp = self.companions.sample_given_binary(
            k_comp, m1, G=G_msun, day_in_time_units=day_in_time_units
        )
        m2 = jnp.where(is_binary, comp.m2, 0.0)
        resolved = resolve_binary_components(
            systems.positions,
            systems.velocities,
            m1 / mass_scale_to_msun,
            m2 / mass_scale_to_msun,
            is_binary,
            comp.a,
            comp.e,
            comp.inc,
            comp.Omega,
            comp.omega,
            comp.M_anom,
            G=units.G,
        )
        mask = np.asarray(resolved.is_real)
        masses = resolved.masses[mask]
        return ICResult(
            positions=resolved.positions[mask],
            velocities=resolved.velocities[mask],
            masses=masses,
            stellar_radii=zams_radius(masses * mass_scale_to_msun),
            ids=jnp.arange(masses.shape[0]),
            primordial_system_id=resolved.primordial_system_id[mask],
            is_primordial_secondary=resolved.is_primordial_secondary[mask],
            component_id=jnp.repeat(component, 2)[mask],
        )


__all__ = ["BinaryPopulationCluster"]
