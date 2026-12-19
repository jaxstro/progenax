"""
Unified multi-component cluster equilibrium model (Engines A and B).

ONE differentiable model for any spherical multi-population cluster as a TRUE
shared-potential equilibrium: mass segregation, GC multiple populations (1G/2G),
binaries-vs-singles, halo+core. Each component j is a lowered-isothermal DF
(Woolley/King/Wilson via g; Gieles & Zocchi 2015) riding the one self-consistent
potential, and is defined by DIRECT per-component scales:

    w_j      = s_j / s            velocity-scale ratio -- THE free per-component scale
    rescale_j = w_j^-2            potential-depth rescaling in the coupled Poisson solve
    ra_hat_j = r_{a,j} / r_c      anisotropy radius (None = isotropic)

The representative stellar mass m_j is DECOUPLED from the dynamics: it labels the
stars (and sets number fractions), but the structure depends only on (alpha_j, w_j,
ra_hat_j). Mass segregation is the equipartition convenience w_j = mu_j^(-delta)
(`from_mass_segregation`); equal-mass populations of different concentration set
w_j directly (`from_components`). The continuum model satisfies component and
global virial balance. Finite samples fluctuate around that balance; sampling
does not force their virial ratios to 0.5.

This module hosts BOTH engines: the Engine-A (DF-defined, lowered-isothermal)
machinery lives here, while Engine-B (density-defined Eddington/Osipkov-Merritt for
Plummer/EFF/King, entered via `from_density_profiles`) builds its state in
`cluster/eddington_engine.py`.

References:
    Gieles, M. & Zocchi, A. (2015), MNRAS, 454, 576 (Eqs. 24-29, Section 4.1).
"""

from typing import Optional

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from progenax.builders import ICResult
from progenax.cluster.eddington_engine import (
    _EngineBState,
    assemble_engine_b_fields,
    engine_b_component_virials,
)
from progenax.cluster.sampling import (
    _estimate_expectation,
    _estimate_mass_squared_and_kinetic,
    _estimate_population_moments,
    _sample_cluster_arrays,
)
from progenax.profiles.limepy import integer_order
from progenax.profiles.limepy_multimass import (
    MultiComponentSolution,
    _bin_imf,
    central_mean_mass,
    find_alpha_for_masses,
    solve_multicomponent_limepy,
)


def _validate_component_shapes(**components):
    """Require one nonempty vector shape for every component quantity.

    Shapes are static under JIT, so invalid inputs fail before any solve in
    eager, compiled and differentiated constructors.
    """
    shapes = {name: jnp.asarray(value).shape for name, value in components.items()}
    if (
        any(len(shape) != 1 or shape[0] == 0 for shape in shapes.values())
        or len(set(shapes.values())) != 1
    ):
        raise ValueError(
            "Engine A per-component inputs must share one shape: nonempty "
            "one-dimensional vectors; got "
            + ", ".join(f"{name}={shape}" for name, shape in shapes.items())
            + "."
        )


class _EngineAState(eqx.Module):
    """Engine A (lowered-isothermal) leaves, grouped (one field on the model).

    The DF-defined machinery's state: structural parameters (W0, g, r_c), the
    per-component scales (alpha_j, w_j, ra_hat_j), the velocity-scale integral
    mu_tot, the eigenvalue-solve residual, and the continuous coupled-Poisson
    solution. Engine B models carry `engine_a = None` -- A-only
    access there raises an informative AttributeError via the model's
    delegating properties (this REPLACED the NaN-sentinel tripwires, which
    poisoned results silently on accidental A-path use).
    """

    W0: Float[Array, ""]
    g: Float[Array, ""]
    r_c: Float[Array, ""]
    mu_tot: Float[Array, ""]
    alpha_j: Float[Array, "n_comp"]
    w_j: Float[Array, "n_comp"]
    ra_hat_j: Float[Array, "n_comp"]
    residual: Float[Array, ""]
    solution: MultiComponentSolution
    # g as a Python integer (0, 1, 2) where the constructor was given a concrete
    # integer value, else None (``progenax.profiles.limepy.integer_order``).
    order: int | None = eqx.field(static=True, default=None)


def _engine_a_property(name: str, doc: str) -> property:
    """A delegating property for an Engine-A-only quantity `name`.

    Reads through `self.engine_a`; on an Engine B model (engine_a is None) it
    raises an AttributeError NAMING the engine -- loud and immediate, never a
    silent NaN. Property access happens at Python/trace time (`engine` is a
    static field), so raising here is jit-safe: a traced Engine A build never
    takes the None branch.
    """

    def getter(self):
        if self.engine_a is None:
            raise AttributeError(
                f"{name} is an Engine A (lowered-isothermal) quantity; this "
                f"model was built by from_density_profiles (Engine B), which "
                f"has no {name}. Use the profile parameters / the Engine B "
                f"state on self.engine_b instead."
            )
        return getattr(self.engine_a, name)

    getter.__name__ = name
    getter.__doc__ = doc
    return property(getter)


class MultiComponentCluster(eqx.Module):
    """Multi-component cluster in shared-potential equilibrium (two engines).

    Engine A (DF-defined, lowered-isothermal/LIMEPY family): construct with
    `from_components` (direct per-component velocity-scale ratios w_j -- the
    general case), `from_mass_segregation` (the equipartition law
    w_j = mu_j^(-delta)), or `from_imf` (bin an IMF, eigenvalue-solve for
    alpha_j).

    Engine B (density-defined, Eddington inversion): construct with
    `from_density_profiles` (Plummer/EFF/King density components in ONE
    shared self-consistent potential, per-component DFs via Eddington
    inversion, optional per-component Osipkov-Merritt `r_a_j`).

    Either way, `sample_cluster` returns an
    :class:`~progenax.builders.ICResult` whose `component_id` labels each
    star's generating component.

    AD through ``sample_cluster`` follows continuous parameters with component
    labels fixed; it omits changes in categorical assignment probabilities.
    ``estimate_expectation(observable, key, n_stars, G, n_realizations=...)``
    adds that contribution for scalar population observables using a first-order
    score-plus-pathwise estimator. The observable must be differentiable within
    fixed assignments, and at least two independent realizations are required.
    Statistical precision is observable-dependent; full population-gradient
    qualification and higher derivatives remain open.

    Engine A constructors give first derivatives (forward or reverse mode) from the
    Poisson solve's error-controlled sensitivities with either ``adjoint``;
    ``diffrax.ForwardMode()`` also allows second derivatives (nested forward mode).
    Keep this choice static under JIT. ``from_imf`` differentiates
    its central-fraction constraint implicitly in either mode and requires
    ``residual <= fit_tol`` at construction (default 1e-10 in mass fraction, the
    Poisson tolerance, so the component masses and the implicit derivative are as
    accurate as the potential they sit in).

    Engine A carries the coupled Poisson solution continuously from the centre
    to the tidal radius (the root of the potential); component masses, mass
    profiles, <r^2>_j and the virial integrals are ODE states, exact to the
    Poisson tolerance ``rtol``. Radii are drawn by the certified inverse of each
    component's exact mass profile.

    Attributes:
        r_t: tidal/truncation radius (shared by both engines).
        m_j: representative stellar mass per component [M_sun] (labels only).
        N_frac_j: number fraction of stars per component.
        engine: "A" or "B" (static; resolves dispatch at trace time).
        engine_a: grouped Engine A state (`_EngineAState`; None on B models).
        engine_b: grouped Engine B state (`_EngineBState`; None on A models).

    Engine-A-only quantities (W0, g, r_c, mu_tot, alpha_j, w_j, ra_hat_j,
    residual, solution) are exposed as delegating properties reading
    through `engine_a`:
        W0, g, r_c: structural parameters / scales.
        alpha_j: central density fractions (sum to 1).
        w_j: per-component velocity-scale ratios s_j/s (rescale_j = w_j^-2).
        ra_hat_j: per-component anisotropy radii r_{a,j}/r_c (inf = isotropic).
        mu_tot: total dimensionless mass integral (sets the velocity scale).
        residual: eigenvalue-solve residual (0 for direct constructors).
        solution: the continuous coupled-Poisson solution (MultiComponentSolution).
    On an Engine B model each raises an informative AttributeError naming the
    engine (this replaced the NaN-sentinel tripwires).
    """

    r_t: Float[Array, ""]
    m_j: Float[Array, "n_comp"]
    N_frac_j: Float[Array, "n_comp"]
    is_aniso: bool = eqx.field(static=True)
    engine: str = eqx.field(static=True)
    engine_a: Optional[_EngineAState] = None
    engine_b: Optional[_EngineBState] = None

    W0 = _engine_a_property("W0", "Central dimensionless potential depth (Engine A).")
    g = _engine_a_property(
        "g", "Truncation parameter of the lowered isothermal (Engine A)."
    )
    order = _engine_a_property(
        "order",
        "g as a static Python integer (0, 1, 2) when the model was built from a "
        "concrete integer g, else None (Engine A).",
    )
    r_c = _engine_a_property("r_c", "King core radius scale (Engine A).")
    mu_tot = _engine_a_property(
        "mu_tot",
        "Total dimensionless mass integral; sets the velocity scale (Engine A).",
    )
    alpha_j = _engine_a_property(
        "alpha_j", "Per-component central density fractions, sum to 1 (Engine A)."
    )
    w_j = _engine_a_property(
        "w_j", "Per-component velocity-scale ratios s_j/s (Engine A)."
    )
    ra_hat_j = _engine_a_property(
        "ra_hat_j",
        "Per-component anisotropy radii r_{a,j}/r_c, inf = isotropic (Engine A).",
    )
    solution = _engine_a_property(
        "solution", "Continuous coupled-Poisson solution (Engine A)."
    )
    residual = _engine_a_property(
        "residual", "Eigenvalue-solve residual; 0 for direct constructors (Engine A)."
    )

    def __init__(
        self,
        alpha_j=None,
        w_j=None,
        m_j=None,
        r_c=None,
        solution: Optional[MultiComponentSolution] = None,
        residual=0.0,
        *,
        g=None,
        _fields=None,
    ):
        """Assemble model state from a finished coupled solve.

        ``solution`` is the continuous coupled-Poisson solution of
        ``solve_multicomponent_limepy`` for (alpha_j, rescale_j = w_j^-2,
        ra_hat_j); W0, g and the anisotropy radii are read from it. ``g``
        (keyword-only): the value of g the solve was given, from which the
        static integer ``order`` is taken; the constructors pass the caller's
        Python number, which stays one inside ``jit`` where ``solution.g`` is
        traced. Omitted: ``solution.g`` is used (static only outside ``jit``).

        `_fields` (internal, keyword-only): a complete name -> value dict
        assembled by a non-A constructor (`from_density_profiles`, Engine B);
        when given, fields are set verbatim (keys validated against the
        declared field names) and the Engine-A assembly is skipped."""
        if _fields is not None:
            unknown = sorted(set(_fields) - set(type(self).__dataclass_fields__))
            if unknown:
                raise ValueError(
                    f"_fields contains unknown field name(s) {unknown}; "
                    f"declared fields are "
                    f"{sorted(type(self).__dataclass_fields__)}."
                )
            for name, val in _fields.items():
                object.__setattr__(self, name, val)
            return
        # The solve holds alpha_j normalized to Eq. 28 (sum_j alpha_j = 1).
        alpha_j = solution.alpha_j
        w_j = jnp.asarray(w_j, dtype=jnp.float64)
        m_j = jnp.asarray(m_j, dtype=jnp.float64)
        r_c = jnp.asarray(r_c, dtype=jnp.float64)
        _validate_component_shapes(
            alpha_j=alpha_j, w_j=w_j, m_j=m_j, ra_hat_j=solution.ra_hat_j
        )
        nu_j = solution.nu_j
        M_real = alpha_j * nu_j
        N_frac = (M_real / m_j) / jnp.sum(M_real / m_j)
        state_a = _EngineAState(
            W0=solution.W0,
            g=solution.g,
            r_c=r_c,
            mu_tot=solution.mu,
            alpha_j=alpha_j,
            w_j=w_j,
            ra_hat_j=solution.ra_hat_j,
            residual=jnp.asarray(residual, dtype=jnp.float64),
            solution=solution,
            order=integer_order(solution.g if g is None else g),
        )
        for name, val in dict(
            r_t=r_c * solution.xi_t,
            m_j=m_j,
            N_frac_j=N_frac,
        ).items():
            object.__setattr__(self, name, val)
        object.__setattr__(self, "is_aniso", solution.is_aniso)
        object.__setattr__(self, "engine", "A")
        object.__setattr__(self, "engine_a", state_a)
        object.__setattr__(self, "engine_b", None)

    @property
    def rescale_j(self) -> Float[Array, "n_comp"]:
        """Per-component potential-depth rescaling rescale_j = w_j^-2 (Engine A).

        Engine B models have no w_j -- their per-component DFs are Eddington
        inversions of prescribed densities, not rescaled lowered isothermals --
        so the concept is physically meaningless there: raises ValueError
        (kept distinct from the delegating properties' AttributeError for the
        stored A-only leaves; rescale_j is a DERIVED quantity).
        """
        if self.engine == "B":
            raise ValueError(
                "rescale_j (= w_j^-2) is an Engine A (lowered-isothermal) "
                "quantity; this model is Engine B (from_density_profiles), "
                "which has no per-component velocity-scale ratio w_j. The "
                "Engine B per-component state lives on self.engine_b "
                "(potential, df, mass_fractions, r_a_j, ...)."
            )
        return self.w_j**-2.0

    @classmethod
    def from_components(
        cls,
        alpha_j,
        w_j,
        m_j,
        W0,
        g,
        r_c=1.0,
        ra_hat_j=None,
        *,
        rtol: float = 1e-10,
        adjoint=None,
    ):
        """Direct constructor: components defined by their velocity-scale ratios w_j.

        The general Engine-A case -- GC 1G/2G, halo+core, binaries-vs-singles: any
        set of populations, equal-mass or not, with per-component concentration set
        by w_j (smaller w_j = colder = more concentrated). ra_hat_j (per-component
        r_{a,j}/r_c) is the optional radial anisotropy. ``rtol`` is the Poisson
        solve's relative tolerance. A model whose potential never reaches zero
        (no finite tidal radius) raises.

        First derivatives (forward or reverse mode) are the solve's error-controlled
        forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the physical
        equations or tolerances.
        """
        _validate_component_shapes(
            alpha_j=alpha_j,
            w_j=w_j,
            m_j=m_j,
            **({} if ra_hat_j is None else {"ra_hat_j": ra_hat_j}),
        )
        w_arr = jnp.asarray(w_j, dtype=jnp.float64)
        solution = solve_multicomponent_limepy(
            alpha_j, w_arr**-2.0, W0, g, ra_hat_j=ra_hat_j, rtol=rtol, adjoint=adjoint
        )
        return cls(alpha_j, w_arr, m_j, r_c, solution, g=g)

    @classmethod
    def from_mass_segregation(
        cls,
        alpha_j,
        m_j,
        W0,
        g,
        delta,
        r_a=None,
        eta=0.0,
        r_c=1.0,
        *,
        rtol: float = 1e-10,
        adjoint=None,
    ):
        """Equipartition constructor: w_j = mu_j^(-delta) (Gieles & Zocchi 2015).

        mu_j = m_j / bar_m with bar_m = sum_j m_j alpha_j / sum_j alpha_j (central
        density-weighted mean mass, Eq. 26); heavier components are colder and sink. Optional
        anisotropy r_{a,j} = r_a mu_j^eta (eta=0 = mass-independent, the paper
        default). delta=0 is the unsegregated single-mass corner.
        ``rtol`` is the Poisson solve's relative tolerance.

        First derivatives (forward or reverse mode) are the solve's error-controlled
        forward sensitivities whatever the adjoint; adjoint=diffrax.ForwardMode() also
        allows second derivatives (nested forward mode), which raise with the default
        adjoint=None. Keep this choice static under JIT; it does not change the physical
        equations or tolerances.
        """
        _validate_component_shapes(alpha_j=alpha_j, m_j=m_j)
        alpha_arr = jnp.asarray(alpha_j, dtype=jnp.float64)
        m_arr = jnp.asarray(m_j, dtype=jnp.float64)
        mu_j = m_arr / central_mean_mass(alpha_arr, m_arr)
        w_j = mu_j ** (-delta)
        ra_hat_j = None if r_a is None else (r_a / r_c) * mu_j**eta
        return cls.from_components(
            alpha_arr,
            w_j,
            m_arr,
            W0,
            g,
            r_c=r_c,
            ra_hat_j=ra_hat_j,
            rtol=rtol,
            adjoint=adjoint,
        )

    @classmethod
    def from_imf(
        cls,
        imf,
        n_comp,
        W0,
        g,
        delta,
        m_range=(0.1, 100.0),
        r_c=1.0,
        r_a=None,
        eta=0.0,
        n_iter: int = 200,
        *,
        rtol: float = 1e-10,
        adjoint=None,
        fit_tol: float = 1e-10,
    ):
        """IMF constructor: bin into n_comp log-spaced components, solve for alpha_j.

        The eigenvalue solve (`find_alpha_for_masses`) finds the central density
        fractions that reproduce the IMF's per-bin mass budget under the
        equipartition law w_j = mu_j^(-delta). Anisotropy (r_a, eta) is supported;
        each anisotropic solve evaluates the converged speed-angle quadrature at
        every solver stage, so the iteration costs about 1 s per solve for ten
        components (measured on CPU).

        The central-fraction fit uses an implicit JVP supporting forward and reverse
        AD at convergence. Construction raises if the final mass-fraction residual
        is nonfinite or exceeds fit_tol, including under JIT and AD. The residual
        is the largest absolute component mass-fraction error (dimensionless).
        The keyword-only fit_tol must be finite and nonnegative; n_iter caps
        iterations. Failed-fit diagnostics remain available from find_alpha_for_masses.
        Small finite-difference steps can require tighter fits than the default.
        The keyword-only rtol is the Poisson tolerance of the fit, its implicit
        derivative, residual check and final solve. Keep it static under JIT; it
        does not replace fit_tol, which controls the mass-fraction residual.
        The adjoint keyword: None (default) for first derivatives in either mode,
        diffrax.ForwardMode() also for second derivatives.
        """
        m_j, M_j = _bin_imf(imf, n_comp, m_range)
        return cls._from_mass_budgets(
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

    @classmethod
    def _from_mass_budgets(
        cls, m_j, M_j, W0, g, delta, *, r_c, r_a, eta, n_iter, rtol, adjoint, fit_tol
    ):
        """Solve for alpha_j given component masses m_j and mass budgets M_j."""
        fit_tol_array = jnp.asarray(fit_tol)
        fit_tol_array = eqx.error_if(
            fit_tol_array,
            ~jnp.isfinite(fit_tol_array) | (fit_tol_array < 0.0),
            "fit_tol must be finite and nonnegative.",
            on_error="raise",
        )
        ra_hat = None if r_a is None else r_a / r_c
        alpha_j, residual = find_alpha_for_masses(
            m_j,
            M_j,
            W0,
            g,
            delta,
            n_iter=n_iter,
            tol=fit_tol_array,
            ra_hat=ra_hat,
            eta=eta,
            rtol=rtol,
            adjoint=adjoint,
        )
        mu_j = m_j / central_mean_mass(alpha_j, m_j)
        w_j = mu_j ** (-delta)
        ra_hat_j = None if r_a is None else ra_hat * mu_j**eta
        solution = solve_multicomponent_limepy(
            alpha_j, w_j**-2.0, W0, g, ra_hat_j=ra_hat_j, rtol=rtol, adjoint=adjoint
        )
        model = cls(alpha_j, w_j, m_j, r_c, solution, residual=residual, g=g)
        # Check the whole result so reading any array field retains the guard
        # under JIT dead-code elimination, including fields independent of alpha_j.
        return eqx.error_if(
            model,
            ~jnp.isfinite(residual) | (residual > fit_tol_array),
            "IMF central-fraction fit did not converge: residual must be finite "
            "and <= fit_tol. Increase n_iter or inspect find_alpha_for_masses "
            "diagnostics before using the model.",
            on_error="raise",
        )

    @classmethod
    def from_density_profiles(
        cls,
        profiles,
        mass_fractions,
        m_j,
        r_a_j=None,
        r_t=None,
        f_enc: float = 0.995,
    ):
        """Engine B constructor: prescribed-density components in ONE shared Psi.

        Each component j is a prescribed density shape (PlummerProfile,
        EFFProfile, or KingProfile) with amplitude `mass_fractions[j]` = M_j /
        M_total (must sum to 1); the shared self-consistent potential is one
        continuous, error-controlled solution and each component's DF is its
        Eddington inversion in that shared Psi -- optionally Osipkov-Merritt anisotropic
        via `r_a_j` (per-component anisotropy radii; None/inf = isotropic).
        The domain r_t is DERIVED from the component extents (max finite
        extent, else the f_enc summed-mass radius; explicit `r_t=` override
        available -- see `derive_r_t`). `r_t=jnp.inf` builds the untruncated
        cluster (Plummer components only): no edge, so each DF reproduces its
        whole density and vanishes at escape; `<r^2>` then diverges and the r^2
        population moments refuse. Provenance + realizability diagnostics
        live on `self.engine_b`. A genuinely unrealizable mix (negative DF)
        raises naming the component, including under JIT and AD. Each raw DF
        must be finite and non-negative within its quadrature error. Concrete
        low-level checks raise ValueError; runtime checks raise a JAX/Equinox
        error. Raw traced diagnostics remain available from build_engine_b_state.

        `m_j` are decoupled stellar-mass labels exactly as in Engine A:
        N_frac_j proportional to mass_fractions_j / m_j. Engine-A-only
        quantities (W0, g, r_c, mu_tot, alpha_j, w_j, ra_hat_j, xi_grid,
        psi_grid, residual) do not exist here (`engine_a` is None) -- accessing
        them raises an informative AttributeError naming the engine.
        """
        return cls(
            _fields=assemble_engine_b_fields(
                profiles,
                mass_fractions,
                m_j,
                r_a_j=r_a_j,
                r_t=r_t,
                f_enc=f_enc,
            )
        )

    def component_virial_ratios(self) -> Float[Array, "n_comp"]:
        """Theoretical per-component virial ratio Q_j = T_j/|W_j| from the model.

        The bias-free equilibrium proof (no sampling, no softening, no finite-N):
        for a component in steady state in the shared potential, 2 T_j + W_j = 0,
        so Q_j = 0.5 exactly for every component of a self-consistent model. The
        sampled per-group Q_j is a finite-N estimator of this. Dimensionless
        (independent of G, M, r_c).

            T_j = int 0.5 rho_j <v^2>_j 4 pi r^2 dr,
            <v^2>_j = s_j^2 * 3 Eg(g+5/2, W_j)/Eg(g+3/2, W_j)   (isotropic)
                      s_j^2 * <u^2>(W_j, p_j)                    (anisotropic)
            W_j = - int rho_j r (dphi/dr) 4 pi r^2 dr,  dphi/dr = G M_enc(r)/r^2,

        with W_j(r) = rescale_j psi(r) = psi(r)/w_j^2 and s_j^2 = s^2 w_j^2.
        Engine A carries both integrals as ODE states of the coupled solve, so
        Q_j is exact to the Poisson tolerance (no radial grid).

        Engine B models dispatch to `engine_b_component_virials`: the same
        Clausius statement with <v^2>_j from the per-component Eddington DF
        speed moments, integrated in r to a converged tolerance.
        """
        if self.engine == "B":
            # engine == "B" guarantees engine_b was populated at construction.
            assert self.engine_b is not None
            return engine_b_component_virials(self.engine_b)
        return self.solution.virial_ratios()

    def total_density(self, r: Float[Array, "..."]) -> Float[Array, "..."]:
        """Total dimensionless volume density at r (engine-dispatched), 0 outside r_t.

        Engine A: sum_j alpha_j rho_hat_j(r) -- the model's dimensionless
        density in the LIMEPY convention (each rho_hat_j normalized to its
        central value, alpha_j the central density fractions), so the total is
        1 at the center. Engine B: the PRESCRIBED total density
        sum_j rho_j(r), each component mass-normalized to its mass fraction (G = 1, total
        dimensionless mass 1: 4 pi int_0^{r_t} rho r^2 dr = 1). The two
        engines' amplitudes are therefore DIFFERENT dimensionless conventions
        (A: unit central density; B: unit total mass) -- shapes are comparable,
        amplitudes are not.
        """
        if self.engine == "B":
            # engine == "B" guarantees engine_b was populated at construction.
            assert self.engine_b is not None
            r = jnp.asarray(r, dtype=jnp.float64)
            tot = jnp.sum(self.engine_b.potential.component_density(r), axis=-1)
            return jnp.where(r <= self.r_t, tot, 0.0)
        rho_j = self.solution.density_components(jnp.asarray(r) / self.r_c)
        return jnp.sum(self.alpha_j * rho_j, axis=-1)

    def component_cdf(self, r: Float[Array, "..."]) -> Float[Array, "... n_comp"]:
        """Per-component mass profile M_j(<r)/M_j, shape r.shape + (n_comp,).

        Engine A: the ODE states nu_j(<r/r_c)/nu_j of the coupled solve (exact to
        its tolerance; 1 beyond r_t). Engine B: M_j(<r)/f_j from the continuous
        shared solution (the profile the sampler inverts).
        """
        r = jnp.asarray(r, dtype=jnp.float64)
        if self.engine == "B":
            return self.engine_b.potential.component_cdf(r)
        sol = self.solution
        return sol.component_mass(r / self.r_c) / sol.nu_j

    def sample_cluster(self, key: PRNGKeyArray, n_stars: int, G: float) -> ICResult:
        """Sample an equilibrium multi-component IC -> ICResult (with component_id).

        Each star is assigned a component by a categorical draw (probabilities
        N_frac_j), its position from that component's mass CDF, and its velocity
        from the component's lowered DF at the rescaled potential
        W_j(r) = psi(r)/w_j^2 and velocity scale s_j = s w_j, with
        s^2 = G M / (9 r_c mu_tot):

          * isotropic model: speed ~ u^2 E_gamma(g, W_j - u^2/2), isotropic direction;
          * anisotropic model (finite ra_hat_j): speed-angle (u_r, u_t) from the
            Michie/OM LIMEPY DF at per-star anisotropy p_i = (r/r_c)/ra_hat_j[c];
            v_r along r_hat, v_t in a random azimuth perpendicular to r_hat.

        The total cluster mass M = sum_i m_i sets the velocity normalization
        consistently with the sampled stellar masses. The underlying equilibrium
        distribution satisfies virial balance; a finite realization has sampling
        fluctuations. Neither its global nor its component virial ratios are
        forced to Q=0.5, where Q is kinetic energy divided by the magnitude of
        the corresponding gravitational virial term. Differentiable
        in (alpha_j, w_j, ra_hat_j, W0, g) through the per-star scales and the
        angular draw.

        Engine A positions are the certified inverse of each component's exact
        mass profile nu_j(<r)/nu_j; Engine B models (`from_density_profiles`)
        invert M_j(<r)/f_j of the continuous shared solution the same way,
        then draw speeds by the exact inverse of each component's shared-Psi
        Eddington speed distribution, with velocity scale
        sqrt(G M_sampled / (4 pi mu)), and
        directions via the OM stretched split at per-star r_a_j[c]
        (`engine_b_star_velocities`).

        The numerical core is JIT-compiled (compiled once per (n_stars, model
        structure); repeated draws -- seed averaging, MC studies -- reuse the
        compiled kernel). ICResult is assembled outside the JIT boundary.

        G is REQUIRED (explicit-units policy; e.g. ``STELLAR.G``).
        """
        pos, vel, m_i, radii_stellar, c = _sample_cluster_arrays(self, key, n_stars, G)
        return ICResult(
            positions=pos,
            velocities=vel,
            masses=m_i,
            stellar_radii=radii_stellar,
            component_id=c,
        )

    def estimate_expectation(
        self,
        observable,
        key: PRNGKeyArray,
        n_stars: int,
        G: float,
        *,
        n_realizations: int,
        method: str = "coupled",
        n_probes: int = 64,
        antithetic: bool = False,
    ):
        """Estimate a scalar population observable with first-order AD.

        ``observable(ICResult)`` must return a scalar and have valid pathwise
        derivatives within each fixed component assignment. The returned value
        is its mean over ``n_realizations`` clusters of ``n_stars`` stars.
        ``G`` is explicit, as in :meth:`sample_cluster`.

        ``method="coupled"`` (default) combines the pathwise derivative with
        exact finite-population coupled single-star replacement across components
        using ``n_probes`` LMS-scrambled 6-D Sobol draws per realization across
        both Engine A and Engine B (isotropic and anisotropic). Realizations are
        independent :meth:`sample_cluster` draws by default. ``antithetic=True``
        (``method="coupled"`` only) pairs consecutive realizations antithetically
        across component assignment, radial quantile, speed quantile, and
        anisotropy-angle uniforms; it stays unbiased but can raise the variance of
        observables that are not monotone in those uniforms (up to twice the
        independent variance), so measure it per observable before using it.
        :func:`progenax.cluster.rqmc_expectation_and_gradient` is the
        lower-variance estimator for production use. ``method="score"`` retains the
        leave-one-out REINFORCE estimator, requires ``n_realizations >= 2``, and
        does not support ``antithetic=True``.

        Higher derivatives are unsupported. Discontinuous observables (for
        example hard spatial cuts) need their own boundary treatment and are
        not made differentiable by this estimator. Constructor AD mode and
        fit-convergence requirements still apply.
        """
        if method not in ("coupled", "score"):
            raise ValueError("method must be 'coupled' or 'score'")
        if not isinstance(antithetic, bool):
            raise ValueError("antithetic must be a bool")
        use_antithetic = antithetic
        if method == "score" and use_antithetic:
            raise ValueError(
                "antithetic pairing is only supported for method='coupled'"
            )
        if not isinstance(n_stars, int) or isinstance(n_stars, bool) or n_stars < 1:
            raise ValueError("n_stars must be a positive static integer")
        if not isinstance(n_probes, int) or isinstance(n_probes, bool) or n_probes < 1:
            raise ValueError("n_probes must be a positive static integer")
        min_realizations = 1 if method == "coupled" else 2
        if (
            not isinstance(n_realizations, int)
            or isinstance(n_realizations, bool)
            or n_realizations < min_realizations
        ):
            raise ValueError(
                f"n_realizations must be at least {min_realizations} for method={method!r}"
            )
        return _estimate_expectation(
            self,
            observable,
            key,
            n_stars,
            G,
            n_realizations,
            method=method,
            n_probes=n_probes,
            antithetic=use_antithetic,
        )

    def estimate_population_moments(
        self,
        key: PRNGKeyArray,
        n_stars: int,
        G: float,
        *,
        n_realizations: int,
        draws_per_component: int,
    ):
        """Estimate three population moments for Engine A or Engine B.

        Return a dictionary with ``mean_mass``, ``mean_radius_squared`` and
        ``mean_speed_squared``: expected catalogue means of mass, squared radius
        about the model centre, and squared speed in the model rest frame.
        Their units are mass, length squared, and velocity squared in the model's
        unit system; supply a consistent gravitational constant ``G`` explicitly.
        There is no recentering, selection cut, or extra virial rescaling.

        Mass and radius moments are exact: Engine A reads <r^2>_j from the
        coupled solve's ODE states; Engine B integrates its tabulated radial
        CDF. Velocity
        for Engine A uses ``draws_per_component`` conditional draws for every component in each
        of ``n_realizations`` independent integration realizations. These are
        integration samples, not cluster catalogues. ``n_stars`` independently
        sets the target population size. The velocity expectation includes the
        exact correlation between a star's component and sampled total mass.
        Engine B instead integrates the clipped interpolated DF speed moments
        at its energy knots, averages OM directions analytically, and applies
        four-point quadrature within each radial-CDF interval. Its result is
        deterministic: ``key``, ``n_realizations`` and ``draws_per_component``
        do not change it. This integrates the continuous interpolated DF;
        catalogue inverse-CDF speed discretization has a separate convergence
        requirement.

        First derivatives include mixture-weight and conditional contributions;
        constructor AD-mode and convergence requirements still apply. Higher
        derivatives are unqualified. Statistical velocity precision depends on
        the model and exposure. Current numerical qualification is limited to
        seven tested isotropic configurations and one four-component anisotropic
        configuration, not the full Engine A domain. The anisotropic check uses
        W0=5, g=1, delta=0.4, r_a/r_c=10, eta=0 and a Maschberger IMF
        high-mass slope of 2.3 over 0.1–20 solar masses, with fit_tol=1e-10
        and n_iter=60.
        Engine B's deterministic moment checks cover the retained Plummer/EFF
        mixture in isotropic and anisotropic configurations (halo anisotropy
        radius 3 pc, isotropic core), including first derivatives in the mass
        fraction, both component scales and finite halo anisotropy radius. Broader population-moment coverage remains
        under qualification.
        """
        for name, value in (
            ("n_stars", n_stars),
            ("n_realizations", n_realizations),
            ("draws_per_component", draws_per_component),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive static integer")
        return _estimate_population_moments(
            self, key, n_stars, G, n_realizations, draws_per_component
        )

    def estimate_mass_squared_and_kinetic(
        self,
        key: PRNGKeyArray,
        n_stars: int,
        G: float,
        *,
        n_realizations: int,
        draws_per_component: int,
    ):
        """Estimate squared total mass and twice kinetic energy per star.

        Return ``total_mass_squared`` = E[(sum_i m_i)^2] and
        ``twice_kinetic_energy_per_star`` = E[sum_i m_i |v_i|^2 / n_stars].
        Here m_i and v_i are the catalogue masses and model-rest-frame
        velocities before recentering or virial rescaling. Units are mass
        squared and mass times velocity squared; supply consistent ``G``.
        The kinetic observable is 2T/n_stars, not divided by catalogue mass.

        Both Engine A (isotropic and anisotropic) and Engine B (isotropic and
        anisotropic) sum over component labels analytically so ``total_mass_squared``
        is deterministic and retains exact component/total-mass covariance.
        For Engine A, kinetic energy uses ``draws_per_component`` conditional
        samples per component in each of ``n_realizations`` independent
        integration realizations. For Engine B, kinetic energy integrates the
        clipped Eddington DF speed moments with analytical OM directional weights
        and 4-point Gauss-Legendre radial quadrature (deterministic; ``key``,
        ``n_realizations``, and ``draws_per_component`` do not alter it).

        Higher derivatives are unsupported. Existing constructor AD-mode and
        fit-convergence requirements apply.
        """
        for name, value in (
            ("n_stars", n_stars),
            ("n_realizations", n_realizations),
            ("draws_per_component", draws_per_component),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive static integer")
        return _estimate_mass_squared_and_kinetic(
            self, key, n_stars, G, n_realizations, draws_per_component
        )


__all__ = ["MultiComponentCluster"]
