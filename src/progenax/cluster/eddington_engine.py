# progenax/src/progenax/cluster/eddington_engine.py
"""Engine B state builder: prescribed densities -> shared-Psi Eddington DFs.

The Engine B construction pipeline (design doc 2026-06-10, decisions 1-3; potential
and inversion rebuilt 2026-12-10, fix plan P5): derive the domain (`derive_r_t`),
solve the prescribed total density for the shared relative potential as one
continuous, error-controlled solution (`SharedPoissonSolution`), then
Eddington-invert EACH component's density in that shared Psi at the exact radii
``r(Psi)`` (`EddingtonDF`, optionally Osipkov-Merritt via per-component r_a_j).
Nothing is interpolated from a radial grid: positions are the certified inverse
of each component's exact mass profile and every star's Psi is the potential
itself. Each DF is an `EddingtonDF` (closed-form edge term plus piecewise Chebyshev
series certified to `DF_RTOL`), so speed moments and speed draws are exact
integrals and inverses of the DF, not of a table.

Realizability gate (design decision 3, refuse loudly): a genuinely negative
per-component DF (sqrt(E) f_j negative by more than its quadrature error, the
difference of the nested tanh-sinh rules, which separates physics from
discretization) means the prescribed component CANNOT exist as an equilibrium in
this shared potential. On concrete inputs we raise ValueError naming the component
and the remedy. The low-level builder retains raw `f_min_j` diagnostics under
tracing. Public model assembly enforces the same gate in eager, JIT and AD paths.
Never clamp silently: a clamped DF integrates back to a *different* density
than the one prescribed.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxstro import quad
from jaxstro.numerics.rootfinding import certified_ppf
from jaxtyping import Array, Float, PRNGKeyArray

from progenax.kinematics.eddington import assign_om_directions
from progenax.kinematics.eddington_df import (
    DF_RTOL,
    EddingtonDF,
    component_radial_integral,
)
from progenax.profiles.density_poisson import _untruncated_mass, derive_r_t
from progenax.profiles.shared_poisson import SharedPoissonSolution

# Remedy text from the design doc (decision 3) -- quoted in the gate's ValueError.
_REMEDY = (
    "density too shallow to be supported in this shared potential -- "
    "steepen it, raise its mass fraction, or raise r_a_j"
)

# Realizability: sqrt(E) f(E) must be non-negative within its own quadrature
# error, the difference of the nested tanh-sinh rules. The stored margin is
# min_nodes (F + |I - I_coarse|) / max|F|; a negative margin is a DF that is
# negative beyond resolution, i.e. a model with no equilibrium DF.
_F_MIN_GENUINE = 0.0

# Relative tolerance of the virial-oracle radial integrals (adaptive Gauss-Kronrod).
_VIRIAL_RTOL = 1e-9
_VIRIAL_MAX_REGIONS = 256


def _is_concrete(x) -> bool:
    """True iff x is a concrete value (codebase idiom, cf. king.py auto-sizing)."""
    try:
        float(x)
        return True
    except (
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerArrayConversionError,
        TypeError,
    ):
        return False


def _validate_engine_b_inputs(profiles, mass_fractions, r_a_j):
    """Refuse (concrete inputs) the constructions that silently poison the DFs.

    r_a_j = 0 makes the Osipkov-Merritt augmented-density weight 1 + r^2/r_a^2
    infinite (every orbit infinitely radial -- not a DF limit), and a zero
    mass fraction yields f_j == 0 whose max|f_j| normalizations are 0/0; both
    used to slip past the realizability gate (NaN compares False) and surface
    only as NaN velocities from sample_cluster. NaN inputs fail the same
    strict-positivity checks. This low-level check skips traced entries; public
    model assembly also checks these inputs at runtime under tracing.
    """
    for j in range(len(profiles)):
        mf = mass_fractions[j]
        if _is_concrete(mf) and not (float(mf) > 0.0):
            raise ValueError(
                f"mass_fractions[{j}] = {float(mf)!r} must be strictly positive: "
                f"it is the M_j/M_total amplitude of component {j} "
                f"({type(profiles[j]).__name__}). A zero fraction means the "
                f"component carries no mass -- omit it from the profile list "
                f"instead (its Eddington DF would be identically zero, and "
                f"relative-amplitude normalizations divide by max|f_j|)."
            )
        ra = r_a_j[j]
        if _is_concrete(ra) and not (float(ra) > 0.0):
            raise ValueError(
                f"r_a_j[{j}] = {float(ra)!r} must be > 0 (jnp.inf = isotropic) "
                f"for component {j} ({type(profiles[j]).__name__}): the "
                f"Osipkov-Merritt augmented-density weight 1 + r^2/r_a^2 "
                f"diverges as r_a -> 0 (every orbit purely radial is not a "
                f"DF limit), producing a non-finite DF."
            )


class _EngineBState(eqx.Module):
    """Engine B potential, Eddington DFs and diagnostics (one field group on the model).

    Attributes:
        potential: the continuous shared potential and component mass profiles
            (`SharedPoissonSolution`, G = 1, total mass 1).
        df: the per-component `EddingtonDF`s stacked on a leading component
            axis (select one with `component_df`). Amplitudes carry the
            mass-fraction normalization of rho_j (sum_j M_j = 1, G = 1).
        mass_fractions: M_j / M_total amplitudes (design decision 5).
        r_a_j: per-component Osipkov-Merritt anisotropy radii (inf = isotropic,
            the Engine A convention).
        mu: velocity-scale integral sum_j int rho_j r^2 dr = 1/(4 pi) exactly
            (each rho_j is mass-normalized to its fraction and the fractions sum
            to 1; kept for the EFF kappa = G M_total / (4 pi mu) convention).
        f_min_j: realizability margin per component (`EddingtonDF.margin`); the
            gate requires it >= 0.
        df_error_j: per component, the larger of the inversion and
            representation errors relative to the local DF scale; the build
            requires it <= DF_RTOL.
        trunc_frac_j: M_j(<r_t)/M_j(inf) per component (diagnostic; EFF
            gamma <= 3 has divergent untruncated mass and stores 0; King 1).
        r_t_provenance: static string naming what set the domain (derive_r_t).
    """

    potential: SharedPoissonSolution
    df: EddingtonDF
    mass_fractions: Float[Array, "n_comp"]
    r_a_j: Float[Array, "n_comp"]
    mu: Float[Array, ""]
    f_min_j: Float[Array, "n_comp"]
    df_error_j: Float[Array, "n_comp"]
    trunc_frac_j: Float[Array, "n_comp"]
    r_t_provenance: str = eqx.field(static=True)

    @property
    def n_comp(self) -> int:
        return self.mass_fractions.shape[0]

    def component_df(self, j) -> EddingtonDF:
        """The DF of component ``j`` (``j`` may be traced)."""
        return jax.tree.map(lambda a: a[j], self.df)


def _check_fraction_sum(mass_fractions):
    total = jnp.sum(mass_fractions)
    if _is_concrete(total) and abs(float(total) - 1.0) > 1e-8:
        raise ValueError(
            f"mass_fractions must sum to 1 (got {float(total):.10g}); they are "
            f"M_j/M_total amplitudes of the prescribed component densities."
        )


def build_engine_b_state(profiles, mass_fractions, r_a_j, r_t, f_enc):
    """Construct the Engine B state: domain -> shared Psi -> per-component DFs.

    Returns the `_EngineBState`. Raises ValueError (concrete inputs only) when a
    component's DF is genuinely negative -- the prescribed mix does not exist as
    an equilibrium. Traced builds skip the raise but always store the `f_min_j`
    diagnostic.
    """
    mass_fractions = jnp.asarray(mass_fractions, dtype=jnp.float64)
    r_a_j = jnp.asarray(r_a_j, dtype=jnp.float64)
    _validate_engine_b_inputs(profiles, mass_fractions, r_a_j)
    _check_fraction_sum(mass_fractions)

    r_t_arr, prov = derive_r_t(profiles, mass_fractions, r_t=r_t, f_enc=f_enc)
    pot = SharedPoissonSolution(profiles, mass_fractions, r_t_arr)

    # Per-component Eddington inversion in the SHARED Psi (Python loop over the
    # small static component count -- Engine A precedent).
    dfs = [EddingtonDF(pot, j, r_a=r_a_j[j]) for j in range(len(profiles))]
    f_min_j = jnp.stack([d.margin for d in dfs])
    df_error_j = jnp.stack([jnp.maximum(d.quad_error, d.cheb_error) for d in dfs])
    for j, err in enumerate(df_error_j):
        if _is_concrete(err) and not float(err) <= DF_RTOL:
            raise ValueError(
                f"Engine B DF of component {j} ({type(profiles[j]).__name__}) is not "
                f"resolved: its inversion/representation error {float(err):.2e} "
                f"exceeds {DF_RTOL:.0e} relative to the local DF scale."
            )

    # GENUINE-negativity gate (design decision 3): concrete inputs refuse loudly.
    # NaN-AWARE: the test is NOT (fm > threshold), so a NaN diagnostic (which
    # fails every comparison -- float(nan) < threshold is False, the old
    # NaN-blind hole) refuses exactly like genuine negativity, with its own
    # message. Traced builds still skip the raise and store f_min_j.
    for j in range(len(profiles)):
        fm = f_min_j[j]
        if not _is_concrete(fm):
            continue
        fm_f = float(fm)
        if not (fm_f >= _F_MIN_GENUINE):
            if fm_f != fm_f:  # NaN
                raise ValueError(
                    f"Engine B build produced a NON-FINITE Eddington DF for "
                    f"component {j} ({type(profiles[j]).__name__}): "
                    f"min f / max|f| is NaN. Common causes: a NaN or invalid "
                    f"profile parameter (scale/radius/W0), a non-positive "
                    f"mass fraction, or r_a_j <= 0 -- check this component's "
                    f"inputs."
                )
            raise ValueError(
                f"Engine B realizability failure: component {j} "
                f"({type(profiles[j]).__name__}) has a genuinely negative "
                f"Eddington DF: sqrt(E) f(E) is negative beyond its quadrature "
                f"error (margin {fm_f:.3e} < 0). This component's {_REMEDY}."
            )

    trunc_frac_j = jnp.stack(
        [pot.m_t[j] / _untruncated_mass(p, pot.m_t[j]) for j, p in enumerate(profiles)]
    )
    return _EngineBState(
        potential=pot,
        df=jax.tree.map(lambda *leaves: jnp.stack(leaves), *dfs),
        mass_fractions=mass_fractions,
        r_a_j=r_a_j,
        mu=jnp.sum(mass_fractions) / (4.0 * jnp.pi),
        f_min_j=f_min_j,
        df_error_j=df_error_j,
        trunc_frac_j=trunc_frac_j,
        r_t_provenance=prov,
    )


def engine_b_radii(state: _EngineBState, probabilities, components):
    """Radii from unit probabilities: the certified inverse of each star's component
    mass profile M_j(<r)/f_j on the continuous solution (IFT derivative)."""
    pot = state.potential
    n_comp = state.mass_fractions.shape[0]
    selector = jax.nn.one_hot(components, n_comp, dtype=jnp.float64)

    def cdf(r, params):
        sol, pick = params
        return jnp.sum(pick * sol.component_cdf(r))

    def pdf(r, params):
        sol, pick = params
        rho = jnp.sum(pick * sol.component_density(r))
        return 4.0 * jnp.pi * r**2 * rho / jnp.sum(pick * sol.mass_fractions)

    zero = jnp.zeros((), dtype=jnp.float64)
    if not pot.infinite:
        return jax.vmap(
            lambda u, pick: certified_ppf(cdf, (pot, pick), u, zero, pot.r_t, pdf=pdf)
        )(probabilities, selector)

    # Untruncated: solve in t = r/(r + r_s) on [0, 1] (t = 1 is r = inf, where the
    # CDF is exactly 1 and the density in t, 4 pi r^2 rho (r + r_s)^2/r_s, is 0 for
    # rho = o(r^-4)).
    def r_of(t, sol):
        inner = t < 1.0
        ts = jnp.where(inner, t, 0.5)
        return jnp.where(inner, sol.r_s * ts / (1.0 - ts), jnp.inf)

    def cdf_t(t, params):
        return cdf(r_of(t, params[0]), params)

    def pdf_t(t, params):
        sol = params[0]
        inner = t < 1.0
        r = jnp.where(inner, r_of(t, sol), sol.r_s)
        return jnp.where(inner, pdf(r, params) * (r + sol.r_s) ** 2 / sol.r_s, 0.0)

    one = jnp.ones((), dtype=jnp.float64)
    t = jax.vmap(
        lambda u, pick: certified_ppf(cdf_t, (pot, pick), u, zero, one, pdf=pdf_t)
    )(probabilities, selector)
    return r_of(t, pot)


def engine_b_star_velocities(
    state: _EngineBState,
    speed_keys: PRNGKeyArray,
    k_vdir: PRNGKeyArray,
    pos: Float[Array, "N 3"],
    radii: Float[Array, "N"],
    c,
    G,
    M_sampled: Float[Array, ""],
) -> Float[Array, "N 3"]:
    """Engine B speed + direction stage of the cluster sampler (jit-safe).

    Per star i with component c_i: Psi_i from the continuous potential, a
    dimensionless speed s_i ~ s^2 f_{c_i}(Psi_i - s^2/2) by the exact inverse of
    the component's speed distribution (`EddingtonDF.sample_speed`), then the physical scale and the OM stretched split with
    the PER-STAR anisotropy radius r_a_j[c_i] (inf rows -> stretch 1 ->
    isotropic).

    Velocity-scale convention (the EFF kappa = G M_total/(4 pi mu) pattern):
    the DFs are built with G = 1, physical lengths, and total dimensionless
    mass 1, so rho_phys = M_sampled * rho_dimless and Psi_phys = G M_sampled *
    Psi_dimless; hence v = sqrt(G * M_sampled / (4 pi mu)) * s with
    4 pi mu == 1 identically (mass-normalized densities -- see _EngineBState.mu).
    M_sampled = sum_i m_i is the ACTUAL sampled stellar mass, NEVER an input
    M_total (the Engine A lesson: energies must use the realized cluster mass).
    """
    Psi_i = state.potential.potential(radii)

    s = engine_b_speeds(state, jax.vmap(jax.random.uniform)(speed_keys), Psi_i, c)
    speeds = jnp.sqrt(G * M_sampled / (4.0 * jnp.pi * state.mu)) * s
    return assign_om_directions(k_vdir, pos, speeds, state.r_a_j[c])


def engine_b_speeds(state: _EngineBState, u, Psi, components):
    """Dimensionless speeds from unit uniforms: each star's exact inverse of its
    component's speed distribution at its Psi."""

    @jax.checkpoint
    def one(args):
        uu, psi, cc = args
        return state.component_df(cc).sample_speed(uu, psi)

    return jax.lax.map(one, (u, Psi, components), batch_size=32)


def engine_b_component_virials(
    state: _EngineBState,
) -> Float[Array, "n_comp"]:
    """EXACT-quadrature per-component virial ratios Q_j = T_j/|W_j| (Engine B).

    The bias-free equilibrium oracle -- independent of every sampled quantity.
    Adaptive Gauss-Kronrod in r on the continuous potential (relative tolerance
    `_VIRIAL_RTOL`; refuses if unconverged), per component j:

        m0_j(r) = int w^2 f_j(Psi - w^2/2) dw,   m2_j(r) = int w^4 f_j dw,
        rho_DF,j(r) = 4 pi m0_j(r) / (1 + r^2/r_a_j^2),
        <v^2>_j(r) = (m2_j/m0_j) * (1/3 + (2/3) / (1 + r^2/r_a_j^2)),
        T_j = (1/2) int rho_DF,j <v^2>_j 4 pi r^2 dr,
        W_j = -int rho_DF,j (dPhi/dr) r 4 pi r^2 dr   (Clausius, shared Phi),
        dPhi/dr = -dPsi/dr = +M(<r)/r^2.

    w is the STRETCHED-frame speed: the OM substitution w_t = v_t * sqrt(1 +
    r^2/r_a^2) makes the conditional speed weight isotropic w^2 f_j(Psi - w^2/2)
    -- exactly the frame `EddingtonDF.sample_speed` + `assign_om_directions`
    draw in -- so <v_r^2> = <w^2>/3, <v_t^2> = (2/3)<w^2>/(1 + r^2/r_a^2), and
    the velocity-space measure carries d^3v = d^3w/(1 + r^2/r_a^2) (the
    rho_DF denominator); r_a = inf gives the isotropic limits exactly.

    TRUNCATION-CONSISTENT weighting (load-bearing): both integrals use
    rho_DF,j -- the density the DF actually represents -- NOT the prescribed
    rho_j. A sharply truncated prescribed density has rho_j(r_t) > 0, an edge
    offset NO ergodic f(E) can carry (the Eddington pair represents
    rho(Psi) - rho(Psi_e), Psi_e the potential at the component's edge), so weighting by the prescribed rho_j mixes that
    unrepresentable offset into T_j and reads ~0.495 for a hard-truncated halo
    -- genuine edge physics (the documented truncated-empirical-profile
    approximation, gated at 0.02 on the SAMPLED global Q), not a DF error.
    With rho_DF the steady-state identity 2T_j + W_j = 4 pi e_j^3 p_j(e_j) = 0
    holds for ANY positive f given a consistent (Psi, dPsi/dr) pair
    (p_j = 0 at the component's edge e_j), so Q_j = 0.5 here gates Poisson consistency, the OM
    algebra, and the quadrature -- a NECESSARY condition, not a sufficient
    one: a wrong-but-positive f(E) would pass it. Inversion correctness is
    carried by the sampled global virial and the Task 5 cross-engine /
    cross-family anchors (King A-vs-B, EFF(gamma=5) == Plummer, the interior
    rho_DF-vs-rho_presc fidelity gate in test_engine_b_physics.py). The
    sampled-density KS test gates the POSITION pipeline only -- it compares
    sampled radii against the mass profile they were drawn from, so it says
    nothing about rho_DF-vs-rho_presc fidelity. The speed moments are those of
    the distribution the sampler draws (`EddingtonDF.speed_moments`). Q_j is
    dimensionless: the velocity scale and the total mass cancel in T_j/|W_j|.
    """
    pot = state.potential

    Qs = []
    for j in range(state.n_comp):
        finite = jnp.isfinite(state.r_a_j[j])
        ra_safe = jnp.where(finite, state.r_a_j[j], 1.0)

        def integrand(r, args):
            df_j, finite, ra_safe = args
            Psi, M = pot.potential_and_mass(r)
            m0, m2 = df_j.speed_moments(Psi)
            inv_st2 = jnp.where(finite, 1.0 / (1.0 + (r / ra_safe) ** 2), 1.0)
            shell = 4.0 * jnp.pi * r**2
            kinetic = 0.5 * 4.0 * jnp.pi * m2 * inv_st2 * (1 / 3 + 2 / 3 * inv_st2)
            # W integrand: -rho_DF r dPhi/dr 4 pi r^2 = -rho_DF M 4 pi r (dPhi/dr = M/r^2)
            potential = -4.0 * jnp.pi * m0 * inv_st2 * M * 4.0 * jnp.pi * r
            return jnp.stack([kinetic * shell, potential], axis=-1)

        domain, mapped = component_radial_integral(pot, j, integrand)
        res = quad.integrate(
            mapped,
            # Other components' edges only kink Psi'' (M(<r) is continuous), and
            # this component's moments vanish continuously at its own edge.
            domain,
            args=(state.component_df(j), finite, ra_safe),
            method=quad.GaussKronrod(21),
            epsabs=0.0,
            epsrel=_VIRIAL_RTOL,
            max_evaluations=21 * 3 * _VIRIAL_MAX_REGIONS,
            max_regions=_VIRIAL_MAX_REGIONS,
        )
        T, W = res.value[0], res.value[1]
        Q = eqx.error_if(
            T / jnp.abs(W),
            res.status != quad.QuadStatus.CONVERGED,
            "engine_b_component_virials: the radial virial integral did not converge",
        )
        Qs.append(Q)
    return jnp.stack(Qs)


def assemble_engine_b_fields(
    profiles,
    mass_fractions,
    m_j,
    r_a_j=None,
    r_t=None,
    f_enc: float = 0.995,
) -> dict:
    """Build the complete MultiComponentCluster field dict for an Engine B model.

    SHARED fields are filled meaningfully: `N_frac_j` (proportional to
    mass_fractions/m_j), `r_t`, `m_j`; positions and potentials come from the
    continuous `engine_b.potential`. Engine-A-ONLY state simply does not exist on a B
    model (`engine_a=None`): accidental A-path access raises an informative
    AttributeError via the model's delegating properties (this replaced the
    NaN-sentinel tripwires, which poisoned results silently).
    """
    mass_fractions = jnp.asarray(mass_fractions, dtype=jnp.float64)
    m_arr = jnp.asarray(m_j, dtype=jnp.float64)
    n_comp = len(profiles)

    # Per-component input lengths must agree BEFORE any computation: a fraction
    # vector longer than the profile list builds the potential from the wrong
    # total mass, and the categorical draw emits phantom component ids whose
    # gathers silently clamp to the last real component.
    lens = {
        "profiles": n_comp,
        "mass_fractions": len(mass_fractions),
        "m_j": len(m_arr),
    }
    if r_a_j is not None:
        lens["r_a_j"] = len(jnp.asarray(r_a_j, dtype=jnp.float64))
    if len(set(lens.values())) > 1:
        raise ValueError(
            "Engine B per-component inputs must share one length (entry j is "
            "ONE component); got "
            + ", ".join(f"len({name}) = {n}" for name, n in lens.items())
            + "."
        )

    ra_arr = (
        jnp.full((n_comp,), jnp.inf, dtype=jnp.float64)
        if r_a_j is None
        else jnp.asarray(r_a_j, dtype=jnp.float64)
    )

    state = build_engine_b_state(profiles, mass_fractions, ra_arr, r_t, f_enc)
    N_frac = (mass_fractions / m_arr) / jnp.sum(mass_fractions / m_arr)

    # is_aniso reports the model's OM content TRUTHFULLY (it is a static field,
    # decided here at assembly from the concrete constructor argument: ra_arr
    # defaults to an inf array). The B sampler never reads it -- sampling.py
    # dispatches on engine == "B" first -- so this is introspection truth, not
    # a sampling switch. If r_a_j ever arrives traced, bool() would raise a
    # ConcretizationTypeError; a static flag cannot follow a traced value, so
    # default False under tracing (engine_b.r_a_j carries the real values).
    any_finite_ra = jnp.any(jnp.isfinite(ra_arr))
    is_aniso = bool(any_finite_ra) if _is_concrete(any_finite_ra) else False

    fields = dict(
        # Shared fields, filled meaningfully.
        r_t=jnp.asarray(state.potential.r_t, dtype=jnp.float64),
        m_j=m_arr,
        N_frac_j=N_frac,
        # Engine dispatch: Engine B dispatches on `engine` (Task 4) and carries
        # r_a_j itself; is_aniso (see above) is truthful introspection. A-only
        # state is absent by construction (engine_a=None -> AttributeError on
        # access through the model's delegating properties).
        is_aniso=is_aniso,
        engine="B",
        engine_a=None,
        engine_b=state,
    )
    # Attach checks to every returned array: otherwise an unrelated output
    # (e.g. r_t) can let JIT discard both the DF and its validity check.
    for j, profile in enumerate(profiles):
        fields = eqx.error_if(
            fields,
            ~jnp.isfinite(mass_fractions[j]) | (mass_fractions[j] <= 0.0),
            f"mass_fractions[{j}] must be finite and strictly positive "
            f"for component {j} ({type(profile).__name__}).",
            on_error="raise",
        )
        fields = eqx.error_if(
            fields,
            ~(ra_arr[j] > 0.0),
            f"r_a_j[{j}] must be > 0 (jnp.inf = isotropic) "
            f"for component {j} ({type(profile).__name__}).",
            on_error="raise",
        )
    fields = eqx.error_if(
        fields,
        jnp.abs(jnp.sum(mass_fractions) - 1.0) > 1e-8,
        "mass_fractions must sum to 1 within 1e-8; they are M_j/M_total amplitudes.",
        on_error="raise",
    )
    for j, profile in enumerate(profiles):
        fields = eqx.error_if(
            fields,
            ~jnp.all(jnp.isfinite(state.component_df(j).coeffs))
            | ~(state.f_min_j[j] >= _F_MIN_GENUINE)
            | ~(state.df_error_j[j] <= DF_RTOL),
            f"Engine B realizability failure: component {j} "
            f"({type(profile).__name__}) must have a finite, resolved Eddington DF "
            f"with sqrt(E) f(E) >= 0 within its quadrature error. This component's "
            f"{_REMEDY}.",
            on_error="raise",
        )
    return fields


__all__ = [
    "_EngineBState",
    "assemble_engine_b_fields",
    "build_engine_b_state",
    "engine_b_component_virials",
    "engine_b_radii",
    "engine_b_speeds",
    "engine_b_star_velocities",
]
