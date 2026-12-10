---
title: "The Eddington engine (Engine B)"
description: "Density-defined multi-component equilibria: prescribed Plummer/EFF/King densities in one shared potential via a single quadrature pass, per-component Eddington inversion (optionally Osipkov–Merritt), the f ≥ 0 realizability gate, derived domains, and hybrid sampling with predicted truncation-edge offsets."
---

# The Eddington engine (Engine B)

Engine B is the density-defined route into
[`MultiComponentCluster`](index.md): you prescribe each component's
*density shape* (Plummer, EFF, or King density) and its mass-fraction
amplitude, and the engine constructs the one shared self-consistent
potential they jointly generate, recovers each component's
distribution function by **Eddington inversion in that shared
potential**, and samples the resulting component populations. Negative
distribution functions are rejected by public construction in eager, JIT and AD paths. Hard truncation
introduces the edge approximation described below.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers learning the density-defined (Eddington-inversion) route to a multi-component equilibrium; no prior distribution-function-theory literature assumed.
**Prerequisites:** [multi-component populations](index.md) (the two-engine framing) and the [Plummer](../spatial-profiles/plummer.md)/[King](../spatial-profiles/king.md) densities the engine consumes.
**You'll get:** the one-pass shared-potential quadrature, per-component Eddington inversion (with Osipkov–Merritt anisotropy), the $f \ge 0$ realizability gate, derived domains, and the predicted truncation-edge $Q_j$ offset.
:::

```python
import jax.numpy as jnp
from progenax import MultiComponentCluster, PlummerProfile, EFFProfile

model = MultiComponentCluster.from_density_profiles(
    profiles=[PlummerProfile(r_h=2.0), EFFProfile(a=0.8, gamma=5.0, r_t=9.0)],
    mass_fractions=jnp.array([0.6, 0.4]),   # M_j / M_total, must sum to 1
    m_j=jnp.array([0.5, 1.0]),              # stellar-mass labels (N_frac_j ∝ f_j/m_j)
    r_a_j=None,                              # optional per-component OM radii
)
```

## Shared potential by quadrature

The structural contrast with
[Engine A](../spatial-profiles/lowered-model-family.md) is this:
Engine A's density is a *functional of the potential* (the DF defines
$\rho(\psi)$), so finding the model requires solving a coupled Poisson
ODE. Engine B's total density is **prescribed**,

```{math}
:label: engine-b-rhotot
\rho_{\rm tot}(r) \;=\; \sum_j \frac{M_j}{M_{\rm tot}}\,
\hat\rho_j(r) \quad \text{(each } \hat\rho_j \text{ normalized to unit truncated mass)},
```

so the shared potential follows from **one cumulative-trapezoid
pass**, without a coupled potential solve. Constructing a King component still
requires its own dimensionless profile ODE:

```{math}
:label: engine-b-poisson
M(<r) = 4\pi\!\int_0^r \rho_{\rm tot}\, s^2\, \mathrm{d}s, \qquad
\Phi(r) = -G\left[\frac{M(<r)}{r} + 4\pi\!\int_r^{r_t} \rho_{\rm tot}\, s\, \mathrm{d}s\right],
```

[↗ model card](#card-engine-b-poisson)

with the relative potential $\Psi = \Phi(r_t) - \Phi$ (so
$\Psi(r_t) = 0$, increasing inward) and
$\mathrm{d}\Psi/\mathrm{d}r = -GM(<r)/r^2$ analytic from the enclosed
mass. The implementation (`profiles/shared_poisson.py`) works in
dimensionless units ($G = 1$, total truncated mass 1). The enclosed masses
$M_j(<r)$, the outer-shell integrals and the second radial moments are the
states of one error-controlled ODE solve (Tsit5, relative tolerance
$10^{-10}$, dense output, steps landing on every component edge) from the
smallest component scale $r_s$ to $r_t$. Inside $r_s$ the mean-density
integrals are taken by 32-point Gauss–Legendre in $s = r'/r$, which is exact
to rounding for the analytic core densities and avoids the centre's $0/0$.
Every quantity is then a continuous function of radius: the potential, its
derivatives in $x = r^2$ (the Eddington inputs), each component's mass profile
and the inverse $r(\Psi)$. Nothing is interpolated from a table. Measured
against closed forms: the truncated Plummer $\Psi$ and its $x$ derivatives
agree to $10^{-10}$, and a single King component reproduces King's $W(\xi)$ to
$3\times10^{-9}$.

## Per-component Eddington inversion in the shared Ψ

Each component's ergodic DF is the standard Eddington inversion
— but performed in the **shared** relative potential, not the
component's own isolated one:

```{math}
:label: eddington-formula
f_j(E) \;=\; \frac{1}{\sqrt{8}\,\pi^2}\left[
\int_0^{E} \frac{\mathrm{d}^2\rho_j}{\mathrm{d}\Psi^2}\,
\frac{\mathrm{d}\Psi}{\sqrt{E-\Psi}}
\;+\; \frac{1}{\sqrt{E}}\left.\frac{\mathrm{d}\rho_j}{\mathrm{d}\Psi}\right|_{\Psi=0}
\right].
```

The integral is evaluated at the exact radii $r(\Psi)$ of the continuous
solution, and the DF is stored in a form that can be integrated and sampled
exactly. Three facts about $F(E) = \sqrt{E}\,f(E)$ set that form (derived for
the cored Plummer, EFF and King families):

- **Below a component's own edge energy $\Psi_e$ it vanishes.** A component
  that ends inside the cluster radius has no stars bound more weakly than
  its edge.
- **Just above $\Psi_e$ it carries the closed-form boundary term**
  $(\mathrm{d}\rho_{Q,j}/\mathrm{d}\Psi)_e\,\sqrt{E/(E-\Psi_e)}$ (a
  constant when $\Psi_e = 0$). It is not optional for truncated models:
  dropping it corrupts $f$ at low binding energies.
- **Its integral part has square-root branch points** where another
  component's edge makes the total density jump, at $E = \Psi_k$.

Between consecutive edge energies the integral part is analytic in
$v = \sqrt{(E - E_a)/(E_b - E_a)}$, so it is stored as a 33-point Chebyshev
series in $v$ on panels graded geometrically toward each lower edge (ratio
$1/4$, six levels). The Eddington integral itself is taken by nested
tanh-sinh rules in the angle that removes the $1/\sqrt{E - \Psi}$ endpoint;
the difference of the two rules is the quadrature error, and the last
Chebyshev coefficients are the representation error. Both are certified below
`DF_RTOL` $= 10^{-9}$ relative to each panel's own scale, and a build that
misses it refuses.

Speed moments and speed draws then integrate smooth functions only: on each
panel $E = E_a + (E_c - E_a)\sin^2\phi$ removes every endpoint branch, and
32-point Gauss–Legendre in $\phi$ is exact to rounding. A star's speed is the
exact inverse of its speed distribution: the panel is chosen by its mass,
then the in-panel cumulative distribution in $\phi$ is inverted by a
certified root solve (about $36\,\mu$s per star on one CPU core).

The strongest truth test is end to end: for a Plummer model truncated at
$r_t = 100a$, the DF built from the solved potential agrees with the exact
closed-form DF, boundary term included, at every energy (see the validation
summary below).

### Osipkov–Merritt anisotropy

Per-component radial anisotropy uses the augmented-density device of
{cite:t}`Merritt1985`: replacing $\rho_j$ by

```{math}
:label: om-augmented
\rho_{Q,j}(r) \;=\; \left(1 + \frac{r^2}{r_{a,j}^2}\right)\rho_j(r)
```

[↗ model card](#card-om-augmented)

in {eq}`eddington-formula` yields $f_j(Q)$ with
$Q = E - J^2/2r_{a,j}^2$, i.e. the Osipkov–Merritt anisotropy profile
$\beta_j(r) = r^2/(r^2 + r_{a,j}^2)$. Each component carries its own
$r_{a,j}$ (`inf` = isotropic). The sampled anisotropy realizes the
target profile: max $|\beta_{\rm sampled} - r^2/(r^2+r_a^2)| = 0.028$
(4 seeds × 20k stars, gate 0.05).


```{figure} ../figures/engine_b_mix.webp
:label: fig-engine-b-mix
:width: 100%

The density-defined route, measured (seed 32, $3\times10^5$ stars): a
Plummer halo (60%) + EFF $\gamma{=}5$ core (40%) in ONE shared potential.
Left: sampled per-component densities riding the prescribed curves through
the crossover. Right: the same well, two different dispersion profiles —
the halo component is HOTTER at small $r$ (its wide-orbit stars pass through
the core), a pure shared-$\Psi$ Eddington effect; the theory oracle reads
$Q_1 = Q_2 = 0.500$. Regenerate: `python -m laboratory.icviz --only
engine-b-mix`.
```

## Derived domains (the model decides, never the code)

A component's radial extent is part of the prescribed model, so the
cluster truncation radius $r_t$ is **derived**, with the rule that set
it stored as provenance:

1. **Component extents:** Plummer is infinite; EFF and King end at
   their own $r_t$.
2. **Cluster edge = max finite extent.** If any component is finite,
   $r_t$ is the largest finite extent (provenance records the rule and
   candidate profiles independently of their dynamic radii).
3. **All-infinite mixes** (e.g. pure Plummer): $r_t$ is the radius
   enclosing $f_{\rm enc} = 0.995$ (configurable) of the summed
   analytic mass, found by a fixed 80-step bisection.
4. **Explicit `r_t=` override wins** — *except* that an override which
   would re-truncate a King component below its natural edge raises a
   `ValueError`: a King model's lowered-Maxwellian edge is prescribed
   physics, never silently cut.

Per-component truncated-mass fractions $M_j(<r_t)/M_j(\infty)$ are
stored as diagnostics, so a "too small $r_t$" cannot hide.

## The realizability gate: $f_j \ge 0$ or refuse

Eddington inversion is the *unique* candidate ergodic (or OM) DF for a
density in a potential. If that candidate is negative anywhere, **the
prescribed component has no nonnegative DF within the chosen ergodic or OM
family in this shared potential** — typically a too-shallow component in a concentrated
companion's potential. Engine B treats this as physics:

- Every build computes and stores the margin
  $f_{\min,j} = \min_{\rm nodes}\,(F_j + |I - I_{\rm coarse}|)/\max F_j$ per
  component: the DF at its nodes, credited with its own quadrature error.
- Public construction requires a finite DF resolved to `DF_RTOL` and
  $f_{\min,j} \ge 0$: negative beyond its own quadrature error is genuine
  negativity, not discretization. A failed gate raises an error naming the component
  and the remedy ("density too
  shallow to be supported in this shared potential — steepen it, raise
  its mass fraction, or raise `r_a_j`").
- The gate remains active under `jax.jit` and forward/reverse AD.
  Concrete low-level checks raise `ValueError`; runtime checks raise a
  JAX/Equinox error. The low-level traced `build_engine_b_state` path retains
  raw failed diagnostics for inspection without returning a public model.
- The raw DF and its margin remain available for inspection. Nothing is
  clipped: a clipped DF would integrate back to a different density from the
  one prescribed.

This is not a corner case. The originally drafted halo+core example
($a_{\rm EFF} = 0.4$ inside a Plummer halo) is genuinely unrealizable
($f_{\min} = -0.32$): the halo's DF fails first at its most bound energy,
$E = \Psi_0$, because a compact core deepens the central well until the halo's
density barely rises across it and $\mathrm{d}^2\rho_{\rm halo}/\mathrm{d}\Psi^2$
turns negative there. $f_{\rm halo}(\Psi_0)$ crosses zero at
$a_{\rm EFF} = 0.6475$ pc (bisected, 2026-12-10). The former tabulated DF placed
the flip between 0.65 and 0.68 pc, because its error at the central energy was
about $10^{-2}$ of $\max F$. See the [worked example](two-component.md) for the
full story.

## What the DF can and cannot represent

The Eddington pair $(\rho_j, f_j)$ represents
$\rho_{Q,j}(\Psi) - \rho_{Q,j}(0)$: any **constant edge offset is
invisible to an ergodic DF**. A hard-truncated prescribed density has
$\rho_j(r_t) > 0$, and no $f(E)$ can carry that offset; with OM
anisotropy the unrepresentable offset is amplified by the augmentation
factor $1 + r_t^2/r_a^2$. The consequence is a small, *predictable*
deficit between the DF-reconstructed density
$\rho_{{\rm DF},j} = 4\pi\int w^2 f_j\,\mathrm{d}w / (1+r^2/r_a^2)$
and the prescribed $\rho_j$ near the edge. The DF reproduces exactly the part it
can represent: inside each component's half-mass radius
$\max|\rho_{Q,{\rm DF}}/(\rho_{Q,{\rm presc}} - \rho_{Q,{\rm presc}}(\Psi_e)) - 1|
= 5.8\times10^{-10}$ (isotropic halo), $4.7\times10^{-10}$ (OM halo) and
$3.1\times10^{-10}$ (core), against a $10^{-8}$ gate. The former tabulated
DF reached $1.06\times10^{-3}$.

## Hybrid sampling and the predict-the-offset $Q_j$

`sample_cluster` for an Engine B model is a **hybrid**: positions come
from the prescribed $\rho_j$ (per-component inverse-CDF on
$M_j(<r)$), speeds by the exact inverse of the component's speed
distribution at the star's $\Psi(r_i)$, directions from the OM stretched split at the star's
component $r_{a,j}$, and the velocity scale from the *actual sampled
mass* $\sum_i m_i$ (never an independent input total — energies must
use the realized cluster mass). There is **no external virial
rescale**.

Because of the edge-offset physics above, a hard-truncated component's
sampled $Q_j$ plateaus slightly below 0.5 — and Engine B *predicts*
the plateau with an exact-quadrature hybrid expectation (prescribed-ρ
weights × DF speed moments × prescribed-total Clausius field):
predicted $Q_{\rm halo} = 0.4946$, sampled $0.4935 \pm 0.0013$ over 18
seeds — verified truncation-edge physics, gated against the
prediction. The pure-DF theory oracle (`component_virial_ratios`,
which weights by $\rho_{\rm DF}$ — the density the DF actually
represents) reads $Q_j = 0.5$ to its quadrature tolerance, as the
steady-state identity demands. Do **not** rescale Engine B output to
"fix" the plateau.

## King density derivatives

The King branch obtains its potential derivative from the integrated Poisson
identity. Let $\xi=r/r_c$ be radius in units of the King core radius $r_c$,
$\psi$ the dimensionless King relative potential, $\hat\rho(\psi)$ its density
function, and $\hat\rho_0$ the central density value. Then

```{math}
:label: king-poisson-identity
\frac{\mathrm{d}\psi}{\mathrm{d}\xi}
= -\frac{9}{\hat\rho_0}\,\xi^{-2}
\int_0^\xi \hat\rho(\psi(s))s^2\,\mathrm{d}s.
```

[↗ model card](#card-king-poisson-identity)

The King solution carries $W$ and $\mathrm{d}W/\mathrm{d}\xi$ as states of its
own ODE, and $\mathrm{d}\rho/\mathrm{d}W$, $\mathrm{d}^2\rho/\mathrm{d}W^2$ are
closed forms of the lowered Maxwellian, so the second density derivative the
Eddington inversion needs is exact: no potential is differentiated
numerically. Near the centre, where the Poisson form of $W_{yy}$
($y = \xi^2$) cancels, the identity above in integrated form is taken by
Gauss–Legendre.

## Check yourself

:::{dropdown} 1. Why is the halo hotter in the core?
In {numref}`fig-engine-b-mix` both components share one $\Psi(r)$, yet
$\sigma_{r,\rm halo}(0) > \sigma_{r,\rm core}(0)$. Explain via the
Eddington construction: a shallower $\rho_j(\Psi)$ requires a hotter
$f_j(E)$ to be self-consistent in the same well — the halo's stars seen at
small $r$ are passing through on wide, energetic orbits.
:::

:::{dropdown} 2. Make the gate refuse
Rebuild the mix with the EFF core shrunk to $a = 0.4$. The Eddington
candidate DF for the halo goes genuinely negative
($f_{\min} = -0.32$, at the most bound energy $E = \Psi_0$) and construction
raises with the physics named — see [](two-component.md) for why, and where the
realizable boundary sits ($a = 0.6475$ pc).
:::


## Validation summary

All anchors from `scripts/validate_multicomponent_eddington.py`
(10/10 PASS, 2026-12-10); the full evidence page is at
[](../../50-validation/engine-b-eddington.md).

```{list-table} Engine B measured anchors (2026-12-10, continuous potential and certified DFs).
:header-rows: 1

* - Check
  - Measured
  - Gate
* - King A-vs-B radial KS distance (two independent engines, $N=2\times 10^4$)
  - $1\times 10^{-4}$
  - $< 0.02$
* - King A-vs-B max $|\sigma_B/\sigma_A - 1|$ (interior bins)
  - $< 5\times 10^{-5}$
  - $< 0.02$
* - Plummer $f(E)$ vs exact truncated closed form, all $0 \le E \le \Psi_0$
  - $4.2\times 10^{-10}$
  - $< 10^{-9}$
* - Halo+core theory $Q_j$ (DF-weighted oracle), max $|Q_j - 0.5|$
  - $2.8\times 10^{-11}$
  - $< 10^{-8}$
* - Halo+core sampled global $Q$ ($N=3\times 10^4$, unscaled)
  - $0.4967$
  - $0.5 \pm 0.02$
* - Hard-truncated halo $Q_j$ vs hybrid prediction
  - sampled $0.4935 \pm 0.0013$ vs predicted $0.4946$
  - $|\Delta| < 4\,{\rm sem}$
* - OM $\beta(r)$ realization (max deviation)
  - $0.0212$
  - $< 0.05$
* - DF-density fidelity, interior (isotropic halo / OM halo / core)
  - $5.8\times 10^{-10}$ / $4.7\times 10^{-10}$ / $3.1\times 10^{-10}$
  - $< 10^{-8}$
* - AD-vs-FD gradients ($r_h$, mass-fraction $t$, $r_{a}$)
  - $6.6\times 10^{-9}$ / $1.9\times 10^{-10}$ / $2.0\times 10^{-8}$
  - $< 10^{-5}$
```

The King anchor deserves emphasis: a single King component is the only
configuration both engines describe *identically* (Engine A at $g=1$;
Engine B from the King density), through entirely disjoint numerics
(coupled ODE + lowered-DF sampling vs. shared Poisson solve +
Eddington inversion). Their agreement at the $10^{-4}$ level is the
cross-engine trust statement for the whole
`MultiComponentCluster` design.

## Differentiability

The build is differentiable in the profile parameters (e.g. halo
$r_h$), the mass fractions (via a reparametrized scalar), and the
$r_{a,j}$ — AD matches central finite differences to $\le 2.0\times 10^{-8}$
(table above), the finite-difference truncation level at step $10^{-4}x$. The derived truncation radius carries gradients through the maximum finite
extent, or through the enclosed-mass constraint when all profiles are infinite.
At a tie between maximal finite extents, the maximum is not smooth. Explicit
King-edge override validation requires concrete radii. The quoted derivative
checks hold the King component's internal ODE solution fixed. Separate
[population-moment checks](../../50-validation/engine-b-eddington.md#population-moment-gradients)
include the full King concentration-to-moment chain at $W_0=5$.

:::{admonition} Honest limitations (current state, fixes tracked)
:class: warning
- **`rescale_j` is Engine-A-only.** Calling it on an Engine B model
  raises a `ValueError`, and Engine-A-only internal fields raise an
  informative `AttributeError` on Engine B models. Shared accessors —
  `total_density()`, `is_aniso` — dispatch correctly on both engines,
  with one fine point: in a *traced* anisotropic Engine B build the
  static `is_aniso` flag cannot follow a traced $r_{a,j}$ and defaults
  to `False` (`engine_b.r_a_j` carries the truth); concrete builds are
  fully correct.
- **Speed draws cost about $36\,\mu$s per star.** Each is the exact inverse
  of the star's speed distribution, a certified root solve; there is no
  precomputed speed table, by design, since a table would reintroduce an
  interpolation error the draw does not have.
:::

## Implementation, validation & references

- **In code:** the shared potential is `SharedPoissonSolution` in
  `src/progenax/profiles/shared_poisson.py`, the ergodic/OM DF is
  `EddingtonDF` in `src/progenax/kinematics/eddington_df.py`, and the
  Engine-B constructor is `MultiComponentCluster.from_density_profiles`
  in `src/progenax/cluster/multicomponent.py`. See the
  [cluster API](../../30-api/cluster.md).
- **Validated in:** [Engine B (Eddington)](../../50-validation/engine-b-eddington.md)
  — the 10-anchor close-out (A-vs-B trust anchor, exact truncated-Plummer $f(E)$,
  realizability, OM $\beta(r)$, AD-vs-FD gradients) summarised above.
- **Primary sources:** Eddington inversion is standard ergodic-DF
  machinery; the augmented-density Osipkov–Merritt construction is
  {cite:t}`Merritt1985`. The density components are
  [Plummer](../spatial-profiles/plummer.md) {cite:p}`Plummer1911`,
  [EFF](../spatial-profiles/eff.md) {cite:p}`ElsonFallFreeman1987`, and
  [King](../spatial-profiles/king.md) {cite:p}`King1966`; the DF-defined
  counterpart is the {cite:t}`Gieles2015` family
  ([Engine A](../spatial-profiles/lowered-model-family.md)). Full notes
  in the [bibliography](../../99-bibliography/per-paper/merritt-1985.md).
