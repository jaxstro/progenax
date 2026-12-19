---
title: Multi-component Eddington equilibria (Engine B)
description: "Validation suite for MultiComponentCluster.from_density_profiles: Plummer/EFF/King density components in one shared self-consistent potential, per-component DFs by Eddington inversion (optionally Osipkov-Merritt), cross-validated against Engine A and analytic DF oracles."
---
# Multi-component Eddington equilibria (Engine B)

**Engine B** (`MultiComponentCluster.from_density_profiles`) builds Plummer, EFF,
and King **density** components into one continuous shared potential (an
error-controlled Poisson solve with dense output; the King component keeps its own
profile ODE), inverts each component's DF in that shared $\Psi$ into a certified
smooth representation (`EddingtonDF`, optionally Osipkov-Merritt per component,
$r_{a,j}$), and samples component positions and velocities
with **no external virial rescale**. Hard truncation introduces the edge
approximation quantified below; an all-Plummer cluster built with `r_t=jnp.inf`
has no edge and is an exact equilibrium (see
[the untruncated domain](#engine-b-untruncated)). It complements
[Engine A](multimass-equilibrium.md) (DF-defined lowered-isothermal/LIMEPY): A
starts from a DF family, B from prescribed densities — and the two engines must
agree where they overlap. Test file:
`tests/validation/test_engine_b_physics.py` (**6 tests**; plus the `TestEngineB`
unit suite in `tests/unit/cluster/test_multicomponent.py`); figures + PASS/FAIL
gate: `scripts/validate_multicomponent_eddington.py`.

## What is verified

Each row maps to assertions in `test_engine_b_physics.py`; the **Measured**
column is the standalone validation run on the continuous potential and certified
DFs (2026-12-10, **ALL PASS**, 10/10 gates, float64). The interior-density row is
from `test_df_density_fidelity_interior` (same date). The headline mix is a
Plummer halo ($r_h=2$ pc, 60% of the mass) + EFF $\gamma=5$ core ($a=0.8$ pc,
$r_t=9$ pc, 40%).

```{list-table}
:header-rows: 1

* - Check
  - Measured
  - Gate
* - King A-vs-B radial KS distance ($N=2\times10^4$, same seed)
  - $1\times10^{-4}$
  - $< 0.02$
* - King A-vs-B max $|\sigma_B/\sigma_A - 1|$ (interior bins)
  - $< 5\times10^{-5}$
  - $< 0.02$
* - Plummer $f(E)$ vs exact truncated closed form ($r_t=100a$, all $0 \le E \le \Psi_0$)
  - $4.2\times10^{-10}$
  - $< 10^{-9}$
* - Headline theory $Q_j$ (DF-weighted oracle), max $|Q_j - 0.5|$
  - $2.8\times10^{-11}$
  - $< 10^{-8}$
* - Headline sampled global $Q$ ($N=30$k, unscaled)
  - $0.4967$
  - $0.5 \pm 0.02$
* - Headline predicted hybrid $Q_j$
  - $[0.4946,\,0.4983]$
  - (the prediction)
* - Headline sampled $Q_j$ (18 seeds $\times$ 16k)
  - $[0.4935 \pm 0.0013,\,0.5002 \pm 0.0019]$; max $|\Delta|/{\rm sem} = 1.02$
  - $< 4$
* - OM max $|\beta_{\rm sampled} - r^2/(r^2+r_a^2)|$ (4 seeds $\times$ 20k, 8 bins)
  - $0.0212$
  - $< 0.05$
* - DF-density fidelity (truncation-consistent, $r < r_{h,j}$)
  - $5.8\times10^{-10}$ (isotropic halo) / $4.7\times10^{-10}$ (OM halo) / $3.1\times10^{-10}$ (core)
  - $< 10^{-8}$ (test gate)
* - Gradients AD-vs-FD: halo $r_h$ / mass-fraction $t$ / $r_{a,j}[0]$
  - $6.55\times10^{-9}$ / $1.93\times10^{-10}$ / $1.97\times10^{-8}$
  - $< 10^{-5}$ each
```

The King A-vs-B anchor is *the* trust anchor: the same physical model
($W_0=5$, $r_c=1$ pc) built by two **independent** engines — A's
lowered-isothermal DF + coupled Poisson ODE vs B's prescribed King density +
shared Poisson solve + Eddington inversion — agrees in the sampled radial CDF
(KS $1\times10^{-4}$) and dispersion profile (max dev $< 5\times10^{-5}$). The exact-quadrature
$Q_j$ oracle alone is *necessary, not sufficient* ($2T_j + W_j = 0$ holds for
any positive $f$ in a consistent $(\Psi, d\Psi/dr)$ pair); the cross-engine and
closed-form-DF anchors carry the inversion-correctness burden.

## Figure

:::{figure} figures/engine_b_eddington.png
:label: val-engine-b
:width: 100%

**Engine B validation summary** (`scripts/validate_multicomponent_eddington.py`,
ALL PASS). **(a)** King A-vs-B $\sigma_{1d}(r)$ overlay: the two independent
engines coincide bin by bin (max dev $< 5\times10^{-5}$). **(b)** Plummer
ergodic DF at $r_t=100a$: the Eddington $f(E)$ on the exact truncated closed
form (log–log; the untruncated $E^{7/2}$ law shown for reference), with a
residual inset showing $\le 4.2\times10^{-10}$ against the closed form at every
energy. **(c)** DF fidelity: $\rho_{{\rm DF},j}$ reconstructed from each
component's Eddington DF integrates back to the prescribed
$\rho_{{\rm presc},j} - \rho_j({\rm edge})$
(truncation-consistent form), halo and core. **(d)** Osipkov-Merritt: sampled
$\beta_{\rm halo}(r)$ tracks $r^2/(r^2+r_a^2)$ for $r_a = 3$ pc (max dev
$0.0212$). **(e)** Per-component virial summary — theory oracle, predicted
hybrid expectation, and sampled $Q_j$ (18 seeds $\pm$ sem): the sampled values
sit on the *prediction*, not on idealized 0.5 (see below).
:::

## Physical interpretation

1. **The oracle is the exact DF of the truncated model.** A truncated model
   cannot obey the untruncated $E^{7/2}$ law: with the zero point
   $\Psi = \Phi(r_t) - \Phi$ the energies shift by $c = M/\sqrt{r_t^2+a^2}$
   ($G=1$). The DF is therefore tested on the **exact closed form including
   the boundary term** for the truncated density $\rho=k(\Psi+c)^5$, where $k$
   fixes its normalization and $b=E+c$:

   ```{math}
   f(E) = \frac{20k\left(2b^3\sqrt{E}-2b^2E^{3/2}
   +\frac65 bE^{5/2}-\frac27 E^{7/2}\right)+5kc^4/\sqrt{E}}
   {\sqrt8\,\pi^2}.
   ```

   The test is end to end (the potential is the solved one, not the analytic
   one) and covers every energy $0 \le E \le \Psi_0$, boundary term
   included. The potential zero point is part of the oracle definition.
2. **The chosen ergodic/OM family need not realize a prescribed density mix.** The
   plan's drafted EFF core $a=0.4$ in the Plummer-halo shared potential has a
   *genuinely negative* halo Eddington DF ($\min F/\max F = -0.32$, at the
   most bound energy $E = \Psi_0$, with the DF resolved to $2\times10^{-10}$).
   The $f_j \ge 0$ realizability gate refuses such builds, naming the
   component, its $f_{\min}$, and a remedy; $f_{\rm halo}(\Psi_0)$ crosses zero
   at $a = 0.6475$ pc (bisected, 2026-12-10; the former table put the flip
   between 0.65 and 0.68 pc). The headline therefore uses $a = 0.8$.
   Realizability is physics, not a numerical nuisance.
3. **The hybrid-sampling $Q_j$ plateau is predicted physics, not bias.**
   Engine B samples a *hybrid*: positions from the prescribed $\rho_j$, speeds
   from $f_j$. A hard-truncated component has $\rho(r_t) > 0$ — an edge offset
   no ergodic $f(E)$ can carry (the Eddington pair represents
   $\rho(\Psi) - \rho(0)$) — so the truncated halo's sampled $Q_j$ plateaus
   *below* 0.5. The exact-quadrature hybrid expectation predicts $0.4946$; the
   18-seed $\times$ 16k run in the script measured $0.4935 \pm 0.0013$
   ($0.8\sigma$ from the prediction), and the core $0.5002 \pm 0.0019$
   against $0.4983$ ($1.0\sigma$). The SEM is the sample standard deviation
   over seeds divided by $\sqrt{18}$. The physics test runs a faster 3-seed
   check gated at $0.012$ ($3\sigma$ of its mean).
   The gate is against the **prediction**, never a tuned offset.

### King density derivatives

The King solution carries $W$ and $\mathrm{d}W/\mathrm{d}\xi$ as ODE states and
the lowered-Maxwellian density derivatives are closed forms, so the second density
derivative the Eddington inversion needs is exact; near the centre the integrated
Poisson identity replaces the cancelling Poisson form. The
[theory page](../10-theory/populations/eddington-engine.md#king-poisson-identity)
gives the identity and conventions.

## Differentiability

The full Engine B build (`build_engine_b_state`) is differentiable: AD matches
central FD through the shared Poisson solve + Eddington inversion in the halo
scale $r_h$ ($6.55\times10^{-9}$), the mass fraction $t$
($1.93\times10^{-10}$), and the per-component anisotropy radius $r_{a,j}$
($1.97\times10^{-8}$) — inside the $10^{-5}$ gate, at the central-difference
truncation level for step $10^{-4}x$. These checks hold the King component's internal profile solve fixed. The derived
cluster radius carries derivatives through the largest finite component extent,
or through the enclosed-mass constraint for all-infinite profiles. A switch
between equally large finite extents is not a smooth parameter point. Explicit
overrides involving a King component require concrete values for edge validation.

## Population-moment gradients

`estimate_population_moments` integrates mean mass and squared radius over the
component population and radial CDF. For mean squared speed, it integrates each
component's prescribed density times the DF's exact second speed moment at the
local potential, with the Osipkov–Merritt directions averaged analytically, by
adaptive Gauss–Kronrod over the component's extent. The correlation between component
assignment and sampled total stellar mass is included. Engine B moments are
deterministic; random keys and integration draw counts do not change them.

:::{note} Checked configuration and limits
*These figures were measured on the former tabulated DF (2026-12-09) and are to
be re-measured on the continuous build.* The Plummer halo/EFF core above passes the 0.3% numerical criterion in both
isotropic and anisotropic configurations (halo anisotropy radius 3 pc, isotropic
core). At default constructor resolution, the largest discrepancy is 0.000786%
across the three profile-parameter derivatives and the finite halo-anisotropy
radius derivative. The target population is 100,000 stars and calculations use
float64. The reference integrates conditional DF moments against the prescribed
density on a finer radial grid; it shares the potential and inversion code.

Single-component checks additionally cover the EFF outer slope at $\gamma=5$
and King concentration at $W_0=5$, through the complete profile construction.
Squared-radius and squared-speed derivatives pass the same 0.3% criterion at
two finite-difference steps; the largest discrepancy is 0.118%. Forward and
reverse AD agree within $10^{-10}$ relative tolerance. Length-scaling identities
also pass for Plummer, EFF, King and a three-component Plummer model.

These comparisons do not establish arbitrary-profile population gradients,
higher derivatives or general user-defined observables. The separate physics
anchors above assess the inversion itself.
:::

Catalogue sampling draws each speed by the exact inverse of the star's speed
distribution: the energy panel is chosen by its mass, then the in-panel
cumulative distribution in $\phi$ ($E = E_a + (E_c - E_a)\sin^2\phi$) is
inverted by a certified root solve, in checkpointed batches of 32 stars (about
$36\,\mu$s per star). The population moments are the DF's exact moments of
that same distribution (`EddingtonDF.speed_moments`), so the sampler and its
expectation agree to the DF's certified accuracy, with no shared table.

(engine-b-untruncated)=
## The untruncated domain ($r_t = \infty$)

A sharply truncated density with $\rho(r_t) > 0$ has no non-negative DF behind
its outer part. For components whose density falls faster than $r^{-4}$ (the
Plummer family), `from_density_profiles(..., r_t=jnp.inf)` removes the edge:

- **Potential.** The shared solve runs in $z = r_s/r$ from $z = 0$ ($r = \infty$)
  to $z = 1$ and carries the tails $T_m = 4\pi\int_r^\infty \rho s^2\,ds$ and
  $T_n = 4\pi\int_r^\infty\rho s\,ds$, so $\Psi = M/r + T_n$ and
  $M = m_{\rm tot} - T_m$ are sums of non-negative terms with no cancellation at
  large $r$. The inverse $r(\Psi)$ is solved in
  $s = r_s/\sqrt{r_s^2 + r^2}$, regular at the centre and at infinity.
- **DF.** Every edge energy is $0$ and the boundary term vanishes
  ($\rho_Q \propto \Psi^3$ for an Osipkov–Merritt Plummer), so $f \to 0$ at
  escape. The Eddington integrand is analytic at both ends, and it is integrated
  by 48-point Gauss–Legendre quadrature, with the 24-point rule as the error estimate.
- **Draws and radial integrals** run in $t = r/(r + r_s)$ on $[0, 1]$.

Measured 2026-12-19 (`tests/unit/profiles/test_shared_poisson.py`,
`tests/unit/kinematics/test_eddington_df.py`). For one Plummer, $\Psi$, $M$ and
$r(\Psi)$ match the closed forms to $4\times10^{-11}$ from $10^{-4}a$ to $10^8 a$
(down to $\Psi = 10^{-30}$). $\sqrt{\mathcal E}f$ matches the closed-form DF to
$2.5\times10^{-10}$ for $r_a = 2a$ and $0.8a$, and isotropically to
$10^{-9}$ of its maximum. $\rho_{\rm DF} = \rho$ to $2\times10^{-10}$ out to
$10^4 a$. For an Osipkov–Merritt Plummer halo ($r_h = 2$ pc, $r_a = 3$ pc) with an
isotropic Plummer core ($a = 0.8$ pc), $\Psi$ matches the analytic sum to
$9\times10^{-11}$, and each $\rho_{\rm DF} = \rho$ to $5.5\times10^{-10}$ out to
$10^5$ pc. The virial ratios are $1/2$ to $3\times10^{-11}$, and the radii of
$3\times10^4$ sampled stars pass Kolmogorov–Smirnov tests ($p = 0.58$, $0.92$).
$\partial(\sqrt{\mathcal E}f)/\partial a$ by forward mode matches the closed form
to $4\times10^{-9}$. $\langle r^2\rangle$ diverges for an untruncated Plummer,
so `component_r2` refuses on this domain.

## How to run

```bash
# physics tests (6 validation tests; the unit suite covers realizability + extraction pins)
JAX_ENABLE_X64=true PYTHONPATH=src .venv/bin/pytest tests/validation/test_engine_b_physics.py -q
pytest tests/unit/cluster/test_multicomponent.py -q

# regenerate the 5-panel figure with the PASS/FAIL table
env -u VIRTUAL_ENV uv run --no-sync python scripts/validate_multicomponent_eddington.py
```

## What this suite does *not* test

- **No N-body stationarity test of the assembled ICs.** The retained virial,
  cross-engine and DF-moment checks constrain selected continuum/numerical
  properties. They do not establish dynamical stationarity of every finite
  hybrid realization.
- **The hard-truncation edge approximation is quantified, not eliminated** (for
  truncated components; the untruncated Plummer domain has no edge) — a
  hard-truncated prescribed density is only approximately stationary at the
  edge ($\rho(r_t)>0$ cannot be carried by any ergodic $f(E)$); the sampled
  global-$Q$ gate is $0.02$ (not $0.002$) for this reason, and the
  per-component sampled $Q_j$ is gated on the hybrid prediction.
- **Broader population-gradient coverage remains open** — passing the retained
  halo/core cases does not certify the entire input domain.

## References

Eddington inversion and the $f \propto E^{7/2}$ Plummer DF: Binney & Tremaine
(2008); the King model is {cite:t}`King1966`, the EFF profile
{cite:t}`ElsonFallFreeman1987`. Engine A (the DF-defined family it cross-validates against)
is documented at [](multimass-equilibrium.md); the lowered-model-family
roadmap at [](../10-theory/spatial-profiles/lowered-model-family.md).
This validation backs the Phase-2 Engine-B close-out.
