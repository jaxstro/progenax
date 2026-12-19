---
title: Cross-engine agreement (B1)
description: "One King model built two ways: from its lowered-isothermal distribution function with the Poisson equation, and from its prescribed density by Eddington inversion. They agree on the tidal radius, enclosed mass, density, velocity dispersion, distribution function and virial ratio to at most 3.4 parts in ten billion, inside the one part in a billion to which each is solved, and samples from each pass Kolmogorov-Smirnov and chi-squared tests against their own analytic profiles."
---

# Cross-engine agreement (B1)

progenax builds multi-component equilibria two genuinely different ways, and the
first demo checks that they describe the *same physical cluster*.

- **Engine A** (`MultiComponentCluster.from_components`) starts from a
  **distribution function**: the lowered-isothermal / LIMEPY family
  {cite:p}`Gieles2015`. The density is whatever that DF produces in its own
  self-consistent potential, found by integrating the coupled Poisson ODE.
- **Engine B** (`MultiComponentCluster.from_density_profiles`) starts from a
  **prescribed density** (here a `KingProfile`), solves Poisson's equation for the
  shared potential as one error-controlled ODE solution (relative tolerance
  $10^{-10}$), and recovers the DF by **Eddington inversion**, stored as
  piecewise Chebyshev series whose nested-rule error estimate is below a relative
  $10^{-9}$.

If both engines are correct, the King model ($W_0=5$, $g=1$, $r_c=1$ pc) built either
way must sample the same radial profile, the same dispersion profile, and the
same energy distribution. The DF-to-density and density-to-DF routes provide a useful consistency
check, but are not independent of every input: Engine B starts from the
ODE-defined `KingProfile`, and both routes use shared numerical helpers.

## The two constructions

**Engine A — the lowered-isothermal DF.** For a single mass component with
truncation order $g$, the DF is a lowered (energy-shifted) Maxwellian
({cite:t}`Gieles2015`, eq. 2),

```{math}
:label: b1-lowered-df
f(E) \;\propto\; E_g\!\left(\frac{E}{s^2}\right),
\qquad
E_g(x) = \begin{cases}e^x,&g=0,\\e^xP(g,x),&g>0,\end{cases}
\qquad x>0,\quad 0\ \text{for }x\le0,
```

with $E = \Psi(r) - \tfrac12 v^2$ the (positive, bound) relative energy, $s$ the
velocity scale, and $P(g,x)=\gamma(g,x)/\Gamma(g)$ the regularized lower
incomplete gamma. The index is **$g$ itself** (the density uses $g+\tfrac32$).
The single parameter $g$ slides continuously between classical models —
$g=0$ Woolley, **$g=1$ King**, $g=2$ Wilson — and at $g=1$ the lowered
exponential collapses to $E_1(x) = e^x - 1$, the textbook King DF. The density
$\hat\rho(\Psi)=\int f\,d^3v$ closes Poisson's equation, solved as a coupled ODE
in $(\Psi, d\Psi/dr)$ — full derivation on the
[lowered-model-family](../10-theory/spatial-profiles/lowered-model-family.md)
page.

**Engine B — Eddington inversion.** Given the *same* King density as a
prescribed shape, the shared potential $\Psi(r)$ follows from Poisson's equation,
solved as one error-controlled ODE, and the ergodic DF is recovered by the
Eddington formula ({cite:t}`BinneyTremaine2008`, eq. 4.46b),

```{math}
:label: b1-eddington
f(E) = \frac{1}{\sqrt8\,\pi^2}
\left[\int_0^{E}\frac{d^2\rho}{d\Psi^2}\,\frac{d\Psi}{\sqrt{E-\Psi}}
      + \frac{1}{\sqrt E}\left.\frac{d\rho}{d\Psi}\right|_{\Psi=0}\right].
```

The two routes invert each other in principle — A maps DF$\to$density, B maps
density$\to$DF — so agreement is a true round-trip cross-validation.

## Inputs and assumptions

This demo **fits nothing**. It builds one King model two ways and compares them.

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b1-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $W_0$, $g$, $r_c$
  - the King model both engines build
  - known / fixed (5, 1, 1 pc; $r_t = 10.697$ pc)
* - $\alpha_j, w_j, m_j$
  - a single mass component, so the engines compare like for like
  - known / fixed
* - $N$
  - stars drawn from each engine for the sampling tests
  - $2\times10^4$ (Engine A key 0; Engine B key 1, and key 0 for the star-by-star comparison)
```

## What is compared, and the gates

Each engine is solved to a requested accuracy: Engine A's Poisson ODE and Engine
B's potential to a relative tolerance of $10^{-10}$, Engine B's DF and its virial
integrals to $10^{-9}$. Two correct engines must agree to the loosest of these,
$10^{-9}$, and that is the gate for every analytic comparison below. The density,
dispersion and DF are compared in units of their central values: all three
vanish at $r_t$, so a difference taken relative to the local value near the edge
would only measure the $10^{-11}$ difference in $r_t$ amplified by
$r_t/(r_t-r)$.

The DFs are compared on the dimensionless energy $\hat E=(W_0/\Psi_0)E$, on which
Engine A's King DF is $e^{\hat E}-1$, each normalized at the centre
($\hat E = W_0$).

The samples are tested against each engine's own analytic profiles: a
one-sample Kolmogorov–Smirnov test of the radii against $M(<r)/M$, and a
$\chi^2$ test of the mean $v^2$ in 10 equal-count radial bins against
$3\sigma_{1\rm D}^2$ averaged over the same stars, with the standard error of each
bin's mean from the sample. Each test must give $p>0.01$.

## Result (2026-12-18)

Measured 2026-12-18 (CPU, float64, wall $\approx 40$ s; Progenax daac0b6c, run
from `scripts/demo_cross_engine.py`, ALL PASS).

```{list-table} Analytic agreement of the two engines (gate $\le 10^{-9}$)
:header-rows: 1
:label: tbl-b1-analytic

* - quantity
  - largest difference
* - tidal radius $r_t$ (relative)
  - $9.1\times10^{-12}$
* - enclosed mass fraction $M(<r)/M$
  - $1.6\times10^{-10}$
* - density $\rho(r)/\rho_0$, $0.02$–$0.98\,r_t$
  - $2.0\times10^{-11}$
* - dispersion $\sigma_{1\rm D}(r)/\sigma_0$, $0.02$–$0.98\,r_t$
  - $3.4\times10^{-10}$
* - DF $f(\hat E)/f(W_0)$
  - $4.5\times10^{-11}$
* - virial ratio $|Q-\tfrac12|$, Engine A / Engine B
  - $9.4\times10^{-12}$ / $5.0\times10^{-11}$
```

```{list-table} Sampling tests ($N=2\times10^4$ per engine, gate $p>0.01$)
:header-rows: 1
:label: tbl-b1-sampling

* - test
  - Engine A
  - Engine B
* - radii against $M(<r)/M$ (Kolmogorov–Smirnov)
  - $p=0.19$
  - $p=0.52$
* - $\langle v^2\rangle$ in 10 bins against $3\sigma_{1\rm D}^2$ ($\chi^2_{10}$)
  - $3.5$, $p=0.97$
  - $19.3$, $p=0.04$
```

Drawn with the same random numbers, the two engines place every star at the same
radius to $4.9\times10^{-9}$ and give it the same $v^2$ to $8.7\times10^{-8}$:
the two samplers invert the same distributions.

The June 2026 version of this page reported a 5% disagreement in $f(E)$. That
was the old tabulated Eddington inversion, rebuilt on 2026-12-10; the
disagreement is now $4.5\times10^{-11}$.

```{note}
The virial check $Q = 1/2$ is **necessary but not sufficient**: the Clausius
identity $2T + W = 0$ holds for any positive DF in a consistent potential, so it
tests self-consistency, not the inversion. The DF, dispersion and sampling
comparisons carry the cross-validation.
```

## Figure

:::{figure} figures/cross_engine.png
:label: sci-cross-engine
:width: 100%

**Two constructions of one King model** (`scripts/demo_cross_engine.py`, ALL
PASS). **(a)** $\rho(r)/\rho_0$ from Engine A (DF and Poisson ODE) and Engine B
(prescribed density), with their difference in units of $\rho_0$, at most
$2\times10^{-11}$. **(b)** $\sigma_{1\rm D}(r)$ from Engine A's closed form and
Engine B's DF moment, with the sampled dispersions in 10 bins of each engine's
$2\times10^4$ stars; the two curves differ by at most $3.4\times10^{-10}$ of
$\sigma_0$. **(c)** The DFs on $\hat E=(W_0/\Psi_0)E$, normalized at the centre;
they differ by at most $4.5\times10^{-11}$.
:::

## Caveats

```{warning}
- **Not fully independent.** Engine B inverts the density of the ODE-defined
  `KingProfile`, and both engines share numerical helpers; the comparison tests
  the DF-to-density and density-to-DF routes against each other, not against an
  outside code.
- **One model.** One concentration ($W_0=5$), one component. Other
  concentrations and multimass mixtures are covered by the
  [Engine B validation suite](../50-validation/engine-b-eddington.md).
- **One draw per engine.** The sampling tests are single draws; Engine B's
  $\chi^2$ at $p=0.04$ is within what one draw in 25 gives by chance.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_cross_engine.py
```

## References

The lowered-isothermal / LIMEPY family is {cite:t}`Gieles2015`; the King model
{cite:t}`King1966`; Eddington inversion and the ergodic DF follow
{cite:t}`BinneyTremaine2008`. Engine internals: the
[multi-component theory pages](../10-theory/populations/index.md) and the
[Engine B validation suite](../50-validation/engine-b-eddington.md).
