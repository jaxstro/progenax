---
title: Fractal substructure
description: Theory of clumpy, hierarchical young-cluster substructure — the Goodwin & Whitworth (2004) recursive-tree fractal, the Cartwright & Whitworth (2004) Q diagnostic, and the fractal-dimension D ↔ Q relationship. The differentiable generator that once lived here was removed in the 2026-06 rewrite; turbulent-density ICs are now the experimental gravoturb method.
---

# Fractal substructure

```{admonition} Implementation removed — theory chapter only
:class: warning
This chapter is now **theory only**. The differentiable *Fractal Displacement Field*
generator it used to document (`cluster.fdf`, `FractalLayer`, `generate_fractal_ic`,
`fractal_gw_legacy`) was **removed in the 2026-06 clean-room rewrite** and has **no
released successor** in progenax. (The legacy string-dispatch cluster generator
`generate_cluster_ic` that once hosted the fractal layer was itself retired in the
2026-06 unified redesign.) What survives is the **diagnostic** side (measuring
substructure) and a *different* turbulent-IC method:

- **CW04 $Q$ diagnostic** — `progenax.diagnostics.substructure.compute_q_parameter`
  and the exact JAX `progenax.diagnostics.mst.q_parameter`, with exact derivatives; see
  [](../../20-architecture/jax-native-substructure-q.md).
- **Turbulent-density ICs** — the experimental **`gravoturb`** package (a *density*-field
  gravoturbulent method, **not** a displacement-field fractal; repo-only, not in the wheel).
```

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers learning the theory of clumpy young-cluster substructure and *why* the Goodwin–Whitworth fractal does not differentiate in JAX; no prior substructure literature assumed.
**Prerequisites:** [tidal physics & substructure](index.md) (the modifier-layer framing). Note this is now a **theory/diagnostic** chapter — the generator was removed.
**You'll get:** why GW04 is JAX-incompatible, the "match the statistics, not the algorithm" insight, the fractal-dimension $D$ ↔ CW04 $Q$ relationship, and pointers to the released $Q$ diagnostic and the experimental turbulent-IC method.
:::

Stars do not form in smooth, spherically symmetric distributions. Young
clusters inherit clumpy, hierarchical spatial structure from the
turbulent molecular clouds that birthed them, and that substructure
controls early dynamical evolution {cite:p}`Allison2009`. The
{cite:t}`Goodwin2004` recursive-tree fractal generator is the standard
prescription for seeding this substructure into N-body initial
conditions — and it is also a useful lens on *why* differentiable IC
generation is hard, which is the theory this chapter keeps.

## Why Goodwin–Whitworth doesn't differentiate in JAX

The {cite:t}`Goodwin2004` algorithm is conceptually elegant — recursive
subdivision with stochastic survival — but every step that gives it its
distinctive clumpiness is incompatible with JAX's differentiable model:

```{list-table}
:header-rows: 1

* - GW04 feature
  - JAX-incompatibility
* - **Bernoulli survival** ($p = N_{\mathrm{div}}^{(D-3)/3}$)
  - Discrete 0/1 decisions; gradient with respect to $D$ is zero almost everywhere
* - **Variable cardinality**
  - Number of survivors is stochastic; array shapes change per realisation, breaking JIT
* - **Hard sphere rejection**
  - $r \le 1$ cuts produce discontinuous boundaries
* - **Subsampling to $N_\star$**
  - `replace=True/False` logic is non-differentiable; produces gradient discontinuities at cardinality changes
* - **Recursive tree control flow**
  - `while_loop`-style descent with random termination; not `scan`-able with a fixed iteration count
```

For pure forward Monte Carlo, GW04 is fine. For *gradient-based*
inference,

```{math}
\mathrm{IC}\;\xrightarrow{\text{N-body}}\;\mathrm{evolved}\;\xrightarrow{\text{render}}\;\mathrm{mock\,obs.}\;\xrightarrow{\nabla}\;\mathcal{L}
```

every backpropagation step would zero out at the GW04 boundary — which is
the motivation for building substructure from a smooth, differentiable
field instead of a discrete tree.

## The "statistics, not algorithm" insight

GW04 realizations are characterised observationally not by their
recursion tree but by *summary statistics*:

- The {cite:t}`Cartwright2004` Q parameter
  ([](../../20-architecture/jax-native-substructure-q.md)).
- Azimuthal density variation $\sigma_\Sigma / \langle\Sigma\rangle$,
  with $\sigma_\Sigma/\langle\Sigma\rangle \approx 1.45 - 0.46\,D$
  {cite:p}`Kuepper2011`.
- Two-point correlation function $\xi(r)$ (rarely used directly).

Matching the distributions of $(Q_{\mathrm{CW}},\,\sigma_\Sigma/\langle\Sigma\rangle)$
checks those two summaries. It does not establish equality of the full
point process, higher correlations, velocity correlations, or subsequent
dynamics. A replacement generator needs criteria matched to its intended
scientific observables; these two diagnostics alone are insufficient.

## Physical motivation: turbulent fragmentation

A turbulent field is one possible physical model for substructure. Stars form in
supersonic-turbulent molecular clouds where the velocity field has a
power-law spectrum

```{math}
:label: turbulence-spectrum
P(k)\;\propto\;k^{-\beta}
```

with $\beta = 11/3$ for incompressible Kolmogorov turbulence, $\beta = 4$
for highly compressible Burgers turbulence, and $\beta \approx 3.8$–$4.0$
for the observed ISM {cite:p}`Kritsuk2011,FederrathKlessen2012`. (Note
this is the *velocity*-field spectrum; the gravoturbulent *density*
spectrum behaves differently — it flattens with Mach, see
[](../gravoturbulence/density-pdf-and-fdf.md).) Stars inherit the spatial
structure of the dense cores carved out of these turbulent flows: a
smooth equilibrium profile perturbed by a power-law-spectrum field
is a modeling proposal rather than a consequence of the velocity spectrum
alone. At fixed low-wave-number normalization, a steeper $k^{-\beta}$
spectrum has less relative high-wave-number power. A density-to-star
placement law and its physical validation are separate requirements.

## Fractal dimension $D$ and its CW04 $Q$ signature

The observational handle on fractal substructure is the relationship
between the {cite:t}`Goodwin2004` fractal dimension $D$ and the
{cite:t}`Cartwright2004` $Q$ parameter: lower $D$ (more hierarchical
clumping) gives lower $Q$; a uniform sphere sits at $Q \approx 0.79$.
Representative anchors (Plummer base, $N_\star \sim 1000$):

```{list-table} Illustrative fractal-dimension ladder (schematic anchors, not Cartwright 2004 Table 1 rows).
:header-rows: 1

* - $D$
  - $Q_{\mathrm{CW}}$ (illustrative)
  - $\sigma_\Sigma/\langle\Sigma\rangle$
* - 1.6
  - 0.45
  - 0.71
* - 2.0
  - 0.55
  - 0.53
* - 2.4
  - 0.65
  - 0.36
* - 3.0 (uniform)
  - 0.79
  - 0.07
```

These are *schematic* reference anchors illustrating the monotonic
$Q$-vs-$D$ trend, not fresh output and **not** verbatim
{cite:t}`Cartwright2004` Table 1 values — that table tabulates
$Q = 0.45\pm0.09,\,0.61\pm0.08,\,0.73\pm0.06,\,0.80\pm0.02$ at
$D = 1.5,\,2.0,\,2.5,\,3.0$ (3-D box-fractal models projected to 2-D,
$100 \le N \le 300$). What progenax's CW04 $Q$ estimator *is*
quantitatively validated against is the {cite:t}`Cartwright2004`
uniform-sphere anchor $Q = 0.79 \pm 0.02$ (reproduced to $<0.01$; see
[](../../20-architecture/jax-native-substructure-q.md)). The
experimental `gravoturb` package's headline calibration reproduces
the *direction* of this ladder — $Q$ decreasing as more stars are drawn
from the dense turbulent tail — measured with realization bands (its
`VALIDATION_SUMMARY.md`, AC7).

## Non-equilibrium kinematics

Fractal/clumpy ICs are intentionally **non-equilibrium**: the standard
equilibrium velocity DFs (Plummer, King) assume a smooth density field,
so they are inconsistent with clumpy positions. The
{cite:t}`Allison2009` "cool clumpy" setup ($Q_{\mathrm{vir}} \approx 0.3$,
where $Q_{\mathrm{vir}} \equiv T/|V|$ — see
[](../../20-architecture/q-virial-convention.md)) is a deliberate use of
this non-equilibrium pathway to study rapid dynamical mass segregation —
substructure that erases itself within $\sim 1$ Myr of evolution. See
[](mass-segregation.md) for the segregation side, which **is** released:
the primordial `energy_sorted_segregation` generator and the equilibrium
`MultiComponentCluster.from_mass_segregation` constructor.

## Implementation, validation & references

- **In code:** the GW04/FDF *generator* was removed and has no released
  successor; what survives in released progenax is the **diagnostic** —
  `src/progenax/diagnostics/substructure.py`
  (`compute_q_parameter`) and `src/progenax/diagnostics/mst.py`
  (`q_parameter`, the same statistic in JAX with exact derivatives). See the
  [diagnostics API](../../30-api/diagnostics.md) and the
  [JAX-native substructure-$Q$ design](../../20-architecture/jax-native-substructure-q.md).
  Turbulent-density ICs now live in the experimental, repo-only
  `src/experimental/gravoturb/` package.
- **Validated in:** [fractal substructure](../../50-validation/fractal-substructure.md)
  (the CW04 $Q$ uniform-sphere anchor $Q = 0.79 \pm 0.02$).
- **Primary sources:** the GW04 baseline is {cite:t}`Goodwin2004`; the
  substructure diagnostic is {cite:t}`Cartwright2004` ($Q$ parameter)
  with the azimuthal-variation relation from {cite:t}`Kuepper2011`; the
  turbulent-fragmentation picture follows {cite:t}`FederrathKlessen2012`
  and {cite:t}`Kritsuk2011`; the cool-fractal dynamical-segregation
  pathway is {cite:t}`Allison2009` and the primordially-segregated
  comparison case {cite:t}`Baumgardt2008`. Full notes in the
  [bibliography](../../99-bibliography/per-paper/goodwin-2004.md).
