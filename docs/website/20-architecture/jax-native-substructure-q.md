---
title: JAX-native CW04 substructure Q parameter
description: Design of the exact, differentiable JAX implementation of the Cartwright & Whitworth (2004) substructure Q parameter and the Allison et al. (2009) Λ_MSR — Prim MST with no derivative, tree length over the fixed edges.
---

# JAX-native CW04 substructure Q parameter

```{seealso}
This chapter is about the {cite:t}`Cartwright2004` *substructure* Q
parameter — an MST-based diagnostic of clustering geometry. It is *not*
the *virial* Q = T/|V| convention used elsewhere in progenax, which is
documented in [](q-virial-convention.md). The two share a letter and
nothing else.
```

The {cite:t}`Cartwright2004` Q parameter quantifies the spatial
substructure of a stellar distribution as a single scalar derived from
the minimum spanning tree (MST). progenax computes Q at multiple stages —
during initial-condition validation, during dynamical evolution
diagnostics, and during fractal-substructure calibration
{cite:p}`Goodwin2004,Allison2009`. The reference scipy implementation in
`progenax.diagnostics.substructure.compute_q_parameter` is correct but
non-differentiable, non-JIT-compatible, and $\mathcal{O}(N^2)$ in memory.
`progenax.diagnostics.mst` computes the same statistic exactly in JAX, with exact
derivatives and $\mathcal{O}(N)$ memory. This chapter records how and why.

## What CW04 Q measures

Given $N$ stellar positions projected onto a plane, the CW04 Q is

```{math}
:label: q-cw04
Q \;\equiv\; \frac{\bar m}{\bar s},
\qquad
\bar m \;=\; \frac{L_{\mathrm{MST}}}{\sqrt{N\,A}},
\qquad
\bar s \;=\; \frac{\langle r_{ij}\rangle}{R_{\mathrm{cluster}}}
```

where $L_{\mathrm{MST}}$ is the total length of the 2D minimum spanning
tree, $A=\pi R_{\mathrm{cluster}}^2$ is the enclosing-circle area used here, $\langle r_{ij}\rangle$ is the mean
pairwise separation, and $R_{\mathrm{cluster}}$ is the maximum distance
from the centroid. The two normalizations $\sqrt{N A}$ and
$R_{\mathrm{cluster}}$ make $Q$ dimensionless and $N$-independent for
self-similar distributions.

```{list-table} CW04 Q regimes.
:header-rows: 1

* - Regime
  - $Q$ value
  - Geometry
* - Substructured
  - $Q < 0.79$
  - Fractal, clumpy; e.g. $Q \approx 0.61$ for $D = 2.0$ {cite:p}`Goodwin2004`
* - Uniform sphere
  - $Q \approx 0.79$
  - Reference baseline
* - Centrally concentrated
  - $Q > 0.79$
  - Power-law radial profile
```

For dynamical N-body evolution, $Q(t)$ traces the rate at which initial
substructure is erased by two-body relaxation and dynamical mixing
{cite:p}`Allison2009,Kuepper2011`. Tracking $\Delta Q / Q$ as a function
of crossing time is therefore a primary diagnostic of cluster
violent-relaxation and tidal evolution.

## Exact MST in JAX

The derivative of an MST statistic does not need a differentiable tree-finding
algorithm. The edge set of the Euclidean MST is a piecewise-constant function of the
positions: it changes only where two candidate edges have equal length, a set of
measure zero. Away from those ties,

$$
L_{\rm MST}(\mathbf{x})=\sum_{(a,b)\in\mathcal{T}(\mathbf{x})}|\mathbf{x}_a-\mathbf{x}_b|,
\qquad
\frac{\partial L_{\rm MST}}{\partial \mathbf{x}_i}
=\sum_{(a,b)\in\mathcal{T}}\frac{\partial |\mathbf{x}_a-\mathbf{x}_b|}{\partial \mathbf{x}_i},
$$

with $\mathcal{T}$ held fixed. $L_{\rm MST}$ is continuous and Lipschitz in the
positions, so the expectation of $\mathcal{Q}$ over a cluster draw is differentiable and
the pathwise derivative is unbiased.

The implementation follows this split:

1. **Edge set, no derivative.** `mst_edges` runs Prim's algorithm on
   `stop_gradient(x)`. Prim adds exactly one vertex per step, so the loop is a
   `jax.lax.scan` of fixed length $N-1$: no data-dependent iteration count and no
   union-find. Each step computes one row of squared distances, so the cost is
   $\mathcal{O}(N^2)$ work and $\mathcal{O}(N)$ memory; no distance matrix is formed.
2. **Length over the fixed edges.** `mst_length` sums $|\mathbf{x}_a-\mathbf{x}_b|$ over
   the returned edges, so reverse mode stores $\mathcal{O}(N)$.
3. **Mean separation.** $\bar s$ sums over all $N(N-1)$ ordered pairs, by rows
   (`jax.lax.map`), with a custom VJP whose backward pass is also row by row:
   $\mathcal{O}(N^2)$ work, $\mathcal{O}(N)$ memory in both passes.
4. **Coincident points.** The Euclidean norm takes its zero subgradient at zero
   separation; this is the subgradient, not a floor.

`q_parameter` assembles $\mathcal{Q}=\bar m/\bar s$ with the CW04 area $A=\pi R^2$ and,
by default, projected positions (the convention of CW04 Table 1). `lambda_msr` computes
Allison et al. (2009) Eq. 1 with the massive set chosen by rank (no derivative) and the
random sets fixed by a key, so the same sets are used at every parameter value.

Measured:

- JAX `q_parameter` equals SciPy `compute_q_parameter` to $10^{-12}$ relative
  (`tests/unit/diagnostics/test_mst_exact.py`).
- Gradient audit (2026-12-12): $d\mathcal{Q}/d\gamma$ for an EFF cluster, AD/FD ratio
  $0.99999997$; $d\Lambda_{\rm MSR}/ds$ in the core scale, ratio $0.99999988$.
- [B10 demo](../60-science-demos/diff-diagnostics.md): agreement with SciPy against the
  summation bound, and AD against central differences with the edge sets checked
  unchanged over the stencil.

A kNN surrogate scaled by a tuned constant (`q_approx`) and soft mass-cut
segregation surrogates preceded this design. They did not converge to the MST
statistics and were removed on 2026-12-13.

## Connection to other substructure diagnostics

The released substructure owner supplies CW04 Q and azimuthal variation:

```{list-table}
:header-rows: 1

* - Metric
  - What it measures
  - Status in progenax
* - **CW04 Q** (this chapter)
  - MST + mean separation
  - SciPy reference and exact JAX (`mst.q_parameter`), with exact derivatives
* - **Azimuthal variation** $\sigma_\Sigma / \langle\Sigma\rangle$
  - Surface-density fluctuation
  - NumPy reference; a family-specific empirical relation is $D \approx (1.45 - \sigma_\Sigma/\langle\Sigma\rangle)/0.46$ {cite:p}`Kuepper2011`
```

Q and the azimuthal-variation metric agree on the *trend* with
substructure but use different absolute scales. The fractal-substructure
chapter ([](../10-theory/tidal-and-substructure/fractal.md)) lays out
the conversion table.

## References

The CW04 Q definition follows {cite:t}`Cartwright2004`, and
$\Lambda_{\rm MSR}$ follows {cite:t}`Allison2009`. Prim's algorithm is standard. The
fractal calibration uses {cite:t}`Goodwin2004`; the
azimuthal-variation alternative uses {cite:t}`Kuepper2011`.
