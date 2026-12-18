---
title: Exact, differentiable structure diagnostics (B10)
description: "The Cartwright & Whitworth (2004) substructure Q and the Allison et al. (2009) mass-segregation ratio, computed exactly in JAX with exact derivatives: equality with the SciPy implementations to rounding, and autodiff against central differences with the MST edge sets checked fixed."
---

# Exact, differentiable structure diagnostics (B10)

Progenax computes the {cite:t}`Cartwright2004` substructure parameter $\mathcal{Q}$
and the {cite:t}`Allison2009` mass-segregation ratio $\Lambda_{\rm MSR}$ exactly, in
JAX (`progenax.diagnostics.mst`). The minimum spanning tree is found with no
derivative; the tree length is then summed over the fixed edges. The MST edge set
changes only where two candidate edges have equal length, a set of measure zero, so
away from those ties the statistics are smooth and their derivatives exact. Design:
[](../20-architecture/jax-native-substructure-q.md).

This page checks three things: that the JAX statistics are the same numbers as the
SciPy implementations, that $\Lambda_{\rm MSR}$ responds to segregation as expected,
and that the autodiff derivatives equal the derivatives of the exact statistics.

## Inputs

```{list-table}
:header-rows: 1
:label: tbl-b10-inputs

* - Input
  - Meaning
  - Value
* - $\mathcal{Q}$ generators
  - Gaussian clumps ($k=8$, spread $0.06$), uniform sphere (CW04 3D0), $r^{-2}$ number density (CW04 3D2), unit radius
  - $N=400$, 6 draws each
* - Segregation cluster
  - Gaussian halo of $380$ stars of $0.5\,M_\odot$ and $20$ stars of $10\,M_\odot$ in a Gaussian core of scale $s$ (unit halo scale)
  - $s=1\to0.05$, 6 draws each; $200$ random sets
* - Derivative points
  - $\mathcal{Q}(p)$ with radii $r=u^p$ ($u$ fixed uniforms on $[0.02,1]$, fixed directions); $\Lambda(s)$ with the draw and random sets fixed
  - $p=0.5$, $s=0.25$; $h=10^{-4}$ and $h/2$
```

## What is checked, and the measured result

Measured 2026-12-18 on current code (CPU, `float64`, wall $\approx 90$ s;
`scripts/demo_diff_diagnostics.py`, ALL PASS); every number matches the
2026-12-13 run.

```{list-table}
:header-rows: 1
:label: tbl-b10-gates

* - Check
  - Criterion
  - Measured
* - JAX $\mathcal{Q}$ = SciPy `compute_q_parameter`, every draw
  - $\le\gamma_n$, $n=N(N-1)+N+8$ ($3.6\times10^{-11}$)
  - $3.3\times10^{-16}$
* - $\mathcal{Q}$ ordering clumpy $<$ uniform $<$ $r^{-2}$
  - CW04 Table 1
  - $0.409\pm0.044$, $0.774\pm0.013$, $0.924\pm0.024$ (CW04: $0.79$, $0.93$)
* - JAX MST length = SciPy `minimum_spanning_tree`, massive and random sets
  - $\le\gamma_{n_{\rm MST}+2}$ ($4.9\times10^{-15}$)
  - $4.4\times10^{-16}$
* - $d\mathcal{Q}/dp$ at $p=0.5$
  - edge set unchanged over the stencil; $|{\rm AD}-D_{h/2}|\le|D_{h/2}-R|+2\gamma_n|\mathcal{Q}|/(h/2)$
  - AD $0.2407334726$, Richardson $R=0.2407334726$; $|{\rm AD}-D_{h/2}|=1.6\times10^{-7}$ (bound $1.4\times10^{-6}$)
* - $d\Lambda_{\rm MSR}/ds$ at $s=0.25$
  - same
  - AD $-16.4268539437$, $R=-16.4268539437$; $|{\rm AD}-D_{h/2}|=6.6\times10^{-7}$ (bound $6.5\times10^{-6}$)
```

$D_{h/2}$ is the central difference at step $h/2$ and $R=(4D_{h/2}-D_h)/3$ its
Richardson extrapolation. The difference between AD and $D_{h/2}$ is the $h^2$
truncation of the finite difference: AD and $R$ agree to the ten digits printed. The
edge sets are compared as undirected trees at $x\pm h$ and $x\pm h/2$; Prim's insertion
order is not a property of the tree.

$\Lambda_{\rm MSR}$ against the core scale: $0.999\pm0.095$ at $s=1$ (no segregation),
then $1.64$, $2.44$, $3.90$, $6.48$, $12.1$, $19.4$ at $s=0.6$, $0.4$, $0.25$, $0.15$,
$0.08$, $0.05$. Below $s\approx0.4$ the ratio grows close to $s^{-1}$, as it must once
the massive stars' tree length scales with the core and the random sets are dominated
by the halo.

## Figure

:::{figure} figures/demo_diff_diagnostics.png
:label: sci-diff-diagnostics
:width: 100%

**Exact structure diagnostics in JAX** (`scripts/demo_diff_diagnostics.py`, all
gates pass). **(a)** $\mathcal{Q}$ per draw for the three generators: JAX (filled)
and SciPy (open circles) coincide to $3.3\times10^{-16}$ relative; dashed lines are
CW04 Table 1 ($0.79$, $0.93$). **(b)** $\Lambda_{\rm MSR}$ against the core scale of
the $20$ massive stars (mean and scatter of 6 draws); the dotted line is
$\Lambda=1$. **(c)** $\mathcal{Q}(u^p\hat n)$ against the concentration exponent $p$,
with the AD tangent at $p=0.5$ (dashed); AD agrees with central differences within
their truncation and rounding bound, for $d\mathcal{Q}/dp$ and $d\Lambda/ds$.
:::

## Scope

- The substructured end is a Gaussian-clump toy, not a fractal field; fractal
  initial conditions live in the repo-only `gravoturb` package.
- The derivatives are exact where the MST edge set is locally constant, which holds
  except on a set of measure zero. An expectation over cluster draws is
  differentiable and its pathwise derivative is unbiased because the tree length is
  Lipschitz in the positions.
- The massive set of $\Lambda_{\rm MSR}$ is selected by rank and carries no
  derivative; the random sets are fixed by a key.
- The former surrogates `q_approx` and `lambda_msr_approx` (a kNN estimate scaled
  by a tuned constant, and a soft mass cut) were removed on 2026-12-13.

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_diff_diagnostics.py
```

## References

{cite:t}`Cartwright2004` define $\mathcal{Q}$; {cite:t}`Allison2009` define
$\Lambda_{\rm MSR}$.
