---
title: Exact, differentiable structure diagnostics (B10)
description: "The Cartwright & Whitworth (2004) substructure parameter and the Allison et al. (2009) mass-segregation ratio, computed exactly in JAX with exact derivatives: equal to the SciPy implementations to rounding, and autodiff equal to an extrapolated finite-difference ladder to a few parts in a hundred billion, where the minimum spanning trees and the farthest star stay fixed."
---

# Exact, differentiable structure diagnostics (B10)

Progenax computes the {cite:t}`Cartwright2004` substructure parameter $\mathcal{Q}$
and the {cite:t}`Allison2009` mass-segregation ratio $\Lambda_{\rm MSR}$ exactly, in
JAX (`progenax.diagnostics.mst`). The minimum spanning tree is found with no
derivative; the tree length is then summed over the fixed edges. The MST edge set
changes only where two candidate edges have equal length, a set of measure zero, so
away from those ties the tree length is smooth and its derivative exact. The cluster
radius in $\mathcal{Q}$, the distance of the farthest star from the centre, is
smooth while that star stays the farthest. Design:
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
  - $p=0.5$, $s=0.25$; $h=10^{-4}$, $h/2$ and $h/4$
```

## What is checked, and the measured result

Measured 2026-12-18 (CPU, `float64`, wall $\approx 90$ s; Progenax
`fix/v0.1-hardening-2` after bfdf8b21, `scripts/demo_diff_diagnostics.py`, ALL
PASS). Each $\pm$ is the standard deviation over the 6 draws.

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
  - edge set and farthest star unchanged over the stencil; $|{\rm AD}-R_2|\le|R_1-R_2|+6\tilde\gamma\,|\mathcal{Q}|/h$
  - AD $0.240733472584$, $R_2=0.240733472589$; $|{\rm AD}-R_2|=5.0\times10^{-12}$ (bound $1.5\times10^{-8}$)
* - $d\Lambda_{\rm MSR}/ds$ at $s=0.25$
  - edge sets unchanged over the stencil; same criterion
  - AD $-16.426853943666$, $R_2=-16.426853943689$; $|{\rm AD}-R_2|=2.3\times10^{-11}$ (bound $2.5\times10^{-9}$)
```

$D_k$ is the central difference at step $k$; $R_1=(4D_{h/2}-D_h)/3$ and
$R_2=(4D_{h/4}-D_{h/2})/3$ are its Richardson extrapolations, whose error falls as
$h^4$. The reference value is $R_2$, and its error is bounded by two terms. The
first, $|R_1-R_2|$, estimates the remaining truncation. The second is the rounding
of $R_2$, $6\tilde\gamma|f|/h$, where $\tilde\gamma$ is the probabilistic bound of
{cite:t}`HighamMary2019` (their eq. 2.1 and Theorem 3.1) on the relative rounding
error of a computation with $n$ operations per term: $\tilde\gamma = \exp(\lambda\sqrt n\,u
+ nu^2/(1-u)) - 1$, with $u$ the unit roundoff and $\lambda$ set so that the bound
fails with probability below $10^{-3}$ over every term of the six evaluations. This is
$2.9\times10^{-13}$ for $\mathcal{Q}$ ($n = N(N-1)+N+8$) and $9.9\times10^{-15}$ for
$\Lambda_{\rm MSR}$. The worst-case bound $\gamma_n$, used for the value checks
above, is $120$ times larger for $\mathcal{Q}$ and would let an error in the
derivative near $10^{-6}$ pass. AD agrees with $R_2$ to $5\times10^{-12}$ and $2.3\times10^{-11}$, the
size of $|R_1-R_2|$, which here is rounding. At the derivative point
$\Lambda_{\rm MSR}(s=0.25) = 4.127$, with a Monte Carlo error of $0.035$ from its
$200$ random sets; $d\Lambda/ds$ is the exact derivative of that fixed-key
estimator. The edge sets are compared as
undirected trees at $x\pm h$, $x\pm h/2$ and $x\pm h/4$; Prim's insertion order is
not a property of the tree.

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
with the AD tangent at $p=0.5$ (dashed); AD equals the extrapolated finite
differences to $5\times10^{-12}$ for $d\mathcal{Q}/dp$ and $2.3\times10^{-11}$ for
$d\Lambda/ds$.
:::

## Scope

- The substructured end is a Gaussian-clump toy, not a fractal field; fractal
  initial conditions live in the repo-only `gravoturb` package.
- The derivatives are exact where the MST edge sets, and for $\mathcal{Q}$ the
  farthest star, are locally constant, which holds except on a set of measure zero.
  At a tie the tree length is the minimum over the competing trees and has a kink;
  there the AD value is not a derivative. The pathwise derivative of an expectation
  over cluster draws is unbiased because the tree length is Lipschitz in the
  positions.
- The massive set of $\Lambda_{\rm MSR}$ is selected by mass rank and carries no
  derivative. That pathwise derivative is unbiased only if the selection does not
  depend on the parameters (masses fixed, or ranked by the IMF's uniform draws);
  masses that move with the parameters would add a jump term. The random sets are
  fixed by a key, so $d\Lambda/ds$ is the derivative of this fixed-key estimator,
  not of the population mean.
- $\Lambda_{\rm MSR}$ is computed from 3-D positions with $200$ random sets;
  observations use projected positions.
- $\mathcal{Q}$ uses the area $A = \pi R_{\rm cluster}^2$; {cite:t}`Cartwright2004`
  call $A$ the cluster area without a formula. The draws have $N = 400$ stars, more
  than the $100$–$300$ of their calibration.
- The former surrogates `q_approx` and `lambda_msr_approx` (a kNN estimate scaled
  by a tuned constant, and a soft mass cut) were removed on 2026-12-13.

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_diff_diagnostics.py
```

## References

{cite:t}`Cartwright2004` define $\mathcal{Q}$; {cite:t}`Allison2009` define
$\Lambda_{\rm MSR}$.
