---
title: Mass segregation validation
description: Validation of the Λ_MSR diagnostic (analytic ground truth), the energy-ordered generator, the experimental mass-weighted local-Σ metric, and the exact JAX Λ_MSR with exact derivatives — with figures and run commands.
---

# Mass segregation validation

```{important}
Status (2026-06-10): the **$\Lambda_{\mathrm{MSR}}$ diagnostic is validated against
analytic ground truth** (`tests/validation/test_mass_segregation_physics.py`).
The energy-ordered generator is now explicitly labeled the **PRIMORDIAL**
(non-equilibrium) route and carries its own physics suite
(`tests/validation/test_segregation_equilibrium_physics.py`, §2; see the
[test dashboard](test-dashboard.md) for live per-suite counts); the
**`lambda_seg` blend was retired** in the 2026-06 unified redesign — the
differentiable, *equilibrium* segregation knob is now
`MultiComponentCluster.from_mass_segregation(delta)` (Engine A, validated at
[](multimass-equilibrium.md)). The **mass-weighted local-$\Sigma$ metric**
(experimental, repo-only) is validated against the held Maschberger & Clarke (2011)
PDF. The exact $\Lambda_{\mathrm{MSR}}$ is also computed in JAX
(`progenax.diagnostics.mst.lambda_msr`, §5) with exact derivatives in the positions;
it replaces the former soft-cut surrogates, which were removed (2026-12-13).
Regenerate every figure with the commands in [Run it yourself](#run-it-yourself).
```

## 1. $\Lambda_{\mathrm{MSR}}$ diagnostic — validated against analytic ground truth

`progenax.diagnostics.compute_lambda_msr` (Allison et al. 2009;
$\Lambda_{\mathrm{MSR}}=\langle\ell_{\mathrm{random}}\rangle/\ell_{\mathrm{massive}}$,
definition verified against the held ApJ 700 L99 PDF — see
[](../99-bibliography/per-paper/allison-2009.md)). Tests in
`tests/validation/test_mass_segregation_physics.py`:

The three regimes below are **rearrangements of one shared, realistic baseline cluster**
(a centrally concentrated Plummer sphere): only the massive-star positions change, so the
panels are an honest like-for-like comparison, the massive stars are spatially *resolved*,
and the segregated $\Lambda$ sits in the **observed range** (Allison et al. 2009 measure
$\Lambda \sim$ a few for segregated young clusters such as the ONC). The unbounded
behaviour of $\Lambda$ — useful as a *mathematical* limit but not a physical configuration
— is checked separately (the delta-core row), so it never sets the headline number.

```{list-table}
:header-rows: 1

* - Check
  - Construction
  - Expected
  - Measured
* - Unsegregated
  - random masses on the baseline cluster
  - $\Lambda \approx 1$
  - $1.00 \pm 0.11$
* - Segregated (realistic)
  - massive stars in a **resolved** central core ($\sim0.2$ pc)
  - $\Lambda \sim$ a few
  - $4.8 \pm 0.7$
* - Inverse
  - massive stars on the outer half of the same cluster
  - $\Lambda < 1$
  - $0.80 \pm 0.10$
* - Estimator limit (delta core)
  - near-point massive core, $L_{\mathrm{massive}}\!\to\!0$
  - $\Lambda \to \infty$ (unbounded)
  - $\sim 390$ (scale-set, *not* physical)
* - Exact ($N_{\mathrm{massive}}=2$)
  - vs independent `scipy.pdist` enumeration
  - exact ratio
  - $3.047$ vs $3.046$ ✓
* - Estimator convergence
  - $\sigma(\Lambda)$ vs $N_{\mathrm{random}}$
  - $\propto 1/\sqrt{N}$
  - confirmed
* - Binary caveat
  - tight massive pair, $N_{\mathrm{massive}}=2$
  - spurious inflation
  - $\sim 10^3$–$10^4\times$
```

:::{figure} figures/lambda_msr_regimes.png
:label: val-lambda-regimes
:width: 100%

$\Lambda_{\mathrm{MSR}}$ on three states of **one shared Plummer cluster** (same grey
"all stars" distribution, same axes): (a) unsegregated ($\Lambda=1.05$) — massive stars
follow the field; (b) segregated ($\Lambda=5.70$) — the $N_{\mathrm{massive}}$ stars (▲)
sit in a *resolved* central core, a value in the observed range, not a scale-arbitrary
extreme; (c) inverse ($\Lambda=0.73$) — massive stars on the cluster outskirts. ▲ marks
the $N_{\mathrm{massive}}$ set used for $\ell_{\mathrm{massive}}$.
:::

```{note}
This figure was rebuilt (2026-06-09) after review. The earlier version (i) crushed the
massive stars into a $10^{-3}$ pc near-delta core — so they overlapped into a single
unresolvable point and reported a *scale-arbitrary* $\Lambda\approx410$ — and (ii) used a
**different** baseline distribution in each panel (a $0.05$ pc clump for the inverse case),
breaking the cross-panel comparison. The estimator itself was never in error (the exact
$N_{\mathrm{massive}}=2$ anchor below holds to $<0.1\%$); only the *illustration* was
unphysical. The three panels now share one realistic cluster and report observed-range
$\Lambda$ values.
```

:::{figure} figures/lambda_msr_monotonic_convergence.png
:label: val-lambda-convergence
:width: 100%

Left: $\Lambda$ rises monotonically with segregation. Right: convergence to the exact value,
$\sigma(\Lambda)\propto 1/\sqrt{N_{\mathrm{random}}}$.
:::

:::{figure} figures/lambda_msr_binary_caveat.png
:label: val-lambda-binary
:width: 70%
:align: center

The documented binary caveat, quantified: a tight massive pair drives
$\Lambda \propto 1/\text{separation}$ (use binary centre-of-mass positions to avoid).
:::

## 2. Primordial (energy-ordered) generator — physics suite + end-to-end check

`progenax.cluster.mass_segregation.energy_sorted_segregation` is the
**PRIMORDIAL** segregation generator: it assigns the most massive stars to the
most bound orbits of an equilibrium pool by the recipe of {cite:t}`Baumgardt2008`
(Appendix): each star takes a random entry of its cumulative-mass slice of an
energy-sorted pool of more than $N\langle m\rangle/m_{\rm low}$ orbits. With that
pool size the slices are disjoint and each holds at least one orbit, so no two
stars share an orbit for any mass spectrum (regression-locked below for uniform,
bimodal, Kroupa-like and very bottom-heavy spectra). The earlier fixed $4N$ pool
was too short for steep IMFs and produced coincident stars ($V = -\infty$); the
deterministic rounding rule that patched it was removed on 2026-12-11.

Physics suite `tests/validation/test_segregation_equilibrium_physics.py`
(ported in the 2026-06 redesign from the retired blend's suite
onto the protocol-API composition; see the [test dashboard](test-dashboard.md)
for the live count):

```{list-table}
:header-rows: 1

* - Property
  - Tolerance (as tested)
  - Anchor
* - Retained full-ordering group virial comparison: seed-averaged
    $\max_j |Q_j - 0.5|$ over 4 mass groups, 10 seeds
  - drift $< 0.08$
  - finite group virial diagnostic in the retained configuration; energy
    ordering alone does not establish a self-consistent stationary DF
* - Global virial after finalisation
  - $|Q - 0.5| < 0.02$
  - exact rescale by construction
* - Orbit-reuse regression (steep Kroupa IMF)
  - $V$ finite; min pair separation $> 10^{-6}$
  - pre-fix: coincident stars, $V = -\infty$
* - Segregation signal
  - $\Lambda_{\mathrm{MSR}}^{\rm seg} > \Lambda_{\mathrm{MSR}}^{\rm unseg}$
  - the independently validated §1 diagnostic
```

End-to-end via `scripts/validate_cluster_ic.py` §3 (re-run 2026-06-10, PASS):
applying the generator to an unsegregated Kroupa Plummer pool drives the
*independently validated* $\Lambda_{\mathrm{MSR}}$ from $1.40 \to 4.74$ and
yields Spearman $\rho(m,E) = -0.92$ (massive stars in the most-bound orbits).
(Earlier versions of this page quoted $1.40 \to 14.3$, $\rho = -0.84$ —
numbers from before the orbit-reuse fix changed the deterministic assignment.)

:::{figure} figures/cluster_ic_energy_sorted_segregation.png
:label: val-energy-sorted
:width: 100%

`energy_sorted_segregation` produces real, $\Lambda_{\mathrm{MSR}}$-detectable
segregation: $\Lambda_{\mathrm{MSR}} = 1.40 \to 4.74$, $\rho(m,E) = -0.92$
(`scripts/validate_cluster_ic.py` §3, 2026-06-10 run).
:::

```{admonition} The `lambda_seg` blend is retired — the equilibrium route is Engine A
:class: important
The historical partial-segregation knob `lambda_seg` (a linear phase-space
blend between the unsegregated and fully-ordered catalogs) was **retired** in
the 2026-06 unified redesign: its intermediate states drift from per-mass-group
virial balance (drift peaking $\sim 0.05$ at $\lambda = 0.5$ in the Phase-0
error-budget study). The differentiable segregation knob is now
**`MultiComponentCluster.from_mass_segregation(delta)`** — the multi-mass
lowered-isothermal family with $w_j = \mu_j^{-\delta}$, a *true
shared-potential equilibrium for valid finite converged models* (theory
virial balance uses each component's force in that shared potential;
segregation ratio $1.0 \to 2.6$ over $\delta \in [0, 0.6]$). Validation:
[](multimass-equilibrium.md). `energy_sorted_segregation` survives as the
labeled primordial (non-equilibrium, non-differentiable) generator above.
```

## 3. Mass-weighted substructure metric (experimental, repo-only)

`gravoturb.diagnostics.mass_density` — Maschberger & Clarke (2011) local surface density
$\Sigma=(k-1)/(\pi r_k^2)$, $k=6$ (Eq. 4, verified vs the held PDF —
[](../99-bibliography/per-paper/maschberger-clarke-2011.md)) + the $m$–$\Sigma$ plane. Robust to
substructure (a *local* density), unlike CW04 $\mathcal{Q}$ on small massive subsets. Validated in
`tests/experimental/unit/test_mass_density.py` (6 tests: exact Eq. 4 formula; uniform-density
recovery; dense $>$ sparse; random masses $\to \rho\approx 0$; **primordial correlation detected**
$\rho(m,\Sigma)>0.5$ when massive stars are placed in dense clumps via
`gravoturb.realization.mass_assignment.correlated_mass_assignment`; reproducible).

## 4. Differentiability status — generator parameter vs. observable

There are **two distinct** "differentiable segregation" questions, and conflating them is
easy:

```{list-table}
:header-rows: 1

* - Quantity
  - Kind
  - Differentiable?
  - Use
* - Equipartition $\delta$ (`MultiComponentCluster.from_mass_segregation`)
  - forward-model **parameter**
  - **Yes** (AD $=$ FD through the table-backed solve, $2.15\times10^{-4}$)
  - dial *equilibrium* segregation strength into a model;
    $\partial(\text{model})/\partial\delta$ — see [](multimass-equilibrium.md)
* - Generator `energy_sorted_segregation` (primordial)
  - forward-model generator
  - No (`argsort`, floor — discrete assignment, by design)
  - labeled primordial route (§2); use $\delta$ for gradients
* - `compute_lambda_msr` (Allison)
  - **observable** (measurement)
  - No (SciPy MST + `argsort`)
  - validated diagnostic / oracle
* - `mst.lambda_msr` (Allison, exact, JAX)
  - **observable** (measurement)
  - Yes, in the positions (MST edge set fixed away from ties; massive set by rank)
  - gradient-based inference *from* positions (§5)
* - $m$–$\Sigma$ metric, correlated placement
  - **observable**
  - No (kNN / ranking)
  - experimental diagnostic
```

The forward-model *parameter* route is differentiable: the equipartition
$\delta$ flows through the coupled multi-mass Poisson solve and the
`jax.lax.scan` sampler ([](multimass-equilibrium.md)). (The retired
`lambda_seg` blend was also differentiable — what it lacked was per-group
*equilibrium*, which is why $\delta$ replaced it.) What was missing on the
measurement side was a differentiable **observable**: a function
$f(\text{positions},\text{masses})\to\mathbb{R}$ whose gradient
is usable, so segregation can enter a likelihood / HMC *without* a samplable forward model.
Section 5 supplies it: the exact statistic, differentiable in the positions. Its use
in a likelihood still requires a sampling model for the selected physical population.

## 5. Exact, differentiable $\Lambda_{\mathrm{MSR}}$ (released core)

`progenax.diagnostics.mst.lambda_msr` computes Allison et al. (2009) Eq. 1 with exact
minimum spanning trees in JAX. The MST edge set is a piecewise-constant function of the
positions; it changes only where two candidate edges have equal length, a set of
measure zero. Away from those ties the tree length is a sum of smooth edge lengths over
a fixed edge set, so its derivative is exact and the pathwise derivative of an
expectation over cluster draws is unbiased (the length is Lipschitz). The massive set
is chosen by rank (masses, or the IMF uniforms) and carries no derivative; the random
sets are fixed by a key, so the same sets are used at every parameter value.

Measured:

- The JAX MST length equals SciPy's `minimum_spanning_tree` on the massive set and on
  the random sets to within the summation bound $\gamma_{n_{\rm MST}+2}$
  ([B10 demo](../60-science-demos/diff-diagnostics.md), panel b).
- Gradient audit, case `lambda_msr` (core scale $s=0.3$): AD
  $d\Lambda/ds=-10.2900717$ against a central difference of $-10.2900729$, ratio
  $0.99999988$ (`validation/data/grad_audit_results.json`, 2026-12-12).

The former soft-cut surrogates (`lambda_msr_approx`, `radial_concentration_approx`,
`sigma_m_approx`) used a sigmoid mass cut with a tuned width and did not converge to the
MST statistic; they were removed on 2026-12-13 together with their figures.

(run-it-yourself)=
## Run it yourself

```bash
# (1) Λ_MSR diagnostic — analytic validation tests (released core)
pytest tests/validation/test_mass_segregation_physics.py -v

# (2) exact JAX Lambda_MSR and Q: unit tests and the B10 demo
pytest tests/unit/diagnostics/ -v
python scripts/demo_diff_diagnostics.py          # -> demo_diff_diagnostics.png

# (3) primordial generator — physics suite, Λ_MSR diagnostic figures, end-to-end
pytest tests/validation/test_segregation_equilibrium_physics.py -v
python scripts/validate_mass_segregation.py     # -> lambda_msr_*.png
python scripts/validate_cluster_ic.py           # -> cluster_ic_*.png
#   figures land in validation/plots/; the curated copies embedded here live in
#   docs/website/50-validation/figures/

# (4) the EQUILIBRIUM mass-segregation route (Engine A, differentiable delta)
#     -> see multimass-equilibrium.md
python scripts/validate_multimass_equilibrium.py

# (5) experimental mass-weighted Σ metric + density-correlated placement
PYTHONPATH=src:src/experimental pytest tests/experimental/unit/test_mass_density.py tests/experimental/unit/test_masses.py -v
```

## References

Theory at [](../10-theory/tidal-and-substructure/mass-segregation.md). Diagnostic
{cite:t}`Allison2009`; energy-ordered generator {cite:t}`Baumgardt2008`; mass-weighted local-$\Sigma$
{cite:t}`MaschbergerClarke2011`. The differentiable-observables design is recorded
in the repository's planning notes.
