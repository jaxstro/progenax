---
title: Science demos
description: "End-to-end methods demonstrations that turn progenax's differentiable initial conditions into inference — recovering cluster birth and structural parameters from mock observations, each a gated CLI with measured recovery tables. See 'The scientific throughline' for the synthesis: what is measurable, what is degenerate, and what will bias you."
---

# Science demos

The [validation section](../50-validation/index.md) records model-specific
checks, configurations and remaining limitations. This section asks a
different question: **can you run the models *backwards* — recover the
parameters of a cluster from mock observations of it — and does the recovery
land on truth?** That is the use case the whole package is built for: a
*differentiable* forward model whose gradients drive maximum-likelihood and
Hamiltonian-Monte-Carlo inference.

```{tip}
**Read [The scientific throughline](throughline.md) first** for the synthesis — the
demos sort onto three axes (*measurable*, *degenerate*, *biased*), and the valuable
results turn out to be the degeneracies and systematics, not the point estimates.
```

The numerical results on these pages are retained, dated demonstrations;
they are not fresh release qualification. Each demo is a standalone gated CLI in `scripts/` (the same `validate_*` house style
— it exits nonzero if any recovery gate fails).

**Batch B** (kinematic recovery, the $\sigma(r)$ channel):

```{list-table}
:header-rows: 1

* - Demo
  - Question
  - Recovered
* - [Cross-engine agreement](cross-engine.md) (B1)
  - Do the DF-defined and density-defined engines build the *same* cluster?
  - yes, to $\le3.4\times10^{-10}$ (a consistency check)
* - [IMF + equipartition](imf-equipartition.md) (B2)
  - Can a cluster's IMF slope and equipartition be recovered from its stars' component labels, radii and speeds?
  - $(\alpha,\ \delta,\ W_0)$ to $0.0038$, $0.010$ and $0.012$ from $10^5$ stars; the component split sets $\alpha$, the radial distributions most of $\delta$
* - [Halo + core](halo-core.md) (B3)
  - Can a two-population cluster's mass split, anisotropy radius, halo size and mass be recovered from projected stars whose membership is unknown, noisy or known? (two untruncated Plummers, an exact equilibrium)
  - from 3000 stars, $t$ to $9$ per cent with no membership information, $2.2$ per cent with a colour $2\sigma$ apart and $1.6$ per cent with labels; $M$ to $1.3$ to $1.7$ and $r_a$ to $3.1$ to $3.4$ per cent in every case; errors calibrated by 200 mocks
```

**Batch C** (binaries, environment IMF, structural recovery, diagnostics — paper
seeds + methods showcases):

```{list-table}
:header-rows: 1

* - Demo
  - Question
  - Result
* - [Binary energy budget](binary-energy-budget.md) (B9)
  - Is the binaries' orbital binding kept apart from the cluster's virial balance?
  - exactly ($Q_{\rm com}=1/2$ to $4\times10^{-16}$); binaries hold $23$–$4400$ times the cluster's binding energy at $N_{\rm sys}=2000$, scaling as $1/N_{\rm sys}$
* - [King structure and mass](king-concentration.md) (B11)
  - What do star counts and velocities each measure?
  - counts fix $(W_0, r_c)$ ($\rho=-0.90$); velocities fix $M$ ($\sigma(\ln M)=0.063$) but not that ridge
* - [Differentiable diagnostics](diff-diagnostics.md) (B10)
  - Can the substructure $\mathcal{Q}$ and mass segregation $\Lambda_{\rm MSR}$ be computed exactly and differentiated?
  - yes: equal to SciPy to $4\times10^{-16}$; derivatives equal extrapolated finite differences to $2\times10^{-11}$
* - [Birth environment](birth-environment.md) (B5)
  - What does a birth-mass census say about the star-formation efficiency?
  - $\alpha_3$ to $0.0046$ from $10^5$ stars (calibrated over 400 catalogues); it fixes one combination of the birth parameters, so $\epsilon$ to $0.1$ dex needs $\log_{10}M_{\rm ecl}$ to $0.16$ dex
* - [Binary mass function](binary-mass-function.md) (B4)
  - Recover $f_b$ from the unresolved-binary distortion?
  - yes — ignoring Moe $P$–$q$ coupling biases it $-3.6\sigma$
* - [Binary dynamical mass](binary-dynamical-mass.md) (B12)
  - Remove the binary-inflated virial-mass bias?
  - yes — from the velocity wings ($1.28\times$ bias removed; dispersion-only is rank-1)
* - [Anisotropy](anisotropy.md) (B6)
  - What does an Osipkov–Merritt fit say about a Michie cluster's anisotropy?
  - the radius where $\beta=1/2$: $11.0$ pc vs true $10.0$ ($0.8\sigma$); but $\beta$ at the half-mass radius $0.13\pm0.03$ vs true $0.23$ ($3.7\sigma$), with no visible misfit; rejecting OM at $3\sigma$ needs $1.5\times10^4$ proper motions
* - [Tidal radius](tidal-radius.md) (B7)
  - Recover $r_t$ from the outskirts, edge shape unknown?
  - yes: $\sigma(r_t)/r_t=5.8\%$ ($1.6\%$ if $g$ were known)
* - [Rotation + projection](rotation.md) (B8)
  - Recover rotation strength and inclination from $\langle v_{\rm los}\rangle$?
  - one sky axis: only $\lambda\sin i=0.508\pm0.012$ (truth $0.520$), $i>29.2^\circ$ (95%, from $\lambda\le1$); 2-D map: $\lambda=0.541\pm0.041$, $i>53.6^\circ$ (95%), far end of the ridge excluded at $5.7\sigma$
```

## How the demos infer

Each rebuilt demo writes down the exact likelihood of its own data under the model
that made them: an unbinned point process for projected star counts against a
field ([B7](tidal-radius.md), [B11](king-concentration.md)), the exact per-star
mass likelihood ([B5](birth-environment.md)), a per-star mixture over
populations of the distribution function projected along the line of sight
([B3](halo-core.md)), multinomial counts with the distribution-function moments
of the velocities ([B6](anisotropy.md)), or the convolved velocity distribution of binaries and
measurement errors ([B12](binary-dynamical-mass.md)). The Fisher information comes
from the model by forward-mode differentiation, the fit is Newton's method,
Fisher scoring or BFGS, stopped when every step is below a set
fraction of its own error, and the error bars are checked against the scatter of
many mock catalogues where the page says so. Every criterion is written in the
script header before the run. The method is derived once in
[The scientific throughline](throughline.md#sec-shared-method).

[B4](binary-mass-function.md) still uses the older binned working likelihood and
is being rebuilt.

## Honest scope: these are clean-mock methods demonstrations

```{warning}
The demos demonstrate inference on **mock data drawn from the same model family**,
with idealized observations. They do **not** claim recovery from real data.

- **Projection.** [B6](anisotropy.md), [B7](tidal-radius.md),
  [B8](rotation.md), [B11](king-concentration.md), [B12](binary-dynamical-mass.md)
  and [B3](halo-core.md) work with projected radii and line-of-sight or
  proper-motion velocities; [B2](imf-equipartition.md) uses 3-D positions and
  velocities.
- **Measurement errors and selection.** [B11](king-concentration.md) and
  [B12](binary-dynamical-mass.md) include Gaussian velocity errors of known size,
  and [B7](tidal-radius.md) and [B11](king-concentration.md) a uniform field;
  [B3](halo-core.md) separates two populations whose membership is unknown or
  known only from a noisy colour. No demo models incompleteness or a membership
  selection function.
- **Misspecification.** Truth and fit share the model family except where the
  page says otherwise: [B6](anisotropy.md) fits an Osipkov–Merritt model to a
  Michie cluster, and [B4](binary-mass-function.md) ignores the period–mass-ratio
  coupling of its truth.

Adding observational realism (errors, incompleteness, field membership) across the
demos is the next step; see [the throughline](throughline.md) for why the
degeneracies survive it while the measured error bars are optimistic ceilings.
```

## Running the demos

[B4](binary-mass-function.md), until its rebuild, needs the `experimental`
optional dependencies (optax):

```bash
env -u VIRTUAL_ENV uv pip install -e ".[dev,experimental]"

# each demo is a gated CLI (exits nonzero on a recovery-gate failure)
# --- Batch B (kinematic recovery) ---
python scripts/demo_cross_engine.py        # B1 (~40 s)
python scripts/demo_delta_recovery.py      # B2 Fisher-scoring fit, 7 frozen checks (~1.5 min; --pulls N adds ~3 s per mock)
python scripts/demo_delta_recovery_bias.py # B2d pseudo-true (delta*, W0*) for a wrong IMF slope (~7.5 min)
python scripts/demo_halo_core.py           # B3 (~4-7 min; --pulls N adds ~33 s per mock)
# --- Batch C (binaries, environment IMF, structure, diagnostics) ---
python scripts/demo_binary_energy_budget.py  # B9 (~2.6 min)
python scripts/demo_king_concentration.py    # B11 (~6.5 min)
python scripts/demo_diff_diagnostics.py      # B10 (~90 s)
python scripts/demo_birth_environment.py     # B5 (~10 s)
python scripts/demo_binary_mass_function.py  # B4 (ZAMS relations in-package via progenax.stellar)
python scripts/demo_binary_dynamical_mass.py # B12 (~90 s; kinematic companion to B4)
python scripts/demo_anisotropy.py            # B6 (~5 min)
python scripts/demo_tidal_radius.py          # B7 (~2.5 min)
python scripts/demo_rotation.py              # B8 (~30 s)
```

Figures are written to `validation/plots/` (a gitignored, regeneratable
artifact); the copies embedded on these pages live in
`docs/website/60-science-demos/figures/`.
