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
  - yes, to $\le3\times10^{-10}$ (a consistency check)
* - [IMF + equipartition](imf-equipartition.md) (B2)
  - Can IMF slope $\alpha$ be recovered from one cluster’s component counts and kinematics?
  - $(\alpha,\ \delta,\ W_0)$; revised single-catalogue experiment under qualification
* - [Halo + core](halo-core.md) (B3)
  - Can a two-population cluster's mass split, anisotropy radius and halo size be recovered from its stars?
  - $(t,\ r_a,\ r_h)$ to $0.5$, $0.8$ and $0.5$ per cent from $3\times10^4$ stars; counts set $t$ and $r_h$, velocities $r_a$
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
  - exactly ($Q_{\rm com}=1/2$ to $4\times10^{-16}$); binding $12$–$2200\times|W_{\rm com}|$ at $N_{\rm sys}=2000$, scaling as $1/N_{\rm sys}$
* - [King structure and mass](king-concentration.md) (B11)
  - What do star counts and velocities each measure?
  - counts fix $(W_0, r_c)$ ($\rho=-0.90$); velocities fix $M$ ($\sigma(\ln M)=0.063$) but not that ridge
* - [Differentiable diagnostics](diff-diagnostics.md) (B10)
  - Can the substructure $\mathcal{Q}$ and mass segregation $\Lambda_{\rm MSR}$ be computed exactly and differentiated?
  - yes: equal to SciPy to $4\times10^{-16}$; derivatives match finite differences within their error bound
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
  - What does an Osipkov–Merritt fit say about a Michie cluster's $r_a$?
  - $r_a=11.0$ pc vs true $6$ ($5.1\sigma$) with no visible misfit; rejecting OM at $3\sigma$ needs $1.5\times10^4$ proper motions
* - [Tidal radius](tidal-radius.md) (B7)
  - Recover $r_t$ from the outskirts, edge shape unknown?
  - yes: $\sigma(r_t)/r_t=5.8\%$ ($1.6\%$ if $g$ were known)
* - [Rotation + projection](rotation.md) (B8)
  - Recover the rotation strength from $\langle v_{\rm los}\rangle$?
  - only $\lambda\sin i=0.507\pm0.012$ (truth $0.520$); $\lambda\le1$ gives $i>30.5^\circ$
* - [Optimal experimental design](optimal-design/index.md) (B14)
  - *Pre-data:* where to spend a star budget to pin $r_a$, and how deep to weigh $M$?
  - PMs to the outskirts ($3.66\times$ fewer stars); an **interior** optimal survey depth for $M_{\rm dyn}$
```

## The shared method: physics-direct differentiable inference

The demos share one inference layer (`scripts/_demo_inference.py`): forward-sample
mock stars at truth *once*, compress them to binned kinematic summaries with honest
finite-$N$ standard errors, evaluate a Gaussian/Poisson likelihood against the
model's *analytic* prediction (so gradients flow only through the prediction, not a
resampled data side), then optimize with Adam and quantify with the Gauss-Newton
Fisher (and, where affordable, blackjax NUTS). The full four-step recipe — with the
$\sqrt{6n}$ pooled-dispersion estimator, the likelihood, and the binned-expectation
predictor — is derived once in
[**The scientific throughline → the shared method**](throughline.md#sec-shared-method).

## Honest scope — these are clean-mock methods showcases

```{warning}
The demos demonstrate the **inference machinery on mock data drawn from the same
model family**, with deliberately idealized observations. They do **not** claim
recovery from real data. With few exceptions, the demos do not model:

- **line-of-sight projection** — most kinematic observables are the full 3-D
  $\sigma_{1\mathrm D}(r)$ and $\beta(r)$, not projected/proper-motion quantities
  ([B8](rotation.md) is the exception that *introduces* a projection helper — the
  realism-axis bridge);
- **measurement errors or selection / incompleteness** — every star is observed
  with its exact phase-space coordinates;
- **model misspecification of the family** — truth and fit usually share the same
  generative model (the deliberate exceptions are [B2d](imf-equipartition.md)'s
  wrong-IMF curve, [B4](binary-mass-function.md)'s wrong $P$–$q$ coupling, and
  [B6](anisotropy.md)'s OM-vs-Michie misfit — each *reported* as the result);
- **Calibrated posteriors** — a non-divergent NUTS run or agreement of its mean
  with an MLE does not establish mixing or calibration. Each posterior claim
  needs its own chain diagnostics; simulation-based calibration remains separate.

Adding full observational realism (projection, errors, incompleteness) across all
demos is the natural next arc; see [the throughline](throughline.md) for why the
*degeneracies* survive it while the *measurable* numbers are optimistic ceilings.
```

## Running the demos

The inference layer needs the `experimental` optional dependencies (blackjax for
NUTS, optax for Adam):

```bash
env -u VIRTUAL_ENV uv pip install -e ".[dev,experimental]"

# each demo is a gated CLI (exits nonzero on a recovery-gate failure)
# --- Batch B (kinematic recovery) ---
python scripts/demo_cross_engine.py        # B1 (~40 s)
python scripts/demo_delta_recovery.py      # B2 headline MLE + Fisher (minutes)
python scripts/demo_delta_recovery.py --run-nuts   # + the ~52 min NUTS corner
python scripts/demo_delta_recovery_bias.py # B2 wrong-IMF curve + robustness grid
python scripts/demo_halo_core.py           # B3 (~3.5 min; --pulls N adds ~48 s per mock)
# --- Batch C (binaries, environment IMF, structure, diagnostics) ---
python scripts/demo_binary_energy_budget.py  # B9 (~2.7 min)
python scripts/demo_king_concentration.py    # B11 (~6.5 min)
python scripts/demo_diff_diagnostics.py      # B10 (~90 s)
python scripts/demo_birth_environment.py     # B5 (~10 s)
python scripts/demo_binary_mass_function.py  # B4 (ZAMS relations in-package via progenax.stellar)
python scripts/demo_binary_dynamical_mass.py # B12 (~90 s; kinematic companion to B4)
python scripts/demo_anisotropy.py            # B6 (~6 min)
python scripts/demo_tidal_radius.py          # B7 (~2.5 min)
python scripts/demo_rotation.py              # B8 (~20 s)
```

Figures are written to `validation/plots/` (a gitignored, regeneratable
artifact); the copies embedded on these pages live in
`docs/website/60-science-demos/figures/`.
