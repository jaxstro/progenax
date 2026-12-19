---
title: Binary energy budget (B9)
description: "A cluster with primordial binaries carries two energies: the virial balance of the system centres of mass, and the orbital binding of the binaries. build_binary_cluster sets the virial ratio of the centres to one half exactly (to float64 rounding) and leaves the binaries untouched; the virial ratio of the resolved stars scatters about one half only through the binaries' orbital phases (11 placements, KS p = 0.74). With 2000 systems the binaries hold 23 to 4400 times the cluster's own binding energy, a ratio that falls inversely with the number of systems."
---

# Binary energy budget (B9)

A cluster with primordial binaries carries two energies. One is the binding of
the cluster itself, carried by the motions of the system centres of mass; the
other is the orbital binding of the binaries. `build_binary_cluster` treats each
binary as a point mass at its centre of mass, scales those centres to the
requested virial ratio $Q = 1/2$, and then places the two stars on their Kepler
orbit about the centre {cite:p}`Kuepper2011`. The orbital binding is
therefore a separate store that the virial scaling never touches. This demo
checks that separation exactly, checks that the binaries recovered from the
stars' phase-space coordinates follow the laws they were drawn from, and
explains the virial ratio of the resolved stars.

## The physics

`binary_energy_budget` splits the energy of the resolved stars into

```{math}
:label: b9-split
E = \underbrace{T_{\rm com} + W_{\rm com}}_{\text{cluster}}
  \;+\; \underbrace{\sum_b \Bigl(\tfrac12 \mu_b v_{{\rm rel},b}^2 - \frac{G m_{1,b} m_{2,b}}{r_b}\Bigr)}_{E_{\rm int}}
  \;+\; E_{\rm tidal},
```

with $\mu_b$ the reduced mass, $v_{{\rm rel},b}$ and $r_b$ the relative velocity
and separation of binary $b$, and $E_{\rm tidal}$ the quadrupole energy of each
binary in the field of the rest of the cluster. Each binary's term is its Kepler
energy $-G m_1 m_2 / 2a$. The kinetic energy splits exactly,
$T = T_{\rm com} + \sum_b \tfrac12 \mu_b v_{{\rm rel},b}^2$, so the virial ratio
of the system centres, $Q_{\rm com} = T_{\rm com}/|W_{\rm com}|$, can be
recovered from the stars alone.

The virial ratio of the resolved stars, $Q_{\rm res} = T/|W|$, is a different
quantity. A bound binary is in virial balance only on time average,
$\langle T_b\rangle = |\langle W_b\rangle|/2$; at a given instant its ratio is
$T_b/|W_b| = 1 - r/2a$, which runs from $(1-e)/2$ at apocentre to $(1+e)/2$ at
pericentre. When the binaries' energies dominate the sums, as they do here,
$Q_{\rm res}$ is set by the orbital phases at which the few most bound binaries
happen to be caught.

The binding ratio $|E_{\rm int}|/|W_{\rm com}|$ is not a property of the
population alone. At fixed cluster radius and population, $E_{\rm int}$ grows as
the number of systems $N_{\rm sys}$ and $W_{\rm com}$ as $N_{\rm sys}^2$, so the
ratio scales as $1/N_{\rm sys}$. The values below belong to $N_{\rm sys} = 2000$.

## What is built

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b9-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - cluster
  - EFF profile {cite:p}`ElsonFallFreeman1987`, $a = 1$ pc, $\gamma = 2.5$, $r_t = 15$ pc; $N_{\rm sys} = 2000$ system centres scaled to $Q = 1/2$
  - fixed
* - primaries
  - Maschberger IMF, $\alpha = 2.3$, $0.08$–$100\,M_\odot$
  - fixed
* - companions (sweeps)
  - independent laws: $q$ uniform on $[0.3, 1]$; $\log P$ uniform in a band; eccentricity thermal below each pair's Roche ceiling ([eccentricity laws](../10-theory/binaries/eccentricity.md))
  - fixed
* - period sweep
  - bands of half-width $0.25$ dex centred on $\log_{10}(P/{\rm d}) = 1.5, 2.5, 3.5, 4.5, 5.5$, at $f_b = 0.5$
  - swept
* - binary-fraction sweep
  - $f_b = 0.1, 0.3, 0.5, 0.7, 1.0$ with $\log_{10}(P/{\rm d})$ uniform on $[1.5, 5.5]$
  - swept
* - environment pair
  - the same {cite:t}`MoeDiStefano2017` population (`MoeCompanions`, same random key) in the EFF cluster and in a King cluster, $W_0 = 7$, $r_c = 1$ pc {cite:p}`King1966`
  - fixed
```

**Exact identities.** Each is gated at the float64 rounding bound of its sum,
$(n-1)\epsilon$ for $n$ terms:

- $Q_{\rm com}$ recovered from the resolved stars equals the requested $1/2$;
- $T = T_{\rm com} + T_{\rm int}$;
- the same random key gives the same $E_{\rm int}$ in the EFF and King clusters;
- the budget's $E_{\rm int}$ equals the sum of the per-binary Kepler energies.

**The population, recovered from the stars.** For every binary, $a$ follows
from the orbital energy, $P = 2\pi\sqrt{a^3/GM_b}$, and $e$ from the
Runge–Lenz vector. Each test is gated at $p > 0.01$:

- $\log P$ is uniform in the band it was drawn from (Kolmogorov–Smirnov, KS);
- $(e/e_{\max})^2$ is uniform, with $e_{\max}(P, m_1, m_2)$ the Roche ceiling
  of each pair from its recovered period and masses (KS);
- $q$ is uniform on $[0.3, 1]$ (KS);
- the number of binaries is binomial with the requested $f_b$ ($\chi^2$ over
  the sweeps), and $f_b = 1$ gives every system a companion;
- $Q_{\rm res}$ is explained by random orbital phases: for each cluster the mean
  anomalies are redrawn 2000 times with everything else held fixed, Kepler's
  equation is solved, and the observed $Q_{\rm res}$ is placed in that
  distribution. The 11 independent placements must be uniform (KS).

## Retained result (2026-12-18)

Measured 2026-12-18 (CPU, float64, wall 2.6 min; Progenax `fix/v0.1-hardening-2`,
run from `scripts/demo_binary_energy_budget.py`, ALL PASS). Energies are in erg.

```{list-table} The two energies in each cluster ($N_{\rm sys} = 2000$)
:header-rows: 1
:label: tbl-b9-result

* - cluster
  - binaries
  - $Q_{\rm res}$ (phase 68% range)
  - $N_{\rm eff}$
  - $|E_{\rm int}|$
  - $|W_{\rm com}|$
  - ratio
* - $\log P = 1.5$
  - 994
  - $0.476$ ($0.444$–$0.551$)
  - $26.7$
  - $2.32\times10^{49}$
  - $1.21\times10^{46}$
  - $1919$
* - $\log P = 2.5$
  - 993
  - $0.422$ ($0.431$–$0.555$)
  - $8.7$
  - $1.60\times10^{49}$
  - $1.98\times10^{46}$
  - $811$
* - $\log P = 3.5$
  - 962
  - $0.512$ ($0.425$–$0.537$)
  - $28.8$
  - $7.85\times10^{47}$
  - $9.98\times10^{45}$
  - $78.6$
* - $\log P = 4.5$
  - 960
  - $0.491$ ($0.449$–$0.541$)
  - $18.2$
  - $2.75\times10^{47}$
  - $1.22\times10^{46}$
  - $22.5$
* - $\log P = 5.5$
  - 1045
  - $0.324$ ($0.311$–$0.612$)
  - $2.8$
  - $1.35\times10^{47}$
  - $1.17\times10^{46}$
  - $11.6$
* - $f_b = 0.1$
  - 203
  - $0.759$ ($0.321$–$0.608$)
  - $5.2$
  - $1.50\times10^{48}$
  - $8.19\times10^{45}$
  - $183$
* - $f_b = 0.3$
  - 597
  - $0.598$ ($0.412$–$0.578$)
  - $6.8$
  - $3.92\times10^{48}$
  - $1.34\times10^{46}$
  - $292$
* - $f_b = 0.5$
  - 980
  - $0.589$ ($0.440$–$0.550$)
  - $30.8$
  - $2.51\times10^{48}$
  - $1.28\times10^{46}$
  - $197$
* - $f_b = 0.7$
  - 1431
  - $0.507$ ($0.421$–$0.567$)
  - $17.4$
  - $5.73\times10^{48}$
  - $1.63\times10^{46}$
  - $351$
* - $f_b = 1.0$
  - 2000
  - $0.436$ ($0.397$–$0.549$)
  - $11.9$
  - $8.67\times10^{48}$
  - $2.11\times10^{46}$
  - $411$
* - EFF, Moe & Di Stefano
  - 468
  - $0.500$ ($0.355$–$0.629$)
  - $1.5$
  - $2.79\times10^{49}$
  - $1.28\times10^{46}$
  - $2182$
* - King, Moe & Di Stefano
  - 468
  - $0.500$ ($0.353$–$0.625$)
  - $1.5$
  - $2.79\times10^{49}$
  - $1.88\times10^{46}$
  - $1479$
```

$N_{\rm eff} = (\sum_b |E_b|)^2 / \sum_b E_b^2$ is the effective number of
binaries that carry the orbital binding.

**The separation is exact.** In all 12 clusters $|Q_{\rm com} - 1/2| \le
4.4\times10^{-16}$, at $10^{-6}$ of the rounding bound; the kinetic split holds at
$1.4\times10^{-3}$ of its bound; the EFF and King clusters built with the same key
have the same $E_{\rm int}$ to $5.8\times10^{-4}$ of the rounding of the stars'
separations. The tidal term, computed directly pair by pair over systems, is at
most $5.3\times10^{-9}$ of $|W_{\rm com}|$ and equals $E - E_{\rm com} - E_{\rm int}$
to $4\times10^{-5}$ of that difference's rounding bound: the binaries are far
smaller than the distances over which the cluster potential changes.

**The binaries are the ones that were asked for.** Pooled over the 10 sweep
clusters (10165 binaries), the recovered periods fill their bands with no
excursion outside ($p = 0.19$); the eccentricities are thermal below each pair's
Roche ceiling ($p = 0.47$), with ceilings from $0.862$ to $1.000$ and no pair in
contact even when circular; the mass ratios are uniform ($p = 0.72$); and the
binary counts are binomial ($\chi^2_9 = 13.5$, $p = 0.14$). No pair has
$a(1-e) < R_1 + R_2$ at birth.

**The resolved ratio is set by orbital phases.** $Q_{\rm res}$ ranges from $0.32$
to $0.76$ while $Q_{\rm com} = 1/2$. Its placements in the phase-redrawn
distributions, $0.12$ to $0.97$, are uniform ($p = 0.74$). The spread is widest
where few binaries carry the binding: $N_{\rm eff} = 1.5$ for the
{cite:t}`MoeDiStefano2017` population, whose binding is dominated by its one or
two most bound pairs. $Q_{\rm res}$ measures the phases of those binaries,
not the dynamical state of the cluster.

**The binaries hold more energy than the cluster.** $|E_{\rm int}|/|W_{\rm com}|$
runs from $11.6$ (wide binaries, $\log P = 5.5$) to $2182$ (the Moe & Di Stefano
population) at $N_{\rm sys} = 2000$; the Moe & Di Stefano cluster has
$1430\,M_\odot$. At $Q_{\rm com} = 1/2$ the cluster's own binding energy is
$|E_{\rm com}| = |W_{\rm com}|/2$, so the binaries hold $23$ to $4400$ times
it. By the
$1/N_{\rm sys}$ scaling, a cluster of the same radius with 50 times more systems
would have ratios 50 times smaller.

## The environment comparison

The same Moe & Di Stefano population, drawn with the same key, is placed in the
EFF cluster ($r_h = 5.52$ pc) and in the King cluster ($r_h = 3.37$ pc). The
binaries are identical, so $|E_{\rm int}| = 2.79\times10^{49}$ erg in both; the
King cluster is more compact, so $|W_{\rm com}|$ is $1.47$ times larger and the
binding ratio falls from $2182$ to $1479$. The two clusters differ in both
profile and size: the comparison shows how the ratio follows $|W_{\rm com}|$,
not an effect of age or profile family at fixed size.

**Hard and soft binaries.** A binary is soft when its binding $|E_b|$ is below the
mean kinetic energy of the systems it meets, $kT$ with $\tfrac32 kT = T_{\rm com}/N_{\rm sys}$
{cite:p}`Heggie1975`; the one-dimensional dispersion of the centres is
$0.33$–$0.47\ {\rm km\,s^{-1}}$. The period bands centred on $\log P = 1.5$ to
$4.5$ are hard (at most $0.1\%$ soft); the widest band, $\log P = 5.5$, is $28.6\%$
soft. The broad band of the binary-fraction sweep is $0$ to $6.3\%$ soft, and the
Moe & Di Stefano population $6.0\%$ (EFF) and $9.2\%$ (King). Encounters tend to
widen and disrupt soft binaries; that evolution is not followed here.

## Figures

:::{figure} figures/demo_binary_energy_budget.png
:label: sci-b9-sweeps
:width: 100%

**The two energies in the EFF cluster sweeps** (`scripts/demo_binary_energy_budget.py`).
**(a)** Period sweep at $f_b = 0.5$: $Q_{\rm com} = 1/2$ (blue) and $Q_{\rm res}$
(vermilion) with the 68% and 95% ranges from redrawn orbital phases (grey).
**(b)** $|E_{\rm int}|$ falls from $2.3\times10^{49}$ to $1.4\times10^{47}$ erg from
$\log P = 1.5$ to $5.5$, while $|W_{\rm com}| \approx 10^{46}$ erg. **(c)** As (a),
for the binary-fraction sweep. **(d)** $|E_{\rm int}|/|W_{\rm com}|$ against $f_b$,
from $183$ to $411$, and for the Moe & Di Stefano population ($2182$, star).
:::

:::{figure} figures/demo_binary_energy_budget_environment.png
:label: sci-b9-environment
:width: 85%

**The same binaries in two clusters** (same key). **(a)** $|E_{\rm int}|$ is the
same, $2.79\times10^{49}$ erg; $|W_{\rm com}|$ is $1.28\times10^{46}$ erg in the EFF
cluster and $1.88\times10^{46}$ erg in the King cluster. **(b)** The ratio is
$2182$ and $1479$.
:::

## Caveats

```{warning}
- **Initial conditions only.** This is the energy budget at birth. Soft-binary
  ionization, hard-binary hardening and binary burning in the core need an
  N-body evolution, not these initial conditions.
- **The ratios belong to $N_{\rm sys} = 2000$.** They scale as $1/N_{\rm sys}$ at
  fixed radius and population.
- **One realization per cluster.** Each row is one draw; with $N_{\rm eff}$ of a
  few to 30, $|E_{\rm int}|$ and $Q_{\rm res}$ scatter from draw to draw by
  amounts set by the hardest few binaries.
- **Independent laws in the sweeps.** The sweeps use independent $P$, $q$ and
  $e$ with $q \ge 0.3$; only the environment pair uses the coupled Moe &
  Di Stefano law, whose eccentricity ceiling is its own period-only relation.
- **ZAMS radii.** The contact check and the Roche ceilings use zero-age
  main-sequence radii {cite:p}`Tout1996`; evolved stars would need radii from an
  evolution model. Tout's fit covers $0.1$–$100\,M_\odot$ and is extrapolated
  down to the hydrogen-burning limit, $0.08\,M_\odot$.
- **The Roche ceiling is approximate for eccentric orbits.** It applies
  {cite:t}`Eggleton1983`'s lobe, derived for circular orbits, at pericentre. A pair
  that would overfill its lobe even on a circular orbit is drawn circular; none
  occurs here (the smallest ceiling is $0.862$).
- **Moe & Di Stefano below $0.8\,M_\odot$.** Their statistics are fitted from
  $0.8\,M_\odot$ upward; for lighter primaries the environment pair uses the
  $0.8\,M_\odot$ values.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_binary_energy_budget.py
```

## References

The EFF profile is {cite:t}`ElsonFallFreeman1987` and the King model
{cite:t}`King1966`; the coupled binary statistics are {cite:t}`MoeDiStefano2017`;
the separation of the centres' virial scaling from the binaries' orbits is the
McLuster convention {cite:p}`Kuepper2011`; the Roche ceiling uses
{cite:t}`Eggleton1983` lobes and {cite:t}`Tout1996` radii; hard and soft binaries
are {cite:t}`Heggie1975`. The budget is computed by `binary_energy_budget` in
`progenax.binaries`.
