---
title: Baumgardt, De Marchi & Kroupa (2008)
description: Annotated reference for H. Baumgardt et al. — Evidence for primordial mass segregation in globular clusters.
---

# Baumgardt, De Marchi & Kroupa (2008)

```{admonition} Evidence for primordial mass segregation in globular clusters
:class: note

**Authors.** H. Baumgardt, G. De Marchi, P. Kroupa

**Reference.** *The Astrophysical Journal* **685, 247** (2008).

**DOI.** [10.1086/590488](https://doi.org/10.1086/590488)
```

## Abstract (paraphrased)

Demonstrates that primordial mass segregation can explain both the IMF-slope-vs-concentration trend and the depletion of low-mass stars in globular clusters. progenax uses this paper as the physical motivation for primordial segregation; the implemented energy-ordered IC machinery is exposed through the `progenax.cluster` layer.

## Use in progenax

- [](../../10-theory/tidal-and-substructure/mass-segregation.md) — energy-ranked algorithm, two released routes
- `progenax.energy_sorted_segregation` — the PRIMORDIAL energy-ordered generator (public API)
- `MultiComponentCluster.from_mass_segregation(delta)` — the separate *differentiable* equilibrium route (not from this paper; equipartition law $w_j = \mu_j^{-\delta}$ after Gieles & Zocchi 2015)

## Notes

The canonical primordial segregation IC algorithm: most massive stars onto
the most bound orbits of an equilibrium pool, with bin widths proportional
to cumulative mass.

**Implementation.** progenax's `energy_sorted_segregation` follows the
published recipe: a random entry of each star's cumulative-mass slice of an
energy-sorted pool longer than $N\langle m\rangle/m_{\rm low}$ (shorter pools
are refused). The paper's pool-size condition is what makes the slices disjoint
and non-empty, so stars never share an orbit. Registered as
`EQ-BAUMGARDT2008-*` in the equation registry.

The historical λ_seg catalog blend that once smoothed this construction was
retired in the 2026-06 unified redesign (its intermediate states drift from
per-mass-group virial balance); differentiable segregation control now comes
from the equilibrium `MultiComponentCluster.from_mass_segregation` route.
