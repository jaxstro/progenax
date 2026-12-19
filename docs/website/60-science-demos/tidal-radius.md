---
title: Tidal radius from the outskirts (B7)
description: "The truncation radius of a King-like (LIMEPY) cluster measured from unbinned on-sky positions against a uniform field, with the shape of the edge fitted at the same time. Fitting the edge shape raises the fractional error of the tidal radius from 1.6 to 5.8 per cent (the two are correlated at 0.96); data inside half the tidal radius say almost nothing about it."
---

# Tidal radius from the outskirts (B7)

This demo measures the truncation radius $r_t$ of a King-like cluster from the
projected radii of its stars, against a uniform field, without assuming the
shape of the edge. The truncation parameter $g$ of the lowered isothermal (LIMEPY)
family {cite:p}`Gieles2015` is fitted together with $r_t$. It then converts the
fitted radius to a Galactocentric distance under the additional assumption
$r_t=r_J$ for a circular orbit around a point-mass host. The density edge alone
does not establish tidal filling or an orbit.

## The physics

Near the edge of a lowered isothermal model the density goes as
$\rho\propto\Psi^{\,g+3/2}$, and the potential $\Psi$ falls linearly to zero at
$r_t$. Projected on the sky, the member surface density therefore vanishes as

```{math}
:label: b7-edge
\Sigma(R)\propto (r_t-R)^{\,g+2}, \qquad R\to r_t ,
```

smoothly for every $g\ge 0$: the Woolley ($g=0$), King ($g=1$) and Wilson
($g=2$) edges are progressively softer. Because the edge is smooth, the
information one star carries about $r_t$ is finite; $r_t$ is a regular parameter
and its error falls as $N^{-1/2}$.

```{important}
:label: imp-b7-sharp-cut
**A profile cut sharply at $r_t$ is not a regular model of the edge.** For a
density truncated abruptly at $r_t$ (for example a truncated
{cite:t}`ElsonFallFreeman1987` law), the projected density falls as
$(r_t-R)^{1/2}$ and the per-star Fisher information on $r_t$ diverges at the cut.
A binned fit then returns an error set by the bin width, not by the stars. This
page replaces an earlier version of the demo that used such a cut.
```

The shape of the edge matters as much as its position. At fixed concentration, a
softer edge drops below a given field level further inside $r_t$, so less of the
edge is seen. And when $g$ is fitted, a softer edge can be traded for a larger
$r_t$: the two are strongly correlated, and the error on $r_t$ grows.

## Data, likelihood and fit

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b7-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $r_t$
  - truncation radius, derived from $(W_0, r_c, g)$ through the Poisson solve; **the science target**
  - **recovered** (truth 33.71 pc)
* - $g$
  - edge shape (LIMEPY truncation parameter)
  - **fitted** (truth 1, King)
* - $W_0$, $r_c$
  - central potential and core radius
  - fitted (truth 7, 1 pc; $r_t/r_c=33.7$)
* - $N$, $\Sigma_f$
  - expected member number; field surface density (uniform)
  - fitted (truth $10^4$; field = 10% of the stars inside $r_t$, $\Sigma_f=0.311$ pc$^{-2}$)
* - data
  - every star's projected radius $R\le R_{\max}=2r_t$, unbinned; members drawn from the model, field uniform in area
  - one mock, seed 0
* - $M_{\rm cl}$, $M_{\rm gal}$
  - used only for the Jacobi step (positions do not depend on mass)
  - known / fixed ($10^5$, $5\times10^{10}\,M_\odot$)
```

The stars are a Poisson point process in $R$ with intensity

```{math}
:label: b7-intensity
\lambda(R) = 2\pi R\,\bigl[N\,\hat\Sigma(R) + \Sigma_f\bigr],
\qquad
\ln L = \sum_i \ln\lambda(R_i) - \bigl(N + \pi R_{\max}^2\Sigma_f\bigr),
```

where $\hat\Sigma$ is the member surface density per star from
[`sky_projection`](../30-api/kinematics.md), and the second form holds while the
trial $r_t\le R_{\max}$. The Fisher information is
$F=\int_0^{R_{\max}}\partial\lambda\,\partial\lambda^{\rm T}/\lambda\,dR$, computed
by Gauss–Legendre panels graded towards the core and towards $r_t$; beyond $r_t$
only the field remains and its contribution is exact. The derivatives of
$\hat\Sigma$ and of $r_t$ go through the Poisson solve in forward mode, and
$\sigma(r_t)^2 = J F^{-1} J^{\rm T}$ with $J=\partial r_t/\partial\theta$.

The fit is Fisher scoring with the forecast information of the design model,
started a few $\sigma$ from the truth (an observer's field estimate from the outer
annulus), and stops when every component of the step $F^{-1}\nabla\ln L$ is
below $10^{-6}\sigma$. The quoted error bar uses $F$ evaluated at the estimate.

## Retained result (2026-12-18)

Measured 2026-12-18 (CPU, float64, one mock, wall 2.5 to 5 min depending on the
machine's load; Progenax `fix/v0.1-hardening-2` after bfdf8b21, run from
`scripts/demo_tidal_radius.py`, ALL PASS).

```{list-table}
:header-rows: 1
:label: tbl-b7-result

* - quantity
  - value
* - forecast $\sigma(r_t)/r_t$, $g$ fitted
  - **5.75%** ($\sigma(g)=0.078$, correlation of $r_t$ and $g$: $+0.960$)
* - forecast $\sigma(r_t)/r_t$, $g$ known
  - 1.62%
* - quadrature
  - doubling the Gauss–Legendre order changes $\sigma(r_t)$ by $6\times10^{-10}$, and
    the footprint table below by at most $7\times10^{-8}$
* - fit of the mock ($10039$ members, $4273$ field stars)
  - $r_t = 34.67\pm2.04$ pc (truth 33.71, pull $+0.47$); $g=1.040\pm0.078$; converged in 7 steps
* - joint check
  - $\chi^2_5 = 7.87$ against the truth (gate $<20.5$)
```

How far out the data must reach (forecast, 10% field). Each footprint has its own
quadrature: the panels of the full-footprint rule are cut at $R = X r_t$, so the
member information is integrated exactly to the survey edge:

```{list-table}
:header-rows: 1
:label: tbl-b7-footprint

* - data out to $R/r_t$
  - 0.5
  - 0.75
  - 0.9
  - 1.0
  - 1.5
  - 2.0
* - $\sigma(r_t)/r_t$, $g$ fitted
  - 37.7%
  - 12.0%
  - 8.2%
  - 7.1%
  - 6.0%
  - 5.8%
* - $\sigma(r_t)/r_t$, $g$ known
  - 4.3%
  - 2.3%
  - 1.9%
  - 1.8%
  - 1.7%
  - 1.6%
```

Data inside half of $r_t$ constrain $r_t$ only through the assumed profile family.
Most of the information comes from the outer half; extending the survey past $r_t$
helps by measuring the field, which the edge stars must be separated from.

A Monte Carlo check of this forecast (400 mock catalogues of this design,
all five parameters fitted) is part of the progenax methods paper, in
preparation.

### From $r_t$ to the Galactocentric distance

If the fitted edge is the Jacobi radius of a circular orbit around a point-mass
host {cite:p}`King1962`,

```{math}
:label: b7-jacobi
r_t = R_{\rm gal}\left(\frac{M_{\rm cl}}{3 M_{\rm gal}}\right)^{1/3}
\;\Longrightarrow\;
R_{\rm gal} = r_t\left(\frac{3 M_{\rm gal}}{M_{\rm cl}}\right)^{1/3},
```

so $\sigma(R_{\rm gal})/R_{\rm gal}=\sigma(r_t)/r_t$ when the masses are known.
For $M_{\rm cl}=10^5\,M_\odot$ and $M_{\rm gal}=5\times10^{10}\,M_\odot$ the fitted
$r_t$ gives $R_{\rm gal}=3.97\pm0.23$ kpc (it round-trips through
`jacobi_radius`). This conversion is not an orbital measurement: it inherits the
host model, both masses, the circular orbit, and the identification of the LIMEPY
edge with the Jacobi radius.

## Figure

:::{figure} figures/demo_tidal_radius.png
:label: sci-tidal-radius
:width: 100%

**Tidal radius from the outskirts** (`scripts/demo_tidal_radius.py`, ALL PASS).
**(a)** The mock's surface density (binned for display only; the fit uses every
star's radius) with the fitted members-plus-field model and $\hat r_t$.
**(b)** Forecast $\sigma(r_t)/r_t$ when the data stop at $R_{\max}$, with $g$
fitted and with $g$ known. **(c)** The forecast $1\sigma$ and $2\sigma$ ellipses of
$(r_t, g)$ at the truth and the fit of the mock: fitting the edge shape stretches
the error on $r_t$ along the ridge, $\sigma(r_t)/r_t = 5.75\%$ against $1.62\%$
with $g$ known.
:::

## Caveats

```{warning}
- **One profile family.** The truth and the fit are both isotropic LIMEPY
  models; $g$ covers Woolley-to-Wilson edges, but a cluster with an extended
  envelope of unbound or escaping stars is a different model.
- **Uniform, known-shape field.** The field is uniform in area; a field with a
  gradient across the footprint, or incomplete membership, is not modelled.
- **Complete census.** Every star inside $R_{\max}$ is detected; crowding
  losses in the core are not modelled.
- **Point-mass host, circular orbit, known masses for the Jacobi step.** A
  realistic Galaxy, an eccentric orbit, or an uncertain cluster mass changes
  $R_{\rm gal}$; the mass uncertainty would dominate its error.
- **One mock.** The pull of a single catalogue is illustrative; calibration of
  the error bar needs many mocks (see above).
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_tidal_radius.py
```

## References

The lowered isothermal (LIMEPY) models are {cite:t}`Gieles2015`; the
tidal/Jacobi radius is {cite:t}`King1962`; the truncated EFF law of the earlier
version is {cite:t}`ElsonFallFreeman1987`. The Jacobi-radius derivation and
progenax's `apply_tidal_truncation` are on the
[tidal & substructure](../10-theory/tidal-and-substructure/tidal.md) page.
