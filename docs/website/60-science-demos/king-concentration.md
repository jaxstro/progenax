---
title: King structure and mass from counts and velocities (B11)
description: "A King cluster's concentration, core radius and mass from projected star counts against a field and 500 line-of-sight velocities, with the exact projected likelihoods. Counts fix the structure (concentration to 0.052, core radius to 0.026 pc, correlation -0.90) and carry no information on the mass; the velocities measure the mass to 6.3 per cent, but their own concentration-core radius ellipse lies along the same ridge, so they shrink the structural ellipse by only 0.4 per cent."
---

# King structure and mass from counts and velocities (B11)

This demo asks what each observable channel of a King {cite:p}`King1966` cluster
measures. Projected star counts against a field fix the structure, the
concentration $W_0$ and the core radius $r_c$, and say nothing about the mass.
Line-of-sight velocities of a few hundred members measure the mass. They do not
break the strong correlation between $W_0$ and $r_c$ that the counts leave,
because their own constraint on $(W_0, r_c)$ lies along the same ridge.

## The physics

A King model is the $g=1$ member of the lowered isothermal (LIMEPY) family
{cite:p}`Gieles2015`. It is fixed by three numbers: $W_0$, the central potential
in units of the velocity scale, which sets the shape of the profile and the ratio
$r_t/r_c$; $r_c$, the physical scale; and the mass $M$, which with $r_c$ sets the
velocity scale through the Poisson equation. In projection,

```{math}
:label: b11-channels
\Sigma(R) = \frac{N}{r_c^{2}}\,\hat\Sigma\!\left(\frac{R}{r_c};\,W_0\right),
\qquad
\sigma_{\rm los}^{2}(R) = \frac{G M}{r_c}\,\hat s^{2}\!\left(\frac{R}{r_c};\,W_0\right),
```

so the star counts depend on $(W_0, r_c)$ only, while the velocities depend on
$(W_0, r_c)$ through the shape of the dispersion profile and on $M/r_c$ through its
amplitude. The full line-of-sight velocity distribution at each $R$, not only its
second moment, enters the likelihood below.

```{important}
:label: imp-b11-ridges
**Counts fix the structure; velocities fix the mass; neither breaks the
$W_0$–$r_c$ correlation of the other.** A more concentrated model with a smaller
core reproduces nearly the same count profile ($\rho=-0.90$). The velocities alone
constrain $(W_0, r_c)$ some thirty times more weakly, along a ridge in the same
direction ($\rho=-0.98$), so adding them to the counts shrinks the structural
ellipse by only $0.36\%$. What they add is the mass, which the counts cannot see
at all.
```

## Data, likelihood and fit

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b11-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $W_0$, $r_c$
  - concentration and core radius; **science targets**
  - **fitted** (truth 7, 1 pc; $r_t = 33.71$ pc)
* - $M$
  - cluster mass; sets the velocity scale; **science target**
  - **fitted** as $\ln M$ (truth $10^5\,M_\odot$)
* - $A$
  - expected number of members in the footprint
  - fitted as $\ln A$ (truth $10^4$)
* - counts
  - all stars at projected radius $R\le r_t$ in 20 annuli: a disk to $0.05\,r_c$, then log-spaced to $r_t$; members drawn from the model, field uniform in area
  - one mock, seed 0
* - field
  - uniform surface density, 10% of the stars in the footprint
  - known (1111 stars expected)
* - velocities
  - line-of-sight velocities of 500 members chosen at random, each with a Gaussian error of $1\ {\rm km\,s^{-1}}$
  - same mock
* - $g$, distance
  - King edge; radii in pc and velocities in km s$^{-1}$ (distance known)
  - known / fixed
```

The counts in annulus $b$ are Poisson with mean $\mu_b(W_0, r_c, A)+\beta_b$, where
$\mu_b = A\int_b 2\pi R\,\hat\Sigma\,dR$ (Gauss–Legendre, 8 nodes per annulus) and
$\beta_b$ is the field. Each velocity star contributes the probability of its
measured velocity given its radius,

```{math}
:label: b11-velocity
L_e(v\mid R) = \frac{1}{\Sigma(R)}\int f_{\rm los}(v', R)\,
\frac{e^{-(v-v')^{2}/2\epsilon^{2}}}{\sqrt{2\pi}\,\epsilon}\,dv' ,
```

the projected King line-of-sight distribution convolved with the measurement error
$\epsilon$, from [`sky_projection`](../30-api/kinematics.md). Both are exact: no
Gaussian approximation to the velocity distribution and no moments.

The forecast is the expected Fisher information of each channel at the truth:
$F_c=\sum_b\partial\mu_b\,\partial\mu_b^{\rm T}/(\mu_b+\beta_b)$ for the counts, and
$F_v = N_v\int p(R)\,dR\int s\,s^{\rm T}L_e\,dv$ with $s=\partial\ln L_e/\partial\theta$
for the velocities, by Gauss–Legendre quadrature in $R$ (5 nodes per annulus) and
$v$ (panels over the bulk of the distribution, then panels no wider than
$\epsilon$ across the escape speed, where the error-free distribution ends). The
derivatives go through the Poisson solve and the projections in forward mode.

The fit is Fisher scoring with the forecast information, started 1 to $2\sigma$
from the truth in every parameter, and stops when every component of the step
$F^{-1}\nabla\ln L$ is below $10^{-6}\sigma$. The quoted error bars and pulls use
the expected information at the estimate.

## Retained result (2026-12-18)

Measured 2026-12-18 (CPU, float64, one mock, wall $\approx 6.5$ min; Progenax
59a23702, run from `scripts/demo_king_concentration.py`, ALL PASS).

```{list-table} Forecast at the truth
:header-rows: 1
:label: tbl-b11-forecast

* - channel
  - $\sigma(W_0)$
  - $\sigma(r_c)$ [pc]
  - correlation of $W_0$ and $r_c$
  - $\sigma(\ln M)$
* - counts only
  - 0.0515
  - 0.0262
  - $-0.902$
  - unconstrained
* - velocities only
  - 1.518
  - 0.759
  - $-0.981$
  - 0.117
* - counts + velocities
  - 0.0515
  - 0.0261
  - $-0.902$
  - 0.0626
```

Adding the velocities shrinks the $(W_0, r_c)$ ellipse area by $0.36\%$. The counts
halve the mass error of the velocities ($0.117\to0.063$) by fixing the structure
that the velocities alone leave loose. The counts' information on $\ln M$ is
$10^{-29}$ of the velocities': none, as eq. {eq}`b11-channels` requires.

```{list-table} Fit of the mock (10039 members, 1026 field stars; 8 scoring steps)
:header-rows: 1
:label: tbl-b11-fit

* - parameter
  - truth
  - fit
  - pull
* - $W_0$
  - 7
  - $6.949\pm0.052$
  - $-0.98$
* - $r_c$
  - 1 pc
  - $1.025\pm0.027$ pc
  - $+0.93$
* - $\ln A$
  - 9.2103
  - $9.209\pm0.010$
  - $-0.14$
* - $\ln M$
  - 11.5129
  - $11.526\pm0.063$
  - $+0.21$
```

The joint $\chi^2_4$ of the fit against the truth is 1.03 (gate $<18.5$). The
opposite signs of the $W_0$ and $r_c$ pulls are the ridge: the mock fell along the
direction the counts resolve worst.

- **Quadrature.** Doubling every node count (counts, velocity radii, velocity
  speeds) changes every reported $\sigma$ by at most $4\times10^{-8}$; the
  convolved line-of-sight distribution integrates to 1 within $5\times10^{-10}$ at
  every node radius.

A Monte Carlo check of this forecast (100 mock catalogues at $W_0=7$ and at
$W_0=11$, all four parameters fitted) is part of the progenax methods paper, in
preparation.

## Figure

:::{figure} figures/demo_king_concentration.png
:label: sci-king-concentration
:width: 100%

**King structure and mass from counts and velocities**
(`scripts/demo_king_concentration.py`, ALL PASS). **(a)** The mock's projected
counts per unit area in the 20 annuli ($\sqrt N$ errors), the fitted members plus
field, and the known field level. **(b)** The 500 line-of-sight velocities and the
fitted $\pm\sigma_{\rm los}$ profile including the $1\ {\rm km\,s^{-1}}$ error.
**(c)** The forecast $1\sigma$ and $2\sigma$ ellipses of $(W_0, r_c)$ from the
counts alone and from counts plus velocities (indistinguishable), the direction of
the velocity-only ellipse, which is thirty times longer ($\sigma(W_0)=1.52$), the
truth and the fit: the two channels' ridges are parallel, and the velocities
shrink the ellipse by $0.36\%$.
:::

## Caveats

```{warning}
- **One profile family.** Truth and fit are both isotropic, single-mass King
  models. Mass segregation, anisotropy or a different edge ($g\neq1$, see
  [B7](tidal-radius.md)) are different models.
- **Known uniform field, clean velocity sample.** The field is uniform in area
  and known; the velocity stars are all members, chosen at random. A real
  spectroscopic sample is selected in magnitude and radius and includes field
  stars and binaries, which inflate the dispersion.
- **Complete counts.** Every star inside $r_t$ is detected; crowding losses in
  the core are not modelled.
- **Known distance.** $r_c$ in pc and the mass scale both assume it.
- **One mock.** Its pulls are illustrative; the calibration of the error bars
  needs many mocks (see above).
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_king_concentration.py
```

## References

The King model is {cite:t}`King1966`; the lowered isothermal (LIMEPY) family and
its $g=1$ King limit are {cite:t}`Gieles2015`. The projected densities and
velocity distributions are documented under
[`sky_projection`](../30-api/kinematics.md); the King profile's $c(W_0)$ check
against King (1966) is on the [physics-tests](../50-validation/physics-tests.md)
page.
