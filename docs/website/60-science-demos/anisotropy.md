---
title: Anisotropy from projected kinematics, under the wrong DF (B6)
description: "An Osipkov-Merritt (OM) model fitted to the projected kinematics of a Michie cluster with ten thousand member positions, 500 radial velocities and 2000 proper motions. The OM fit recovers the radius where orbits turn radial (11.0 pc against the true 10.0 pc, 0.8 standard deviations), but its fixed shape misplaces the anisotropy where the stars are: at the half-mass radius it gives 0.13 plus or minus 0.03 against the true 0.23, 3.7 standard deviations off, while its goodness of fit cannot tell. Rejecting the OM form at 3 sigma in half of surveys needs fifteen thousand proper motions."
---

# Anisotropy from projected kinematics, under the wrong DF (B6)

This demo asks what an observer learns about a cluster's velocity anisotropy
when the anisotropy model they fit is not the one the cluster follows. The
cluster is a {cite:t}`Michie1963` model; the observer fits an Osipkov–Merritt
(OM) model {cite:p}`Merritt1985` to star counts, line-of-sight velocities and
proper motions, as one would for a real cluster. Both models have a parameter
called the anisotropy radius $r_a$, but they are different quantities, so the
demo compares what both models define the same way: the anisotropy profile
$\beta(r)$, and the radius $r_{1/2}$ at which orbits turn from isotropic to radial,
$\beta(r_{1/2}) = 1/2$. It measures how well the OM fit recovers each, how large
the statistical error is when the model is wrong, and how many stars it takes
before the data reject the OM form.

## The physics

Anisotropy is measured by $\beta(r) = 1 - \sigma_t^2/(2\sigma_r^2)$: zero for
isotropic orbits, rising toward 1 when orbits are radial. In the OM model the
distribution function depends on $Q = \mathcal E - L^2/2r_a^2$ alone, with
$\mathcal E$ the positive relative binding energy, and for any density

```{math}
:label: b6-om
\beta_{\rm OM}(r) = \frac{r^2}{r^2 + r_a^2},
```

so $r_a$ is the radius where $\beta = 1/2$, and $\beta \to 1$ far out. The
Michie model is a lowered isothermal with an angular-momentum factor,

```{math}
:label: b6-michie
f(\mathcal E, L) \;\propto\; \exp\!\left(-\frac{L^2}{2 r_a^2 \sigma^2}\right)
              \left[\exp\!\left(\frac{\mathcal E}{\sigma^2}\right) - 1\right],
```

which is not a function of one variable $Q$. Its $\beta(r)$ rises from the
centre, peaks, and falls back to zero at the tidal radius $r_t$: there the
escape speed goes to zero, so $L \le r\,v_{\rm esc} \to 0$, the angular-momentum
factor tends to 1, and the velocity distribution becomes isotropic. The same
symbol $r_a$ therefore labels different curves in the two families (panel a of
{numref}`sci-anisotropy`): for the Michie cluster of this demo, $\beta = 1/2$ is
reached at $r = 9.99$ pc, not at $r_a = 6$ pc, and $\beta$ peaks at $0.82$ at $r = 55$ pc.

```{important}
:label: imp-b6-formalism
**The OM fit finds where orbits turn radial, not how they get there.** Its
$r_a = 11.0 \pm 1.3$ pc lies $0.8$ standard deviations from the Michie
$r_{1/2} = 9.99$ pc. Its one-parameter $\beta(r)$ has the wrong shape, though, and
its error bar reflects that shape, not the truth: at the half-mass radius,
$4.24$ pc, it gives $\beta = 0.13 \pm 0.03$ against the true $0.23$ ($3.7\sigma$).
With $2000$ proper motions and $500$ radial velocities the goodness of fit gives
no sign of the error. (Against the Michie parameter $r_a = 6$ pc the OM value
would look $5\sigma$ off, but that compares two different quantities.)
```

## Data, likelihood and fit

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b6-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - truth
  - Michie DF, $W_0 = 7$, $r_c = 1$ pc, $r_a = 6$ pc, $M = 10^5\,M_\odot$; $r_t = 108.15$ pc
  - fixed
* - members
  - $N_{\rm mem} = 10^4$ projected radii in 11 annuli, edges $0, 0.3, 0.6, 1.0, 1.5, 2.2, 3.2, 4.5, 6.5, 9.0, 13.0$ pc and $r_t$
  - one mock, seed 0
* - radial velocities
  - $N_{\rm RV} = 500$ members, Gaussian error $\epsilon = 1$ km s$^{-1}$
  - one mock
* - proper motions
  - $N_{\rm PM} = 2000$ other members, $(v_R, v_T)$ each with $\epsilon = 1$ km s$^{-1}$; distance known
  - one mock
* - headline fit
  - OM on a King density, $\theta = (W_0, \ln r_c, \ln r_a, \ln M)$
  - fitted
* - attribution fit
  - OM on the true Michie density, $\theta = (\ln r_a, \ln M)$: isolates the anisotropy form
  - fitted
```

In each annulus $b$ the observer forms the mean of $v_{\rm los}^2$ over the
radial-velocity stars and of $(v_R^2, v_T^2)$ over the proper-motion stars.
Their expectations are the model's projected second moments in that annulus,
computed by `binned_sky_moments` from the Jeans solution of the model, plus
$\epsilon^2$. Their sampling covariances follow from the exact fourth moments of
the true model with Gaussian errors. The likelihood is multinomial in the member
counts and Gaussian in the bin means,

```{math}
:label: b6-likelihood
-2\ln L(\theta) = -2\sum_b n_b \ln p_b(\theta)
 + \sum_b \bigl[\bar q_b - \mu_b(\theta)\bigr]^{\rm T} W_b \bigl[\bar q_b - \mu_b(\theta)\bigr],
```

with $p_b$ the fraction of members in annulus $b$, $\bar q_b$ the measured
means, $\mu_b$ their model expectations, and $W_b$ the number of stars of each
kind in the annulus times the per-star inverse covariance. There are 43 data:
10 independent counts and 33 means.

**Where a wrong model converges.** A misspecified fit does not converge to the
truth but to the pseudo-true point $\theta_*$ that minimises the non-centrality

```{math}
:label: b6-lambda
\lambda(\theta) = \mathbb E_{\rm true}\bigl[-2\ln L(\theta)\bigr]
 - \mathbb E_{\rm true}\bigl[-2\ln L(\theta_{\rm true})\bigr],
```

which is the fit to the noise-free expected data. At $\theta_*$ the
goodness-of-fit $\chi^2$ is non-central, with mean $\nu + \lambda$ for $\nu$
degrees of freedom.

**Errors of a wrong model.** The scatter of the fitted parameters over repeated
surveys is the sandwich covariance $H^{-1} K H^{-1}$, with $H$ the expected
Hessian of $-2\ln L$ at $\theta_*$ and $K$ the variance of its gradient under
the true model; it equals the inverse Fisher matrix only when the model is
correct. $H$ needs second derivatives of the model. They are exact: forward-mode
differentiation nested twice through the King and Jeans solves. (The fit uses the
reverse-mode Jacobian, which is cheaper for one derivative.) The second-derivative
arrays are symmetric to $1.4\times10^{-13}$ of their size, and every standard deviation
equals the earlier Richardson-extrapolated difference estimate to the digits shown.

All fits are Fisher scoring inside one compiled loop, stopped when every
component of the step is below $10^{-6}$ of its standard error.

## Retained result (2026-12-19)

Measured 2026-12-19 (CPU, float64, wall 3.6 min; Progenax
`fix/v0.1-hardening-2`, run from `scripts/demo_anisotropy.py`, ALL PASS).

```{list-table} Pseudo-true fits of the OM model to the Michie cluster
:header-rows: 1
:label: tbl-b6-result

* - quantity
  - OM on a King density
  - OM on the true Michie density
* - $r_a$, the OM radius where $\beta = 1/2$ (Michie: $r_{1/2} = 9.99$ pc)
  - $10.27 \pm 1.08$ pc
  - $11.03 \pm 1.31$ pc
* - $\sigma(\ln r_a)$, Fisher / sandwich
  - $0.088$ / $0.105$
  - $0.098$ / $0.119$
* - offset of $\ln r_a$ from $\ln r_{1/2}$, in sandwich $\sigma$
  - $+0.27$
  - $+0.83$
* - $\beta$ at $r_{10}=1.08$ pc (truth $0.028$)
  - $0.011 \pm 0.002$ ($-7.2\sigma$)
  - $0.010 \pm 0.002$ ($-8.0\sigma$)
* - $\beta$ at $r_{50}=4.24$ pc (truth $0.228$)
  - $0.146 \pm 0.026$ ($-3.1\sigma$)
  - $0.129 \pm 0.027$ ($-3.7\sigma$)
* - $\beta$ at $r_{90}=20.98$ pc (truth $0.708$)
  - $0.807 \pm 0.033$ ($+3.0\sigma$)
  - $0.783 \pm 0.040$ ($+1.9\sigma$)
* - $\beta$ at the Michie peak, $55.2$ pc (truth $0.820$)
  - $0.967 \pm 0.007$
  - $0.962 \pm 0.009$
* - other parameters
  - $W_0 = 7.76$, $r_c = 0.82$ pc, $M = 1.02\times10^5\,M_\odot$
  - $M = 0.99\times10^5\,M_\odot$
* - non-centrality $\lambda$ (counts, RV, PM)
  - $229.6$ ($221.8$, $1.2$, $6.5$)
  - $4.39$ ($0.00$, $0.36$, $4.03$)
* - expected $\chi^2$ / degrees of freedom
  - $268.6 / 39$
  - $45.4 / 41$
```

$r_{10}$, $r_{50}$ and $r_{90}$ enclose $10$, $50$ and $90$ per cent of the
cluster's mass. The errors on $\beta$ are the sandwich errors of $\ln r_a$ carried
through $d\beta/d\ln r_a = -2\beta(1-\beta)$: they are what an observer would quote,
and they hold the OM shape fixed.

**Prediction against measurement.** Written in the script before this run: $r_a$
at $+0.83$ and $+0.26$ sandwich standard deviations from $r_{1/2}$ (measured
$+0.83$ and $+0.27$), and $\beta(r)$ within about one standard deviation of the
truth between $r_{10}$ and $r_{90}$. The second part was wrong: the OM curve is
$3$ to $8$ standard deviations off at $r_{10}$ and $r_{50}$. A Michie cluster is
already mildly radial inside $r_{1/2}$, where the OM form,
$\beta \propto r^2$ at small $r$, is still almost isotropic; and the OM error band
is narrow because one parameter fixes the whole curve.

**What the two fits say.** On the true density the OM form recovers the radius
where $\beta = 1/2$, misplaces the anisotropy inside and outside it, and leaves a
misfit of only $\lambda = 4.4$ on 41 degrees of freedom. The $\chi^2_{41}$ distribution has a standard deviation of $9.1$, so the
fit is half a standard deviation worse than the truth: an observer would accept
it. On a King density the same offset in $r_a$ appears, but the misfit is now
$\lambda = 230$, almost all of it in the member counts: a King density cannot
follow the Michie density profile, and $10^4$ positions see that. The radius
$r_{1/2}$ and the misplaced $\beta(r)$ are nearly the same on both densities. The
anisotropy channel is blind to the wrong DF; the density channel is not.

The sandwich errors on $\ln r_a$ are 20 per cent larger than the Fisher errors,
and those on $\ln M$ are equal. On the King density the sandwich errors on $W_0$
and $\ln r_c$ are a quarter smaller than the Fisher ones. A wrong model misstates
its own uncertainty in either direction, and the size of the misstatement is not
known without the true model.

**How many stars reject the OM form.** At fixed model, $\lambda$ grows in
proportion to the number of stars: $2.0\times10^{-3}$ per proper-motion star and
$7.1\times10^{-4}$ per radial-velocity star. Proper motions measure $\sigma_R$ and
$\sigma_T$ separately, which is where the two $\beta(r)$ curves differ, while a
line-of-sight velocity mixes them. Refitting $\theta_*$ at each $N_{\rm PM}$ with
500 RVs gives $\lambda = 0.76$ at $N_{\rm PM} = 200$, $6.7$ at $3.2\times10^3$,
$41$ at $2.0\times10^4$ and $101$ at $5.0\times10^4$, while $r_a$ stays at
$11.0$ pc. A misfit at $3\sigma$ in half of surveys (median $\chi^2_{41}$ above
$70.7$, the point of the central distribution exceeded with probability
$2.7\times10^{-3}$) needs $\lambda = 30.6$,
which is reached at $N_{\rm PM} = 1.5\times10^4$.

**One mock.** The true model describes the mock: $\chi^2_{43} = 44.6$ ($p = 0.41$).
The OM fits to it give $r_a = 9.99$ pc on the King density and $10.78$ pc on the
Michie density, with $-2\ln L$ above the truth by $264.8$ and $7.2$. Between two
fixed models this difference scatters about $\lambda$ with a standard deviation
of about $2\sqrt\lambda$ (30 and 4), so both are typical.

## Figure

:::{figure} figures/demo_anisotropy.png
:label: sci-anisotropy
:width: 100%

**An OM model fitted to a Michie cluster** (`scripts/demo_anisotropy.py`).
**(a)** $\beta(r)$ of the true Michie DF, which reaches $1/2$ at $9.99$ pc
(dotted), and of the two pseudo-true OM fits ($r_a = 10.3$ and $11.0$ pc) with
their sandwich bands; grey: the radii enclosing $10$ to $90$ per cent of the mass.
The OM curves cross $1/2$ near the truth but are too isotropic inside it (at the
half-mass radius $0.13$ against $0.23$) and too radial outside. **(b)** Line-of-sight
dispersion in the 11 annuli: truth, the two fits, and one mock (500 RVs), with
the fit residuals in units of the bin's standard error below. **(c)** The ratio
$\sigma_T/\sigma_R$ from proper motions, as in (b). **(d)** The non-centrality of
the OM fit on the true density against the number of proper-motion stars, with
500 RVs: a $3\sigma$ misfit in half of surveys needs $N_{\rm PM} = 1.5\times10^4$.
:::

## Caveats

```{warning}
- **One pair of families.** The demo compares OM with Michie. Other anisotropic
  families (LIMEPY's, or models with a tangentially biased outer halo) were not
  tested and would give other offsets.
- **Equal-mass tracers, no binaries, no contamination.** All members are drawn
  from one DF; mass segregation, binary orbital motion
  ([B12](binary-dynamical-mass.md)) and field stars would add their own terms
  to the second moments.
- **Distance known, errors Gaussian and equal.** Proper motions are converted
  to km s$^{-1}$ with the true distance; a distance error would rescale $v_R$
  and $v_T$ together.
- **Binned second moments.** The bin means use the second moments only; their
  sampling covariance uses the true fourth moments. A likelihood built on the
  full line-of-sight velocity distribution would use more of the information,
  but anisotropic LOSVDs are not built yet, and how much sooner it would reject
  the OM form is not measured.
- **The 3$\sigma$ criterion is a reporting choice**: the median non-central
  $\chi^2$ against the point of the central one exceeded with probability
  $2.7\times10^{-3}$, the two-sided $3\sigma$ level.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_anisotropy.py
```

## References

Osipkov–Merritt anisotropy is {cite:t}`Merritt1985`; the Michie DF is
{cite:t}`Michie1963`, and its lowered isothermal parent is {cite:t}`King1966`.
The velocity DFs are documented on the
[Michie–King](../10-theory/velocity-dfs/michie-king.md) and
[anisotropy and rotation](../10-theory/velocity-dfs/rotation-anisotropy.md)
pages.
