---
title: The scientific throughline
description: "The unifying idea behind the science demos: a differentiable forward model turns cluster inference into information geometry, telling you BEFORE you observe what is measurable, what is degenerate, and what will bias you. The valuable results are the degeneracies and systematics, not the point estimates — organized here into a measurable / degenerate / biased map of cluster observables."
---

# The scientific throughline

Every demo in this section is the **same inverse problem**: *given a present-day
snapshot of a star cluster, which birth and structural parameters can you actually
recover, and what are the fundamental limits?* That is the inverse of what progenax
does in the forward direction (from parameters to initial conditions), run through one
[method](#sec-shared-method): the exact likelihood of the data under the forward
model, its maximum, and its **Fisher information**.

The quoted measurements are retained demonstrations, not a fresh release
qualification. Fisher information describes local sensitivity under a specified
forward model, likelihood, covariance and fiducial parameter point. It can expose
local null directions; differentiability alone does not establish an accurate
observation model, globally identified parameters or calibrated uncertainties.

The demos sort onto three axes.

(sec-shared-method)=
## The shared method: exact likelihoods, differentiated

Each demo follows the same four steps; what changes from demo to demo is the data
and therefore the likelihood.

1. **Mock data at the truth, once.** Draw $N$ stars from a progenax model and
   reduce them to what an observer would have: projected radii, line-of-sight
   velocities, proper motions, masses, or 3-D phase-space coordinates, as the page
   states. The draw is made once; the fit never resamples.

2. **The likelihood of those data.** The model fixes the probability of the
   data, so the demo writes it down instead of choosing a summary statistic, exactly
   except where noted below. For
   stars at projected radii $R_i$ against a uniform field (B7, B11) it is the
   Poisson point process
   ```{math}
   :label: sci-point-process
   \ln L(\theta) = \sum_i \ln\lambda(R_i;\theta) - \int_0^{R_{\max}}\lambda(R;\theta)\,dR,
   \qquad
   \lambda(R) = 2\pi R\,[N\,\hat\Sigma(R) + \Sigma_f],
   ```
   with $\hat\Sigma$ the member surface density per star. For a mass census (B5)
   it is the product of the IMF over the stars; for projected stars of unknown
   membership (B3), a per-star mixture over the populations of each one's
   distribution function integrated along the line of sight, times the likelihood
   of the star's colour or label under each; for star counts in shells with
   their velocity moments (B6), multinomial counts (exact) times a normal
   approximation for the shell means of the squared velocities, whose covariance
   comes from the distribution function's fourth velocity moment; for line-of-sight velocities with unresolved binaries (B12), the
   cluster's velocity distribution convolved with the binaries' orbital velocities
   and the measurement errors. Integrals over radius are done by Gauss–Legendre
   panels whose convergence is checked by doubling the order.

3. **Fit and Fisher information by differentiation.** The Fisher information
   $F_{jk} = \mathbb E[\partial_j\ln L\,\partial_k\ln L]$ is computed from the
   model's derivatives (forward-mode through the Poisson solve and the
   distribution function); for the point process it is
   $F = \int \partial\lambda\,\partial\lambda^{\mathsf T}/\lambda\,dR$. The fit is
   Newton's method or Fisher scoring, $\theta \leftarrow \theta + F^{-1}\nabla\ln L$,
   or BFGS started from $F$ (B3), stopped when every component of the step is below a
   set fraction of its own standard error. The quoted error bar is $F^{-1/2}$ at
   the estimate, or the sandwich $H^{-1}KH^{-1}$ when the fitted model is not the
   one that made the data (B6).

4. **Calibration by mocks.** Where a page quotes a calibrated error bar, the same
   fit was repeated on hundreds of fresh mock catalogues and the pulls
   $(\hat\theta-\theta_{\rm true})/\sigma$ compared with a unit normal, against a
   criterion frozen in the script header before the run. A forecast that has not
   been through this check says so.

The gates of every demo, and the numbers they must meet, are written in the script
header before the run; each page reports them with the run that produced them.
[B4](binary-mass-function.md) still uses the older binned working likelihood and
is being rebuilt to this standard.

## Measurable — clean recovery, then the catch

These establish that the machinery recovers truth, and then find what the point
estimate hides.

```{list-table}
:header-rows: 1

* - Demo
  - Recovered
  - The catch
* - [IMF + equipartition](imf-equipartition.md) (B2)
  - $(\alpha,\,\delta,\,W_0)$ from component counts in shells and shell means of $v^2$
  - $\delta$ and $W_0$ trade off ($\rho=-0.72$); the exact per-star King likelihood
    is not regular (its information diverges at the escape edge), so the demo uses
    cell statistics
* - [Halo + core](halo-core.md) (B3)
  - $(t,\,r_a,\,r_h,\,M)$ for a two-population cluster from projected radii and velocities, with membership unknown, from a colour, or known
  - without membership the positions trade a larger halo share against a more compact halo ($\rho_{t r_h} = -0.84$, $\sigma_t = 0.053$); a colour $2\sigma$ apart breaks it ($\rho = -0.16$, $\sigma_t = 0.013$, against $0.0097$ with labels). $M$ and $r_a$ barely depend on membership
* - [King structure and mass](king-concentration.md) (B11)
  - $(W_0,\,r_c)$ from projected **star counts**, $M$ from 500 line-of-sight velocities
  - $\rho(W_0, r_c) = -0.90$: a more-concentrated/smaller-core model mimics the same counts. Tight marginals **hide a strong covariance**, and the velocities do **not** break it: their own ellipse lies along the same ridge and shrinks the counts' ellipse by $0.36\%$. They measure the mass instead
* - [Anisotropy](anisotropy.md) (B6)
  - the Osipkov–Merritt $r_a$ from counts, 500 RVs and 2000 proper motions of a *Michie* cluster
  - the OM fit recovers the radius where $\beta = 1/2$ ($11.0$ pc against $9.99$, $0.8\sigma$, sandwich errors), but its fixed shape puts $\beta$ at the half-mass radius at $0.13\pm0.03$ against $0.23$ ($3.7\sigma$), while its $\chi^2$ is only $\lambda = 4.4$ above the truth on 41 degrees of freedom; a $3\sigma$ rejection needs $1.5\times10^4$ proper motions. The two families' $r_a$ are different parameters: compare $\beta(r)$, not $r_a$
```

## Degenerate — the Fisher matrix is rank-deficient

The strongest results: the inverse problem is *fundamentally* (not statistically)
ill-posed, and the differentiable Fisher exposes it exactly.

[**Birth-environment archaeology**](birth-environment.md) (B5) is the cleanest
case. The environment-dependent IMF {cite:p}`Marks2012,Jerabkova2018` sets the
high-mass slope $\alpha_3$ from the metallicity and the cloud-core density, and
the density from the embedded-cluster mass and the star-formation efficiency
$\epsilon$. A complete census of $10^5$ birth masses measures $\alpha_3$ to
$0.0046$, calibrated over 400 catalogues, but $\alpha_3$ is one number: on the
top-heavy branch it is linear in $([{\rm Fe/H}],\log_{10}M_{\rm ecl},\log_{10}\epsilon)$
and the Fisher matrix of the three is rank one. At fixed metallicity a cluster
ten times more massive with $\epsilon$ four times higher has the same core
density and the same IMF. The finding is what the efficiency needs from outside:
each dex of uncertainty in $\log_{10}M_{\rm ecl}$ costs $0.61$ dex in
$\log_{10}\epsilon$, against $0.14$ dex per dex of $[{\rm Fe/H}]$, so $\epsilon$ to
$0.1$ dex needs the cluster mass to $0.16$ dex.

[**Rotation + projection**](rotation.md) (B8) shows that the observable, not the
model, sets the rank. A cluster with Lynden-Bell rotation of strength $\lambda$
seen at inclination $i$ has a mean line-of-sight velocity along one sky axis equal
to $\lambda\sin i$ times a fixed profile, for any spherical $f(E,L^2)$. That
profile measures only the product ($0.508\pm0.012$, truth $0.520$), and
$\lambda\le1$ turns it into $i>29.2^\circ$ at 95 per cent. The two-dimensional map
of the same $2\times10^4$ stars has a rank-2 Fisher matrix (eigenvalue ratio
$119$), because the inclination also sets where sight lines cross the rotating
cylinders. It gives $\lambda=0.541\pm0.041$ and $i>53.6^\circ$ at 95 per cent, and
it excludes the far end of the degeneracy, $(1,31.3^\circ)$, at $5.7\sigma$
(expected $4.9\sigma$; $3\sigma$ needs $7.6\times10^3$ stars). Edge-on stays
allowed, because the map's derivative in $i$ vanishes at $90^\circ$.

## Biased — wrong-physics systematics

[**Unresolved-binary mass function**](binary-mass-function.md) (B4) is the headline.
Unresolved binaries blend photometrically (their summed light inflates the inferred
mass), distorting the observed mass function. A controlled experiment — shuffle the
mass ratio $q$ globally while retaining the other draws — changes both
$q$–$P$ and $q$–primary-mass dependence. The separation selection also depends
on mass, period and mass ratio. It does not isolate $P$–$q$ coupling alone. **Ignoring it biases the binary fraction low by $\sim$5% ($3.6\sigma$ at
survey scale)**, because the blended (close) subset is more equal-mass under the
real coupling than an independent model assumes. It is a *systematic* — fixed
fractional bias whose significance grows as $\sqrt N$. The reported bias belongs to that mock population, global-shuffle protocol
and selection; it is not a universal bias for every independent-$q$ model.

The [wrong-IMF curve](imf-equipartition.md) (B2d) and the OM-vs-Michie misfit
([B6](anisotropy.md)) are the same lesson in other channels: assume the wrong
generative physics and the recovered parameter shifts by a quantifiable amount.
In B2d a slope assumed $0.1$ too steep moves $W_0$ by $16\sigma$ and $\delta$ by
$3\sigma$ at $10^5$ stars, and the data see it: the component split rejects that
slope with $1.9\times10^3$ stars. B6 adds that the shift need not show in the goodness of fit: at the demo's
survey size the wrong anisotropy model fits as well as the true one, recovers the
radius where orbits turn radial, and still misstates $\beta$ at the half-mass
radius by $3.7$ of its own standard deviations.

## Honest diagnostics — what the observables actually carry

- [**Binary energy budget**](binary-energy-budget.md) (B9): the binaries' orbital
  binding is a *separate store* that the virial scaling of the system centres
  never touches ($Q_{\rm com} = 1/2$ to $4\times10^{-16}$). At $N_{\rm sys} = 2000$
  it is $12$–$2200$ times $|W_{\rm com}|$, or $23$–$4400$ times the cluster's own
  binding energy $|W_{\rm com}|/2$, a ratio that scales as $1/N_{\rm sys}$. The resolved stars' $T/|W|$ ($0.32$–$0.76$) is set by the
  orbital phases of the few most bound binaries and is **not** the cluster's $Q$.
- [**Differentiable diagnostics**](diff-diagnostics.md) (B10): the CW04 substructure
  $\mathcal{Q}$ {cite:p}`Cartwright2004` and the Allison mass-segregation ratio
  {cite:p}`Allison2009` are computed exactly in JAX (equal to SciPy to
  $4\times10^{-16}$), and their derivatives equal Richardson-extrapolated finite
  differences to $2\times10^{-11}$ wherever the minimum spanning trees, and the star
  that sets the cluster radius, do not change.
- [**Tidal radius**](tidal-radius.md) (B7): the shape of the edge matters as much
  as its position. Fitting the LIMEPY truncation $g$ alongside $r_t$ raises
  $\sigma(r_t)/r_t$ from $1.6\%$ to $5.8\%$ ($r_t$ and $g$ correlated at $+0.96$),
  and data inside half of $r_t$ say almost nothing about it. Converting $r_t$ to a
  Galactocentric radius additionally assumes tidal filling, known masses, a
  circular orbit and a point-mass host; counts alone do not measure an orbit.
- [**Cross-engine agreement**](cross-engine.md) (B1): the DF-defined and the
  density-defined constructions build the same King model to $2\times10^{-11}$–$3.4\times10^{-10}$,
  inside the $10^{-9}$ accuracy each is solved to: the consistency check the
  recoveries rest on.

## What this is, and what it is not

```{warning}
**These are idealized mock demonstrations.** Most omit projection,
measurement error and selection. Their numerical forecasts are conditional
on the adopted observables and likelihoods. The stated null directions hold
for those forward maps; additional observables, priors or a different physical
model can change identifiability. A local Fisher forecast is not a posterior
calibration or a universal information bound for all observations.

**progenax is initial-conditions only.** Every result here is a *birth-state*
inference. Real clusters are dynamically processed (binary burning, segregation
growth, tidal stripping), which *adds* degeneracy on top of these; the evolved-cluster
version needs an N-body forward chain.

**Some forward models use approximations** (Tout ZAMS labels, a point-mass
Jacobi conversion, a fixed EFF slope). Their influence on inference must be
checked for the intended population and observation model; qualitative robustness
is not established merely by naming an approximation.
```

## The implication

The reason to build *differentiable* cluster initial conditions is not faster point
estimation. It is that **the Fisher information of a differentiable forward model is a
forecasting instrument**: for a given observable and sample size, it tells you what a
cluster survey can and cannot claim. These demos are a first map of that information
content for star-cluster observables — and the most valuable entries on the map are
the ones that say *"this is degenerate"* (birth environment $\not\leftrightarrow$ IMF
slope; rotation $\not\leftrightarrow$ inclination in a one-axis profile, broken by
the 2-D map) and *"this is biased if you assume
the wrong physics"* (binary fraction under the wrong $P$–$q$ coupling; anisotropy under
the wrong DF). Those are cautions an observer can carry to real data.
