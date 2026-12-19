---
title: Birth-environment archaeology (B5)
description: "A complete census of birth masses measures the high-mass IMF slope to 0.3 per cent, calibrated over 400 catalogues; the slope carries one combination of metallicity and cloud density, so the star-formation efficiency needs external priors, and the demo measures how good they must be."
---

# Birth-environment archaeology (B5)

The environment-dependent IMF {cite:p}`Marks2012,Jerabkova2018` makes the
high-mass slope $\alpha_3$ of a star cluster depend on where it formed: metal-poor
gas and dense cloud cores form top-heavy clusters. This demo asks the inverse
question. Given a complete census of birth masses, what can be read off about the
metallicity, the embedded-cluster mass and the star-formation efficiency, and what
external information does the star-formation efficiency need?

The answer has two parts. The masses measure $\alpha_3$, and the measurement is
calibrated: from $10^5$ stars, $\alpha_3 = 1.6267 \pm 0.0046$ against a true
$1.6247$, and the errors of 400 catalogues scatter as forecast. But $\alpha_3$ is
one number, so it fixes one combination of the three birth parameters. With
external priors on the metallicity and the embedded-cluster mass, the
star-formation efficiency follows; it is known to $0.1$ dex when
$\log_{10} M_{\rm ecl}$ is known to $0.16$ dex and $[{\rm Fe/H}]$ to $0.1$ dex.

```{note}
Numbers and figure from the 2026-12-18 CPU float64 run of
`scripts/demo_birth_environment.py` (seed 0, wall time about 10 s). All seven
gates passed.
```

## The forward model

`BirthEnvironment` carries three birth parameters: metallicity $[{\rm Fe/H}]$,
embedded-cluster stellar mass $M_{\rm ecl}$, and star-formation efficiency
$\epsilon = M_{\rm ecl}/M_{\rm cl}$, the fraction of the cloud core turned into
stars. `env_to_imf_params` (model `jerabkova_generalized`) maps them to the IMF.
The radius–mass relation $r_h = 0.1\,{\rm pc}\,(M_{\rm ecl}/M_\odot)^{0.13}$
{cite:p}`MarksKroupa2012` gives the cloud-core density
$\rho_{\rm cl} = 3M_{\rm ecl}/(8\pi r_h^3\epsilon)$, and the high-mass slope reads
the metallicity and that density:

```{math}
:label: b5-x
x = -0.14\,[{\rm Fe/H}] + 0.99\log_{10}\!\left(\frac{\rho_{\rm cl}}{10^6\,M_\odot\,{\rm pc^{-3}}}\right)
  = -0.14\,[{\rm Fe/H}] + 0.6039\log_{10}\!\frac{M_{\rm ecl}}{10^6\,M_\odot}
    + 0.2161 - 0.99\log_{10}\frac{\epsilon}{0.33},
```

```{math}
:label: b5-alpha3
\alpha_3 = \begin{cases} 1.94 - 0.41\,x, & x \ge -0.87,\\ 2.3, & x < -0.87. \end{cases}
```

The branch point $x = -0.87$ is the corrected range of {cite:t}`Marks2014`, whose
erratum restores the minus sign missing from the original paper. Below
$1\,M_\odot$ the IMF keeps its canonical slopes $1.3$ and $2.3$
{cite:p}`Kroupa2001` on $0.08$–$1\,M_\odot$; the upper mass limit is
$100\,M_\odot$. The constant $0.2161$ follows from the $8\pi$ half-mass density of
{cite:t}`MarksKroupa2012`, which reproduces the densities the
$\alpha_3$–$\rho_{\rm cl}$ relation was fitted to (see
`progenax.imf.environment.density`).

The truth is a metal-poor, massive cluster with a dense core:

```{math}
:label: b5-truth
[{\rm Fe/H}] = -1.5,\quad \log_{10}(M_{\rm ecl}/M_\odot) = 6.5,\quad \epsilon = 0.3
\;\Longrightarrow\; \rho_{\rm cl} = 3.7\times10^{6}\,M_\odot\,{\rm pc^{-3}},\quad
x = 0.769,\quad \alpha_3 = 1.6247,
```

strongly top-heavy against the canonical $2.3$. The truth lies $1.64$ in $x$
above the branch point, $145$ times the error on $x$ from $10^5$ stars, so the fit
never sees the canonical branch.

On the top-heavy branch $\alpha_3$ is linear in
$\mathbf e = ([{\rm Fe/H}],\,\log_{10}M_{\rm ecl},\,\log_{10}\epsilon)$, with

```{math}
:label: b5-grad
\mathbf g = \frac{\partial\alpha_3}{\partial\mathbf e} = 0.41\,(0.14,\; -0.6039,\; 0.99)
          = (0.0574,\; -0.2476,\; 0.4059).
```

## Method

**The fit.** For each catalogue the demo maximises the exact likelihood
$\ln L(\alpha_3) = \sum_i \ln p(m_i\mid\alpha_3)$ of the broken power law
(`log_prob_masses`). $\ln L$ is concave in $\alpha_3$, so Newton's method from the
canonical slope converges; it stops when the step falls below $10^{-10}$ of the
forecast error. Every fit, the fiducial one and all 400 of the pull test, took
eight steps.

**The error.** The forecast is the Cramér–Rao bound
$\sigma(\alpha_3) = (N I_1)^{-1/2}$, with the expected information per star

```{math}
:label: b5-fisher
I_1 = \int p(m\mid\alpha_3)\left[\frac{\partial\ln p(m\mid\alpha_3)}{\partial\alpha_3}\right]^2 dm
    = 0.4667,
```

computed by Gauss–Legendre quadrature in $\ln m$ on each IMF segment. Doubling the
nodes changes it by $3\times10^{-15}$ of itself, and the same quadrature
integrates the IMF to one within the rounding error.

**The gradient.** $\mathbf g$ comes from automatic differentiation of
`env_to_imf_params`. It equals the closed form {eq}`b5-grad` to $2\times10^{-16}$.

**The gates,** frozen before the run:

| Gate | Criterion | Measured |
|---|---|---|
| $\alpha_3$ pulls of 400 catalogues of $10^4$ stars, KS against $\mathcal N(0,1)$ | $p > 0.01$ | $p = 0.046$ |
| pull mean | $< 3/\sqrt{400} = 0.150$ | $+0.096$ |
| pull standard deviation | $\lvert s - 1\rvert < 3/\sqrt{2\cdot399} = 0.106$ | $1.021$ |
| every Newton fit converged | all | $401/401$ |
| automatic gradient against the closed form | $< 10^{-12}$ | $2.2\times10^{-16}$ |
| prior-sweep formula against the matrix inverse | $< 10^{-10}$ | $4.5\times10^{-13}$ |
| truth on the top-heavy branch | $> 10\,\sigma(x)$ | $145\,\sigma(x)$ |

## What the masses measure: $\alpha_3$

From the fiducial catalogue of $10^5$ stars ($17\,319$ of them above
$1\,M_\odot$):

```{math}
\hat\alpha_3 = 1.6267 \pm 0.0046 \quad (\text{truth } 1.6247,\ \text{pull } +0.44).
```

The error from the observed curvature of $\ln L$ at the fit is also $0.0046$.
Over 400 catalogues of $10^4$ stars the forecast error is $0.0146$ and the
measured scatter is $0.0149$; the pulls have mean $+0.096$ and standard deviation
$1.021$, both inside their gates. The top-heavy slope is $(2.3-1.6247)/0.0146 = 46$
times the error at $N=10^4$, and the Cramér–Rao line in panel (d) crosses a
$3\sigma$ detection near $N \approx 40$ stars (a forecast, not tested at that
$N$).

Where the information comes from matters for a real survey. Of the $0.4667$ per
star, $46$ per cent comes from the shape of the mass function above
$1\,M_\odot$ and the rest from the count of stars above $1\,M_\odot$, the
fraction $0.1746$ that a top-heavy IMF raises. A survey that uses only the shape
above $1\,M_\odot$ gets $\sigma(\alpha_3) = 0.0068$ from $10^5$ stars, $1.5$ times
the complete-census error.

## What they cannot measure alone: the birth environment

$\alpha_3$ is one number, and on the top-heavy branch it is linear in the three
birth parameters, so the masses constrain one combination of them,
$\mathbf g\cdot\mathbf e$. The Fisher matrix of the birth parameters is

```{math}
:label: b5-fenv
\mathcal F_{\rm env} = \frac{\mathbf g\,\mathbf g^{\mathsf T}}{\sigma(\alpha_3)^2},
```

rank one by construction: at $N=10^5$ its one non-zero eigenvalue is
$1.07\times10^4$ and the other two are $1.6\times10^{-16}$ of it. This is a property
of the model, checked by the demo, not a finding; more stars raise the one
eigenvalue in proportion to $N$ and leave the other two at zero.

The flat directions have a physical reading. At fixed metallicity, $x$ depends on
the cloud-core density alone, so the iso-$\alpha_3$ lines in panel (a) are lines of
constant $\rho_{\rm cl}$: $\epsilon \propto M_{\rm ecl}^{0.61}$. A cluster ten times
more massive with $\epsilon$ four times higher has the same core density and the
same IMF. Along the third direction, $0.23$ dex of $\log_{10}M_{\rm ecl}$ trades
for $1$ dex of $[{\rm Fe/H}]$ at fixed $\epsilon$.

## The finding: what the star-formation efficiency needs

With Gaussian external priors of widths $\sigma_{\rm F}$ on $[{\rm Fe/H}]$ and
$\sigma_{\rm L}$ on $\log_{10}M_{\rm ecl}$, and none on $\epsilon$, the model is
linear and the posterior of $\log_{10}\epsilon$ is Gaussian with

```{math}
:label: b5-sweep
\sigma(\log_{10}\epsilon)^2 =
\frac{\sigma(\alpha_3)^2 + g_{\rm F}^2\sigma_{\rm F}^2 + g_{\rm L}^2\sigma_{\rm L}^2}{g_\epsilon^2},
```

exact for this model. Panel (b) maps it at $N = 10^5$; the demo checks it against
the inverse of $\mathcal F_{\rm env}$ plus the prior precision to
$4.5\times10^{-13}$.

- **The floor.** With both priors exact, $\sigma(\log_{10}\epsilon) = 0.011$ dex, set
  by the $\alpha_3$ error alone.
- **The cluster mass dominates.** Each dex of prior width on $\log_{10}M_{\rm ecl}$
  costs $0.61$ dex in $\log_{10}\epsilon$; each dex on $[{\rm Fe/H}]$ costs only $0.14$
  dex. The metallicity enters $x$ weakly, $0.14$ per dex against $0.60$ per dex of
  cluster mass.
- **What typical priors give:**

| $\sigma_{\rm F}$ [dex] | $\sigma_{\rm L}$ [dex] | $\sigma(\log_{10}\epsilon)$ [dex] | $\epsilon$ known to a factor |
|---|---|---|---|
| $0.1$ | $0.1$ | $0.064$ | $1.16$ |
| $0.1$ | $0.2$ | $0.123$ | $1.33$ |
| $0.1$ | $0.3$ | $0.184$ | $1.53$ |
| $0.2$ | $0.3$ | $0.186$ | $1.53$ |
| $0.1$ | $0.5$ | $0.306$ | $2.02$ |

- **A $0.1$ dex efficiency** needs the embedded-cluster mass to $0.16$ dex (with
  $[{\rm Fe/H}]$ to $0.1$ dex). Doubling the metallicity error from $0.1$ to $0.2$
  dex hardly matters ($0.184 \to 0.186$ dex); the mass prior sets the answer.

## Figure

:::{figure} figures/demo_birth_environment.png
:label: sci-birth-environment
:width: 100%

**What a birth-mass census says about the birth environment**
(`scripts/demo_birth_environment.py`, 2026-12-18). **(a)** Lines of constant
$\alpha_3$ in the plane of embedded-cluster mass and star-formation efficiency at
the true $[{\rm Fe/H}] = -1.5$; they are lines of constant cloud-core density,
$\epsilon \propto M_{\rm ecl}^{0.61}$. The band is $\hat\alpha_3 \pm 1\sigma$ from
$10^5$ stars and the star the truth: every point in the band fits the masses
equally well. **(b)** The posterior width of $\log_{10}\epsilon$ against the prior
widths on $[{\rm Fe/H}]$ and $\log_{10}M_{\rm ecl}$, at $N=10^5$, from
{eq}`b5-sweep`; the floor with exact priors is $0.011$ dex. **(c)** Pulls of
$\hat\alpha_3$ over 400 catalogues of $10^4$ stars against $\mathcal N(0,1)$: mean
$+0.096$, standard deviation $1.021$, KS $p = 0.046$. **(d)** The Cramér–Rao bound
on $\alpha_3$ against $N$, with the measured scatter of the pull test at
$N=10^4$ ($0.0149$ against $0.0146$) and the $3\sigma$ detection level of the
top-heavy slope.
:::

## Caveats

```{warning}
- **Complete census of exact birth masses.** No mass errors, no selection, no
  stellar evolution, no unresolved binaries. Of these, unresolved binaries
  (B4) and the loss of massive stars to evolution matter most for a real cluster.
- **Truth and fit share the relation.** The Jerabkova relation and its
  coefficients are taken as exact; their own uncertainty (the scatter of the
  $\alpha_3$–$\rho_{\rm cl}$ calibration) is not propagated and would add to
  $\sigma(\alpha_3)$ in {eq}`b5-sweep`.
- **Only $\alpha_3$ responds to the environment here**
  (`include_lowmass_variation=False`). With the low-mass variation of
  {cite:t}`Marks2012` switched on, the low-mass slopes respond to the metallicity
  alone, which separates $[{\rm Fe/H}]$ from the core density and can raise the
  rank to two. Every slope depends only on $[{\rm Fe/H}]$ and $\rho_{\rm cl}$, so
  the rank cannot reach three: $M_{\rm ecl}$ and $\epsilon$ stay tied through the
  density.
- **Linear only on the top-heavy branch.** Near $x = -0.87$ the slope switches
  to the canonical value and the sweep formula stops being exact. The truth is
  $145\,\sigma(x)$ from the switch.
- **Gaussian priors on $[{\rm Fe/H}]$ and $\log_{10}M_{\rm ecl}$,** independent of
  each other. A dynamical mass and a spectroscopic metallicity are close to that;
  correlated priors change the numbers in the table but not the formula's form.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_birth_environment.py
```

## References

The environment-dependent IMF relations are {cite:t}`Marks2012` and
{cite:t}`Jerabkova2018`; the radius–mass relation and half-mass density are
{cite:t}`MarksKroupa2012`; the canonical slopes are {cite:t}`Kroupa2001`. The
`BirthEnvironment` and `env_to_imf_params` interface is documented on the
[environment-dependent IMF](../10-theory/imfs/environment.md) theory page.
