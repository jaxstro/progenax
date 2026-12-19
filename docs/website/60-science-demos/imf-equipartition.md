---
title: Recovering a cluster’s IMF and equipartition (B2)
description: "Engine A inference: a four-component multimass King (LIMEPY) cluster built from a Maschberger IMF. From 100,000 stars, the cell counts and the shell means of the squared speed recover the IMF high-mass slope, the equipartition parameter and the central potential to 0.0038, 0.010 and 0.012, by Fisher scoring on the multinomial and Gaussian likelihood of those statistics. The radial distributions of the components carry most of the equipartition information. An IMF slope assumed 0.1 too steep biases the central potential by 16 and the equipartition parameter by 3 standard errors at 100,000 stars, but the component split rejects that slope with 1,900 stars."
---

# Recovering a cluster’s IMF and equipartition (B2)

Mass segregation is the signature of two-body relaxation: heavy stars sink and
move more slowly than light ones. A multimass equilibrium model describes it with
one number, the equipartition parameter $\delta$, which sets how a component's
velocity scale falls with its stellar mass. The mass function that feeds the model
is a second unknown. This demo asks how well one clean catalogue of $10^5$ stars
recovers three parameters, and which data measure each:

- $\alpha$, the high-mass slope of the IMF;
- $\delta$, the equipartition parameter;
- $W_0$, the dimensionless central potential, which sets the concentration.

It then asks what happens to $\delta$ when the IMF slope is assumed instead of
fitted.

## The physics

**Multimass lowered isothermal models.** The cluster is a multimass LIMEPY model
{cite:p}`Gieles2015`: each mass component $j$ has a lowered isothermal
distribution function (DF) of energy,

```{math}
:label: b2-df
f_j(E) \propto E_\gamma\!\left(g,\, -\frac{E}{s_j^2}\right), \qquad
E_\gamma(a, x) = e^{x}\, P(a, x),
```

with $P$ the regularized lower incomplete gamma function and $E$ the energy per unit
mass relative to the tidal boundary. The order $g = 1$ is the King model: $f_j$
falls linearly to zero at the escape energy. All components ride one
self-consistent potential. Their velocity scales follow the equipartition law

```{math}
:label: b2-equipartition
s_j = s\,\mu_j^{-\delta}, \qquad \mu_j = \frac{m_j}{\bar m},
```

where $\bar m$ is the central-density-weighted mean mass. At $\delta = 0$ every
component has the same velocity scale; at $\delta = 1/2$, $m_j s_j^2$ is the same
for all. The model prescribes this equilibrium; it does not follow the relaxation
that produces it {cite:p}`Peuten2017`. In the potential $W(r)$, in units of $s^2$, component $j$
feels the depth $W_j = W/w_j^2$ with $w_j = s_j/s$, so heavy components sit in a
deeper effective well and concentrate toward the centre.

**The IMF.** A Maschberger IMF {cite:p}`Maschberger2013` with high-mass slope
$\alpha$ ($dN/dm \propto m^{-\alpha}$ well above $0.2\,M_\odot$, low-mass shape
$\beta = 1.4$) on $[0.1, 20]\,M_\odot$ is binned into four logarithmic mass
components. Each component's stars all carry its representative mass $m_j(\alpha)$,
the IMF mean mass in its bin, and its share of the stars is $\pi_j(\alpha)$. The
slope therefore sets both the component split and, through $m_j$ and $\bar m$, the
dynamics.

**Velocity moments from the DF.** With $u = v/s_j$, the identity
$\int_0^W E_\gamma(a, W - y)\, y^{b-1}\, dy = \Gamma(b)\, E_\gamma(a + b, W)$
gives the local speed moments of component $j$ in closed form:

```{math}
:label: b2-moments
\langle u^2\rangle_j = \frac{3\,E_\gamma(g + 5/2,\, W_j)}{E_\gamma(g + 3/2,\, W_j)},
\qquad
\langle u^4\rangle_j = \frac{15\,E_\gamma(g + 7/2,\, W_j)}{E_\gamma(g + 3/2,\, W_j)},
```

and the density is $\rho_j \propto E_\gamma(g + 3/2, W_j)$. Deep in a well,
$W_j \gg 1$, these tend to the Maxwellian values $3$ and $15$. In a shallow well
they do not: for $W_j \ll 1$, $\langle v^2\rangle_j \to \tfrac{6}{7}\, s^2 W(r)$ and
$\rho_j \propto W^{5/2}$, independent of $s_j$. A light component in a shallow well
moves at a speed set by the escape speed, not by equipartition, so it carries
little information on $\delta$.

**The velocity scale.** The sampler sets $s^2 = G M/(9 r_c \mu_{\rm tot})$ from the
mass $M$ of the stars it drew, with $\mu_{\rm tot}$ the dimensionless mass of the
model. The likelihood does the same, conditional on the component counts $n_j$:
$M(\theta) = \sum_j n_j\, m_j(\theta)$ follows the trial IMF.

```{list-table} The truth model
:header-rows: 1
:label: tbl-b2-truth

* - Component $j$
  - Mass bin [$M_\odot$]
  - $m_j$ [$M_\odot$]
  - $\pi_j$
  - Stars in the mock
  - $w_j = s_j/s$
  - Central depth $W_0/w_j^2$
* - 0
  - $[0.100, 0.376]$
  - $0.1974$
  - $0.6550$
  - $65{,}557$
  - $3.788$
  - $0.348$
* - 1
  - $[0.376, 1.414]$
  - $0.6792$
  - $0.2712$
  - $26{,}992$
  - $2.311$
  - $0.936$
* - 2
  - $[1.414, 5.318]$
  - $2.469$
  - $0.0621$
  - $6{,}272$
  - $1.379$
  - $2.629$
* - 3
  - $[5.318, 20.00]$
  - $9.217$
  - $0.0117$
  - $1{,}179$
  - $0.814$
  - $7.541$
```

The two light components, $92$ per cent of the stars, live in wells shallower than
one unit of their own velocity scale; only the two heavy ones are deeply bound.

## Data, likelihood and fit

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b2-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $\alpha$
  - IMF high-mass slope
  - **fitted** (truth $2.3$)
* - $\delta$
  - Equipartition parameter
  - **fitted** (truth $0.4$)
* - $W_0$
  - Central potential, in units of $s^2$
  - **fitted** (truth $5$)
* - $g$
  - Order of the lowered isothermal DF (King)
  - fixed, $1$
* - IMF shape
  - Maschberger, $\mu = 0.2\,M_\odot$, $\beta = 1.4$, four log bins on $[0.1, 20]\,M_\odot$
  - fixed
* - $r_c$, $G$
  - King radius and gravitational constant; model units
  - fixed, $r_c = 1$, $G = 1$
* - $M$
  - Cluster mass, $\sum_j n_j m_j(\theta)$ given the counts; sets the velocity scale
  - follows the trial IMF
* - data
  - Each star's component label, radius $r$ and $v^2 = |\mathbf v|^2$, in 3-D, without errors, about the cluster centre
  - one mock of $N = 10^5$ stars, seed 0
```

Lengths are in units of $r_c$, masses in $M_\odot$ and velocities in
$\sqrt{G M_\odot / r_c}$. For $r_c = 1$ pc the velocity unit is
$6.56\times10^{3}$ cm s$^{-1}$, the cluster mass of the mock is
$M = 5.76\times10^{4}\,M_\odot$ and its tidal radius $7.18$ pc.

The stellar masses are labels, not data. Every star of component $j$ carries
$m_j(\alpha)$ exactly, so reading the mass off one star would measure $\alpha$
without error. The fit uses only the component labels, positions and velocities.

**Why not the exact unbinned likelihood.** Each star's DF value is available from
the solve, and the likelihood of its label, position and velocity is exact. It is
not regular. At $g = 1$ the DF falls linearly to zero at the escape energy, and
every parameter moves the escape energy $s^2 W(r)$ at fixed $(r, v)$. A star at a
distance $x$ from that edge, in units of $s_j^2$, has a score of order $1/x$, and the
stars' density near the edge is of order $x$, so the Fisher information
$\propto \int dx/x$ diverges logarithmically. In a sample of $N$ stars the closest
lies at $x \sim 1/N$; cutting the integral there gives information growing as
$N\ln N$, so on this scaling argument the error would fall as $(N\ln N)^{-1/2}$, not
$N^{-1/2}$. Neither a Fisher forecast nor the $\chi^2$ checks below then hold. Here the edge is not a tail: the light components sit
in shallow wells, and $43$ per cent of the stars of the mock lie within $0.1\,s_j^2$
of their escape energy. The demo therefore uses cell statistics whose information
is finite and does not rest on the sharpness of the King truncation.

**Cells and statistics.** For each component, sixteen spherical shells whose edges
enclose $k/16$ of that component's stars in the true model, fixed before the mock
is drawn. Shells at the mock's own quantiles would fix the cell totals and break
the multinomial law of the counts. The outermost shell of each component runs to
the model's tidal radius $r_t(\theta)$, so the 64 cells partition the catalogue at
every $\theta$. The expected occupancy is $4094$, $1695$, $388$ and $73$ stars per
shell for components 0 to 3. In each cell the data are the count $n_{jk}$ and the
mean $\bar q_{jk}$ of $v^2$. An isotropic DF puts all of its second-moment
information in $v^2$.

**Model of the statistics.** A star falls in component $j$ and shell $k$ with
probability $P_{jk} = \pi_j\, p_{jk}$, $p_{jk}$ the share of component $j$'s stars in
shell $k$ from the solve's mass profile, exact to the Poisson tolerance. Shell
averages of {eq}`b2-moments`, weighted by $r^2 \rho_j$ (32-point Gauss–Legendre
quadrature per shell), give the expected mean $\mu_{jk} = s_j^2\langle u^2\rangle_{jk}$
and the per-star variance $C_{jk} = s_j^4 \langle u^4\rangle_{jk} - \mu_{jk}^2$,
which includes the spread of $\langle v^2\rangle(r)$ across the shell.

**Likelihood.** The counts are multinomial. Given the counts, the shell means are
independent with mean $\mu_{jk}$ and variance $C_{jk}/n_{jk}$ exactly, and Gaussian by
the central limit theorem:

```{math}
:label: b2-likelihood
-2\ln L(\theta) = -2\sum_{jk} n_{jk} \ln P_{jk}(\theta)
 + \sum_{jk} n_{jk}\, \frac{\bigl[\bar q_{jk} - \mu_{jk}(\theta)\bigr]^2}{C_{jk}}.
```

$C$ is evaluated at the current estimate and held fixed within each scoring step,
so at convergence $C = C(\hat\theta)$. The score and its variance are

```{math}
:label: b2-score
\mathbf U = \sum_{jk} n_{jk}\, \nabla \ln P_{jk}
 + \sum_{jk} n_{jk}\, \frac{\bar q_{jk} - \mu_{jk}}{C_{jk}}\, \nabla\mu_{jk},
\qquad
I = N \sum_{jk} P_{jk}\, \nabla\ln P_{jk}\, \nabla\ln P_{jk}^{\rm T}
 + \sum_{jk} \frac{n_{jk}}{C_{jk}}\, \nabla\mu_{jk}\, \nabla\mu_{jk}^{\rm T},
```

with the gradients by forward-mode differentiation through the IMF binning, the
central-fraction solve and the Poisson solve, at fixed counts. The score has zero
mean in every cell however few its stars, and its variance is $I$ exactly; the
Gaussian form enters only the goodness-of-fit checks.

**Fit.** Fisher scoring, $\theta \leftarrow \theta + I^{-1}\mathbf U$, inside one
compiled loop whose data are arguments of fixed shape, so one compilation serves
every mock. It starts at the truth and stops when every component of the step is
below $10^{-10}$ of its standard error. The forecast is $I^{-1}$ at the truth for the
expected data. The quoted errors use the observed information
$H = -\partial\mathbf U/\partial\theta$ at $\hat\theta$, by central differences of the
exact score at steps of one and one half standard error, Richardson-extrapolated.

**Checks, frozen before the first run.** (1) Doubling the quadrature nodes and
tightening the Poisson and central-fraction tolerances from $10^{-10}$ to
$10^{-12}$ each change $-2\ln L$ at the truth by less than $10^{-3}$; the quadrature
shell means agree with the solve's kinetic and mass states to $10^{-3}$ of their
statistical errors. (2) The true model describes the mock: the $\chi^2$ of the
counts and means at the truth has $p > 0.01$. (3) The fit converges. (4) The score
at the truth, $\mathbf U^{\rm T} I^{-1}\mathbf U$, is consistent with $\chi^2_3$,
$p > 0.01$. (5) The Wald statistic
$(\hat\theta - \theta_0)^{\rm T} H\, (\hat\theta - \theta_0)$ is consistent with
$\chi^2_3$, $p > 0.01$. (6) At $\hat\theta$, the $\chi^2$ on 124 degrees of freedom
has $p > 0.01$. (7) A second mock is fitted by the same compiled loop and
converges.

**Prediction, written in the script before the first run.** The component split
alone is a multinomial measurement of $\alpha$:
$I = N\sum_j (\partial_\alpha \pi_j)^2/\pi_j = 0.498\,N$, so $\sigma(\alpha) = 0.0045$;
the velocities add little, since $\alpha$ enters them only through $M(\alpha)$ and
$\mu_j$, so $\sigma(\alpha) \approx 0.0044$. For $\delta$, the two heavy components
($7450$ stars) carry the information, about one unit per star, so
$\sigma(\delta) \approx 0.012$. For $W_0$, with $r_c$ fixed, $W_0$ sets $r_t/r_c$
($d\ln r_t/dW_0 \approx 0.5$), and a scale of the profile carries about $1.6$ units
per star in its logarithm, so $I \approx 0.4\,N$ and $\sigma(W_0) \approx 0.005$,
inflated by its correlation with $\delta$ to about $0.007$. All three scale as
$N^{-1/2}$.

## Retained result (2026-12-18)

Measured 2026-12-18 (CPU, float64, wall 80 s; Progenax `fix/v0.1-hardening-2`,
run from `scripts/demo_delta_recovery.py`, ALL PASS).

```{list-table} Recovery from one mock of $10^5$ stars
:header-rows: 1
:label: tbl-b2-result

* - Parameter
  - Truth
  - $\hat\theta \pm \sigma$
  - $(\hat\theta - \theta_0)/\sigma$
  - $\sigma$ forecast at the truth
  - $\sigma$ predicted
* - $\alpha$
  - $2.3$
  - $2.2985 \pm 0.0038$
  - $-0.39$
  - $0.0038$
  - $0.0044$
* - $\delta$
  - $0.4$
  - $0.397 \pm 0.010$
  - $-0.25$
  - $0.010$
  - $0.012$
* - $W_0$
  - $5$
  - $5.006 \pm 0.012$
  - $+0.52$
  - $0.012$
  - $0.007$
```

The forecast is the inverse information at the truth for the expected data,
computed before the mock is drawn. The errors of the mock, from the observed
information, agree with it to $1.4$ per cent and with $I(\hat\theta)^{-1/2}$ to
$0.15$ per cent.

```{list-table} Standard errors from each kind of data, at $\hat\theta$
:header-rows: 1
:label: tbl-b2-channels

* - Data
  - $\sigma(\alpha)$
  - $\sigma(\delta)$
  - $\sigma(W_0)$
* - counts alone
  - $0.0044$
  - $0.013$
  - $0.015$
* - velocities alone
  - $0.0073$
  - $0.027$
  - $0.019$
* - both
  - $0.0038$
  - $0.010$
  - $0.012$
```

**The component split sets $\alpha$.** The counts alone give $\sigma(\alpha) =
0.0044$, close to the $0.0045$ of the split alone. The velocities sharpen it by 15 per
cent, more than predicted: $\alpha$ moves the model's velocity scale through
$M(\alpha)$, and the velocities tie that scale to $W_0$ (correlation $+0.51$).

**The radial distributions set $\delta$.** The counts, through how much more
concentrated each heavier component is, give $\sigma(\delta) = 0.013$; the shell
means of $v^2$ alone give $0.027$. Together, $0.010$, as predicted to 20 per cent.
The velocities are the weaker channel because the light components, $92$ per cent
of the stars, move at speeds set by the escape speed rather than by $\delta$.

**$W_0$ and $\delta$ trade off.** Their correlation is $-0.72$: a more concentrated
potential with weaker segregation places the heavy stars almost where a less
concentrated one with stronger segregation does. That ridge inflates
$\sigma(W_0)$ to $0.012$, 1.6 times the prediction, which underestimated the
correlation. The other correlations are $-0.12$ $(\alpha, \delta)$ and $+0.51$
$(\alpha, W_0)$.

**Checks.** (1) Doubling the quadrature nodes changes $-2\ln L$ by
$1.2\times10^{-10}$, the tighter tolerances by $3.4\times10^{-8}$; the quadrature
shell means agree with the solve's states to $9.2\times10^{-8}$ of their errors.
(2) At the truth the counts give $G = 89.5$ on 63 degrees of freedom and the means
$\chi^2 = 61.5$ on 64; together $151.0$ on 127, $p = 0.072$. The counts alone are
high ($p = 0.016$); over 40 independent mocks their $G$ averages $65.9 \pm 1.9$
against 63, and each component's radial counts and means match their degrees of
freedom, so seed 0 is a fluctuation, not a mismatch between sampler and model. The
component split alone gives $G = 1.30$ on 3, $p = 0.73$. (3) Fisher scoring took 5
steps; the last was $8.5\times10^{-11}$ of a standard error. (4) The score at the
truth gives $\mathbf U^{\rm T} I^{-1}\mathbf U = 1.16$, $p = 0.76$. (5) The Wald
statistic is $1.16$, $p = 0.76$. (6) At $\hat\theta$ the total is $149.8$ on 124,
$p = 0.057$. (7) Seed 1 is fitted by the same compiled loop in 7 steps.

## Figure

:::{figure} figures/imf_equip_fit.png
:label: sci-b2-fit
:width: 100%

**IMF slope, equipartition and concentration recovered from counts and $v^2$**
(`scripts/demo_delta_recovery.py`, ALL PASS). **(a)** One-dimensional dispersion
$\sqrt{\langle v^2\rangle/3}$ of the four components in their sixteen shells, in
model units: the mock (points, errors $\sqrt{C/n}$ at $\hat\theta$) and the model at
$\hat\theta$ (bars: shell averages, as fitted; thin lines: the profiles). The light
components share one profile set by the escape speed; the heaviest is colder.
**(b)** The fraction of each component's stars inside $r$: the mock at the shell
edges and the model at $\hat\theta$; the heaviest component is the most concentrated.
**(c, d)** 68 per cent regions in $(\delta, W_0)$ and $(\alpha, \delta)$ from the
counts alone, the velocities alone and both, each marginalized over the third
parameter, with the fit (dot) and the truth (star); the joint standard deviations
are $\sigma(\alpha) = 0.0038$, $\sigma(\delta) = 0.010$ and $\sigma(W_0) = 0.012$.
:::

## A wrong IMF slope (B2d)

An observer who assumes the IMF slope, $\alpha_a$, instead of fitting it, recovers
$(\delta, W_0)$ biased. As $N$ grows, their estimate tends to the pseudo-true point
$(\delta^*, W_0^*)(\alpha_a)$, the root of the expected score under the truth,
which is the fit to the noise-free expected data. It is an integral over the true
model, not an average over mocks. Near the truth, its slope follows from the
implicit-function theorem,
$d(\delta^*, W_0^*)/d\alpha = -I_{\eta\eta}^{-1} I_{\eta\alpha}$ with
$\eta = (\delta, W_0)$. The fits are Newton's method on the score of
$(\delta, W_0)$.

```{list-table} Pseudo-true points, and the stars needed for a $3\sigma$ effect
:header-rows: 1
:label: tbl-b2-bias

* - $\alpha_a$
  - $\delta^*$
  - $W_0^*$
  - $N$ for a $3\sigma$ bias in $\delta$
  - $N$ for a $3\sigma$ bias in $W_0$
  - $N$ for the split to reject $\alpha_a$
  - $N$ for radii and $v^2$ to reject $\alpha_a$
* - $2.0$
  - $0.4300$
  - $4.643$
  - $1.0\times10^{5}$
  - $720$
  - $170$
  - $560$
* - $2.1$
  - $0.4445$
  - $4.728$
  - $4.7\times10^{4}$
  - $1200$
  - $410$
  - $1200$
* - $2.2$
  - $0.4294$
  - $4.851$
  - $1.1\times10^{5}$
  - $4100$
  - $1700$
  - $4600$
* - $2.4$
  - $0.3689$
  - $5.158$
  - $9.7\times10^{4}$
  - $3700$
  - $1900$
  - $4400$
* - $2.5$
  - $0.3411$
  - $5.314$
  - $2.7\times10^{4}$
  - $930$
  - $500$
  - $1100$
* - $2.7$
  - $0.2971$
  - $5.586$
  - $8.9\times10^{3}$
  - $270$
  - $140$
  - $270$
```

$\sigma$ here is the error with $\alpha$ frozen: $0.0102$ in $\delta$ and $0.0101$ in
$W_0$ at $N = 10^5$, and a bias reaches $3\sigma$ when $N = 9\sigma_1^2/(\eta^* -
\eta_0)^2$, with $\sigma_1$ the error for one star. "Reject" is the
one-degree-of-freedom test that frees $\alpha$; its non-centrality is the expected
excess of $-2\ln L$ at the pseudo-true point, computed separately for the
component split and for the radii and velocities.

**The bias.** At the truth, $d\delta^*/d\alpha = -0.317$ and $dW_0^*/d\alpha = +1.56$.
The prediction gave $0.1$ to $0.3$ for the first and $0.3$ to $1$ for the second:
the $\delta$ slope sits at its upper edge and the $W_0$ slope is $1.6$ times its upper
edge. A slope assumed too steep lowers every $m_j$, and so the cluster mass and the
model's velocity scale $s^2 \propto M(\alpha)$. A likely reading, not tested here:
the fit makes up the speeds with a deeper potential (higher $W_0$), and the ridge in
$(\delta, W_0)$ carries $\delta$ down. The concentration takes most of the error: at $N = 10^5$, an offset
of $+0.1$ moves $W_0$ by $15.7\sigma$ and $\delta$ by $3.1\sigma$. The $\delta$ bias is
not linear: below $\alpha_a = 2.1$, $\delta^*$ turns over, and at $\alpha_a = 1.95$ it
is only $+0.8\sigma$ while $W_0^*$ keeps falling. For small offsets the biases reach
$3\sigma$ at $N = 38/(\alpha_a - \alpha_0)^2$ in $W_0$ and $940/(\alpha_a - \alpha_0)^2$
in $\delta$.

**The data see the wrong slope first.** At small offsets the component split
rejects $\alpha_a$ at $3\sigma$ with $18/(\alpha_a - \alpha_0)^2$ stars, the
multinomial value $9/\sum_j(\partial_\alpha\pi_j)^2/\pi_j$, and the radii and
velocities alone with $45/(\alpha_a - \alpha_0)^2$. The split therefore sees a wrong
slope with half the stars that bias $W_0$ by $3\sigma$, and with $1/50$ of those
that bias $\delta$ by $3\sigma$. Without the split the margin for $W_0$ is gone: the
radii and velocities reject the slope only with $1.2$ times the stars at which
$W_0$ is already $3\sigma$ off. In a clean catalogue with known components, then, a
wrong slope does not bias the equipartition unnoticed; in a real cluster, where
the components come from photometric masses, the split is exactly the measurement
that carries the protection.

**Checks** (frozen before the first run). (1) Every pseudo-true fit converged.
(2) At $\alpha_a = \alpha_0$ the pseudo-true point is the truth to
$10^{-12}$ of $\sigma$. (3) Central differences of the pseudo-true points at
$\alpha_0 \pm 0.01$ give $d\delta^*/d\alpha = -0.3165$ and $dW_0^*/d\alpha = +1.5599$;
over an offset of one $\sigma(\alpha)$ they differ from the implicit-function slope by
$5\times10^{-5}$ and $9\times10^{-5}$ of the conditional errors. (4) Twenty mocks
fitted with $\alpha$ frozen at $2.4$ average $\delta = 0.3700$ and $W_0 = 5.1560$
against the pseudo-true $0.3689$ and $5.1580$; Hotelling's $T^2 = 1.31$, $p = 0.55$.
Their scatter, $0.0088$ in $\delta$ and $0.0083$ in $W_0$, is 14 and 18 per cent below
the Fisher errors at the truth, about one standard error of a scatter measured from
20 mocks. For a wrong model the right comparison is the sandwich covariance at the
pseudo-true point, which is not computed here.

**A numerical floor.** The first run of the bias script used Fisher scoring, as
the main fit does, and failed check 1: at $\alpha_a = 2.10$ it did not converge in
100 steps. The cause is numerical, not statistical. Near that point the score
jitters between evaluations $10^{-10}$ apart in $\delta$, by the equivalent of a
parameter shift of $1.5\times10^{-6}$ standard errors, while $0.05$ away in $\alpha_a$
it is smooth to $2\times10^{-11}$. Its source is the adaptive Poisson solve. Over
$\pm10^{-10}$ in $\delta$ at $\alpha_a = 2.10$, every output of the solve (component
masses, kinetic energies, $r_t$, and through the central-fraction fit the velocity
scales) scatters about a straight line by $10^{-12}$ to $10^{-11}$ of its size, and
their forward-mode derivatives by up to $1.5\times10^{-8}$; the shell
probabilities, differences of cumulative masses, carry this into their derivatives
at $7\times10^{-6}$. At $\alpha_a = 2.15$ the same scatter is $10^{-15}$ in the values
and $10^{-13}$ in the derivatives. With the Poisson tolerance tightened from
$10^{-10}$ to $10^{-12}$ the scatter at $\alpha_a = 2.10$ disappears, but derivative
scatter of $9\times10^{-8}$ appears in the shell means at $\alpha_a = 2.15$. This
is consistent with a change in the sequence of accepted steps between neighbouring
parameter values: the step sizes control the error of the values, not of their
derivatives, so the derivatives jump by more than the tolerance. Newton's method met
the stop at $10^{-10}$ standard errors there after 22 steps, against 6 to 10
elsewhere, but below the floor that stop is met by chance: the pseudo-true point
at $\alpha_a = 2.10$ is fixed to about $10^{-6}$ of its error, which leaves every
reported digit unchanged.

:::{figure} figures/imf_equip_bias.png
:label: sci-b2-bias
:width: 100%

**What a wrong IMF slope does to the equipartition** (`scripts/demo_delta_recovery_bias.py`,
ALL PASS). **(a, b)** The pseudo-true $\delta^*$ and $W_0^*$ against the assumed slope
$\alpha_a$ (line), the truth (dotted) with the $1\sigma$ band of a fit at $N = 10^5$
with $\alpha$ frozen (grey), and the mean of 20 mocks at $\alpha_a = 2.4$ (point, error
of the mean). **(c)** The number of stars at which the bias in $\delta$ or in $W_0$
reaches $3\sigma$, and at which the component split, or the radii and velocities,
reject $\alpha_a$ at $3\sigma$; dashed: the mock's $10^5$ stars. At $\alpha_a = 2.4$
the $\delta$ bias needs $9.7\times10^{4}$ stars, the $W_0$ bias $3.7\times10^{3}$, and
the split rejects the slope with $1.9\times10^{3}$.
:::

## Caveats

```{warning}
- **Clean mock with known components.** The data are 3-D positions and velocities
  with no errors, no projection and no incompleteness, and every star's component
  is known. This tests the likelihood and the fit, not observational recovery. In
  a real cluster the components come from photometric masses with their own
  errors, the radii are projected and the line-of-sight velocities have errors.
- **Discrete masses.** All stars of a component carry one mass, $m_j(\alpha)$; the
  catalogue is a four-component model, not a continuous mass function binned
  afterwards. Mass-bin convergence of the model is not tested here.
- **Fixed scale.** $r_c = 1$ and the IMF shape below the high-mass slope are fixed.
  The cluster mass follows the trial IMF given the counts; it is not a free
  parameter.
- **One mock.** The pulls of a single mock do not test whether the errors are
  calibrated. The script has a pull test (`--pulls N`, mocks with seeds 1 to $N$,
  criterion frozen in its header, about $3$ s per mock, so about $20$ minutes for 400), not yet run. Its
  convergence rule may meet the numerical floor described above in some mocks.
- **Cell statistics, not all the information.** The exact likelihood of each star
  would also use the shape of the velocity distribution and its edge at the escape
  energy, but for the King DF that problem is not regular. The fit uses all the
  information the counts and second-moment means carry.
- **No posterior sampling.** The earlier BlackJAX path was never run for this
  release and has been removed; the errors are frequentist, from the information.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery.py              # about 1.5 min
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery.py --pulls 400  # plus about 3 s per mock
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_delta_recovery_bias.py         # about 7.5 min
```

## References

Multimass lowered isothermal models are {cite:t}`Gieles2015`; their mass
segregation and equipartition {cite:t}`Peuten2017`; the IMF
{cite:t}`Maschberger2013`; King models {cite:t}`King1966`. The multimass
equilibrium and its validation are documented at
[multimass equilibrium](../50-validation/multimass-equilibrium.md) and
[the IMF models](../10-theory/imfs/index.md).
