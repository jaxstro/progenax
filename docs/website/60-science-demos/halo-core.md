---
title: Halo + core recovery (B3)
description: "Engine B inference: a Plummer halo with Osipkov-Merritt anisotropy and an isotropic Plummer core, both untruncated, in one shared potential. From 30,000 stars, the star counts and the shell means of the squared radial and tangential velocities recover the halo mass fraction, anisotropy radius and half-mass radius to 0.5, 0.8 and 0.5 per cent, by Fisher scoring. The counts set the mass fraction and the halo size; the velocities set the anisotropy radius."
---

# Halo + core recovery (B3)

A real cluster is not one population. This demo builds a cluster of two
populations in one shared, self-consistent potential: an extended halo whose
orbits turn radial outside an anisotropy radius, and a compact isotropic core.
It asks how well three parameters of the halo can be recovered from the stars,
and which kind of data measures each:

- $t$, the halo's share of the cluster mass (the core holds $1-t$);
- $r_a$, the halo's Osipkov–Merritt anisotropy radius;
- $r_h$, the halo's Plummer half-mass radius.

The truth model:

```{math}
:label: b3-truth
\underbrace{\text{Plummer}(r_h=2\,\text{pc})}_{\text{halo, } t = 0.6,\ m_j=0.5\,M_\odot,\ r_a=3\,\text{pc}}
\ +\
\underbrace{\text{Plummer}(a=0.8\,\text{pc})}_{\text{core, } 1-t = 0.4,\ m_j=1.0\,M_\odot,\ \text{isotropic}}
```

sampled with $N=3\times10^4$ stars. Neither population is truncated, so the
cluster is an equilibrium all the way out: each population's distribution
function reproduces its whole density and vanishes at the escape energy. The
core's shape, the two stellar masses and the core's isotropy are held fixed;
only $(t, r_a, r_h)$ are fitted.

```{note}
Until 2026-12-19 both populations were cut off at $r_t = 9$ pc. A density that
is still non-zero where it is cut has no non-negative distribution function
behind its outer part: there $5.5$ per cent of the halo's mass, and $43$ per
cent of the halo stars in the outermost shell, had no orbits, and the halo's
DF diverged as $\mathcal E^{-1/2}$ at escape. The untruncated model removes
the edge: Engine B now solves the shared potential to infinity, and the
Eddington DF reproduces each density to $6\times10^{-10}$ out to $10^5$ pc
([Engine B validation](../50-validation/engine-b-eddington.md)).
```

## The physics

**Two populations in one potential.** Engine B prescribes each population's
density, solves Poisson's equation once for their sum, and inverts each density
for its own distribution function (DF) $f_j$ in the shared relative potential
$\Psi(r)$ {cite:p}`BinneyTremaine2008`. The halo's DF depends on the binding
energy $\mathcal E$ and angular momentum $L$ only through
$Q = \mathcal E - L^2/2r_a^2$ {cite:p}`Merritt1985`, which gives the anisotropy

```{math}
:label: b3-beta
\beta(r) \equiv 1 - \frac{\langle v_t^2\rangle}{2\langle v_r^2\rangle}
        = \frac{r^2}{r^2 + r_a^2},
```

isotropic in the centre and radial far out {cite:p}`BinneyMamon1982`. Here
$v_t$ is the full tangential speed. The core has $\beta \equiv 0$.

**An equilibrium without an edge.** A Plummer density falls as $r^{-5}$ and its
potential as $M/r$, so $\rho_Q = (1 + r^2/r_a^2)\rho$ falls as $\Psi^3$ and
$d\rho_Q/d\Psi \to 0$ at $\Psi = 0$: the Eddington DF has no boundary term and
goes to zero at escape. Each population's DF then reproduces its whole
prescribed density, so the stars drawn from the density and the velocities
drawn from the DF describe one steady state at every radius.

**Velocity moments from the DF.** In the stretched frame
$\mathbf u = (v_r,\ S v_t)$ with $S^2 = 1 + r^2/r_a^2$ ($S = 1$ in the core), the
velocity distribution at radius $r$ is isotropic, with speed density
$w^2 f_j(\Psi - w^2/2)$. Every second and fourth moment then follows from two
speed moments $\langle w^n\rangle = \int w^{n+2} f_j\,dw \big/ \int w^2 f_j\,dw$:

```{math}
:label: b3-moments
\begin{gathered}
\langle v_r^2\rangle = \tfrac13\langle w^2\rangle, \qquad
\langle v_t^2\rangle = \tfrac{2}{3S^2}\langle w^2\rangle, \\
\langle v_r^4\rangle = \tfrac15\langle w^4\rangle, \qquad
\langle v_r^2 v_t^2\rangle = \tfrac{2}{15S^2}\langle w^4\rangle, \qquad
\langle v_t^4\rangle = \tfrac{8}{15S^4}\langle w^4\rangle,
\end{gathered}
```

each multiplied by $G M/4\pi\mu$ (its square for the fourth moments), where $M$
is the cluster mass, the sum of the stellar masses, exactly as the sampler
scales its velocities. The fourth moments set how much each star's $v^2$
scatters, and so the weight of each shell in the fit.

**What each kind of data measures.** The populations' number fractions are
$\pi_j \propto f_j/m_j$ with $f = (t,\ 1-t)$; with $m = (0.5,\ 1.0)\,M_\odot$ the
halo fraction is $\pi_0 = 2t/(1+t) = 0.75$ at the truth, so the split of stars
between the populations is a binomial measurement of $t$. The halo stars' radii
measure $r_h$. Neither depends on $r_a$: the densities are prescribed, and the
anisotropy only rearranges the velocities. The velocities measure $r_a$, both
through $\beta(r)$ and through the Jeans equation, which in the fixed potential
ties $\langle v_r^2\rangle(r)$ to $\beta(r)$. Because they also trace the
potential, they carry some information on $t$ and $r_h$ as well.

## Data, likelihood and fit

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b3-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $t$
  - Halo mass fraction; the core holds $1-t$
  - **fitted** (truth $0.6$)
* - $r_a$
  - Halo Osipkov–Merritt anisotropy radius
  - **fitted** (truth $3$ pc)
* - $r_h$
  - Halo Plummer half-mass radius
  - **fitted** (truth $2$ pc)
* - core
  - Plummer, scale radius $a = 0.8$ pc ($r_h = 1.044$ pc), isotropic
  - fixed
* - extent
  - Both populations untruncated
  - fixed
* - $m_j$
  - Stellar masses, halo $0.5\,M_\odot$, core $1.0\,M_\odot$
  - fixed
* - $M$
  - Cluster mass, the sum of the stellar masses of the mock; sets the velocity scale
  - measured, treated as exact
* - data
  - Each star's population, radius $r$, radial velocity $v_r$ and tangential speed $v_t$, in 3-D, without errors, about the cluster centre
  - one mock, seed 0
```

**Shells and statistics.** The stars are grouped in sixteen spherical shells
whose edges are fixed before the mock is drawn: the radii enclosing $k/16$ of
the true model's stars, $0$, $0.510$, $0.700$, $0.864$, $1.022$, $1.181$,
$1.348$, $1.527$, $1.725$, $1.950$, $2.215$, $2.539$, $2.959$, $3.551$, $4.505$,
$6.586$ pc and $\infty$. Shells at the mock's own quantiles would fix the shell
totals and break the multinomial law of the counts. The expected occupancy is
$709$ to $1712$ halo stars and $163$ to $1166$ core stars per shell. In each
population $j$ and shell $k$ the data are the count $n_{jk}$ and the two means
$\bar{\mathbf q}_{jk} = \bigl(\overline{v_r^2},\ \overline{v_t^2}\bigr)$. The
measured anisotropy $\hat\beta = 1 - \overline{v_t^2}/2\overline{v_r^2}$ is a
function of these two means; fitting it alongside them would count the same
information twice.

**Model of the statistics.** The probability that a star is in population $j$
and shell $k$ is $P_{jk} = \pi_j\,p_{jk}$, with $p_{jk}$ the share of population
$j$'s stars in shell $k$, from its exact mass profile. Positions are drawn from
the prescribed densities, so the shell averages of the moments in
{eq}`b3-moments` are weighted by $r^2\rho_j(r)$ (32-point Gauss–Legendre
quadrature per shell, in $z = r_{15}/r$ for the outermost shell, which runs to
infinity). They give the expected means $\boldsymbol\mu_{jk}$ and the
per-star covariance
$C_{jk} = \bigl\langle (v_r^2, v_t^2)^{\rm T}(v_r^2, v_t^2)\bigr\rangle_{jk} - \boldsymbol\mu_{jk}\boldsymbol\mu_{jk}^{\rm T}$,
which includes the spread of $\langle v^2\rangle(r)$ across the shell and the
correlation between the two squared velocity components of one star.

**Likelihood.** The counts are multinomial. Given the counts, the shell means
are independent, with mean $\boldsymbol\mu_{jk}$ and covariance $C_{jk}/n_{jk}$
exactly, and Gaussian by the central limit theorem:

```{math}
:label: b3-likelihood
-2\ln L(\theta) = -2\sum_{jk} n_{jk}\ln P_{jk}(\theta)
 + \sum_{jk} n_{jk}\,\bigl[\bar{\mathbf q}_{jk}-\boldsymbol\mu_{jk}(\theta)\bigr]^{\rm T}
   C_{jk}^{-1}\,\bigl[\bar{\mathbf q}_{jk}-\boldsymbol\mu_{jk}(\theta)\bigr].
```

$C$ is evaluated at the current estimate and held fixed within each scoring
step (iteratively reweighted), so at convergence $C = C(\hat\theta)$; no
parameter enters the weights from the truth. The score and its variance are

```{math}
:label: b3-score
\mathbf U = \sum_{jk} n_{jk}\,\nabla\ln P_{jk}
 + \sum_{jk} n_{jk}\,J_{jk}^{\rm T} C_{jk}^{-1}\bigl(\bar{\mathbf q}_{jk}-\boldsymbol\mu_{jk}\bigr),
\qquad
I = N\sum_{jk} P_{jk}\,\nabla\ln P_{jk}\,\nabla\ln P_{jk}^{\rm T}
 + \sum_{jk} n_{jk}\,J_{jk}^{\rm T} C_{jk}^{-1} J_{jk},
```

with $J_{jk} = \partial\boldsymbol\mu_{jk}/\partial\theta$ by forward-mode
differentiation through the Poisson solve and the Eddington inversion. The
score has zero mean in every shell however few its stars, and its variance is
$I$ exactly; the Gaussian form enters only the goodness-of-fit check.

**Fit.** Fisher scoring, $\theta \leftarrow \theta + I^{-1}\mathbf U$, inside one
compiled loop, started at the truth and stopped when every component of the
step is below $10^{-10}$ of its standard error. The errors are
$I(\hat\theta)^{-1/2}$.

**Checks, frozen before the first run.** (1) The shell means and covariances
with 32 and 64 quadrature nodes per shell agree to $10^{-3}$ of the means'
statistical errors. (2) The true model describes the mock: the $\chi^2$ of the
counts and means at the truth has $p > 0.01$. (3) The fit converges. (4) The
score at the truth, $\mathbf U^{\rm T} I^{-1}\mathbf U$, is consistent with
$\chi^2_3$, $p > 0.01$. (5) The fitted point is consistent with the truth: the
Wald statistic $(\hat\theta-\theta_0)^{\rm T} I\,(\hat\theta-\theta_0)$ against
$\chi^2_3$, $p > 0.01$.

**Prediction, written 2026-12-19 before the first run of the untruncated model.**
The component split alone gives the binomial error
$\sigma_t = \sqrt{\pi_0(1-\pi_0)/N}\,/\,(d\pi_0/dt) = 0.0032$. The halo radii
alone, unbinned, give $\sigma(r_h) = 0.0102$ pc: the score of one star in
$\ln a$ is $2 - 5a^2/(r^2+a^2)$, with variance $12/7$. For $r_a$, the information
in $\beta$ alone with Gaussian velocities, $4\langle\beta^2\rangle/3$ per halo
star in $\ln r_a$ with $\langle\beta^2\rangle = 0.205$ over the untruncated
halo, gives $\sigma(r_a) = 0.038$ pc, an overestimate if the OM velocity
distribution has lighter tails than a Gaussian. All three errors scale as
$N^{-1/2}$.

## Retained result (2026-12-19)

Measured 2026-12-19 (CPU, float64, wall 424 s at the lowest priority beside
other jobs; Progenax `fix/v0.1-hardening-2`, run from
`scripts/demo_halo_core.py`, ALL PASS).

```{list-table} Recovery from one mock of $3\times10^4$ stars
:header-rows: 1
:label: tbl-b3-result

* - Parameter
  - Truth
  - $\hat\theta \pm \sigma$
  - $(\hat\theta-\theta_0)/\sigma$
  - $\sigma$ forecast at the truth
  - $\sigma$ predicted
* - $t$
  - $0.6$
  - $0.6019 \pm 0.0028$
  - $+0.70$
  - $0.0028$
  - $0.0032$
* - $r_a$
  - $3$ pc
  - $2.996 \pm 0.024$ pc
  - $-0.17$
  - $0.024$ pc
  - $0.038$ pc
* - $r_h$
  - $2$ pc
  - $2.0058 \pm 0.0093$ pc
  - $+0.62$
  - $0.0093$ pc
  - $0.0102$ pc
```

The forecast is the inverse information at the truth for the expected data,
computed before the mock is drawn; the errors of the mock agree with it to one
per cent.

```{list-table} Standard errors from each kind of data, at $\hat\theta$
:header-rows: 1
:label: tbl-b3-channels

* - Data
  - $\sigma_t$
  - $\sigma(r_a)$
  - $\sigma(r_h)$
* - counts alone
  - $0.0032$
  - none
  - $0.0102$ pc
* - velocities alone
  - $0.0056$
  - $0.024$ pc
  - $0.023$ pc
* - both
  - $0.0028$
  - $0.024$ pc
  - $0.0093$ pc
```

**The counts set $t$ and $r_h$.** The component split alone gives
$\sigma_t = 0.0032$, the binomial value, and the halo radii alone give
$\sigma(r_h) = 0.0102$ pc, the unbinned value to the three digits quoted:
sixteen shells lose almost none of the radial information. The velocities alone
measure $t$ a factor $1.7$ and $r_h$ a factor $2.3$ less well; combined with the
counts they reduce $\sigma_t$ by 13 per cent and $\sigma(r_h)$ by 9 per cent.

**The velocities set $r_a$**, to $0.024$ pc, $0.8$ per cent. That is 1.6 times
better than predicted, the same factor as in the truncated model. I think two
effects make the difference, not separated here: the OM velocity distribution
has lighter tails than a Gaussian, so each star's $v^2$ scatters less about its
mean; and the means of $v_r^2$ and $v_t^2$ each depend on $r_a$ through the
Jeans equation, not only through their ratio $\beta$.

**The three parameters are nearly uncorrelated.** The correlation coefficients
are $-0.005$ $(t, r_a)$, $-0.001$ $(t, r_h)$ and $+0.006$ $(r_a, r_h)$. For the
counts this is exact: $P_{jk} = \pi_j(t)\,p_{jk}(r_h)$ factorizes, so their
information matrix has no $(t, r_h)$ term and no $r_a$ row. A degenerate case,
by contrast, is [King structure and mass](king-concentration.md) (B11).

**Checks.** (1) Doubling the quadrature nodes changes the shell means by
$3.3\times10^{-11}$ of their statistical errors and the covariances by
$1.7\times10^{-12}$. (2) At the truth the counts give $G = 32.0$ on 31 degrees
of freedom and the means $\chi^2 = 79.6$ on 64; together $111.6$ on 95,
$p = 0.118$. The largest single deviation is the innermost halo shell's
$\overline{v_r^2}$, $z = -2.53$; one at least this large among the 64 means
happens with probability $0.52$. At $\hat\theta$ the total is $110.9$ on 92,
$p = 0.087$. (3) Fisher scoring took 5 steps; the last was
$2.6\times10^{-11}$ of a standard error. (4) The score at the truth gives
$\mathbf U^{\rm T} I^{-1}\mathbf U = 0.90$, $p = 0.825$. (5) The Wald statistic
is $0.91$, $p = 0.824$.

The mock holds 22,538 halo and 7,462 core stars, $M = 18{,}731.0\,M_\odot$; its
emptiest cell holds 175 stars. Both DFs are positive everywhere at the truth and
at $\hat\theta$, and each vanishes smoothly at the escape energy.

## Figure

:::{figure} figures/halo_core.png
:label: sci-halo-core
:width: 100%

**Halo and core recovered from counts and velocity second moments**
(`scripts/demo_halo_core.py`, ALL PASS). **(a, b)** Radial dispersion
$\sigma_r$ and $\sigma_t/\sqrt2$ of the halo and the core in the sixteen shells
(the outermost, $r > 6.59$ pc, drawn to $30$ pc): the mock (points, with errors
$\sqrt{C/n}$ at $\hat\theta$) and the model at $\hat\theta$ (bars: shell
averages, as fitted; thin lines: the profiles). For the isotropic core the two
model curves coincide. **(c)** $\beta$ from the two shell means: the halo rises
along the OM form with $\hat r_a = 2.996$ pc; the core scatters about zero.
**(d)** 68 per cent regions in $(t, r_h)$ from the counts alone, the velocities
alone ("kinematics", marginalized over $r_a$) and both, with the fitted point
(dot) and the truth (star); the joint region's standard deviations are
$0.0028$ in $t$ and $0.0093$ pc in $r_h$.
:::

## Caveats

```{warning}
- **Clean mock with known populations.** The data are 3-D positions and
  velocities with no errors, no projection and no incompleteness, and every
  star's population is known. This tests the likelihood and the fit, not
  observational recovery. In a real cluster the populations must be separated,
  for example by mass or colour, with their own uncertainty, and the counts
  that here set $t$ and $r_h$ would carry it.
- **Fixed quantities.** The core's shape and isotropy and the stellar masses
  are known exactly; so is the cluster mass,
  which sets the velocity scale. In a real cluster $M$ is uncertain and is
  partly what one wants.
- **One mock.** The pulls of a single mock do not test whether the errors are
  calibrated. The script has a pull test (`--pulls N`, mocks with seeds 1 to
  $N$, criterion frozen in its header, about 12 s per mock), not yet run.
- **Binned statistics.** The shell counts and second-moment means are not all
  the information in the stars: an unbinned likelihood of each star's radius
  and velocity would also use the shape of the velocity distribution. The fit
  uses all the information these statistics carry.
- **No tidal boundary, and a steep envelope.** Both populations extend to
  infinity, as an isolated cluster would, and fall as $r^{-5}$. Young clusters
  are shallower: {cite:t}`ElsonFallFreeman1987` measure projected slopes
  $2.2 \le \gamma \le 3.2$ (median $2.6$, a 3-D index of $3.6$) and argue that
  many of these envelopes reach beyond the eventual tidal radius, with up to
  half the mass unbound. An untruncated equilibrium at the median slope would
  place 13 per cent of the halo's mass beyond $20$ pc, close to this cluster's
  Jacobi radius near the Sun ($\approx 36$ pc), and treat it as bound and
  steady. An equilibrium demo therefore uses the steep Plummer limit. The
  recovery tested here does not depend on the slope: the counts set $t$ and
  $r_h$ and the velocities set $r_a$ for any prescribed density. A tidally
  limited cluster with a shallow envelope inside its edge needs a DF-defined
  lowered model (King, Michie, LIMEPY) sharing the potential with the other
  populations, not a cut through a prescribed density; that is planned as a
  library capability.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py              # about 4 to 7 min
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py --pulls 200  # plus about 12 s per mock
```

## References

The Plummer model
{cite:t}`Plummer1911`; the observed envelope slopes {cite:t}`ElsonFallFreeman1987`; Osipkov–Merritt anisotropy {cite:t}`Merritt1985`; the
anisotropy parameter {cite:t}`BinneyMamon1982`; Eddington inversion
{cite:t}`BinneyTremaine2008`. The Engine B construction and its validation are
documented at [Engine B (Eddington)](../50-validation/engine-b-eddington.md)
and the [multi-component theory pages](../10-theory/populations/index.md).
