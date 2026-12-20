---
title: Halo + core recovery (B3)
description: "Engine B inference with unknown membership: a Plummer halo with Osipkov-Merritt anisotropy and an isotropic Plummer core, untruncated, in one shared potential. From 3,000 stars' projected radii and 3-D velocities, an unbinned per-star mixture likelihood recovers the halo mass fraction, anisotropy radius, halo size and cluster mass. Without membership information the mass fraction is known to 9 per cent; a colour 2 sigma apart between the populations brings it to 2.2 per cent, close to the 1.6 per cent of perfect labels. A 200-mock pull test confirms the errors in all three cases."
---

# Halo + core recovery (B3)

A real cluster is not one population, and an observer does not know which star
belongs to which. This demo builds a cluster of two populations in one shared,
self-consistent potential: an extended halo whose orbits turn radial outside an
anisotropy radius, and a compact isotropic core. It sees the stars as an observer
does, by projected radius and velocity, and asks how well four parameters are
recovered when the populations are not labelled, labelled only by a noisy colour,
or labelled exactly:

- $t$, the halo's share of the cluster mass (the core holds $1-t$);
- $r_a$, the halo's Osipkov–Merritt anisotropy radius;
- $r_h$, the halo's Plummer half-mass radius;
- $M$, the cluster mass, which sets the velocity scale.

The truth model:

```{math}
:label: b3-truth
\underbrace{\text{Plummer}(r_h=2\,\text{pc})}_{\text{halo, } t = 0.6,\ m_j=0.5\,M_\odot,\ r_a=3\,\text{pc}}
\ +\
\underbrace{\text{Plummer}(a=0.8\,\text{pc})}_{\text{core, } 1-t = 0.4,\ m_j=1.0\,M_\odot,\ \text{isotropic}}
```

sampled with $N=3000$ stars. Neither population is truncated, so the cluster is
an equilibrium all the way out: each population's distribution function
reproduces its whole density and vanishes at the escape energy. The core's shape,
the two stellar masses and the core's isotropy are held fixed; $(t, r_a, r_h, M)$
are fitted.

```{note}
Until 2026-12-19 this demo fitted 3-D positions and velocities of $3\times10^4$
stars with known populations, through star counts and shell means of
$v_r^2$ and $v_t^2$, and held $M$ fixed. It now fits each star's projected radius
and velocity with an unbinned likelihood, with membership unknown, noisy or
known, and fits $M$. Before that, both populations were cut off at $r_t = 9$ pc,
which left $5.5$ per cent of the halo's mass with no orbits behind it; the
untruncated model removes the edge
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

**What each kind of data measures.** The populations' number fractions are
$\pi_j \propto f_j/m_j$ with $f = (t,\ 1-t)$; with $m = (0.5,\ 1.0)\,M_\odot$ the
halo fraction is $\pi_0 = 2t/(1+t) = 0.75$ at the truth. With labels, the split of
stars between the populations is a binomial measurement of $t$, and the halo
stars' radii measure $r_h$. Without labels, only the sum of the two projected
profiles is seen in the positions: a larger halo share and a more compact halo
can trade against each other, and the velocities must separate the populations.
They can, because the halo turns radially anisotropic outside $r_a$ while the
core stays isotropic. $M$ is set by the velocity scale of all stars, members of
either population; $r_a$ by the halo's anisotropy.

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
* - $M$
  - Cluster mass; sets the velocity scale $\sqrt{GM}$
  - **fitted** (truth: the mock's realized mass, $1874.5\,M_\odot$ for seed 0)
* - core
  - Plummer, scale radius $a = 0.8$ pc ($r_h = 1.044$ pc), isotropic
  - fixed
* - extent
  - Both populations untruncated
  - fixed
* - $m_j$
  - Stellar masses, halo $0.5\,M_\odot$, core $1.0\,M_\odot$
  - fixed
* - data
  - Each star's projected radius $R$ and velocity $(v_R, v_T, v_{\rm los})$: two proper-motion components at a known distance and the line-of-sight velocity, without errors; the line-of-sight position is not observed
  - one mock, seed 0, $N = 3000$
* - membership
  - **none**: no information; **colour**: a colour $c_i \sim \mathcal N(\mu_j, \sigma_c)$ with $\mu_1-\mu_0 = 2\sigma_c$, known means and width; **labels**: each star's population known
  - three cases, the same stars
```

**Projected density of one population.** A star at projected radius $R$ with
velocity $\mathbf v$ sits at an unknown depth $z$ along the line of sight. Its
density under population $j$ integrates the DF along the sight line:

```{math}
:label: b3-projected
p_j(R, \mathbf v) = \frac{2\pi R}{m_j\,(GM)^{3/2}}\int f_j(Q)\,dz,
\qquad
Q = \Psi(r) - \frac{s^2}{2} - \frac{|\mathbf x\times\mathbf s|^2}{2r_a^2},
\qquad \mathbf s = \frac{\mathbf v}{\sqrt{GM}},
```

with $\mathbf x = (R, 0, z)$, $r^2 = R^2+z^2$, and $r_a = \infty$ for the core.
The integrand vanishes outside the bound stretches $Q > 0$. For the isotropic core
the stretch is $|z| < z_E$ with $r(z_E)$ where $\Psi = s^2/2$; for the halo the
ends are the roots of $Q(z)$, found from a 64-term Chebyshev series of $Q$ in
$z = w\sinh(Ax)$ and polished by Newton's method. Each star's integral uses
Gauss–Legendre nodes clustered at the stretch ends, doubled until two successive
orders agree to $10^{-8}$; the model itself is accurate to about $10^{-10}$.
Because $f_j$ vanishes at the ends, the derivatives at fixed nodes are exact.
For a Plummer sphere in isolation the projected density agrees with its closed
form to $7\times10^{-10}$ (isotropic) and $2.4\times10^{-10}$ (Osipkov–Merritt).

**Likelihood.** Each star is a mixture of the populations:

```{math}
:label: b3-likelihood
\ln L(\theta) = \sum_i \ln\sum_j \pi_j\, p_j(R_i, \mathbf v_i)\,\ell_{ij},
```

with $\ell_{ij} = p(c_i \mid j)$ the membership likelihood: $1$ with no
information, the Gaussian colour density, or $0$ and $1$ with labels. The number of
stars is fixed, so the likelihood is conditional on it.

**Fit.** BFGS on $-\ln L$, started from the outer-product information
$I = \sum_i \mathbf g_i\mathbf g_i^{\rm T}$,
$\mathbf g_i = \partial\ln L_i/\partial\theta$ (forward mode through the Poisson
solve, the Eddington inversions and the sight-line integrals), and updated with
each step's change in the score. The stretches are found again at every step,
started from the previous step's ends. The fit starts at the truth and stops when
every component of the next step is below $10^{-3}$ of its standard error; the
errors are $I(\hat\theta)^{-1/2}$. A fit takes 4 to 7 steps and about 10 s.

**Checks, frozen before the first run.** (1) Every star's sight-line integral is
certified to $10^{-8}$. (2) The score at the truth,
$\mathbf U^{\rm T} I^{-1}\mathbf U$, is consistent with $\chi^2_4$, $p > 0.01$,
in each case. (3) Each fit converges. (4) The fitted point is consistent with the
truth: $(\hat\theta-\theta_0)^{\rm T} I\,(\hat\theta-\theta_0)$ against $\chi^2_4$,
$p > 0.01$. (5) $\sigma_t$ falls with membership information:
labels $<$ colour $<$ none. Pull test: in 200 mocks, for each case and parameter,
the mean pull within $3/\sqrt{200} = 0.21$ of zero, its standard deviation within
$3/\sqrt{398} = 0.15$ of one, a Kolmogorov–Smirnov test against $\mathcal N(0,1)$
with $p > 0.01$, the same for the joint $\chi^2_4$, and every fit converged.

**Prediction, written 2026-12-19 before the first fit,** from the score at the
truth on a 3000-star mock: $\sigma(t, r_a, r_h, M) = (0.053,\ 0.11\ \text{pc},\
0.074\ \text{pc},\ 31\,M_\odot)$ without membership and $(0.0096,\ 0.095\ \text{pc},\
0.034\ \text{pc},\ 24\,M_\odot)$ with labels. With colour, $\sigma_t$ in between, about
$0.02$ to $0.03$: a $2\sigma_c$ gap alone classifies 84 per cent of stars
correctly. $M$ and $r_a$ should barely depend on the case.

## Retained result (2026-12-19)

Measured 2026-12-19 (CPU, float64; Progenax `fix/v0.1-hardening-2`,
`scripts/demo_halo_core.py`, ALL PASS).

```{list-table} One mock of 3000 stars (seed 0): $\hat\theta \pm \sigma$, with the pull $(\hat\theta-\theta_0)/\sigma$
:header-rows: 1
:label: tbl-b3-result

* - Case
  - $t$ (truth $0.6$)
  - $r_a$ (truth $3$ pc)
  - $r_h$ (truth $2$ pc)
  - $M$ (truth $1874.5\,M_\odot$)
* - none
  - $0.623 \pm 0.053$ ($+0.43$)
  - $2.957 \pm 0.101$ ($-0.42$)
  - $2.001 \pm 0.072$ ($+0.02$)
  - $1895 \pm 33$ ($+0.62$)
* - colour
  - $0.598 \pm 0.013$ ($-0.14$)
  - $2.947 \pm 0.096$ ($-0.55$)
  - $2.028 \pm 0.037$ ($+0.76$)
  - $1883 \pm 25$ ($+0.33$)
* - labels
  - $0.5945 \pm 0.0097$ ($-0.57$)
  - $2.977 \pm 0.092$ ($-0.25$)
  - $2.005 \pm 0.034$ ($+0.15$)
  - $1879 \pm 25$ ($+0.18$)
```

**Without membership, the positions cannot separate a larger halo share from a
more compact halo.** The correlation of $t$ and $r_h$ is $-0.84$, and $t$ is known
to $0.053$, 9 per cent; the velocities alone separate the populations, through
the halo's radial anisotropy. **A colour $2\sigma_c$ apart breaks the
degeneracy:** the correlation falls to $-0.16$ and $\sigma_t$ to $0.013$, within a
factor $1.3$ of perfect labels ($0.0097$, correlation $-0.05$). That is better
than the predicted $0.02$ to $0.03$. I think the colour and the kinematics are
complementary: the colour is decisive where the two populations' kinematics are
alike, but I have not shown this. The errors without and with labels match the
prediction to 10 per cent.

**$M$ and $r_a$ barely depend on membership,** as predicted: $M$ to 1.3 to 1.7
per cent and $r_a$ to 3.1 to 3.4 per cent in every case. The velocity scale of
all stars sets $M$, members of either population; the halo's anisotropy, which
the fit uses to separate the populations as well, sets $r_a$. $r_a$ and $M$ are
anticorrelated, $-0.28$ to $-0.40$.

**Checks.** (1) Every sight line was certified; 2,016, 982 and 2 halo stretches
needed 48, 96 and 192 nodes, and 170, 2,393, 435 and 2 core stretches 48, 96,
192 and 384. (2) Score at the truth: $0.85$, $1.07$, $0.59$ on 4 degrees of
freedom ($p = 0.93$, $0.90$, $0.96$) for none, colour and labels. (3) The fits
took 5, 5 and 4 steps; the last steps were $3.2$, $1.8$ and $4.0\times10^{-4}$ of a
standard error. (4) Recovery: $\chi^2_4 = 0.83$, $0.87$, $0.56$
($p = 0.93$, $0.93$, $0.97$). (5) $\sigma_t = 0.0097 < 0.013 < 0.053$.

```{list-table} Pull test: 200 mocks of 3000 stars, all three cases fitted from the truth; mean and standard deviation of the pulls, KS $p$ against $\mathcal N(0,1)$
:header-rows: 1
:label: tbl-b3-pulls

* - Case
  - $t$
  - $r_a$
  - $r_h$
  - $M$
  - joint $\chi^2_4$: mean, KS $p$
* - none
  - $-0.03$, $0.96$; $0.37$
  - $-0.14$, $1.02$; $0.014$
  - $-0.03$, $0.94$; $0.69$
  - $0.00$, $0.90$; $0.45$
  - $4.06$; $0.066$
* - colour
  - $-0.13$, $1.04$; $0.24$
  - $-0.17$, $1.02$; $0.075$
  - $+0.06$, $0.96$; $0.76$
  - $-0.02$, $0.97$; $0.96$
  - $4.11$; $0.88$
* - labels
  - $-0.04$, $1.01$; $0.88$
  - $-0.18$, $0.97$; $0.039$
  - $+0.01$, $0.94$; $0.87$
  - $0.00$, $0.97$; $0.64$
  - $3.96$; $0.64$
```

**The errors are calibrated in all three cases.** Every mean pull is within
$0.21$ of zero, every standard deviation within $0.15$ of one, and all 600 fits
converged: the pull test passes. One pattern is not explained yet: the mean pull
of $r_a$ is negative in every case, $-0.14$ to $-0.18$, 2 to 2.5 times its
standard error of $0.07$. The three cases fit the same mocks, so this is one
shift of about $0.15\sigma$, about $0.015$ pc, seen three times. I think it is the
finite-$N$ bias of the maximum-likelihood estimate of an anisotropy radius, which
falls as $1/N$ while $\sigma$ falls as $N^{-1/2}$, but I have not shown it.

## Figure

:::{figure} figures/halo_core.png
:label: sci-halo-core
:width: 100%

**Membership information breaks the halo–core degeneracy**
(`scripts/demo_halo_core.py`, one mock of 3000 stars, ALL PASS). **(a)** Each
star's posterior probability of belonging to the halo at $\hat\theta$, against its
projected radius, without membership information (circles: true halo stars in
orange, core stars in grey) and with colour (green squares: true halo stars).
Without colour, stars beyond about $3$ pc are halo by their radius alone; inside,
the kinematics leave true halo stars anywhere from $0.3$ to $1$. **(b)** 68 per cent regions in $(t, r_h)$: without membership the two
trade off (correlation $-0.84$, $\sigma_t = 0.053$); colour shrinks $\sigma_t$ to
$0.013$ and labels to $0.0097$. **(c)** The same in $(r_a, M)$: the three cases
nearly coincide, $\sigma(r_a) = 0.09$ to $0.10$ pc and $\sigma_M = 25$ to
$33\,M_\odot$. Dots: fitted points; cross: the truth.
:::

## Caveats

```{warning}
- **Clean mock.** Positions and velocities have no errors, no incompleteness and
  no field stars; the distance is known, and the colour model (means and width)
  is known exactly. This tests the likelihood and the fit, not observational
  recovery.
- **Fixed quantities.** The core's shape and isotropy and the stellar masses are
  known exactly.
- **No tidal boundary, and a steep envelope.** Both populations extend to
  infinity, as an isolated cluster would, and fall as $r^{-5}$. Young clusters
  are shallower: {cite:t}`ElsonFallFreeman1987` measure projected slopes
  $2.2 \le \gamma \le 3.2$ (median $2.6$, a 3-D index of $3.6$) and argue that
  many of these envelopes reach beyond the eventual tidal radius. An untruncated
  equilibrium at the median slope would place 13 per cent of the halo's mass
  beyond $20$ pc, close to this cluster's Jacobi radius near the Sun
  ($\approx 36$ pc), and treat it as bound and steady, so an equilibrium demo
  uses the steep Plummer limit. A tidally limited cluster needs a DF-defined
  lowered model (King, Michie, LIMEPY) sharing the potential with the other
  populations; that is planned as a library capability.
- **$r_a$ shift.** The $-0.15\sigma$ mean pull of $r_a$ above is within the
  criterion but not yet explained.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py              # about 4 to 7 min
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_halo_core.py --pulls 200  # plus about 33 s per mock
```

The pull test also runs in parallel workers: `--pull-seeds A:B --pulls-out w.json`
fits one seed range, and `--pulls-merge w1.json w2.json ... --pulls-out all.json`
checks that the files cover seeds $1$ to $K$ once and applies the criteria.

## References

The Plummer model
{cite:t}`Plummer1911`; the observed envelope slopes {cite:t}`ElsonFallFreeman1987`; Osipkov–Merritt anisotropy {cite:t}`Merritt1985`; the
anisotropy parameter {cite:t}`BinneyMamon1982`; Eddington inversion
{cite:t}`BinneyTremaine2008`. The Engine B construction and its validation are
documented at [Engine B (Eddington)](../50-validation/engine-b-eddington.md)
and the [multi-component theory pages](../10-theory/populations/index.md).
