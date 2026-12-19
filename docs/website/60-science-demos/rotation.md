---
title: Rotation, projection and the inclination (B8)
description: "A Lynden-Bell rotating Plummer cluster seen at an inclination. The mean line-of-sight velocity along one sky axis measures only the product of the rotation strength and the sine of the inclination; the two-dimensional velocity map of the same twenty thousand stars measures both, and separates the truth from the far end of that degeneracy by an expected 4.9 standard deviations."
---

# Rotation, projection and the inclination (B8)

A rotating cluster is seen at an inclination $i$ that is not known. What can the
mean line-of-sight velocity of its stars say about how strongly it rotates, and
about $i$? The cluster here is a Plummer sphere {cite:p}`Plummer1911` set
rotating by the velocity reversal of {cite:t}`LyndenBell1960`, with reversal
probability $\lambda$ ($0\le\lambda\le1$), seen at $\lambda=0.6$ and $i=60^\circ$
in a census of $N=2\times10^4$ stars.

The answer depends on how the velocities are used.

- **Along one sky axis** the mean velocity is $\lambda\sin i$ times a fixed
  profile, so that profile measures only the product: $\lambda\sin i=0.508\pm0.012$
  against a true $0.520$. Because $\lambda\le1$, it also bounds the inclination,
  $i>29.2^\circ$ at one-sided 95 per cent.
- **The two-dimensional map** of the same stars measures both. At fixed
  $\lambda\sin i$ its shape changes with $i$, because the inclination sets how the
  rotation, which is organised in cylinders about the rotation axis, is laid out
  on the sky. The fit gives $\lambda=0.541\pm0.041$ and $i=70^\circ$, with $i$
  between $53.6^\circ$ and $90^\circ$ at 95 per cent. The far end of the
  degeneracy, $(\lambda,i)=(1,31.3^\circ)$, is excluded at $5.7\sigma$ in this mock
  (profile deviance $32.3$). Its expected separation from the truth at this $N$ is
  $\Delta\chi^2=23.6$ ($4.9\sigma$), and $3\sigma$ needs $7.6\times10^3$ stars.

The interval for $i$ stays open towards edge-on. The map's derivative in $i$
vanishes at $i=90^\circ$, so an edge-on view is hard to tell from $60^\circ$: the
expected separation is only $\Delta\chi^2=4.1$, and in this mock edge-on lies at a
profile deviance of $0.75$, inside the 68 per cent interval.

```{note}
Numbers and figure from the 2026-12-18 CPU `float64` run of
`scripts/demo_rotation.py` (seed 0, wall time 29 s). All 17 gates passed. An
earlier version of this page said that the mean velocity can never separate
$\lambda$ from $i$; that holds for the profile along one sky axis only.
```

## The physics

**Rotation.** Lynden-Bell's construction reverses the azimuthal velocity of each
retrograde star with probability $\lambda$. It samples

```{math}
:label: b8-df
f(E,L^2,L_z)=f_2(E)\,\bigl[1+\lambda\,\mathrm{Sgn}(L_z)\bigr],
```

which has the density of the non-rotating model and is in equilibrium
([theory](../10-theory/velocity-dfs/rotation-anisotropy.md)). For an isotropic
$f_2$, the mean of $|v_\phi|$ for a star of speed $v$ is $v/2$, so the mean
velocity field is

```{math}
:label: b8-u
\mathbf u(\mathbf x)=\frac{\lambda}{2}\,\langle v\rangle(r)\,\hat{\boldsymbol\phi},
\qquad \langle v\rangle(r)=c_v\sqrt{2\psi(r)},\qquad c_v=\frac{1024}{693\pi},
```

with $\psi=GM/\sqrt{r^2+a^2}$ and $c_v$ the mean of $v/\sqrt{2\psi}$ under the
Plummer distribution function $f_2\propto(-E)^{7/2}$. The streaming speed is the
same everywhere on a sphere of radius $r$, so this is not solid-body rotation. The
reversal leaves every $v_\phi^2$ unchanged, so the second moments are those of
$f_2$, $\langle v_jv_k\rangle=\delta_{jk}\,\psi/6$.

**Projection.** The demo's `project_los` (in the script, not the library) tilts the
cluster by $i$ about the sky $X$ axis, and the observer looks along $+z$. In the cluster frame the line of sight is
$\hat{\mathbf l}=(0,\sin i,\cos i)$, so
$\mathbf u\cdot\hat{\mathbf l}=\tfrac{\lambda}{2}\langle v\rangle\,x\sin i/R$, with
$R=\sqrt{x^2+y^2}$ the cylindrical radius about the rotation axis. A star at sky
position $(X,Y)$ and depth $Z$ has $x=X$ and $y=Y\cos i+Z\sin i$. Substituting
$y=|X|\sinh s$ along the sight line removes the $1/R$, because $dZ/R=ds/\sin i$, and
the projected mean velocity is

```{math}
:label: b8-map
\Sigma\,\langle v_{\rm los}\rangle(X,Y)=\frac{\lambda}{2}\,X\,Q_0
\int_{-\infty}^{\infty}\bigl[a^2+X^2+Y^2+Z(s)^2\bigr]^{-11/4}ds,
\qquad Z(s)=\frac{|X|\sinh s-Y\cos i}{\sin i},
```

with $\Sigma=Ma^2/[\pi(a^2+X^2+Y^2)^2]$ and $Q_0=(3Ma^2/4\pi)\,c_v\sqrt{2GM}$,
from $\rho\langle v\rangle=Q_0\,(a^2+r^2)^{-11/4}$. The integrand is smooth and
falls off as $e^{-11|s|/2}$, so the trapezoid rule converges exponentially. The
second moment does not depend on the rotation and is closed form,
$\langle v_{\rm los}^2\rangle(X,Y)=3\pi GM/(64\sqrt{a^2+X^2+Y^2})$; the variance of
one star's velocity is $V=\langle v_{\rm los}^2\rangle-\langle v_{\rm los}\rangle^2$.
The central projected dispersion is $4.07$ km s$^{-1}$.

**Why one axis is degenerate and the map is not.** Integrating {eq}`b8-map` over
$Y$ rotates the $(Y,Z)$ plane into the cluster's $(y,z)$ plane, and $i$ survives
only as a factor:

```{math}
:label: b8-profile
\langle v_{\rm los}\rangle(X)=\lambda\sin i\;g(X),\qquad
g(X)=\frac{X\,Q_0\,\beta\,(a^2+X^2)^{3/2}}{Ma^2}
\int_{-\infty}^{\infty}\bigl(a^2+X^2\cosh^2s\bigr)^{-9/4}ds,
```

with $\beta=\sqrt\pi\,\Gamma(9/4)/\Gamma(11/4)$ and
$\langle v_{\rm los}^2\rangle(X)=GM/(8\sqrt{a^2+X^2})$. In the map, $i$ also sets
the depth $Z(s)$ at which a sight line crosses each cylinder about the rotation
axis. Seen closer to face-on with stronger rotation, the same $\lambda\sin i$ gives
a higher peak near the centre and a map that falls off faster along the projected
rotation axis, sky $Y$ (panel a). The map is even in $Y$ and in $\cos i$ (the
inclinations $i$ and $180^\circ-i$ give the same map), so its derivative in $i$
vanishes at $i=90^\circ$: an edge-on view carries no first-order information on the
inclination.

## Method

**The estimating equation.** Each star's velocity $v_j$ is compared with the exact
conditional mean $\mu_j$ and variance $V_j$ at its sky position:

```{math}
:label: b8-score
U(\boldsymbol\theta)=\sum_j\frac{\partial\mu_j}{\partial\boldsymbol\theta}\,
\frac{v_j-\mu_j}{V_j},\qquad
\mathcal J(\boldsymbol\theta)=\sum_j\frac{1}{V_j}\,
\frac{\partial\mu_j}{\partial\boldsymbol\theta}
\frac{\partial\mu_j}{\partial\boldsymbol\theta}^{\mathsf T},
```

with $\boldsymbol\theta=(\lambda,i)$ and $\mu_j$ from {eq}`b8-map` for the map, and
$\theta=\lambda\sin i$ with $\mu_j$ from {eq}`b8-profile` for the profile. Because
$\mu$ and $V$ are exact, $U$ has zero mean and covariance $\mathcal J$ at the
truth, so $\mathcal J^{-1}$ is the covariance of the estimate, and no binning is
needed. This is a quasi-score, not a likelihood: it uses the first two moments of
the velocities, not the full line-of-sight velocity distribution. Since $V_j$
depends on $\boldsymbol\theta$ only through $\mu_j$, $U$ is the gradient of the
closed-form quasi-log-likelihood

```{math}
:label: b8-q
Q(\boldsymbol\theta)=\sum_j\Bigl[\frac{v_j}{\sqrt{c_j}}\,
\mathrm{artanh}\frac{\mu_j}{\sqrt{c_j}}
+\frac12\ln\Bigl(1-\frac{\mu_j^2}{c_j}\Bigr)\Bigr],
\qquad c_j=\langle v_{\rm los}^2\rangle_j ,
```

and $2[Q(\hat{\boldsymbol\theta})-Q(\boldsymbol\theta)]$ is a deviance that follows
$\chi^2$ for large $N$.

**The fit.** The profile amplitude $\lambda\sin i$ is found by Newton's method from
the truth. For the map, Newton from the truth is not safe at this $N$. Along the
poorly measured direction the Fisher information is $49$, but the observed
curvature of $Q$ at the truth in that direction is only $1.5$. In the first run,
Newton left the basin from the truth and stopped on the trivial root $\sin i=0$,
where the map vanishes; the goodness-of-fit gate caught it ($\chi^2_{64}=1641$).
The map's estimate is therefore the maximum of $Q$. At each inclination of a
$1^\circ$ grid over $25$–$90^\circ$, $\lambda$ is profiled by Newton's method, and
each root must have $\partial^2Q/\partial\lambda^2<0$. ($Q$ is concave in $\lambda$
in expectation, with curvature $-\sum_j(\partial\mu_j/\partial\lambda)^2/V_j$, but not
star by star.) Both parameters are then refined by Newton's method from the best
grid point, and the root must have a negative-definite Hessian of $Q$: a maximum,
not a saddle or the trivial root. Every Newton iteration stops when its
step falls below $10^{-10}$ of the forecast error. The intervals for $i$ come from
the profile deviance, located by Brent's method between grid points.

**The forecast.** The expected information at $N$ stars is
$N\,\mathbb E[\partial\mu\,\partial\mu^{\mathsf T}/V]$, an integral over the sky
weighted by the Plummer surface density. It uses the trapezoid rule in $\ln R$ and
tanh–sinh quadrature in azimuth on each quadrant. That places the line $X=0$, where
the map behaves as $X\ln|X|$, at an endpoint. Halving every step changes the
result by $6\times10^{-15}$ of itself. The expected separation of two parameter
points is $N\,\mathbb E[(\mu_1-\mu_2)^2/V]$.

**The check of the exact map.** Two library samples of $10^6$ stars each are drawn
with `build_cluster(rotation=lam)` and projected with `project_los`: one at the
truth, one at the far end of the degeneracy, $(\lambda,i)=(1,31.3^\circ)$. The sky
is divided into $32\times16$ cells, fixed before the draws from the
equal-probability quantiles of the Plummer sky marginal. In each cell the sum of
$v_j-\mu_j$ over its exact variance gives $\chi^2_{512}$. Each sample is tested
against its own map, against the other end's map (the test must reject it), and
against the profile {eq}`b8-profile` in 16 sky-$X$ bins (both samples must fit the
same profile). The test would detect a $1.0$ per cent error in the map's amplitude
at $\Delta\chi^2=9$.

**The gates,** frozen in the script header before the first run (the Hessian
condition was added after it):

| Gate | Criterion | Measured |
|---|---|---|
| exact map against the library sample at the truth | $\chi^2_{512}$, $p>0.01$ | $555.6$ ($p=0.089$) |
| exact map against the library sample at $(1,31.3^\circ)$ | $\chi^2_{512}$, $p>0.01$ | $520.3$ ($p=0.39$) |
| both samples on one profile $\lambda\sin i\,g(X)$ | $\chi^2_{16}$, each $p>0.01$ | $11.7$ ($p=0.77$), $8.3$ ($p=0.94$) |
| the check rejects the other end's map | $p<0.01$ for each sample | $\chi^2_{512}=1699$, $1729$ ($p<10^{-126}$) |
| map at each mock star, sight-line step halved | change $<10^{-10}\sqrt{V}$ | $5.6\times10^{-16}$ |
| map integrated over $Y$ against {eq}`b8-profile` | relative $<10^{-10}$ | $5.8\times10^{-14}$ |
| expected information, all steps halved | relative $<10^{-8}$ | $6.0\times10^{-15}$ |
| profile fit converged | step $<10^{-10}$ of its error | $8\times10^{-16}$ |
| map fit converged at a maximum of $Q$ | step $<10^{-10}$ of its error; Hessian negative definite | $4\times10^{-12}$; largest eigenvalue $-23.6$ |
| score test at the truth, profile and map | $\chi^2_1$ and $\chi^2_2$, $p>0.01$ | $0.88$ ($p=0.35$); $1.99$ ($p=0.37$) |
| Wald test at the truth, profile and map | $\chi^2_1$ and $\chi^2_2$, $p>0.01$ | $0.87$ ($p=0.35$); $4.44$ ($p=0.11$) |
| goodness of fit: 16 sky-$X$ bins; $16\times4$ cells | $\chi^2_{16}$ and $\chi^2_{64}$, $p>0.01$ | $13.4$ ($p=0.64$); $64.1$ ($p=0.47$) |

The goodness-of-fit cells are fixed from the truth model before the draw, and the
residual sums use their exact covariance at the fit,
$\mathrm{diag}(S)-G\mathcal J^{-1}G^{\mathsf T}$, with $S_k$ the summed variances and
$G_k$ the summed derivatives in cell $k$.

## What the profile along one sky axis measures: $\lambda\sin i$

```{math}
\widehat{\lambda\sin i}=0.5083\pm0.0121\quad(\text{truth }0.5196,\ \text{pull }-0.93),
```

in four Newton steps; the forecast error is $0.0120$. Every $(\lambda,i)$ on
$\lambda=0.508/\sin i$ fits this profile equally well (panel c), and the two
library samples, at $(0.6,60^\circ)$ and $(1,31.3^\circ)$, lie on the same curve
(panel b). The bound $\lambda\le1$ gives $\sin i\ge\lambda\sin i$: $i>30.6^\circ$ at
the point estimate, and $i>29.2^\circ$ at one-sided 95 per cent, from
$\sin i\ge\widehat{\lambda\sin i}-1.645\,\sigma$.

## What the map measures: $\lambda$ and $i$

At the maximum of $Q$:

```{math}
\hat\lambda=0.541\pm0.041,\qquad \hat\imath=70.3^\circ\pm11.4^\circ,\qquad \rho=-0.95,
```

with Fisher errors at the estimate (the observed curvature gives $0.041$ and
$11.6^\circ$). The pulls are $-1.46$ and $+0.90$, and the deviance of the truth is
$2.02$ ($\chi^2_2$, $p=0.37$). The product from the map,
$\lambda\sin i=0.509\pm0.012$, agrees with the profile.

The Fisher error on $i$ is a local description and is not the right summary here.
The profile deviance in $i$ (panel d) rises steeply towards face-on and is flat from
$61^\circ$ to $90^\circ$. The intervals from it are

| level | interval for $i$ |
|---|---|
| 68 per cent | $60.8^\circ<i\le90^\circ$ |
| 95 per cent | $53.6^\circ<i\le90^\circ$ |

So in this mock the map gives a lower bound on the inclination, $53.6^\circ$ at 95
per cent, against $29.2^\circ$ from the profile and $\lambda\le1$. The profile
deviance is $24.8$ at $(0.9,35.3^\circ)$ and $32.3$ at the far end,
$(1,31.3^\circ)$, which is excluded at $5.7\sigma$. Edge-on is at $0.75$. On the profile, $\lambda=0.583$ at the lower 68 per
cent end. The truth, $60^\circ$, lies just outside the 68 per cent interval and
inside the 95 per cent one.

## The forecast

The expected Fisher matrix of the map at $N=2\times10^4$, in $(\lambda,\,i)$ with $i$
in radians, is

```{math}
\mathcal F=\begin{pmatrix}5206 & 1783\\ 1783 & 665.5\end{pmatrix}.
```

Its eigenvalues are $5822$ and $48.9$, a ratio of $119$. The stiff eigenvector,
$(0.945,\,0.327)$, lies $0.03^\circ$ from the gradient of $\lambda\sin i$: the map
measures the product as well as the profile does. The soft one,
$(0.327,\,-0.945)$, runs along the degeneracy. The forecast errors are
$\sigma(\lambda)=0.048$ and $\sigma(i)=7.7^\circ$, with $\rho=-0.958$; at fixed $i$,
$\sigma(\lambda)$ would be $0.014$. The information at the mock's own positions
agrees with this expectation to $0.5$ per cent.

Expected separation from the truth along $\lambda=0.520/\sin i$:

| $(\lambda,\,i)$ | $\Delta\chi^2$ per star, $N=2\times10^4$ | stars for $3\sigma$ | $\Delta\chi^2$ in $16\times4$ cells | stars for $3\sigma$, cells |
|---|---|---|---|---|
| $(0.9,\,35.3^\circ)$ | $16.7$ ($4.1\sigma$) | $1.08\times10^4$ | $10.6$ | $1.70\times10^4$ |
| $(1,\,31.3^\circ)$ | $23.6$ ($4.9\sigma$) | $7.6\times10^3$ | $15.1$ | $1.20\times10^4$ |
| $(0.52,\,90^\circ)$ | $4.1$ ($2.0\sigma$) | $4.4\times10^4$ | $2.2$ | $8.1\times10^4$ |

The cell values are computed at the mock's positions, with the exact template. They
agree with an independent binned estimate from the same mock that used a Monte Carlo
template ($10.7$, $15.1$, $2.5$). Using each star's own position instead of the
$16\times4$ cells raises the separation by a factor of $1.6$ to $1.8$. These star counts are for separating two
given points, not for the width of an interval.

**Prediction against measurement.** The script header states the prediction made
before the first run, scaled from the red-team's binned numbers:

| quantity | predicted | measured |
|---|---|---|
| $\sigma(i)$ from the map | $7$–$9.5^\circ$ | $7.7^\circ$ |
| $\sigma(\lambda)$ from the map | $0.045$–$0.06$ | $0.048$ |
| $\rho(\lambda,i)$ | $-0.97$ | $-0.958$ |
| $\Delta\chi^2$ to $(1,31.3^\circ)$ | $15$–$25$ | $23.6$ |
| stars for $3\sigma$ from $(1,31.3^\circ)$ | $7\times10^3$–$1.2\times10^4$ | $7.6\times10^3$ |
| $\Delta\chi^2$ to edge-on | $2.5$–$4$ | $4.1$ |
| $\sigma(\lambda\sin i)$ from the profile | $0.011$–$0.012$ | $0.0120$ |
| library $\chi^2_{512}$ against its own map | $512\pm32$ | $555.6$, $520.3$ |
| library $\chi^2_{512}$ against the other end's map | $1300$–$1800$ | $1699$, $1729$ |
| $\widehat{\lambda\sin i}$ against the earlier page's $0.507$ | within $0.5\sigma$ | $0.508$ ($0.1\sigma$) |

Not predicted: the observed curvature of $Q$ along the soft direction at the truth,
$1.5$ against a Fisher value of $49$, which is why the first fit failed.

## Inputs and assumptions

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b8-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $\lambda$
  - Reversal probability of retrograde stars, $0\le\lambda\le1$.
  - fitted from the map ($0.6$)
* - $i$
  - Inclination of the rotation axis to the line of sight; $i$ and $180^\circ-i$ give the same map.
  - fitted from the map ($60^\circ$)
* - $\lambda\sin i$
  - Amplitude of the profile along sky $X$, all that the profile measures.
  - fitted from the profile ($0.520$)
* - $r_h$, masses, $G$
  - Plummer with $r_h=1$ pc ($a=0.766$ pc); $2\times10^4$ stars of $1\,M_\odot$; $G$ in pc, $M_\odot$, Myr.
  - known / fixed
* - projection
  - Pure tilt about sky $X$, no position angle; centre and systemic velocity known.
  - model assumption
* - cells
  - $16\times4$ (mock) and $32\times16$ (library), equal-probability quantiles of the Plummer sky marginal, fixed before the draws; used by the checks only, the fits use no bins.
  - numerical choice
* - quadrature
  - Trapezoid rule in $s$, step $0.1$ on $|s|\le40$; sky integrals in $\ln R$ and azimuth.
  - checked by halving the steps
```

## Figure

:::{figure} figures/demo_rotation.png
:label: sci-rotation
:width: 100%

**Rotation, projection and the inclination** (`scripts/demo_rotation.py`,
2026-12-18). **(a)** The exact mean line-of-sight velocity map {eq}`b8-map` at the
truth, $(\lambda,i)=(0.6,60^\circ)$, in colour with solid contours at $\pm0.4$,
$\pm0.8$ and $\pm1.2$ km s$^{-1}$, and at the far end of the degeneracy,
$(1,31.3^\circ)$, dashed: the same $\lambda\sin i$, a different shape. **(b)** The
profile along sky $X$: the mock ($2\times10^4$ stars, 16 bins), the two library
samples ($10^6$ stars each) and the fitted $\hat A\,g(X)$ with
$\hat A=\widehat{\lambda\sin i}=0.508$; both library samples lie on the one curve.
**(c)** The $(\lambda,i)$ plane: the band $\lambda\sin i=\hat A\pm1\sigma$ from the
profile, cut by $\lambda\le1$ (dashed line: $i>29.2^\circ$ at 95 per cent); the exact
68 and 95 per cent regions from the map (blue), open towards edge-on; and the 68
per cent Fisher ellipse (dotted) about the estimate (dot). **(d)** The expected
$\Delta\chi^2$ between the truth and points along $\lambda=0.520/\sin i$ at
$N=2\times10^4$, per star (blue curve) and in $16\times4$ cells (squares), and the
mock's profile deviance in $i$ (black), which is $32.3$ at the far end against an
expected $23.6$.
:::

## Caveats

```{warning}
- **Moments only.** The fit uses the mean and variance of the line-of-sight
  velocity at each position. Rotation also skews the line-of-sight velocity
  distribution, and the full distribution would carry more information; it is not
  used here.
- **One mock.** The errors are forecast and checked at the truth (score, Wald and
  deviance tests), not calibrated by a pull test over many mocks. The interval for
  $i$ is that of this one realisation.
- **Isotropic $f_2$.** The map uses $\langle|v_\phi|\rangle=\langle v\rangle/2$,
  true for an isotropic $f_2$; an anisotropic $f_2$ needs its own map. The
  degeneracy of the profile along sky $X$ holds for any spherical $f_2(E,L^2)$.
- **Clean census, known geometry.** Equal-mass tracers, exact velocities, no
  selection; the tilt is a pure inclination about one sky axis, with the centre and
  the systemic velocity known. Each sample is re-centred on its own centre of
  mass, a constraint of relative size $1/\sqrt N$.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_rotation.py
```

## References

The Plummer model is {cite:t}`Plummer1911`; the rotation is {cite:t}`LyndenBell1960`,
documented on the [rotation & anisotropy](../10-theory/velocity-dfs/rotation-anisotropy.md) page.
