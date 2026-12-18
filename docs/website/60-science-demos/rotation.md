---
title: Rotation & the lambda-inclination degeneracy (B8)
description: "A Lynden-Bell rotating Plummer cluster viewed at an inclination. Binned along the sky x-axis, the mean line-of-sight velocity is lambda sin(i) times a fixed profile, so the reversal probability lambda and the inclination are exactly degenerate in that channel; the bound lambda <= 1 turns the measured amplitude into a lower limit on i."
---

# Rotation & the $\lambda$–inclination degeneracy (B8)

The numbers below were measured on 2026-12-18 with `scripts/demo_rotation.py`
(CPU, `float64`, wall $\approx 20$ s; ALL PASS). A rotating cluster is viewed at an inclination $i$, and the
recovered rotation depends on a **line-of-sight projection**: the mean
line-of-sight velocity measures the product $\lambda\sin i$, never the rotation
strength $\lambda$ alone.

## The physics

The cluster rotates in the sense of {cite:t}`LyndenBell1960`: the azimuthal
velocity of each retrograde star is reversed with probability $\lambda$, which
samples $f=f_2[1+\lambda\,\mathrm{Sgn}(L_z)]$ with the density of the
non-rotating Plummer model ([theory](../10-theory/velocity-dfs/rotation-anisotropy.md)).
Its mean velocity is $\lambda\langle|v_\phi|\rangle\hat{\boldsymbol\phi}$, and
for an isotropic $f_2$ the mean of $|v_\phi|$ for a star of speed $v$ is $v/2$.

`project_los` tilts the cluster by $i$ about the sky $x$-axis and reads the
line-of-sight velocity. In the cluster frame the line of sight is
$\hat{\mathbf l}=(0,\sin i,\cos i)$, so $\hat{\boldsymbol\phi}\cdot\hat{\mathbf l}=x\sin i/R$
with $R$ the cylindrical radius about the rotation axis, and sky $x$ is the
cluster's own $x$. Binned in sky $x$,

```{math}
:label: b8-vlos
\langle v_{\rm los}\rangle(x_{\rm sky}) \;=\; \lambda\sin i\;g(x_{\rm sky}),
\qquad g(x)=\Bigl\langle \frac{v\,x}{2R}\Bigm| x\Bigr\rangle ,
```

where the stars in a sky-$x$ bin do not depend on $i$ (the cluster is
spherical). The profile is not linear in $x$: it rises steeply through the
centre, because a star near the axis still carries $|v_\phi|\sim v/2$, and then
falls with the velocity dispersion (panel b). The amplitude $A=\lambda\sin i$ is
fitted against a template $g$ built from an independent $4\times10^5$-star model
of the same mass. Both the binned means $\bar v_k$ (standard errors $s_k$) and the
template $g_k$ (standard errors $s_{g,k}$, 0.22 of the data's) carry sampling
noise, so $A$ is the maximum-likelihood estimate for Gaussian errors in both,

```{math}
:label: b8-chi2
\chi^2(A)=\sum_{k=1}^{16}\frac{(\bar v_k-A\,g_k)^2}{s_k^2+A^2 s_{g,k}^2},
\qquad \sigma_A^2=\frac{2}{\chi^{2\,\prime\prime}(\hat A)} .
```

```{list-table}
:header-rows: 1

* - quantity
  - truth
  - recovered
* - $A=\lambda\sin i$
  - $0.520$ ($\lambda=0.6$, $i=60^\circ$)
  - $0.507\pm0.012$ (pull $-1.02$, two-sided $p=0.31$)
* - $\chi^2$ of the model at the true $A$
  - $\chi^2_{16}$
  - $17.3$ ($p=0.37$); at $\hat A$, $16.2$ for 15 degrees of freedom
```

## Inputs and assumptions

```{list-table} Model inputs
:header-rows: 1
:label: tbl-b8-inputs

* - Input
  - Meaning and role
  - Status (fiducial)
* - $A=\lambda\sin i$
  - Amplitude of $\langle v_{\rm los}\rangle(x_{\rm sky})$, what the data constrain.
  - **recovered**
* - $\lambda$
  - Reversal probability, $0\le\lambda\le1$; only $\lambda\sin i$ is measurable from this channel.
  - known / fixed (0.6); degenerate
* - $i$
  - Inclination of the rotation axis to the line of sight.
  - known / fixed ($60^\circ$); degenerate
* - $r_h$, masses, $G$
  - Plummer, $r_h=1$ pc; $2\times10^4$ stars of $1\,M_\odot$; $G$ in pc, $M_\odot$, Myr.
  - known / fixed
* - projection
  - Pure inclination tilt about sky $x$, no position angle; systemic velocity and centre known.
  - model assumption
* - bins, gates
  - 16 equal-count sky-$x$ bins ($1250$ stars each); gates: $\chi^2_{16}$ at the true $A$ and the pull of $\hat A$ each at $p>0.01$; degeneracy to the rounding of the bin sums, $(n-1)\epsilon = 6\times10^{-12}$.
  - numerical choices
```

(b8-degeneracy)=
## The degeneracy

$\lambda$ and $i$ enter {eq}`b8-vlos` only through their product, so the
$(\lambda,i)$ Fisher information of the sky-$x$ profile is rank 1. The demo
checks this on the model sample rather than assuming it: the predicted profiles
for $(\lambda,i)=(0.6,60^\circ)$ and $(0.9,35.3^\circ)$, which share
$A=0.520$, agree to $2\times10^{-16}$, inside the $6\times10^{-12}$ rounding of
the bin sums. Every $(\lambda,i)$ on
$\lambda=\hat A/\sin i$ fits equally well (panel c).

Lynden-Bell rotation adds one piece of information that solid-body rotation did
not have: $\lambda\le1$, so $\sin i\ge\hat A$. The fit gives $i>30.5^\circ$ at
$N=2\times10^4$, from the velocities alone.

Binning also in sky $y$ would break the exact degeneracy, because sky $y=y\cos i-z\sin i$
sorts stars into bins differently at different $i$. The breaking is weak: the
two $(\lambda,i)$ above differ by at most $0.13$ km s$^{-1}$ in a
$16\times4$ map, $0.7$ standard errors of a 2D bin at $N=2\times10^4$. A
quantitative 2D forecast is not made here.

## Figure

:::{figure} figures/demo_rotation.png
:label: sci-rotation
:width: 100%

**Rotation & the $\lambda$–$i$ degeneracy** (`scripts/demo_rotation.py`, ALL PASS).
**(a)** Sky map coloured by $v_{\rm los}$ ($\lambda=0.6$, $i=60^\circ$, 3000 of
$2\times10^4$ stars). **(b)** Binned $\langle v_{\rm los}\rangle(x_{\rm sky})$ with
the fitted $\hat A\,g(x)$, $\hat A=0.507\pm0.012$ (truth $0.520$). **(c)** Every
$(\lambda,i)$ on $\lambda=\hat A/\sin i$ fits equally well; $\lambda\le1$
cuts the curve at $i>30^\circ$; the truth lies on it.
:::

## Caveats

```{warning}
- **The bridge, not the destination.** This introduces the line-of-sight projection
  but stops at one realism effect (inclination). Measurement errors, selection /
  incompleteness, foreground contamination, and a realistic PSF are the rest of the
  observational-realism arc — applied to *all* the demos — and are future work.
- **Isotropic $f_2$.** The template uses $\langle|v_\phi|\rangle=v/2$, true for an
  isotropic $f_2$; an anisotropic $f_2$ needs its own template. The
  degeneracy in sky $x$ holds for any spherical $f_2$.
- **Clean census, known projection geometry** otherwise (the tilt is a pure
  inclination about one axis; a real cluster also has a position-angle and possibly
  internal structure).
- **No velocity measurement noise.** Bin standard errors come purely from sampling
  scatter ($\mathrm{std}/\sqrt n$); there is no per-star RV error $\epsilon$ (the
  ε-analogue that B12 carries). Stars are also equal-mass tracers, and only the
  amplitude is fitted; the systemic velocity and cluster centre are assumed known.
```

## How to run

```bash
env -u VIRTUAL_ENV uv run --no-sync python scripts/demo_rotation.py
```

## References

The Plummer model is {cite:t}`Plummer1911`; the rotation is {cite:t}`LyndenBell1960`,
documented on the [rotation & anisotropy](../10-theory/velocity-dfs/rotation-anisotropy.md) page.
