---
title: Anisotropy and rotation
description: Osipkov-Merritt radial anisotropy and Lynden-Bell (1960) rotation, two extensions of progenax's isotropic equilibrium velocity DFs that keep the cluster in equilibrium.
---

# Anisotropy and rotation

The default equilibrium velocity DFs in progenax — Plummer, King, EFF —
are spherical, isotropic, and non-rotating. Real star clusters are
often *not*: globular clusters show modest radial anisotropy in their
outer regions {cite:p}`King1966`, young massive clusters frequently
rotate, and post-merger or tidally-stressed systems can have
substantial velocity anisotropy in either direction.

progenax extends each isotropic DF with two compositional layers:

1. **Osipkov-Merritt radial anisotropy** — a one-parameter
   ($r_a$, the *anisotropy radius*) generalisation that makes the
   velocity ellipsoid radially biased outside $r_a$ and stays
   isotropic within.
2. **Rotation** — the construction of {cite:t}`LyndenBell1960`: reverse
   the azimuthal motion of retrograde stars with probability $\lambda$.
   The density, the potential and every speed are unchanged, so the
   rotating cluster is still an exact equilibrium.

The two layers attach differently: anisotropy is *intrinsic to the DF*
(an `anisotropy_radius` constructor argument on `PlummerVelocityDF` /
`EFFVelocityDF`), while rotation is a function applied to the
already-sampled `(velocities, positions)` arrays (or declared via
`rotation=` in `build_cluster` and `RotationParams` in the pipeline).
Because the reversal keeps $v_r$ and $v_\theta^2+v_\phi^2$ of every star,
the anisotropy profile $\beta(r)$ of the DF holds after rotation too.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers adding radial anisotropy or rotation to an isotropic equilibrium DF; no prior stellar-dynamics literature assumed.
**Prerequisites:** the [Plummer DF](plummer-dfs.md) (the isotropic base these layers modify). For the *self-consistent* anisotropic King model see [Michie–King](michie-king.md).
**You'll get:** the Osipkov–Merritt construction ($\beta(r) = r^2/(r^2+r_a^2)$) and its non-negativity bound, how a spherical cluster can rotate without changing its density, and how the two layers compose.
:::

## Osipkov-Merritt anisotropy

The Osipkov-Merritt construction replaces the energy-only DF
$f(\mathcal{E})$ with a DF that depends on the augmented integral

```{math}
:label: om-Q
Q \;\equiv\; \mathcal{E} - \frac{L^2}{2\,r_a^2}
```

[↗ model card](#card-om-Q)

where $L = |\mathbf{r}\times\mathbf{v}|$ is the specific angular
momentum and $r_a$ is the **anisotropy radius**. The DF $f(Q)$ —
constructed by Eddington-style inversion using the augmented density
$\rho_Q(r) \equiv (1 + r^2/r_a^2)\,\rho(r)$ — produces a velocity
ellipsoid whose anisotropy is

```{math}
:label: beta-r
\beta(r) \;\equiv\; 1 - \frac{\sigma_t^2(r)}{\sigma_r^2(r)}
\;=\; \frac{r^2}{r^2 + r_a^2}
```

[↗ model card](#card-beta-r)


```{figure} ../figures/beta_anisotropy.webp
:label: fig-beta-anisotropy
:width: 92%

Anisotropy machinery, measured ($N = 2\times10^5$ per model, seed 12).
The OM-Plummer and OM-EFF samples are compared with the analytic identity
$r^2/(r^2+r_a^2)$ (curves). The Michie model (squares) has a different
anisotropy profile. Its ordering relative to the dashed OM curve describes
these plotted configurations, not a general ceiling theorem. Regenerate:
`python -m laboratory.icviz --only beta-anisotropy`.
```

Three regimes:

```{list-table}
:header-rows: 1

* - $r$
  - $\beta(r)$
  - Velocity ellipsoid
* - $\ll r_a$
  - $\to 0$
  - Isotropic ($\sigma_r = \sigma_t$)
* - $= r_a$
  - $0.5$
  - Moderately radial
* - $\gg r_a$
  - $\to 1$
  - Fully radial ($\sigma_t \to 0$)
```

The anisotropy radius $r_a$ is the only new parameter. Setting $r_a
\to \infty$ recovers the isotropic base DF; setting $r_a = 0$ produces
fully radial orbits at all radii (which is generally unphysical and
unstable).

## Implementation: the `anisotropy_radius` DF parameter

Osipkov-Merritt anisotropy is an intrinsic property of the velocity DF:
pass `anisotropy_radius` ($=r_a$) to a DF. `None` (default) gives the
isotropic DF; a float gives the radially anisotropic OM DF for the
*same* density.

```python
from jaxstro.units import STELLAR
from progenax.kinematics import PlummerVelocityDF, EFFVelocityDF

# r_a in the same length units as r_h / a
om_plummer = PlummerVelocityDF(r_h=1.0, anisotropy_radius=2.0)
# gamma=5 reduces EFF to Plummer, so this OM-EFF starts in clean equilibrium
# (Q ~ 0.5). A steep gamma=3 EFF, strongly truncated, is a few percent
# sub-virial even before anisotropy — see the EFF chapter.
om_eff = EFFVelocityDF(a=1.0, gamma=5.0, r_t=10.0, anisotropy_radius=2.0)

velocities = om_plummer.sample_velocities(positions, masses, key, G=STELLAR.G)
```

Internally (Merritt 1985):

1. Build $f(Q)$ from the augmented density $\rho_Q = (1+r^2/r_a^2)\rho$
   — the closed-form Eq. 45 for Plummer, the numerical Eddington
   inversion of $\rho_Q$ for EFF. The potential $\Psi(r)$ is unchanged
   (set by the true mass density).
2. At each radius sample a speed $s$ from $s^2 f(\Psi - s^2/2)$ by
   inverting its closed-form CDF (incomplete beta functions) in the Plummer OM branch. The isotropic Plummer
   branch instead uses the Beta speed law described on [](plummer-dfs.md).
3. Split $s$ *isotropically in the stretched frame*
   $w_t = v_t\sqrt{1+r^2/r_a^2}$, then un-stretch the tangential
   component. The continuum OM distribution satisfies
   $\beta(r)=r^2/(r^2+r_a^2)$; numerical sampling and finite realizations
   must be checked against that relation.

The DF is JIT-compatible and differentiable in $r_a$ (and $r_h$/$a$).

```{warning}
**Non-negativity bound on $r_a$.** Too small an $r_a$ asks for more
radial anisotropy than the density can support with $f(Q)\ge 0$. For
Plummer the exact bound is $r_a \ge 0.75\,a$ (Merritt 1985, Eq. 46);
the Plummer constructor checks this bound for concrete scalar inputs, including
JAX scalars. Callers must enforce the admissible domain for traced parameters. Separately, OM
DFs with very small $r_a$ are prone to the radial-orbit instability
under evolution — the non-negativity bound is necessary but not
sufficient for long-term stability.
```

```{note}
**King anisotropy** is *not* the augmented-density OM construction:
the radially anisotropic King model is the self-consistent
**Michie (1963)** model, whose lowered DF
$f \propto e^{-J^2/2r_a^2\sigma^2}[e^{-E/\sigma^2}-1]$ is **not** a
function of $Q$ alone and yields a *different*, more centrally-radial
density profile. It is implemented as the separate self-consistent pair
`MichieProfile` + `MichieVelocityDF` (`KingVelocityDF` stays isotropic).
See [](michie-king.md) and [](../../99-bibliography/per-paper/michie-1963.md).
```

## Check yourself

:::{dropdown} 1. Read $r_a$ off a curve
The OM identity gives $\beta(r_a) = \tfrac12$ exactly. Read the two OM
models' $r_a$ off {numref}`fig-beta-anisotropy` by finding where each curve
crosses $\beta = 0.5$ — you should recover $r_a = 2$ and $3$.
:::

:::{dropdown} 2. Why can OM and Michie have different anisotropy profiles?
OM models use a distribution function $f(Q)$, whereas the Michie model combines
an exponential angular-momentum factor with a lowered energy distribution.
These are different distribution functions; the anisotropy radius alone does
not make their velocity moments identical. Compare the curves for the plotted
configurations. Their ordering is a result for those configurations, not a
general ceiling theorem.
:::

## Rotation: Lynden-Bell's velocity reversal

### Why not add a streaming velocity?

The tempting prescription adds $\boldsymbol\Omega\times\mathbf r$ to each
star. That raises the kinetic energy by $\tfrac12\Omega^2 I_\perp$ while
the potential stays fixed, so the cluster is no longer in virial
equilibrium; rescaling the speeds back to $Q=\tfrac12$ restores the energy
budget but not a stationary distribution function. Earlier versions of
progenax shipped such overlays (solid-body and a peaked rotation curve);
they were removed because they do not sample any equilibrium.

### A spherical cluster can rotate

{cite:t}`LyndenBell1960` noticed that sphericity constrains the density,
not the distribution function. A spherical equilibrium has
$f_2 = f_2(E, L^2)$ by Jeans' theorem. Add to it any $\Delta f$ that is
*odd* in the angular-momentum vector $\mathbf L=\mathbf r\times\mathbf v$
at fixed $E$ and $L^2$ (his Eq. 4, p. 206). At each position the
velocities with $\mathbf L$ and $-\mathbf L$ cancel in
$\int \Delta f\, d^3v$, so the density, the potential and the orbits are
those of $f_2$, and $f_2+\Delta f$ is an equilibrium whenever it is
non-negative. His "demon" (p. 207) takes $\Delta f=\mathrm{Sgn}(L_z)\,f_2$:
every star circulates the same way about $z$.

progenax samples the one-parameter family between $f_2$ and the demon's
cluster,

```{math}
:label: lynden-bell-df
f(E, L^2, L_z) \;=\; f_2(E, L^2)\,\bigl[1 + \lambda\,\mathrm{Sgn}(L_z)\bigr],
\qquad 0 \le \lambda \le 1,
```

by drawing a star from $f_2$ and, if $L_z<0$, reversing it with probability
$\lambda$. The reversal reflects the azimuthal velocity,

```{math}
:label: vphi-reflection
\mathbf v \;\to\; \mathbf v - 2\,(\mathbf v\cdot\hat{\boldsymbol\phi})\,\hat{\boldsymbol\phi},
```

which flips $L_z$ and keeps $|\mathbf v|$, $v_r$ and $L^2$ (so $E$ and
$f_2$). The first moment is $\langle v_\phi\rangle(r,\theta)=\lambda\langle|v_\phi|\rangle$;
for an isotropic $f_2$, $\langle|v_\phi|\rangle=\langle v\rangle(r)/2$. The
second moments are those of $f_2$, so $Q$, $\sigma_r$ and $\beta(r)$ do not
change; the rotational energy is drawn from the random motions, and the
azimuthal dispersion about the mean falls to
$\langle v_\phi^2\rangle-\lambda^2\langle|v_\phi|\rangle^2$.

**Oracle.** For the isotropic Plummer model with $\lambda=1$,
Lynden-Bell (p. 207) gives the mean angular momentum per unit mass

```{math}
:label: lynden-bell-plummer
\langle L_z\rangle \;=\; \frac{2048}{49\cdot 99\,\sqrt2}\,\sqrt{G M a}
\;=\; 0.298527\,\sqrt{G M a}.
```

An independent quadrature over the Plummer DF reproduces the coefficient to
$9\times10^{-11}$, and a progenax build with $N=2\times10^5$ stars gives
$0.13$ per cent below it, $0.5$ standard errors (`tests/unit/kinematics/test_rotation.py`).

```python
from progenax import PlummerProfile, build_cluster
from progenax.builders_cluster import RotationSpec

ic = build_cluster(PlummerProfile(r_h=1.0), n=20_000, key=key, rotation=0.6)
# or about another axis:
ic = build_cluster(PlummerProfile(r_h=1.0), n=20_000, key=key,
                   rotation=RotationSpec(lam=0.6, axis=jnp.array([1.0, 0.0, 0.0])))
```

### Gradients

The reflection {eq}`vphi-reflection` is continuous across $L_z=0$, where
$v_\phi=0$ and the map is the identity, so derivatives in profile and DF
parameters ($r_h$, $W_0$, $r_a$, ...) flow pathwise through a rotating
build; the audited case `build_cluster[Plummer+rotation]` in $r_h$ agrees
with finite differences to $1.3\times10^{-9}$.

$\lambda$ itself enters only through which stars are reversed, a discrete
choice, so the pathwise derivative in $\lambda$ is zero almost surely and
wrong. `jax.grad` through the build in $\lambda$ therefore raises. The
exact derivative of an expectation comes from label replacement: each
retrograde star is reversed with probability $\lambda$, so

```{math}
\frac{\partial}{\partial\lambda}\,\mathbb E[g] \;=\;
\mathbb E\Bigl[\sum_{i:\,L_{z,i}<0}
\bigl(g\,|_{i\ \mathrm{reversed}} - g\,|_{i\ \mathrm{kept}}\bigr)\Bigr],
```

which `lynden_bell_rotation_surrogate(observable, velocities, positions, u, lam)`
returns as the gradient of a surrogate whose value equals the rotated
observable. For $g=\langle L_z\rangle$ it is exactly
$\sum_{L_z<0}2|L_z|/N$; for the non-additive $g=\langle L_z\rangle^2$ its
mean over 4096 draws matches the closed-form derivative within 4 standard
errors (both tested).

## Composability

Anisotropy is intrinsic to the DF; rotation and an optional virial
rescale are layered by the velocity pipeline:

```python
from progenax.kinematics import (
    PlummerVelocityDF, VelocityModel, RotationParams, sample_velocities_pipeline,
)

model = VelocityModel(
    df=PlummerVelocityDF(r_h=1.0, anisotropy_radius=2.0),   # radial anisotropy
    rotation=RotationParams(lam=0.5),
)
velocities = sample_velocities_pipeline(key, positions, masses, model, G=STELLAR.G)
```

The DF sets $\sigma_r$ and the total tangential second moment; the
reversal turns part of the tangential motion into ordered rotation
without changing either.

## Domain of validity

1. **Osipkov-Merritt non-negativity.** The Plummer model requires
   $r_a\ge0.75a$. The constructor checks concrete scalar inputs; callers must
   enforce this domain for traced parameters. Non-negativity does
   not establish stability under evolution.
2. **Lynden-Bell rotation is bounded.** At most every star circulates the
   same way ($\lambda=1$), so $\langle v_\phi\rangle\le\langle|v_\phi|\rangle$.
   Faster rotation at the same density needs a different $f_2$ (more
   tangential orbits), not a larger $\lambda$.
3. **Spherical only.** The construction keeps the cluster spherical. Rotating
   clusters flatten on the relaxation time; self-consistent flattened
   rotating models are a planned follow-up, not implemented.

## Implementation, validation & references

- **In code:** the rotation lives in
  `src/progenax/kinematics/rotation.py`
  (`apply_lynden_bell_rotation`, `lynden_bell_rotation_surrogate`); the
  Osipkov–Merritt anisotropy is an intrinsic option on the DFs in
  `src/progenax/kinematics/` (`plummer_df.py`, `eff_df.py`). See the
  [kinematics API](../../30-api/kinematics.md).
- **Validated in:** [OM / rotation anisotropy](../../50-validation/rotation-om-anisotropy.md)
  — the realized $\beta(r) = r^2/(r^2+r_a^2)$, the non-negativity bound,
  and the rotation moments.
- **Primary sources:** the Osipkov–Merritt construction is
  {cite:t}`Merritt1985` (the closed-form Plummer bound is Eq. 46);
  the rotation is {cite:t}`LyndenBell1960` (registry bundle
  `lyndenbell1960`, PDF held). Full notes in the
  [bibliography](../../99-bibliography/per-paper/merritt-1985.md).
