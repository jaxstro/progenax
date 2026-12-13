---
title: Kepler orbital elements
description: The six Keplerian orbital elements (a, e, i, Ω, ω, M₀), the derived period, and the conversion to relative phase-space coordinates.
---

# Kepler orbital elements

For a specified gravitational parameter $G(m_1+m_2)$, a binary's
relative elliptic orbit is specified by **six orbital elements**:
the semi-major axis $a$, eccentricity $e$, inclination $i$, longitude
of the ascending node $\Omega$, argument of periastron $\omega$, and
mean anomaly $M_0$ at epoch $t=0$. `KeplerElements` stores these six
fields. The period $P$ is derived from $a$ and the total mass; a
periastron passage time is an alternative phase convention, not an
additional independent element. progenax converts the relative orbit
to component positions and velocities by a barycentric split.

This chapter derives the elements-to-phase-space conversion, lists
the conventions progenax uses, and documents the differentiability
properties that make `KeplerElements` HMC-compatible.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers learning Keplerian orbital elements and how progenax converts them to phase-space coordinates; no prior celestial-mechanics literature assumed.
**Prerequisites:** [binary populations](index.md) (what a binary is in progenax, and the COM placement that this orbit sits on top of).
**You'll get:** the six orbital elements, Kepler's third law, the differentiable elements→$(\mathbf r,\mathbf v)$ pipeline (Kepler-equation solve included), and the relative→component split.
:::

## The elements and derived period

```{list-table}
:header-rows: 1

* - Element
  - Symbol
  - Physical meaning
* - Semi-major axis
  - $a$
  - Half the long axis of the orbit ellipse; sets the orbit size
* - Eccentricity
  - $e$
  - Shape: $e = 0$ circle, $e = 1$ parabola, $0 < e < 1$ ellipse
* - Inclination
  - $i$
  - Tilt of orbit plane relative to a chosen reference plane (typically the cluster's $xy$ plane)
* - Longitude of ascending node
  - $\Omega$
  - Where the orbit crosses the reference plane going "up"
* - Argument of periastron
  - $\omega$
  - Angle from ascending node to periastron, in the orbit plane
* - Mean anomaly at epoch
  - $M$
  - Phase along the orbit at $t = 0$; uniform in time
* - Orbital period
  - $P$
  - Time to complete one orbit, $P = 2\pi\sqrt{a^3 / [G(m_1+m_2)]}$
```

The first five fields specify the ellipse and its orientation; $M_0$
specifies phase. With the total mass and $G$, they determine
$(\mathbf{r}_{\mathrm{rel}}(t), \mathbf{v}_{\mathrm{rel}}(t))$. Angles are
in radians; $a$, $G$, mass and time must use one consistent unit system.

## Kepler's third law

The orbital period and semi-major axis are linked by the total mass:

```{math}
:label: kepler-third
P^2 \;=\; \frac{4\pi^2\,a^3}{G\,(m_1 + m_2)}
\quad\Longleftrightarrow\quad
a \;=\; \biggl[\frac{G\,(m_1+m_2)\,P^2}{4\pi^2}\biggr]^{1/3}.
```

[↗ model card](#card-kepler-third)

progenax exposes both directions:

- `compute_period(a, M_total, G)` — given $a$, returns $P$.
- `period_to_semimajor_axis(period, M_total, G)` — given $P$, returns $a$.

The choice of $a$ vs $P$ as the parameterised quantity matters in
practice: most observational period distributions
([](period-distributions.md)) parameterise $P$ directly. The
`KeplerElements` constructor accepts $a$. Convert a sampled period with
`period_to_semimajor_axis` first, or use `BinaryOrbitalState.from_log_period`,
which also requires the conversion from days to the selected time unit.

## From elements to phase-space coordinates

Converting orbital elements to relative position $\mathbf{r}$ and
velocity $\mathbf{v}$ at time $t$ requires four steps:

**Step 1 — solve Kepler's equation** for the eccentric anomaly $E$:

```{math}
:label: kepler-eq
E - e\,\sin E \;=\; M(t),
\qquad M(t) = M_0 + n\,t,\quad n = 2\pi/P.
```

[↗ model card](#card-kepler-eq)

This is a transcendental equation in $E$. progenax uses a
fixed-iteration Newton solver built on `jax.lax.scan` (not a Python
loop), so the iteration count is static and the whole solve is one
JIT-/grad-compatible trace:

```python
import jax
import jax.numpy as jnp

def solve_kepler(M, e, max_iter=50):
    M_wrapped = jnp.mod(M, 2.0 * jnp.pi)
    # Initial guess E0 = M + 0.85 sign(sin M) e (good for moderate e)
    E0 = M_wrapped + 0.85 * jnp.sign(jnp.sin(M_wrapped)) * e

    def newton_step(E, _):
        f = E - e * jnp.sin(E) - M_wrapped
        f_prime = (1.0 - e) + 2.0 * e * jnp.sin(E / 2.0)**2
        E_new = E - f / f_prime
        return E_new, None

    E, _ = jax.lax.scan(newton_step, E0, None, length=max_iter)
    return E
```

Newton iteration is locally quadratic near a simple root. The existing
`max_iter=50` budget is fixed; it is not a uniform accuracy guarantee
for every $e<1$. Near the parabolic limit, inspect the equation residual
and the physical observable. Subtractive orbital energy can be
ill-conditioned even when the position and velocity are accurate.

**Step 2 — eccentric anomaly to true anomaly** $\nu$:

```{math}
:label: true-anomaly
\tan(\nu/2) \;=\; \sqrt{\frac{1+e}{1-e}}\,\tan(E/2).
```

**Step 3 — orbit-plane coordinates.** Position and velocity in the
orbit plane (with periastron along the $x$-axis):

```{math}
:label: orbit-plane
\begin{aligned}
r &= a\,(1 - e\,\cos E) \\
\mathbf{r}_{\mathrm{op}} &= r\,(\cos\nu,\,\sin\nu,\,0) \\
\mathbf{v}_{\mathrm{op}} &= \frac{n\,a^2}{r}\,(-\sin E,\,\sqrt{1-e^2}\cos E,\,0)
\end{aligned}
```

**Step 4 — rotate into the reference frame** via three Euler-angle
rotations (about $z$ by $\Omega$, then $x$ by $i$, then $z$ by
$\omega$):

```{math}
:label: rotation
\mathbf{r}_{\mathrm{rel}} \;=\; R_z(\Omega)\,R_x(i)\,R_z(\omega)\,\mathbf{r}_{\mathrm{op}},
\qquad
\mathbf{v}_{\mathrm{rel}} \;=\; R_z(\Omega)\,R_x(i)\,R_z(\omega)\,\mathbf{v}_{\mathrm{op}}.
```

The full pipeline is one JIT trace and fully `vmap`-able over a
population of binaries.

## From relative to component coordinates

Given $\mathbf{r}_{\mathrm{rel}} = \mathbf{r}_2 - \mathbf{r}_1$ and
component masses $m_1, m_2$, the individual particle coordinates are

```{math}
:label: components
\begin{aligned}
\mathbf{r}_1 &= -\frac{m_2}{m_1 + m_2}\,\mathbf{r}_{\mathrm{rel}} \\
\mathbf{r}_2 &= +\frac{m_1}{m_1 + m_2}\,\mathbf{r}_{\mathrm{rel}}
\end{aligned}
```

[↗ model card](#card-components)

with the corresponding velocity decomposition for $\mathbf{v}_1,
\mathbf{v}_2$. These are then *added to* the binary's centre-of-mass
position and velocity (which come from the spatial profile and
velocity DF — see [](index.md)) to produce the absolute particle
coordinates.

## Sampling: isotropic angles + population distributions

For a Monte Carlo binary population, progenax chooses the six
elements through these steps (the sampled $P$ determines $a$):

1. **$P$** from the population period distribution
   ([](period-distributions.md)) — typically a log-normal or
   {cite:t}`Sana2012` empirical fit.
2. **$a$** from $P$ and $m_{\mathrm{tot}}$ via {eq}`kepler-third`.
3. **$e$** from the population eccentricity distribution
   ([](eccentricity.md)) — thermal, uniform, or
   {cite:t}`MoeDiStefano2017` period-dependent.
4. **$\cos i \sim \mathcal{U}(-1, 1)$** — isotropic inclination.
5. **$\Omega \sim \mathcal{U}(0, 2\pi)$** — uniform.
6. **$\omega \sim \mathcal{U}(0, 2\pi)$** — uniform.
7. **$M_0 \sim \mathcal{U}(0, 2\pi)$** — uniform orbital phase.

The mass ratio $q$ comes from [](../imfs/mass-ratio-distributions.md);
the binary fraction from [](../imfs/multiplicity-statistics.md). The
six elements, component masses and $G$ specify the orbit completely.

## Differentiability properties

For fixed iteration count and well-conditioned elliptic inputs,
`KeplerElements.to_state` supports local derivatives through the
continuous elements. Specifically:

- $\partial\mathbf{r}/\partial a$, $\partial\mathbf{r}/\partial e$,
  $\partial\mathbf{r}/\partial(i, \Omega, \omega, M_0)$, and
  derivatives through a period-to-$a$ conversion flow through
  {eq}`orbit-plane`–{eq}`rotation`.
- The Newton iterations on Kepler's equation {eq}`kepler-eq` are a
  fixed-count `jax.lax.scan`, gradient-compatible.

This matters when *fitting* binary orbits — e.g. inferring $(a, e,
i, \Omega, \omega, M_0)$ from radial-velocity or astrometric
observations of a known binary. The orbit map can enter a JAX likelihood. Circular and equatorial
coordinate degeneracies make inverse angle recovery nonunique; near-parabolic
conditioning, phase wrapping and empirical population switches need separate
checks. A pathwise derivative at fixed random draws does not differentiate
discrete binary membership probabilities.

## Domain of validity

1. **Bound elliptic orbits only** ($0 \le e < 1$, $a>0$, $G(m_1+m_2)>0$). Hyperbolic orbits ($e \ge 1$)
   represent unbound encounters, not binaries; they are not handled
   by `KeplerElements`.
2. **Two-body approximation.** Higher-order multiples (triples,
   quadruples) are not represented by a single `KeplerElements`
   instance. Hierarchical triples can be described using nested Kepler
   coordinates, but the current companion builders generate at most one
   companion per primary; they do not construct or qualify a triple hierarchy.
3. **Newtonian gravity.** Relativistic effects (periastron precession,
   orbital decay via gravitational waves) are not included. For
   compact or high-eccentricity binaries, assess relativistic corrections
   from periapsis, masses and the timescale of the intended observation.

## Implementation, validation & references

- **In code:** `src/progenax/binaries/kepler.py` (`KeplerElements`, the
  fixed-iteration Kepler-equation solver, and the elements→phase-space
  conversion), with `compute_period` / `period_to_semimajor_axis` in
  `src/progenax/binaries/kepler_period.py`. See the
  [binaries API](../../30-api/binaries.md).
- **Validated in:** [binary-aware recovery](../../50-validation/binary-imf.md)
  — the binary regression suite that exercises the orbit machinery
  (Kepler's third law to $\sim 10^{-10}$).
- **Primary sources:** Kepler-element machinery is standard textbook
  material; Murray & Dermott *Solar System Dynamics*, Ch. 2, gives a clean
  derivation, and modern N-body codes (NBODY6, COSMIC) use the same
  conventions. progenax's `KeplerElements` is JAX-native via
  {cite:t}`Equinox`'s PyTree pattern; the Newton solver follows the
  standard fixed-iteration approach.
