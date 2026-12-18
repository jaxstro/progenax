---
title: Eccentricity distributions
description: Three eccentricity distribution families — thermal f(e) = 2e, uniform f(e) = 1, and Moe & Di Stefano (2017) period-dependent — with their physical meaning, sampling, and tidal-circularisation regime.
---

# Eccentricity distributions

The orbital eccentricity $e$ is the third free parameter (alongside
$P$ and $q$) in the {cite:t}`MoeDiStefano2017` joint binary-population
calibration. Unlike $P$ and $q$, the eccentricity distribution is
**period-dependent**: short-period binaries are tidally circularised
(small $e$); long-period binaries retain whatever eccentricity they
formed with. The empirical distribution depends on primary mass as well
as period; long-period solar-type binaries need not be thermal. progenax
implements the three families below, plus a qualitative
`LogisticThermalEccentricity` blend. Every law is drawn per binary as
`sample(key, periods, m1, m2)`, because its upper limit depends on the
orbit and the two stars.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers choosing a binary eccentricity distribution and learning why it is period-dependent; no prior binary-statistics literature assumed.
**Prerequisites:** [Kepler orbital elements](kepler-elements.md) (eccentricity $e$ is the orbit-shape element) and [period distributions](period-distributions.md) (the Moe form is period-dependent).
**You'll get:** the thermal, uniform, and Moe & Di Stefano period-dependent $f(e)$ laws, their sampling, the Roche-lobe ceiling, and how tidal circularisation enters.
:::

```{list-table}
:header-rows: 1

* - Distribution
  - $f(e)$
  - Physical meaning
* - **Thermal**
  - $f(e) = 2e$
  - A statistical phase-space law; isotropic directions alone do not determine $f(e)$
* - **Uniform**
  - $f(e) = 1$
  - A uniform baseline on the chosen eccentricity interval
* - **{cite:t}`MoeDiStefano2017`**
  - Period-dependent
  - Empirical mass/period-dependent power law, with a circular point-mass branch
```

This chapter derives each form, sets out the period-dependent
transitions, and documents progenax's sampling implementation.

## Thermal: $f(e) = 2e$

The thermal eccentricity distribution dates to {cite:t}`Heggie1975`
and is a statistical model for dynamically processed binaries:

```{math}
:label: thermal
f(e) \;=\; 2e,\qquad e \in [0, 1].
```

[↗ model card](#card-thermal)

At fixed semi-major axis and masses, the specific angular momentum
satisfies $h^2=G(m_1+m_2)a(1-e^2)$. A distribution uniform in $h^2$
therefore gives $f(e)=2e$ by its change-of-variables Jacobian. This
assumption concerns angular-momentum magnitude; isotropy of its direction
alone does not imply a thermal eccentricity law. The factor of two
normalizes the ideal interval $[0,1]$.

The mean and median:

```{math}
\langle e \rangle \;=\; 2/3 \approx 0.67,\qquad
e_{\mathrm{med}} \;=\; 1/\sqrt{2} \approx 0.71.
```

### The Roche ceiling of each pair

A thermal law on the whole of $[0,1]$ puts some pairs on orbits whose
pericentre $a(1-e)$ lies inside a star. progenax truncates the law at the
eccentricity where either star, at its zero-age main-sequence radius
{cite:p}`Tout1996`, would fill its Roche lobe at pericentre. The lobe is
{cite:t}`Eggleton1983`'s volume-equivalent radius in units of the separation,

```{math}
:label: eggleton-rl
r_L(q) \;=\; \frac{0.49\,q^{2/3}}{0.6\,q^{2/3} + \ln\!\left(1 + q^{1/3}\right)},
\qquad 0 < q < \infty,
```

where $q$ is the mass of the star whose lobe is measured over its companion's.
Eggleton states that the formula matches his integrated lobe volumes to better
than 1 per cent over the whole range of $q$; the registry test reproduces his
Table 1 to the printed four decimals. Contact at pericentre, $R_i = r_L(q_i)\,a(1-e)$,
gives the ceiling

```{math}
:label: roche-ceiling
e_{\max}(P, m_1, m_2) \;=\; 1 - \max_{i=1,2} \frac{R_i}{r_L(q_i)\,a},
\qquad q_1 = \frac{m_1}{m_2},\; q_2 = \frac{m_2}{m_1},
```

with $a$ from Kepler's third law, $a^3 = G(m_1+m_2)P^2/4\pi^2$. At fixed
masses $1-e_{\max} \propto a^{-1} \propto P^{-2/3}$. Two $1\,M_\odot$ ZAMS
stars ($R = 0.888\,R_\odot$) have $e_{\max} = 0.558$ at $P = 1$ d, $0.905$ at
10 d, $0.954$ at 30 d and $0.996$ at $10^3$ d; wide pairs approach
$e_{\max} = 1$. Because it is the contact limit, it lies above the
{cite:t}`MoeDiStefano2017` population ceiling of the next section, which keeps
Roche filling below 70 per cent ($0.66$ at 10 d). A pair with $e_{\max} \le 0$ overfills a lobe even
on a circular orbit; it is a contact system, and the law draws it circular.

The lobe of {eq}`eggleton-rl` belongs to a circular orbit with the stars
rotating synchronously. Applying it at the pericentre of an eccentric orbit is
an approximation and the one assumption of this ceiling; the lobe of an
eccentric or non-synchronous orbit is not modelled.

On $[0,e_{\max}]$ the normalized density is $2e/e_{\max}^2$, the mean is
$2e_{\max}/3$ and the median is $e_{\max}/\sqrt2$. `ThermalEccentricity()`
has no parameters and samples via inverse-CDF:

```python
u = jax.random.uniform(key, periods.shape)
e_max = thermal.e_max(periods, m1, m2)      # Roche ceiling of each pair
e = jnp.where(e_max > 0, e_max * jnp.sqrt(u), 0.0)  # F(e) = (e/e_max)^2
```

The quantile is analytic, and its derivative with respect to the period is
exact: $\partial e/\partial \ln P = \sqrt{u}\,\tfrac{2}{3}(1-e_{\max})$.

## Uniform: $f(e) = 1$

A uniform eccentricity law is a baseline choice, not a consequence of
an unspecified formation channel. It maximizes entropy relative to
the measure $\mathrm{d}e$ on a fixed interval; another parameterization
changes that statement.

```{math}
:label: uniform-ecc
f(e) \;=\; 1,\qquad e \in [0, 1].
```

[↗ model card](#card-uniform-ecc)

`UniformEccentricity(e_max=c)` instead normalizes on $[0,c]$, with
density $1/c$, quantile $e=cu$, and mean and median $c/2$. Its default
is $c=0.9$, with `e_min=0`. This fixed limit is not a Roche ceiling: at short
periods it admits orbits whose pericentre lies inside a star. A nonzero lower bound gives density
$1/(e_{\max}-e_{\min})$ and quantile
$e_{\min}+u(e_{\max}-e_{\min})$. Choosing it for a physical population requires an explicit
model assumption; there is no universal short-period default law.

## Moe & Di Stefano (2017): the period- and mass-dependent power law

{cite:t}`MoeDiStefano2017` find (their §9.2, Fig. 36) that the
eccentricity distribution is a **power law** $p(e) \propto e^{\eta}$ on
$0 \le e \le e_{\max}(P)$, with the slope $\eta$ depending on *both*
orbital period and primary mass — not the $\delta$-plus-thermal blend
that older qualitative pictures suggest. The qualitative
{cite:t}`DuquennoyMayor1991`-style picture (short-period orbits tidally
circularised, long-period orbits thermal) is a useful intuition for the
*trend*, but progenax implements Moe's quantitative law:

```{list-table} Qualitative period picture (Duquennoy & Mayor 1991), for intuition only — progenax samples the quantitative Moe & Di Stefano $e^{\eta}$ law below.
:header-rows: 1

* - Period range
  - Eccentricity behaviour
  - Physical mechanism
* - Short ($P \lesssim$ few d)
  - Near-circular ($e \approx 0$)
  - Tidal circularisation; $e$ rapidly damped by stellar tides
* - Intermediate
  - Smoothly rising $\langle e\rangle$
  - Partial circularisation
* - Long ($P$ large)
  - Early-type populations approach near-thermal; solar-type populations can remain flatter
  - Tides do not act on Hubble timescales
```

The slope follows {cite:t}`MoeDiStefano2017` Eqs. 17–18 (verified
against their Fig. 36):

```{math}
:label: moe-eta-ecc
\eta(M_1, P) =
\begin{cases}
0.6 - \dfrac{0.7}{\log_{10} P - 0.5}, & 0.8 < M_1 < 3\,\Msun\ \text{(Eq. 17, late-type)} \\[1ex]
0.9 - \dfrac{0.2}{\log_{10} P - 0.5}, & M_1 > 7\,\Msun\ \text{(Eq. 18, early-type)}
\end{cases}
```

[↗ model card](#card-moe-eta-ecc)

with linear interpolation in $M_1$ across $3$–$7\,\Msun$. For a cap
$c=e_{\max}(P)$ and $\eta>-1$, the normalized density is
$(\eta+1)e^\eta/c^{\eta+1}$ and mean is $c(\eta+1)/(\eta+2)$.
Thus $\eta=0$ is uniform and $\eta=1$ is thermal on that interval;
short-period massive binaries are driven to
$\eta < 0$ (circularising), and $\eta \le -1$ (very short $P$,
$e^{\eta}$ non-normalisable) returns $e \approx 0$ by construction. The
upper limit is the period-dependent Roche-lobe ceiling (their Eq. 3),

```{math}
:label: moe-emax-ecc
e_{\max}(P) \;=\; 1 - \Bigl(\frac{P}{2\,\mathrm{d}}\Bigr)^{-2/3} \quad (P > 2\ \mathrm{d}),
```

[↗ model card](#card-moe-emax-ecc)

used by the paper for main-sequence binary populations (e.g.
$e_{\max}(10\,\mathrm{d}) \approx 0.66$, $e_{\max}(100\,\mathrm{d})
\approx 0.93$); $P \le 2$ d has zero cap. The slope fits of Eqs. 17 and 18
are finite only for $\log_{10}(P/\mathrm{d}) > 0.5$; where they are not, or
where $\eta \le -1$ makes $e^\eta$ non-normalizable, or where the cap is
zero, the orbit is circular. On the active branch the quantile is
$e=c u^{1/(\eta+1)}$. The circular branch is a point mass at zero; `pdf`
returns only the continuous part, zero on that branch. The branch
boundaries are discontinuities of the law, so no smoothness claim holds
across them.

## Sampling implementation

```python
from progenax.binaries import (
    ThermalEccentricity,
    UniformEccentricity,
    MoeEccentricity,
)

# periods_days, m1, m2: one entry per binary (days, Msun)

# Thermal below each pair's Roche ceiling
thermal = ThermalEccentricity()
e_thermal = thermal.sample(key, periods_days, m1, m2)

# Uniform baseline on [0, 0.9]; ignores the orbit
uniform = UniformEccentricity()
e_uniform = uniform.sample(key, periods_days)

# Moe17 period- and mass-dependent; m2 is not used
moe = MoeEccentricity()
e_moe = moe.sample(key, periods_days, m1, m2)
```

Every law has the signature `sample(key, periods, m1, m2)`, with periods in
days and masses in $M_\odot$. The thermal laws use both masses through the
ceiling {eq}`roche-ceiling`; `MoeEccentricity` uses the primary mass, because
its slope $\eta(\log P, M_1)$ ({eq}`moe-eta-ecc`) depends on it. The module has no fields: the only
ceiling is the period-dependent Roche relation {eq}`moe-emax-ecc`, which is
below 1 at every finite period. Eqs. 17 and 18 are fitted to $\log P < 6$ and
$\log P < 5$ and are applied to the full period range ($\log P \le 8$); for
early-type primaries {cite:t}`MoeDiStefano2017` caution that most companions at
$\log P \approx 6$–$8$ are tertiaries of hierarchical triples, whose
eccentricities are further limited by dynamical stability, and triples are not
modelled.

## Tidal circularisation in detail

Tidal circularisation operates on a timescale {cite:p}`Hurley2002`

```{math}
:label: tidal-timescale
\tau_{\mathrm{circ}} \;\propto\; \biggl(\frac{a}{R_\star}\biggr)^{\!8} \cdot \frac{1}{q\,(1 + q)}
```

with $R_\star$ the primary's radius, holding the stellar tidal coefficient
and other structure factors fixed. The omitted prefactor carries time
units; this scaling is not a complete timescale formula. Radiative and
convective damping require different stellar prescriptions. The strong
$a^8$ dependence in the quoted equilibrium-tide scaling makes
circularisation effective only for very short orbits — typically
$P \le 4$ d for solar-type primaries on the main sequence. For
massive stars (larger radii) the circularisation cutoff extends to
slightly longer periods.

progenax's `MoeEccentricity` handles short-period circularisation
*intrinsically*: where the Roche ceiling {eq}`moe-emax-ecc` and the
$\eta \le -1$ branch drive $e \to 0$ (at $P \le 2$ d the ceiling is
exactly 0). There is **no** separate circular-cutoff knob, and the module
has no fields. Surveys
targeting evolved stars (red giants with $R_\star \gg R_\odot$) need a
longer effective cutoff than the main-sequence relation provides; that
would require a stellar-evolution-aware Roche radius (a future
`startrax` coupling), not a constructor argument here.

## Joint $f(P, e, q, M_1)$ when consistency matters

For population studies that need mass-dependent period/eccentricity
prescriptions, progenax provides `MassDependentBinaryConfig` and
`sample_mass_dependent_orbits`:

```python
import jax.numpy as jnp
from progenax.binaries import (
    LogNormalPeriod,
    MassDependentBinaryConfig,
    MoeEccentricity,
    SanaOBPeriod,
    ThermalEccentricity,
    sample_mass_dependent_orbits,
)

config = MassDependentBinaryConfig(
    m_break=8.0,
    low_mass_period=LogNormalPeriod(),
    high_mass_period=SanaOBPeriod(),
    low_mass_eccentricity=ThermalEccentricity(),
    high_mass_eccentricity=MoeEccentricity(),
)

primary_masses = jnp.array([1.0, 5.0, 10.0, 20.0])
companion_masses = 0.5 * primary_masses
periods, eccentricities = sample_mass_dependent_orbits(
    primary_masses, companion_masses, config, key
)
```

This samples periods and eccentricities. The fully joint
Moe & Di Stefano mass-ratio and multiplicity model lives in the IMF
binary module, not in this eccentricity sampler.

## Domain of validity

1. **Bound orbits only** ($e < 1$). Marginally-bound or hyperbolic
   encounters are not represented — they are not "binaries" in the
   sense progenax models.
2. **Two kinds of ceiling.** The thermal laws stop each pair where either
   ZAMS star would fill its Roche lobe at pericentre
   ({eq}`roche-ceiling`). The `MoeEccentricity` cap depends on period alone,
   following the source's main-sequence population prescription (Roche
   filling at most 70 per cent); it does not prove that each realized system
   avoids contact. Neither ceiling follows stellar evolution: evolved stars,
   with $R_\star \gg R_\odot$, need a radius from an evolution model.
3. **Metallicity assumption** — the {cite:t}`MoeDiStefano2017` calibration is
   solar-metallicity. Tidal-circularisation efficiency varies with
   internal stellar structure, which is metallicity-dependent. For
   metal-poor populations expect the cutoff period to shift slightly.
4. **No magnetic-braking evolution.** Magnetic braking changes spin
   angular momentum and can couple to an orbit through tides.
   This sampler does not evolve either mechanism. Applications targeting
   magnetic activity or evolved binaries require an explicit evolution model.

## Implementation, validation & references

- **In code:** `src/progenax/binaries/eccentricity.py`
  (`ThermalEccentricity`, `UniformEccentricity`, `MoeEccentricity`,
  `LogisticThermalEccentricity`, and the ceiling `roche_eccentricity_ceiling`
  with `eggleton_roche_lobe_radius`),
  with mixed-population routing in
  `src/progenax/binaries/mass_dependent.py`. See the
  [binaries API](../../30-api/binaries.md).
- **Validated in:** [binary-aware recovery](../../50-validation/binary-imf.md).
- **Primary sources:** the thermal distribution is {cite:t}`Heggie1975`;
  the period-dependent power law is {cite:t}`MoeDiStefano2017` (Eqs.
  17–18, verified against their Fig. 36); the tidal-circularisation
  timescale follows {cite:t}`Hurley2002`. Full notes in the
  [bibliography](../../99-bibliography/per-paper/moe-distefano-2017.md);
  for population-synthesis context see {cite:t}`Sana2012`.
