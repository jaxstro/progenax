---
title: Multiplicity statistics (Moe & Di Stefano 2017)
description: The joint binary-population statistics f(M₁, q, P, e) from Moe & Di Stefano 2017 — mass-dependent binary fractions, three period regimes, terminology pitfalls, and the survey-selection corrections that produced the calibration.
---

# Multiplicity statistics: the {cite:t}`MoeDiStefano2017` joint distribution

```{seealso}
This chapter covers the *empirical* binary statistics that progenax's
[](binary.md) framework consumes. For the likelihood that
*marginalises* over them, see [](binary-aware-likelihood.md). For how
the choice of *observation operator* (mass-add vs photometric)
controls the size of the bias, see [](observation-operators.md).
```

A practical binary-aware IMF requires knowing *the joint distribution*
of binary parameters: the probability that a primary of mass $M_1$ has
a companion at all, and conditional on having one, the joint
distribution of mass ratio $q$, orbital period $P$, and eccentricity
$e$. {cite:t}`MoeDiStefano2017` compiled the most comprehensive such census
to date, combining spectroscopic, eclipsing, long-baseline
interferometric, adaptive-optics, and common-proper-motion samples,
each carefully corrected for its own selection function. The result
is the calibration progenax depends on.

This chapter unpacks two of the most consequential findings from that
work — that binary properties are not universal, and that the joint
distribution is not separable — then catalogues the per-mass and
per-period numbers progenax stores as backing data.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers learning the empirical binary-population statistics that progenax's binary-aware IMF consumes; no prior multiplicity-survey literature assumed.
**Prerequisites:** the [classical IMFs](classic.md) (the single-star $\xi(m)$ these statistics modify).
**You'll get:** why binary properties vary with primary mass and why the joint $f(M_1, q, P, e)$ is non-separable, the companion-frequency / multiplicity-fraction / binary-fraction vocabulary, the per-mass $f_b$ and twin-fraction grids, and how the calibration was selection-corrected.
:::


```{figure} ../figures/moe_pqe.webp
:label: fig-moe-pqe
:width: 100%

The Moe & Di Stefano statistics, sampled (seed 41, $4\times10^5$ primaries
per $M_1$). **(a)** $g(q)$ for three $(M_1, P)$ slices: the twin excess is a
short-period, mass-dependent feature — enormous for solar primaries, moderate
for $M_1 = 10\,\mathrm{M_\odot}$ at short $P$, absent at long $P$. The $q$
distribution is not separable from $(M_1, P)$. **(b)** the $(\log P, e)$
plane under the Roche ceiling $e_{\max}(P)$: the sampled binaries hug the
ceiling but never cross it, and the $P \le 2$ d pile is fully circularized.
Regenerate: `python -m laboratory.icviz --only moe-pqe`.
```

## Two properties that complicate the naive picture

**Property 1: binary properties vary systematically with primary mass.**
Lower-mass stars and higher-mass stars have qualitatively different
binary populations. Treating "the binary fraction" as a constant
$f_b \approx 0.5$ (a common shortcut in earlier work) is correct on
average for solar-type primaries but wrong by factors of $\sim 2$ at
the mass-spectrum extremes.

**Property 2: the joint distribution is not separable.**

```{math}
:label: not-separable
f(M_1, q, P, e) \;\neq\; f(M_1)\,f(q)\,f(P)\,f(e)
```

The mass-ratio distribution depends on both $M_1$ *and* $P$;
eccentricity depends on $P$; companion frequency depends on both
$M_1$ and $P$. Treating these as independent factors introduces
correlated errors that are subtle but systematic — a common pitfall
in older population-synthesis work.

progenax respects this non-separability by sampling the joint
$f(M_1, q, P, e)$ from the {cite:t}`MoeDiStefano2017` piecewise fits:
the master parameter set (their Table 1, Eq. 2) plus the per-mass
multiplicity statistics (Table 13), the period-conditional mass-ratio
slopes (Table 11), and the eccentricity slopes (Tables 10 and 12).

## Terminology: companion frequency vs binary fraction

```{warning}
{cite:t}`MoeDiStefano2017` are careful about three closely-related quantities;
many earlier papers conflate them. progenax's docstrings follow the
Moe & Di Stefano vocabulary exactly.
```

```{list-table}
:header-rows: 1

* - Quantity
  - Definition
  - Range
* - **Companion frequency** $f_{\log P;\,q > q_{\min}}(M_1, P)$
  - Mean number of companions per primary, per decade of $\log P$, with $q$ above some threshold
  - $\ge 0$, can exceed 1
* - **Multiplicity frequency** $f_{\mathrm{mult};\,q > 0.1}(M_1)$
  - Companion frequency integrated over all periods (still per primary, not per system)
  - $\ge 0$, can exceed 1 (= 2.1 for O-stars)
* - **Binary fraction** (multiplicity fraction)
  - Probability that a primary has *at least one* companion
  - $\le 1$ by definition
```

For O-type primaries, $f_{\mathrm{mult}} \sim 2.1$ — the typical
O-star has 2+ companions. The "binary fraction" in the sense of
"probability of at least one companion" is then close to 1, while
the *companion frequency* exceeds 2.

In simplified models (like progenax's `BinaryIMF`) that allow at most
one companion per primary, the "binary fraction" $f_b(m_1)$ is treated
as a probability — i.e. it is bounded above by 1. This is a deliberate
simplification; the implications for inferred IMF slopes are
documented at [](binary.md#binary-imf-limitations).

## Mass-dependent binary fraction

```{list-table} Probability of a stellar companion ($m_2\ge0.08\,\Msun$, $0.2<\log P\,[\mathrm{d}]<8$), `MassDependentBinaryFraction`. From $0.8\,\Msun$ up it is the multiplicity fraction $1-\mathcal{F}_{n=0}$ of {cite:t}`MoeDiStefano2017` Table 13 (**not** the companion *frequency*); below, the stellar part of {cite:t}`DucheneKraus2013`.
:header-rows: 1

* - Primary mass $M_1$
  - $f(M_1)$
  - Source
* - $0.089\,\Msun$
  - 0.097
  - Duchêne & Kraus $\lesssim0.1\,\Msun$ bin: 0.22 incl. brown dwarfs
* - $0.224\,\Msun$
  - 0.198
  - Duchêne & Kraus $0.1$–$0.5\,\Msun$ bin: 0.26 incl. brown dwarfs
* - $0.5\,\Msun$
  - 0.323
  - bridge (no measurement constrains $0.5$–$0.8\,\Msun$)
* - $0.8$–$1\,\Msun$
  - 0.40
  - Moe & Di Stefano, solar type
* - $3.5\,\Msun$
  - 0.59
  - A / late B
* - $7\,\Msun$
  - 0.76
  - mid B
* - $12\,\Msun$
  - 0.84
  - early B
* - $\ge 28\,\Msun$
  - 0.94
  - O (held above the evaluation mass)
```

Between rows $f$ is linear in $\log M_1$ above $0.8\,\Msun$ and follows the joint law
below (see [](mass-ratio-distributions.md)); it is exactly 0 at $0.08\,\Msun$. The trend
is steep: a $0.1\,\Msun$ star has a stellar companion one time in ten, an O star almost
always. That tenfold range is the leading-order reason that single-IMF inferences from
binary-rich populations are biased — see [](binary.md).

```{note}
**Duchêne & Kraus's published multiplicities include brown-dwarf companions.**
Only companions above $0.08\,\Msun$ are kept here, so the first two rows are smaller
than the published 0.22 and 0.26: at $0.089\,\Msun$ the near-twin law
$p(q)\propto q^{4.2}$ leaves only $q>0.89$ to stellar companions. See the
[source note](../../99-bibliography/per-paper/moe-distefano-2017.md).
```

## Three orbital-period regimes

{cite:t}`MoeDiStefano2017` identify three qualitatively distinct period regimes:

```{list-table}
:header-rows: 1

* - Regime
  - Period range
  - Properties
* - **Short**
  - $P \lesssim 20$ d
  - Tidally circularised orbits ($e \lesssim 0.4$). Modest mass ratios ($\langle q\rangle \approx 0.5$). Small twin excess.
* - **Intermediate**
  - $\log_{10}(P/\mathrm{d}) \approx 3.5$ ($a \approx 10$ AU)
  - Peak companion frequency. Mass ratios weighted toward small values ($q \approx 0.2$–$0.3$). Thermal eccentricity distribution $f(e) = 2e$.
* - **Long**
  - $\log_{10}(P/\mathrm{d}) \approx 5.5$–$7.5$ ($a \approx 200$–$5000$ AU)
  - Outer tertiary components in hierarchical triples. Mass-ratio distribution nearly consistent with random pairings drawn from the IMF.
```

The three regimes have distinct mass-ratio distributions, which is
the source of the period-conditional structure in $g(q \mid M_1, P)$.
progenax's default `BinaryIMF` uses *period-averaged* mass-ratio
parameters reduced from {cite:t}`MoeDiStefano2017` Table 13; surveys sensitive to a
specific period range (spectroscopic = short-period, visual = wide)
need a full period-conditional likelihood layer. That layer is
described conceptually in [](mass-ratio-distributions.md), but the
current `BinaryIMF` does not export a `with_period_conditional()`
constructor.

## How the calibration was derived

{cite:t}`MoeDiStefano2017` analysed dozens of binary samples, each spanning a
narrow interval of $M_1$ and $P$. For each sample they:

1. Identified the relevant **selection function** of the survey
   technique (spectroscopic surveys are biased toward large $q$ and
   short $P$; visual surveys are biased toward wide separations).
2. **Corrected** for incompleteness using the known selection
   function of each technique.
3. Fit the **intrinsic** mass-ratio distribution as a power-law plus
   twin excess (see [](mass-ratio-distributions.md)).
4. Identified a $\sim 30\%$ contamination rate from white-dwarf
   companions masquerading as main-sequence binaries in spectroscopic
   samples, and corrected for it.

The inferred joint distribution carries survey and calibration
uncertainty. `MoeDiStefano2017Full` and `MoePeriod` interpolate the
mass/period grids; `StellarCompanionJoint` joins them to the low-mass law
and supplies the companion probability (`MassDependentBinaryFraction`) and
the period-integrated mass-ratio law (`StellarCompanionMassRatio`) used by
`BinaryIMF` and `MoeCompanions`.

## Solar-mass calibration and the twin excess

In the reduced Gaussian-mixture model, solar-type primaries
($0.8$–$1.2\,\Msun$) have the largest stored weight,
$f_{\mathrm{twin}}=0.10$. This is not a verbatim Table 13 excess
fraction. The Gaussian component lies near $q=1$ with width
$\sigma_{\mathrm{twin}} \approx 0.03$, sitting on top of the
power-law $q^\gamma$ background. The reduced model assigns the remaining probability to the power law.
Its stored weights vary across primary-mass bins:

```{list-table}
:header-rows: 1

* - Primary mass
  - $f_{\mathrm{twin}}$
  - Behaviour
* - $M_1 < 0.8\,\Msun$
  - 0.05
  - Modest twin excess
* - $0.8$–$1.2\,\Msun$
  - **0.10**
  - Peak — solar-type strongest twin signature
* - $1.2$–$3.5\,\Msun$
  - 0.08
  - Slightly lower
* - $M_1 > 3.5\,\Msun$
  - 0.03
  - Massive stars rarely twin
```

The full $g(q \mid M_1)$ form combining the power law and twin excess
is documented in [](mass-ratio-distributions.md).

## Higher-order multiples

progenax's default `BinaryIMF` model caps at one companion per
primary. Real populations include triples, quadruples, and higher:
$\sim 10\%$ of solar-type systems are triples, rising to $> 50\%$ for
O-type {cite:p}`MoeDiStefano2017,Sana2012`. The single-companion approximation
*underestimates* the high-mass distortion (a triple with masses
$m_1 + m_2 + m_3$ inflates the system mass more than the binary
$m_1 + m_2$). For O-star-dominated populations this is a substantial
effect; for solar-type-dominated populations it is a small correction.

Higher-order multiples require an explicit companion-count distribution
and hierarchical orbital architecture with stability constraints. A
Poisson count alone does not specify those correlations. The current
companion builders generate at most one companion per primary.

## Check yourself

:::{dropdown} 1. Where does the twin spike live?
Before studying {numref}`fig-moe-pqe`(a): which of the three slices carries
the strongest $q > 0.95$ excess — solar short-$P$, massive short-$P$, or
massive long-$P$? Rank them, then check. (Twins are a short-period
phenomenon, strongest for low-mass primaries.)
:::

:::{dropdown} 2. Measure the twin fraction
Sample `MoeCompanions()` on $10^5$ solar primaries, select
$0.2 < \log P < 2$, and compute the excess fraction of $q > 0.95$ binaries
over $0.3 < q < 1$. Compare with the Table-13 anchor for that bin (see the
[per-paper note](../../99-bibliography/per-paper/moe-distefano-2017.md)).
:::

## Implementation, validation & references

- **In code:** the joint statistics live in
  `src/progenax/imf/binary/moe_di_stefano.py` (`MoeDiStefano2017Full`,
  `MoePeriod`), `src/progenax/imf/binary/stellar_companions.py`
  (`StellarCompanionJoint`) and the mass-dependent multiplicity in
  `src/progenax/imf/binary/binary_fraction.py`
  (`MassDependentBinaryFraction`) — see the [IMF API](../../30-api/imf.md).
- **Validated in:** [IMF statistics](../../50-validation/imf-statistics.md)
  and [binary-aware recovery](../../50-validation/binary-imf.md), which
  exercise the Table 13 grids and the binary-fraction trend.
- **Primary sources:** {cite:t}`MoeDiStefano2017` (the comprehensive
  joint-distribution census), {cite:t}`Sana2012` (foundational
  massive-star multiplicity), and {cite:t}`Moe2019` (metallicity
  dependence) — full notes in the
  [bibliography](../../99-bibliography/per-paper/moe-distefano-2017.md).
  The period-distribution side is documented at
  [](../binaries/period-distributions.md); the mass-ratio side at
  [](mass-ratio-distributions.md).
