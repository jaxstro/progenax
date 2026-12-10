---
title: Mass-ratio distributions
description: The mass-ratio law of stellar companions, q | M1 and q | M1, P — Moe & Di Stefano (2017) for M1 ≥ 0.8 Msun, Duchêne & Kraus (2013) below, companions above the hydrogen-burning limit only.
---

# Mass-ratio distributions

The mass-ratio distribution $p(q \mid M_1)$, with dimensionless $q=m_2/M_1$ and
primary mass $M_1$ in solar masses, sets how much mass a binary hides inside one
unresolved point. It is the ingredient of the binary-aware likelihood
([](binary-aware-likelihood.md)) that most directly biases an inferred IMF slope:
the binary fraction says *how often* a star is a system, $p(q\mid M_1)$ says *how
much* the companion adds.

progenax draws $q$ from one joint law of period and mass ratio, $p(\log P, q \mid M_1)$.
This page states that law, how its mass ranges are joined, and the period-integrated
$p(q\mid M_1)$ that `BinaryIMF` uses by default.

:::{admonition} Who this page is for
:class: note
**Audience:** new students & researchers learning the mass-ratio statistics behind binary-aware forward models; no prior binary-statistics literature assumed.
**Prerequisites:** the [classical IMFs](classic.md); the broader [multiplicity statistics](multiplicity-statistics.md) for context.
**You'll get:** the period-conditional law above $0.8\,\Msun$, the low-mass law below it, how they are joined, the stellar-companion floor, and how progenax samples and evaluates $q$.
:::

## Companions are stars

Every drawn companion has $m_2 \ge 0.08\,\Msun$, the hydrogen-burning limit. The
smallest allowed mass ratio is therefore

```{math}
:label: q-floor
q_{\mathrm{lo}}(M_1) \;=\; \max\!\left(q_{\min},\ \frac{0.08\,\Msun}{M_1}\right),
\qquad q_{\min}=0.1 .
```

$q_{\min}=0.1$ is where the Moe & Di Stefano census stops being complete
{cite:p}`MoeDiStefano2017`. For $M_1 < 0.8\,\Msun$ the stellar floor is the larger
of the two, and at $M_1 = 0.08\,\Msun$ it reaches $q=1$: such a primary can have no
stellar companion. Brown-dwarf companions are not modelled.

## $M_1 \ge 0.8\,\Msun$: the period-conditional law

{cite:t}`MoeDiStefano2017` (Table 13) fit, at each primary mass and period, a power
law with a break at $q_b=0.3$ and an excess of twins at $q>0.95$. With slopes
$\gamma_s$ below the break and $\gamma_l$ above it, and $F$ the excess-twin fraction of
the $q>0.3$ population, define the continuous power law $\phi(q)=q^{\gamma_s}$ for
$q<q_b$ and $\phi(q)=q_b^{\gamma_s-\gamma_l}q^{\gamma_l}$ above it. With
$I_A=\int_{q_{\min}}^{q_b}\phi\,\mathrm{d}q$, $I_B=\int_{q_b}^{1}\phi\,\mathrm{d}q$ and
$A_t=F I_B/(1-F)$,

```{math}
:label: gq-full
p(q\mid M_1,P)=
\frac{\phi(q)+A_t\,\mathbf{1}_{[0.95,1]}(q)/0.05}{I_A+I_B+A_t},
\qquad q\in[q_{\min},1],
```

zero outside. The indicator $\mathbf{1}_{[0.95,1]}$ is one inside the twin block, so
$A_t/(I_B+A_t)=F$. The grid values are taken at the authors' own evaluation masses
$M_1=1,\,3.5,\,7,\,12,\,28\,\Msun$ (their p. 35) and $\log P=1,3,5,7$, linear in
$\log M_1$ and $\log P$ between nodes. Above $28\,\Msun$ the O-star values hold:
their O-type bin is one population, and {cite:t}`Sana2012` find no mass trend among
O stars above $15\,\Msun$.

The period law $p(\log P\mid M_1)$ and the multiplicity fraction $f(M_1)$ (the
probability of one or more companions with $q>0.1$ and $0.2<\log P\,[\mathrm{d}]<8$:
0.40, 0.59, 0.76, 0.84, 0.94 at the five masses) come from the same table; see
[](multiplicity-statistics.md).

## $M_1 < 0.8\,\Msun$: Duchêne & Kraus

Below the solar-type bin, {cite:t}`DucheneKraus2013` (Table 1) give, for
$M_1\lesssim0.1\,\Msun$ and $0.1$–$0.5\,\Msun$: multiplicity $\mathrm{MF}=0.22$ and
$0.26$, $p(q)\propto q^{\gamma}$ with $\gamma=4.2$ and $0.4$, and separations
log-normal about $a_0=4.5$ and $5.3$ au with width $\sigma_{\log P}=0.5$ and $1.3$.
Their multiplicities include brown-dwarf companions. progenax keeps only the part of
the $q$ law above the stellar floor, with $p(q)=(\gamma+1)q^\gamma$ on $[0,1]$:

```{math}
:label: dk-stellar
f_{\mathrm{DK}}(M_1)=\mathrm{MF}\left[1-q_{\mathrm{lo}}(M_1)^{\gamma+1}\right],
```

before the period window below. At $M_1=0.089\,\Msun$ this keeps 0.097 of the
published 0.22 (a $q^{4.2}$ law puts most companions near equal mass, but
$q_{\mathrm{lo}}=0.89$ removes almost all of the range); at $0.22\,\Msun$ it keeps
0.198 of 0.26.

Periods follow from Kepler's third law at the system's own mass,

```{math}
:label: dk-period
\log_{10}P\,[\mathrm{d}] = \tfrac32\log_{10}a\,[\mathrm{au}]
 - \tfrac12\log_{10}\!\left[M_1(1+q)\,/\,\Msun\right] + \log_{10}\frac{2\pi\,(\mathrm{au}^3/G\Msun)^{1/2}}{1\,\mathrm{d}},
```

so $\log P\mid q$ is Gaussian with the published width. Both laws are restricted to
$0.2<\log P\,[\mathrm{d}]<8$ so that one definition of "companion" holds at all masses.

## Joining the two

The two Duchêne & Kraus bins are placed at the logarithmic centres of their stellar
ranges, $\sqrt{0.08\times0.1}=0.089$ and $\sqrt{0.1\times0.5}=0.224\,\Msun$, with
parameters linear in $\log M_1$ between them. From $0.224$ to $0.8\,\Msun$ the joint
density is the mixture

```{math}
:label: bridge
p(\log P, q\mid M_1) = (1-w)\,p_{\mathrm{DK}} + w\,p_{\mathrm{MDS}},
\qquad w = \frac{\log M_1-\log 0.224}{\log 0.8-\log 0.224},
```

so every marginal is continuous in $M_1$. No measurement constrains
$0.5$–$0.8\,\Msun$; this bridge is the stated assumption there (approved 2026-12-10).

## The period-integrated law $p(q\mid M_1)$

`BinaryIMF` has no period variable, so its default `StellarCompanionMassRatio` uses
the marginal

```{math}
:label: gq-form
p(q\mid M_1) = \frac{1}{f(M_1)}\int p(\log P, q\mid M_1)\,\mathrm{d}\log P,
\qquad q\in[q_{\mathrm{lo}}(M_1),1],
```

evaluated exactly. In the Duchêne & Kraus part the Gaussian in $\log P$ integrates in
closed form over the window, $\Phi\big((8-\mu(q))/\sigma\big)-\Phi\big((0.2-\mu(q))/\sigma\big)$;
in the Moe & Di Stefano part the integrand is smooth between the Table 13 nodes
$\log P = 1, 3, 5, 7$, so Gauss–Legendre on each of those panels converges to rounding.
It is not a power law: a period mixture of power laws with a twin block is not one. Its
mean, computed the same way, falls with primary mass,
$\langle q\rangle = 0.814,\ 0.532,\ 0.376$ at $M_1 = 0.15,\ 1,\ 28\,\Msun$: very-low-mass
binaries are near-twins, O-star companions favour small $q$.

For period-selective surveys (spectroscopic: short $P$; imaging: wide $P$) the
marginal is the wrong object; draw from the joint law with `MoeCompanions` and apply
the survey's selection to $(P, q)$.

## Sampling

`StellarCompanionJoint.sample(key, M1)` draws, per primary:

1. $\log P$ by the inverse of its exact CDF $F(\log P\mid M_1)$: the Duchêne & Kraus
   part is $\int (\gamma+1)q^\gamma\,[\Phi(\cdot)-\Phi(\cdot)]\,\mathrm{d}q$ by 24-node
   Gauss–Legendre in $q$ (converged to $3\times10^{-15}$ at 16 nodes), the Moe & Di Stefano
   part the panel integral of the piecewise-linear period law times the probability
   $q \ge q_{\mathrm{lo}}$;
2. $q$ by the inverse of its exact conditional CDF on $[q_{\mathrm{lo}},1]$: Gauss–Legendre
   on $[q_{\mathrm{lo}}, q]$ for the Duchêne & Kraus part plus the analytic two-slope and
   twin-block CDF of Moe & Di Stefano;
3. $e$ from the period-dependent law of [](../binaries/eccentricity.md).

Both inverses are jaxstro's certified bracketed solves, run to a few ulp, with the
derivative in $M_1$ from the implicit function theorem. The earlier tabulated inverses
(257 $\log P$ points, 512 $q$ points) were in error by up to $6\times10^{-4}$ dex in
$\log P$ and $10^{-3}$ in $q$, converging only at first order because the twin excess
is a jump in the density at $q = 0.95$.

`StellarCompanionMassRatio.sample_given_primary` keeps the $q$. Checks
(`tests/unit/imf/test_stellar_companions.py`): the CDF at each draw returns its uniform
to $1.3\times10^{-15}$; the companion probability matches an independent quadrature of
{eq}`dk-stellar` with the period window to $10^{-13}$ and a quadrature of the full
$\log P$ density to $10^{-16}$; the $q$ marginal integrates to 1 and its mean equals
`mean_q` to $10^{-11}$; $\mathrm{d}q/\mathrm{d}M_1$ matches a fourth-order finite
difference to $8\times10^{-11}$; at
$0.15\,\Msun$ the sampled $q$ passes a KS test against $q^\gamma$ on
$[q_{\mathrm{lo}},1]$; above $0.8\,\Msun$ the $(P,q)$ draws match the Moe & Di Stefano
joint sampler.

## Likelihood evaluation

The binary-aware likelihood ([](binary-aware-likelihood.md)) evaluates
$p(M/m_1-1\mid m_1)$ at its Gauss–Legendre nodes in candidate primary mass, through
`StellarCompanionMassRatio.pdf_given_primary(q, m1)` (one scalar $m_1$ per call;
`jax.vmap` over masses).

## Implementation in progenax

```python
import jax
import jax.numpy as jnp
from progenax.imf import BinaryIMF, PowerLawIMF, StellarCompanionMassRatio

key = jax.random.PRNGKey(0)
q_dist = StellarCompanionMassRatio()
q = jnp.linspace(0.1, 1.0, 512)
pdf = q_dist.pdf_given_primary(q, 1.0)  # p(q | M1 = 1 Msun)

binary_imf = BinaryIMF(primary_imf=PowerLawIMF.kroupa())  # this law by default
m1_sample, m2_sample, is_binary = binary_imf.sample_systems(key, 1000)
print(binary_imf.binary_fraction_overall(), binary_imf.mean_system_mass())
```

For a Kroupa IMF on $0.08$–$100\,\Msun$, `binary_fraction_overall()` is
$0.2564$ and the mean companion mass per system $0.1340\,\Msun$ (exact integrals over
the IMF; $1.6\times10^6$ sampled systems give $0.2576\pm0.0007$ and
$0.1338\pm0.0007\,\Msun$).

`DifferentiableBinaryModel`, the reduced family used for gradient-based inference,
draws $q^{\gamma(M_1)}$ on $[q_{\mathrm{lo}},1]$ with one slope linear in $\log M_1$,
fitted to {eq}`gq-form`. A single power law cannot carry the break at $q=0.3$, the
twin block or the steep very-low-mass law: its KS distance from {eq}`gq-form` has
median 0.058 and maximum 0.12 (at $0.14\,\Msun$).

## Domain of validity

1. **Stellar companions only.** No brown-dwarf companions; the low-mass multiplicity
   is the stellar part of Duchêne & Kraus's, by {eq}`dk-stellar`.
2. **$0.5$–$0.8\,\Msun$ is a bridge,** not a measurement ({eq}`bridge`).
3. **One companion per primary.** Higher-order multiples, frequent among O stars, are
   not drawn; the multiplicity fraction is used as the binary probability.
4. **Eccentricities below $0.8\,\Msun$** extrapolate the late-type relation of
   {cite:t}`MoeDiStefano2017` (Eq. 17).
5. **Metallicity assumed solar.** {cite:t}`Moe2019` find metallicity-dependent
   close-binary fractions, which are not included.

## Implementation, validation & references

- **In code:** `src/progenax/imf/binary/stellar_companions.py`
  (`StellarCompanionJoint`, `StellarCompanionMassRatio`),
  `src/progenax/imf/binary/moe_di_stefano.py` (`MoeDiStefano2017Full`, `MoePeriod`),
  used by `BinaryIMF` (`src/progenax/imf/binary/imf.py`) and `MoeCompanions`
  (`src/progenax/binaries/companions.py`) — see the [IMF API](../../30-api/imf.md).
- **Validated in:** `tests/unit/imf/test_stellar_companions.py`,
  `tests/unit/imf/test_binary.py`, and
  [binary-aware recovery](../../50-validation/binary-imf.md).
- **Primary sources:** {cite:t}`MoeDiStefano2017` Table 13 and p. 35;
  {cite:t}`DucheneKraus2013` Table 1 and Sec. 3.2; {cite:t}`Sana2012`;
  {cite:t}`Moe2019` — notes in the
  [bibliography](../../99-bibliography/per-paper/moe-distefano-2017.md).
