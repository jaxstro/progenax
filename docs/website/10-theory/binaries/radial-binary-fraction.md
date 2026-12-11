---
title: The radial binary fraction
description: Why binaries are more centrally concentrated than single stars, and the two equilibrium models progenax builds for it — dynamical mass segregation and primordial concentration.
---

# The radial binary fraction

In most globular clusters the binaries are more centrally concentrated than the
single stars ({cite:t}`Milone2016`), and the same is seen in the young open
cluster M35, where it persists even among stars too young to have segregated
dynamically ({cite:t}`Motherway2024`). A cluster model that draws positions and velocities first and then
flips a coin for binary membership at each star's radius cannot reproduce this
consistently: the binaries' kinematics would not match their density profile.
progenax instead puts single stars and binary systems into **one equilibrium in
one potential**, so the radial binary fraction $f_b(r)$ follows from the model.

:::{admonition} Who this page is for
:class: note
**Audience:** researchers building cluster initial conditions with primordial binaries, or forward-modelling a measured $f_b(R)$.
**Prerequisites:** [multimass LIMEPY models](../velocity-dfs/index.md) and the [stellar-companion law](../imfs/binary.md).
**You'll get:** the physics of the two models, how their masses and budgets are built, and what each one can and cannot represent.
:::

## The physical idea

A binary much tighter than the cluster moves through the cluster potential as a
single point mass $m_1 + m_2$. Its internal orbit does not couple to the
cluster's potential, so for the cluster's dynamics the binary is one heavy
body. A binary fraction that rises toward the centre therefore has two possible
origins:

- **Dynamical mass segregation.** Two-body relaxation drives heavy bodies
  inward. A binary is heavier than a single star of the same primary mass, so it
  sinks.
- **Primordial concentration.** The cluster formed with its binaries already
  more concentrated, before relaxation could act, as M35 suggests
  ({cite:t}`Motherway2024`).

progenax builds one equilibrium model for each.

## Budgets: how many singles and binaries, and how heavy

With $\xi(m_1)$ the primary-mass function, $f(m_1)$ the probability that a
primary has a stellar companion, and $\langle q\rangle(m_1)$ the mean mass
ratio of the companion law, the number and mass of single stars and binary
systems with primaries in a bin $[m_a, m_b]$ are

$$
N_s = \int_{m_a}^{m_b} (1-f)\,\xi\,dm_1, \qquad
M_s = \int_{m_a}^{m_b} (1-f)\,m_1\,\xi\,dm_1,
$$

$$
N_b = \int_{m_a}^{m_b} f\,\xi\,dm_1, \qquad
M_b = \int_{m_a}^{m_b} f\,m_1\,(1+\langle q\rangle)\,\xi\,dm_1 .
$$

They are evaluated by Gauss–Legendre quadrature in $\ln m_1$ on panels split at
every break of the IMF and every kink of the companion law, which is exact to
rounding. Summed over all bins they reproduce the population's mean system mass
and its overall binary fraction $F$ to $2\times10^{-16}$ (Kroupa IMF with the
{cite:t}`MoeDiStefano2017` and {cite:t}`DucheneKraus2013` stellar-companion
law: $F = 0.2564$).

## Model 1: dynamical mass segregation

`BinaryPopulationCluster.from_mass_segregation` bins the primaries into
$n_{\rm comp}$ log-spaced bins. Each bin gives two components of a multimass
lowered-isothermal model ({cite:t}`Gieles2015`): the single stars of that
bin, and the binary systems, whose representative mass $m_j = M_b/N_b$ is the
mean system mass. The component velocity scales follow the multimass law
$s_j \propto m_j^{-\delta}$, so the binaries concentrate relative to singles of
the same primary mass **with no parameter beyond those of the multimass model**
($W_0$, $g$, $\delta$, and the anisotropy radius if used).

The radial binary fraction is the ratio of number densities,

$$
f_b(r) = \frac{\sum_{j\in{\rm bin}} \rho_j(r)/m_j}{\sum_{j} \rho_j(r)/m_j},
$$

and its number-weighted mean over the cluster equals $F$ (to $10^{-11}$ in the
test model).

How strong the segregation is depends on where the mass sits. For an initial
Kroupa IMF up to $100\,M_\odot$ with $\delta = 0.5$ and $W_0 = 6$, $f_b$ falls only
from $0.268$ at the centre to $0.252$ near the tidal radius: most systems are
lighter than the mean mass, where the velocity scale changes slowly with mass,
and the core is dominated by the massive stars. Stronger contrasts arise for
older, remnant-dominated mass functions.

## Model 2: primordial concentration

`BinaryPopulationCluster.from_density_profiles` gives singles and binaries their
own density profiles (Plummer, EFF or King), sharing one self-consistent
potential. Each population's distribution function is its Eddington inversion in
that potential (Osipkov–Merritt anisotropic if requested), so both populations
are exact equilibria. Their mass fractions are $M_s$ and $M_b$ over the whole
primary range. With binaries following a Plummer profile of half-mass radius
$0.6$ and singles $1.0$, $f_b$ falls from $0.61$ at the centre to $0.11$ in the
outskirts, matching the two-profile prediction
$f_b = F n_b/[F n_b + (1-F) n_s]$ to $0.2\%$ (the difference is the tidal
truncation of the profiles).

The concentration ratio here is a free choice, not a consequence of dynamics.
A pair of profiles whose distribution function would be negative somewhere is
rejected with an error that names the population.

## Masses and orbits of the sampled systems

Each system's position and velocity come from its component. Its primary mass is
drawn from the IMF weighted by $f$ (binaries) or $1-f$ (singles) within its bin
(the whole range in Model 2), by the certified inverse of the exact in-bin CDF
($F(x(u)) = u$ to $2\times10^{-16}$). A binary's mass ratio, period and
eccentricity are then drawn from the companion law's **joint** distribution given
that primary, so correlations such as the {cite:t}`MoeDiStefano2017` tendency of
short-period binaries to have larger $q$ are kept. Binaries are resolved into
their two stars about the system's centre of mass.

In Model 1 the dynamics uses each component's mean mass $m_j$; the mean of
$m_1(1+q)$ over the draws equals $m_j$ exactly, so the total mass and virial
balance hold on average, and an individual system's mass differs from $m_j$ by
at most the bin width, which shrinks as $n_{\rm comp}$ grows. Model 2's
dynamics does not depend on the individual masses.

## What the models do not include

- Binaries are point masses for the cluster dynamics. Wide binaries, whose
  separations approach the interstellar spacing, are soft and would be disrupted;
  the models do not remove them.
- Higher-order multiples are not modelled: one companion per primary.
- Model 1 represents relaxed (segregated) clusters; Model 2 represents an
  assumed initial state. Neither evolves the binary population.
