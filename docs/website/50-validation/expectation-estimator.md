---
title: Population expectations and their gradients (qualification)
description: "Pre-registered qualification of rqmc_expectation_and_gradient: unbiasedness of the value and gradient of five catalogue observables in four Engine A and Engine B domains against independent references, power to detect a 1% bias, and the accuracy of the finite-difference reference."
---

# Population expectations and their gradients (qualification)

`progenax.cluster.rqmc_expectation_and_gradient` estimates $\mathbb{E}_\theta[O]$ and
$\nabla_\theta\mathbb{E}_\theta[O]$ for a scalar observable $O$ of one catalogue, with
standard errors. It combines pathwise derivatives of the continuous draws, a
measure-valued (single-star replacement) derivative of the discrete component labels,
and randomized QMC across catalogues, with standard errors from independent
scramblings. Control variates are available and off by default; this qualification
ran with them off.

The criteria below were fixed before the runs. The script is
`scripts/qualify_expectation_estimator.py` (revision 2) with the addendum
`scripts/qualify_expectation_addendum.py`; the receipts are in
`validation/data/expectation_qualification/`.

## Domains and observables

```{list-table}
:header-rows: 1

* - Domain
  - Model
  - Parameters $\theta$
* - Engine A, isotropic and anisotropic
  - Two-component LIMEPY, $W_0=5$, $g=1$, masses $1$ and $2$; anisotropic $\hat r_a=5$
  - mass fraction $0.6$, $r_c=1$
* - Engine B, isotropic and anisotropic
  - Plummer plus EFF ($\gamma=5$, $r_t=9$) in one potential, masses $0.5$ and $1$; anisotropic $r_a=3$ on the Plummer component
  - mass fraction $0.4$, $r_h=2$, $a=1$
```

Observables, each catalogue of $N=64$ stars: $\langle r^2\rangle$, $2T$, $W$, the
mass-weighted $\langle r^2\rangle$, and $\mathcal{Q}=2T/|W|$. In total 66 cells (value
and each gradient component, per observable and domain).

## References

- $\langle r^2\rangle$ and the mass-weighted $\langle r^2\rangle$: exact moments of the
  model.
- $W$: shell theorem on the model's mass profiles.
- $2T$, Engine A: virial theorem per component (the lowered-isothermal densities
  vanish at $r_t$).
- $2T$, Engine B: both components have $\rho_j(r_t)>0$, and their Eddington and
  Osipkov–Merritt DFs carry only $\tilde\rho_Q=A\rho-A(r_t)\rho(r_t)$,
  $A=1+r^2/r_a^2$. The reference is the Jeans integral of that density,
  $\sigma_r^2=\tilde\rho_Q^{-1}G\int_r^{r_t}\tilde\rho_Q\,C(s)\,s^{-2}\,ds$, with
  $\langle v^2\rangle=\sigma_r^2(3-2\beta)$: $539.0182$ (isotropic) and $535.9462$
  (anisotropic), against $539.25\pm0.58$ and $536.59\pm0.63$ measured. The virial
  value, which assumes $\rho(r_t)=0$, is not the right reference here.
- $\mathcal{Q}$: no closed form; its gradient is compared with central differences of
  the same estimator on the same scramblings, Richardson-extrapolated.

Reference checks: panel doubling changes every reference by at most $3\times10^{-11}$
(Engine A) and $1.2\times10^{-14}$ (Engine B); forward-mode AD of each reference agrees
with a central difference to at most $6\times10^{-8}$.

## Criteria

1. **Unbiasedness.** For each cell, $t=\overline{\Delta}/\mathrm{SE}$ with
   $\Delta$ the estimate minus the reference per scrambling; pass if
   $|t|\le t_{\rm crit}$, Bonferroni over the 66 cells at family-wise
   $\alpha=0.01$ ($t_{\rm crit}=4.03$ at 64 scramblings, $3.87$ at 192). For
   $d\mathcal{Q}/dr_c$ in Engine A the exact value is 0 ($\mathcal{Q}$ is scale-free);
   that cell passes if $|\overline g|\le t_{\rm crit}\mathrm{SE}+\gamma_n|\mathcal{Q}|/r_c$,
   with $\gamma_n$ Higham's summation bound for $n=N(N-1)/2+N$ terms.
2. **Power.** In every power-gated cell, the bias detectable at that $t_{\rm crit}$
   is at most 1% of the reference.
3. **Reference error.** With $R_2$ and $R_3$ the Richardson extrapolations from steps
   $(h/2,h/4)$ and $(h/4,h/8)$, the error of the reference in use,
   $|\overline{R_2-R_3}|/15$, is at most $\mathrm{SE}(g-R_3)$.

## Result (progenax `db785f29`; addendum `d63b2885`)

```{list-table}
:header-rows: 1

* - Domain
  - Scramblings
  - Largest $|t|$ (cells with a non-zero reference)
  - Largest detectable bias
  - Wall time
* - Engine A, isotropic
  - 64
  - $0.77$
  - $0.40\%$
  - 7.0 min
* - Engine A, anisotropic
  - 64
  - $1.00$
  - $0.42\%$
  - 8.6 min
* - Engine B, isotropic
  - 192
  - $1.69$
  - $0.81\%$
  - 55 min
* - Engine B, anisotropic
  - 192
  - $2.58$ (addendum cell)
  - $0.86\%$
  - 36 min
```

- All 66 cells pass unbiasedness. The exact-zero cells: AD mean of order $10^{-16}$
  against the bound $4.7\times10^{-13}$.
- The four Engine B $\mathcal{Q}$ gradient cells ($d\mathcal{Q}/dr_h$,
  $d\mathcal{Q}/da$) pass the reference-error gate: reference error
  $2.7\times10^{-10}$, $5.2\times10^{-10}$, $8.6\times10^{-12}$, $2.3\times10^{-11}$
  against standard errors $4.2\times10^{-10}$, $9.1\times10^{-10}$,
  $8.5\times10^{-11}$, $1.2\times10^{-10}$, with $t=-0.19$, $-1.02$, $2.58$, $-1.81$.
  The derivatives are $10^{-3}$–$10^{-2}$, so these agreements are about $10^{-7}$
  relative.
- In the isotropic cells successive Richardson differences fall by 15.5 and 16.5, the
  $h^4$ law. In the anisotropic cells the ratios are 6.7 and 5.7: the differences are
  already at the statistical noise, so the scaling is not resolved there.

## History

Revision 1 (progenax `15b0465c`) failed its frozen criteria. The Engine B $2T$
reference ignored the edge density; the exact-zero cell was tested against a finite
difference whose roundoff ($1.3\times10^{-13}$) exceeded its standard error; 64
scramblings detected only 1.1–1.6% bias in Engine B; and the truncation gate tested the
$h^2$ term that Richardson extrapolation removes. Revision 2 fixed these before its
run. Its own reference-error gate compared $|R_1-R_2|$, the error of $R_1$, with the
SE; the addendum replaced it with the error of the reference actually used and reran
only those cells.

## Scope

$N=64$ stars per catalogue, Sobol level 6, 32 replacement probes, two engines with two
components each, five observables. Unbiasedness and power are established for these
domains only.
