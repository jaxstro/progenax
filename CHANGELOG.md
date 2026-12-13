# Changelog

All notable changes to progenax are documented here. This project adheres to
[Semantic Versioning](https://semver.org/).

## 0.1.0 (unreleased)

Unreleased research software. Public-release qualification remains open. The
earlier release-candidate work addressed findings from the 2026-06-11 adversarial audit
(`docs/reviews/2026-06-11-prerelease-adversarial-audit.md`), moving progenax from Beta
toward Release Candidate. Finding IDs (R*, J*, S*, A*, T*, D*, M*) refer to that report.

### December 2026 submission-readiness fixes

- **Shared Poisson solve independent of the length unit; $r(\Psi)$ regular at the centre.** The ODE now runs in $u=r/r_s$: diffrax chooses its first step by comparing $|f|/|y|$, an inverse length, with absolute thresholds, so a cluster built in cm took 70 steps against 55 in pc and its potential differed by up to $8\times10^{-9}$ near the edge (an EFF build in CGS failed its unit round trip). Now the two agree to $10^{-13}$ in $\Psi$. The inverse $r(\Psi)$ is solved in $x=r^2$, where $d\Psi/dx\to-\tfrac{2\pi}{3}\rho_c$ is finite: in $r$ the slope vanishes at the centre and $\Psi$ within an ulp of $\Psi_0$ (a vectorised $\Psi_0/\Psi_0$ can round to $1-\epsilon/2$) returned NaN.
- **Tuned substructure proxies removed; the B10 demo uses the exact statistics.** The repo-only `calibrated_proxies` (`q_approx`, a nearest-neighbour estimate of the CW04 $Q$ scaled by a tuned 1.287, and `lambda_msr_approx`, `radial_concentration_approx`, `sigma_m_approx` with a sigmoid mass cut of tuned width) are deleted with their tests, script and figures. `progenax.diagnostics.mst` computes $Q$ and $\Lambda_{\rm MSR}$ exactly with exact derivatives: B10 measures JAX = SciPy to $3.3\times10^{-16}$ and AD = Richardson-extrapolated central differences to ten digits, with the MST edge sets checked fixed over the stencil.
- **No substitute values outside a domain.** `compute_q_parameter` raised nothing and returned $Q=0.79$ for fewer than 3 stars or a zero cluster radius; it now raises. `compute_period` returned 0 and `period_to_semimajor_axis` 0 for non-positive arguments, and `KeplerElements.to_state` set the mean motion to 0 at $a=0$; these return NaN or inf outside the physical domain. $dT/da=0$ at $a=0$ is now exact rather than guarded (single-star slots are masked to $a=1$ upstream).
- **`ICResult.virial_ratio()`**: the measured $Q=T/|W|$ of a built catalogue, each primordial binary entering as one body at its centre of mass, velocities about the cluster's centre of mass. A truncated EFF build at the default $\gamma=3$, $r_t=10a$ sits at $Q=0.4513$ by construction (no ergodic DF carries the edge density).
- **Rotation is Lynden-Bell's (1960) velocity reversal, an equilibrium** (breaking). `apply_solid_body_rotation` and `apply_differential_rotation` are removed: they added $\Omega\times r$ or a peaked curve to an equilibrium, raising its kinetic energy, so the rotating cluster sampled no stationary DF. `apply_lynden_bell_rotation` reverses $v_\phi$ of each star with $L_z<0$ with probability $\lambda\in[0,1]$, sampling $f=f_2[1+\lambda\,\mathrm{Sgn}(L_z)]$, which has the density of $f_2$ (Lynden-Bell 1960, Eq. 4); speeds, $Q$, $v_r$ and $\beta(r)$ are unchanged. `build_cluster(rotation=lam)`, `RotationSpec(lam, axis)` and `RotationParams(lam, axis)` replace the $\omega$/$v_{\rm peak}$ arguments. Profile gradients pass through the reflection ($r_h$: AD/FD $1.3\times10^{-9}$); $\lambda$ acts through labels, its exact derivative is `lynden_bell_rotation_surrogate`, and `jax.grad` through the build in $\lambda$ raises. Oracle: the $\lambda=1$ Plummer mean $L_z=\frac{2048}{49\cdot99\sqrt2}\sqrt{GMa}$ (Lynden-Bell p. 207, re-derived by quadrature to $9\times10^{-11}$) is matched to 0.13% at $N=2\times10^5$. Registry bundle `lyndenbell1960` (PDF held) replaces the local `progenaxrotation`. The B8 demo now measures $\lambda\sin i$; the bound $\lambda\le1$ gives $i>30^\circ$ from the velocities. Follow-up, not implemented: self-consistent flattened rotating models.
- **Multimass LIMEPY follows Gieles & Zocchi (2015) Eqs. 26 and 28 for any central densities.** `solve_multicomponent_limepy` normalizes the given central densities to $\alpha_j = \rho_{0j}/\sum_k\rho_{0k}$ (Eq. 28), so $\xi$ stays in King radii, and the new `central_mean_mass` evaluates Eq. 26, $\bar m = \sum_j m_j\alpha_j/\sum_j\alpha_j$. Before, relative densities summing to $S \ne 1$ shifted $\bar m$ by the factor $S$ and changed the radius unit. Every internal caller already passed normalized fractions, so models built through the IMF are unchanged. Found by the equation registry.
- **Moe & Di Stefano (2017) mass-ratio law from the paper's analytic fits** (Eqs. 5-7, 9-11, 13-15; linear in $M_1$ between 1.2, 3.5 and 6.0 Msun as the paper prescribes) in place of linear interpolation of Table 13 in $\log P$ and $\log M_1$, which was off the fits between nodes by up to 0.3 in $\gamma_{\rm largeq}$ and a factor 1.7 in $F_{\rm twin}$. `DifferentiableBinaryModel.moe2017` refitted to the updated law: $\gamma = -0.1872 - 0.8691\log_{10} M_1$ (was $-0.2103 - 0.8020\log_{10} M_1$).
- **`energy_sorted_segregation` now implements the Baumgardt, De Marchi & Kroupa (2008) recipe as published**: a random entry of each star's cumulative-mass slice of an energy-sorted pool longer than $N\langle m\rangle/m_{\rm low}$ (new `baumgardt_pool_size`; shorter pools raise `ValueError`). Removes the deterministic bin-centre rounding with running-maximum and clamp, which patched coincident stars caused by a too-short $4N$ pool. The key now drives the within-slice draws. Found by the equation registry.
- **`ChabrierIMF` default characteristic mass is Chabrier (2003) Table 1's 0.079 Msun** (was 0.08, which made the lognormal 1.3% high at 1 Msun). The tail amplitude stays set by continuity at 1 Msun: 4.410e-2 in log space, 0.46% below the printed 4.43e-2, which is not continuous with the printed lognormal. Found by the equation registry.
- **`MoeEccentricity` uses the Roche ceiling of Moe & Di Stefano (2017) Eq. 3
  as its only upper limit.** The 0.99 numerical cap (field `e_max`, removed) cut
  every binary with P >~ 2000 d. The gradient-audit case now differentiates
  through the period, i.e. through both e_max(P) and eta(log P).
- **Radial binary fraction from equilibrium models (`BinaryPopulationCluster`).**
  Replaces `RadialBinaryFraction` (an unsourced power law clipped to [0, 1]) and
  `CombinedBinaryFraction` (its clipped product with a mass law), both removed.
  `from_mass_segregation` (Engine A) enters each binary as one body of mass
  m1 + m2 in a multimass LIMEPY model, so binaries concentrate by the model's own
  mass segregation with no extra parameter; `from_density_profiles` (Engine B)
  gives singles and binaries their own profiles and Eddington DFs in one potential
  (primordial concentration). Single/binary number and mass budgets per
  primary-mass bin are exact (totals match the population's mean system mass and
  binary fraction to 2e-16); primary masses are drawn by the exact in-bin inverse
  (F(x(u)) = u to 2e-16) and binaries take (q, P, e) from the companion law's joint
  draw, keeping the Moe & Di Stefano P-q correlation. Checked at 20,000 systems:
  binary fraction and five radial shells agree with f_b(r) within 2 sigma.
  Companion models gain `sample_given_binary`, `companion_probability` and
  `mean_mass_ratio`; `BinaryFractionModel.probability` takes masses only.
- **Reverse-mode gradients through anisotropic speed draws use about 6x less memory.**
  `lowered_exponential` and the angular integral T(beta) now carry custom JVPs
  (dE/dW = E + W^(a-1)/Gamma(a) in closed form; dE/da and dT/dbeta by forward mode,
  evaluated as primals), the speed-quadrature pieces are rematerialized, and the
  population estimators rematerialize each realization. Reverse mode had kept every
  unrolled series term and Dawson intermediate: about 0.7 MB per star, so a
  100,000-star reverse replay ran out of memory on 64 GB. Now 80,000 stars take
  7.8 GB; gradients agree with the previous ones to 1e-15 relative and run about
  twice as fast. dE/dW and dE/da agree with 40-digit references to 3e-15 and 1.3e-13.
- **Multimass (Engine A) requalified on the current solve.** The nine-case
  mean-speed derivative matrix passes all 216 comparisons; the largest
  central-difference discrepancy is 0.0002% (previously 0.285% at the old 1e-6 fit).
  Equilibrium and anisotropy figures, conditional-component and shell-stratified
  anisotropy checks re-measured (20/20 and 12/12 resolved shells pass the 0.04 gate).
- **High-mass IMF slope alpha_3 exactly as published, inside the fitted data.**
  Every alpha_3 relation (Marks+2012 Fundamental Plane with the 2014 erratum
  threshold, Marks+2012 Table 3, Jerabkova+2018 Eq. 6 and its mass and density
  forms) clipped its output to [0.5, 2.3], offered a tanh blend of the threshold
  (`smooth`, `smooth_alpha3`, `smooth_width`), and `env_to_imf_params` clipped [Fe/H]
  to [-2.5, +0.5] and log M_ecl to [3, 8] (`clamp_domain`). All of these are
  removed. Each relation now keeps its published hard threshold and raises, eagerly
  and under jit, outside the globular-cluster data it was fitted to:
  -2.28 <= [Fe/H] <= +0.2 (NGC 6341; Jerabkova+2018 Sect. 3.2),
  rho_cl <= 2.58e8 Msun pc^-3 (NGC 7078), Table 3 M_cl <= 2.31e7 Msun and
  M_ecl <= 5.78e6 Msun (NGC 5139). Below the switch the IMF is canonical, so there
  is no lower limit. Inside, alpha_3 lies in [0.82, 2.3] and its branch gradients
  are the published coefficients exactly (AD vs FD 8e-12).
- **Table 3 switch-point units fixed.** Marks+2012 Table 3 prints lambda_lim for the
  M_cl, M_ecl and rho_cl relations as the linear value in units of 1e6 (Figs. 2-3:
  switches at M_cl = 6.8e5 Msun and rho_cl = 9.5e4 Msun pc^-3); the code compared
  log10 of the mass or density with that linear number, moving the switches to
  4.8e6 Msun, 1.9e6 Msun and 1.2e6 Msun pc^-3. It now compares with
  log10(lambda_lim), where the M_cl and rho_cl fits meet 2.3 (2.297, 2.300). The
  M_ecl fit is 2.028 at its printed limit, a jump of 0.27 that the paper itself
  carries and that progenax keeps.
- **Low-mass IMF slopes only inside their stated domain.** `lowmass_slopes_metallicity`
  (Marks+2012 Eq. 12, alpha_{1,2} = alpha_{1,2,c} + 0.5 [Fe/H]) clipped [Fe/H] to
  [-2.5, +0.5] and floored the slopes at alpha_1 >= 0, alpha_2 >= 0.5, so a fit outside
  the range got a flat, zero-gradient value. It now raises outside -2 <= [Fe/H] <= +1,
  the range over which Marks+2012 tabulate and apply it (Table 4), eagerly and under
  jit; inside, it is linear with exact gradients and no floor. The `clamp_FeH`
  argument is removed, and `env_to_imf_params(include_lowmass_variation=True)` passes
  the environment's own [Fe/H], not the clipped one. All six Table 4 rows are
  validation anchors.

- **Exact speed draws for the lowered DFs; speed tables retired.** King, Michie,
  LIMEPY (isotropic and anisotropic) and the multimass Engine A sampler drew speeds
  from cached CDF tables (256 x 384 and 192 x 96 x 384 nodes, linear interpolation,
  a 1e-3 floor on the r/r_a box, W floors and a W > 1e-6 threshold). Each speed is
  now the exact inverse of the speed CDF at the star's potential: isotropic, a
  mixture of incomplete beta functions summed to a rigorous remainder bound (1 - F
  summed above (v/v_esc)^2 = 1/2, so the escape tail keeps its relative accuracy);
  anisotropic, a tanh-sinh integral over [0, x] or the escape end [x, 1]. A certified
  Newton-bisection solve stops at |F - u| <= 16 eps u, with implicit derivatives.
  CDFs agree with 30-digit integrals to 2e-14; near the tidal edge the draws follow
  the exact Beta(3/2, g+1) limit for g in [0, 3.5]. `speed_method`, `SpeedCDFTable`,
  `AnisoSpeedCDFTable` and `profiles/limepy_tables.py` are removed, with the
  `+1e-30` direction floor. The anisotropic draw starts its solve from a 51-node
  pre-solve (to 1e-6 in F) and skips the exact end values F(0) = 0, F(1) = 1, so the
  slowest star needs about 8 full-CDF evaluations instead of 17. Warm cost at
  N = 1e5 (2026-12-10, machine load ~35): King 0.94 s, Michie 1.4 s, isotropic
  LIMEPY 2.1 s, anisotropic LIMEPY 7.4 s (10.9 s before the pre-solve).
- **Lowered exponential without `gammainc`.** E_gamma(a, W) is a fixed-length
  positive series (W < a + 6) or Legendre continued fraction (W >= a + 6), fused by
  XLA: 4.2e-15 against 30 digits for a in [0, 6], W in [1e-12, 100], 16 ns against
  about 0.8 us per value (the series/fraction switch at W = a + 6 is the cheapest
  term budget, 46 + 14 terms), and analytic in a at a = 0 (the custom JVP is gone).
- **Anisotropic LIMEPY density to rounding.** The speed integral in the anisotropic
  Poisson source (single-mass and multimass) carries E_gamma(g, W(1-t^2)) ~ (1-t)^g at
  the escape speed, an endpoint singularity on which the fixed 128-node Gauss-Legendre
  rule converged only algebraically: 4e-6 relative at g = 0.1 and 3.5e-7 at g = 0.5,
  above the 1e-10 Poisson tolerance. A tanh-sinh rule (level 5, 203 nodes) reaches
  <= 4e-15 against a 30-digit integral for g in [0, 3.4], W in [1e-4, 14],
  r/r_a in [0.3, 20]; 1 - t is carried exactly, and the W >= 1e-12 floor is gone.
- **Binary-orbit draws without clamps.** `ThermalEccentricity.ppf` is e_max sqrt(u)
  (u was clamped at 1e-12). `LogNormalPeriod` uses ndtr/ndtri, accurate in both tails
  (the erfinv(2u - 1) form cancelled for small u, and u was clamped to
  [1e-12, 1 - 1e-12]); CDF round trip 1e-12 from u = 1e-300 to 1 - 2^-53.
  `relative_energy` drops its 1e-30 separation floor, and the Kepler inversion a dead
  1e-30 floor on 1 + e. Tests now check parameter derivatives, not d/du at u = 0,
  which is infinite for both distributions.

- **Plummer and uniform radius draws without clamps.** The Plummer inverse CDF clamped
  u to [1e-12, 1 - 1e-12] (draws below 1e-12 sat at r = 1e-4 a; the halo was capped at
  1.2e6 a) and cancelled as u -> 1; it is now evaluated as a u^(1/3)/sqrt(1 - u^(2/3))
  below u = 1/8 and a/sqrt(expm1(-(2/3) ln u)) above, within 3e-16 of a 50-digit
  evaluation for u in [0, 1 - 2^-53]. The uniform sphere drops its u >= 1e-10 clamp
  (r = R cbrt(u)).

- **Anisotropic angle draw exact.** The conditional cos(theta) | u of the Michie,
  anisotropic LIMEPY and anisotropic multimass DFs, weight exp(-beta(1-c^2)), has the
  closed-form CDF [1 + c exp(-beta(1-c^2)) R(beta c^2)/R(beta)]/2 with R(y) =
  F(sqrt y)/sqrt y (F Dawson's function); the draw inverts it with the certified root
  instead of a 128-point cos(theta) table (`_N_C` removed). Against quadrature: 3e-16
  to 7e-14 for beta = 0-700; AD vs finite differences 1e-10.

- **Plummer Osipkov-Merritt speed draw exact.** The conditional speed CDF of the OM
  Plummer DF (Merritt 1985, Eq. 45) is closed form, two regularized incomplete beta
  functions in q^2; the draw now inverts it with the certified root (implicit
  derivative in psi and r_a) instead of a 256-point table. CDF error of the drawn
  speeds below 1e-13 for r_a/a = 0.75-10 at r/a = 0-1000 (was gated at 1e-4).

- **Multimass central-fraction fit to the Poisson tolerance.** `find_alpha_for_masses`
  and `MultiComponentCluster.from_imf` now stop at 1e-10 in component mass fraction
  (was 1e-6) with a 200-iteration cap (was 30); `from_imf` still refuses a fit that
  misses its tolerance. The fixed point halves the residual per iteration: Kroupa
  0.08-100 Msun, 5-20 bins, W0 = 5 and 8 took 29-31 iterations (was 16-17), 1.5-3.9 s
  warm on CPU isotropic and 24 s anisotropic (r_a = 10 r_c, 10 bins), about 1.3-2x the
  old cost (measured 2026-12-10).

- **Engine B and the EFF DF on a continuous potential and certified Eddington DFs.**
  The shared potential was cumulative trapezoids on a 6000-node sqrt-stretched grid, and
  each DF a 1000-node table of sqrt(E) f(E) inverted by linear interpolation.
  `SharedPoissonSolution` (`profiles/shared_poisson.py`) now solves the enclosed masses,
  outer-shell integrals and second radial moments as one ODE (Tsit5, rtol 1e-10, dense
  output, steps on every component edge), with a Gauss-Legendre core series inside the
  smallest scale; the potential, its x = r^2 derivatives, each mass profile and the
  inverse r(Psi) are continuous functions. `EddingtonDF` (`kinematics/eddington_df.py`)
  inverts each component at the exact radii r(Psi): closed-form boundary term plus a
  piecewise Chebyshev series in v = sqrt((E - E_a)/(E_b - E_a)) on panels split at every
  edge energy and graded toward each, with nested tanh-sinh quadrature; its quadrature
  and representation errors are certified below `DF_RTOL` = 1e-9 or the build refuses.
  Speed moments are exact, and each speed draw is the exact inverse of the star's speed
  distribution (certified root solve, about 36 us per star). The realizability margin is
  min (F + quadrature error) / max F >= 0, with no clip. Measured (2026-12-10): truncated
  Plummer DF within 4.2e-10 of the closed form at every energy (was 1.9e-6 on
  0.1-0.8 Psi0); theory Q_j = 0.5 to 3e-11 (was 7e-6); DF-density fidelity 5.8e-10 (was
  1.06e-3); EFF virial ratio and Jeans dispersion against their edge-offset predictions
  to 2e-9 and 1e-10; drawn speeds return their uniform inputs through the DF's own CDF
  to 1.3e-11. The halo + EFF-core realizability boundary is at core scale 0.6475 pc (the
  table's 1e-2 error at the central energy had put it at 0.65-0.68 pc). Removed:
  `eddington_invert`, `speed_moments(Psi, E_grid, F)`, `_interp_uniform`, the grid
  fields (`r_poisson`, `Psi_poisson`, `rho_j_poisson`, `E_grid`, `F_j_grid`, EFF
  `r_grid`/`Psi_grid`/`E_grid`/`F_grid`) and the `n_r` / `n_e` / `n_grid` arguments.
  Fixed on the way: the per-component Clausius integrand was missing a factor r (Q_j
  read 0.77 and 0.51), and under jit the raw potential at r_t could round to 1e-16, which
  left Psi = 0 unbracketed and the DF NaN (now the boundary value is taken exactly).
  Needs the jaxstro release that exports `tanh_sinh_nodes`.
- **Jeans and projected dispersions without grids.** `jeans_dispersion` integrates the
  anisotropic Jeans equation for P = rho sigma_r^2 inward from the edge (r_t, or infinity
  for Plummer through r = a t/(1 - t)) with Tsit5 at rtol 1e-10 and an absolute tolerance
  30 decades below the central scale, and reads sigma_r at any radius from the dense
  solution. `project_dispersion` integrates the three projection kernels and the surface
  density jointly in u = sqrt(r^2 - R^2) by adaptive Gauss-Kronrod (jaxstro, epsrel
  1e-10); non-convergence raises. Removed: the master s-grid, `n_s` / `n_u`, the PCHIP
  back-interpolation, the cumulative trapezoid and the grid-extent clamps. Measured:
  Plummer isotropic and OM sigma_r within 2.5e-10 of the closed forms over r = 0-100 a;
  King W0 = 3-12 within 3e-10 of the DF
  moment; OM EFF within 2e-8 (the global error scales with rtol); sigma_los and both
  proper-motion channels within 4e-11 of independent quadratures. New optional
  `rtol` and `adjoint` (pass `diffrax.ForwardMode()` for jacfwd).
- **Maschberger inverse accurate to rounding, no clip.** The closed-form inverse formed
  [1 + (m/mu)^(1-alpha)]^(1-beta) - 1 by subtraction and P_target from the low end, losing
  up to 1e-12 relative in m near m_max; a clip to [m_min, m_max] hid it. The primitive
  is now expm1((1-beta) log1p(.)) and P_target is formed from the nearer end: 1e-14
  against a 50-digit inverse; the clip is removed.
- **Sobol probe nets from jaxstro.** `cluster/_qmc.py` no longer carries its own
  Joe-Kuo table and LMS scramble; it calls `jaxstro.quad.sobol_integer_points` and
  `scramble_integers`. Points are bit-identical to before (checked at 1, 7, 64, 100 and
  1000 points); needs the jaxstro release that exports them.
- **No tiny-constant guards on positive quantities.** `+1e-30`, `max(., 1e-30)`,
  `max(., 1e-12)` and `max(m, 1e-10)` on IMF densities, normalisations and CDFs
  (Chabrier, smooth IMFs, `BaseIMF`, `TruncatedIMF`, power-law inverse), on the
  segregation total mass, the Engine B component CDF and the binary-fraction law are
  removed: each quantity is positive by construction, so values are unchanged, and an
  invalid input now fails instead of being masked. The power-law inverse's guard did
  real work (Kroupa's zero-width sub-0.08 segment at u = 0 gave 0/1e-30); the segment
  search now skips zero-width segments. `PowerLawIMF` and `ChabrierIMF` validate
  0 < m_min. `per_group_virial_ratio` returns NaN for an empty group (was 0).
- **Multimass IMF binning exact.** `MultiComponentModel.from_imf` binned the IMF with a
  64-node trapezoid per bin: component masses m_j off by up to 4e-4 and budgets M_j by
  2e-4 (Kroupa, 4 bins on 0.1-20 Msun). Bins now use Gauss-Legendre in ln m split at
  the IMF's slope breaks (`ln_mass_expectation`), 1e-15 against adaptive quadrature.
- **LIMEPY angular integral in closed form.** T(beta) = 2 F(sqrt beta)/sqrt beta
  (Dawson), with its Maclaurin series below beta = 1; replaces a 64-node rule that was
  already exact to 2e-16 (values unchanged at rounding, 40x faster).
- **EFF mass and potential from one error-controlled solve.** `EFFProfile` tabulated
  its mass CDF on 1000 nodes (a trapezoid, linearly interpolated by the potential: 1e-3
  error in the core, a floor at 1e-3 a and 1e-30 guards). It now solves the enclosed
  mass and the outer-shell integral as one ODE (Tsit5, rtol 1e-10, dense output,
  differentiable in forward and reverse mode) and exposes `cdf`, `radial_pdf` and
  `potential(r, M, G)`; radii are drawn by the certified inverse of the exact CDF, as
  for King. Against the closed forms at gamma = 2, 3, 4, 5: CDF and potential 3e-10,
  d CDF / d gamma 2e-10; the dense integrals take their exact integrand as slope, so
  -dPhi/dr = G M(<r)/r^2 to 4e-16. `n_grid` and the private `_r_grid`, `_cdf_grid` are
  removed. `compute_profile_potential(..., "eff")` uses `EFFProfile.potential`.
- **Michie DF second moments in closed form.** `df_moment_dispersion(df, r, M, G)` (the
  native Michie sigma_r, sigma_t and beta at any radius) took the moments by a 256 x 128
  double trapezoid in speed and angle, with floors on W (1e-30) and on the normalisation
  (1e-300) and a clip of the DF. The angle integrals are now closed form (Dawson's
  function; the tangential moment from its series, closed form or asymptotic series by
  argument, each exact to 6e-15) and the speed integral uses the Michie density's own two
  Gauss-Legendre panels (new `michie_velocity_moments`): 4e-14 against a 30-digit nested
  quadrature for s sqrt(W) <= 25. `n_w` and `n_alpha` are removed. Beyond r_t, beta is
  its W -> 0 limit, 0 (was 1). A true equilibrium satisfies its own Jeans equation: with
  the DF's own beta(r), `jeans_dispersion` reproduces sigma_r and sigma_t to 4e-10 from
  0.05 r_c to 0.99 r_t (W0 = 3, 6, 9); the old check had a 2% gate.
- **Jeans solve runs to the centre.** The solve stopped at t(min r), computed separately
  from the query t; a 1-ulp mismatch left the innermost query outside the dense solution
  (sigma_r = 0 at r = 0.05 for Michie W0 = 9, r_a = 20 when queried with r = 1). With
  beta(0) = 0 (isotropic, OM, or a `beta_fn` that vanishes at the centre) the solve now
  runs to r = 0; otherwise it stops at the smallest query t from the evaluated array.
- **Michie W0 derivative.** The Dawson ratio F(x)/x in the Michie density had a
  derivative (1 - F/x)/x - 2F that cancelled as x -> 0 (100% wrong at x = 1e-8); it now
  uses its Maclaurin series below x = 1 (value 2e-16, derivative 2e-13 against 40-digit
  arithmetic). The tidal-radius Poisson solve stores every step for the reverse pass
  (`RecursiveCheckpointAdjoint(checkpoints=max_steps)`): with the event, diffrax's
  recomputed steps did not reproduce the forward pass, so d psi/d W0 was off by 1.7e-8
  at rtol 1e-10 and 1.3e-6 at 1e-12 (Michie; King was unaffected). Reverse mode now
  equals forward mode to 6e-16, and d sigma_r/d W0 matches a central difference to
  1.4e-8 (was 4.5e-7).
- **Eddington inversion without numerical differentiation (Engine B and the EFF DF).**
  `eddington_invert(r, rho, rho_x, rho_xx, Psi, Psi_x, Psi_xx, r_a=None, n_e=1000)` takes
  closed-form derivatives in x = r^2 and evaluates d^2rho/dPsi^2 = (h_x p - h p_x)/p^3
  pointwise (h = drho/dx, p = dPsi/dx; regular at the centre, where p = -2 pi G rho_0/3);
  the Poisson terms M/r^3 and K/r^5 are accumulated without cancellation. Tables now store
  `F = sqrt(E) f(E)` on the full range [0, Psi_0] (`F_j_grid`, `EFFVelocityDF.F_grid`;
  renamed from `f_j_grid` / `f_grid`), finite at both ends for truncated models. Against
  the exact truncated-Plummer DF: interior error 3e-7, central error 2e-4 (was 1e-2 for the
  EFF table at r_t = 10a and ~1 at r_t = 100a, where f went negative and was clipped);
  second order in the radial grid. Speeds are drawn in the angle w = sqrt(2 Psi) sin(phi)
  with an exact piecewise-linear inverse CDF; `speed_moments` gives the closed-form moments
  of exactly that distribution. Removed: the speed-grid sampler (`n_w`,
  `uniform_energy_grid`), the clip of negative f, and the 1e-12 / 1e-300 floors. A table
  negative by more than its own grid-doubling error raises (margin < 0) instead of being
  clipped. `ftable_sigma_r_isotropic(E_grid, F_grid, Psi_r)` uses the same moments. The
  isotropic EFF (gamma = 5) Jeans/DF dispersion gap of 3.6e-4 is the hard-truncation edge
  density, which no ergodic DF carries; against that prediction the gap is 5e-6.
- **Lowered-isothermal profiles from the Poisson ODE's continuous solution.** King, LIMEPY,
  Michie and the multimass LIMEPY (Engine A) models saved W(xi) on a fixed output grid and
  interpolated it linearly, so the density between nodes was off by 0.8-2.9% (King W0 =
  3-9), 0.9% (LIMEPY W0 = 5) and 2.6% (Michie W0 = 5, r_a = 5 r_c); the mass CDF was a
  1000-point trapezoid and the tidal radius a grid crossing. Now `solve_to_tidal_radius`
  integrates from the regular centre with Tsit5 (rtol 1e-10, absolute 1e-14 W0) until
  W = 0, locating the root on the solver's dense solution (diffrax event plus Newton), with
  d xi_t/d theta from the implicit-function theorem. The returned `TidalPoissonSolution`
  gives W, W' and the enclosed mass mu(<xi) = -xi^2 W'/9 (Gauss) at any radius;
  `MultiComponentSolution` adds the per-component mass, second-radial-moment, kinetic and
  potential-energy states (`component_mass`, `component_kinetic`, `nu_j`, `kappa_j`,
  `tau_j`, `omega_j`). Radii are drawn by jaxstro's certified inverse of mu(<xi)/mu. Against
  an independent DOP853 solve at rtol 1e-13: King W0 = 1e-4 to 16, xi_t 8e-11, density
  2.5e-11, mu 4e-10; multimass xi_t 8e-11, component masses 2e-10, potential 1.4e-11 W0,
  component virial ratios Q_j = 1/2 to 1.3e-10. Radial derivatives equal central
  differences to 2e-8. A potential that never
  reaches zero raises, eagerly and under JIT. The solver step that crosses the root
  is re-integrated from its start to exactly xi_t (2-4 extra steps): the density sources
  vanish at W = 0, and a step across that kink left component masses off by up to 1.7e-9
  (17x the tolerance) and made forward and reverse derivatives disagree by 8.5e-8; now
  3e-11 to 1.3e-10 and 2e-13 (isotropic) / 1e-11 (anisotropic). `DirectAdjoint` is no
  longer recommended (its reverse pass differs by up to 2e-7 on anisotropic models).
  `MultiComponentSolution.mean_square_speed_components` gives the local <u^2>_j from the
  ODE sources at the solved potential. Removed: `xi_max`, `n_ode_points`, `n_grid`,
  the saved-grid constructor fields (`xi_grid`, `psi_raw_grid`, `dpsi_grid`), the cubic
  Hermite interpolant, the grid tidal-root finder, and `AnisoDensityTable`.
- **RQMC replacement probes form a Sobol net within each catalogue.** The P probes of the
  label-replacement gradient term are the first P points of a 6-D Sobol net, digitally
  shifted by six catalogue uniforms (catalogue dimension 7N+6P+1 -> 7N+7; P must be a power
  of two). Each probe stays exactly uniform, so the term is unbiased. For the Fig 4b model
  (N = 64, P = 16) the probe variance of the d<2T>/da label term falls 32x, and the
  fractional standard error of the full gradient at 256 catalogues falls from 1.2e-3 to
  2.9e-4 (paper repo `scripts/decompose_label_term.py`, `diagnose_label_term_rqmc.py`).
- **IMF default mass range 0.08-100 Msun** (hydrogen-burning limit to the top of the Tout
  ZAMS fits) for `IMFParams`, `PowerLawIMF` (incl. `kroupa`, `salpeter`, `custom`), Maschberger,
  tapered and Schechter IMFs; published ranges remain available by argument.
  `log_prob_masses` now returns -inf outside [m_min, m_max] (it extended the first and last
  segments before).
- **ZAMS relations (Tout et al. 1996).** All 75 coefficients and nu re-checked against the
  held PDF. A metallicity outside 1e-4 <= Z <= 0.03 now raises instead of being clipped
  (the paper forbids metallicity extrapolation). The denominator floor is removed: every
  coefficient is positive over the fitted Z range, so both denominators are positive for
  M > 0. `inverse_zams_luminosity` is a certified bracketed root in ln M on [m_lo, m_hi]
  (default 0.08-100 Msun) with the exact implicit derivative, replacing 20 clamped Newton
  steps; NaN outside the bracket.
- **`estimate_expectation_rqmc` subtracts control variates only on request
  (`control_variates=False` by default; Anna, 2026-12-10).** Measured under RQMC: the
  controls explain R^2 = 0.01-0.15 of the residual scatter of W, 2T, Q and mass-weighted
  r^2, so the standard error ratio is 0.95-1.04 at 64 replicates and up to ~1.2 at 16.
- **Breaking: the single-slope `MoeDiStefano2017` mass-ratio law is removed.** Its hand-set
  slopes and twin fractions are replaced by `StellarCompanionMassRatio`, the period-integrated
  q | M1 of `StellarCompanionJoint`, now the `BinaryIMF` default. `BinaryIMF.mean_system_mass`
  and `binary_fraction_overall` are exact integrals over the primary IMF (previously a
  uniform-in-log average of f with E[q] = 0.5, and a 10^4-sample Monte Carlo); for a Kroupa
  IMF they give f = 0.2564 and E[m2] = 0.1340 Msun, against 0.2576 +- 0.0007 and
  0.1338 +- 0.0007 from 1.6e6 sampled systems.
- **`DifferentiableBinaryModel` draws stellar companions only and is refitted.** q is drawn on
  [max(q_min, 0.08/M1), 1] and the companion probability is the multiplicity times the
  fraction of companions above 0.08 Msun (0 at M1 = 0.08). `moe2017()` is fitted to
  `StellarCompanionJoint` by `scripts/fit_differentiable_binary.py`: |f_b - f| <= 0.048,
  q-law KS median 0.058 (max 0.123 at 0.14 Msun).
- **Stellar companions only, from 0.08 Msun to O stars (`StellarCompanionJoint`, used by
  `MoeCompanions` and `MassDependentBinaryFraction`).** Companions have m2 >= 0.08 Msun, so
  q_min(M1) = max(0.1, 0.08/M1). Below 0.8 Msun the statistics are Duchene & Kraus (2013,
  Table 1): multiplicity, q^gamma and a log-normal in separation, with only the part of the q
  law above 0.08 Msun kept (the companion probability is 0 at M1 = 0.08 Msun). The two
  Duchene & Kraus bins sit at the log centres of their stellar ranges and the joint
  (log P, q) density is a mixture with Moe & Di Stefano, weight linear in log M1 from the
  M-dwarf node to 0.8 Msun. Checked: companion probability equals an independent quadrature
  to 1e-6; q law passes KS at M1 = 0.15 Msun; above 0.8 Msun the joint law matches
  `MoeJointOrbit` (KS).
- **Binary statistics at the massive end follow Moe & Di Stefano (2017) without
  extrapolation.** Table 13 statistics sit at the masses where the authors evaluate their fits
  (M1 = 1, 3.5, 7, 12, 28 Msun; the O-type node was 20) and are linear in log M1 between them;
  above 28 Msun the O-star values hold (one O-type population with no measured mass trend;
  Sana et al. 2012 agree above 15 Msun). `MassDependentBinaryFraction` now takes 1 - F_{n=0}
  from Table 13 (0.40, 0.59, 0.76, 0.84, 0.94) above 0.8 Msun instead of hand-set steps.
  `DifferentiableBinaryModel` evaluates f_b and gamma at min(m1, 28 Msun)
  (`m1_max_measured`), so its fitted gamma no longer reaches -1.3 at 100 Msun.
- **`estimate_expectation` draws independent realizations by default.** Antithetic pairing
  is now opt-in (`antithetic=True`): it stays unbiased but can double the variance of an
  observable that is not monotone in the paired uniforms. The lower-variance estimator is
  `rqmc_expectation_and_gradient`.
- **Calibrated proxies leave the public API.** `q_approx` (mean nearest-neighbour distance times
  a constant fitted on uniform spheres at N = 500) and the sigmoid-mass-cut segregation
  observables (`radial_concentration_approx`, `lambda_msr_approx`, `sigma_m_approx`) do not
  converge to the statistics they imitate; they move to the repo-only
  `src/experimental/calibrated_proxies/` with their tests. The public replacements are the
  exact `q_parameter`, `lambda_msr` and the new `radial_concentration` (hard selection by mass
  cut or by count, centroid of the massive stars; equal to a NumPy oracle to 1e-13, position
  gradient equal to central differences to 1e-7). Derivatives with respect to component
  weights and masses come from the label-replacement term of the expectation estimator.
- **Exact MST statistics with exact derivatives.** `progenax.diagnostics.q_parameter`
  (Cartwright & Whitworth 2004) and `lambda_msr` (Allison et al. 2009, Eq. 1) build the
  exact Euclidean MST in JAX (Prim, O(N^2) time, O(N) memory) and differentiate the tree
  length over its fixed edge set. Edge sets identical to SciPy; Q equal to the SciPy
  oracle to 1e-12; gradients equal to central differences to 1e-7. Value and gradient of
  Q at N = 10^4 take 2.8 s on CPU. CW04 Table 1 radial clusters (3D0, 3D1, 3D2) come out
  0.005-0.013 below the published means, inside the published scatter. 2D (projected) by
  default for Q; 3D available with the N^{2/3} V^{1/3} normalization (no published
  reference values). The massive set of Lambda_MSR is chosen by rank, with no derivative.
- **Population expectations and gradients.** `progenax.cluster.rqmc_expectation_and_gradient`
  returns the expectation of a catalogue observable and its parameter gradient, each with a
  standard error: pathwise derivatives of the continuous draws, single-star label replacement
  for the component weights, randomized QMC across catalogues (one catalogue is one scrambled
  Sobol point; errors from independent scramblings), and control variates with exact means
  (`exact_control_means`: mean stellar mass, mean squared radius). A catalogue is now a
  deterministic function of its uniforms; probe stars use the same map (identical to the
  previous probe sampler to 7e-16).
- **Kepler's equation.** `KeplerElements._solve_kepler_equation` solves to convergence
  with the certified bracketed solver and differentiates by the implicit function
  theorem, `dE = (dM + sin E de)/(1 - e cos E)`, replacing 50 unrolled Newton steps
  (exact derivatives; reverse-mode memory independent of the iteration count). The
  `max_iter` argument is removed. Residual at rounding level for `e` up to 0.999.

- **Binary model: hard labels, exact f_b gradient (breaking, pre-release).**
  `DifferentiableBinaryModel` drops the temperature-relaxed Bernoulli. `sample_systems`
  returns hard labels; `expectation_surrogate(observable, m1, u_binary, u_q)` gives the
  unbiased derivative in the binary-fraction parameters by single-label replacement
  (exact for any observable, zero variance for additive ones). Default `q_min` is 0.1,
  the Moe & Di Stefano (2017) measured limit (Sec. 2 p. 4, Table 1 p. 3, p. 22).

- **Differentiable tidal radius (breaking, pre-release).** `build_cluster(...,
  tidal_radius=r_t)` now draws radii from the Plummer profile truncated at `r_t`,
  `r_i = F^{-1}(u_i F(r_t))`, so every star is drawn inside `r_t` and `d/dr_t` is the
  exact pathwise derivative (previously a post-hoc cut whose `r_t` gradient was a
  silent zero). New `tidal_mass="fixed"` (default: N supplied masses kept) or
  `"parent"` (masses describe the parent; per-star weight `F(r_t)`). `ICResult` gains
  `unbound_mass_fraction`. `revirialize` is removed: `Q` now applies to the truncated
  cluster directly. The grad audit gains the FD-consistent case
  `build_cluster[Plummer+tidal]`.
- `apply_tidal_truncation` now raises when differentiated through the membership step
  (`r_t` or positions) instead of returning zero; `grad_width>0` stays an
  optimization-only surrogate.
- All IMF inverse CDFs use Jaxstro's certified bracketed solver with an exact implicit
  derivative; the `u` clip in Chabrier is gone. Tapered and Schechter CDFs use
  composite Gauss-Legendre in `ln m` (exact to `1e-14`), replacing a 4000-node
  trapezoid table that biased `dm/dalpha` by 0.15%.
- **Virial ratio of hard-truncated Eddington models is now predicted, not tolerated.**
  An ergodic DF represents rho(Psi) - rho(r_t), so drawn speeds carry the dispersion
  sigma_DF^2 = (P - rho_t Psi)/(rho - rho_t) and the unscaled ratio is
  Q = (1/2) int rho sigma_DF^2 dV / int rho sigma_J^2 dV. Predicted: EFF gamma = 3, r_t = 10a,
  0.4513; gamma = 4, 0.4897; gamma = 5, 0.4984; gamma = 5, r_t = 100a, 0.49999. EFF tests
  gate the drawn-speed Q to 3e-5 of this and the sampled Q (N = 40,000) to 4 standard
  errors; `validate_eff.py` Fig 3 shows the prediction. King (rho(r_t) = 0) gets a
  continuum test of Q = 1/2 to 1e-5 and a 4-standard-error sampled gate. Engine B headline
  remeasured with the new inversion: theory Q_j - 1/2 = 2e-6 / 7e-6 (gate 3e-3 -> 3e-5);
  halo predicted 0.4946, sampled 0.4935 +- 0.0013 over 18 seeds. The untruncated
  E^{7/2} row of `validate_multicomponent_eddington.py` is removed: a finite table misses
  the potentials below Psi(r_t) (1.1e-4 at r_t = 100a); the exact truncated closed form
  (1.9e-6) is the oracle.
- **ODE tolerance tightened to rtol 1e-10, atol 1e-12** for King, LIMEPY, Michie and the
  multimass/Engine A Poisson solves (the multimass `rtol`/`atol` keyword defaults change
  accordingly). AD through the adaptive Tsit5 steps makes derivatives less accurate
  than values: against DOP853 at W0 = 3 the velocity scale error is 1.5e-10
  (was 1.2e-8) and its W0 derivative 4.2e-7 (was 1.4e-6); the shallow (W0 = 1e-4)
  d ln mu / d ln W0 error is 1.9e-7 (was 2.7e-5). Cost: about 2.3 times the ODE time
  (value plus gradient 3.5 -> 8 ms per model). Gates retightened to the measured errors.
  The tidal-root test now uses 512 saved points: the Hermite root converges with the
  saved spacing (2.3e-8 at 128 points, 5.5e-12 at 512), which the old comment
  misattributed to the ODE tolerance. Repaired `test_limepy_reference_parity` and
  `validate_limepy_reference.py`, broken by the earlier `.potential` port (Engine A has no
  such method; they now use the monotone cubic the sampler uses). Gradient audit JSON
  regenerated (100 cases, 0 hazards; no ratio moved by more than 2e-3).
- **King requalified with criteria set by the reference's precision and by sampling
  error, not fixed bands.** All 11 King (1966) Table II tidal radii (W0 = 2.5-15) round
  to the printed 4 figures (max 0.90 of a half-unit; was "c within 0.03 dex", about 7%
  in r_t). Sampled <v^2> per radial bin is compared with the prediction averaged over
  the bin's own stars (the bin-centre value biased the inner bin by ~1%) and gated at
  4 standard errors, as are isotropy (was 10%) and Q (was +-0.05). Density shape vs the
  direct velocity integral gated at 1e-9 (measured 1.2e-10; was 5e-3).
- **Michie-King density to rounding, and Michie requalified against an independent
  moment oracle.** `michie_density(W, s)` now closes the angle integral in Dawson's
  function, T(b) = 2F(sqrt b)/sqrt b, and integrates the speed by 32-point
  Gauss-Legendre in two panels split at u = 1/s (linear, then in ln u). Against a
  40-digit quadrature: <= 4e-16 for s sqrt(W) <= 30, 1e-10 at 100 (the 256-point
  trapezoid in u_t was 2e-5 to 2e-3 off, limited by its sqrt endpoint); gradient 2e-9.
  The `n_u` argument and `_michie_radial_integral` are removed. Michie now agrees with
  the independent LIMEPY g=1 solver to 1e-14 in r_t (new unit test). Sampled <v_r^2>,
  <v_t^2> and beta are compared per bin with the per-star DF moments from a new
  quadrature oracle (`tests/validation/michie_oracle.py`) at 4 standard errors
  (measured max 2.1; was |d beta| < 0.05 against a 400x400 grid sum); Q at 4 standard
  errors (0.4978 +- 0.0065). The DF beta peaks at 0.51 near 3.6 r_a and returns to zero
  at r_t (W0 = 7, r_a = 8 r_c).

### November 2026 numerical and release review

- Correct the regular central curvature and finite-radius initialization of King,
  Michie, LIMEPY, and coupled LIMEPY Poisson solves. Saloni identified the King
  center-boundary concern. The normalized equation and factor of 9 are unchanged;
  the regular curvature is -3. Public signatures and return shapes are preserved.
- Evaluate shallow King densities with a positive convergent series and remove the
  absolute central-density cutoff that disabled gravity in shallow models.
- Preserve analytical-IC parameter tracing, sanitize unused single-star orbital
  elements, repair three-dimensional approximate-Q coordinates and matrix inverse
  luminosity input, and support traced IMF truncation bounds.
- Restore power-law mass-ratio exponent derivatives at the logarithmic limit and
  calculate independent power-law mean system masses with the exact mass-ratio mean.
- Repair shallow Michie density cancellation and normalization. Resolved density
  and DF-scale checks do not qualify shallow velocity sampling.
- Enforce BaseIMF finite-support probabilities, preserve Chabrier parameter tracing
  and its logarithmic limit, and evaluate the tapered power law with `expm1`.
- Repair thermal-eccentricity support, Sana exponent derivatives, and inactive
  circular-branch AD. Preserve retrograde equatorial orbit replay and unit-invariant
  inverse degeneracy checks; remove floors that distorted valid near-parabolic
  states. State gradients at exactly unit eccentricity remain outside the elliptic
  domain. Fixed-grid angular sampling is a numerical approximation.
- Store analytical-IC numeric metadata as scalar JAX leaves for tracing. Consumers
  requiring Python scalars for serialization must convert outside transformed code.
- Continue functional King/EFF potentials with the spherical vacuum field outside
  their density boundaries. Preserve King's tidal-zero and EFF's infinity-zero
  conventions; anchor the functional King's last interpolation interval at its
  actual zero-potential boundary. Profile/CDF/DF arithmetic is unchanged by this
  exterior repair, and interior grid accuracy remains a separate limitation.
- Reject changed source/test inputs as fresh coverage and reject timeout, unknown,
  boolean, missing, or empty validation results as a passing release gate.
- Restrict source distributions to core source and bounded test support; exclude
  private research, experimental code, and large local artifacts. No release upload
  is implied by an artifact build.
- Bound current documentation's differentiation, equilibrium, and release claims.
  Population-expectation gradients, full domain coverage, dependency installation,
  and publication benchmarks remain release gates.

### Breaking changes

- **Explicit `G` now required on every velocity-sampling surface** (A2): the
  `G=None → DEFAULT_UNITS.G` convenience default was removed, per the MANDATORY
  explicit-units policy. Affected surfaces: `PlummerVelocityDF`, `KingVelocityDF`,
  `EFFVelocityDF`, `MichieVelocityDF`, and `LIMEPYVelocityDF` `.sample_velocities`;
  `MultiComponentCluster.sample_cluster`; and `sample_velocities_pipeline`. Callers
  must now pass an explicit `G` (e.g. `STELLAR.G`) — omitting it raises `TypeError`.
  Forward values are bit-identical to the previous explicit-`G` behavior; only the
  silent fallback is gone.

### Science fixes

- **Moe & Di Stefano F_twin normalization** (R3): the twin excess was mixed against the
  whole q ∈ [0.1, 1] population instead of the paper's q > 0.3 convention (realized
  F_twin 0.367 vs Table-13 0.300 at solar logP=1). `MoeDiStefano2017Full` rebuilt as a
  jointly-normalized PL + ft/(1−ft)·I_B twin block; pinned at four Table-13 nodes (`0adc74e`).
- **King/Michie/EFF core resolution at high concentration** (R4): the linear 1000-pt
  position-CDF grid under-resolved the core (measured +18% at W0=9, +270% at W0=12, 0.3 r_c).
  Replaced with a sqrt-stretched `r = r_t·u²` grid + non-uniform trapezoid; EFF's
  `compute_profile_potential` made consistent (`d35164e`, `f57e34d`).
- **`sample_fixed_n` silent mass shortfall** (R5): asking 500 M☉ for n=1000 silently
  returned 349 M☉. Now raises on an unreachable target; first tests for all four
  mass-target sampling modes (`9085e88`).
- **`compute_stellar_radii` mass–radius relation** (R6): exponents were inverted vs MS
  homology (10 M☉ → 6.3 R☉). Adopted Demircan & Kahraman (1991) (`20c62ec`).
- **PowerLawIMF α=1 NaN gradient** (R10): ported the `exp_safe` double-where so gradients
  are finite at exactly α=1 (`b98ff0f`).
- **EFF γ=3 sub-virial offset** pinned (S2); honest equilibrium caveats for rotation
  overlays, tidal truncation, mass segregation, the binary energy budget, and subgroup
  virial (S3/S4/S6/S10/S16) (`240ac81`, `7946fdf`).

### JAX / API hardening

- King `r_t` boundary-pinning is now flagged (traced) or refused (eager) instead of
  silently wrong (J4) (`43d5481`).
- `virial_scale` refuses T=0 input and is deduped with `rescale_velocities_to_virial` (J5)
  (`6d3d7b6`).
- `q_approx` uses Python-`if` dispatch on static N (no double-branch compile) (J6) (`cb1b94b`).
- Inconsistent `KingProfile` r_t now warns; the dead `KingVelocityDF.r_t` field removed
  (S1/A3) (`3a86878`). Zero-rotation-axis now raises (S15) (`7946fdf`).
- Single source of truth for the `VelocityDF` protocol (A1) (`83948ba`).

### Documentation

- Exported the 15 documented IMF/binary symbols from `progenax.__init__`; removed the
  phantom `IGIMF`/`EnvironmentIMF` class claims (the environment-dependent IMF is the
  functional `BirthEnvironment` + `env_to_imf_params` API) (R7) (`a09e5a8`).
- README rewritten against the current API, with an executable-examples smoke test that
  runs every code block; installation.md fixed (R7/D3/D4/H2) (`b825b2a`).
- Removed the fabricated `pip install progenax-legacy` claim (D5/H4) (`7ac2547`).
- Reconciled the three conflicting test-count claims (T5/L3/D6) (`e0943be`).

### Packaging & CI

- **CI un-broken** (R1/D2): the lock was decoupled from the private `jaxstroviz` sibling
  (CI had been red since 2026-06-10); the unit tier is sharded and the JAX compilation
  cache is bounded in CI to fix OOM kills (`7fe4cec`, `2bb8f44`, `bc98083`).
- Nightly + release-tag lane running the slow-marked headline validations, with
  `PROGENAX_STRICT_REFS=1` turning a missing reference cache into a failure (R8/T4)
  (`02689fb`, `095e3b2`).
- **LICENSE** added (Apache-2.0, © 2026 Anna Rosen) + author/classifiers/URL in the wheel
  metadata (D1) (`a688e53`).
- `[diagnostics]` extra + lazy numpy/scipy imports with actionable errors — `import
  progenax.diagnostics` no longer crashes in a clean install (R9) (`b140bac`).
- wheel-smoke (clean-venv import) + nightly Python version matrix (3.10/3.13) (M6/T3)
  (`bc98083`).

### Known limitations / deferred (require a separate decision or arc)

- **Not yet pip-installable for outsiders** (R2): the runtime depends on the unpublished
  sibling `jaxstro`. Resolution (publish `jaxstro` to PyPI, vendor its `units`+`jaxconfig`,
  or a git-URL dependency) is a strategy decision tracked separately.
- A two-sided quantile stretch for `sample_fixed_n` (R5 follow-up) is deferred.

  (Units-policy A2 — DF `G=None` defaults vs protocol-wide explicit G — is now resolved;
  see "Breaking changes" above.)
