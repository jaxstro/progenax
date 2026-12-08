---
title: Test Dashboard
description: Generated display of stored progenax test, coverage, registry, duration, and validation artifacts, with a separate scoped release verdict.
---
# Test Dashboard

```{note}
**Recorded measurements.** PASS cells, coverage percentages and hazard counts display saved artifacts. See the [current release verdict](../95-release/index.md#release-readiness-verdict) for the revision, input-freshness checks and completed gate stages.
The dashboard generator does not set a full-suite verdict; the release page records executed test and gate results.

This page is generated. Display-only regeneration from the unchanged stored JSON is:

    uv run --no-sync python scripts/build_test_dashboard.py --render

Updating the census with `--emit` is separate. Neither operation reruns coverage, gradient checks, or validation scripts.
```

Census generated at `2026-12-08T04:48:41.778836+00:00`. Recorded combined statement/branch coverage: 96.6% (floor 90%). Coverage, durations and validation PASS entries come from stored artifacts; regenerating this page does not rerun those checks. Per-module `Line-cov %` cells show statement-only coverage, weighted by statement counts across each directory; they exclude branch coverage. They show **not recorded** when no value is present. A missing value does not imply a pending measurement for a test-only module. The gradient column reports the stored repo-wide differentiability registry (audited / audited+exempt, hazard count). Built registries: differentiability, API-coverage, physics-validation, provenance.

Coverage measurement recorded at `2026-12-08T04:48:41.735615+00:00` for commit `a148127c5bdfa3f5a9901813c19fb98ecd7bbe8c`. A commit stamp does not identify different dirty-tree inputs. See [testing architecture](testing-architecture.md) for current input-freshness requirements. The stored census and recorded measurements can have different dates.

```{list-table} Per-module test + coverage matrix
:header-rows: 1
:align: left

* - Module
  - Unit
  - Integration
  - Validation
  - Line-cov %
  - Recorded grad-audit fill
  - Slowest test
  - Recorded validation
* - `analytical`
  - 8
  - 0
  - 0
  - 93.2
  - 42/125 audited, 0 haz
  - test_analytic_metadata_retains_traced_periods_and_energies (0.7s)
  - PASS
* - `api_coverage`
  - 0
  - 0
  - 5
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `binaries`
  - 143
  - 0
  - 0
  - 94.4
  - 42/125 audited, 0 haz
  - test_cluster_groups_primordial_binaries (10.6s)
  - PASS
* - `builders`
  - 100
  - 0
  - 0
  - 95.2
  - 42/125 audited, 0 haz
  - test_binary_imf_derivatives_preserve_mass_units[units0] (19.8s)
  - —
* - `cluster`
  - 171
  - 0
  - 0
  - 98.7
  - 42/125 audited, 0 haz
  - test_antithetic_pairing_parity_odd_even_and_variance_reduction (125.5s)
  - —
* - `diagnostics`
  - 28
  - 0
  - 0
  - 95.4
  - 42/125 audited, 0 haz
  - test_missing_scipy_diagnostic_modules_give_actionable_error (7.5s)
  - —
* - `dynamics`
  - 28
  - 0
  - 0
  - 97.8
  - 42/125 audited, 0 haz
  - test_single_group_reproduces_global_virial (4.3s)
  - —
* - `grad_audit`
  - 0
  - 0
  - 26
  - not recorded
  - 42/125 audited, 0 haz
  - test_mean_radius_gradient_finite_on_zeros (0.6s)
  - —
* - `imf`
  - 300
  - 0
  - 0
  - 98.2
  - 42/125 audited, 0 haz
  - test_p_q_interrelation (10.6s)
  - —
* - `kinematics`
  - 185
  - 0
  - 0
  - 99.5
  - 42/125 audited, 0 haz
  - test_velocity_sampling_differentiable_in_g (34.0s)
  - —
* - `physics_registry`
  - 0
  - 0
  - 6
  - not recorded
  - 42/125 audited, 0 haz
  - test_every_cited_test_node_id_resolves (19.5s)
  - —
* - `profiles`
  - 296
  - 0
  - 0
  - 99.1
  - 42/125 audited, 0 haz
  - test_grad_ra_hat_vs_fd_quadrature (150.9s)
  - —
* - `provenance_cards`
  - 0
  - 0
  - 6
  - not recorded
  - 42/125 audited, 0 haz
  - test_validation_node_ids_resolve_and_assert (21.6s)
  - —
* - `provenance_registry`
  - 0
  - 0
  - 7
  - not recorded
  - 42/125 audited, 0 haz
  - test_no_new_unprovenanced_literal_in_allowlist_modules (1.7s)
  - —
* - `stellar`
  - 21
  - 0
  - 0
  - 100.0
  - 42/125 audited, 0 haz
  - test_inverse_zams_preserves_matrix_shape_and_inverse_derivatives (2.5s)
  - —
* - `substructure`
  - 40
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_calibration_produces_valid_factors (48.1s)
  - —
* - `test_analytical_physics`
  - 0
  - 0
  - 28
  - not recorded
  - 42/125 audited, 0 haz
  - test_barycentric_and_finite[solar_system_inner_4-5] (1.8s)
  - —
* - `test_api_reference`
  - 14
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_check_detects_staleness_without_writing (2.0s)
  - —
* - `test_azimuthal_variation_physics`
  - 0
  - 0
  - 5
  - not recorded
  - 42/125 audited, 0 haz
  - test_anticorrelates_with_cw04_Q (0.6s)
  - —
* - `test_binary_cluster`
  - 0
  - 19
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_legacy_equivalence_for_compact_targets[target2] (28.9s)
  - —
* - `test_binary_physics`
  - 0
  - 0
  - 19
  - not recorded
  - 42/125 audited, 0 haz
  - test_near_unit_eccentricity_gradient_matches_implicit_kepler_law (1.3s)
  - —
* - `test_builders`
  - 14
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_build_with_plummer (2.4s)
  - —
* - `test_cluster_builders_integration`
  - 0
  - 7
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_grad_through_build_cluster_from_params_bites_each_channel (7.0s)
  - —
* - `test_dashboard_fresh`
  - 0
  - 0
  - 16
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_dashboard_gen`
  - 0
  - 0
  - 12
  - not recorded
  - 42/125 audited, 0 haz
  - test_build_dashboard_preserves_inventory_and_registry_contract (46.5s)
  - —
* - `test_demo_oed_binary`
  - 5
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_vbin_and_sigma_ratio_bites (3.5s)
  - —
* - `test_dispersion_physics`
  - 0
  - 0
  - 24
  - not recorded
  - 42/125 audited, 0 haz
  - test_projection_empirical_los_and_pm (11.2s)
  - —
* - `test_documented_api`
  - 16
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_eff_physics`
  - 0
  - 0
  - 24
  - not recorded
  - 42/125 audited, 0 haz
  - test_gamma3_default_subvirial_offset_is_pinned (7.8s)
  - —
* - `test_end_to_end`
  - 0
  - 9
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_chabrier_to_king_ic (4.7s)
  - —
* - `test_engine_a_ad_modes`
  - 0
  - 0
  - 2
  - not recorded
  - 42/125 audited, 0 haz
  - test_engine_a_forward_reverse_and_finite_difference[0.0] (100.2s)
  - —
* - `test_engine_a_radial_derivatives`
  - 0
  - 0
  - 1
  - not recorded
  - 42/125 audited, 0 haz
  - test_radial_derivatives_with_potential_boundaries (21.1s)
  - —
* - `test_engine_b_physics`
  - 0
  - 0
  - 6
  - not recorded
  - 42/125 audited, 0 haz
  - test_plummer_halo_eff_core_equilibrium (103.9s)
  - —
* - `test_environment_physics`
  - 0
  - 0
  - 15
  - not recorded
  - 42/125 audited, 0 haz
  - test_slopes_steepen_with_metallicity (0.4s)
  - —
* - `test_grad_audit`
  - 0
  - 0
  - 101
  - not recorded
  - 42/125 audited, 0 haz
  - test_gradient_audit[MultiComponentCluster.from_mass_segregation[EngineA]] (61.7s)
  - —
* - `test_imf_physics`
  - 0
  - 0
  - 23
  - not recorded
  - 42/125 audited, 0 haz
  - test_mean_mass_resolution_converged[imf0] (1.9s)
  - —
* - `test_jax_compatibility`
  - 0
  - 6
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_powerlaw_grad (1.8s)
  - —
* - `test_king_physics`
  - 0
  - 0
  - 35
  - not recorded
  - 42/125 audited, 0 haz
  - test_auto_domain_recovers_high_W0_concentration[12.0-2.739] (5.9s)
  - —
* - `test_limepy_reference_adapter`
  - 12
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_limepy_reference_parity`
  - 0
  - 0
  - 6
  - not recorded
  - 42/125 audited, 0 haz
  - test_parity_with_reference_limepy[imf4] (36.6s)
  - —
* - `test_mass_segregation_physics`
  - 0
  - 0
  - 9
  - not recorded
  - 42/125 audited, 0 haz
  - test_estimator_converges_with_random_samples (56.4s)
  - —
* - `test_michie_physics`
  - 0
  - 0
  - 10
  - not recorded
  - 42/125 audited, 0 haz
  - test_grad_wrt_mass_velocity_scale (9.3s)
  - —
* - `test_multimass_equilibrium_physics`
  - 0
  - 0
  - 6
  - not recorded
  - 42/125 audited, 0 haz
  - test_sampled_per_group_virial_converges_to_theory (31.7s)
  - —
* - `test_multimass_figure_helpers`
  - 0
  - 0
  - 2
  - not recorded
  - 42/125 audited, 0 haz
  - test_half_mass_radius_uses_each_interval_width[radii1] (0.7s)
  - —
* - `test_numerics`
  - 79
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_differentiable_in_weight_parameter (1.8s)
  - —
* - `test_phase2_hardening`
  - 9
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_find_alpha_for_masses_diagnostics (96.1s)
  - —
* - `test_plummer_physics`
  - 0
  - 0
  - 19
  - not recorded
  - 42/125 audited, 0 haz
  - test_all_particles_bound (2.5s)
  - —
* - `test_protocols`
  - 14
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_public_api`
  - 2
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_ratchet_characterization`
  - 0
  - 0
  - 9
  - not recorded
  - 42/125 audited, 0 haz
  - test_representative_node_id_resolves_and_asserts (2.1s)
  - —
* - `test_readme_examples`
  - 0
  - 10
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_readme_block_executes[3] (6.4s)
  - —
* - `test_release_gate_status`
  - 0
  - 0
  - 13
  - not recorded
  - 42/125 audited, 0 haz
  - —
  - —
* - `test_rotation_anisotropy_physics`
  - 0
  - 0
  - 8
  - not recorded
  - 42/125 audited, 0 haz
  - test_plummer_beta_matches_exact_om (3.8s)
  - —
* - `test_segregation_approx_physics`
  - 0
  - 0
  - 13
  - not recorded
  - 42/125 audited, 0 haz
  - test_grad_positions_finite (4.2s)
  - —
* - `test_segregation_equilibrium_physics`
  - 0
  - 0
  - 4
  - not recorded
  - 42/125 audited, 0 haz
  - test_primordial_full_segregation_is_per_group_equilibrium (11.6s)
  - —
* - `test_strict_refs`
  - 0
  - 0
  - 1
  - not recorded
  - 42/125 audited, 0 haz
  - test_limepy_reference_cache_present (0.1s)
  - —
* - `test_substructure_q_physics`
  - 0
  - 0
  - 8
  - not recorded
  - 42/125 audited, 0 haz
  - test_q_roughly_n_independent (1.8s)
  - —
* - `test_tidal`
  - 17
  - 0
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_vmap_over_r_t_monotone (0.9s)
  - —
* - `test_tidal_physics`
  - 0
  - 0
  - 9
  - not recorded
  - 42/125 audited, 0 haz
  - test_bound_mass_equals_mass_within_rt (1.2s)
  - —
* - `test_units_through_pipeline`
  - 0
  - 2
  - 0
  - not recorded
  - 42/125 audited, 0 haz
  - test_build_spatial_ic_respects_G_without_virial_rescale (2.4s)
  - —
* - `test_zams_physics`
  - 0
  - 0
  - 34
  - not recorded
  - 42/125 audited, 0 haz
  - test_inverse_differentiable (1.9s)
  - —
```

## Validation scripts

Recorded exit status of the released-core validation scripts (from `validation/data/validation_runs.json`): **24 scripts: 24 passed, 0 failed, 0 incomplete**. Overall recorded status: **PASS**.
These are stored results; rendering this page does not execute the scripts. A missing, timeout, bool, float or otherwise invalid exit record is incomplete.

```{list-table} Validation script runs
:header-rows: 1
:align: left

* - Script
  - Status
* - `validate_analytical.py`
  - PASS
* - `validate_azimuthal_variation.py`
  - PASS
* - `validate_binaries.py`
  - PASS
* - `validate_cluster_builders.py`
  - PASS
* - `validate_cluster_ic.py`
  - PASS
* - `validate_df_tables.py`
  - PASS
* - `validate_eff.py`
  - PASS
* - `validate_environment.py`
  - PASS
* - `validate_equipartition_saturation.py`
  - PASS
* - `validate_imfs.py`
  - PASS
* - `validate_king.py`
  - PASS
* - `validate_limepy_reference.py`
  - PASS
* - `validate_mass_segregation.py`
  - PASS
* - `validate_michie.py`
  - PASS
* - `validate_multicomponent_eddington.py`
  - PASS
* - `validate_multimass_anisotropy.py`
  - PASS
* - `validate_multimass_equilibrium.py`
  - PASS
* - `validate_plummer.py`
  - PASS
* - `validate_rotation_anisotropy.py`
  - PASS
* - `validate_segregation_approx.py`
  - PASS
* - `validate_speed_routing.py`
  - PASS
* - `validate_substructure_q.py`
  - PASS
* - `validate_tidal.py`
  - PASS
* - `validate_zams.py`
  - PASS
```
