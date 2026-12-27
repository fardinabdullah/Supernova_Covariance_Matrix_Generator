# Requirements

What the software must do, where each requirement is implemented and which tests prove it. The table works in
both directions: every requirement has at least one test, and every test belongs to a requirement.
`tests/test_requirements.py` checks this on every run, so the list cannot fall behind the code.

The formulas are explained in [METHOD.md](METHOD.md). The larger comparisons with published surveys
(`tools/validate_all.py`) are described in [VERIFICATION.md](VERIFICATION.md).

## Input

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| IN-1 | read the file formats used in the field: text with or without a header, SNANA, JLA, FITS, Excel, HDF5, Parquet, Astropy formats, `.gz` and `.zip` | `readers.py` | readers: test_csv_level_b, test_jla_style_comment_header, test_fitres_and_gzip, test_union_headerless, test_astropy_formats, test_snana_ascii_lightcurve_and_zip, test_snana_fits_head_phot_big_endian, test_zip_skips_snana_release_housekeeping_files, test_quoted_csv_fields; binary_tables: test_same_table_as_csv |
| IN-2 | recognise the column names of published catalogues; a mapping given by the user always wins | `schema.py` | readers: test_alias_mapping_known_catalogues, test_override_wins; real_world: test_pantheon_bias_column_alias |
| IN-3 | find out by itself whether a table holds light curves (A), SALT parameters (B) or distances (C), and accept a mixture of B and C | `schema.py`, `pipeline.py` | readers: test_prefer_level; pipeline: test_mixed_b_and_c; real_world: test_table_with_distances_and_matching_matrix_uses_level_c |
| IN-4 | read covariance matrices in the usual formats, never run code from a file, and not mistake a small table for a matrix | `readers.py` | readers: test_pantheon_cov_roundtrip, test_small_numeric_table_not_a_matrix, test_npz_npy_fits; pipeline: test_npz_opens_without_pickle |
| IN-5 | stop with a message that says what to change when the input is unusable; never guess and never give a wrong matrix | `readers.py`, `pipeline.py`, `cli.py` | pipeline: test_unrecognised_columns_error; readers: test_zip_slip_rejected; robustness: test_wrong_input_gives_a_message_and_exit_code_2, test_supernovae_without_a_name_are_not_one_supernova, test_the_same_file_twice_is_used_once, test_two_files_with_one_name_in_a_zip; app: test_zip_with_several_unrecognised_tables_does_not_crash |
| IN-6 | turn heliocentric redshifts into CMB redshifts when only those are given, and say so | `cosmo.py`, `readers.py` | robustness: test_heliocentric_to_cmb_redshift, test_table_with_only_heliocentric_redshifts, test_light_curves_with_only_heliocentric_redshifts |
| IN-7 | check every setting before the run and name the wrong ones | `config.py` | robustness: test_wrong_settings_are_refused_with_the_reason, test_wrong_settings_made_in_python_are_refused_too, test_numbers_written_without_a_point_are_read_as_numbers; pipeline: test_config_template_matches_defaults, test_yaml_numbers_without_exponent_sign; direct: test_method_name_is_checked |
| IN-8 | never use a mark for a missing value (−1, −9, −999, 99 …) as a number, and say which cells were read as blank | `schema.py`, `readers.py`, `covariance.py` | missing_values: test_marks_are_read_as_blank_cells, test_every_column_has_a_range_or_a_reason, test_a_table_with_marks_gives_the_same_matrix_as_blank_cells, test_marks_in_a_table_with_x0, test_marks_in_the_header_of_snana_files, test_sky_positions, test_a_mark_is_no_stretch_even_without_quality_cuts, test_corrections_that_mixed_tables_go_without_are_reported |

## Light curves

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| LC-1 | fit the SALT model to raw light curves and give m_B, x1, c with their covariance | `lightcurve.py` | pipeline: test_lightcurve_fit_recovers_truth |
| LC-2 | use the right magnitude system and zero point for every filter | `lightcurve.py`, `readers.py` | readers: test_magnitudes_converted_to_flux; lightcurve_settings: test_zpsys_priority |
| LC-3 | give the same result with one process or several | `lightcurve.py` | lightcurve_settings: test_worker_count, test_parallel_equals_serial_and_snana_scale |
| LC-4 | accept the filter curves of a new telescope | `filters.py` | filters: test_units_and_layouts_give_the_same_curve, test_one_table_and_zip_hold_several_filters, test_files_that_are_no_filter_curve_are_refused, test_same_name_with_another_curve_is_not_replaced_silently, test_own_filters_recover_the_true_supernovae_and_built_in_ones_do_not, test_band_map_links_a_differently_named_curve |
| LC-5 | offer a second method that gives the distance directly, without α and β | `direct.py` | direct: test_model_flux_agrees_with_sncosmo, test_fit_finds_the_true_distance_and_its_error, test_matrix_from_direct_distances, test_direct_distances_are_not_mixed_with_a_table |
| LC-6 | use only real measurements of a light curve, on the right brightness scale, and say what is left out, assumed or missing | `readers.py`, `pipeline.py`, `cli.py`, `webapp.py` | missing_values: test_measurements_without_a_detection_are_left_out, test_a_measurement_given_twice_counts_once, test_the_scale_of_the_fluxes, test_a_measurement_without_a_zero_point_is_left_out, test_instrumental_magnitudes_are_refused, test_a_dust_value_of_zero_is_a_value, test_the_information_table_is_matched_by_name, test_names_of_the_date_column, test_an_unknown_column_is_named_in_the_message, test_dates_written_as_text_are_refused_with_the_reason, test_the_reason_is_given_when_no_light_curve_can_be_fitted, test_inspect_shows_what_is_missing; app: test_the_first_page_says_what_is_missing_in_the_light_curves |

## Quality cuts

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| QU-1 | apply the standard quality cuts, and list every removed supernova with the reason | `quality.py` | quality: test_every_cut_removes_its_supernova_and_says_why, test_cuts_can_be_switched_off_but_unusable_rows_never_pass; direct: test_cuts_on_dust_and_shape_only_touch_direct_fits |
| QU-2 | never read a blank error as zero | `quality.py`, `covariance.py` | pipeline: test_blank_errors_are_removed_not_zero, test_blank_optional_errors_are_reported |

## Matrix 1 and the distances

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| M1-1 | turn x0 into m_B with all covariances | `standardize.py` | math: test_x0_to_mb_jacobian; real_world: test_mb_covariances_derived_from_x0_when_mb_given |
| M1-2 | build Matrix 1, the covariance of (m_B, x1, c), so that it gives Matrix 2 for any α, β, and offer it for each supernova | `etacov.py`, `systematics.py` | paramfit: test_blocks_reproduce_distance_covariance, test_combine_ab_formula, test_eta_covariance_save_load, test_eta_correlation_matrix, test_each_supernova_has_its_own_matrix |
| M1-3 | fit α and β with Matrix 1, without bias, whatever the starting values | `paramfit.py`, `minimise.py` | paramfit: test_fit_recovers_simulated_parameters, test_alpha_and_beta_recover_the_truth, test_result_does_not_depend_on_the_starting_alpha_beta, test_true_expansion_rate_does_not_matter, test_nearby_supernovae_stay_in_the_matrix_but_not_in_the_fit; minimise: test_derivatives_are_exact, test_same_alpha_and_beta_as_a_general_search, test_far_starting_values_lead_to_the_same_minimum |
| M1-4 | use the fitted α, β, or published ones when asked or when there are too few supernovae, and say which | `pipeline.py` | paramfit: test_final_distances_and_matrix_use_fitted_alpha_beta, test_alpha_beta_from_settings_when_asked_or_too_few_sne, test_fit_can_be_switched_off; filters: test_published_alpha_beta_are_used_as_given |
| M1-5 | calculate the distance with the Tripp relation and the distance scale to better than 0.0001 mag | `standardize.py`, `cosmo.py` | math: test_tripp_relation, test_distance_modulus_matches_astropy, test_dmu_dz_matches_numerical_derivative; real_world: test_dmu_dz_matches_astropy_derivative |

## Matrix 2, statistical part

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| ST-1 | carry the light-curve errors with all covariances into the distance error | `standardize.py`, `covariance.py` | math: test_lc_variance_explicit_formula, test_eta_propagation_equals_blockwise |
| ST-2 | count the velocity error and the redshift error once, also when one contains the other | `covariance.py` | real_world: test_zerr_that_contains_vpec_is_not_double_counted, test_per_sn_vpec_error_used, test_redshift_velocity_term_matches_pantheon_column; lightcurve_settings: test_subsurvey_vpec_and_undefined_values |
| ST-3 | correlate two measurements of the same supernova by the errors they share, never by more than they have | `quality.py`, `covariance.py` | quality: test_the_same_supernova_is_found_by_name_or_by_position, test_official_names_with_and_without_prefix_are_one_name, test_two_supernovae_in_one_galaxy_are_not_the_same_one, test_two_surveys_may_use_the_same_numbers, test_supernovae_that_only_look_the_same_share_no_error; math: test_duplicates_add_offdiagonal; matrix_terms: test_shared_velocity_is_not_larger_than_the_redshift_error, test_shared_error_never_exceeds_the_quoted_error_of_a_distance_table, test_simulated_second_measurement_is_independent |
| ST-4 | fit the intrinsic scatter of each survey on request, consistently with α and β | `scatter.py`, `pipeline.py` | timing_and_scatter: test_sigma_int_fit_recovers_per_sample_scatter, test_sigma_int_fit_not_applied_to_total_errors; matrix_terms: test_scatter_and_alpha_beta_agree_with_each_other |
| ST-5 | use a survey's own error model (COVSCALE, COVADD) on request | `covariance.py` | timing_and_scatter: test_survey_error_model |
| ST-6 | keep every error when SALT parameters are turned into distances for a mixed table | `covariance.py` | matrix_terms: test_parameters_turned_into_distances_keep_all_their_errors |

## Matrix 2, systematic part

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| SY-1 | give every shared error as the product of the shifts it causes, s² Δμ Δμᵀ | `systematics.py` | math: test_calibration_block_structure, test_parameter_shift_beta; real_world: test_eta_derivatives_systematic |
| SY-2 | use a supplied N × N matrix as the total or as a systematic, as asked | `pipeline.py` | pipeline: test_level_c_with_supplied_total |
| SY-3 | add the error of published α, β, and not count the error of fitted α, β twice | `systematics.py`, `pipeline.py` | matrix_terms: test_errors_of_published_alpha_beta_are_a_shared_error, test_errors_of_fitted_alpha_beta_are_not_added_a_second_time, test_why_the_error_of_fitted_alpha_beta_is_already_in_the_matrix |

## Is the matrix right?

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| VA-1 | find a matrix that cannot be a covariance matrix, repair small faults and report the repair | `validation.py`, `standardize.py` | math: test_validation_detects_problems; real_world: test_invalid_per_sn_block_is_repaired, test_text_rounded_matrix_counts_as_symmetric |
| VA-2 | give a Matrix 2 that equals the covariance of the errors that really occur | all of the above | math: test_covariance_is_calibrated_against_truth; monte_carlo: test_measured_covariance_is_matrix_2, test_the_comparison_notices_every_wrong_term, test_the_comparison_notices_missing_duplicates |
| VA-3 | agree with published analyses of real surveys | all of the above | real_world: test_pantheon_plus_end_to_end, test_union3_binned_matrix_reproduces_published_om |
| VA-4 | test the size of the errors with χ²/dof, and never claim to know Ωm when the supernovae cannot tell it | `cosmo.py`, `minimise.py` | minimise: test_consistency_fit_equals_a_general_search, test_a_small_sample_does_not_pretend_to_know_omega_m |

## Merging, output and interfaces

| ID | The software shall … | Code | Tests |
|---|---|---|---|
| ME-1 | join new supernovae to a published sample, with the errors both share, and name those it already has | `merge.py` | pipeline: test_merge_with_base; quality: test_a_merge_names_the_supernovae_that_the_published_sample_already_has; matrix_terms: test_merging_keeps_the_published_alpha_beta |
| OU-1 | write the matrices and tables in standard formats, in the same order | `export.py` | pipeline: test_run_level_b_and_export; robustness: test_names_with_accents_are_exported |
| OU-2 | record everything needed to repeat a run: settings, SHA-256 of every input, versions, times | `pipeline.py`, `timing.py` | robustness: test_provenance_identifies_every_input; timing_and_scatter: test_run_records_timings_and_provenance, test_format_and_timer |
| OU-3 | show any 10 × 10 part of a matrix with its real values | `viewer.py` | viewer: test_window_values_and_labels, test_off_diagonal_block_and_clamping, test_correlation_window, test_window_follows_redshift_order, test_cli_view |
| OU-4 | never mix the results of two runs in one folder, check the folder before the calculation starts, and never write over an input or a settings file | `report.py`, `cli.py` | robustness: test_results_of_two_runs_never_mix, test_the_results_folder_is_checked_before_the_calculation, test_the_settings_template_never_replaces_a_file |
| UI-1 | offer every step on the command line, with exit codes | `cli.py` | pipeline: test_cli_build_and_validate; robustness: test_app_is_started_with_the_same_python |
| UI-2 | offer the same analysis as a web application that follows the steps | `webapp.py`, `app.py` | app: test_app_builds_from_salt_table, test_downloads_offer_a_ready_zip_with_file_sizes, test_app_fits_light_curves_in_parallel, test_results_page_with_a_supernova_observed_twice, test_every_setting_of_a_loaded_config_is_used, test_steps_follow_the_analysis_from_every_starting_point, test_app_offers_salt_and_direct_and_compares_them, test_hubble_diagram_shows_every_supernova_of_many_surveys, test_two_uploads_with_one_name_and_published_errors; filters: test_app_offers_both_ways_and_reads_filter_curves |
| UI-3 | keep the data on the user's computer: the app accepts connections only from it, unless asked, and reports nothing about its use | `cli.py` | robustness: test_app_is_private |
| UI-4 | offer the same analysis as a Python function that works in notebooks and in plain scripts, on every system | `pipeline.py`, `lightcurve.py` | pipeline: test_run_level_b_and_export, test_one_file_may_be_given_without_a_list; lightcurve_settings: test_a_plain_script_can_fit_light_curves, test_the_start_file_is_hidden_only_for_a_moment |
| UI-5 | delete the application's copies of uploads and results when they are no longer needed, also after a crash | `workfolder.py`, `webapp.py` | app: test_uploads_and_results_are_deleted_with_the_session; workfolder: test_a_folder_is_deleted_with_its_session, test_what_a_killed_program_left_is_deleted_at_the_next_start |

## The project itself

| ID | The project shall … | Code | Tests |
|---|---|---|---|
| PR-1 | contain demo files that can be made again from their script | `make_demo_data.py` | demo_files: test_parameter_and_distance_files_can_be_made_again, test_light_curve_files_can_be_made_again |
| PR-2 | keep this list complete | `test_requirements.py` | requirements: test_every_requirement_has_code_and_tests, test_every_test_belongs_to_a_requirement |
