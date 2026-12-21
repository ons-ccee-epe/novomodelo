use std::collections::BTreeSet;

use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::validation::EntityLocator;
use novomodelo_io::validation::diagnostic::{Diagnostic, StructuralDiagnostic};
use novomodelo_io::{ConstraintReason, LoadError, OutputError, ParseDetail, StatisticsError};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::{SddpError, SimulationError};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason, StochasticError,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{
    CommandText, DiagnosticText, ErrorText, HelpText, NumberText, PayloadText, ProgressText,
    SummaryText, WarningValue,
};

use super::registries::{
    core_validation_error_sample, dropped_source_detail_sample, inflow_residual_warning_sample,
    json_syntax_sample, par_order_detail_sample, policy_load_warning_sample, schema_reason_sample,
    validation_reason_sample,
};
use super::{Case, assert_area_golden, named_sample, pt_br_sources};

macro_rules! constant {
    ($name:ident) => {
        Case {
            name: stringify!($name).to_owned(),
            en: En::$name.to_string(),
            pt: PtBr::$name.to_string(),
        }
    };
}

macro_rules! method {
    ($name:ident($($arg:expr),*)) => {
        Case {
            name: stringify!($name).to_owned(),
            en: En.$name($($arg),*),
            pt: PtBr.$name($($arg),*),
        }
    };
}

const COVERED_TRAITS: &[&str] = &[
    "NumberText",
    "ProgressText",
    "SummaryText",
    "ErrorText",
    "DiagnosticText",
    "CommandText",
    "HelpText",
    "PayloadText",
];

fn number_cases() -> Vec<Case> {
    vec![method!(num_sci(1.5e6)), method!(num_fixed(2.5, 1))]
}

fn progress_cases() -> Vec<Case> {
    vec![
        constant!(TRAINING_TEMPLATE),
        constant!(SIMULATION_TEMPLATE),
        constant!(LB_LABEL),
        constant!(UB_LABEL),
        constant!(GAP_LABEL),
        constant!(FWD_LABEL),
        constant!(BWD_LABEL),
        constant!(LP_AVG_LABEL),
        constant!(TRAINING_BAR_STARTING),
        constant!(TRAINING_BAR_DONE),
        constant!(SIMULATION_BAR_DONE),
        constant!(TRAINING_LOG_LABEL),
        constant!(SIMULATION_LOG_LABEL),
        method!(simulation_bar_starting(4, 8)),
        method!(iteration_status(1.5e7, 2.5e7, 9.0, 80, 100)),
        method!(training_bar_finished(105.0, 106.0)),
        method!(lp_avg(1.4)),
        method!(training_log_starting(128)),
        method!(simulation_log_starting(100, 4, 8)),
        method!(training_log_prefix(3, 128)),
        method!(training_log_line(3, 128, "status", "[00:00:01]")),
        method!(simulation_log_line(3, 100, "PL média: 1.4ms", "[00:00:01]")),
    ]
}

fn execution_cases() -> Vec<Case> {
    vec![
        constant!(EXECUTION_HEADER),
        constant!(EXECUTION_SOLVER_LABEL),
        constant!(EXECUTION_BACKEND_LABEL),
        constant!(EXECUTION_HOST_LABEL),
        constant!(EXECUTION_THREADS_LABEL),
        constant!(EXECUTION_LAYOUT_LABEL),
        constant!(EXECUTION_SLURM_LABEL),
        constant!(EXECUTION_BACKEND_LOCAL),
        method!(execution_solver("CLP", Some("1.17.9"))),
        method!(execution_backend("local")),
        method!(execution_mpi(Some(("MPICH 4.2.1", "MPI 4.1")))),
        method!(execution_host("node-a")),
        method!(execution_threads(4)),
        method!(execution_threads_per_rank(Some("Funneled"), 8)),
        method!(execution_layout_single_host(1, "node-a")),
        method!(execution_layout_multi_host(4, 2)),
        method!(execution_host_ranks("node-a", "0-2", 3)),
        method!(execution_slurm("123456", Some("node-[a-b]"), Some(8))),
    ]
}

fn hydro_cases() -> Vec<Case> {
    vec![
        constant!(HYDRO_MODELS_HEADER),
        constant!(HYDRO_PRODUCTION_LABEL),
        constant!(HYDRO_EVAPORATION_LABEL),
        method!(hydro_production(2, 2, 10)),
        method!(hydro_evaporation(3, 1)),
    ]
}

fn setup_cases() -> Vec<Case> {
    vec![
        constant!(SETUP_HEADER),
        constant!(SETUP_LOAD_LABEL),
        constant!(SETUP_STOCHASTIC_FIT_LABEL),
        constant!(SETUP_PRODUCTION_FIT_LABEL),
        constant!(SETUP_EVAPORATION_FIT_LABEL),
        constant!(SETUP_BROADCAST_LABEL),
        method!(setup_load("1.2s")),
        method!(setup_stochastic_fit("500ms")),
        method!(setup_production_fit("2.0s")),
        method!(setup_evaporation_fit("0ms")),
        method!(setup_broadcast("100ms")),
    ]
}

fn provenance_cases() -> Vec<Case> {
    vec![
        constant!(PROVENANCE_HEADER),
        constant!(PROVENANCE_ESTIMATION_PATH_LABEL),
        constant!(PROVENANCE_SEASONAL_STATS_LABEL),
        constant!(PROVENANCE_AR_COEFFICIENTS_LABEL),
        constant!(PROVENANCE_CORRELATION_LABEL),
        constant!(PROVENANCE_OPENING_TREE_LABEL),
        constant!(PROVENANCE_AR_MAX_ORDER_LABEL),
        method!(provenance_estimation_path("full_estimation")),
        method!(provenance_seasonal_stats("estimated")),
        method!(provenance_ar_coefficients(
            "estimated",
            Some("PACF"),
            Some(6)
        )),
        method!(provenance_correlation("estimated")),
        method!(provenance_opening_tree("estimated")),
    ]
}

fn boundary_cases() -> Vec<Case> {
    vec![
        constant!(BOUNDARY_HEADER),
        constant!(BOUNDARY_CUTS_LOADED_LABEL),
        constant!(BOUNDARY_SOURCE_LABEL),
        constant!(BOUNDARY_RECONCILIATION_LABEL),
        constant!(BOUNDARY_DROPPED_LABEL),
        constant!(BOUNDARY_DIMENSION_ONLY),
        method!(boundary_cuts_loaded(10_000, 405, "2031-12-01")),
        method!(boundary_source("/case/boundary")),
        method!(boundary_reconciliation("2184 copied")),
        method!(boundary_dropped("2 source slot(s)")),
        method!(boundary_tally(2184, 7, 3, 5)),
    ]
}

fn training_constant_cases() -> Vec<Case> {
    vec![
        constant!(TRAINING_COMPLETE_PREFIX),
        constant!(TRAINING_LOWER_BOUND_LABEL),
        constant!(TRAINING_UPPER_BOUND_LABEL),
        constant!(TRAINING_GAP_LABEL),
        constant!(TRAINING_GAP_STARTED_AT),
        constant!(TRAINING_POLICY_ROWS_LABEL),
        constant!(TRAINING_POLICY_PER_STAGE_UNIT),
        constant!(TRAINING_POLICY_LOADED_BOUNDARY_LABEL),
        constant!(TRAINING_ROWS_IN_LP_LABEL),
        constant!(LP_SOLVES_LABEL),
        constant!(TRAINING_AVG_ITER_LABEL),
        constant!(TRAINING_TIME_SPLIT_FORWARD_PREFIX),
        constant!(TRAINING_TIME_SPLIT_BACKWARD_PREFIX),
        constant!(TRAINING_TIME_SPLIT_SERIAL_PREFIX),
        constant!(TRAINING_PHASE_SOLVE_LABEL),
        constant!(TRAINING_PHASE_WAIT_LABEL),
        constant!(TRAINING_SERIAL_ALLREDUCE_LABEL),
        constant!(TRAINING_SERIAL_SYNC_LABEL),
    ]
}

fn training_method_cases() -> Vec<Case> {
    vec![
        method!(training_complete("3m 42s")),
        method!(training_iterations(38, "converged at iter 38")),
        method!(training_converged_at(38)),
        method!(training_lower_bound(100.0)),
        method!(training_upper_bound(105.0, 2.5)),
        method!(training_gap(4.8, Some(28.0))),
        method!(training_policy_rows(480, 1200, 100, Some(12.0))),
        method!(training_rows_in_lp(12.0, 18, 120)),
        method!(lp_solves(36_000, 35_900, 100, 0)),
        method!(training_avg_iter(5842.0)),
        method!(training_time_split_forward("15.0s", "7%", "")),
        method!(training_time_split_backward("20.0s", "9%", "")),
        method!(training_time_split_serial("3m 7s", "84%", "")),
        method!(training_phase_solve_wait("12.0s", "3.0s", "20%")),
        method!(training_serial_breakdown(
            "500ms",
            "300ms",
            Some("100ms"),
            Some("200ms"),
            "3m 6s"
        )),
    ]
}

fn simulation_cases() -> Vec<Case> {
    vec![
        constant!(SIMULATION_COMPLETE_PREFIX),
        constant!(SIMULATION_EXPECTED_COST_LABEL),
        constant!(SIMULATION_EXPECTED_COST_STD),
        constant!(SIMULATION_AVG_SCENARIO_LABEL),
        constant!(SIMULATION_TIME_SPLIT_SOLVER_PREFIX),
        constant!(SIMULATION_TIME_SPLIT_OTHER_PREFIX),
        method!(simulation_complete("12.3s")),
        method!(simulation_scenarios(100)),
        method!(simulation_completed(98)),
        method!(simulation_expected_cost(1.5e6, 3.5e5, 2.5e5)),
        method!(simulation_avg_scenario(0.4)),
        method!(simulation_time_split_solver("600ms", 75.0)),
        method!(simulation_time_split_other("200ms", 25.0)),
        constant!(OUTPUT_WRITTEN_LABEL),
        constant!(STATISTICS_WRITTEN_LABEL),
        method!(output_write_duration(1.2)),
    ]
}

fn error_cases() -> Vec<Case> {
    vec![
        constant!(ERROR_LABEL),
        constant!(WARNING_LABEL),
        constant!(VALIDATE_HINT),
        constant!(IO_HINT),
        constant!(SOLVER_HINT),
        constant!(INTERNAL_HINT),
        constant!(REPORT_HINT),
        constant!(PEER_FAILURE_MESSAGE),
        constant!(PEER_FAILURE_CONTEXT),
        constant!(TRACING_WARN_LABEL),
        constant!(TRACING_ERROR_LABEL),
        method!(io_error("system/hydros.json", "not found")),
        method!(backend_error(&BackendError::InvalidBackend {
            requested: "foobar".to_string(),
            available: vec!["local".to_string()],
        })),
        method!(comm_error(&CommError::InvalidRoot { root: 4, size: 2 })),
        method!(sddp_error(&SddpError::WireVersionMismatch {
            encoded: 3,
            expected: 4
        })),
        method!(simulation_error(&SimulationError::LpInfeasible {
            scenario_id: 5,
            stage_id: 3,
            solver_message: "primal infeasible".to_string(),
        })),
        method!(stochastic_error(&StochasticError::from(
            InsufficientDataReason::Internal("no valid historical windows found".to_owned())
        ))),
        method!(policy_load_error(
            &FullFcfLoadError::MissingPolicyDirectory {
                kind: FullFcfLoadKind::WarmStart,
                path: "out/policy".into(),
            }
        )),
        method!(checkpoint_write_prefix(2)),
        method!(forward_pass_export_write_prefix(2)),
        method!(lp_infeasible(12, 3, 47)),
        method!(load_error(&LoadError::json(
            "stages.json",
            &serde::de::Error::custom("unexpected end of input")
        ))),
        method!(output_error(&OutputError::serialization(
            "hydros",
            "unsupported field type"
        ))),
        method!(statistics_error(&StatisticsError::NoScenarioLeft {
            path: "out/simulation/costs".into()
        })),
        method!(validation_header(1, 2, "/case/dir")),
        method!(validate_serialize_error("boom")),
        method!(case_dir_not_found("/case/dir")),
        method!(schema_generation_failed("boom")),
        method!(schema_serialization_error("hydro.schema.json", "bad value")),
        constant!(INIT_TEMPLATE_ARG_MISSING),
        constant!(INIT_DIRECTORY_ARG_MISSING),
        method!(init_unknown_template("bogus", "1dtoy, other")),
        method!(init_directory_not_empty("case")),
        method!(init_directory_not_empty_context("case")),
        method!(init_creating_directory("case")),
        constant!(ROOT_CONFIG_MISSING),
        method!(rank_panicked(3)),
        method!(rank_prefix(3)),
        method!(solver_stats_counter_overflow("lp_solves", 1u64 << 53)),
        method!(training_failed_trace(7, "solver failed")),
        constant!(BOUNDARY_POLICY_MISSING),
        method!(boundary_reconciliation_write_failed("disk full")),
        method!(solver_init_failed("CLP", "no license")),
        method!(post_training_barrier_error("peer lost")),
        method!(training_stats_allreduce_error("peer lost")),
        method!(signal_handler_registration_failed("denied")),
        method!(signal_reraise_failed(15, "bad signal")),
        method!(rank_agreement_error("peer lost")),
        method!(output_dir_not_shared("/scratch/out")),
        constant!(SIMULATION_DRAIN_PANICKED),
        constant!(SIMULATION_PEER_FAILED),
        constant!(SETUP_PEER_FAILED),
        constant!(PEER_RANK_CONTEXT),
        constant!(SIMULATION_PATH_CONTEXT),
        constant!(SIMULATION_SOLVER_STATS_CONTEXT),
        method!(simulation_pool_init_failed("CLP", "no license")),
        method!(post_simulation_barrier_error("peer lost")),
        method!(simulation_cost_aggregation_error("peer lost")),
        method!(simulation_metadata_count_allreduce_error("peer lost")),
        method!(simulation_metadata_time_allreduce_error("peer lost")),
        method!(length_exchange_error("simulation path", "peer lost")),
        method!(simulation_path_gather_error("peer lost")),
        method!(simulation_solver_stats_allreduce_error("peer lost")),
        method!(simulation_solver_stats_gather_error("peer lost")),
        constant!(CASE_DIR_DOES_NOT_EXIST),
        constant!(RAYON_ZERO_THREADS),
        constant!(RAYON_POOL_INIT_FAILED),
        constant!(STOCHASTIC_CONTEXT_MISSING_ON_ROOT),
        constant!(HYDRO_MODELS_MISSING_ON_ROOT),
        constant!(PRE_TRAINING_EXPORT_FAILED),
        constant!(ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN),
        Case {
            name: "RANK_CHECKED_ARTIFACTS".to_owned(),
            en: En::RANK_CHECKED_ARTIFACTS.join("|"),
            pt: PtBr::RANK_CHECKED_ARTIFACTS.join("|"),
        },
        method!(non_root_hydro_preprocessing_error("bad table")),
        method!(rank_fingerprint_exchange_failed("peer lost")),
        method!(rank_fingerprint_mismatch("PAR model", 0xaa, 0xbb)),
        method!(post_export_barrier_error("peer lost")),
        method!(hydro_model_summary_write_failed("disk full")),
        method!(provenance_report_write_failed("disk full")),
        method!(scaling_report_write_failed("disk full")),
        method!(stochastic_export_failed("bad table")),
        constant!(BROADCAST_ROOT_FAILED),
        constant!(BROADCAST_ROOT_VALUE_LOST),
        method!(broadcast_serialization_error("overflow")),
        method!(broadcast_length_error("peer lost")),
        method!(broadcast_length_conversion_error("overflow")),
        method!(broadcast_data_error("peer lost")),
        method!(broadcast_deserialization_error("truncated")),
        constant!(PARSE_TIP_LABEL),
        method!(parse_invalid_value("'bogus'", "'--color <COLOR>'")),
        method!(parse_missing_value("'--output <DIR>'")),
        method!(parse_value_validation(
            "'0'",
            "'--threads <THREADS>'",
            "0 is not in 1..=4294967295"
        )),
        method!(parse_possible_values("auto, always, never")),
        method!(parse_similar_values(1, "'always'")),
        method!(parse_try_help("'--help'")),
        constant!(PARSE_MISSING_REQUIRED),
        method!(parse_unknown_argument("'--bogus'")),
        method!(parse_unknown_subcommand("'bogus'")),
        method!(parse_argument_conflict("'--list'", "'--template <NAME>'")),
        method!(parse_argument_repeated("'--color <COLOR>'")),
        method!(parse_similar_arguments(1, "'--output'")),
        method!(parse_similar_subcommands(1, "'validate'")),
        method!(parse_trailing_value_tip("'--bogus'", "'-- --bogus'")),
        method!(parse_integer_error(&"abc".parse::<i64>().unwrap_err())),
        method!(parse_out_of_range(0, 1, 4_294_967_295)),
        method!(parse_subcommand_argument_tip("'run --comm-backend'")),
        method!(parse_double_dash_tip("'run'", "'--'")),
        method!(parse_missing_subcommand("'novomodelo'")),
        method!(parse_subcommand_values("init, run")),
        method!(parse_unexpected_value("'yes'", "'--quiet'")),
        method!(parse_argument_conflicts("'--list'")),
        constant!(PARSE_INVALID_UTF8),
    ]
}

fn diagnostic_cases() -> Vec<Case> {
    let structural = Diagnostic::Structural(StructuralDiagnostic::RequiredFileMissing {
        file: "system/hydros.json",
    });
    let located = EntityLocator::UnitGroup {
        hydro: EntityLabel::hydro("Furnas", EntityId(5)),
        unit_group_id: 2,
    };
    let recorded = Some(r#"Hydro "Furnas" (id=5) unit group 2"#);
    let warning_code = "sddp.setup.max_active_below_forward_passes";
    let warning_args = [
        ("max_active", WarningValue::UInt(5)),
        ("forward_passes", WarningValue::UInt(10)),
    ];
    vec![
        method!(diagnostic(&structural)),
        Case {
            name: "library_warning".to_owned(),
            en: format!("{:?}", En.library_warning(warning_code, &warning_args)),
            pt: format!("{:?}", PtBr.library_warning(warning_code, &warning_args)),
        },
        Case {
            name: "entity".to_owned(),
            en: En
                .entity(Some(&located), recorded)
                .expect("a located finding has an entity"),
            pt: PtBr
                .entity(Some(&located), recorded)
                .expect("a located finding has an entity"),
        },
    ]
}

fn command_cases() -> Vec<Case> {
    vec![
        method!(validate_valid_case(1, 2, 3, 4)),
        method!(validate_boundary_priced("2031-12-01", 10_000, 405)),
        constant!(VALIDATE_BOUNDARY_DIMENSION_ONLY),
        method!(validate_boundary_reconciliation("2184 copied")),
        constant!(BANNER_TAGLINE),
        constant!(VERSION_SOLVER_LABEL),
        constant!(VERSION_COMM_LABEL),
        constant!(VERSION_CODECS_LABEL),
        constant!(VERSION_ARCH_LABEL),
        constant!(VERSION_BUILD_LABEL),
        method!(version_solver("CLP", "1.17.9")),
        method!(version_comm("local")),
        method!(version_codecs("zstd, snappy")),
        method!(version_arch("x86_64", "linux")),
        method!(version_build("debug")),
        method!(schema_exported(19, "schemas")),
        constant!(INIT_1DTOY_DESCRIPTION),
        constant!(INIT_1DTOY_CONFIG_DESCRIPTION),
        constant!(INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION),
        constant!(INIT_1DTOY_PENALTIES_DESCRIPTION),
        constant!(INIT_1DTOY_STAGES_DESCRIPTION),
        constant!(INIT_1DTOY_BUSES_DESCRIPTION),
        constant!(INIT_1DTOY_HYDROS_DESCRIPTION),
        constant!(INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION),
        constant!(INIT_1DTOY_LINES_DESCRIPTION),
        constant!(INIT_1DTOY_THERMALS_DESCRIPTION),
        constant!(INIT_1DTOY_INFLOW_STATS_DESCRIPTION),
        constant!(INIT_1DTOY_LOAD_STATS_DESCRIPTION),
        constant!(INIT_NEXT_STEPS),
        method!(init_created("case", "1dtoy")),
        constant!(RUN_NOTHING_TO_DO),
        constant!(WRITING_TRAINING_OUTPUTS),
        constant!(WRITING_SIMULATION_OUTPUTS),
        constant!(WRITING_SIMULATION_STATISTICS),
        constant!(WRITING_FORWARD_PASS_STATISTICS),
        method!(training_failed_partial_outputs(3, "out", "policy")),
        constant!(POLICY_LOADING_WARM_START),
        constant!(POLICY_LOADING_RESUME),
        constant!(POLICY_LOADING_SIMULATION_ONLY),
        method!(policy_warm_start_loaded(12)),
        method!(policy_resume_already_complete(10, 10)),
        method!(policy_resume_loaded(12, 5)),
        constant!(EXPORTING_STOCHASTIC_ARTIFACTS),
        method!(loading_case("/case")),
        method!(no_statistics_source("out")),
        method!(statistics_source_skipped("simulation/")),
        method!(boundary_inflow_lag_depth(3)),
    ]
}

fn help_cases() -> Vec<Case> {
    vec![
        constant!(WRITES_VALUE_LISTS),
        constant!(ABOUT),
        constant!(COLOR_HELP),
        constant!(COLOR_LONG_HELP),
        constant!(COLOR_AUTO_HELP),
        constant!(COLOR_ALWAYS_HELP),
        constant!(COLOR_NEVER_HELP),
        constant!(INIT_ABOUT),
        constant!(RUN_ABOUT),
        constant!(VALIDATE_ABOUT),
        constant!(STATISTICS_ABOUT),
        constant!(SCHEMA_ABOUT),
        constant!(VERSION_ABOUT),
        constant!(RUN_CASE_DIR_HELP),
        constant!(STATISTICS_CASE_DIR_HELP),
        constant!(RUN_OUTPUT_HELP),
        constant!(RUN_QUIET_HELP),
        constant!(RUN_THREADS_HELP),
        constant!(STATISTICS_OUTPUT_HELP),
        constant!(STATISTICS_QUIET_HELP),
        constant!(STATISTICS_THREADS_HELP),
        constant!(RUN_COMM_BACKEND_HELP),
        constant!(RUN_COMM_BACKEND_LONG_HELP),
        constant!(COMM_BACKEND_AUTO_HELP),
        constant!(COMM_BACKEND_LOCAL_HELP),
        constant!(COMM_BACKEND_MPI_HELP),
        constant!(VALIDATE_CASE_DIR_HELP),
        constant!(VALIDATE_JSON_HELP),
        constant!(VALIDATE_OUTPUT_HELP),
        constant!(INIT_TEMPLATE_HELP),
        constant!(INIT_LIST_HELP),
        constant!(INIT_FORCE_HELP),
        constant!(INIT_DIRECTORY_HELP),
        constant!(SCHEMA_EXPORT_ABOUT),
        constant!(SCHEMA_OUTPUT_DIR_HELP),
        constant!(SCHEMA_OUTPUT_DIR_LONG_HELP),
        constant!(USAGE_HEADING),
        constant!(ARGUMENTS_HEADING),
        constant!(OPTIONS_HEADING),
        constant!(COMMANDS_HEADING),
        constant!(HELP_FLAG_HELP),
        constant!(HELP_FLAG_LONG_HELP),
        constant!(HELP_SUBCOMMAND_ABOUT),
        constant!(HELP_SUBCOMMAND_ARG_HELP),
    ]
}

fn payload_cases() -> Vec<Case> {
    vec![
        method!(parse_detail(&ParseDetail::Json(json_syntax_sample()))),
        method!(schema_reason(&schema_reason_sample("DuplicateId"))),
        method!(core_validation_error(&core_validation_error_sample(
            "CascadeCycle"
        ))),
        method!(constraint_reason(&ConstraintReason::EstimationStatsMissing)),
        method!(validation_reason(&validation_reason_sample(
            "LognormalUnsupportedCombinations"
        ))),
        method!(policy_load_warning(&policy_load_warning_sample(
            "ManifestUnverifiable"
        ))),
        method!(inflow_residual_warning(&inflow_residual_warning_sample(
            "NegativeInflowPossible"
        ))),
        method!(boundary_dropped_detail(&dropped_source_detail_sample())),
        method!(invalid_correlation_reason(&named_sample(
            InvalidCorrelationReason::samples(),
            "Resolve::AmbiguousDefaultProfile"
        ))),
        method!(invalid_par_parameters_reason(&named_sample(
            InvalidParParametersReason::samples(),
            "Validation::ZeroStdWithArOrder"
        ))),
        method!(insufficient_data_reason(&named_sample(
            InsufficientDataReason::samples(),
            "ExternalLibrary::StageRowsNotMultipleOfEntities"
        ))),
        method!(unsupported_noise_method_reason(&named_sample(
            UnsupportedNoiseMethodReason::samples(),
            "OpeningTree::SelectiveNotGenerated"
        ))),
        Case {
            name: "par_order_detail".to_owned(),
            en: En.par_order_detail(&par_order_detail_sample()).join("\n"),
            pt: PtBr.par_order_detail(&par_order_detail_sample()).join("\n"),
        },
    ]
}

fn summary_cases() -> Vec<Case> {
    [
        execution_cases(),
        hydro_cases(),
        setup_cases(),
        provenance_cases(),
        boundary_cases(),
        training_constant_cases(),
        training_method_cases(),
        simulation_cases(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn cases_for(trait_name: &str) -> Vec<Case> {
    match trait_name {
        "NumberText" => Some(number_cases()),
        "ProgressText" => Some(progress_cases()),
        "SummaryText" => Some(summary_cases()),
        "ErrorText" => Some(error_cases()),
        "DiagnosticText" => Some(diagnostic_cases()),
        "CommandText" => Some(command_cases()),
        "HelpText" => Some(help_cases()),
        "PayloadText" => Some(payload_cases()),
        _ => None,
    }
    .expect("every covered trait has a case helper")
}

fn pt_br_item_names(source: &str, trait_name: &str) -> BTreeSet<String> {
    let header = format!("impl {trait_name} for PtBr {{");
    source
        .lines()
        .skip_while(|line| *line != header)
        .skip(1)
        .take_while(|line| *line != "}")
        .filter_map(|line| {
            let rest = line
                .strip_prefix("    const ")
                .or_else(|| line.strip_prefix("    fn "))?;
            Some(
                rest.chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect(),
            )
        })
        .collect()
}

pub(super) fn catalogue_item_blocks() -> Vec<(String, Vec<Case>)> {
    COVERED_TRAITS
        .iter()
        .map(|name| ((*name).to_string(), cases_for(name)))
        .chain([("extra".to_string(), extra_catalogue_cases())])
        .collect()
}

fn extra_catalogue_cases() -> Vec<Case> {
    vec![
        constant!(COLOR_LONG_HELP),
        constant!(COLOR_AUTO_HELP),
        constant!(COLOR_ALWAYS_HELP),
        constant!(BOUNDARY_DIMENSION_ONLY),
        constant!(VALIDATE_BOUNDARY_DIMENSION_ONLY),
        constant!(VALIDATE_OUTPUT_HELP),
        Case {
            name: "init_unknown_template bogus 1dtoy, other".to_owned(),
            ..method!(init_unknown_template("bogus", "1dtoy, other"))
        },
        Case {
            name: "policy_warm_start_loaded 12".to_owned(),
            ..method!(policy_warm_start_loaded(12))
        },
        Case {
            name: "policy_warm_start_loaded 1".to_owned(),
            ..method!(policy_warm_start_loaded(1))
        },
        constant!(INIT_1DTOY_THERMALS_DESCRIPTION),
        constant!(INIT_1DTOY_CONFIG_DESCRIPTION),
        constant!(INIT_ABOUT),
        constant!(INIT_TEMPLATE_HELP),
        Case {
            name: "parse_subcommand_argument_tip 'run --comm-backend'".to_owned(),
            ..method!(parse_subcommand_argument_tip("'run --comm-backend'"))
        },
        Case {
            name: "training_policy_rows 10 10 1 None".to_owned(),
            ..method!(training_policy_rows(10, 10, 1, None))
        },
        Case {
            name: "training_policy_rows 11 11 2 None".to_owned(),
            ..method!(training_policy_rows(11, 11, 2, None))
        },
        constant!(STOCHASTIC_CONTEXT_MISSING_ON_ROOT),
        constant!(HYDRO_MODELS_MISSING_ON_ROOT),
        constant!(PRE_TRAINING_EXPORT_FAILED),
        constant!(ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN),
        Case {
            name: "non_root_hydro_preprocessing_error bad table".to_owned(),
            ..method!(non_root_hydro_preprocessing_error("bad table"))
        },
        Case {
            name: "rank_fingerprint_exchange_failed peer lost".to_owned(),
            ..method!(rank_fingerprint_exchange_failed("peer lost"))
        },
        Case {
            name: "rank_fingerprint_mismatch PAR model 0xaa 0xbb".to_owned(),
            ..method!(rank_fingerprint_mismatch("PAR model", 0xaa, 0xbb))
        },
        constant!(BROADCAST_ROOT_FAILED),
        constant!(BROADCAST_ROOT_VALUE_LOST),
        Case {
            name: "execution_threads_per_rank Funneled 8".to_owned(),
            ..method!(execution_threads_per_rank(Some("Funneled"), 8))
        },
        Case {
            name: "execution_threads_per_rank None 1".to_owned(),
            ..method!(execution_threads_per_rank(None::<&str>, 1))
        },
        constant!(PEER_FAILURE_MESSAGE),
        constant!(PEER_FAILURE_CONTEXT),
        constant!(ROOT_CONFIG_MISSING),
        Case {
            name: "rank_prefix 3".to_owned(),
            ..method!(rank_prefix(3))
        },
        constant!(BOUNDARY_POLICY_MISSING),
        constant!(RUN_COMM_BACKEND_HELP),
        constant!(RUN_COMM_BACKEND_LONG_HELP),
        constant!(COMM_BACKEND_AUTO_HELP),
        constant!(RUN_THREADS_HELP),
        Case {
            name: "rank_panicked 3".to_owned(),
            ..method!(rank_panicked(3))
        },
        constant!(SIMULATION_DRAIN_PANICKED),
        constant!(SIMULATION_PEER_FAILED),
        constant!(SETUP_PEER_FAILED),
        constant!(PEER_RANK_CONTEXT),
        Case {
            name: "signal_reraise_failed 15 bad signal".to_owned(),
            ..method!(signal_reraise_failed(15, "bad signal"))
        },
        Case {
            name: "signal_handler_registration_failed denied".to_owned(),
            ..method!(signal_handler_registration_failed("denied"))
        },
        constant!(RAYON_ZERO_THREADS),
        Case {
            name: "simulation_pool_init_failed CLP no license".to_owned(),
            ..method!(simulation_pool_init_failed("CLP", "no license"))
        },
        constant!(RAYON_POOL_INIT_FAILED),
        constant!(BANNER_TAGLINE),
        constant!(ABOUT),
        constant!(LP_AVG_LABEL),
        Case {
            name: "lp_solves 10 7 2 1".to_owned(),
            ..method!(lp_solves(10, 7, 2, 1))
        },
        Case {
            name: "simulation_completed 98".to_owned(),
            ..method!(simulation_completed(98))
        },
    ]
}

#[test]
fn catalogue_items_match_golden() {
    assert_area_golden("unit/catalogue-items.txt", &catalogue_item_blocks());
}

#[test]
fn pt_br_leak_cases_cover_every_item() {
    let sources = pt_br_sources();
    let mut seen_across_traits = BTreeSet::new();
    for trait_name in COVERED_TRAITS {
        let cases = cases_for(trait_name);
        let names: Vec<&str> = cases.iter().map(|case| case.name.as_str()).collect();
        let case_names: BTreeSet<&str> = names.iter().copied().collect();
        assert_eq!(
            names.len(),
            case_names.len(),
            "{trait_name}: duplicate case names"
        );
        let item_names: BTreeSet<String> = sources
            .iter()
            .flat_map(|(_, source)| pt_br_item_names(source, trait_name))
            .collect();
        let items: BTreeSet<&str> = item_names.iter().map(String::as_str).collect();
        assert_eq!(
            case_names, items,
            "{trait_name}: leak cases and `impl {trait_name} for PtBr` items differ"
        );
        for name in case_names {
            assert!(
                seen_across_traits.insert(name.to_owned()),
                "{name} has a case in more than one trait"
            );
        }
    }
}
