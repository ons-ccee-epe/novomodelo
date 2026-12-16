//! Cross-locale checks of the terminal text catalog.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::num::NonZeroU64;
use std::path::PathBuf;

use clap::ValueEnum;
use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::test_support::sample_coverage::assert_samples_cover;
use novomodelo_core::{EntityId, SeasonCycleType, ValidationError};
use novomodelo_io::config::RawSamplingScheme;
use novomodelo_io::deficit_curve::DeficitCurveDefect;
use novomodelo_io::schema_reason::column::{ColumnReason, RetiredColumnInstruction};
use novomodelo_io::schema_reason::common::{CommonReason, CycleKind};
use novomodelo_io::schema_reason::config::ConfigReason;
use novomodelo_io::schema_reason::penalties::PenaltiesReason;
use novomodelo_io::schema_reason::stages::StagesReason;
#[cfg(feature = "pt-br")]
use novomodelo_io::validation::ValidationContext;
use novomodelo_io::validation::diagnostic::{
    BlockBoundsDiagnostic, BoundFamily, ConstraintsDiagnostic, Diagnostic, HydroDiagnostic,
    InflowSeedingDiagnostic, PostStudyCalendarDiagnostic, PostStudyFormatDiagnostic,
    PumpingDiagnostic, ReferentialDiagnostic, ScenariosDiagnostic, SeasonDiagnostic,
    StagesDiagnostic, StructuralDiagnostic, ThermalDiagnostic, TravelTimeDiagnostic,
};
use novomodelo_io::validation::referential::{DataReadKind, EntityLocator};
use novomodelo_io::{
    ConstraintReason, JsonSyntaxError, LoadError, OutputError, ParseDetail, SchemaReason,
    StateFamily,
};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadError, FullFcfLoadKind};
use novomodelo_sddp::policy::{NonFiniteLocation, ResolvedGenericCoefficientsError};
use novomodelo_sddp::production::{FphaCoefficient, FphaFittingError};
use novomodelo_sddp::validation_reason::{
    EnumeratedAxis, FullFcfLoadReason, InflowResidualWarning, PolicyLoadReason, PolicyLoadWarning,
    ProductionModelReason, SetupReason,
};
use novomodelo_sddp::{
    DroppedSourceDetail, DroppedSourceGroup, ParOrderDetail, ParOrderDifference, SddpError,
    SimulationError, StoredBasisMisfit, SupersetSummary, ValidationReason,
};
use novomodelo_solver::SolverError;
use novomodelo_stochastic::correlation::partial_groups::{PartialGroup, encode_partial_groups};
use novomodelo_stochastic::{
    EntityClass, ExternalLibraryReason, InsufficientDataReason, InvalidCorrelationReason,
    InvalidParParametersReason, OpeningTreeDataReason, StochasticError,
    UnsupportedNoiseMethodReason,
};

use crate::ColorWhen;
use crate::commands::run::CommBackendArg;
use crate::i18n::en::En;
use crate::i18n::pt_br::{ENTITY_TYPES, PtBr};
use crate::i18n::{
    Active, CommandText, DiagnosticText, ErrorText, HelpText, NumberText, PayloadText,
    ProgressText, SummaryText, WarningValue,
};

struct Case {
    name: String,
    en: String,
    pt: String,
}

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

const PT_BR_SOURCES: [(&str, &str); 2] = [
    ("pt_br.rs", include_str!("i18n/pt_br.rs")),
    ("payload_pt_br.rs", include_str!("i18n/payload_pt_br.rs")),
];

const IDENTICAL_ALLOWED: &[(&str, &str)] = &[
    (
        "ParseDetail::Parquet",
        "Arrow and Parquet reader text is external and kept verbatim",
    ),
    ("num_sci", "both locales share the numeric format"),
    ("num_fixed", "both locales share the numeric format"),
    (
        "EXECUTION_BACKEND_LOCAL",
        "the backend name is the same word in both languages",
    ),
    (
        "execution_mpi",
        "runtime library and standard versions are verbatim identifiers",
    ),
    (
        "TRAINING_SERIAL_ALLREDUCE_LABEL",
        "MPI operation name, kept verbatim",
    ),
    (
        "output_write_duration",
        "number and unit only, no translatable word",
    ),
    (
        "EXECUTION_SOLVER_LABEL",
        "\"Solver\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_BACKEND_LABEL",
        "\"Backend\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_HOST_LABEL",
        "\"Host\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_THREADS_LABEL",
        "\"Threads\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_SLURM_LABEL",
        "\"SLURM\" is the scheduler name, kept verbatim",
    ),
    (
        "TRAINING_GAP_LABEL",
        "\"Gap\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_BACKWARD_PREFIX",
        "\"Backward\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_SERIAL_PREFIX",
        "\"Serial\" is spelled the same in Portuguese",
    ),
    (
        "execution_solver",
        "the Solver label plus verbatim solver name and version",
    ),
    (
        "execution_backend",
        "the Backend label plus a verbatim backend detail",
    ),
    ("execution_host", "the Host label plus a verbatim host name"),
    (
        "training_time_split_backward",
        "the Backward prefix plus verbatim durations",
    ),
    (
        "training_time_split_serial",
        "the Serial prefix plus verbatim durations",
    ),
    ("GAP_LABEL", "\"gap\" is kept verbatim by the glossary"),
    (
        "FWD_LABEL",
        "\"fwd\" abbreviates \"forward\", kept verbatim by the glossary",
    ),
    (
        "BWD_LABEL",
        "\"bwd\" abbreviates \"backward\", kept verbatim by the glossary",
    ),
    (
        "VERSION_SOLVER_LABEL",
        "\"solver\" is kept verbatim by the glossary",
    ),
    (
        "VERSION_CODECS_LABEL",
        "\"codecs\" is spelled the same in Portuguese",
    ),
    (
        "version_solver",
        "the solver label plus a verbatim solver name and version",
    ),
    (
        "version_codecs",
        "the codecs label plus a verbatim codec list",
    ),
    (
        "schema.FileConstraintViolated",
        "carries the library error's full text verbatim",
    ),
    (
        "SchemaPhaseIncomplete",
        "internal text, kept in English in every locale",
    ),
];

fn is_identical_allowed(name: &str) -> bool {
    IDENTICAL_ALLOWED
        .iter()
        .any(|(allowed, _)| *allowed == name)
}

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
        method!(boundary_cuts_loaded(10_000, "2031-12-01")),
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
        method!(simulation_completed_failed(98, 2)),
        method!(simulation_expected_cost(1.5e6, 3.5e5, 2.5e5)),
        method!(simulation_avg_scenario(0.4)),
        method!(simulation_time_split_solver("600ms", 75.0)),
        method!(simulation_time_split_other("200ms", 25.0)),
        constant!(OUTPUT_WRITTEN_LABEL),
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
        method!(lp_infeasible(12, 3, 47)),
        method!(load_error(&LoadError::json(
            "stages.json",
            &serde::de::Error::custom("unexpected end of input")
        ))),
        method!(output_error(&OutputError::serialization(
            "hydros",
            "unsupported field type"
        ))),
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
        method!(post_write_reconcile_error("peer lost")),
        constant!(SIMULATION_DRAIN_PANICKED),
        constant!(SIMULATION_PEER_FAILED),
        constant!(SIMULATION_PATH_CONTEXT),
        constant!(SIMULATION_SOLVER_STATS_CONTEXT),
        method!(simulation_pool_init_failed("CLP", "no license")),
        method!(simulation_write_error("disk full")),
        method!(simulation_reconcile_error("peer lost")),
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
        method!(pre_training_export_reconcile_error("peer lost")),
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
        hydro_id: 5,
        unit_group_id: 2,
    };
    let recorded = Some("Hydro 5 unit group 2");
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
        method!(validate_boundary_priced("2031-12-01")),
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
        method!(training_failed_partial_outputs(3, "out", "policy")),
        constant!(POLICY_LOADING_WARM_START),
        constant!(POLICY_LOADING_RESUME),
        constant!(POLICY_LOADING_SIMULATION_ONLY),
        method!(policy_warm_start_loaded(12)),
        method!(policy_resume_already_complete(10, 10)),
        method!(policy_resume_loaded(12, 5)),
        constant!(EXPORTING_STOCHASTIC_ARTIFACTS),
        method!(loading_case("/case")),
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
        constant!(SCHEMA_ABOUT),
        constant!(VERSION_ABOUT),
        constant!(RUN_CASE_DIR_HELP),
        constant!(RUN_OUTPUT_HELP),
        constant!(RUN_QUIET_HELP),
        constant!(RUN_THREADS_HELP),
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

fn date(year: i32, month: u32, day: u32) -> chrono::NaiveDate {
    chrono::NaiveDate::from_ymd_opt(year, month, day).expect("a valid date")
}

fn dropped_source_detail_sample() -> DroppedSourceDetail {
    DroppedSourceDetail {
        summary: SupersetSummary {
            total: 3,
            per_family: vec![
                (Some(StateFamily::HydroStorage), 2),
                (Some(StateFamily::AnticipatedThermalState), 1),
            ],
        },
        groups: vec![
            DroppedSourceGroup {
                family: Some(StateFamily::HydroStorage),
                ids: vec![4, 7],
                span: None,
            },
            DroppedSourceGroup {
                family: Some(StateFamily::AnticipatedThermalState),
                ids: vec![2],
                span: Some((date(2025, 1, 1), date(2025, 2, 1))),
            },
        ],
    }
}

fn par_order_detail_sample() -> ParOrderDetail {
    ParOrderDetail {
        total: 3,
        scheme: Some(RawSamplingScheme::OutOfSample),
        shown: vec![ParOrderDifference {
            hydro_id: 4,
            season: 2,
            source_order: 3,
            destination_order: 5,
        }],
        more: 2,
    }
}

fn policy_load_warning_sample(name: &str) -> PolicyLoadWarning {
    named_sample(PolicyLoadWarning::samples(), name)
}

fn inflow_residual_warning_sample(name: &str) -> InflowResidualWarning {
    named_sample(InflowResidualWarning::samples(), name)
}

fn validation_reason_sample(name: &str) -> ValidationReason {
    named_sample(ValidationReason::samples(), name)
}

fn named_sample<R>(samples: Vec<(&'static str, R)>, name: &str) -> R {
    samples
        .into_iter()
        .find_map(|(sample, reason)| (sample == name).then_some(reason))
        .expect("the sample exists")
}

fn schema_reason_sample(name: &str) -> SchemaReason {
    named_sample(SchemaReason::samples(), name)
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

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn pt_br_differs_from_en() {
    let covered = COVERED_TRAITS
        .iter()
        .flat_map(|name| cases_for(name).into_iter().map(move |case| (*name, case)));
    for (trait_name, case) in covered {
        if is_identical_allowed(&case.name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&case.en),
            collapse_whitespace(&case.pt),
            "{} ({trait_name}): the Portuguese text equals the English text",
            case.name
        );
    }
}

#[test]
fn pt_br_diagnostics_differ_from_en() {
    for (name, diagnostic) in Diagnostic::samples() {
        if is_identical_allowed(&name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&En.diagnostic(&diagnostic)),
            collapse_whitespace(&PtBr.diagnostic(&diagnostic)),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

fn one_line(text: &str) -> String {
    text.replace('\n', "\\n")
}

fn assert_area_golden(rel: &str, blocks: &[(String, Vec<Case>)]) {
    let cases: Vec<(&str, Vec<String>)> = blocks
        .iter()
        .map(|(block, cases)| {
            let lines = cases
                .iter()
                .map(|case| {
                    let text = if cfg!(feature = "pt-br") {
                        &case.pt
                    } else {
                        &case.en
                    };
                    format!("{} = {}", case.name, one_line(text))
                })
                .collect();
            (block.as_str(), lines)
        })
        .collect();
    crate::golden::assert_golden(rel, &crate::golden::render_cases(&cases));
}

fn catalogue_item_blocks() -> Vec<(String, Vec<Case>)> {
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
            name: "simulation_completed_failed 98 2".to_owned(),
            ..method!(simulation_completed_failed(98, 2))
        },
    ]
}

#[test]
fn catalogue_items_match_golden() {
    assert_area_golden("unit/catalogue-items.txt", &catalogue_item_blocks());
}

fn registry_cases<N: Into<String>, T>(
    samples: Vec<(N, T)>,
    en: impl Fn(&T) -> String,
    pt: impl Fn(&T) -> String,
) -> Vec<Case> {
    samples
        .into_iter()
        .map(|(name, value)| Case {
            name: name.into(),
            en: en(&value),
            pt: pt(&value),
        })
        .collect()
}

fn blocks_by_arm<N: Into<String>, T: Debug>(
    samples: Vec<(N, T)>,
    en: impl Fn(&T) -> String,
    pt: impl Fn(&T) -> String,
) -> Vec<(String, Vec<Case>)> {
    let mut arms: Vec<(String, Vec<(N, T)>)> = Vec::new();
    for (name, value) in samples {
        let arm: String = format!("{value:?}")
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        match arms.iter_mut().find(|(known, _)| *known == arm) {
            Some((_, group)) => group.push((name, value)),
            None => arms.push((arm, vec![(name, value)])),
        }
    }
    arms.into_iter()
        .map(|(arm, group)| (arm, registry_cases(group, &en, &pt)))
        .collect()
}

fn diagnostic_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks = blocks_by_arm(
        Diagnostic::samples(),
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    );
    blocks.push(("extra".to_owned(), extra_diagnostic_cases()));
    blocks
}

fn extra_diagnostic_cases() -> Vec<Case> {
    let mut values: Vec<(String, Diagnostic)> = [
        BoundFamily::Thermal,
        BoundFamily::Hydro,
        BoundFamily::Line,
        BoundFamily::Pumping,
        BoundFamily::Contract,
        BoundFamily::HydroUnitGroup,
        BoundFamily::GenericConstraint,
        BoundFamily::Bus,
        BoundFamily::NonControllableSource,
    ]
    .into_iter()
    .map(|family| {
        (
            format!(
                "block_bounds.BlockIdOutOfRange family={family:?} entity_id=3 group_id=None \
                 row_label=bounds stage_id=2 block_id=5 block_count=3"
            ),
            Diagnostic::BlockBounds(BlockBoundsDiagnostic::BlockIdOutOfRange {
                family,
                entity_id: 3,
                group_id: None,
                row_label: "bounds",
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            }),
        )
    })
    .collect();
    values.push((
        "thermal.CommitmentsCoverStagesBeyondLead thermal_id=7 legacy_format=false \
         leading_stage_count=1 stage_ids=[1]"
            .to_owned(),
        Diagnostic::Thermal(ThermalDiagnostic::CommitmentsCoverStagesBeyondLead {
            thermal_id: 7,
            legacy_format: false,
            leading_stage_count: 1,
            stage_ids: vec![1],
        }),
    ));
    for legacy_format in [true, false] {
        values.push((
            format!("thermal.CommitmentsMissing thermal_id=7 legacy_format={legacy_format}"),
            Diagnostic::Thermal(ThermalDiagnostic::CommitmentsMissing {
                thermal_id: 7,
                legacy_format,
            }),
        ));
        values.push((
            format!(
                "thermal.CommitmentsForUnanticipatedThermal thermal_id=7 \
                 legacy_format={legacy_format}"
            ),
            Diagnostic::Thermal(ThermalDiagnostic::CommitmentsForUnanticipatedThermal {
                thermal_id: 7,
                legacy_format,
            }),
        ));
    }
    for legacy_format in [true, false] {
        values.push((
            format!(
                "hydro.FillingSeedNotBelowDeadVolume hydro_id=3 legacy_format={legacy_format} \
                 seed=120.5 min_storage_hm3=100.0"
            ),
            Diagnostic::Hydro(HydroDiagnostic::FillingSeedNotBelowDeadVolume {
                hydro_id: 3,
                legacy_format,
                seed: 120.5,
                min_storage_hm3: 100.0,
            }),
        ));
    }
    let mut cases = registry_cases(
        values,
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    );
    let code = "sddp.setup.anticipated_thermal_sub_stage_lead";
    let args = [
        ("thermal_id", WarningValue::UInt(7)),
        ("thermal_name", WarningValue::Text("Angra".to_owned())),
        ("stage", WarningValue::UInt(3)),
    ];
    cases.push(Case {
        name: format!("library_warning {code} thermal_id=7 thermal_name=Angra stage=3"),
        en: format!("{:?}", En.library_warning(code, &args)),
        pt: format!("{:?}", PtBr.library_warning(code, &args)),
    });
    cases
}

#[test]
fn diagnostic_samples_match_golden() {
    assert_area_golden("unit/diagnostic-samples.txt", &diagnostic_sample_blocks());
}

#[test]
fn payload_lines_match_golden() {
    let families = [
        ("thermal", BoundFamily::Thermal, "thermal_bounds", None),
        ("hydro", BoundFamily::Hydro, "hydro_bounds", None),
        ("line", BoundFamily::Line, "line_bounds", None),
        ("pumping", BoundFamily::Pumping, "pumping_bounds", None),
        ("contract", BoundFamily::Contract, "contract_bounds", None),
        (
            "hydro-unit-group",
            BoundFamily::HydroUnitGroup,
            "hydro_unit_group_bounds",
            Some(2),
        ),
        (
            "generic-constraint",
            BoundFamily::GenericConstraint,
            "generic_constraint_bounds",
            None,
        ),
        ("bus", BoundFamily::Bus, "penalty_overrides_bus", None),
        (
            "non-controllable-source",
            BoundFamily::NonControllableSource,
            "penalty_overrides_ncs",
            None,
        ),
    ];
    let cases: Vec<(&str, Vec<String>)> = families
        .into_iter()
        .map(|(name, family, row_label, group_id)| {
            let diagnostic = Diagnostic::BlockBounds(BlockBoundsDiagnostic::BlockIdOutOfRange {
                family,
                entity_id: 3,
                group_id,
                row_label,
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            });
            (name, vec![Active.diagnostic(&diagnostic)])
        })
        .chain(
            [
                ("season-cycle-monthly", SeasonCycleType::Monthly),
                ("season-cycle-weekly", SeasonCycleType::Weekly),
                ("season-cycle-custom", SeasonCycleType::Custom),
            ]
            .into_iter()
            .map(|(name, cycle_type)| {
                let diagnostic =
                    Diagnostic::InflowSeeding(InflowSeedingDiagnostic::AnnualComponentNotMonthly {
                        annual_component_row_count: 2,
                        cycle_type,
                    });
                (name, vec![Active.diagnostic(&diagnostic)])
            }),
        )
        .collect();
    crate::golden::assert_golden(
        "unit/payload-lines.txt",
        &crate::golden::render_cases(&cases),
    );
}

#[test]
fn pt_br_bound_family_labels_use_the_glossary_terms() {
    for (family, label) in [
        (BoundFamily::Thermal, "UTE"),
        (BoundFamily::Hydro, "UHE"),
        (BoundFamily::Line, "linha"),
        (BoundFamily::Pumping, "usina elevatória"),
        (BoundFamily::Contract, "contrato de energia"),
        (BoundFamily::HydroUnitGroup, "UHE"),
        (BoundFamily::GenericConstraint, "restrição genérica"),
        (BoundFamily::Bus, "barramento"),
        (BoundFamily::NonControllableSource, "fonte não despachável"),
    ] {
        let text = PtBr.diagnostic(&Diagnostic::BlockBounds(
            BlockBoundsDiagnostic::BlockIdOutOfRange {
                family,
                entity_id: 3,
                group_id: None,
                row_label: "bounds",
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            },
        ));
        assert!(text.starts_with(&format!("{label} 3:")), "{text}");
        assert!(!text.starts_with(&family.to_string()), "{text}");
    }
}

const NOISE_METHOD_CODE: &str = "stochastic.sampling.out_of_sample_noise_method_not_implemented";

fn noise_method_args(
    methods: &str,
    count: u64,
    stage_ids: &str,
) -> [(&'static str, WarningValue); 4] {
    [
        ("class", WarningValue::Text("inflow".to_owned())),
        ("count", WarningValue::UInt(count)),
        ("methods", WarningValue::Text(methods.to_owned())),
        ("stage_ids", WarningValue::Text(stage_ids.to_owned())),
    ]
}

#[test]
fn pt_br_noise_method_warning_joins_the_methods_with_ou() {
    let args = noise_method_args("selective,historical_residuals", 2, "[3, 4]");
    let text = PtBr
        .library_warning(NOISE_METHOD_CODE, &args)
        .expect("the code has a Portuguese text");
    assert!(text.contains("selective ou historical_residuals"), "{text}");
    assert!(!text.contains(" or "), "{text}");
}

const GROUPS_CODE: &str = "stochastic.correlation.groups_partially_resolved";

fn sample_groups() -> [PartialGroup; 2] {
    [
        PartialGroup {
            name: "south_loads".to_owned(),
            profile: "default".to_owned(),
            class: EntityClass::Load,
            missing: vec![8, 9],
        },
        PartialGroup {
            name: "north".to_owned(),
            profile: "dry".to_owned(),
            class: EntityClass::Inflow,
            missing: vec![3],
        },
    ]
}

fn groups_args(groups: &[PartialGroup], count: u64) -> [(&'static str, WarningValue); 2] {
    [
        ("groups", WarningValue::Text(encode_partial_groups(groups))),
        ("count", WarningValue::UInt(count)),
    ]
}

#[test]
fn pt_br_groups_warning_renders_each_group_in_portuguese() {
    let text = PtBr
        .library_warning(GROUPS_CODE, &groups_args(&sample_groups(), 2))
        .expect("the code has a Portuguese text");
    assert!(text.contains("os grupos de correlação"), "{text}");
    assert!(text.contains("resolvem"), "{text}");
    assert!(text.contains("'south_loads' do perfil 'default'"), "{text}");
    assert!(!text.contains("of profile"), "{text}");
    assert!(!text.contains("carry no noise"), "{text}");
}

#[test]
fn pt_br_groups_warning_falls_back_on_undecodable_groups() {
    let garbage = [
        ("groups", WarningValue::Text("garbage".to_owned())),
        ("count", WarningValue::UInt(1)),
    ];
    assert_eq!(PtBr.library_warning(GROUPS_CODE, &garbage), None);
    let mismatched = groups_args(&sample_groups()[..1], 2);
    assert_eq!(PtBr.library_warning(GROUPS_CODE, &mismatched), None);
}

#[test]
fn warning_arg_lines_match_golden() {
    let cases: Vec<(&str, Vec<String>)> = [
        (
            "noise-method-one",
            NOISE_METHOD_CODE,
            Vec::from(noise_method_args("selective", 1, "[3]")),
        ),
        (
            "noise-method-two",
            NOISE_METHOD_CODE,
            Vec::from(noise_method_args(
                "selective,historical_residuals",
                2,
                "[3, 4]",
            )),
        ),
        (
            "groups-one",
            GROUPS_CODE,
            Vec::from(groups_args(&sample_groups()[..1], 1)),
        ),
        (
            "groups-two",
            GROUPS_CODE,
            Vec::from(groups_args(&sample_groups(), 2)),
        ),
    ]
    .into_iter()
    .map(|(name, code, args)| {
        (
            name,
            vec![format!("{:?}", Active.library_warning(code, &args))],
        )
    })
    .collect();
    crate::golden::assert_golden(
        "unit/warning-arg-lines.txt",
        &crate::golden::render_cases(&cases),
    );
}

#[test]
fn pt_br_leak_cases_cover_every_item() {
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
        let item_names: BTreeSet<String> = PT_BR_SOURCES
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

const STOCK_FRAGMENTS: &[(&str, &str)] = &[
    (
        "sddp.training.fused_terminal_slice_missing",
        "slice missing for",
    ),
    (
        "sddp.lp.inert_plant_floor_override",
        "the override has no effect",
    ),
    (
        "sddp.convergence.lower_bound_above_upper_bound",
        "is above the upper bound",
    ),
    (
        "sddp.setup.inflow_lag_resolution_step",
        "step from months to quarters",
    ),
    ("sddp.setup.max_active_below_forward_passes", "is less than"),
    (
        "sddp.setup.cost_scale_factor_outside_advisory_range",
        "is outside the advisory range",
    ),
    (
        "sddp.setup.anticipated_thermal_sub_stage_lead",
        "resolves to a",
    ),
    (
        "sddp.setup.post_study_delivery_without_boundary",
        "resolve a post-study",
    ),
    (
        "sddp.setup.training_enumerated_simulation_sampled",
        "exact lower bound from exhaustive",
    ),
    (
        "sddp.setup.simulation_enumerated_training_sampled",
        "weighted census simulation statistics are available",
    ),
    (
        "sddp.production.fpha_no_turbine_capacity",
        "has no turbine capacity",
    ),
    (
        "sddp.production.fpha_fit_deviation",
        "from the exact production function",
    ),
    (
        "sddp.production.evaporation_without_geometry",
        "but no geometry data",
    ),
    (
        "sddp.production.evaporation_zero_area",
        "disabling evaporation",
    ),
    (
        "sddp.solve.stage_lp_hard_generic_constraints",
        "without slack",
    ),
    (
        "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
        "has fewer scenarios",
    ),
    (
        "stochastic.sampling.fewer_windows_than_forward_passes",
        "historical sampling will repeat windows",
    ),
    (
        "stochastic.sampling.historical_library_fewer_windows_than_forward_passes",
        "windows will be reused",
    ),
    (
        "stochastic.sampling.out_of_sample_noise_method_not_implemented",
        "not implemented in the forward pass",
    ),
    (
        "stochastic.correlation.jacobi_not_converged",
        "did not converge",
    ),
    (
        "stochastic.correlation.groups_partially_resolved",
        "resolve only part of their entities",
    ),
    (
        "stochastic.tree.moment_matching_untouched_coordinates",
        "as drawn",
    ),
    (
        "stochastic.tree.moment_matching_copy_opening_count_mismatch",
        "copy a noise-group stage",
    ),
    (
        "stochastic.tree.external_scenarios_below_branching_factor",
        "raw scenarios",
    ),
    (
        "stochastic.tree.historical_windows_below_branching_factor",
        "historical windows",
    ),
    (
        "stochastic.estimation.majority_negative_observations",
        "majority negative observations",
    ),
    (
        "stochastic.estimation.constant_series",
        "has constant series",
    ),
    (
        "stochastic.estimation.near_zero_standardized_variance",
        "standardized inflow variance",
    ),
    ("io.estimation.std_ratio_diverges", "std ratio diverges"),
];

fn library_warning_args(
    code: &str,
    arg_names: &[&'static str],
) -> Vec<(&'static str, WarningValue)> {
    if code == GROUPS_CODE {
        Vec::from(groups_args(&sample_groups()[..1], 1))
    } else {
        arg_names
            .iter()
            .map(|name| (*name, WarningValue::UInt(1)))
            .collect()
    }
}

#[test]
fn pt_br_translates_every_library_warning_code() {
    let exported = [
        novomodelo_sddp::WARNING_CODES,
        novomodelo_stochastic::WARNING_CODES,
        novomodelo_io::WARNING_CODES,
    ]
    .concat();
    let exported_codes: BTreeSet<&str> = exported.iter().map(|(code, _)| *code).collect();
    let fragment_codes: BTreeSet<&str> = STOCK_FRAGMENTS.iter().map(|(code, _)| *code).collect();
    assert_eq!(
        exported.len(),
        exported_codes.len(),
        "duplicate exported code"
    );
    assert_eq!(
        STOCK_FRAGMENTS.len(),
        fragment_codes.len(),
        "duplicate fragment code"
    );
    assert_eq!(
        exported_codes, fragment_codes,
        "the fragment table and the exported code lists differ"
    );
    for (code, arg_names) in exported {
        let args = library_warning_args(code, arg_names);
        assert!(
            En.library_warning(code, &args).is_none(),
            "{code}: the English locale must leave the stock text"
        );
        let text = PtBr.library_warning(code, &args);
        assert!(text.is_some(), "{code}: no Portuguese text");
        let text = text.unwrap().to_lowercase();
        let (_, fragment) = STOCK_FRAGMENTS
            .iter()
            .find(|(fragment_code, _)| *fragment_code == code)
            .unwrap();
        assert!(
            !text.contains(fragment),
            "{code}: the Portuguese text contains the English fragment `{fragment}`"
        );
    }
}

fn assert_text_carries_args(code: &str, args: &[(&'static str, WarningValue)]) {
    let text = PtBr
        .library_warning(code, args)
        .expect("the code has a Portuguese text");
    for (name, value) in args {
        assert!(
            text.contains(&value.to_string()),
            "{code}: the text omits `{name}`: {text}"
        );
    }
}

#[test]
fn pt_br_correlation_warnings_carry_their_field_values() {
    let cases: [(&str, [(&'static str, WarningValue); 3]); 4] = [
        (
            "stochastic.correlation.jacobi_not_converged",
            [
                ("dim", WarningValue::UInt(7)),
                ("max_sweeps", WarningValue::UInt(100)),
                ("off_diagonal_norm", WarningValue::Float(0.25)),
            ],
        ),
        (
            "stochastic.estimation.majority_negative_observations",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("negative_fraction", WarningValue::Float(0.75)),
            ],
        ),
        (
            "stochastic.estimation.constant_series",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("value", WarningValue::Float(42.5)),
            ],
        ),
        (
            "stochastic.estimation.near_zero_standardized_variance",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("series_std", WarningValue::Float(0.000_125)),
            ],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}

#[test]
fn pt_br_sampling_and_tree_warnings_carry_their_field_values() {
    let cases: [(&str, [(&'static str, WarningValue); 3]); 3] = [
        (
            "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
            [
                ("entity_class", WarningValue::Text("load".to_owned())),
                ("n_scenarios", WarningValue::UInt(4_201)),
                ("forward_passes", WarningValue::UInt(6_302)),
            ],
        ),
        (
            "stochastic.tree.external_scenarios_below_branching_factor",
            [
                ("raw_scenarios", WarningValue::UInt(7_301)),
                ("branching_factor", WarningValue::UInt(8_402)),
                ("stage_id", WarningValue::Int(9_503)),
            ],
        ),
        (
            "stochastic.tree.historical_windows_below_branching_factor",
            [
                ("n_windows", WarningValue::UInt(5_101)),
                ("branching_factor", WarningValue::UInt(8_402)),
                ("stage_id", WarningValue::Int(9_503)),
            ],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}

#[test]
fn pt_br_sddp_warnings_carry_their_field_values() {
    let cases: [(&str, Vec<(&'static str, WarningValue)>); 2] = [
        (
            "sddp.solve.stage_lp_hard_generic_constraints",
            vec![
                ("stage", WarningValue::UInt(4)),
                ("scenario", WarningValue::UInt(9)),
                ("iteration", WarningValue::UInt(17)),
                ("constraints", WarningValue::Text("[3, 5]".to_owned())),
            ],
        ),
        (
            "sddp.training.fused_terminal_slice_missing",
            vec![("node", WarningValue::UInt(6))],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}

#[test]
fn pt_br_fused_slice_warning_names_the_node_number() {
    let text = PtBr
        .library_warning(
            "sddp.training.fused_terminal_slice_missing",
            &[("node", WarningValue::UInt(3))],
        )
        .expect("the code has a Portuguese text");
    assert!(
        text.contains("que atende ao predicado (nó 3)"),
        "the node prints as its number: {text}"
    );
    assert!(!text.contains("elegível"), "{text}");
}

#[test]
fn pt_br_sddp_setup_warnings_print_the_decided_wording() {
    let render = |code: &str, args: &[(&'static str, WarningValue)]| {
        PtBr.library_warning(code, args)
            .expect("the code has a Portuguese text")
    };
    let hard_constraints = render(
        "sddp.solve.stage_lp_hard_generic_constraints",
        &[
            ("stage", WarningValue::UInt(4)),
            ("scenario", WarningValue::UInt(9)),
            ("iteration", WarningValue::UInt(17)),
            ("constraints", WarningValue::Text("[3, 5]".to_owned())),
        ],
    );
    assert!(
        hard_constraints.contains("o PL inviável do estágio 4 (cenário 9, iteração 17) contém"),
        "{hard_constraints}"
    );
    assert!(
        !hard_constraints.contains("iteração 17) inviável"),
        "{hard_constraints}"
    );
    let crossing = render(
        "sddp.convergence.lower_bound_above_upper_bound",
        &[
            ("iteration", WarningValue::UInt(12)),
            ("lower_bound", WarningValue::Float(101.5)),
            ("upper_bound", WarningValue::Float(100.25)),
        ],
    );
    assert!(
        crossing.contains("por uma diferença maior que o ruído numérico"),
        "{crossing}"
    );
    assert!(!crossing.contains("por mais que"), "{crossing}");
    let floor = render(
        "sddp.lp.inert_plant_floor_override",
        &[
            ("hydro_id", WarningValue::UInt(7)),
            ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
            ("field", WarningValue::Text("min_generation_mw".to_owned())),
            ("n_stages", WarningValue::UInt(1)),
            ("first_stage_id", WarningValue::Int(5)),
        ],
    );
    assert!(
        floor.contains("em 1 estágio, a começar pelo estágio 5;"),
        "{floor}"
    );
    assert!(!floor.contains("o primeiro no estágio"), "{floor}");
    let no_capacity = render(
        "sddp.production.fpha_no_turbine_capacity",
        &[
            ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
            ("hydro_id", WarningValue::UInt(7)),
            ("max_turbined_m3s", WarningValue::Float(0.0)),
            ("max_generation_mw", WarningValue::Float(0.0)),
        ],
    );
    assert!(
        no_capacity.starts_with("a usina hidrelétrica Itaipu (id=7) solicita FPHA"),
        "{no_capacity}"
    );
    let zero_area = render(
        "sddp.production.evaporation_zero_area",
        &[
            ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
            ("hydro_id", WarningValue::UInt(7)),
        ],
    );
    assert!(
        zero_area.contains("todos os valores de area_km2 em hydro_geometry.parquet são zero"),
        "{zero_area}"
    );
    assert!(!zero_area.contains("todo area_km2"), "{zero_area}");
    let lag_step = render(
        "sddp.setup.inflow_lag_resolution_step",
        &[("stage_id", WarningValue::Int(3))],
    );
    assert!(
        lag_step.contains(
            "as defasagens de afluência passam de meses para trimestres aqui; os cortes neste \
             estágio avaliam as defasagens de afluência como em"
        ),
        "{lag_step}"
    );
    assert!(!lag_step.contains("vazão afluente"), "{lag_step}");
}

#[test]
fn pt_br_stochastic_warnings_print_the_decided_wording() {
    let jacobi = PtBr
        .library_warning(
            "stochastic.correlation.jacobi_not_converged",
            &[
                ("dim", WarningValue::UInt(7)),
                ("max_sweeps", WarningValue::UInt(100)),
                ("off_diagonal_norm", WarningValue::Float(0.25)),
            ],
        )
        .expect("the code has a Portuguese text");
    assert!(
        jacobi.contains("de Jacobi de uma matriz de dimensão 7 não convergiu"),
        "{jacobi}"
    );
    assert!(
        jacobi.contains("norma das entradas fora da diagonal: 0.25"),
        "{jacobi}"
    );
    assert!(!jacobi.contains("para a dimensão"), "{jacobi}");
    assert!(!jacobi.contains("norma fora da diagonal"), "{jacobi}");
    let groups = PtBr
        .library_warning(GROUPS_CODE, &groups_args(&sample_groups(), 2))
        .expect("the code has a Portuguese text");
    assert!(
        groups.contains("(os ids [8, 9] de load não têm ruído)"),
        "{groups}"
    );
    assert!(
        groups.contains("(o id [3] de inflow não tem ruído)"),
        "{groups}"
    );
    assert!(
        groups.contains("somente suas entidades resolvidas são correlacionadas"),
        "{groups}"
    );
    assert!(!groups.contains("id(s)"), "{groups}");
    assert!(!groups.contains("sem ruído"), "{groups}");
    assert!(!groups.contains("somente as entidades"), "{groups}");
}

#[test]
fn pt_br_boundary_policy_load_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let cases = [
        (
            reason("SeasonCycleMismatch"),
            "(ciclo do estudo: mensal, ciclo da origem: semanal)",
            "(o estudo é mensal, a origem é semanal)",
        ),
        (
            reason("HydroMissingFromBoundarySeasons"),
            "a UHE 7 tem, no estudo atual, um item de período sazonal/ordem do modelo PAR para a \
             afluência modelada, mas nenhum na origem da fronteira (a fronteira foi ajustada com \
             um conjunto diferente de processos de afluência)",
            "um item modelado de período",
        ),
        (
            reason("BoundaryStateDimensionMismatch"),
            "portanto uma dimensão do estado diferente não pode ser resolvida",
            "uma dimensão de estado diferente",
        ),
        (
            reason("BoundaryPlantsNotPriced"),
            "a política de fronteira não precifica a UHE 3, a UHE 7; ela foi treinada com um \
             conjunto diferente de usinas",
            "não precifica UHE 3, UHE 7; ela foi treinada para",
        ),
        (
            reason("StoragePlantNotPriced"),
            "a política de fronteira não precifica a UHE 7; ela foi treinada com um conjunto \
             diferente de usinas",
            "treinada para um conjunto",
        ),
        (
            reason("BoundaryLagCoefficientsMissing"),
            "de afluência para a UHE 3 na profundidade de defasagem 1, a UHE 7 na profundidade \
             de defasagem 2:",
            "de afluência para UHE 3 na profundidade de defasagem 1, UHE 7 na",
        ),
        (
            reason("NoBoundaryDate"),
            "portanto não tem uma data de fronteira que sirva de referência para carregar uma \
             política de fronteira",
            "portanto não tem data de fronteira para carregar",
        ),
        (
            PtBr.policy_load_warning(&policy_load_warning_sample("ManifestUnverifiable")),
            "não foi possível verificar a identidade dos slots, e a verificação usa apenas \
             state_dimension",
            "apenas state_dimension é conferido",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_stored_state_and_history_reasons_print_the_decided_wording() {
    let data = |name| {
        PtBr.insufficient_data_reason(&named_sample(InsufficientDataReason::samples(), name))
    };
    let unused =
        || PtBr.policy_load_warning(&policy_load_warning_sample("UnusedStoredBases::Columns"));
    let cases = [
        (
            unused(),
            "não são compatíveis com o PL atual (primeira: nó",
            "não cabem no PL atual",
        ),
        (
            unused(),
            "o seu número de linhas é igual ao número de linhas do modelo do PL mais o das suas \
             linhas de corte registradas",
            "igual às linhas do modelo do PL",
        ),
        (
            unused(),
            "todo slot registrado de linha de corte contém um corte carregado",
            "todo slot de linha de corte registrado",
        ),
        (
            data("HistoricalLibrary::NoCompleteWindow"),
            "garanta que o histórico de vazões cubra os períodos sazonais exigidos para pelo \
             menos um ano de início",
            "histórico de afluências",
        ),
        (
            data("HistoricalLibrary::NoCompleteWindow"),
            "para pelo menos um ano de início",
            "em pelo menos um ano inicial",
        ),
        (
            data("HistoricalLibrary::NonFiniteEta"),
            "estágio com id 5, usina hidrelétrica com id 12",
            "estágio de id 5",
        ),
        (
            data("HistoricalLibrary::NonFiniteEta"),
            "usina hidrelétrica com id 12",
            "usina hidrelétrica de id",
        ),
        (
            PtBr.invalid_correlation_reason(&named_sample(
                InvalidCorrelationReason::samples(),
                "Resolve::EntityInSeveralGroups",
            )),
            "a entidade com id 7 aparece em mais de um grupo de correlação",
            "a entidade de ID 7",
        ),
        (
            PtBr.diagnostic(&Diagnostic::Scenarios(named_sample(
                ScenariosDiagnostic::samples(),
                "SpillageCostNotPositive",
            ))),
            "2 UHEs afetadas, pior caso",
            "2 UHE afetadas",
        ),
        (
            PtBr::INIT_1DTOY_INFLOW_STATS_DESCRIPTION.to_string(),
            "cenários de afluência das UHEs (média",
            "afluência das UHE (",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_training_session_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let cases = [
        (
            reason("ExternalNodeClassWithoutLibrary"),
            "para a classe inflow, mas nenhuma biblioteca externa de cenários da classe inflow \
             está presente",
            "afluência",
        ),
        (
            reason("NonUniformWorkerCount"),
            "entre os processos (ranks MPI): local=2",
            "entre os processos MPI",
        ),
        (
            reason("BasisPayloadExceedsMpiCount::RootBroadcast"),
            "a carga útil do processo (rank) 0 não cabe",
            "do processo 0",
        ),
        (
            reason("BasisPayloadExceedsMpiCount::Gathered"),
            "a carga útil da base do processo (rank) 1 no nó 4",
            "base do processo 1",
        ),
        (
            reason("EnumeratedInteriorBranchingAcrossRanks"),
            "o treinamento enumerado com dois ou mais processos (ranks) exige um grafo",
            "world >= 2",
        ),
        (
            reason("EnumeratedInteriorBranchingAcrossRanks"),
            "em qualquer processo que nunca o visite, enquanto a correção do intercâmbio de \
             estados dos nós interiores não for feita",
            "até que a correção",
        ),
        (
            reason("SeveralRootNodes"),
            "uma fonte de raiz reservada para P(root→n) entre nós irmãos",
            "P(raiz→n)",
        ),
        (
            reason("VisitBoundOverflow"),
            "a rejeição é reproduzível (determinística para uma mesma semente)",
            "determinística pela semente",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_scenario_selection_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let simulation_axis = PtBr.validation_reason(&ValidationReason::Setup(
        SetupReason::EnumeratedCountExceedsU32 {
            axis: EnumeratedAxis::Simulation,
            derived: 7,
        },
    ));
    let cases = [
        (
            reason("DynamicCutSelectionUnderEnumerated"),
            "a janela de semeadura da resolução preguiçosa",
            "janela de semente",
        ),
        (
            reason("GapUnderRiskAversion"),
            "o critério de parada gap é inadmissível sob a medida de risco efetiva",
            "`gap`",
        ),
        (
            reason("GapUnderRiskAversion"),
            "admite um critério gap sob uma medida de risco uniforme",
            "`gap`",
        ),
        (
            reason("GapUnderNonuniformRisk"),
            "o critério de parada gap sob a seleção forward enumerada exige",
            "`gap`",
        ),
        (
            reason("GapUnderSampledSelection"),
            "o critério de parada gap é inadmissível sob a seleção forward amostrada",
            "`gap`",
        ),
        (
            reason("GapUnderSampledSelection"),
            "que um critério gap exige — um critério gap admite apenas",
            "`gap`",
        ),
        (
            reason("EnumeratedCountExceedsU32"),
            "a seleção enumerada de cenários do treinamento derivou 5000000000 caminhos",
            "seleção de cenários enumerada de treinamento",
        ),
        (
            simulation_axis,
            "a seleção enumerada de cenários da simulação derivou 7 caminhos",
            "seleção de cenários enumerada de simulação",
        ),
        (
            reason("InSampleClassUnderExternalNodes"),
            "— configure a classe load com seleção externa",
            "defina a classe",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_cut_cap_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let cases = [
        (
            reason("DynamicCutSetAllOverInactiveCuts"),
            "e uma resolução preguiçosa (lazy) com o método dynamic lê somente os cortes ativos",
            "resolução lazy",
        ),
        (
            reason("ResumeWithoutBindingCounters"),
            "exige os contadores de atividade na solução lidos por",
            "contadores de cortes ativos na solução",
        ),
        (
            reason("DynamicCutSelectionUnderEnumerated"),
            "nunca resolve de forma preguiçosa (lazy) e não registra a atividade na solução dos \
             cortes",
            "quais cortes ficam ativos na solução",
        ),
        (
            reason("DynamicCutSelectionUnderEnumerated"),
            "da resolução preguiçosa do forward enumerado",
            "da resolução lazy do forward enumerado",
        ),
        (
            reason("BudgetUnderDynamicCutSelection"),
            "uma resolução preguiçosa (lazy) obtém seus candidatos das linhas ativas e o dynamic \
             não executa a seleção, então uma linha removida nunca retorna",
            "passada de seleção",
        ),
        (
            reason("BudgetUnderDynamicCutSelection"),
            "uma linha removida nunca retorna",
            "linha eliminada",
        ),
        (
            reason("BudgetUnderEnumerated"),
            "não registra a atividade na solução dos cortes, então o limite removeria apenas pela \
             ordem de geração",
            "quais cortes ficam ativos na solução",
        ),
        (
            reason("BudgetUnderEnumerated"),
            "o limite removeria apenas",
            "o limite eliminaria",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_boundary_reconcile_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let cases = [
        (
            reason("SourceIntervalStartUndecodable"),
            "o slot de origem da família forward da política de fronteira (entity_id=3, \
             subindex=2) tem interval_start",
            "o slot da família forward da origem",
        ),
        (
            reason("SourceIntervalEndUndecodable"),
            "o slot de origem da família forward da política de fronteira (entity_id=3, \
             subindex=2) tem interval_end",
            "o slot da família forward da origem",
        ),
        (
            reason("SourceIntervalNonPositive"),
            "o slot de origem da família forward da política de fronteira (entity_id=3, \
             subindex=2) tem um intervalo de entrega não positivo",
            "o slot da família forward da origem",
        ),
        (
            reason("TargetIntervalStartUndecodable"),
            "o slot de destino da família forward da política de fronteira (entity_id=3, \
             subindex=2) tem interval_start",
            "o slot da família forward de destino",
        ),
        (
            reason("TargetIntervalEndUndecodable"),
            "o slot de destino da família forward da política de fronteira (entity_id=3, \
             subindex=2) tem interval_end",
            "o slot da família forward de destino",
        ),
        (
            reason("LagReferenceDateDiffers"),
            "referencia um passado diferente daquele do estudo atual: fronteira 2024-12-01, \
             atual 2025-01-01",
            "diferente do estudo atual",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_loop_parameter_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let non_finite = PtBr.validation_reason(&ValidationReason::Setup(
        SetupReason::GenericCoefficients(ResolvedGenericCoefficientsError::NonFinite {
            constraint_id: 500,
            constraint_name: "ramp".to_owned(),
            location: NonFiniteLocation::EndpointShift,
            value: f64::INFINITY,
            stage_id: 4,
            block: 1,
        }),
    ));
    let cases = [
        (
            reason("BoundStallingToleranceInvalid"),
            "exige que tolerance seja finito e >= 0; recebido -0.5",
            "seja finita",
        ),
        (
            reason("ViolationToleranceBelowSolverTolerance"),
            "deve ser no mínimo igual à tolerância de viabilidade primal do perfil do solver da \
             fase backward (0.000001); aumente-o, ou omita-o para usar a tolerância do solver \
             de cada fase",
            "deve ser pelo menos a tolerância",
        ),
        (
            non_finite,
            "o deslocamento do extremo resulta no valor não finito",
            "extremidade",
        ),
        (
            reason("GapToleranceMissing"),
            "exige que pelo menos um dos campos tolerance / relative_tolerance esteja presente",
            "ao menos um",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_production_model_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.validation_reason(&validation_reason_sample(name));
    let cases = [
        (
            reason("NoPositiveTurbinedCoefficient"),
            "UHE Furnas (id=3), estágio 5: nenhum hiperplano tem gamma_q > 0",
            "a UHE Furnas",
        ),
        (
            reason("TurbinedCoefficientNegative"),
            "UHE Furnas (id=3), plano 2, estágio 5: gamma_q deve ser >= 0",
            "a UHE Furnas",
        ),
        (
            reason("CorrectionFactorOutOfRange"),
            "UHE Furnas (id=3), plano 2, estágio 5: kappa deve estar em (0, 1]",
            "a UHE Furnas",
        ),
        (
            reason("SlopeNotFinite"),
            "UHE Furnas (id=3), estágio 5: o volume_slope_m3s_per_hm3 calculado",
            "a UHE Furnas",
        ),
        (
            reason("InterceptNotFinite"),
            "UHE Furnas (id=3), estágio 5: o intercept_m3s calculado",
            "a UHE Furnas",
        ),
        (
            reason("FphaFitting::TailraceGap"),
            "deixam uma lacuna ou sobreposição na junção entre segmentos: o \
             outflow_max=1000 anterior",
            "na fronteira",
        ),
        (
            reason("ComputedPrerequisiteMissing"),
            "O ajuste da FPHA com source: \"computed\" exige tailrace, hydraulic_losses, \
             efficiency e dados de geometria do reservatório.",
            "O ajuste calculado da FPHA",
        ),
        (
            reason("EnergyConversion::FphaMissingEquivalentProductivity"),
            "não é possível derivar ρ_eq da UHE Furnas (id=5), com modelo FPHA, para o estágio 2:",
            "a UHE FPHA Furnas",
        ),
        (
            reason("FphaFitting::EmptyFittingWindow"),
            "a janela de ajuste fica vazia depois de resolvida: v_min=100 >= v_max=50",
            "é vazia após a resolução",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_plane_reduction_and_risk_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.schema_reason(&schema_reason_sample(name));
    let cases = [
        (
            reason("AngleToleranceOutOfRange"),
            "tolerance_deg do método \"angle\" deve ser finito e estar em [0, 90]; recebido",
            "a tolerância de ângulo (tolerance_deg)",
        ),
        (
            reason("DistanceToleranceInvalid"),
            "tolerance_pct do método \"distance\" deve ser finito e >= 0; recebido",
            "a tolerância de distância (tolerance_pct)",
        ),
        (
            reason("DistanceSamplesZero"),
            "n_samples do método \"distance\" deve ser >= 1; recebido",
            "n_samples da tolerância de distância",
        ),
        (
            reason("UnknownRiskMeasure"),
            "medida de risco 'cvar' não reconhecida; esperado",
            "texto de medida de risco",
        ),
        (
            reason("ReferenceVolumeNeither"),
            "exatamente um entre volume_hm3 e percentile",
            "exatamente um de volume_hm3 ou percentile",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_scenario_and_stage_count_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.schema_reason(&schema_reason_sample(name));
    let beyond_i32 =
        PtBr.schema_reason(&SchemaReason::Stages(StagesReason::PostStudyIdOutOfOrder {
            start_date: date(2025, 1, 1),
            id: 13,
            expected: None,
        }));
    let cases = [
        (
            reason("StageCountMismatch"),
            "incompatibilidade no número de estágios: esperado 3, encontrado 2",
            "contagem de estágios",
        ),
        (
            reason("OpeningCountMismatch"),
            "incompatibilidade no número de aberturas do estágio 1: declarado 2, encontrado 3",
            "contagem de aberturas no estágio",
        ),
        (
            reason("OpeningCountOverflow"),
            "o número de aberturas (4294967296) excede u32::MAX",
            "a contagem de aberturas",
        ),
        (
            PtBr.validation_reason(&validation_reason_sample(
                "EnergyConversion::DimensionMismatch",
            )),
            "incompatibilidade de dimensão na conversão de energia",
            "incompatibilidade de dimensões",
        ),
        (
            reason("SeasonIdRequired"),
            "um season_map com vários níveis de resolução não pode ser resolvido",
            "multirresolução",
        ),
        (
            reason("LagBelowOne"),
            "lag deve ser >= 1 (contado a partir de 1); recebido 0",
            "(base 1)",
        ),
        (
            reason("NegativeScenarioId"),
            "scenario_id deve ser >= 0 (contado a partir de 0); recebido -1",
            "(base 0)",
        ),
        (
            reason("SeasonsOverlap"),
            "se sobrepõem dentro de um mesmo nível de resolução",
            "dentro de um nível de resolução",
        ),
        (
            beyond_i32,
            "o esperado é um id além do limite de i32",
            "um id além de i32",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_energy_conversion_reasons_print_the_decided_wording() {
    let conversion = |name: &str| {
        PtBr.validation_reason(&validation_reason_sample(&format!(
            "EnergyConversion::{name}"
        )))
    };
    let schema = |name| PtBr.schema_reason(&schema_reason_sample(name));
    let cases = [
        (
            conversion("InvalidStorageRange"),
            "a UHE 5 tem faixa de armazenamento inválida: max_storage_hm3=50 < \
             min_storage_hm3=100",
            "(id=5)",
        ),
        (
            conversion("NegativeMaxTurbined"),
            "UHE 5: max_turbined_m3s deve ser >= 0; recebido -1.5",
            "a UHE 5: max_turbined_m3s",
        ),
        (
            conversion("NonPositiveEquivalentHead"),
            "a UHE 5 tem queda equivalente não positiva h_eq=-2.5",
            "(id=5)",
        ),
        (
            conversion("NonPositiveMeanEquivalentHead"),
            "a UHE 5 tem queda equivalente média não positiva na faixa útil, h_mean=-2.5; corrija",
            "(id=5)",
        ),
        (
            conversion("ForebayTableInvalid"),
            "UHE 5: falha ao construir a tabela de nível de montante: volumes must be strictly \
             increasing",
            "a UHE 5: falha",
        ),
        (
            conversion("DanglingDownstream"),
            "a UHE 5 aponta para a UHE 9, que não está na lista de UHEs",
            "(id=",
        ),
        (
            schema("TailraceOutflowBoundsInverted"),
            "o limite superior deve ser >= o limite inferior; recebido outflow_max_m3s=500 < \
             outflow_min_m3s=1000",
            "maior ou igual",
        ),
        (
            schema("RetiredColumn"),
            "ela é derivada dos coeficientes AR na carga de dados; remova a coluna",
            "no carregamento",
        ),
        (
            schema("ScalarParameterCannotRead"),
            "lê a capacidade de uma usina, que um parâmetro escalar não pode ler",
            "a capacidade da usina",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_expression_and_hydro_schema_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.schema_reason(&schema_reason_sample(name));
    let parameter_cycle = PtBr.schema_reason(&SchemaReason::Common(Box::new(
        CommonReason::ReferenceCycle {
            kind: CycleKind::ExpressionParameter,
            path: ["x", "y", "x"].map(str::to_owned).to_vec(),
        },
    )));
    let moved = PtBr.schema_reason(&SchemaReason::Column(ColumnReason::RetiredColumn {
        name: "reference_volume_hm3".to_owned(),
        instruction: RetiredColumnInstruction::ReferenceVolumeMoved,
    }));
    let cases = [
        (
            moved,
            "não é mais lida; em vez disso, declare reference_volume em \
             system/hydro_production_models.json",
            "em seu lugar",
        ),
        (
            reason("ReferenceCycle"),
            "ciclo de referências entre expressões nomeadas detectado: a -> b -> a",
            "ciclo de referências de expressões",
        ),
        (
            parameter_cycle,
            "ciclo de referências entre parâmetros escalares do tipo \"expression\" detectado: \
             x -> y -> x",
            "referências de parâmetros",
        ),
        (
            PtBr.validation_reason(&validation_reason_sample(
                "ResolvedParameters::ExpressionCycle",
            )),
            "os parâmetros de expressão formam um ciclo de referências ou dependem de um: 'a', 'b'",
            "formam ou dependem de um ciclo",
        ),
        (
            reason("NestingTooDeep"),
            "a expressão tem mais de 256 níveis de aninhamento",
            "aninha mais de",
        ),
        (
            reason("PairFormNotAccepted"),
            "identifica uma linha pelos seus barramentos de extremidade e só é aceita em",
            "endereça uma linha",
        ),
        (
            reason("NamedReferenceTooLarge"),
            "a referência à expressão nomeada \"@",
            "referência de expressão nomeada",
        ),
        (
            reason("InfluenceListedTwice"),
            "a UHE 3 está listada mais de uma vez em outflow_influences",
            "UHE 3 listada",
        ),
        (
            reason("InfluenceListsItself"),
            "a vazão defluente da própria UHE é definida por own_outflow_factor, e não por ela \
             listar a si mesma",
            "defluente própria",
        ),
        (
            reason("SecondRelationalOperator"),
            "um intervalo com dois operadores relacionais na mesma expressão não é suportado — \
             divida em duas restrições",
            "intervalo relacional duplo",
        ),
        (
            reason("MissingColumn"),
            "coluna obrigatória \"hydro_id\" ausente",
            "coluna obrigatória ausente",
        ),
        (
            reason("NameHasOuterWhitespace"),
            "o nome não pode ter espaços em branco no início ou no fim",
            "ter espaços no início",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_policy_path_and_stage_resolve_reasons_print_the_decided_wording() {
    let reason = |name| PtBr.schema_reason(&schema_reason_sample(name));
    let cases = [
        (
            reason("PolicyPathCoversOutputDir"),
            "\"..\" indica o diretório de saída ou um de seus ancestrais",
            "nomeia o diretório",
        ),
        (
            reason("PolicyPathInWrittenDir"),
            "\"simulation\" indica simulation, que contém arquivos que uma execução grava",
            "nomeia simulation",
        ),
        (
            reason("PolicyPathInWrittenDir"),
            "escolha um diretório que não o indique nem o contenha, como \"./policy\"",
            "não o nomeie",
        ),
        (
            reason("StageResolve"),
            "stage_id 5 não corresponde a nenhum estágio declarado do estudo; ids declarados de \
             estágio do estudo: [0, 1]",
            "estágio do estudo declarado",
        ),
    ];
    for (text, wanted, replaced) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains(replaced), "`{replaced}` in {text}");
    }
}

#[test]
fn pt_br_delegates_only_number_formatting() {
    for (file, source) in PT_BR_SOURCES {
        let mut in_number_text = false;
        for (index, line) in source.lines().enumerate() {
            if line == "impl NumberText for PtBr {" {
                in_number_text = true;
            } else if line == "}" {
                in_number_text = false;
            } else if !in_number_text {
                assert!(
                    !line.contains("En.") && !line.contains("En::"),
                    "{file}:{}: delegation to En outside `impl NumberText for PtBr`",
                    index + 1
                );
            }
        }
    }
}

fn locate(location: &EntityLocator) -> String {
    PtBr.entity(Some(location), None)
        .expect("a located finding has an entity")
}

#[test]
fn pt_br_locators_translate_prose_and_keep_identifiers() {
    let unit_group = locate(&EntityLocator::UnitGroup {
        hydro_id: 5,
        unit_group_id: 2,
    });
    let data_read = locate(&EntityLocator::DataRead {
        constraint_id: Some(7),
        kind: DataReadKind::BusLoadValue,
        id: 3,
    });
    for text in [&unit_group, &data_read] {
        assert!(!text.contains("unit group"), "{text}");
        assert!(!text.contains("data term"), "{text}");
    }
    let term = locate(&EntityLocator::ConstraintTerm {
        constraint_id: 7,
        term_index: 2,
    });
    assert!(term.starts_with("restrição genérica 7"), "{term}");
}

#[cfg(feature = "pt-br")]
#[test]
fn pt_br_renders_the_named_and_structural_locators() {
    let table = [
        (
            EntityLocator::NamedEntity {
                entity_type: "Hydro",
                name: "Furnas".into(),
                id: 3,
            },
            "UHE Furnas (id=3)",
        ),
        (
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: false,
            },
            "grupo de correlação sul",
        ),
        (
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: true,
            },
            "grupo de correlação 'sul'",
        ),
        (
            EntityLocator::CorrelationProfileGroup {
                group: "g1".into(),
                profile: "wet".into(),
            },
            "grupo 'g1' do perfil 'wet'",
        ),
        (
            EntityLocator::ScenarioTransition {
                source_id: 1,
                target_id: 2,
            },
            "transição 1->2",
        ),
        (
            EntityLocator::ExternalScenarioEntity {
                class: "inflow",
                entity_id: 4,
                stage_id: 2,
            },
            "entidade 4 de inflow no estágio 2",
        ),
        (
            EntityLocator::CorrelationEntity {
                entity_type: "wind".into(),
                id: 7,
            },
            "entidade de correlação (wind, 7)",
        ),
        (
            EntityLocator::Entity {
                entity_type: "stage",
                id: 3,
            },
            "estágio 3",
        ),
        (
            EntityLocator::Entity {
                entity_type: "node",
                id: 4,
            },
            "nó 4",
        ),
    ];
    for (location, text) in table {
        assert_eq!(locate(&location), text);
    }
}

#[cfg(feature = "pt-br")]
#[test]
fn pt_br_entity_head_renders_the_entry_locator() {
    let hydro = || named_sample(HydroDiagnostic::samples(), "StorageBoundsInverted");
    let mut ctx = ValidationContext::new();
    ctx.record_at(
        "system/hydros.json",
        EntityLocator::Entity {
            entity_type: "Hydro",
            id: 0,
        },
        hydro(),
    );
    ctx.record_at(
        "system/seasons.json",
        EntityLocator::Season { id: 2 },
        named_sample(SeasonDiagnostic::samples(), "SeasonDurationSpread"),
    );
    ctx.record_at(
        "system/hydros.json",
        EntityLocator::NamedEntity {
            entity_type: "Hydro",
            name: "Furnas".into(),
            id: 3,
        },
        hydro(),
    );
    ctx.record_at(
        "stages.json",
        EntityLocator::Entity {
            entity_type: "node",
            id: 4,
        },
        named_sample(StagesDiagnostic::samples(), "NodeStageNotDeclared"),
    );
    ctx.record(
        "system/thermals.json",
        Some("thermals[id=3].min_generation"),
        named_sample(ThermalDiagnostic::samples(), "GenerationBoundsInverted"),
    );
    let Err(LoadError::ConstraintError {
        reason: ConstraintReason::Findings(entries),
    }) = ctx.into_result()
    else {
        unreachable!("error findings fail the context");
    };

    let lines: Vec<String> = entries
        .iter()
        .map(|entry| {
            entry.line_at(
                PtBr.entity(entry.locator(), entry.entity.as_deref())
                    .as_deref(),
                PtBr.diagnostic(entry.diagnostic()),
            )
        })
        .collect();
    assert!(
        lines[0].contains("(UHE 0)") && !lines[0].contains("Hydro 0"),
        "{}",
        lines[0]
    );
    assert!(lines[1].contains("(período sazonal 2)"), "{}", lines[1]);
    assert!(lines[2].contains("(UHE Furnas (id=3))"), "{}", lines[2]);
    assert!(lines[3].contains("(nó 4)"), "{}", lines[3]);
    assert!(
        lines[4].contains("(thermals[id=3].min_generation)"),
        "{}",
        lines[4]
    );

    let recorded: Vec<Option<&str>> = entries.iter().map(|e| e.entity.as_deref()).collect();
    assert_eq!(
        recorded,
        [
            Some("Hydro 0"),
            Some("Season 2"),
            Some("Hydro Furnas (id=3)"),
            Some("node 4"),
            Some("thermals[id=3].min_generation"),
        ]
    );
    for entry in &entries {
        assert_eq!(
            En.entity(entry.locator(), entry.entity.as_deref()),
            entry.entity
        );
    }

    let findings = PtBr.constraint_reason(&ConstraintReason::Findings(vec![entries[0].clone()]));
    assert!(
        findings.contains("(UHE 0)") && !findings.contains("Hydro 0"),
        "{findings}"
    );
}

#[test]
fn pt_br_entity_type_table_maps_every_library_label() {
    const SOURCES: [&str; 16] = [
        include_str!("../../novomodelo-io/src/validation/dimensional.rs"),
        include_str!("../../novomodelo-io/src/validation/mod.rs"),
        include_str!("../../novomodelo-io/src/validation/referential.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/correlation.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/hydro.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/inflow_seeding.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/pumping.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/scenarios.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/season.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/sobol.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/stages.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/thermal.rs"),
        include_str!("../../novomodelo-io/src/validation/semantic/travel_time.rs"),
        include_str!("../../novomodelo-core/src/system/validate.rs"),
        include_str!("../../novomodelo-core/src/system/builder.rs"),
        include_str!("../../novomodelo-core/src/system/mod.rs"),
    ];
    const LABEL_FIELDS: [&str; 5] = [
        "entity_type: \"",
        "source_entity_type: \"",
        "expected_type: \"",
        "target_entity: \"",
        "entity: \"",
    ];
    const PRECEDES_EXIT: &str = "check_entry_precedes_exit(";
    let mut labels = BTreeSet::new();
    for source in SOURCES {
        let production = source
            .split_once("#[cfg(test)]")
            .map_or(source, |(head, _)| head);
        for field in LABEL_FIELDS {
            for (at, _) in production.match_indices(field) {
                let rest = &production[at + field.len()..];
                if let Some(end) = rest.find('"') {
                    labels.insert(&rest[..end]);
                }
            }
        }
        for (at, _) in production.match_indices(PRECEDES_EXIT) {
            let mut arguments = production[at + PRECEDES_EXIT.len()..].split('"');
            if arguments
                .next()
                .is_some_and(|before| before.trim().is_empty())
            {
                labels.extend(arguments.nth(2));
            }
        }
    }
    let has_row = |label: &'static str| {
        PtBr.core_validation_error(&ValidationError::DuplicateId {
            entity_type: label,
            id: EntityId(1),
        }) != format!("id de {label} duplicado: 1")
    };
    for label in &labels {
        if label.starts_with(|c: char| c.is_ascii_uppercase()) {
            assert!(
                has_row(label),
                "{label} has no row in the entity-type table"
            );
        }
    }
    for label in ["hydro", "thermal", "stage", "node"] {
        assert!(
            has_row(label),
            "{label} has no row in the entity-type table"
        );
    }
    assert!(labels.len() >= 9, "{labels:?}");
}

#[test]
fn pt_br_entity_type_labels_translate_locators_and_references() {
    assert_eq!(
        locate(&EntityLocator::Entity {
            entity_type: "Bus",
            id: 3
        }),
        "barramento 3"
    );
    assert_eq!(
        locate(&EntityLocator::UnitGroup {
            hydro_id: 5,
            unit_group_id: 2
        }),
        "grupo de unidades geradoras 2 da UHE 5"
    );
    assert_eq!(
        locate(&EntityLocator::ConstraintTerm {
            constraint_id: 7,
            term_index: 2
        }),
        "restrição genérica 7 termo[2]"
    );
    assert_eq!(
        locate(&EntityLocator::CorrelationEntity {
            entity_type: "inflow".into(),
            id: 3
        }),
        "entidade de correlação (inflow, 3)"
    );
    assert_eq!(
        locate(&EntityLocator::BoundaryPlant {
            collection: "hydros",
            key: "hydro_id",
            id: 3
        }),
        "hydros[hydro_id=3]"
    );
    let undeclared = PtBr.diagnostic(&Diagnostic::Referential(
        ReferentialDiagnostic::UndeclaredEntity {
            location: EntityLocator::Entity {
                entity_type: "Line",
                id: 1,
            },
            target_entity: "Bus",
            id: 99,
            field: "source_bus_id",
        },
    ));
    assert!(
        undeclared
            .contains("referencia, pelo campo 'source_bus_id', o barramento 99, que não existe"),
        "{undeclared}"
    );
    let stub = PtBr.diagnostic(&Diagnostic::Referential(
        ReferentialDiagnostic::UndeclaredStubContract {
            constraint_id: 7,
            term_index: 2,
            contract_id: 4,
        },
    ));
    assert!(
        stub.contains("referencia o contrato de energia 4, que é uma entidade fictícia"),
        "{stub}"
    );
    assert_eq!(
        PtBr.core_validation_error(&ValidationError::DuplicateId {
            entity_type: "Thermal",
            id: EntityId(4)
        }),
        "id de UTE duplicado: 4"
    );
    assert_eq!(
        PtBr.core_validation_error(&ValidationError::DuplicateId {
            entity_type: "Widget",
            id: EntityId(4)
        }),
        "id de Widget duplicado: 4"
    );
    assert_eq!(
        PtBr.core_validation_error(&ValidationError::InvalidReference {
            source_entity_type: "Line",
            source_id: EntityId(1),
            field_name: "source_bus_id",
            referenced_id: EntityId(9),
            expected_type: "Bus"
        }),
        "linha 1 tem referência inválida no campo 'source_bus_id': não existe barramento com id 9"
    );
}

const ENGLISH_TYPE_LABELS: &[&str] = &[
    "Hydro",
    "Thermal",
    "Bus",
    "Line",
    "Contract",
    "EnergyContract",
    "Pumping",
    "PumpingStation",
    "NonControllableSource",
    "GenericConstraint",
    "CorrelationEntity",
    "Stage",
    "CorrelationGroup",
];

const TYPE_LABEL_ALLOWED: &[(&str, &str, &str)] = &[];

fn english_type_label_at(text: &str, label: &str) -> Option<usize> {
    text.match_indices(label).map(|(at, _)| at).find(|&at| {
        let before = text[..at].chars().next_back();
        let after = text[at + label.len()..].strip_prefix(' ');
        before.is_none_or(|c| !(c.is_alphanumeric() || c == '_' || c == ':'))
            && after.is_some_and(|rest| {
                if label == "CorrelationGroup" {
                    rest.starts_with(|c: char| c == '\'' || c.is_ascii_alphabetic())
                } else {
                    rest.starts_with(|c: char| c.is_ascii_digit())
                }
            })
    })
}

fn entity_locator_samples() -> Vec<(String, EntityLocator)> {
    let variants = [
        (
            "Row",
            EntityLocator::Row {
                row_type: "HydroBoundsRow",
                index: 3,
            },
        ),
        ("Season", EntityLocator::Season { id: 2 }),
        (
            "UnitGroup",
            EntityLocator::UnitGroup {
                hydro_id: 5,
                unit_group_id: 2,
            },
        ),
        (
            "CorrelationEntity",
            EntityLocator::CorrelationEntity {
                entity_type: "inflow".into(),
                id: 3,
            },
        ),
        (
            "BoundaryPlant",
            EntityLocator::BoundaryPlant {
                collection: "hydros",
                key: "hydro_id",
                id: 3,
            },
        ),
        (
            "ConstraintTerm",
            EntityLocator::ConstraintTerm {
                constraint_id: 7,
                term_index: 2,
            },
        ),
        (
            "DataRead",
            EntityLocator::DataRead {
                constraint_id: Some(7),
                kind: DataReadKind::BusLoadValue,
                id: 3,
            },
        ),
        (
            "DataRead(WithoutConstraint)",
            EntityLocator::DataRead {
                constraint_id: None,
                kind: DataReadKind::HydroAvailability,
                id: 3,
            },
        ),
        (
            "NamedEntity",
            EntityLocator::NamedEntity {
                entity_type: "Hydro",
                name: "Furnas".into(),
                id: 3,
            },
        ),
        (
            "CorrelationGroup(Quoted)",
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: true,
            },
        ),
        (
            "CorrelationGroup",
            EntityLocator::CorrelationGroup {
                name: "sul".into(),
                quoted: false,
            },
        ),
        (
            "CorrelationProfileGroup",
            EntityLocator::CorrelationProfileGroup {
                group: "sul".into(),
                profile: "seca".into(),
            },
        ),
        (
            "ScenarioTransition",
            EntityLocator::ScenarioTransition {
                source_id: 1,
                target_id: 2,
            },
        ),
        (
            "ExternalScenarioEntity",
            EntityLocator::ExternalScenarioEntity {
                class: "inflow",
                entity_id: 3,
                stage_id: 4,
            },
        ),
    ];
    let typed = ENTITY_TYPES.iter().map(|&(label, ..)| {
        (
            format!("Entity({label})"),
            EntityLocator::Entity {
                entity_type: label,
                id: 1,
            },
        )
    });
    variants
        .into_iter()
        .map(|(name, locator)| (name.to_owned(), locator))
        .chain(typed)
        .collect()
}

fn text_or_none(text: Option<String>) -> String {
    text.unwrap_or_else(|| "(none)".to_owned())
}

fn entity_and_warning_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let warnings = |codes: &[(&str, &[&'static str])]| {
        registry_cases(
            codes
                .iter()
                .map(|&(code, arg_names)| (code, (code, library_warning_args(code, arg_names))))
                .collect(),
            |(code, args)| text_or_none(En.library_warning(code, args)),
            |(code, args)| text_or_none(PtBr.library_warning(code, args)),
        )
    };
    vec![
        (
            "locator".to_owned(),
            registry_cases(
                entity_locator_samples(),
                |locator| text_or_none(En.entity(Some(locator), None)),
                |locator| text_or_none(PtBr.entity(Some(locator), None)),
            ),
        ),
        (
            "sddp-warnings".to_owned(),
            warnings(novomodelo_sddp::WARNING_CODES),
        ),
        (
            "stochastic-warnings".to_owned(),
            warnings(novomodelo_stochastic::WARNING_CODES),
        ),
        (
            "io-warnings".to_owned(),
            warnings(novomodelo_io::WARNING_CODES),
        ),
        ("extra".to_owned(), extra_entity_and_warning_cases()),
    ]
}

// RATIONALE: a flat table of independent sample values; splitting it would only move literals.
#[allow(clippy::too_many_lines)]
fn extra_entity_and_warning_cases() -> Vec<Case> {
    let mut cases = registry_cases(
        vec![
            (
                "UnitGroup hydro_id=5 unit_group_id=2",
                EntityLocator::UnitGroup {
                    hydro_id: 5,
                    unit_group_id: 2,
                },
            ),
            (
                "DataRead constraint_id=Some(7) kind=BusLoadValue id=3",
                EntityLocator::DataRead {
                    constraint_id: Some(7),
                    kind: DataReadKind::BusLoadValue,
                    id: 3,
                },
            ),
            (
                "ConstraintTerm constraint_id=7 term_index=2",
                EntityLocator::ConstraintTerm {
                    constraint_id: 7,
                    term_index: 2,
                },
            ),
            (
                "Entity entity_type=Bus id=3",
                EntityLocator::Entity {
                    entity_type: "Bus",
                    id: 3,
                },
            ),
            (
                "CorrelationEntity entity_type=inflow id=3",
                EntityLocator::CorrelationEntity {
                    entity_type: "inflow".into(),
                    id: 3,
                },
            ),
            (
                "BoundaryPlant collection=hydros key=hydro_id id=3",
                EntityLocator::BoundaryPlant {
                    collection: "hydros",
                    key: "hydro_id",
                    id: 3,
                },
            ),
            (
                "NamedEntity entity_type=Hydro name=Furnas id=3",
                EntityLocator::NamedEntity {
                    entity_type: "Hydro",
                    name: "Furnas".into(),
                    id: 3,
                },
            ),
            (
                "CorrelationGroup name=sul quoted=false",
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: false,
                },
            ),
            (
                "CorrelationGroup name=sul quoted=true",
                EntityLocator::CorrelationGroup {
                    name: "sul".into(),
                    quoted: true,
                },
            ),
            (
                "CorrelationProfileGroup group=g1 profile=wet",
                EntityLocator::CorrelationProfileGroup {
                    group: "g1".into(),
                    profile: "wet".into(),
                },
            ),
            (
                "ScenarioTransition source_id=1 target_id=2",
                EntityLocator::ScenarioTransition {
                    source_id: 1,
                    target_id: 2,
                },
            ),
            (
                "ExternalScenarioEntity class=inflow entity_id=4 stage_id=2",
                EntityLocator::ExternalScenarioEntity {
                    class: "inflow",
                    entity_id: 4,
                    stage_id: 2,
                },
            ),
            (
                "CorrelationEntity entity_type=wind id=7",
                EntityLocator::CorrelationEntity {
                    entity_type: "wind".into(),
                    id: 7,
                },
            ),
            (
                "Entity entity_type=stage id=3",
                EntityLocator::Entity {
                    entity_type: "stage",
                    id: 3,
                },
            ),
            (
                "Entity entity_type=node id=4",
                EntityLocator::Entity {
                    entity_type: "node",
                    id: 4,
                },
            ),
        ],
        |locator| text_or_none(En.entity(Some(locator), None)),
        |locator| text_or_none(PtBr.entity(Some(locator), None)),
    );
    cases.extend(registry_cases(
        vec![
            (
                "referential.UndeclaredEntity location=Entity entity_type=Line id=1 \
                 target_entity=Bus id=99 field=source_bus_id",
                Diagnostic::Referential(ReferentialDiagnostic::UndeclaredEntity {
                    location: EntityLocator::Entity {
                        entity_type: "Line",
                        id: 1,
                    },
                    target_entity: "Bus",
                    id: 99,
                    field: "source_bus_id",
                }),
            ),
            (
                "referential.UndeclaredStubContract constraint_id=7 term_index=2 contract_id=4",
                Diagnostic::Referential(ReferentialDiagnostic::UndeclaredStubContract {
                    constraint_id: 7,
                    term_index: 2,
                    contract_id: 4,
                }),
            ),
        ],
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "core_validation_error.DuplicateId entity_type=Thermal id=4",
                ValidationError::DuplicateId {
                    entity_type: "Thermal",
                    id: EntityId(4),
                },
            ),
            (
                "core_validation_error.DuplicateId entity_type=Widget id=4",
                ValidationError::DuplicateId {
                    entity_type: "Widget",
                    id: EntityId(4),
                },
            ),
            (
                "core_validation_error.InvalidReference source_entity_type=Line source_id=1 \
                 field_name=source_bus_id referenced_id=9 expected_type=Bus",
                ValidationError::InvalidReference {
                    source_entity_type: "Line",
                    source_id: EntityId(1),
                    field_name: "source_bus_id",
                    referenced_id: EntityId(9),
                    expected_type: "Bus",
                },
            ),
        ],
        |error| En.core_validation_error(error),
        |error| PtBr.core_validation_error(error),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "library_warning stochastic.sampling.out_of_sample_noise_method_not_implemented \
                 class=inflow count=2 methods=selective,historical_residuals stage_ids=[3, 4]",
                (
                    NOISE_METHOD_CODE,
                    Vec::from(noise_method_args(
                        "selective,historical_residuals",
                        2,
                        "[3, 4]",
                    )),
                ),
            ),
            (
                "library_warning stochastic.correlation.groups_partially_resolved \
                 groups=south_loads,north count=2",
                (GROUPS_CODE, Vec::from(groups_args(&sample_groups(), 2))),
            ),
            (
                "library_warning sddp.training.fused_terminal_slice_missing node=3",
                (
                    "sddp.training.fused_terminal_slice_missing",
                    vec![("node", WarningValue::UInt(3))],
                ),
            ),
            (
                "library_warning sddp.solve.stage_lp_hard_generic_constraints stage=4 \
                 scenario=9 iteration=17 constraints=[3, 5]",
                (
                    "sddp.solve.stage_lp_hard_generic_constraints",
                    vec![
                        ("stage", WarningValue::UInt(4)),
                        ("scenario", WarningValue::UInt(9)),
                        ("iteration", WarningValue::UInt(17)),
                        ("constraints", WarningValue::Text("[3, 5]".to_owned())),
                    ],
                ),
            ),
            (
                "library_warning sddp.convergence.lower_bound_above_upper_bound iteration=12 \
                 lower_bound=101.5 upper_bound=100.25",
                (
                    "sddp.convergence.lower_bound_above_upper_bound",
                    vec![
                        ("iteration", WarningValue::UInt(12)),
                        ("lower_bound", WarningValue::Float(101.5)),
                        ("upper_bound", WarningValue::Float(100.25)),
                    ],
                ),
            ),
            (
                "library_warning sddp.lp.inert_plant_floor_override hydro_id=7 hydro_name=Itaipu \
                 field=min_generation_mw n_stages=1 first_stage_id=5",
                (
                    "sddp.lp.inert_plant_floor_override",
                    vec![
                        ("hydro_id", WarningValue::UInt(7)),
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("field", WarningValue::Text("min_generation_mw".to_owned())),
                        ("n_stages", WarningValue::UInt(1)),
                        ("first_stage_id", WarningValue::Int(5)),
                    ],
                ),
            ),
            (
                "library_warning sddp.production.fpha_no_turbine_capacity hydro_name=Itaipu \
                 hydro_id=7 max_turbined_m3s=0.0 max_generation_mw=0.0",
                (
                    "sddp.production.fpha_no_turbine_capacity",
                    vec![
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("hydro_id", WarningValue::UInt(7)),
                        ("max_turbined_m3s", WarningValue::Float(0.0)),
                        ("max_generation_mw", WarningValue::Float(0.0)),
                    ],
                ),
            ),
            (
                "library_warning sddp.production.evaporation_zero_area hydro_name=Itaipu \
                 hydro_id=7",
                (
                    "sddp.production.evaporation_zero_area",
                    vec![
                        ("hydro_name", WarningValue::Text("Itaipu".to_owned())),
                        ("hydro_id", WarningValue::UInt(7)),
                    ],
                ),
            ),
            (
                "library_warning sddp.setup.inflow_lag_resolution_step stage_id=3",
                (
                    "sddp.setup.inflow_lag_resolution_step",
                    vec![("stage_id", WarningValue::Int(3))],
                ),
            ),
            (
                "library_warning stochastic.correlation.jacobi_not_converged dim=7 \
                 max_sweeps=100 off_diagonal_norm=0.25",
                (
                    "stochastic.correlation.jacobi_not_converged",
                    vec![
                        ("dim", WarningValue::UInt(7)),
                        ("max_sweeps", WarningValue::UInt(100)),
                        ("off_diagonal_norm", WarningValue::Float(0.25)),
                    ],
                ),
            ),
        ],
        |(code, args)| text_or_none(En.library_warning(code, args)),
        |(code, args)| text_or_none(PtBr.library_warning(code, args)),
    ));
    cases
}

#[test]
fn entity_and_warning_samples_match_golden() {
    assert_area_golden(
        "unit/entity-and-warning-samples.txt",
        &entity_and_warning_sample_blocks(),
    );
}

fn library_error_sample_blocks() -> Vec<(String, Vec<Case>)> {
    vec![
        (
            "load-error".to_owned(),
            registry_cases(
                load_error_samples(),
                |e| En.load_error(e),
                |e| PtBr.load_error(e),
            ),
        ),
        (
            "output-error".to_owned(),
            registry_cases(
                output_error_samples(),
                |e| En.output_error(e),
                |e| PtBr.output_error(e),
            ),
        ),
        (
            "comm-error".to_owned(),
            registry_cases(
                comm_error_samples(),
                |e| En.comm_error(e),
                |e| PtBr.comm_error(e),
            ),
        ),
        (
            "backend-error".to_owned(),
            registry_cases(
                backend_error_samples(),
                |e| En.backend_error(e),
                |e| PtBr.backend_error(e),
            ),
        ),
        (
            "sddp-error".to_owned(),
            registry_cases(
                sddp_error_samples(),
                |e| En.sddp_error(e),
                |e| PtBr.sddp_error(e),
            ),
        ),
        (
            "simulation-error".to_owned(),
            registry_cases(
                simulation_error_samples(),
                |e| En.simulation_error(e),
                |e| PtBr.simulation_error(e),
            ),
        ),
        (
            "stochastic-error".to_owned(),
            registry_cases(
                stochastic_error_samples(),
                |e| En.stochastic_error(e),
                |e| PtBr.stochastic_error(e),
            ),
        ),
        (
            "policy-load-error".to_owned(),
            registry_cases(
                policy_load_error_samples(),
                |e| En.policy_load_error(e),
                |e| PtBr.policy_load_error(e),
            ),
        ),
        ("extra".to_owned(), extra_library_error_cases()),
    ]
}

fn extra_library_error_cases() -> Vec<Case> {
    let reason = || validation_reason_sample("LognormalUnsupportedCombinations");
    let mut cases = registry_cases(
        vec![(
            "ValidationReason LognormalUnsupportedCombinations",
            reason(),
        )],
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    );
    cases.extend(registry_cases(
        vec![(
            "SddpError::Validation LognormalUnsupportedCombinations",
            SddpError::Validation(reason()),
        )],
        |e| En.sddp_error(e),
        |e| PtBr.sddp_error(e),
    ));
    cases
}

#[test]
fn library_error_samples_match_golden() {
    assert_area_golden(
        "unit/library-error-samples.txt",
        &library_error_sample_blocks(),
    );
}

fn input_payload_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks = vec![(
        "parse-detail".to_owned(),
        registry_cases(
            parse_detail_samples(),
            |d| En.parse_detail(d),
            |d| PtBr.parse_detail(d),
        ),
    )];
    blocks.extend(
        blocks_by_arm(
            SchemaReason::samples(),
            |r| En.schema_reason(r),
            |r| PtBr.schema_reason(r),
        )
        .into_iter()
        .map(|(arm, cases)| (format!("schema-reason.{arm}"), cases)),
    );
    blocks.push((
        "core-validation-error".to_owned(),
        registry_cases(
            core_validation_error_samples(),
            |e| En.core_validation_error(e),
            |e| PtBr.core_validation_error(e),
        ),
    ));
    blocks.extend(
        blocks_by_arm(
            ConstraintReason::samples(),
            |r| En.constraint_reason(r),
            |r| PtBr.constraint_reason(r),
        )
        .into_iter()
        .map(|(arm, cases)| (format!("constraint-reason.{arm}"), cases)),
    );
    blocks.push((
        "deficit-curve-defect".to_owned(),
        registry_cases(
            DeficitCurveDefect::samples()
                .into_iter()
                .map(|(name, defect)| {
                    (
                        name,
                        SchemaReason::Penalties(PenaltiesReason::DeficitCurve { defect }),
                    )
                })
                .collect(),
            |r| En.schema_reason(r),
            |r| PtBr.schema_reason(r),
        ),
    ));
    blocks.push(("extra".to_owned(), extra_input_payload_cases()));
    blocks
}

fn extra_input_payload_cases() -> Vec<Case> {
    registry_cases(
        vec![
            (
                "Config.CheckpointIntervalZero found=None",
                SchemaReason::Config(ConfigReason::CheckpointIntervalZero { found: None }),
            ),
            (
                "Stages.PostStudyIdOutOfOrder start_date=date(2025, 1, 1) id=13 expected=None",
                SchemaReason::Stages(StagesReason::PostStudyIdOutOfOrder {
                    start_date: date(2025, 1, 1),
                    id: 13,
                    expected: None,
                }),
            ),
            (
                "Common.ReferenceCycle kind=ExpressionParameter path=[x, y, x]",
                SchemaReason::Common(Box::new(CommonReason::ReferenceCycle {
                    kind: CycleKind::ExpressionParameter,
                    path: ["x", "y", "x"].map(str::to_owned).to_vec(),
                })),
            ),
            (
                "Column.RetiredColumn name=reference_volume_hm3 instruction=ReferenceVolumeMoved",
                SchemaReason::Column(ColumnReason::RetiredColumn {
                    name: "reference_volume_hm3".to_owned(),
                    instruction: RetiredColumnInstruction::ReferenceVolumeMoved,
                }),
            ),
        ],
        |r| En.schema_reason(r),
        |r| PtBr.schema_reason(r),
    )
}

#[test]
fn input_payload_samples_match_golden() {
    assert_area_golden(
        "unit/input-payload-samples.txt",
        &input_payload_sample_blocks(),
    );
}

fn run_payload_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks: Vec<(String, Vec<Case>)> = blocks_by_arm(
        ValidationReason::samples(),
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    )
    .into_iter()
    .map(|(arm, cases)| (format!("validation-reason.{arm}"), cases))
    .collect();
    blocks.extend([
        (
            "policy-load-warning".to_owned(),
            registry_cases(
                PolicyLoadWarning::samples(),
                |w| En.policy_load_warning(w),
                |w| PtBr.policy_load_warning(w),
            ),
        ),
        (
            "inflow-residual-warning".to_owned(),
            registry_cases(
                InflowResidualWarning::samples(),
                |w| En.inflow_residual_warning(w),
                |w| PtBr.inflow_residual_warning(w),
            ),
        ),
        (
            "boundary-dropped-detail".to_owned(),
            registry_cases(
                vec![(
                    "dropped_source_detail_sample",
                    dropped_source_detail_sample(),
                )],
                |d| En.boundary_dropped_detail(d),
                |d| PtBr.boundary_dropped_detail(d),
            ),
        ),
        (
            "par-order-detail".to_owned(),
            registry_cases(
                vec![("par_order_detail_sample", par_order_detail_sample())],
                |d| En.par_order_detail(d).join("\n"),
                |d| PtBr.par_order_detail(d).join("\n"),
            ),
        ),
        (
            "invalid-correlation-reason".to_owned(),
            registry_cases(
                InvalidCorrelationReason::samples(),
                |r| En.invalid_correlation_reason(r),
                |r| PtBr.invalid_correlation_reason(r),
            ),
        ),
        (
            "invalid-par-parameters-reason".to_owned(),
            registry_cases(
                InvalidParParametersReason::samples(),
                |r| En.invalid_par_parameters_reason(r),
                |r| PtBr.invalid_par_parameters_reason(r),
            ),
        ),
        (
            "insufficient-data-reason".to_owned(),
            registry_cases(
                InsufficientDataReason::samples(),
                |r| En.insufficient_data_reason(r),
                |r| PtBr.insufficient_data_reason(r),
            ),
        ),
        (
            "unsupported-noise-method-reason".to_owned(),
            registry_cases(
                UnsupportedNoiseMethodReason::samples(),
                |r| En.unsupported_noise_method_reason(r),
                |r| PtBr.unsupported_noise_method_reason(r),
            ),
        ),
        ("extra".to_owned(), extra_run_payload_cases()),
    ]);
    blocks
}

fn extra_run_payload_cases() -> Vec<Case> {
    let non_finite = |location| {
        ValidationReason::Setup(SetupReason::GenericCoefficients(
            ResolvedGenericCoefficientsError::NonFinite {
                constraint_id: 500,
                constraint_name: "ramp".to_owned(),
                location,
                value: f64::INFINITY,
                stage_id: 4,
                block: 1,
            },
        ))
    };
    let whole = |stored| {
        ValidationReason::FullFcfLoad(FullFcfLoadReason::ResumeNeedsWholeStateHistory { stored })
    };
    let short = |window, stored| {
        ValidationReason::FullFcfLoad(FullFcfLoadReason::ResumeStateWindowTooShort {
            window: NonZeroU64::new(window).expect("the window is nonzero"),
            stored,
        })
    };
    let invalid_coefficient = |coefficient| {
        ValidationReason::ProductionModel(ProductionModelReason::FphaFitting(
            FphaFittingError::InvalidCoefficient {
                hydro_name: "Furnas".to_owned(),
                plane_index: 2,
                coefficient,
                value: -0.01,
            },
        ))
    };
    let mut cases = registry_cases(
        vec![
            (
                "Setup.GenericCoefficients.NonFinite constraint_id=500 constraint_name=ramp \
                 location=EndpointShift value=inf stage_id=4 block=1",
                non_finite(NonFiniteLocation::EndpointShift),
            ),
            (
                "Setup.GenericCoefficients.NonFinite constraint_id=500 constraint_name=ramp \
                 location=LowerBound value=inf stage_id=4 block=1",
                non_finite(NonFiniteLocation::LowerBound),
            ),
            (
                "Setup.EnumeratedCountExceedsU32 axis=Simulation derived=7",
                ValidationReason::Setup(SetupReason::EnumeratedCountExceedsU32 {
                    axis: EnumeratedAxis::Simulation,
                    derived: 7,
                }),
            ),
            (
                "FullFcfLoad.ResumeNeedsWholeStateHistory stored=1",
                whole(1),
            ),
            (
                "FullFcfLoad.ResumeNeedsWholeStateHistory stored=3",
                whole(3),
            ),
            (
                "FullFcfLoad.ResumeStateWindowTooShort window=1 stored=3",
                short(1, 3),
            ),
            (
                "FullFcfLoad.ResumeStateWindowTooShort window=3 stored=1",
                short(3, 1),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaV value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaV),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaQ value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaQ),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaS value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaS),
            ),
        ],
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    );
    let superset = |total| DroppedSourceDetail {
        summary: SupersetSummary {
            total,
            per_family: vec![(Some(StateFamily::HydroStorage), total)],
        },
        ..dropped_source_detail_sample()
    };
    cases.extend(registry_cases(
        vec![
            (
                "DroppedSourceDetail total=1 per_family=[(HydroStorage, 1)]",
                superset(1),
            ),
            (
                "DroppedSourceDetail total=2 per_family=[(HydroStorage, 2)]",
                superset(2),
            ),
        ],
        |d| En.boundary_dropped_detail(d),
        |d| PtBr.boundary_dropped_detail(d),
    ));
    let par_order = |total| ParOrderDetail {
        total,
        ..par_order_detail_sample()
    };
    cases.extend(registry_cases(
        vec![
            ("ParOrderDetail total=1", par_order(1)),
            ("ParOrderDetail total=2", par_order(2)),
        ],
        |d| En.par_order_detail(d).join("\n"),
        |d| PtBr.par_order_detail(d).join("\n"),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "EstimationStatsUncovered hydro_ids=[3]",
                ConstraintReason::EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(3)],
                },
            ),
            (
                "EstimationStatsUncovered hydro_ids=[3, 5]",
                ConstraintReason::EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(3), EntityId(5)],
                },
            ),
        ],
        |r| En.constraint_reason(r),
        |r| PtBr.constraint_reason(r),
    ));
    cases
}

#[test]
fn run_payload_samples_match_golden() {
    assert_area_golden("unit/run-payload-samples.txt", &run_payload_sample_blocks());
}

#[test]
fn pt_br_renders_no_english_type_label() {
    fn owned<E>(
        samples: &[(&str, E)],
        render: impl Fn(&E) -> String,
    ) -> impl Iterator<Item = (String, String)> {
        samples
            .iter()
            .map(move |(name, sample)| ((*name).to_owned(), render(sample)))
    }

    let mut texts: Vec<(String, String)> = Vec::new();
    for (name, diagnostic) in Diagnostic::samples() {
        texts.push((name, PtBr.diagnostic(&diagnostic)));
    }
    texts.extend(
        entity_locator_samples()
            .into_iter()
            .map(|(name, locator)| (name, locate(&locator))),
    );
    let exported = [
        novomodelo_sddp::WARNING_CODES,
        novomodelo_stochastic::WARNING_CODES,
        novomodelo_io::WARNING_CODES,
    ]
    .concat();
    for (code, arg_names) in exported {
        let args = library_warning_args(code, arg_names);
        let text = PtBr
            .library_warning(code, &args)
            .expect("every exported code has a Portuguese text");
        texts.push((code.to_owned(), text));
    }
    texts.extend(owned(&sddp_error_samples(), |e| PtBr.sddp_error(e)));
    texts.extend(owned(&simulation_error_samples(), |e| {
        PtBr.simulation_error(e)
    }));
    texts.extend(owned(&stochastic_error_samples(), |e| {
        PtBr.stochastic_error(e)
    }));
    texts.extend(owned(&load_error_samples(), |e| PtBr.load_error(e)));
    texts.extend(owned(&output_error_samples(), |e| PtBr.output_error(e)));
    texts.extend(owned(&core_validation_error_samples(), |e| {
        PtBr.core_validation_error(e)
    }));
    texts.extend(owned(&policy_load_error_samples(), |e| {
        PtBr.policy_load_error(e)
    }));

    let mut failures = Vec::new();
    for (name, text) in &texts {
        for label in ENGLISH_TYPE_LABELS {
            let allowed = TYPE_LABEL_ALLOWED
                .iter()
                .any(|(allowed_name, allowed_label, _)| {
                    allowed_name == name && allowed_label == label
                });
            if !allowed && english_type_label_at(text, label).is_some() {
                failures.push(format!("{name}: {label} in {text}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} rendered texts carry an English type label:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn pt_br_typed_renders_keep_verbatim_values() {
    let wire = PtBr.sddp_error(&SddpError::WireVersionMismatch {
        encoded: 3,
        expected: 4,
    });
    assert!(wire.contains("encoded=3"), "{wire}");
    assert!(wire.contains("expected=4"), "{wire}");
    let infeasible = PtBr.simulation_error(&SimulationError::LpInfeasible {
        scenario_id: 5,
        stage_id: 3,
        solver_message: "primal infeasible".to_string(),
    });
    assert!(infeasible.contains("primal infeasible"), "{infeasible}");
    let solver = PtBr.simulation_error(&SimulationError::SolverError {
        scenario_id: 10,
        stage_id: 7,
        solver_message: "numerical difficulties".to_string(),
    });
    assert!(solver.contains("numerical difficulties"), "{solver}");
    let validation = PtBr.sddp_error(&SddpError::Validation(ValidationReason::Internal(
        "unsupported stopping rule".to_owned(),
    )));
    assert!(
        validation.contains("unsupported stopping rule"),
        "{validation}"
    );
    let reason = PtBr.stochastic_error(&StochasticError::InvalidParParameters {
        hydro_id: 12,
        stage_id: 3,
        reason: InvalidParParametersReason::Internal("coefficient matrix is singular".to_owned()),
    });
    assert!(
        reason.contains("coefficient matrix is singular"),
        "{reason}"
    );
    let policy = PtBr.sddp_error(&SddpError::PolicySoftwareMismatch {
        policy_software: Some("legacy-tool".to_string()),
        policy_version: "0.1.0".to_string(),
    });
    assert!(policy.contains("legacy-tool 0.1.0"), "{policy}");
    let non_finite = PtBr.simulation_error(&SimulationError::NonFiniteGenericConstraint {
        scenario_id: 2,
        stage_id: 1,
        block: 0,
        constraint_id: 7,
        location: "the upper bound",
        value: f64::INFINITY,
    });
    assert!(non_finite.contains("o limite superior"), "{non_finite}");
    assert!(non_finite.contains("inf"), "{non_finite}");
}

fn load_error_samples() -> Vec<(&'static str, LoadError)> {
    vec![
        (
            "LoadError::IoError",
            LoadError::io(
                "system/hydros.json",
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            ),
        ),
        (
            "LoadError::ParseError",
            LoadError::json(
                "stages.json",
                &serde::de::Error::custom("unexpected end of input"),
            ),
        ),
        (
            "LoadError::SchemaError",
            LoadError::SchemaError {
                path: "system/buses.json".into(),
                field: "voltage".to_string(),
                reason: schema_reason_sample("DuplicateId"),
            },
        ),
        (
            "LoadError::ConstraintError",
            LoadError::ConstraintError {
                reason: ConstraintReason::SystemBuild(vec![ValidationError::CascadeCycle {
                    cycle_ids: vec![EntityId(1), EntityId(2)],
                }]),
            },
        ),
    ]
}

fn output_error_samples() -> Vec<(&'static str, OutputError)> {
    vec![
        (
            "OutputError::IoError",
            OutputError::io(
                "simulation/costs/data.parquet",
                std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
            ),
        ),
        (
            "OutputError::SerializationError",
            OutputError::serialization("hydros", "unsupported field type"),
        ),
        (
            "OutputError::SchemaError",
            OutputError::SchemaError {
                file: "convergence.parquet".to_string(),
                column: "iteration".to_string(),
                message: "column type mismatch".to_string(),
            },
        ),
        (
            "OutputError::ManifestError",
            OutputError::ManifestError {
                manifest_type: "policy".to_string(),
                message: "missing field".to_string(),
            },
        ),
        (
            "OutputError::ForeignEntry",
            OutputError::ForeignEntry {
                dir: "out/policy".into(),
                entry: "out/policy/notes.txt".into(),
            },
        ),
    ]
}

#[test]
fn pt_br_io_errors_differ_from_en() {
    let load = load_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.load_error(&err), PtBr.load_error(&err)));
    let output = output_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.output_error(&err), PtBr.output_error(&err)));
    for (name, en, pt) in load.chain(output) {
        if is_identical_allowed(name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

fn json_syntax_sample() -> JsonSyntaxError {
    let error = serde_json::from_str::<serde_json::Value>(r#"{"a": }"#).unwrap_err();
    JsonSyntaxError::from_serde_json(&error)
}

fn parse_detail_samples() -> Vec<(&'static str, ParseDetail)> {
    let unserializable = serde_json::to_string(&BTreeMap::from([((1, 2), 3)])).unwrap_err();
    vec![
        ("ParseDetail::Json", ParseDetail::Json(json_syntax_sample())),
        (
            "ParseDetail::Parquet",
            ParseDetail::Parquet("Parquet error: bad footer".to_owned()),
        ),
        (
            "ParseDetail::ReportSerialization",
            ParseDetail::ReportSerialization(JsonSyntaxError::from_serde_json(&unserializable)),
        ),
    ]
}

#[test]
fn pt_br_parse_details_differ_from_en() {
    for (name, detail) in parse_detail_samples() {
        let en = En.parse_detail(&detail);
        assert_eq!(en, detail.to_string(), "{name}: English is not the Display");
        let pt = PtBr.parse_detail(&detail);
        if is_identical_allowed(name) {
            assert_eq!(pt, en, "{name}: external text must be kept verbatim");
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_schema_reasons_differ_from_en() {
    for (name, reason) in SchemaReason::samples() {
        let en = En.schema_reason(&reason);
        assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
        let pt = PtBr.schema_reason(&reason);
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
        if name.starts_with("Deserializer") {
            assert!(
                pt.starts_with("dado inválido"),
                "{name}: not framed as invalid data: {pt}"
            );
        }
    }
}

const VALIDATION_SAMPLES_KEPT_ENGLISH: &[(&str, &str)] = &[
    (
        "FphaFitting::InsufficientPoints",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::NonMonotonicVolume",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::NonMonotonicHeight",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::UncoveredFittingWindow",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
];

#[test]
fn pt_br_validation_reasons_differ_from_en() {
    for (name, reason) in ValidationReason::samples() {
        let en = En.validation_reason(&reason);
        assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
        let pt = PtBr.validation_reason(&reason);
        if matches!(reason, ValidationReason::Internal(_)) {
            assert_eq!(pt, en, "{name}: internal text must be kept verbatim");
            continue;
        }
        if VALIDATION_SAMPLES_KEPT_ENGLISH
            .iter()
            .any(|(kept, _)| *kept == name)
        {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_policy_load_warnings_differ_from_en() {
    for (name, warning) in PolicyLoadWarning::samples() {
        let en = En.policy_load_warning(&warning);
        assert_eq!(
            en,
            warning.to_string(),
            "{name}: English is not the Display"
        );
        let pt = PtBr.policy_load_warning(&warning);
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
        if let PolicyLoadWarning::UnusedStoredBases(unused) = &warning {
            let prefix = format!("bases armazenadas não usadas: {} ", unused.count);
            assert!(pt.starts_with(&prefix), "{name}: {pt}");
        }
    }
}

#[test]
fn pt_br_inflow_residual_warnings_differ_from_en() {
    for (name, warning) in InflowResidualWarning::samples() {
        let en = En.inflow_residual_warning(&warning);
        assert_eq!(
            en,
            warning.to_string(),
            "{name}: English is not the Display"
        );
        let pt = PtBr.inflow_residual_warning(&warning);
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_stochastic_reasons_differ_from_en() {
    let rendered: Vec<(&str, String, String)> = [
        InvalidCorrelationReason::samples()
            .into_iter()
            .map(|(name, reason)| {
                let en = En.invalid_correlation_reason(&reason);
                assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
                (name, en, PtBr.invalid_correlation_reason(&reason))
            })
            .collect::<Vec<_>>(),
        InvalidParParametersReason::samples()
            .into_iter()
            .map(|(name, reason)| {
                let en = En.invalid_par_parameters_reason(&reason);
                assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
                (name, en, PtBr.invalid_par_parameters_reason(&reason))
            })
            .collect(),
        InsufficientDataReason::samples()
            .into_iter()
            .map(|(name, reason)| {
                let en = En.insufficient_data_reason(&reason);
                assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
                (name, en, PtBr.insufficient_data_reason(&reason))
            })
            .collect(),
        UnsupportedNoiseMethodReason::samples()
            .into_iter()
            .map(|(name, reason)| {
                let en = En.unsupported_noise_method_reason(&reason);
                assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
                (name, en, PtBr.unsupported_noise_method_reason(&reason))
            })
            .collect(),
    ]
    .into_iter()
    .flatten()
    .filter(|(name, ..)| *name != "Internal")
    .collect();
    for (name, en, pt) in rendered {
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_stochastic_internal_reasons_stay_english() {
    let correlation = named_sample(InvalidCorrelationReason::samples(), "Internal");
    assert_eq!(
        PtBr.invalid_correlation_reason(&correlation),
        En.invalid_correlation_reason(&correlation)
    );
    let par = named_sample(InvalidParParametersReason::samples(), "Internal");
    assert_eq!(
        PtBr.invalid_par_parameters_reason(&par),
        En.invalid_par_parameters_reason(&par)
    );
    let data = named_sample(InsufficientDataReason::samples(), "Internal");
    assert_eq!(
        PtBr.insufficient_data_reason(&data),
        En.insufficient_data_reason(&data)
    );
    let method = named_sample(UnsupportedNoiseMethodReason::samples(), "Internal");
    assert_eq!(
        PtBr.unsupported_noise_method_reason(&method),
        En.unsupported_noise_method_reason(&method)
    );
}

#[test]
fn pt_br_stochastic_error_renders_the_typed_reasons() {
    fn check(name: &str, rendered: &str, item: &str, plain: &str) {
        assert!(rendered.contains(item), "{name}: {rendered}");
        assert!(!rendered.contains(plain), "{name}: {rendered}");
    }
    for (name, reason) in InvalidCorrelationReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.invalid_correlation_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::InvalidCorrelation {
            profile_name: "profile".to_owned(),
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in InvalidParParametersReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.invalid_par_parameters_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::InvalidParParameters {
            hydro_id: 12,
            stage_id: 3,
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in InsufficientDataReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.insufficient_data_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::from(reason);
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
    for (name, reason) in UnsupportedNoiseMethodReason::samples()
        .into_iter()
        .filter(|(name, _)| *name != "Internal")
    {
        let item = PtBr.unsupported_noise_method_reason(&reason);
        let plain = reason.to_string();
        let err = StochasticError::UnsupportedNoiseMethod {
            method: "sobol".to_owned(),
            stage_id: 3,
            reason,
        };
        check(name, &PtBr.stochastic_error(&err), &item, &plain);
    }
}

#[test]
fn pt_br_boundary_details_differ_from_en() {
    let families = [
        Some(StateFamily::HydroStorage),
        Some(StateFamily::HydroInflowLag),
        Some(StateFamily::HydroTransitBucket),
        Some(StateFamily::AnticipatedThermalState),
        None,
    ];
    let detail = DroppedSourceDetail {
        summary: SupersetSummary {
            total: 15,
            per_family: families.iter().map(|family| (*family, 3)).collect(),
        },
        groups: families
            .iter()
            .map(|family| DroppedSourceGroup {
                family: *family,
                ids: vec![1, 2],
                span: Some((date(2025, 1, 1), date(2025, 2, 1))),
            })
            .collect(),
    };
    let en = En.boundary_dropped_detail(&detail);
    assert_eq!(en, detail.to_string(), "English is not the Display");
    let pt = PtBr.boundary_dropped_detail(&detail);
    assert_ne!(collapse_whitespace(&en), collapse_whitespace(&pt));
    assert_eq!(pt.lines().count(), en.lines().count());
    assert!(pt.contains("@ [2025-01-01, 2025-02-01)"), "{pt}");

    for (scheme, spelling) in [
        (Some(RawSamplingScheme::InSample), "in_sample"),
        (Some(RawSamplingScheme::OutOfSample), "out_of_sample"),
        (Some(RawSamplingScheme::External), "external"),
        (Some(RawSamplingScheme::Historical), "historical"),
        (None, "desconhecido"),
    ] {
        let detail = ParOrderDetail {
            scheme,
            ..par_order_detail_sample()
        };
        let en = En.par_order_detail(&detail);
        assert_eq!(en, detail.lines(), "English is not lines()");
        let pt = PtBr.par_order_detail(&detail);
        assert_ne!(
            collapse_whitespace(&en.join(" ")),
            collapse_whitespace(&pt.join(" "))
        );
        assert_eq!(pt.len(), en.len());
        assert!(pt[0].ends_with(&format!("{spelling})")), "{}", pt[0]);
        assert!(pt[1].starts_with("  UHE 4 "), "{}", pt[1]);
        assert_eq!(pt[2], "... e mais 2");
    }
}

#[test]
fn pt_br_state_family_tokens_match_the_report() {
    const REPLACED: [&str; 5] = [
        "armazenamento",
        "defasagem de afluência",
        "água em trânsito",
        "despacho antecipado",
        "outra identidade",
    ];
    let detail = DroppedSourceDetail {
        summary: SupersetSummary {
            total: 15,
            per_family: [
                Some(StateFamily::HydroStorage),
                Some(StateFamily::HydroInflowLag),
                Some(StateFamily::HydroTransitBucket),
                Some(StateFamily::AnticipatedThermalState),
                None,
            ]
            .map(|family| (family, 3))
            .to_vec(),
        },
        groups: Vec::new(),
    };
    let en = En.boundary_dropped_detail(&detail);
    let pt = PtBr.boundary_dropped_detail(&detail);
    for token in [
        "storage",
        "inflow-lag",
        "transit-bucket",
        "anticipated",
        "other-identity",
    ] {
        let entry = format!("{token}: 3");
        assert!(en.contains(&entry), "{en}");
        assert!(pt.contains(&entry), "{pt}");
    }
    assert!(REPLACED.iter().all(|old| !pt.contains(old)), "{pt}");
}

#[test]
fn pt_br_superset_and_par_order_counts_inflect() {
    let superset = |total: usize| {
        PtBr.boundary_dropped_detail(&DroppedSourceDetail {
            summary: SupersetSummary {
                total,
                per_family: vec![(Some(StateFamily::HydroStorage), total)],
            },
            ..dropped_source_detail_sample()
        })
    };
    let par_order = |total: usize| {
        PtBr.par_order_detail(&ParOrderDetail {
            total,
            ..par_order_detail_sample()
        })
        .remove(0)
    };
    let uncovered = |hydro_ids: Vec<EntityId>| {
        PtBr.constraint_reason(&ConstraintReason::EstimationStatsUncovered { hydro_ids })
    };
    let cases = [
        (superset(1), "1 slot da origem precifica entidades"),
        (superset(2), "2 slots da origem precificam entidades"),
        (par_order(1), "em 1 par UHE-período sazonal;"),
        (par_order(2), "em 2 pares UHE-período sazonal;"),
        (
            uncovered(vec![EntityId(3)]),
            "para a UHE [3], mas inflow_seasonal_stats.parquet não tem linha para ela;",
        ),
        (
            uncovered(vec![EntityId(3), EntityId(5)]),
            "para as UHEs [3, 5], mas inflow_seasonal_stats.parquet não tem linha para elas;",
        ),
        (
            PtBr.constraint_reason(&named_sample(
                ConstraintReason::samples(),
                "EstimationStatsUncovered",
            )),
            "para as UHEs [1, 2], mas",
        ),
    ];
    for (text, wanted) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains("(s)") && !text.contains("(es)"), "{text}");
        assert!(!text.contains("linha correspondente"), "{text}");
    }
}

#[test]
fn pt_br_payload_counts_inflect_their_nouns() {
    const REPLACED: [&str; 10] = [
        "1 nós",
        "1 arestas",
        "1 slots",
        "1 períodos sazonais",
        "1 ordens do modelo PAR",
        "1 linhas",
        "1 entidades",
        "1 aberturas",
        "1 colunas",
        "1 entradas básicas",
    ];
    let load = |reason| PtBr.validation_reason(&ValidationReason::PolicyLoad(reason));
    let nodes =
        |source, current| load(PolicyLoadReason::GraphNodeCountMismatch { source, current });
    let edges =
        |source, current| load(PolicyLoadReason::GraphEdgeCountMismatch { source, current });
    let slots =
        |source, current| load(PolicyLoadReason::ManifestLengthMismatch { source, current });
    let seasons = |study, source| {
        let path = PathBuf::from("boundary");
        load(PolicyLoadReason::SeasonCountMismatch {
            path,
            study,
            source,
        })
    };
    let par_orders = |study, source| {
        let path = PathBuf::from("boundary");
        load(PolicyLoadReason::ParOrderCountMismatch {
            path,
            hydro: 7,
            study,
            source,
        })
    };
    let rows = |row_count, entity_count| {
        PtBr.insufficient_data_reason(&InsufficientDataReason::ExternalLibrary(
            ExternalLibraryReason::StageRowsNotMultipleOfEntities {
                class: "ncs".to_owned(),
                row_count,
                stage_index: 1,
                entity_count,
            },
        ))
    };
    let openings = |openings| {
        PtBr.insufficient_data_reason(&InsufficientDataReason::OpeningTree(
            OpeningTreeDataReason::GroupStageExceedsFirstStageOpenings {
                stage_id: 3,
                openings,
                first_stage_id: 1,
                first_stage_openings: 1,
            },
        ))
    };
    let misfit = |first_reason| {
        let mut warning = policy_load_warning_sample("UnusedStoredBases::Columns");
        if let PolicyLoadWarning::UnusedStoredBases(unused) = &mut warning {
            unused.first_reason = first_reason;
        }
        PtBr.policy_load_warning(&warning)
    };
    let stored_columns = |found| {
        misfit(StoredBasisMisfit::Columns {
            expected: 40,
            found,
        })
    };
    let stored_rows = |found| {
        misfit(StoredBasisMisfit::Rows {
            expected: 25,
            found,
        })
    };
    let stored_basic = |expected, found| misfit(StoredBasisMisfit::BasicCount { expected, found });
    let in_sample = |count| {
        let mut reason = named_sample(SetupReason::samples(), "InSampleClassUnderExternalNodes");
        if let SetupReason::InSampleClassUnderExternalNodes { count: sampled, .. } = &mut reason {
            *sampled = count;
        }
        PtBr.validation_reason(&ValidationReason::Setup(reason))
    };
    let cases = [
        (nodes(1, 2), "a origem tem 1 nó, o estudo atual tem 2"),
        (nodes(2, 1), "a origem tem 2 nós, o estudo atual tem 1"),
        (edges(1, 2), "a origem tem 1 aresta, o estudo atual tem 2"),
        (edges(2, 1), "a origem tem 2 arestas, o estudo atual tem 1"),
        (slots(1, 2), "a origem tem 1 slot, o estudo atual tem 2"),
        (slots(2, 1), "a origem tem 2 slots, o estudo atual tem 1"),
        (
            seasons(1, 2),
            "o estudo tem 1 período sazonal, a origem tem 2",
        ),
        (
            seasons(2, 1),
            "o estudo tem 2 períodos sazonais, a origem tem 1",
        ),
        (
            par_orders(1, 2),
            "traz 1 ordem do modelo PAR no estudo atual, mas 2 na origem",
        ),
        (
            par_orders(2, 1),
            "traz 2 ordens do modelo PAR no estudo atual, mas 1 na origem",
        ),
        (
            rows(1, 2),
            "tem 1 linha para o estágio 1, o que não é exatamente divisível por 2 entidades",
        ),
        (
            rows(2, 1),
            "tem 2 linhas para o estágio 1, o que não é exatamente divisível por 1 entidade",
        ),
        (openings(1), "o estágio 3 tem 1 abertura, mas"),
        (openings(2), "o estágio 3 tem 2 aberturas, mas"),
        (stored_columns(1), "1 coluna, o PL tem 40"),
        (stored_columns(2), "2 colunas, o PL tem 40"),
        (stored_rows(1), "1 linha, o PL espera 25"),
        (stored_rows(2), "2 linhas, o PL espera 25"),
        (stored_basic(2, 1), "1 entrada básica para 2 linhas"),
        (stored_basic(1, 2), "2 entradas básicas para 1 linha"),
        (in_sample(1), "sorteia 1 entidade sob seleção"),
        (in_sample(2), "sorteia 2 entidades sob seleção"),
    ];
    for (text, wanted) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(REPLACED.iter().all(|old| !text.contains(old)), "{text}");
    }
}

#[test]
fn pt_br_resume_window_inflects_the_iteration_phrase() {
    let render = |reason| PtBr.validation_reason(&ValidationReason::FullFcfLoad(reason));
    let whole = |stored| render(FullFcfLoadReason::ResumeNeedsWholeStateHistory { stored });
    let short = |window, stored| {
        let window = NonZeroU64::new(window).expect("the window is nonzero");
        render(FullFcfLoadReason::ResumeStateWindowTooShort { window, stored })
    };
    let cases = [
        (whole(1), "contém somente os da última iteração; defina"),
        (
            whole(3),
            "contém somente os das últimas 3 iterações; defina",
        ),
        (
            short(1, 3),
            "exige os estados visitados da última iteração (",
        ),
        (
            short(1, 3),
            "contém somente os das últimas 3 iterações; defina",
        ),
        (
            short(3, 1),
            "exige os estados visitados das últimas 3 iterações (",
        ),
        (short(3, 1), "contém somente os da última iteração; defina"),
    ];
    for (text, wanted) in cases {
        assert!(text.contains(wanted), "`{wanted}` not in {text}");
        assert!(!text.contains("das últimas 1 iterações"), "{text}");
    }
}

#[test]
fn pt_br_sddp_validation_renders_the_typed_reason() {
    let reason = validation_reason_sample("LognormalUnsupportedCombinations");
    let rendered = PtBr.validation_reason(&reason);
    let english = reason.to_string();
    let text = PtBr.sddp_error(&SddpError::Validation(reason));
    assert!(text.contains(&rendered), "{text}");
    assert!(!text.contains(&english), "{text}");
}

#[test]
fn pt_br_checkpoint_interval_zero_says_nenhum_valor_recebido() {
    let absent = PtBr.schema_reason(&SchemaReason::Config(
        ConfigReason::CheckpointIntervalZero { found: None },
    ));
    assert!(absent.ends_with("; nenhum valor recebido"), "{absent}");
    assert!(!absent.contains("recebido nenhum valor"), "{absent}");
    let present = PtBr.schema_reason(&schema_reason_sample("CheckpointIntervalZero"));
    assert!(present.ends_with("; recebido 0"), "{present}");
}

#[test]
fn pt_br_non_finite_lower_bound_renders_in_portuguese() {
    let reason = ValidationReason::Setup(SetupReason::GenericCoefficients(
        ResolvedGenericCoefficientsError::NonFinite {
            constraint_id: 500,
            constraint_name: "ramp".to_owned(),
            location: NonFiniteLocation::LowerBound,
            value: f64::INFINITY,
            stage_id: 4,
            block: 1,
        },
    ));
    let pt = PtBr.validation_reason(&reason);
    assert!(pt.contains("o limite inferior"), "{pt}");
    assert!(!pt.contains("lower bound"), "{pt}");
}

#[test]
fn pt_br_fpha_invalid_coefficient_has_no_english_clause() {
    for coefficient in [
        FphaCoefficient::GammaV,
        FphaCoefficient::GammaQ,
        FphaCoefficient::GammaS,
    ] {
        let reason = ValidationReason::ProductionModel(ProductionModelReason::FphaFitting(
            FphaFittingError::InvalidCoefficient {
                hydro_name: "Furnas".to_owned(),
                plane_index: 2,
                coefficient,
                value: -0.01,
            },
        ));
        let pt = PtBr.validation_reason(&reason);
        assert!(pt.contains(coefficient.as_str()), "{pt}");
        for english in [
            "must be",
            "should",
            "more storage",
            "turbined flow",
            "spillage",
        ] {
            assert!(
                !pt.contains(english),
                "{coefficient:?} keeps `{english}`: {pt}"
            );
        }
    }
}

fn core_validation_error_samples() -> Vec<(&'static str, ValidationError)> {
    vec![
        (
            "InvalidReference",
            ValidationError::InvalidReference {
                source_entity_type: "Hydro",
                source_id: EntityId(3),
                field_name: "bus_id",
                referenced_id: EntityId(99),
                expected_type: "Bus",
            },
        ),
        (
            "DuplicateId",
            ValidationError::DuplicateId {
                entity_type: "Thermal",
                id: EntityId(5),
            },
        ),
        (
            "CascadeCycle",
            ValidationError::CascadeCycle {
                cycle_ids: vec![EntityId(1), EntityId(2), EntityId(3)],
            },
        ),
        (
            "InvalidFillingConfig",
            ValidationError::InvalidFillingConfig {
                hydro_id: EntityId(4),
                reason: "entry_stage_id is required".to_owned(),
            },
        ),
        (
            "MissingUnitGroups",
            ValidationError::MissingUnitGroups {
                hydro_id: EntityId(7),
            },
        ),
        (
            "UnsortedModelTable",
            ValidationError::UnsortedModelTable {
                table: "inflow_models",
                position: 2,
            },
        ),
    ]
}

fn core_validation_error_sample(name: &str) -> ValidationError {
    named_sample(core_validation_error_samples(), name)
}

#[test]
fn hand_written_registries_cover_every_variant() {
    assert_samples_cover(
        include_str!("../../novomodelo-io/src/validation/referential.rs"),
        "EntityLocator",
        &entity_locator_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-io/src/error.rs"),
        "LoadError",
        &load_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-io/src/output/error.rs"),
        "OutputError",
        &output_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-io/src/parse_detail.rs"),
        "ParseDetail",
        &parse_detail_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-core/src/error.rs"),
        "ValidationError",
        &core_validation_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-comm/src/types.rs"),
        "CommError",
        &comm_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-comm/src/types.rs"),
        "BackendError",
        &backend_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-sddp/src/error.rs"),
        "SddpError",
        &sddp_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-sddp/src/simulation/error.rs"),
        "SimulationError",
        &simulation_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-stochastic/src/error.rs"),
        "StochasticError",
        &stochastic_error_samples(),
    );
    assert_samples_cover(
        include_str!("../../novomodelo-sddp/src/policy/full_fcf_load.rs"),
        "FullFcfLoadError",
        &policy_load_error_samples(),
    );
}

#[test]
fn pt_br_core_validation_errors_differ_from_en() {
    for (name, error) in core_validation_error_samples() {
        let en = En.core_validation_error(&error);
        assert_eq!(en, error.to_string(), "{name}: English is not the Display");
        let pt = PtBr.core_validation_error(&error);
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_core_validation_errors_keep_identifiers_verbatim() {
    let verbatim: [(&str, &[&str]); 6] = [
        (
            "InvalidReference",
            &["UHE 3", "'bus_id'", "barramento com id 99"],
        ),
        ("DuplicateId", &["UTE", ": 5"]),
        ("CascadeCycle", &["[1, 2, 3]"]),
        (
            "InvalidFillingConfig",
            &["UHE 4", "entry_stage_id is required"],
        ),
        ("MissingUnitGroups", &["UHE 7"]),
        (
            "UnsortedModelTable",
            &["inflow_models", "(id, stage_id)", "2"],
        ),
    ];
    for (name, fragments) in verbatim {
        let pt = PtBr.core_validation_error(&core_validation_error_sample(name));
        for fragment in fragments {
            assert!(pt.contains(fragment), "{name}: `{fragment}` not in {pt}");
        }
    }
}

#[test]
fn pt_br_constraint_reasons_differ_from_en() {
    for (name, reason) in ConstraintReason::samples() {
        let en = En.constraint_reason(&reason);
        assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
        let pt = PtBr.constraint_reason(&reason);
        if is_identical_allowed(name) {
            assert_eq!(pt, en, "{name}: untranslated text must equal the English");
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_json_frame_is_shared_by_parse_and_schema_paths() {
    let error = json_syntax_sample();
    assert_eq!(
        PtBr.parse_detail(&ParseDetail::Json(error.clone())),
        PtBr.schema_reason(&SchemaReason::Deserializer(error))
    );
}

struct FailingReader;

impl std::io::Read for FailingReader {
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk gone"))
    }
}

#[test]
fn pt_br_json_frame_names_category_and_keeps_serde_detail() {
    let from_str = |input: &str| serde_json::from_str::<serde_json::Value>(input).unwrap_err();
    let cases = [
        (
            from_str(r#"{"a": }"#),
            "erro de sintaxe na linha 1, coluna 7: expected value",
        ),
        (
            serde_json::from_str::<u32>(r#""text""#).unwrap_err(),
            "dado inválido na linha 1, coluna 6: invalid type: string \"text\", expected u32",
        ),
        (
            from_str(r#"{"a": "#),
            "fim inesperado do arquivo na linha 1, coluna 6: EOF while parsing a value",
        ),
        (
            serde_json::from_reader::<_, serde_json::Value>(FailingReader).unwrap_err(),
            "erro de E/S: disk gone",
        ),
        (
            serde::de::Error::custom("unexpected end of input"),
            "dado inválido: unexpected end of input",
        ),
    ];
    for (error, expected) in cases {
        let detail = ParseDetail::Json(JsonSyntaxError::from_serde_json(&error));
        assert_eq!(PtBr.parse_detail(&detail), expected);
    }
}

fn comm_error_samples() -> Vec<(&'static str, CommError)> {
    vec![
        (
            "CommError::CollectiveFailed",
            CommError::CollectiveFailed {
                operation: "allgatherv",
                mpi_error_code: 1,
                message: "timed out".to_string(),
            },
        ),
        (
            "CommError::InvalidBufferSize",
            CommError::InvalidBufferSize {
                operation: "allreduce",
                expected: 8,
                actual: 6,
            },
        ),
        (
            "CommError::InvalidRoot",
            CommError::InvalidRoot { root: 4, size: 2 },
        ),
        (
            "CommError::InvalidCommunicator",
            CommError::InvalidCommunicator,
        ),
        (
            "CommError::AllocationFailed",
            CommError::AllocationFailed {
                requested_bytes: 4096,
                message: "cannot allocate memory".to_string(),
            },
        ),
    ]
}

fn backend_error_samples() -> Vec<(&'static str, BackendError)> {
    vec![
        (
            "BackendError::BackendNotAvailable",
            BackendError::BackendNotAvailable {
                requested: "mpi".to_string(),
                available: vec!["local".to_string()],
            },
        ),
        (
            "BackendError::InvalidBackend",
            BackendError::InvalidBackend {
                requested: "foobar".to_string(),
                available: vec!["local".to_string(), "mpi".to_string()],
            },
        ),
        (
            "BackendError::InitializationFailed",
            BackendError::InitializationFailed {
                backend: "mpi".to_string(),
                source: "MPI_Init failed".into(),
            },
        ),
        (
            "BackendError::MissingConfiguration",
            BackendError::MissingConfiguration {
                backend: "tcp".to_string(),
                missing_vars: vec!["NOVOMODELO_TCP_HOST".to_string()],
            },
        ),
    ]
}

#[test]
fn pt_br_comm_errors_differ_from_en() {
    let comm = comm_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.comm_error(&err), PtBr.comm_error(&err)));
    let backend = backend_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.backend_error(&err), PtBr.backend_error(&err)));
    for (name, en, pt) in comm.chain(backend) {
        if is_identical_allowed(name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_comm_errors_keep_identifiers_and_inflect_counts() {
    let missing = PtBr.backend_error(&BackendError::MissingConfiguration {
        backend: "tcp".to_string(),
        missing_vars: vec![
            "NOVOMODELO_TCP_HOST".to_string(),
            "NOVOMODELO_TCP_PORT".to_string(),
        ],
    });
    assert!(
        missing.contains("'tcp'") && missing.contains("NOVOMODELO_TCP_HOST, NOVOMODELO_TCP_PORT"),
        "{missing}"
    );
    let one_rank = PtBr.comm_error(&CommError::InvalidRoot { root: 3, size: 1 });
    assert!(one_rank.ends_with("apenas 1 processo"), "{one_rank}");
    let many_ranks = PtBr.comm_error(&CommError::InvalidRoot { root: 4, size: 2 });
    assert!(many_ranks.ends_with("apenas 2 processos"), "{many_ranks}");
}

#[test]
fn pt_br_policy_rows_line_inflects_carregada() {
    let one = PtBr.training_policy_rows(10, 10, 1, None);
    assert!(one.contains("+ 1 carregada da fronteira"), "{one}");
    assert!(!one.contains("carregadas"), "{one}");
    assert!(!one.contains("1 da fronteira"), "{one}");
    let two = PtBr.training_policy_rows(11, 11, 2, None);
    assert!(two.contains("+ 2 carregadas da fronteira"), "{two}");
    assert!(!two.contains("2 da fronteira"), "{two}");
}

#[test]
fn pt_br_bar_finished_messages_agree_with_each_bar() {
    let training = PtBr.training_bar_finished(105.0, 106.0);
    assert!(training.ends_with("concluído"), "{training}");
    assert!(!training.contains("concluída"), "{training}");
    let simulation = PtBr::SIMULATION_BAR_DONE;
    assert!(simulation.contains("concluída"), "{simulation}");
    assert!(!simulation.contains("concluído"), "{simulation}");
}

#[test]
fn pt_br_summary_and_progress_labels_print_the_decided_wording() {
    let lp_avg = PtBr::LP_AVG_LABEL;
    assert!(lp_avg.contains("PL (média): "), "{lp_avg}");
    assert!(!lp_avg.contains("PL média"), "{lp_avg}");
    let solves = PtBr.lp_solves(10, 7, 2, 1);
    assert!(
        solves.contains("(7 na primeira tentativa, 2 repetidas, 1 falha)"),
        "{solves}"
    );
    assert!(!solves.contains("de primeira"), "{solves}");
    let completed = PtBr.simulation_completed_failed(98, 2);
    assert!(
        completed.contains("Concluídos: 98  Com falha: 2"),
        "{completed}"
    );
    assert!(!completed.contains("Falhos"), "{completed}");
}

#[test]
fn pt_br_runtime_failure_errors_print_the_decided_wording() {
    let panicked = PtBr.rank_panicked(3);
    assert!(
        panicked.contains("processo (rank) 3: ocorreu um panic;"),
        "{panicked}"
    );
    assert!(!panicked.contains("pânico"), "{panicked}");
    let drain = PtBr::SIMULATION_DRAIN_PANICKED;
    assert!(
        drain.contains("a thread de gravação da simulação sofreu um panic"),
        "{drain}"
    );
    assert!(
        !drain.contains("drenagem") && !drain.contains("pânico"),
        "{drain}"
    );
    let peer = PtBr::SIMULATION_PEER_FAILED;
    assert!(
        peer.contains("outro processo (rank) falhou na simulação"),
        "{peer}"
    );
    assert!(!peer.contains("processo par"), "{peer}");
    let reraise = PtBr.signal_reraise_failed(15, "bad signal");
    assert!(
        reraise.contains("falha ao reenviar o sinal 15: bad signal"),
        "{reraise}"
    );
    assert!(!reraise.contains("reemitir"), "{reraise}");
    let registration = PtBr.signal_handler_registration_failed("denied");
    assert!(
        registration.contains("falha ao registrar o manipulador de sinais: denied"),
        "{registration}"
    );
    assert!(!registration.contains("tratador"), "{registration}");
    let zero = PtBr::RAYON_ZERO_THREADS;
    assert!(
        zero.contains("o rayon informou zero threads ativas"),
        "{zero}"
    );
    assert!(!zero.contains("reportou"), "{zero}");
    let sim_pool = PtBr.simulation_pool_init_failed("CLP", "no license");
    assert!(
        sim_pool.contains("falha ao inicializar CLP para o pool da simulação: no license"),
        "{sim_pool}"
    );
    assert!(!sim_pool.contains("conjunto"), "{sim_pool}");
    let rayon_pool = PtBr::RAYON_POOL_INIT_FAILED;
    assert!(
        rayon_pool.contains("o pool global de threads do rayon; usando o pool existente"),
        "{rayon_pool}"
    );
    assert!(!rayon_pool.contains("conjunto"), "{rayon_pool}");
}

#[test]
fn pt_br_color_help_prints_the_decided_wording() {
    let long = PtBr::COLOR_LONG_HELP;
    assert!(
        long.contains("(útil com `mpiexec`, que encaminha a saída por um canal que não é um TTY)"),
        "{long}"
    );
    assert!(
        long.contains(
            "- auto:   Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)"
        ),
        "{long}"
    );
    assert!(
        long.contains(
            "- always: Sempre emite sequências de escape de cor ANSI, mesmo quando a saída não é um TTY"
        ),
        "{long}"
    );
    assert!(
        !long.contains("sob `mpiexec`") && !long.contains("fluxo") && !long.contains("seja um TTY"),
        "{long}"
    );
    let auto = PtBr::COLOR_AUTO_HELP;
    assert!(
        auto.contains("Ativa a cor no stdout e no stderr, em cada um que for um TTY (padrão)"),
        "{auto}"
    );
    assert!(!auto.contains("seja um TTY"), "{auto}");
    let always = PtBr::COLOR_ALWAYS_HELP;
    assert!(
        always.contains("mesmo quando a saída não é um TTY"),
        "{always}"
    );
    assert!(!always.contains("fluxo"), "{always}");
}

#[test]
fn pt_br_run_help_prints_the_decided_wording() {
    let short = PtBr::RUN_COMM_BACKEND_HELP;
    assert!(
        short.contains("quando iniciado por um lançador MPI (`mpiexec`/`mpirun`/`srun`) e `local`"),
        "{short}"
    );
    assert!(
        short.contains("`local` força a execução em processo único;"),
        "{short}"
    );
    assert!(
        short.contains("e iniciado por um lançador MPI) [padrão: auto]"),
        "{short}"
    );
    assert!(
        !short.contains("iniciado sob") && !short.contains("força o processo único"),
        "{short}"
    );
    let long = PtBr::RUN_COMM_BACKEND_LONG_HELP;
    assert_eq!(
        long.matches("iniciado por um lançador MPI").count(),
        3,
        "{long}"
    );
    assert!(
        long.contains("`local` força a execução em processo único;"),
        "{long}"
    );
    assert!(
        !long.contains("iniciado sob") && !long.contains("força o processo único"),
        "{long}"
    );
    let auto = PtBr::COMM_BACKEND_AUTO_HELP;
    assert!(
        auto.contains("o backend MPI quando iniciado por um lançador MPI"),
        "{auto}"
    );
    assert!(!auto.contains("iniciado sob"), "{auto}");
    let threads = PtBr::RUN_THREADS_HELP;
    assert!(
        threads.contains("Threads de trabalho por processo (rank MPI) para o processamento"),
        "{threads}"
    );
    assert!(
        threads.ends_with("O padrão é 1 quando a opção é omitida"),
        "{threads}"
    );
}

#[test]
fn pt_br_init_help_and_tip_print_the_decided_wording() {
    let about = PtBr::INIT_ABOUT;
    assert!(
        about.starts_with("Gera a estrutura de um novo diretório"),
        "{about}"
    );
    assert!(!about.contains("Cria a estrutura"), "{about}");
    let template = PtBr::INIT_TEMPLATE_HELP;
    assert!(
        template.contains("a partir do qual gerar a estrutura"),
        "{template}"
    );
    assert!(!template.contains("criar a estrutura"), "{template}");
    let tip = PtBr.parse_subcommand_argument_tip("'run --comm-backend'");
    assert_eq!(tip, "use 'run --comm-backend'");
    assert!(!tip.contains("existe"), "{tip}");
}

#[test]
fn pt_br_slogan_says_sistemas_eletricos_de_potencia() {
    let tagline = PtBr::BANNER_TAGLINE;
    assert!(
        tagline.contains("Sistemas elétricos de potência em Rust"),
        "{tagline}"
    );
    assert!(!tagline.contains("elétricos em Rust"), "{tagline}");
    let about = PtBr::ABOUT;
    assert!(
        about.contains("sistemas elétricos de potência em Rust"),
        "{about}"
    );
    assert!(!about.contains("elétricos em Rust"), "{about}");
}

#[test]
fn pt_br_rank_marker_in_topology_and_rank_zero_messages() {
    let leveled = PtBr.execution_threads_per_rank(Some("Funneled"), 8);
    assert!(
        leveled.ends_with("Funneled, 8 threads rayon por processo (rank)"),
        "{leveled}"
    );
    let unleveled = PtBr.execution_threads_per_rank(None::<&str>, 1);
    assert!(
        unleveled.ends_with("1 thread rayon por processo (rank)"),
        "{unleveled}"
    );
    let peer = PtBr::PEER_FAILURE_MESSAGE;
    assert!(
        peer.starts_with("o processo (rank) 0 falhou ao gravar os arquivos de saída da execução;"),
        "{peer}"
    );
    assert!(
        peer.ends_with("falha em todos os processos em sincronia"),
        "{peer}"
    );
    assert!(!peer.contains("o processo 0"), "{peer}");
    assert_eq!(PtBr::PEER_FAILURE_CONTEXT, "processo (rank) 0");
    let root = PtBr.comm_error(&named_sample(
        comm_error_samples(),
        "CommError::InvalidRoot",
    ));
    assert!(
        root.starts_with("processo (rank) raiz 4 inválido: o comunicador tem apenas 2 processos"),
        "{root}"
    );
    assert!(!root.contains("processo raiz"), "{root}");
    let exchange = PtBr.simulation_error(&named_sample(
        simulation_error_samples(),
        "SimulationError::Communication",
    ));
    assert!(
        exchange.starts_with(
            "falha na troca coletiva entre processos (ranks) durante a agregação da simulação:"
        ),
        "{exchange}"
    );
    let missing_config = PtBr::ROOT_CONFIG_MISSING;
    assert!(
        missing_config.starts_with("root_config era None no processo (rank) 0 "),
        "{missing_config}"
    );
    assert!(
        !missing_config.contains("no processo 0"),
        "{missing_config}"
    );
    assert_eq!(PtBr.rank_prefix(3), "processo (rank) 3:");
    let missing_boundary = PtBr::BOUNDARY_POLICY_MISSING;
    assert!(
        missing_boundary.starts_with("o processo (rank) 0 não tem policy.boundary "),
        "{missing_boundary}"
    );
    assert!(
        !missing_boundary.contains("o processo 0"),
        "{missing_boundary}"
    );
}

#[test]
fn pt_br_rank_marker_in_root_load_and_fingerprint_messages() {
    assert_eq!(
        PtBr::STOCHASTIC_CONTEXT_MISSING_ON_ROOT,
        "contexto estocástico ausente no processo (rank) 0 após o carregamento bem-sucedido"
    );
    assert_eq!(
        PtBr::HYDRO_MODELS_MISSING_ON_ROOT,
        "modelos de UHE ausentes no processo (rank) 0 após o carregamento bem-sucedido"
    );
    let export = PtBr::PRE_TRAINING_EXPORT_FAILED;
    assert!(export.contains("do processo (rank) 0 falhou;"), "{export}");
    assert!(!export.contains("do processo 0"), "{export}");
    let estimation = PtBr::ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN;
    assert!(
        estimation.starts_with("o processo (rank) 0 resolveu um caminho de estimação,"),
        "{estimation}"
    );
    assert!(!estimation.contains("o processo 0"), "{estimation}");
    assert_eq!(
        PtBr.non_root_hydro_preprocessing_error("bad table"),
        "erro de pré-processamento dos modelos de UHE em processo (rank) não raiz: bad table"
    );
    assert_eq!(
        PtBr.rank_fingerprint_exchange_failed("peer lost"),
        "falha na troca de impressões digitais (fingerprints) entre processos (ranks): peer lost"
    );
    let mismatch = PtBr.rank_fingerprint_mismatch("PAR model", 0xaa, 0xbb);
    assert!(
        mismatch.contains("difere entre os processos (ranks MPI):"),
        "{mismatch}"
    );
    assert!(!mismatch.contains("processos MPI"), "{mismatch}");
    assert_eq!(
        PtBr::BROADCAST_ROOT_FAILED,
        "o processo (rank) 0 sinalizou falha na difusão (broadcast): comprimento 0"
    );
    assert_eq!(
        PtBr::BROADCAST_ROOT_VALUE_LOST,
        "broadcast_value: o valor do processo (rank) raiz desapareceu após a serialização"
    );
}

#[test]
fn pt_br_thermal_commitment_diagnostics_print_the_decided_wording() {
    let render = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Thermal(named_sample(
            ThermalDiagnostic::samples(),
            name,
        )))
    };
    let beyond = render("CommitmentsCoverStagesBeyondLead");
    assert!(
        beyond.contains(", além dos 2 estágios de entrega iniciais derivados do calendário;"),
        "{beyond}"
    );
    assert!(
        beyond.ends_with("fique dentro dos 2 estágios de entrega iniciais."),
        "{beyond}"
    );
    assert!(!beyond.contains("além de 2"), "{beyond}");
    assert!(!beyond.contains("dentro de 2"), "{beyond}");
    let beyond_single = PtBr.diagnostic(&Diagnostic::Thermal(
        ThermalDiagnostic::CommitmentsCoverStagesBeyondLead {
            thermal_id: 7,
            legacy_format: false,
            leading_stage_count: 1,
            stage_ids: vec![1],
        },
    ));
    assert!(
        beyond_single.contains(", além do 1 estágio de entrega inicial derivado do calendário;"),
        "{beyond_single}"
    );
    assert!(
        beyond_single.ends_with("fique dentro do 1 estágio de entrega inicial."),
        "{beyond_single}"
    );
    let leading = render("CommitmentsDoNotTileLeadingStages");
    assert!(
        leading.contains(" não cobrem os 3 estágios de entrega iniciais com cobertura 1.0;"),
        "{leading}"
    );
    assert!(!leading.contains("ladrilham"), "{leading}");
    let post_study = render("FixedCommitmentsDoNotTilePostStudyStages");
    assert!(
        post_study.contains(" não cobrem os estágios pós-estudo [4, 5] com cobertura 1.0;"),
        "{post_study}"
    );
    assert!(!post_study.contains("ladrilham"), "{post_study}");
    let fishing = render("CommittedValueOutsideCommissioningWindow");
    assert!(
        fishing.contains("a igualdade de entrega (fishing) fica 0 == 100.5"),
        "{fishing}"
    );
    assert!(!fishing.contains("igualdade de fishing"), "{fishing}");
    let cadence = render("CadenceTransitionInLeadWindow");
    assert!(
        cadence.contains("corresponde a uma antecedência física diferente de cada lado"),
        "{cadence}"
    );
    assert!(!cadence.contains("entrega uma antecedência"), "{cadence}");
    let straddle = render("CommitmentWindowStraddlesHorizon");
    assert!(
        straddle.contains(
            "não pode cobrir ao mesmo tempo a entrega dentro do estudo e a entrega pós-estudo."
        ),
        "{straddle}"
    );
    assert!(
        straddle.contains("duas janelas divididas no fim do horizonte:"),
        "{straddle}"
    );
    assert!(!straddle.contains("divididas no horizonte"), "{straddle}");
}

#[test]
fn pt_br_anticipated_thermal_diagnostics_print_the_decided_wording() {
    let render = |diagnostic: ThermalDiagnostic| PtBr.diagnostic(&Diagnostic::Thermal(diagnostic));
    let sample = |name: &str| render(named_sample(ThermalDiagnostic::samples(), name));
    for legacy_format in [true, false] {
        let missing = render(ThermalDiagnostic::CommitmentsMissing {
            thermal_id: 7,
            legacy_format,
        });
        assert!(
            missing.contains("toda usina termelétrica com despacho antecipado deve ter"),
            "{missing}"
        );
        assert!(!missing.contains("antecipação de despacho"), "{missing}");
        let unanticipated = render(ThermalDiagnostic::CommitmentsForUnanticipatedThermal {
            thermal_id: 7,
            legacy_format,
        });
        assert!(
            unanticipated.contains("não é uma usina termelétrica com despacho antecipado"),
            "{unanticipated}"
        );
        assert!(
            !unanticipated.contains("antecipação de despacho"),
            "{unanticipated}"
        );
    }
    let decision = sample("AnticipatedDecisionOnUnanticipatedThermal");
    assert!(
        decision.contains("que não é uma usina termelétrica com despacho antecipado"),
        "{decision}"
    );
    assert!(!decision.contains("antecipação de despacho"), "{decision}");
    let generation = sample("ThermalGenerationOnAnticipatedThermal");
    assert!(
        generation.contains("referencia uma usina termelétrica com despacho antecipado."),
        "{generation}"
    );
    assert!(
        !generation.contains("antecipação de despacho"),
        "{generation}"
    );
    let lead = PtBr
        .library_warning(
            "sddp.setup.anticipated_thermal_sub_stage_lead",
            &[
                ("thermal_id", WarningValue::UInt(7)),
                ("thermal_name", WarningValue::Text("Angra".to_owned())),
                ("stage", WarningValue::UInt(3)),
            ],
        )
        .expect("the code has a Portuguese text");
    assert!(
        lead.contains("o estágio 3 resulta em uma antecedência de subestágio K=0"),
        "{lead}"
    );
    assert!(!lead.contains("resolve para"), "{lead}");
}

#[test]
fn pt_br_structural_reference_diagnostics_print_the_decided_wording() {
    let structural = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Structural(named_sample(
            StructuralDiagnostic::samples(),
            name,
        )))
    };
    let referential = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Referential(named_sample(
            ReferentialDiagnostic::samples(),
            name,
        )))
    };
    let mixed = structural("BoundaryFileSetsMixed");
    assert!(
        mixed.contains(
            "'boundary_conditions.json', ou o 'initial_conditions.json' obsoleto com um \
             'post_study_stages.json' opcional"
        ),
        "{mixed}"
    );
    assert!(!mixed.contains("obsoleto, com um"), "{mixed}");
    let removed = structural("RemovedFilePresent");
    assert!(
        removed.contains("por meio de linhas direct_mw / reverse_mw que trazem um block_id"),
        "{removed}"
    );
    assert!(!removed.contains("por linhas direct_mw"), "{removed}");
    let undeclared = referential("UndeclaredEntity");
    assert!(
        undeclared
            .contains("referencia, pelo campo 'source_bus_id', o barramento 99, que não existe"),
        "{undeclared}"
    );
    assert!(!undeclared.contains("inexistente"), "{undeclared}");
    let undeclared_term = referential("UndeclaredTermEntity");
    assert!(
        undeclared_term.contains("referencia a UHE 99, que não existe"),
        "{undeclared_term}"
    );
    assert!(
        !undeclared_term.contains("inexistente"),
        "{undeclared_term}"
    );
    let bus = referential("BusWithoutUnitGroup");
    assert!(
        bus.contains("um seletor de barramento indica um dos lados"),
        "{bus}"
    );
    assert!(!bus.contains("nomeia"), "{bus}");
}

#[test]
fn pt_br_stage_graph_diagnostics_print_the_decided_wording() {
    let stages = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Stages(named_sample(
            StagesDiagnostic::samples(),
            name,
        )))
    };
    let missing = stages("NodeScenarioIdMissing");
    assert!(
        missing.contains("tem uma classe externa que ocupa slot, mas não tem scenario_id"),
        "{missing}"
    );
    assert!(!missing.contains("ocupa posição"), "{missing}");
    assert!(!missing.contains("não declara scenario_id"), "{missing}");
    let unexpected = stages("NodeScenarioIdUnexpected");
    assert!(
        unexpected.contains("seu estágio não tem classe externa que ocupe slot"),
        "{unexpected}"
    );
    assert!(!unexpected.contains("ocupe posição"), "{unexpected}");
    let sum = stages("TransitionProbabilitySum");
    assert!(
        sum.contains("as probabilidades das transições de saída do estágio"),
        "{sum}"
    );
    assert!(!sum.contains("probabilidades de saída"), "{sum}");
    let undeclared = stages("NodeStageNotDeclared");
    assert!(
        undeclared.contains(
            "que não é um estágio declarado do estudo; ids declarados de estágio do estudo:"
        ),
        "{undeclared}"
    );
    assert!(!undeclared.contains("do estudo declarado"), "{undeclared}");
    let file = stages("FileOpeningsWithEnumeratedForwards");
    assert!(
        file.contains("não é consumida com a seleção forward enumerada"),
        "{file}"
    );
    assert!(!file.contains("sob"), "{file}");
    let inert = stages("SamplingMethodInert");
    assert!(inert.contains("(inerte com aberturas externas,"), "{inert}");
    assert!(!inert.contains("sob"), "{inert}");
    let spread = PtBr.diagnostic(&Diagnostic::Season(named_sample(
        SeasonDiagnostic::samples(),
        "SeasonDurationSpread",
    )));
    assert!(
        spread.contains("ser uma fração que se sobrepõe a ele e é pelo menos"),
        "{spread}"
    );
    assert!(!spread.contains("que o sobrepõe"), "{spread}");
}

#[test]
fn pt_br_command_summary_lines_print_the_decided_wording() {
    let summary = PtBr::BOUNDARY_DIMENSION_ONLY;
    assert!(
        summary.contains("carregamento verificado apenas pelas dimensões (manifesto"),
        "{summary}"
    );
    assert!(!summary.contains("carga apenas"), "{summary}");
    let validate = PtBr::VALIDATE_BOUNDARY_DIMENSION_ONLY;
    assert!(
        validate.contains("carregamento verificado apenas pelas dimensões (manifesto"),
        "{validate}"
    );
    assert!(!validate.contains("carga apenas"), "{validate}");
    let output = PtBr::VALIDATE_OUTPUT_HELP;
    assert!(
        output.contains(
            "Diretório de saída com a política contra a qual é verificado o carregamento \
             configurado de partida a quente (warm-start), de retomada ou do modo somente simulação"
        ),
        "{output}"
    );
    assert!(!output.contains("contra cuja política"), "{output}");
    let template = PtBr.init_unknown_template("bogus", "1dtoy, other");
    assert!(
        template.starts_with("modelo de caso 'bogus' desconhecido. Modelos de caso disponíveis:"),
        "{template}"
    );
    assert!(!template.contains("caso desconhecido"), "{template}");
    let many = PtBr.policy_warm_start_loaded(12);
    assert!(
        many.contains("12 cortes por estágio carregados da política anterior."),
        "{many}"
    );
    assert!(!many.contains("carregados por estágio"), "{many}");
    let one = PtBr.policy_warm_start_loaded(1);
    assert!(
        one.contains("1 corte por estágio carregado da política anterior."),
        "{one}"
    );
    let thermals = PtBr::INIT_1DTOY_THERMALS_DESCRIPTION;
    assert!(
        thermals.contains("termelétricas com segmentos de custo por partes e limites"),
        "{thermals}"
    );
    assert!(!thermals.contains("(segmentos)"), "{thermals}");
    let config = PtBr::INIT_1DTOY_CONFIG_DESCRIPTION;
    assert!(config.ends_with("e parâmetros da simulação"), "{config}");
    assert!(!config.contains("configurações da simulação"), "{config}");
}

#[test]
fn pt_br_sddp_and_backend_errors_print_the_decided_wording() {
    let sddp = |name: &str| PtBr.sddp_error(&named_sample(sddp_error_samples(), name));
    let wire = sddp("SddpError::WireVersionMismatch");
    assert!(
        wire.contains(
            "versão do formato de serialização incompatível: encoded=3, expected=4; reinicie \
             todos os processos (ranks) com o mesmo binário"
        ),
        "{wire}"
    );
    assert!(!wire.contains("transmissão"), "{wire}");
    let capacity = sddp("SddpError::UnresolvedGenericCapacity");
    assert!(
        capacity.contains("que não tem valor definido na preparação para o estágio 5, patamar 1"),
        "{capacity}"
    );
    assert!(!capacity.contains("valor de preparação"), "{capacity}");
    let basis = sddp("SddpError::BasisShapeMismatch");
    assert!(
        basis.contains("capturada para um PL de dimensões diferentes: num_row=10"),
        "{basis}"
    );
    assert!(
        basis.contains(
            "não pode ocorrer em uma base armazenada compatível com o número de colunas e o \
             número de linhas de base deste PL"
        ),
        "{basis}"
    );
    assert!(!basis.contains("formato diferente"), "{basis}");
    assert!(!basis.contains("inalcançável"), "{basis}");
    assert!(!basis.contains("linhas base"), "{basis}");
    let policy = sddp("SddpError::PolicySoftwareMismatch");
    assert!(
        policy.contains(
            "uma política só pode ser carregada pelo software e pela versão que a gravaram"
        ),
        "{policy}"
    );
    assert!(!policy.contains("só carrega"), "{policy}");
    let backend = |name: &str| PtBr.backend_error(&named_sample(backend_error_samples(), name));
    let missing = backend("BackendError::MissingConfiguration");
    assert!(
        missing.contains(
            "o backend 'tcp' requer uma configuração que está ausente: NOVOMODELO_TCP_HOST"
        ),
        "{missing}"
    );
    assert!(
        !missing.contains("requer configuração ausente"),
        "{missing}"
    );
}

#[test]
fn pt_br_filling_diagnostics_print_the_decided_wording() {
    let hydro = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Hydro(named_sample(
            HydroDiagnostic::samples(),
            name,
        )))
    };
    for (legacy_format, label) in [
        (true, "valor inicial de filling_storage (120.5)"),
        (
            false,
            "valor inicial de storage_hm3 em boundary_conditions.json (120.5)",
        ),
    ] {
        let below = PtBr.diagnostic(&Diagnostic::Hydro(
            HydroDiagnostic::FillingSeedNotBelowDeadVolume {
                hydro_id: 3,
                legacy_format,
                seed: 120.5,
                min_storage_hm3: 100.0,
            },
        ));
        assert!(below.contains(label), "{below}");
        assert!(
            below.contains("o valor inicial deve ser estritamente menor que o volume morto"),
            "{below}"
        );
        assert!(!below.contains("semente"), "{below}");
    }
    let not_empty = hydro("FillingSeedNotEmpty");
    assert!(
        not_empty.contains("valor inicial de storage_hm3 em boundary_conditions.json (5.5)"),
        "{not_empty}"
    );
    assert!(
        not_empty
            .contains("mantém o armazenamento fixo no valor inicial antes de a barragem existir"),
        "{not_empty}"
    );
    assert!(!not_empty.contains("semente"), "{not_empty}");
    let exit = hydro("FillingHydroHasExit");
    assert!(
        exit.contains(
            "está definido em uma usina hidrelétrica com fase de enchimento; uma usina com fase \
             de enchimento só tem entrada"
        ),
        "{exit}"
    );
    assert!(!exit.contains("em fase de enchimento"), "{exit}");
    assert!(!exit.contains("em enchimento"), "{exit}");
    let rises = hydro("HardStorageFloorRises");
    assert!(
        rises.contains("cuja afluência não consiga cobrir a elevação é inviável"),
        "{rises}"
    );
    assert!(!rises.contains("não cobre"), "{rises}");
    let short = PtBr.diagnostic(&Diagnostic::Scenarios(named_sample(
        ScenariosDiagnostic::samples(),
        "FillingScheduleShortOfDeadVolume",
    )));
    assert!(
        short.contains("(min_storage 100 - valor inicial 20)"),
        "{short}"
    );
    assert!(!short.contains("semente"), "{short}");
}

#[test]
fn pt_br_block_bound_diagnostics_print_the_decided_wording() {
    let unknown = PtBr.diagnostic(&Diagnostic::BlockBounds(named_sample(
        BlockBoundsDiagnostic::samples(),
        "StageUnknown",
    )));
    assert!(
        unknown.contains(
            "a substituição de thermal_bounds indica stage_id=9, que não é um estágio declarado \
             do estudo"
        ),
        "{unknown}"
    );
    assert!(!unknown.contains("nomeia"), "{unknown}");
    assert!(!unknown.contains("do estudo declarado"), "{unknown}");
    let constraint = |name: &str| {
        PtBr.diagnostic(&Diagnostic::Constraints(named_sample(
            ConstraintsDiagnostic::samples(),
            name,
        )))
    };
    let evaporation = constraint("EvaporationBlockPastStageLevel");
    assert!(
        evaporation.contains(
            "indica o patamar 2, além da evaporação no nível do estágio, o que exige o modo de \
             patamares cronológicos"
        ),
        "{evaporation}"
    );
    assert!(!evaporation.contains("nomeia"), "{evaporation}");
    assert!(!evaporation.contains("estágio, que exige"), "{evaporation}");
    let interior = constraint("StorageReferenceInterior");
    assert!(
        interior.contains("corresponde a uma fronteira interior, o que exige"),
        "{interior}"
    );
    assert!(!interior.contains("resolve para"), "{interior}");
}

#[test]
fn pt_br_inflow_seeding_diagnostics_print_the_decided_wording() {
    let seeding = |name: &str| {
        PtBr.diagnostic(&Diagnostic::InflowSeeding(named_sample(
            InflowSeedingDiagnostic::samples(),
            name,
        )))
    };
    let annual = seeding("AnnualComponentNotMonthly");
    assert!(
        annual.contains(
            "12 linhas de componente anual de afluência com um ciclo sazonal semanal; o modelo \
             PAR(p)-A (a extensão anual, de memória longa) é, por concepção, exclusivo do ciclo \
             mensal"
        ),
        "{annual}"
    );
    assert!(!annual.contains("sob um ciclo"), "{annual}");
    assert!(!annual.contains("por projeto"), "{annual}");
    let partial = seeding("PartialCurrentPeriod");
    assert!(
        partial.contains("tem apenas a fração 0.5 coberta por inflow_history/recent_inflows"),
        "{partial}"
    );
    assert!(!partial.contains("é coberto apenas"), "{partial}");
    let unresolved = seeding("FirstSeasonUnresolved");
    assert!(
        unresolved.contains("as defasagens iniciais de afluência são inicializadas em 0"),
        "{unresolved}"
    );
    assert!(!unresolved.contains("semente"), "{unresolved}");
    let singular = PtBr.diagnostic(&Diagnostic::Scenarios(named_sample(
        ScenariosDiagnostic::samples(),
        "ArCoefficientClosureSingular",
    )));
    assert!(
        singular.contains(
            "constatou que o fechamento da autocorrelação periódica é singular para os \
             coeficientes AR"
        ),
        "{singular}"
    );
    assert!(!singular.contains("encontrou"), "{singular}");
}

#[test]
fn pt_br_post_study_diagnostics_print_the_decided_wording() {
    let calendar_unused = PtBr.diagnostic(&Diagnostic::PostStudyFormat(named_sample(
        PostStudyFormatDiagnostic::samples(),
        "ThermalCalendarUnused",
    )));
    assert!(
        calendar_unused.contains(
            "mas nenhuma usina termelétrica tem despacho antecipado; a chave não tem efeito sem \
             uma usina termelétrica com despacho antecipado."
        ),
        "{calendar_unused}"
    );
    assert!(
        !calendar_unused.contains("antecipação de despacho"),
        "{calendar_unused}"
    );
    let padded = PtBr.diagnostic(&Diagnostic::PostStudyFormat(named_sample(
        PostStudyFormatDiagnostic::samples(),
        "TravelTimeArcWithoutWaterCalendar",
    )));
    assert!(
        padded.contains("o calendário térmico é estendido para cobrir o tempo de viagem"),
        "{padded}"
    );
    assert!(!padded.contains("completado"), "{padded}");
    let defluences = PtBr.diagnostic(&Diagnostic::TravelTime(named_sample(
        TravelTimeDiagnostic::samples(),
        "DefluencesUncovered",
    )));
    assert!(
        defluences.contains("forneça janelas de defluência pré-estudo contíguas que terminem em"),
        "{defluences}"
    );
    assert!(!defluences.contains("liberação"), "{defluences}");
    let span = PtBr.diagnostic(&Diagnostic::PostStudyCalendar(named_sample(
        PostStudyCalendarDiagnostic::samples(),
        "StageSpanNotPositive",
    )));
    assert!(
        span.contains("valor que é arredondado para um intervalo não positivo de dias inteiros"),
        "{span}"
    );
    assert!(!span.contains("valor que arredonda"), "{span}");
    let pumping = PtBr.diagnostic(&Diagnostic::Pumping(named_sample(
        PumpingDiagnostic::samples(),
        "EndpointNotOperating",
    )));
    assert!(
        pumping.contains("(antes de entry_stage_id, a partir de exit_stage_id, ou em enchimento)"),
        "{pumping}"
    );
    assert!(!pumping.contains("em ou após"), "{pumping}");
}

fn sddp_error_samples() -> Vec<(&'static str, SddpError)> {
    vec![
        (
            "SddpError::Solver",
            SddpError::Solver(SolverError::NumericalDifficulty {
                message: "numerical difficulties".to_string(),
            }),
        ),
        (
            "SddpError::Communication",
            SddpError::Communication(CommError::InvalidRoot { root: 4, size: 2 }),
        ),
        (
            "SddpError::Stochastic",
            SddpError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            ))),
        ),
        (
            "SddpError::Io",
            SddpError::Io(LoadError::json(
                "stages.json",
                &serde::de::Error::custom("unexpected end of input"),
            )),
        ),
        (
            "SddpError::Validation",
            SddpError::Validation(ValidationReason::Internal(
                "unsupported stopping rule".to_owned(),
            )),
        ),
        (
            "SddpError::LpIndexOverflow",
            SddpError::LpIndexOverflow {
                stage_id: 7,
                dimension: "row index",
                value: 2_147_483_648,
            },
        ),
        (
            "SddpError::Infeasible",
            SddpError::Infeasible {
                stage: 5,
                iteration: 3,
                scenario: 47,
            },
        ),
        (
            "SddpError::NonFiniteGenericConstraint",
            SddpError::NonFiniteGenericConstraint {
                constraint_id: 7,
                location: "the upper bound",
                value: f64::INFINITY,
                stage: 5,
                block: 1,
                iteration: 3,
                scenario: 47,
            },
        ),
        (
            "SddpError::UnresolvedGenericCapacity",
            SddpError::UnresolvedGenericCapacity {
                constraint_id: 7,
                hydro_id: 14,
                stage: 5,
                block: 1,
            },
        ),
        (
            "SddpError::Simulation",
            SddpError::Simulation(SimulationError::ChannelClosed),
        ),
        (
            "SddpError::BasisShapeMismatch",
            SddpError::BasisShapeMismatch {
                num_row: 10,
                total_basic: 9,
                col_basic: 4,
                row_basic: 5,
            },
        ),
        (
            "SddpError::WireVersionMismatch",
            SddpError::WireVersionMismatch {
                encoded: 3,
                expected: 4,
            },
        ),
        (
            "SddpError::PolicySoftwareMismatch",
            SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.1.0".to_string(),
            },
        ),
        (
            "SddpError::CheckpointWrite",
            SddpError::CheckpointWrite {
                iteration: 2,
                source: OutputError::serialization("stage_cuts", "buffer too large"),
            },
        ),
    ]
}

fn simulation_error_samples() -> Vec<(&'static str, SimulationError)> {
    vec![
        (
            "SimulationError::LpInfeasible",
            SimulationError::LpInfeasible {
                scenario_id: 5,
                stage_id: 3,
                solver_message: "primal infeasible".to_string(),
            },
        ),
        (
            "SimulationError::SolverError",
            SimulationError::SolverError {
                scenario_id: 10,
                stage_id: 7,
                solver_message: "numerical difficulties".to_string(),
            },
        ),
        (
            "SimulationError::NonFiniteGenericConstraint",
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 2,
                stage_id: 1,
                block: 0,
                constraint_id: 7,
                location: "the active_when condition",
                value: f64::NAN,
            },
        ),
        (
            "SimulationError::Communication",
            SimulationError::Communication(CommError::InvalidCommunicator),
        ),
        (
            "SimulationError::ChannelClosed",
            SimulationError::ChannelClosed,
        ),
        (
            "SimulationError::Stochastic",
            SimulationError::Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            ))),
        ),
        (
            "SimulationError::InvalidConfiguration",
            SimulationError::InvalidConfiguration("zero scenarios".to_string()),
        ),
    ]
}

fn stochastic_error_samples() -> Vec<(&'static str, StochasticError)> {
    vec![
        (
            "StochasticError::InvalidParParameters",
            StochasticError::InvalidParParameters {
                hydro_id: 12,
                stage_id: 3,
                reason: InvalidParParametersReason::Internal(
                    "coefficient matrix is singular".to_owned(),
                ),
            },
        ),
        (
            "StochasticError::InvalidCorrelation",
            StochasticError::InvalidCorrelation {
                profile_name: "se_ne_correlation".to_string(),
                reason: InvalidCorrelationReason::Internal(
                    "off-diagonal entry 1.5 is outside [-1.0, 1.0]".to_owned(),
                ),
            },
        ),
        (
            "StochasticError::InsufficientData",
            StochasticError::from(InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            )),
        ),
        (
            "StochasticError::UnsupportedNoiseMethod",
            StochasticError::UnsupportedNoiseMethod {
                method: "sobol".to_string(),
                stage_id: 4,
                reason: UnsupportedNoiseMethodReason::Internal("dimension is too large".to_owned()),
            },
        ),
        (
            "StochasticError::DimensionExceedsCapacity",
            StochasticError::DimensionExceedsCapacity {
                dim: 70,
                max_dim: 64,
                method: "sobol".to_string(),
            },
        ),
        (
            "StochasticError::MissingScenarioSource",
            StochasticError::MissingScenarioSource {
                scheme: "historical".to_string(),
                reason: "inflow_history.parquet is absent".to_string(),
            },
        ),
    ]
}

fn policy_load_error_samples() -> Vec<(&'static str, FullFcfLoadError)> {
    let missing = |kind| FullFcfLoadError::MissingPolicyDirectory {
        kind,
        path: "out/policy".into(),
    };
    vec![
        (
            "FullFcfLoadError::MissingPolicyDirectory(WarmStart)",
            missing(FullFcfLoadKind::WarmStart),
        ),
        (
            "FullFcfLoadError::MissingPolicyDirectory(Resume)",
            missing(FullFcfLoadKind::Resume),
        ),
        (
            "FullFcfLoadError::MissingPolicyDirectory(SimulationOnly)",
            missing(FullFcfLoadKind::SimulationOnly),
        ),
        (
            "FullFcfLoadError::Read",
            FullFcfLoadError::Read {
                source: OutputError::serialization(
                    "checkpoint_manifest",
                    "missing file identifier",
                ),
            },
        ),
        (
            "FullFcfLoadError::Refused",
            FullFcfLoadError::Refused(SddpError::PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.1.0".to_string(),
            }),
        ),
        (
            "FullFcfLoadError::FcfConstruction",
            FullFcfLoadError::FcfConstruction {
                kind: FullFcfLoadKind::Resume,
                source: SddpError::Validation(ValidationReason::Internal(
                    "state_dimension mismatch".to_owned(),
                )),
            },
        ),
    ]
}

#[test]
fn pt_br_policy_load_errors_differ_from_en() {
    for (name, err) in policy_load_error_samples() {
        assert_ne!(
            collapse_whitespace(&En.policy_load_error(&err)),
            collapse_whitespace(&PtBr.policy_load_error(&err)),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_sddp_errors_differ_from_en() {
    let sddp = sddp_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.sddp_error(&err), PtBr.sddp_error(&err)));
    let simulation = simulation_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.simulation_error(&err), PtBr.simulation_error(&err)));
    let stochastic = stochastic_error_samples()
        .into_iter()
        .map(|(name, err)| (name, En.stochastic_error(&err), PtBr.stochastic_error(&err)));
    for (name, en, pt) in sddp.chain(simulation).chain(stochastic) {
        if is_identical_allowed(name) {
            continue;
        }
        assert_ne!(
            collapse_whitespace(&en),
            collapse_whitespace(&pt),
            "{name}: the Portuguese text equals the English text"
        );
    }
}

#[test]
fn pt_br_rank_checked_artifacts_are_each_translated() {
    for (en, pt) in En::RANK_CHECKED_ARTIFACTS
        .iter()
        .zip(PtBr::RANK_CHECKED_ARTIFACTS)
    {
        assert_ne!(*en, pt, "{en}: the Portuguese name equals the English name");
    }
}

#[test]
fn progress_bar_labels_align_in_both_locales() {
    let bar_column = |template: &str| {
        let bar = template.find("{bar").expect("template has a bar");
        template[..bar].chars().count()
    };
    assert_eq!(
        bar_column(En::TRAINING_TEMPLATE),
        bar_column(En::SIMULATION_TEMPLATE)
    );
    assert_eq!(
        bar_column(PtBr::TRAINING_TEMPLATE),
        bar_column(PtBr::SIMULATION_TEMPLATE)
    );
}

#[test]
fn version_labels_align_in_both_locales() {
    for labels in [
        [
            En::VERSION_SOLVER_LABEL,
            En::VERSION_COMM_LABEL,
            En::VERSION_CODECS_LABEL,
            En::VERSION_ARCH_LABEL,
            En::VERSION_BUILD_LABEL,
        ],
        [
            PtBr::VERSION_SOLVER_LABEL,
            PtBr::VERSION_COMM_LABEL,
            PtBr::VERSION_CODECS_LABEL,
            PtBr::VERSION_ARCH_LABEL,
            PtBr::VERSION_BUILD_LABEL,
        ],
    ] {
        let widths = labels.map(|label| label.chars().count());
        assert!(
            widths.iter().all(|&w| w == widths[0]),
            "version labels {labels:?} have widths {widths:?}"
        );
    }
}

#[test]
fn pt_br_value_lists_name_every_value() {
    fn names<E: ValueEnum>() -> Vec<String> {
        E::value_variants()
            .iter()
            .filter_map(ValueEnum::to_possible_value)
            .map(|value| value.get_name().to_owned())
            .collect()
    }
    fn default_of(command: &clap::Command, id: &str) -> String {
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == id)
            .expect("the argument exists");
        arg.get_default_values()[0].to_string_lossy().into_owned()
    }

    let root = crate::help::command();
    let run = root.find_subcommand("run").expect("run subcommand");
    let export = root
        .find_subcommand("schema")
        .and_then(|schema| schema.find_subcommand("export"))
        .expect("schema export subcommand");
    let args = [
        (
            default_of(&root, "color"),
            names::<ColorWhen>(),
            PtBr::COLOR_HELP,
            PtBr::COLOR_LONG_HELP,
        ),
        (
            default_of(run, "comm_backend"),
            names::<CommBackendArg>(),
            PtBr::RUN_COMM_BACKEND_HELP,
            PtBr::RUN_COMM_BACKEND_LONG_HELP,
        ),
        (
            default_of(export, "output_dir"),
            Vec::new(),
            PtBr::SCHEMA_OUTPUT_DIR_HELP,
            PtBr::SCHEMA_OUTPUT_DIR_LONG_HELP,
        ),
    ];
    for (default, values, short, long) in args {
        let default_label = format!("[padrão: {default}]");
        assert!(
            short.contains(&default_label),
            "{short}: no {default_label}"
        );
        assert!(long.contains(&default_label), "{long}: no {default_label}");
        if values.is_empty() {
            continue;
        }
        let list = format!("[valores possíveis: {}]", values.join(", "));
        assert!(short.contains(&list), "{short}: no {list}");
        for value in &values {
            let line = format!("- {value}:");
            assert!(long.contains(&line), "{long}: no `{line}` line");
        }
    }
}

#[test]
fn pt_br_text_is_precomposed() {
    for (file, source) in PT_BR_SOURCES {
        assert!(
            !source.chars().any(|c| ('\u{300}'..='\u{36f}').contains(&c)),
            "{file} contains a combining accent; write precomposed characters"
        );
    }
}
