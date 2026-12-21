//! Terminal text catalog: one trait per text area, implemented by [`en::En`] and [`pt_br::PtBr`].
//! Both locales always compile so a missing catalog item fails the build; the `pt-br` feature
//! selects which one the [`Active`] re-export names.

use std::fmt::{self, Display};

use novomodelo_comm::{BackendError, CommError};
use novomodelo_core::ValidationError;
use novomodelo_io::validation::EntityLocator;
use novomodelo_io::validation::diagnostic::Diagnostic;
use novomodelo_io::{
    ConstraintReason, LoadError, OutputError, ParseDetail, SchemaReason, StatisticsError,
};
use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadError;
use novomodelo_sddp::validation_reason::{InflowResidualWarning, PolicyLoadWarning};
use novomodelo_sddp::{
    DroppedSourceDetail, ParOrderDetail, SddpError, SimulationError, ValidationReason,
};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason, StochasticError,
    UnsupportedNoiseMethodReason,
};

pub mod en;
pub mod pt_br;

/// Rendering of numbers in terminal text.
pub trait NumberText {
    /// Scientific notation with six significant digits.
    fn num_sci(&self, v: f64) -> String;

    /// Fixed-point notation with `decimals` digits after the decimal separator.
    fn num_fixed(&self, v: f64, decimals: usize) -> String;
}

/// Text of the progress bars and the log-mode progress lines.
pub trait ProgressText {
    const TRAINING_TEMPLATE: &'static str;
    const SIMULATION_TEMPLATE: &'static str;
    const LB_LABEL: &'static str;
    const UB_LABEL: &'static str;
    const GAP_LABEL: &'static str;
    const FWD_LABEL: &'static str;
    const BWD_LABEL: &'static str;
    const LP_AVG_LABEL: &'static str;
    const TRAINING_BAR_STARTING: &'static str;
    const TRAINING_BAR_DONE: &'static str;
    const SIMULATION_BAR_DONE: &'static str;
    const TRAINING_LOG_LABEL: &'static str;
    const SIMULATION_LOG_LABEL: &'static str;
    fn simulation_bar_starting(&self, ranks: u32, threads_per_rank: u32) -> String;
    /// Shared by the bar message and the log-mode line, so the two modes cannot drift.
    fn iteration_status(
        &self,
        lower_bound: f64,
        upper_bound: f64,
        gap_percent: f64,
        forward_ms: u64,
        backward_ms: u64,
    ) -> String;
    fn training_bar_finished(&self, final_lower_bound: f64, final_upper_bound: f64) -> String;
    /// Shared by the bar message and the log-mode line.
    fn lp_avg(&self, avg_ms: f64) -> String;
    fn training_log_starting(&self, max_iterations: u64) -> String;
    fn simulation_log_starting(
        &self,
        n_scenarios: u32,
        ranks: u32,
        threads_per_rank: u32,
    ) -> String;
    fn training_log_prefix(&self, iteration: u64, max_iterations: u64) -> String;
    fn training_log_line(
        &self,
        iteration: u64,
        max_iterations: u64,
        status: impl Display,
        time_cell: impl Display,
    ) -> String;
    fn simulation_log_line(
        &self,
        scenarios_complete: u32,
        scenarios_total: u32,
        avg_lp: impl Display,
        time_cell: impl Display,
    ) -> String;
}

/// Text of the run summary blocks.
pub trait SummaryText {
    const EXECUTION_HEADER: &'static str;
    const EXECUTION_SOLVER_LABEL: &'static str;
    const EXECUTION_BACKEND_LABEL: &'static str;
    const EXECUTION_HOST_LABEL: &'static str;
    const EXECUTION_THREADS_LABEL: &'static str;
    const EXECUTION_LAYOUT_LABEL: &'static str;
    const EXECUTION_SLURM_LABEL: &'static str;
    const EXECUTION_BACKEND_LOCAL: &'static str;
    fn execution_solver(&self, name: impl Display, version: Option<impl Display>) -> String;
    fn execution_backend(&self, detail: impl Display) -> String;
    fn execution_mpi(&self, runtime: Option<(impl Display, impl Display)>) -> String;
    fn execution_host(&self, host: impl Display) -> String;
    fn execution_threads(&self, n_threads: usize) -> String;
    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String;
    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String;
    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String;
    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String;
    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String;

    const HYDRO_MODELS_HEADER: &'static str;
    const HYDRO_PRODUCTION_LABEL: &'static str;
    const HYDRO_EVAPORATION_LABEL: &'static str;
    /// Plane-source qualifiers belong to the model provenance section, not here.
    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String;
    /// Reference-volume source qualifiers belong to the model provenance section, not here.
    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String;

    const SETUP_HEADER: &'static str;
    const SETUP_LOAD_LABEL: &'static str;
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str;
    const SETUP_PRODUCTION_FIT_LABEL: &'static str;
    const SETUP_EVAPORATION_FIT_LABEL: &'static str;
    const SETUP_BROADCAST_LABEL: &'static str;
    fn setup_load(&self, duration: impl Display) -> String;
    fn setup_stochastic_fit(&self, duration: impl Display) -> String;
    fn setup_production_fit(&self, duration: impl Display) -> String;
    fn setup_evaporation_fit(&self, duration: impl Display) -> String;
    fn setup_broadcast(&self, duration: impl Display) -> String;

    const PROVENANCE_HEADER: &'static str;
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str;
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str;
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str;
    const PROVENANCE_CORRELATION_LABEL: &'static str;
    const PROVENANCE_OPENING_TREE_LABEL: &'static str;
    const PROVENANCE_AR_MAX_ORDER_LABEL: &'static str;
    fn provenance_estimation_path(&self, path: impl Display) -> String;
    fn provenance_seasonal_stats(&self, source: impl Display) -> String;
    /// The AR method and order are appended only when both are known.
    fn provenance_ar_coefficients(
        &self,
        source: impl Display,
        method: Option<impl Display>,
        max_order: Option<usize>,
    ) -> String;
    fn provenance_correlation(&self, source: impl Display) -> String;
    fn provenance_opening_tree(&self, source: impl Display) -> String;

    const BOUNDARY_HEADER: &'static str;
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str;
    const BOUNDARY_SOURCE_LABEL: &'static str;
    const BOUNDARY_RECONCILIATION_LABEL: &'static str;
    const BOUNDARY_DROPPED_LABEL: &'static str;
    const BOUNDARY_DIMENSION_ONLY: &'static str;
    fn boundary_cuts_loaded(
        &self,
        loaded: usize,
        active: usize,
        boundary_date: impl Display,
    ) -> String;
    fn boundary_source(&self, path: impl Display) -> String;
    fn boundary_reconciliation(&self, detail: impl Display) -> String;
    fn boundary_dropped(&self, detail: impl Display) -> String;
    fn boundary_tally(
        &self,
        copied: usize,
        mapped_by_date: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
    ) -> String;

    const TRAINING_COMPLETE_PREFIX: &'static str;
    const TRAINING_LOWER_BOUND_LABEL: &'static str;
    const TRAINING_UPPER_BOUND_LABEL: &'static str;
    const TRAINING_GAP_LABEL: &'static str;
    const TRAINING_GAP_STARTED_AT: &'static str;
    const TRAINING_POLICY_ROWS_LABEL: &'static str;
    const TRAINING_POLICY_PER_STAGE_UNIT: &'static str;
    const TRAINING_POLICY_LOADED_BOUNDARY_LABEL: &'static str;
    const TRAINING_ROWS_IN_LP_LABEL: &'static str;
    /// Shared by the training and simulation summaries.
    const LP_SOLVES_LABEL: &'static str;
    const TRAINING_AVG_ITER_LABEL: &'static str;
    const TRAINING_TIME_SPLIT_FORWARD_PREFIX: &'static str;
    const TRAINING_TIME_SPLIT_BACKWARD_PREFIX: &'static str;
    const TRAINING_TIME_SPLIT_SERIAL_PREFIX: &'static str;
    const TRAINING_PHASE_SOLVE_LABEL: &'static str;
    const TRAINING_PHASE_WAIT_LABEL: &'static str;
    const TRAINING_SERIAL_ALLREDUCE_LABEL: &'static str;
    const TRAINING_SERIAL_SYNC_LABEL: &'static str;
    fn training_complete(&self, duration: impl Display) -> String;
    fn training_iterations(&self, iterations: u64, detail: impl Display) -> String;
    fn training_converged_at(&self, iteration: u64) -> String;
    fn training_lower_bound(&self, lower_bound: f64) -> String;
    fn training_upper_bound(&self, upper_bound: f64, upper_bound_std: f64) -> String;
    fn training_gap(&self, gap_percent: f64, initial_gap_percent: Option<f64>) -> String;
    /// `loaded` is zero when no boundary policy was loaded.
    fn training_policy_rows(
        &self,
        active: u64,
        generated: u64,
        loaded: u64,
        mean_active_per_stage: Option<f64>,
    ) -> String;
    fn training_rows_in_lp(&self, mean: f64, max: u64, solve_count: u64) -> String;
    fn lp_solves(&self, total: u64, first_try: u64, retried: u64, failed: u64) -> String;
    fn training_avg_iter(&self, avg_ms: f64) -> String;
    fn training_time_split_forward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String;
    fn training_time_split_backward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String;
    fn training_time_split_serial(
        &self,
        duration: impl Display,
        pct: impl Display,
        breakdown: impl Display,
    ) -> String;
    fn training_phase_solve_wait(
        &self,
        solve: impl Display,
        wait: impl Display,
        wait_pct: impl Display,
    ) -> String;
    /// The allreduce and sync parts are present only on runs where they are nonzero.
    fn training_serial_breakdown(
        &self,
        bound: impl Display,
        selection: impl Display,
        allreduce: Option<impl Display>,
        sync: Option<impl Display>,
        other: impl Display,
    ) -> String;

    const SIMULATION_COMPLETE_PREFIX: &'static str;
    const SIMULATION_EXPECTED_COST_LABEL: &'static str;
    const SIMULATION_EXPECTED_COST_STD: &'static str;
    const SIMULATION_AVG_SCENARIO_LABEL: &'static str;
    const SIMULATION_TIME_SPLIT_SOLVER_PREFIX: &'static str;
    const SIMULATION_TIME_SPLIT_OTHER_PREFIX: &'static str;
    fn simulation_complete(&self, duration: impl Display) -> String;
    fn simulation_scenarios(&self, n_scenarios: u32) -> String;
    fn simulation_completed(&self, completed: u32) -> String;
    fn simulation_expected_cost(&self, mean: f64, ci95: f64, std_dev: f64) -> String;
    fn simulation_avg_scenario(&self, avg_secs: f64) -> String;
    fn simulation_time_split_solver(&self, duration: impl Display, pct: f64) -> String;
    fn simulation_time_split_other(&self, duration: impl Display, pct: f64) -> String;

    const OUTPUT_WRITTEN_LABEL: &'static str;
    const STATISTICS_WRITTEN_LABEL: &'static str;
    fn output_write_duration(&self, write_secs: f64) -> String;
}

/// Text of the terminal diagnostics.
pub trait ErrorText {
    const ERROR_LABEL: &'static str;
    const WARNING_LABEL: &'static str;
    const VALIDATE_HINT: &'static str;
    const IO_HINT: &'static str;
    const SOLVER_HINT: &'static str;
    const INTERNAL_HINT: &'static str;
    const REPORT_HINT: &'static str;
    const PEER_FAILURE_MESSAGE: &'static str;
    const PEER_FAILURE_CONTEXT: &'static str;
    const TRACING_WARN_LABEL: &'static str;
    const TRACING_ERROR_LABEL: &'static str;
    fn io_error(&self, context: impl Display, source: impl Display) -> String;
    fn backend_error(&self, err: &BackendError) -> String;
    fn comm_error(&self, err: &CommError) -> String;
    fn sddp_error(&self, err: &SddpError) -> String;
    fn simulation_error(&self, err: &SimulationError) -> String;
    fn stochastic_error(&self, err: &StochasticError) -> String;
    fn policy_load_error(&self, err: &FullFcfLoadError) -> String;
    fn checkpoint_write_prefix(&self, iteration: u64) -> String;
    fn forward_pass_export_write_prefix(&self, iteration: u64) -> String;
    fn lp_infeasible(&self, stage: usize, iteration: u64, scenario: usize) -> String;
    fn load_error(&self, err: &LoadError) -> String;
    fn output_error(&self, err: &OutputError) -> String;
    fn statistics_error(&self, err: &StatisticsError) -> String;
    fn validation_header(&self, errors: usize, warnings: usize, path: impl Display) -> String;
    fn validate_serialize_error(&self, err: impl Display) -> String;
    fn case_dir_not_found(&self, path: impl Display) -> String;
    fn schema_generation_failed(&self, err: impl Display) -> String;
    fn schema_serialization_error(&self, filename: impl Display, source: impl Display) -> String;

    const INIT_TEMPLATE_ARG_MISSING: &'static str;
    const INIT_DIRECTORY_ARG_MISSING: &'static str;
    fn init_unknown_template(&self, name: impl Display, available: impl Display) -> String;
    fn init_directory_not_empty(&self, path: impl Display) -> String;
    fn init_directory_not_empty_context(&self, path: impl Display) -> String;
    fn init_creating_directory(&self, path: impl Display) -> String;

    const ROOT_CONFIG_MISSING: &'static str;
    fn rank_panicked(&self, rank: usize) -> String;
    fn rank_prefix(&self, rank: usize) -> String;
    fn solver_stats_counter_overflow(&self, label: impl Display, value: u64) -> String;
    fn training_failed_trace(&self, iterations: u64, error: impl Display) -> String;

    const BOUNDARY_POLICY_MISSING: &'static str;
    fn boundary_reconciliation_write_failed(&self, err: impl Display) -> String;
    fn solver_init_failed(&self, solver: impl Display, err: impl Display) -> String;
    fn post_training_barrier_error(&self, err: impl Display) -> String;
    fn training_stats_allreduce_error(&self, err: impl Display) -> String;
    fn signal_handler_registration_failed(&self, err: impl Display) -> String;
    fn signal_reraise_failed(&self, signal: usize, err: impl Display) -> String;
    fn rank_agreement_error(&self, err: impl Display) -> String;
    fn output_dir_not_shared(&self, output_dir: impl Display) -> String;

    const SIMULATION_DRAIN_PANICKED: &'static str;
    const SIMULATION_PEER_FAILED: &'static str;
    const SETUP_PEER_FAILED: &'static str;
    const PEER_RANK_CONTEXT: &'static str;
    const SIMULATION_PATH_CONTEXT: &'static str;
    const SIMULATION_SOLVER_STATS_CONTEXT: &'static str;
    fn simulation_pool_init_failed(&self, solver: impl Display, err: impl Display) -> String;
    fn post_simulation_barrier_error(&self, err: impl Display) -> String;
    fn simulation_cost_aggregation_error(&self, err: impl Display) -> String;
    fn simulation_metadata_count_allreduce_error(&self, err: impl Display) -> String;
    fn simulation_metadata_time_allreduce_error(&self, err: impl Display) -> String;
    fn length_exchange_error(&self, context: impl Display, err: impl Display) -> String;
    fn simulation_path_gather_error(&self, err: impl Display) -> String;
    fn simulation_solver_stats_allreduce_error(&self, err: impl Display) -> String;
    fn simulation_solver_stats_gather_error(&self, err: impl Display) -> String;

    const CASE_DIR_DOES_NOT_EXIST: &'static str;
    const RAYON_ZERO_THREADS: &'static str;
    const RAYON_POOL_INIT_FAILED: &'static str;
    const STOCHASTIC_CONTEXT_MISSING_ON_ROOT: &'static str;
    const HYDRO_MODELS_MISSING_ON_ROOT: &'static str;
    const PRE_TRAINING_EXPORT_FAILED: &'static str;
    const ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN: &'static str;
    /// Entry `i` names element `i` of the rank fingerprint array: a locale changes the text, never the length or order.
    const RANK_CHECKED_ARTIFACTS: [&'static str; 8];
    fn non_root_hydro_preprocessing_error(&self, err: impl Display) -> String;
    fn rank_fingerprint_exchange_failed(&self, err: impl Display) -> String;
    /// `what` is an entry of `RANK_CHECKED_ARTIFACTS`; the fingerprints render as `0x`-prefixed 16-digit hex.
    fn rank_fingerprint_mismatch(&self, what: impl Display, min: u64, max: u64) -> String;
    fn post_export_barrier_error(&self, err: impl Display) -> String;
    fn hydro_model_summary_write_failed(&self, err: impl Display) -> String;
    fn provenance_report_write_failed(&self, err: impl Display) -> String;
    fn scaling_report_write_failed(&self, err: impl Display) -> String;
    fn stochastic_export_failed(&self, msg: impl Display) -> String;

    const BROADCAST_ROOT_FAILED: &'static str;
    const BROADCAST_ROOT_VALUE_LOST: &'static str;
    fn broadcast_serialization_error(&self, err: impl Display) -> String;
    fn broadcast_length_error(&self, err: impl Display) -> String;
    fn broadcast_length_conversion_error(&self, err: impl Display) -> String;
    fn broadcast_data_error(&self, err: impl Display) -> String;
    fn broadcast_deserialization_error(&self, err: impl Display) -> String;

    /// Parse-error pieces arrive already quoted and styled; a locale orders words around them and never styles.
    const PARSE_TIP_LABEL: &'static str;
    fn parse_invalid_value(&self, value: impl Display, arg: impl Display) -> String;
    fn parse_missing_value(&self, arg: impl Display) -> String;
    fn parse_value_validation(
        &self,
        value: impl Display,
        arg: impl Display,
        detail: impl Display,
    ) -> String;
    fn parse_possible_values(&self, list: impl Display) -> String;
    fn parse_similar_values(&self, count: usize, list: impl Display) -> String;
    fn parse_try_help(&self, flag: impl Display) -> String;
    const PARSE_MISSING_REQUIRED: &'static str;
    fn parse_unknown_argument(&self, arg: impl Display) -> String;
    fn parse_unknown_subcommand(&self, name: impl Display) -> String;
    fn parse_argument_conflict(&self, arg: impl Display, prior: impl Display) -> String;
    fn parse_argument_repeated(&self, arg: impl Display) -> String;
    fn parse_similar_arguments(&self, count: usize, list: impl Display) -> String;
    fn parse_similar_subcommands(&self, count: usize, list: impl Display) -> String;
    fn parse_trailing_value_tip(&self, arg: impl Display, suggestion: impl Display) -> String;
    fn parse_integer_error(&self, err: &std::num::ParseIntError) -> String;
    fn parse_out_of_range(&self, value: i64, min: i64, max: i64) -> String;
    fn parse_subcommand_argument_tip(&self, usage: impl Display) -> String;
    fn parse_double_dash_tip(&self, subcommand: impl Display, dashes: impl Display) -> String;
    fn parse_missing_subcommand(&self, name: impl Display) -> String;
    fn parse_subcommand_values(&self, list: impl Display) -> String;
    fn parse_unexpected_value(&self, value: impl Display, arg: impl Display) -> String;
    fn parse_argument_conflicts(&self, arg: impl Display) -> String;
    const PARSE_INVALID_UTF8: &'static str;
}

/// A tracing field value captured for a coded library warning.
#[derive(Debug)]
pub enum WarningValue {
    Int(i64),
    UInt(u64),
    Float(f64),
    Bool(bool),
    Text(String),
}

impl Display for WarningValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => v.fmt(f),
            Self::UInt(v) => v.fmt(f),
            Self::Float(v) => v.fmt(f),
            Self::Bool(v) => v.fmt(f),
            Self::Text(v) => v.fmt(f),
        }
    }
}

/// Text of the library's validation findings.
pub trait DiagnosticText {
    /// Renders a library validation finding.
    fn diagnostic(&self, diagnostic: &Diagnostic) -> String;

    /// Renders the `(entity)` head of a finding's line from the entry's typed locator when it has
    /// one, else the recorded `entity` string verbatim.
    fn entity(&self, locator: Option<&EntityLocator>, entity: Option<&str>) -> Option<String>;

    /// Renders a coded library tracing warning from its `arg.*` values in site order; `None`
    /// leaves the stock English text, which a locale returns for an unknown code or for
    /// arguments it cannot read.
    fn library_warning(&self, code: &str, args: &[(&'static str, WarningValue)]) -> Option<String>;
}

/// Text of the non-diagnostic status lines.
pub trait CommandText {
    fn validate_valid_case(
        &self,
        buses: usize,
        hydros: usize,
        thermals: usize,
        lines: usize,
    ) -> String;
    fn validate_boundary_priced(
        &self,
        boundary_date: impl Display,
        cuts: usize,
        active: usize,
    ) -> String;
    const VALIDATE_BOUNDARY_DIMENSION_ONLY: &'static str;
    fn validate_boundary_reconciliation(&self, detail: impl Display) -> String;

    const BANNER_TAGLINE: &'static str;

    const VERSION_SOLVER_LABEL: &'static str;
    const VERSION_COMM_LABEL: &'static str;
    const VERSION_CODECS_LABEL: &'static str;
    const VERSION_ARCH_LABEL: &'static str;
    const VERSION_BUILD_LABEL: &'static str;
    fn version_solver(&self, name: impl Display, version: impl Display) -> String;
    fn version_comm(&self, backend: impl Display) -> String;
    fn version_codecs(&self, codecs: impl Display) -> String;
    fn version_arch(&self, arch: impl Display, os: impl Display) -> String;
    fn version_build(&self, profile: impl Display) -> String;

    fn schema_exported(&self, count: usize, output_dir: impl Display) -> String;

    const INIT_1DTOY_DESCRIPTION: &'static str;
    const INIT_1DTOY_CONFIG_DESCRIPTION: &'static str;
    const INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION: &'static str;
    const INIT_1DTOY_PENALTIES_DESCRIPTION: &'static str;
    const INIT_1DTOY_STAGES_DESCRIPTION: &'static str;
    const INIT_1DTOY_BUSES_DESCRIPTION: &'static str;
    const INIT_1DTOY_HYDROS_DESCRIPTION: &'static str;
    const INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION: &'static str;
    const INIT_1DTOY_LINES_DESCRIPTION: &'static str;
    const INIT_1DTOY_THERMALS_DESCRIPTION: &'static str;
    const INIT_1DTOY_INFLOW_STATS_DESCRIPTION: &'static str;
    const INIT_1DTOY_LOAD_STATS_DESCRIPTION: &'static str;
    const INIT_NEXT_STEPS: &'static str;
    fn init_created(&self, directory: impl Display, template: impl Display) -> String;

    const RUN_NOTHING_TO_DO: &'static str;
    const WRITING_TRAINING_OUTPUTS: &'static str;
    const WRITING_SIMULATION_OUTPUTS: &'static str;
    const WRITING_SIMULATION_STATISTICS: &'static str;
    const WRITING_FORWARD_PASS_STATISTICS: &'static str;
    fn training_failed_partial_outputs(
        &self,
        iterations: u64,
        output_dir: impl Display,
        policy_dir: impl Display,
    ) -> String;

    const POLICY_LOADING_WARM_START: &'static str;
    const POLICY_LOADING_RESUME: &'static str;
    const POLICY_LOADING_SIMULATION_ONLY: &'static str;
    fn policy_warm_start_loaded(&self, cuts_per_stage: usize) -> String;
    fn policy_resume_already_complete(&self, completed: u64, max_iterations: u64) -> String;
    fn policy_resume_loaded(&self, cuts_per_stage: usize, completed: u64) -> String;

    const EXPORTING_STOCHASTIC_ARTIFACTS: &'static str;
    fn loading_case(&self, path: impl Display) -> String;
    fn no_statistics_source(&self, output_dir: impl Display) -> String;
    fn statistics_source_skipped(&self, tree: impl Display) -> String;
    fn boundary_inflow_lag_depth(&self, depth: u32) -> String;
}

/// Text of the clap help surfaces.
pub trait HelpText {
    /// Whether the locale writes the default and possible values into the help text; the arguments that render them then hide clap's English labels.
    const WRITES_VALUE_LISTS: bool;
    const ABOUT: &'static str;
    const COLOR_HELP: &'static str;
    const COLOR_LONG_HELP: &'static str;
    const COLOR_AUTO_HELP: &'static str;
    const COLOR_ALWAYS_HELP: &'static str;
    const COLOR_NEVER_HELP: &'static str;
    const INIT_ABOUT: &'static str;
    const RUN_ABOUT: &'static str;
    const VALIDATE_ABOUT: &'static str;
    const STATISTICS_ABOUT: &'static str;
    const SCHEMA_ABOUT: &'static str;
    const VERSION_ABOUT: &'static str;
    const RUN_CASE_DIR_HELP: &'static str;
    const STATISTICS_CASE_DIR_HELP: &'static str;
    const RUN_OUTPUT_HELP: &'static str;
    const RUN_QUIET_HELP: &'static str;
    const RUN_THREADS_HELP: &'static str;
    const STATISTICS_OUTPUT_HELP: &'static str;
    const STATISTICS_QUIET_HELP: &'static str;
    const STATISTICS_THREADS_HELP: &'static str;
    const RUN_COMM_BACKEND_HELP: &'static str;
    const RUN_COMM_BACKEND_LONG_HELP: &'static str;
    const COMM_BACKEND_AUTO_HELP: &'static str;
    const COMM_BACKEND_LOCAL_HELP: &'static str;
    const COMM_BACKEND_MPI_HELP: &'static str;
    const VALIDATE_CASE_DIR_HELP: &'static str;
    const VALIDATE_JSON_HELP: &'static str;
    const VALIDATE_OUTPUT_HELP: &'static str;
    const INIT_TEMPLATE_HELP: &'static str;
    const INIT_LIST_HELP: &'static str;
    const INIT_FORCE_HELP: &'static str;
    const INIT_DIRECTORY_HELP: &'static str;
    const SCHEMA_EXPORT_ABOUT: &'static str;
    const SCHEMA_OUTPUT_DIR_HELP: &'static str;
    const SCHEMA_OUTPUT_DIR_LONG_HELP: &'static str;
    const USAGE_HEADING: &'static str;
    const ARGUMENTS_HEADING: &'static str;
    const OPTIONS_HEADING: &'static str;
    const COMMANDS_HEADING: &'static str;
    const HELP_FLAG_HELP: &'static str;
    const HELP_FLAG_LONG_HELP: &'static str;
    const HELP_SUBCOMMAND_ABOUT: &'static str;
    const HELP_SUBCOMMAND_ARG_HELP: &'static str;
}

/// Text of the typed payloads that the library crates hand to the CLI to render.
pub trait PayloadText {
    /// The reason an input or report could not be parsed or serialized; serde and Parquet reader text stays verbatim.
    fn parse_detail(&self, detail: &ParseDetail) -> String;

    /// The reason a case file failed schema validation; serde text stays verbatim.
    fn schema_reason(&self, reason: &SchemaReason) -> String;

    /// A system-construction check that failed; entity types, field names and the filling reason stay verbatim.
    fn core_validation_error(&self, err: &ValidationError) -> String;

    /// Why a load or estimation step raised a constraint error, validation findings included; ids, file names and field paths stay verbatim.
    fn constraint_reason(&self, reason: &ConstraintReason) -> String;

    /// Why a study's configuration or inputs failed validation; internal invariant text stays verbatim.
    fn validation_reason(&self, reason: &ValidationReason) -> String;

    /// A warning the policy load raised; entity types, ids and config keys stay verbatim.
    fn policy_load_warning(&self, warning: &PolicyLoadWarning) -> String;

    /// A warning about the inflow residual model; config keys and values stay verbatim.
    fn inflow_residual_warning(&self, warning: &InflowResidualWarning) -> String;

    /// The source slots a boundary load dropped; source-study ids and dates stay verbatim.
    fn boundary_dropped_detail(&self, detail: &DroppedSourceDetail) -> String;

    /// The PAR-order differences of a boundary load, one line each; the scheme value stays verbatim.
    fn par_order_detail(&self, detail: &ParOrderDetail) -> Vec<String>;

    /// Why a correlation profile is invalid; profile and group names stay verbatim, and so does internal invariant text.
    fn invalid_correlation_reason(&self, reason: &InvalidCorrelationReason) -> String;

    /// Why PAR parameters are invalid; internal invariant text stays verbatim.
    fn invalid_par_parameters_reason(&self, reason: &InvalidParParametersReason) -> String;

    /// Why the input data cannot support the stochastic model; check codes, entity classes, field names and file names stay verbatim, and so does internal invariant text.
    fn insufficient_data_reason(&self, reason: &InsufficientDataReason) -> String;

    /// Why a noise method is unsupported; internal invariant text stays verbatim.
    fn unsupported_noise_method_reason(&self, reason: &UnsupportedNoiseMethodReason) -> String;
}

#[cfg(not(feature = "pt-br"))]
pub use en::En as Active;
#[cfg(feature = "pt-br")]
pub use pt_br::PtBr as Active;
