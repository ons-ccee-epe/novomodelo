//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use std::fmt::Display;

use super::en::En;
use super::{CommandText, ErrorText, NumberText, ProgressText, SummaryText};

/// The Brazilian Portuguese locale.
#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct PtBr;

impl NumberText for PtBr {
    fn num_sci(&self, v: f64) -> String {
        En.num_sci(v)
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        En.num_fixed(v, decimals)
    }
}

impl ProgressText for PtBr {
    const TRAINING_TEMPLATE: &'static str = En::TRAINING_TEMPLATE;
    const SIMULATION_TEMPLATE: &'static str = En::SIMULATION_TEMPLATE;
    const LB_LABEL: &'static str = En::LB_LABEL;
    const UB_LABEL: &'static str = En::UB_LABEL;
    const GAP_LABEL: &'static str = En::GAP_LABEL;
    const FWD_LABEL: &'static str = En::FWD_LABEL;
    const BWD_LABEL: &'static str = En::BWD_LABEL;
    const LP_AVG_LABEL: &'static str = En::LP_AVG_LABEL;
    const TRAINING_BAR_STARTING: &'static str = En::TRAINING_BAR_STARTING;
    const BAR_DONE: &'static str = En::BAR_DONE;

    fn simulation_bar_starting(&self, ranks: u32, threads_per_rank: u32) -> String {
        En.simulation_bar_starting(ranks, threads_per_rank)
    }

    fn iteration_status(
        &self,
        lower_bound: f64,
        upper_bound: f64,
        gap_percent: f64,
        forward_ms: u64,
        backward_ms: u64,
    ) -> String {
        En.iteration_status(
            lower_bound,
            upper_bound,
            gap_percent,
            forward_ms,
            backward_ms,
        )
    }

    fn training_bar_finished(&self, final_lower_bound: f64, final_upper_bound: f64) -> String {
        En.training_bar_finished(final_lower_bound, final_upper_bound)
    }

    fn lp_avg(&self, avg_ms: f64) -> String {
        En.lp_avg(avg_ms)
    }

    fn training_log_starting(&self, max_iterations: u64) -> String {
        En.training_log_starting(max_iterations)
    }

    fn simulation_log_starting(
        &self,
        n_scenarios: u32,
        ranks: u32,
        threads_per_rank: u32,
    ) -> String {
        En.simulation_log_starting(n_scenarios, ranks, threads_per_rank)
    }

    fn training_log_prefix(&self, iteration: u64, max_iterations: u64) -> String {
        En.training_log_prefix(iteration, max_iterations)
    }

    fn training_log_line(
        &self,
        iteration: u64,
        max_iterations: u64,
        status: impl Display,
        time_cell: impl Display,
    ) -> String {
        En.training_log_line(iteration, max_iterations, status, time_cell)
    }

    fn simulation_log_line(
        &self,
        scenarios_complete: u32,
        scenarios_total: u32,
        avg_lp: impl Display,
        time_cell: impl Display,
    ) -> String {
        En.simulation_log_line(scenarios_complete, scenarios_total, avg_lp, time_cell)
    }
}

impl SummaryText for PtBr {
    const EXECUTION_HEADER: &'static str = En::EXECUTION_HEADER;
    const EXECUTION_SOLVER_LABEL: &'static str = En::EXECUTION_SOLVER_LABEL;
    const EXECUTION_BACKEND_LABEL: &'static str = En::EXECUTION_BACKEND_LABEL;
    const EXECUTION_HOST_LABEL: &'static str = En::EXECUTION_HOST_LABEL;
    const EXECUTION_THREADS_LABEL: &'static str = En::EXECUTION_THREADS_LABEL;
    const EXECUTION_LAYOUT_LABEL: &'static str = En::EXECUTION_LAYOUT_LABEL;
    const EXECUTION_SLURM_LABEL: &'static str = En::EXECUTION_SLURM_LABEL;
    const EXECUTION_BACKEND_LOCAL: &'static str = En::EXECUTION_BACKEND_LOCAL;

    fn execution_solver(&self, name: impl Display, version: Option<impl Display>) -> String {
        En.execution_solver(name, version)
    }

    fn execution_backend(&self, detail: impl Display) -> String {
        En.execution_backend(detail)
    }

    fn execution_mpi(&self, runtime: Option<(impl Display, impl Display)>) -> String {
        En.execution_mpi(runtime)
    }

    fn execution_host(&self, host: impl Display) -> String {
        En.execution_host(host)
    }

    fn execution_threads(&self, n_threads: usize) -> String {
        En.execution_threads(n_threads)
    }

    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String {
        En.execution_threads_per_rank(thread_level, n_threads)
    }

    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String {
        En.execution_layout_single_host(world_size, host)
    }

    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String {
        En.execution_layout_multi_host(world_size, num_hosts)
    }

    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String {
        En.execution_host_ranks(hostname, ranks, count)
    }

    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String {
        En.execution_slurm(job_id, node_list, cpus_per_task)
    }

    const HYDRO_MODELS_HEADER: &'static str = En::HYDRO_MODELS_HEADER;
    const HYDRO_PRODUCTION_LABEL: &'static str = En::HYDRO_PRODUCTION_LABEL;
    const HYDRO_EVAPORATION_LABEL: &'static str = En::HYDRO_EVAPORATION_LABEL;

    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String {
        En.hydro_production(n_constant, n_fpha, total_planes)
    }

    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String {
        En.hydro_evaporation(n_linearized, n_without)
    }

    const SETUP_HEADER: &'static str = En::SETUP_HEADER;
    const SETUP_LOAD_LABEL: &'static str = En::SETUP_LOAD_LABEL;
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str = En::SETUP_STOCHASTIC_FIT_LABEL;
    const SETUP_PRODUCTION_FIT_LABEL: &'static str = En::SETUP_PRODUCTION_FIT_LABEL;
    const SETUP_EVAPORATION_FIT_LABEL: &'static str = En::SETUP_EVAPORATION_FIT_LABEL;
    const SETUP_BROADCAST_LABEL: &'static str = En::SETUP_BROADCAST_LABEL;

    fn setup_load(&self, duration: impl Display) -> String {
        En.setup_load(duration)
    }

    fn setup_stochastic_fit(&self, duration: impl Display) -> String {
        En.setup_stochastic_fit(duration)
    }

    fn setup_production_fit(&self, duration: impl Display) -> String {
        En.setup_production_fit(duration)
    }

    fn setup_evaporation_fit(&self, duration: impl Display) -> String {
        En.setup_evaporation_fit(duration)
    }

    fn setup_broadcast(&self, duration: impl Display) -> String {
        En.setup_broadcast(duration)
    }

    const PROVENANCE_HEADER: &'static str = En::PROVENANCE_HEADER;
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str = En::PROVENANCE_ESTIMATION_PATH_LABEL;
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str = En::PROVENANCE_SEASONAL_STATS_LABEL;
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str = En::PROVENANCE_AR_COEFFICIENTS_LABEL;
    const PROVENANCE_CORRELATION_LABEL: &'static str = En::PROVENANCE_CORRELATION_LABEL;
    const PROVENANCE_OPENING_TREE_LABEL: &'static str = En::PROVENANCE_OPENING_TREE_LABEL;
    const PROVENANCE_AR_MAX_ORDER_LABEL: &'static str = En::PROVENANCE_AR_MAX_ORDER_LABEL;

    fn provenance_estimation_path(&self, path: impl Display) -> String {
        En.provenance_estimation_path(path)
    }

    fn provenance_seasonal_stats(&self, source: impl Display) -> String {
        En.provenance_seasonal_stats(source)
    }

    fn provenance_ar_coefficients(
        &self,
        source: impl Display,
        method: Option<impl Display>,
        max_order: Option<usize>,
    ) -> String {
        En.provenance_ar_coefficients(source, method, max_order)
    }

    fn provenance_correlation(&self, source: impl Display) -> String {
        En.provenance_correlation(source)
    }

    fn provenance_opening_tree(&self, source: impl Display) -> String {
        En.provenance_opening_tree(source)
    }

    const BOUNDARY_HEADER: &'static str = En::BOUNDARY_HEADER;
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str = En::BOUNDARY_CUTS_LOADED_LABEL;
    const BOUNDARY_SOURCE_LABEL: &'static str = En::BOUNDARY_SOURCE_LABEL;
    const BOUNDARY_RECONCILIATION_LABEL: &'static str = En::BOUNDARY_RECONCILIATION_LABEL;
    const BOUNDARY_DIMENSION_ONLY: &'static str = En::BOUNDARY_DIMENSION_ONLY;

    fn boundary_cuts_loaded(&self, loaded: usize, boundary_date: impl Display) -> String {
        En.boundary_cuts_loaded(loaded, boundary_date)
    }

    fn boundary_source(&self, path: impl Display) -> String {
        En.boundary_source(path)
    }

    fn boundary_reconciliation(&self, detail: impl Display) -> String {
        En.boundary_reconciliation(detail)
    }

    fn boundary_tally(
        &self,
        copied: usize,
        fanned_out: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
        dropped: usize,
    ) -> String {
        En.boundary_tally(
            copied,
            fanned_out,
            filled_from_storage,
            defaulted_to_zero,
            dropped,
        )
    }

    const TRAINING_COMPLETE_PREFIX: &'static str = En::TRAINING_COMPLETE_PREFIX;
    const TRAINING_LOWER_BOUND_LABEL: &'static str = En::TRAINING_LOWER_BOUND_LABEL;
    const TRAINING_UPPER_BOUND_LABEL: &'static str = En::TRAINING_UPPER_BOUND_LABEL;
    const TRAINING_GAP_LABEL: &'static str = En::TRAINING_GAP_LABEL;
    const TRAINING_GAP_STARTED_AT: &'static str = En::TRAINING_GAP_STARTED_AT;
    const TRAINING_POLICY_ROWS_LABEL: &'static str = En::TRAINING_POLICY_ROWS_LABEL;
    const TRAINING_POLICY_PER_STAGE_UNIT: &'static str = En::TRAINING_POLICY_PER_STAGE_UNIT;
    const TRAINING_POLICY_LOADED_BOUNDARY_LABEL: &'static str =
        En::TRAINING_POLICY_LOADED_BOUNDARY_LABEL;
    const TRAINING_ROWS_IN_LP_LABEL: &'static str = En::TRAINING_ROWS_IN_LP_LABEL;
    const LP_SOLVES_LABEL: &'static str = En::LP_SOLVES_LABEL;
    const TRAINING_AVG_ITER_LABEL: &'static str = En::TRAINING_AVG_ITER_LABEL;
    const TRAINING_TIME_SPLIT_FORWARD_PREFIX: &'static str = En::TRAINING_TIME_SPLIT_FORWARD_PREFIX;
    const TRAINING_TIME_SPLIT_BACKWARD_PREFIX: &'static str =
        En::TRAINING_TIME_SPLIT_BACKWARD_PREFIX;
    const TRAINING_TIME_SPLIT_SERIAL_PREFIX: &'static str = En::TRAINING_TIME_SPLIT_SERIAL_PREFIX;
    const TRAINING_PHASE_SOLVE_LABEL: &'static str = En::TRAINING_PHASE_SOLVE_LABEL;
    const TRAINING_PHASE_WAIT_LABEL: &'static str = En::TRAINING_PHASE_WAIT_LABEL;
    const TRAINING_SERIAL_ALLREDUCE_LABEL: &'static str = En::TRAINING_SERIAL_ALLREDUCE_LABEL;
    const TRAINING_SERIAL_SYNC_LABEL: &'static str = En::TRAINING_SERIAL_SYNC_LABEL;

    fn training_complete(&self, duration: impl Display) -> String {
        En.training_complete(duration)
    }

    fn training_iterations(&self, iterations: u64, detail: impl Display) -> String {
        En.training_iterations(iterations, detail)
    }

    fn training_converged_at(&self, iteration: u64) -> String {
        En.training_converged_at(iteration)
    }

    fn training_lower_bound(&self, lower_bound: f64) -> String {
        En.training_lower_bound(lower_bound)
    }

    fn training_upper_bound(&self, upper_bound: f64, upper_bound_std: f64) -> String {
        En.training_upper_bound(upper_bound, upper_bound_std)
    }

    fn training_gap(&self, gap_percent: f64, initial_gap_percent: Option<f64>) -> String {
        En.training_gap(gap_percent, initial_gap_percent)
    }

    fn training_policy_rows(
        &self,
        active: u64,
        generated: u64,
        loaded: u64,
        mean_active_per_stage: Option<f64>,
    ) -> String {
        En.training_policy_rows(active, generated, loaded, mean_active_per_stage)
    }

    fn training_rows_in_lp(&self, mean: f64, max: u64, solve_count: u64) -> String {
        En.training_rows_in_lp(mean, max, solve_count)
    }

    fn lp_solves(&self, total: u64, first_try: u64, retried: u64, failed: u64) -> String {
        En.lp_solves(total, first_try, retried, failed)
    }

    fn training_avg_iter(&self, avg_ms: f64) -> String {
        En.training_avg_iter(avg_ms)
    }

    fn training_time_split_forward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        En.training_time_split_forward(duration, pct, solve_wait)
    }

    fn training_time_split_backward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        En.training_time_split_backward(duration, pct, solve_wait)
    }

    fn training_time_split_serial(
        &self,
        duration: impl Display,
        pct: impl Display,
        breakdown: impl Display,
    ) -> String {
        En.training_time_split_serial(duration, pct, breakdown)
    }

    fn training_phase_solve_wait(
        &self,
        solve: impl Display,
        wait: impl Display,
        wait_pct: impl Display,
    ) -> String {
        En.training_phase_solve_wait(solve, wait, wait_pct)
    }

    fn training_serial_breakdown(
        &self,
        bound: impl Display,
        selection: impl Display,
        allreduce: Option<impl Display>,
        sync: Option<impl Display>,
        other: impl Display,
    ) -> String {
        En.training_serial_breakdown(bound, selection, allreduce, sync, other)
    }

    const SIMULATION_COMPLETE_PREFIX: &'static str = En::SIMULATION_COMPLETE_PREFIX;
    const SIMULATION_EXPECTED_COST_LABEL: &'static str = En::SIMULATION_EXPECTED_COST_LABEL;
    const SIMULATION_EXPECTED_COST_STD: &'static str = En::SIMULATION_EXPECTED_COST_STD;
    const SIMULATION_AVG_SCENARIO_LABEL: &'static str = En::SIMULATION_AVG_SCENARIO_LABEL;
    const SIMULATION_TIME_SPLIT_SOLVER_PREFIX: &'static str =
        En::SIMULATION_TIME_SPLIT_SOLVER_PREFIX;
    const SIMULATION_TIME_SPLIT_OTHER_PREFIX: &'static str = En::SIMULATION_TIME_SPLIT_OTHER_PREFIX;

    fn simulation_complete(&self, duration: impl Display) -> String {
        En.simulation_complete(duration)
    }

    fn simulation_scenarios(&self, n_scenarios: u32) -> String {
        En.simulation_scenarios(n_scenarios)
    }

    fn simulation_completed_failed(&self, completed: u32, failed: u32) -> String {
        En.simulation_completed_failed(completed, failed)
    }

    fn simulation_expected_cost(&self, mean: f64, ci95: f64, std_dev: f64) -> String {
        En.simulation_expected_cost(mean, ci95, std_dev)
    }

    fn simulation_avg_scenario(&self, avg_secs: f64) -> String {
        En.simulation_avg_scenario(avg_secs)
    }

    fn simulation_time_split_solver(&self, duration: impl Display, pct: f64) -> String {
        En.simulation_time_split_solver(duration, pct)
    }

    fn simulation_time_split_other(&self, duration: impl Display, pct: f64) -> String {
        En.simulation_time_split_other(duration, pct)
    }

    const OUTPUT_WRITTEN_LABEL: &'static str = En::OUTPUT_WRITTEN_LABEL;

    fn output_write_duration(&self, write_secs: f64) -> String {
        En.output_write_duration(write_secs)
    }
}

impl ErrorText for PtBr {
    const ERROR_LABEL: &'static str = En::ERROR_LABEL;
    const WARNING_LABEL: &'static str = En::WARNING_LABEL;
    const VALIDATE_HINT: &'static str = En::VALIDATE_HINT;
    const IO_HINT: &'static str = En::IO_HINT;
    const SOLVER_HINT: &'static str = En::SOLVER_HINT;
    const INTERNAL_HINT: &'static str = En::INTERNAL_HINT;
    const REPORT_HINT: &'static str = En::REPORT_HINT;
    const PEER_FAILURE_MESSAGE: &'static str = En::PEER_FAILURE_MESSAGE;
    const PEER_FAILURE_CONTEXT: &'static str = En::PEER_FAILURE_CONTEXT;

    fn io_error(&self, context: impl Display, source: impl Display) -> String {
        En.io_error(context, source)
    }

    fn backend_error(&self, err: impl Display) -> String {
        En.backend_error(err)
    }

    fn checkpoint_write_prefix(&self, iteration: u64) -> String {
        En.checkpoint_write_prefix(iteration)
    }

    fn lp_infeasible(&self, stage: usize, iteration: u64, scenario: usize) -> String {
        En.lp_infeasible(stage, iteration, scenario)
    }

    fn wire_version_mismatch(&self, encoded: u32, expected: u32) -> String {
        En.wire_version_mismatch(encoded, expected)
    }

    fn sim_lp_infeasible(
        &self,
        scenario_id: u32,
        stage_id: u32,
        solver_message: impl Display,
    ) -> String {
        En.sim_lp_infeasible(scenario_id, stage_id, solver_message)
    }

    fn sim_solver_error(
        &self,
        scenario_id: u32,
        stage_id: u32,
        solver_message: impl Display,
    ) -> String {
        En.sim_solver_error(scenario_id, stage_id, solver_message)
    }

    fn validation_header(&self, errors: usize, warnings: usize, path: impl Display) -> String {
        En.validation_header(errors, warnings, path)
    }

    fn validate_serialize_error(&self, err: impl Display) -> String {
        En.validate_serialize_error(err)
    }

    fn case_dir_not_found(&self, path: impl Display) -> String {
        En.case_dir_not_found(path)
    }

    fn schema_generation_failed(&self, err: impl Display) -> String {
        En.schema_generation_failed(err)
    }

    fn schema_serialization_error(&self, filename: impl Display, source: impl Display) -> String {
        En.schema_serialization_error(filename, source)
    }

    const INIT_TEMPLATE_ARG_MISSING: &'static str = En::INIT_TEMPLATE_ARG_MISSING;
    const INIT_DIRECTORY_ARG_MISSING: &'static str = En::INIT_DIRECTORY_ARG_MISSING;

    fn init_unknown_template(&self, name: impl Display, available: impl Display) -> String {
        En.init_unknown_template(name, available)
    }

    fn init_directory_not_empty(&self, path: impl Display) -> String {
        En.init_directory_not_empty(path)
    }

    fn init_directory_not_empty_context(&self, path: impl Display) -> String {
        En.init_directory_not_empty_context(path)
    }

    fn init_creating_directory(&self, path: impl Display) -> String {
        En.init_creating_directory(path)
    }

    const ROOT_CONFIG_MISSING: &'static str = En::ROOT_CONFIG_MISSING;

    fn rank_panicked(&self, rank: usize) -> String {
        En.rank_panicked(rank)
    }

    fn rank_prefix(&self, rank: usize) -> String {
        En.rank_prefix(rank)
    }

    fn solver_stats_counter_overflow(&self, label: impl Display, value: u64) -> String {
        En.solver_stats_counter_overflow(label, value)
    }

    fn training_failed_trace(&self, iterations: u64, error: impl Display) -> String {
        En.training_failed_trace(iterations, error)
    }

    const BOUNDARY_POLICY_MISSING: &'static str = En::BOUNDARY_POLICY_MISSING;

    fn boundary_reconciliation_write_failed(&self, err: impl Display) -> String {
        En.boundary_reconciliation_write_failed(err)
    }

    fn solver_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        En.solver_init_failed(solver, err)
    }

    fn post_training_barrier_error(&self, err: impl Display) -> String {
        En.post_training_barrier_error(err)
    }

    fn training_stats_allreduce_error(&self, err: impl Display) -> String {
        En.training_stats_allreduce_error(err)
    }

    fn signal_handler_registration_failed(&self, err: impl Display) -> String {
        En.signal_handler_registration_failed(err)
    }

    fn signal_reraise_failed(&self, signal: usize, err: impl Display) -> String {
        En.signal_reraise_failed(signal, err)
    }

    fn post_write_reconcile_error(&self, err: impl Display) -> String {
        En.post_write_reconcile_error(err)
    }

    const SIMULATION_DRAIN_PANICKED: &'static str = En::SIMULATION_DRAIN_PANICKED;
    const SIMULATION_PEER_FAILED: &'static str = En::SIMULATION_PEER_FAILED;
    const SIMULATION_PATH_CONTEXT: &'static str = En::SIMULATION_PATH_CONTEXT;
    const SIMULATION_SOLVER_STATS_CONTEXT: &'static str = En::SIMULATION_SOLVER_STATS_CONTEXT;

    fn simulation_pool_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        En.simulation_pool_init_failed(solver, err)
    }

    fn simulation_write_error(&self, err: impl Display) -> String {
        En.simulation_write_error(err)
    }

    fn simulation_reconcile_error(&self, err: impl Display) -> String {
        En.simulation_reconcile_error(err)
    }

    fn post_simulation_barrier_error(&self, err: impl Display) -> String {
        En.post_simulation_barrier_error(err)
    }

    fn simulation_cost_aggregation_error(&self, err: impl Display) -> String {
        En.simulation_cost_aggregation_error(err)
    }

    fn simulation_metadata_count_allreduce_error(&self, err: impl Display) -> String {
        En.simulation_metadata_count_allreduce_error(err)
    }

    fn simulation_metadata_time_allreduce_error(&self, err: impl Display) -> String {
        En.simulation_metadata_time_allreduce_error(err)
    }

    fn length_exchange_error(&self, context: impl Display, err: impl Display) -> String {
        En.length_exchange_error(context, err)
    }

    fn simulation_path_gather_error(&self, err: impl Display) -> String {
        En.simulation_path_gather_error(err)
    }

    fn simulation_solver_stats_allreduce_error(&self, err: impl Display) -> String {
        En.simulation_solver_stats_allreduce_error(err)
    }

    fn simulation_solver_stats_gather_error(&self, err: impl Display) -> String {
        En.simulation_solver_stats_gather_error(err)
    }

    const CASE_DIR_DOES_NOT_EXIST: &'static str = En::CASE_DIR_DOES_NOT_EXIST;
    const RAYON_ZERO_THREADS: &'static str = En::RAYON_ZERO_THREADS;
    const RAYON_POOL_INIT_FAILED: &'static str = En::RAYON_POOL_INIT_FAILED;
    const STOCHASTIC_CONTEXT_MISSING_ON_ROOT: &'static str = En::STOCHASTIC_CONTEXT_MISSING_ON_ROOT;
    const HYDRO_MODELS_MISSING_ON_ROOT: &'static str = En::HYDRO_MODELS_MISSING_ON_ROOT;
    const PRE_TRAINING_EXPORT_FAILED: &'static str = En::PRE_TRAINING_EXPORT_FAILED;
    const ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN: &'static str =
        En::ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN;
    const RANK_CHECKED_ARTIFACTS: [&'static str; 8] = En::RANK_CHECKED_ARTIFACTS;

    fn non_root_hydro_preprocessing_error(&self, err: impl Display) -> String {
        En.non_root_hydro_preprocessing_error(err)
    }

    fn rank_fingerprint_exchange_failed(&self, err: impl Display) -> String {
        En.rank_fingerprint_exchange_failed(err)
    }

    fn rank_fingerprint_mismatch(&self, what: impl Display, min: u64, max: u64) -> String {
        En.rank_fingerprint_mismatch(what, min, max)
    }

    fn pre_training_export_reconcile_error(&self, err: impl Display) -> String {
        En.pre_training_export_reconcile_error(err)
    }

    fn post_export_barrier_error(&self, err: impl Display) -> String {
        En.post_export_barrier_error(err)
    }

    fn hydro_model_summary_write_failed(&self, err: impl Display) -> String {
        En.hydro_model_summary_write_failed(err)
    }

    fn provenance_report_write_failed(&self, err: impl Display) -> String {
        En.provenance_report_write_failed(err)
    }

    fn scaling_report_write_failed(&self, err: impl Display) -> String {
        En.scaling_report_write_failed(err)
    }

    fn stochastic_export_failed(&self, msg: impl Display) -> String {
        En.stochastic_export_failed(msg)
    }

    const BROADCAST_ROOT_FAILED: &'static str = En::BROADCAST_ROOT_FAILED;
    const BROADCAST_ROOT_VALUE_LOST: &'static str = En::BROADCAST_ROOT_VALUE_LOST;

    fn broadcast_serialization_error(&self, err: impl Display) -> String {
        En.broadcast_serialization_error(err)
    }

    fn broadcast_length_error(&self, err: impl Display) -> String {
        En.broadcast_length_error(err)
    }

    fn broadcast_length_conversion_error(&self, err: impl Display) -> String {
        En.broadcast_length_conversion_error(err)
    }

    fn broadcast_data_error(&self, err: impl Display) -> String {
        En.broadcast_data_error(err)
    }

    fn broadcast_deserialization_error(&self, err: impl Display) -> String {
        En.broadcast_deserialization_error(err)
    }
}

impl CommandText for PtBr {
    fn validate_valid_case(
        &self,
        buses: usize,
        hydros: usize,
        thermals: usize,
        lines: usize,
    ) -> String {
        En.validate_valid_case(buses, hydros, thermals, lines)
    }

    fn validate_boundary_priced(&self, boundary_date: impl Display) -> String {
        En.validate_boundary_priced(boundary_date)
    }

    const BANNER_TAGLINE: &'static str = En::BANNER_TAGLINE;

    const VERSION_SOLVER_LABEL: &'static str = En::VERSION_SOLVER_LABEL;
    const VERSION_COMM_LABEL: &'static str = En::VERSION_COMM_LABEL;
    const VERSION_CODECS_LABEL: &'static str = En::VERSION_CODECS_LABEL;
    const VERSION_ARCH_LABEL: &'static str = En::VERSION_ARCH_LABEL;
    const VERSION_BUILD_LABEL: &'static str = En::VERSION_BUILD_LABEL;

    fn version_solver(&self, name: impl Display, version: impl Display) -> String {
        En.version_solver(name, version)
    }

    fn version_comm(&self, backend: impl Display) -> String {
        En.version_comm(backend)
    }

    fn version_codecs(&self, codecs: impl Display) -> String {
        En.version_codecs(codecs)
    }

    fn version_arch(&self, arch: impl Display, os: impl Display) -> String {
        En.version_arch(arch, os)
    }

    fn version_build(&self, profile: impl Display) -> String {
        En.version_build(profile)
    }

    fn schema_exported(&self, count: usize, output_dir: impl Display) -> String {
        En.schema_exported(count, output_dir)
    }

    const INIT_1DTOY_DESCRIPTION: &'static str = En::INIT_1DTOY_DESCRIPTION;
    const INIT_1DTOY_CONFIG_DESCRIPTION: &'static str = En::INIT_1DTOY_CONFIG_DESCRIPTION;
    const INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION: &'static str =
        En::INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION;
    const INIT_1DTOY_PENALTIES_DESCRIPTION: &'static str = En::INIT_1DTOY_PENALTIES_DESCRIPTION;
    const INIT_1DTOY_STAGES_DESCRIPTION: &'static str = En::INIT_1DTOY_STAGES_DESCRIPTION;
    const INIT_1DTOY_BUSES_DESCRIPTION: &'static str = En::INIT_1DTOY_BUSES_DESCRIPTION;
    const INIT_1DTOY_HYDROS_DESCRIPTION: &'static str = En::INIT_1DTOY_HYDROS_DESCRIPTION;
    const INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION: &'static str =
        En::INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION;
    const INIT_1DTOY_LINES_DESCRIPTION: &'static str = En::INIT_1DTOY_LINES_DESCRIPTION;
    const INIT_1DTOY_THERMALS_DESCRIPTION: &'static str = En::INIT_1DTOY_THERMALS_DESCRIPTION;
    const INIT_1DTOY_INFLOW_STATS_DESCRIPTION: &'static str =
        En::INIT_1DTOY_INFLOW_STATS_DESCRIPTION;
    const INIT_1DTOY_LOAD_STATS_DESCRIPTION: &'static str = En::INIT_1DTOY_LOAD_STATS_DESCRIPTION;
    const INIT_NEXT_STEPS: &'static str = En::INIT_NEXT_STEPS;

    fn init_created(&self, directory: impl Display, template: impl Display) -> String {
        En.init_created(directory, template)
    }

    const RUN_NOTHING_TO_DO: &'static str = En::RUN_NOTHING_TO_DO;
    const WRITING_TRAINING_OUTPUTS: &'static str = En::WRITING_TRAINING_OUTPUTS;
    const WRITING_SIMULATION_OUTPUTS: &'static str = En::WRITING_SIMULATION_OUTPUTS;

    fn training_failed_partial_outputs(
        &self,
        iterations: u64,
        output_dir: impl Display,
        policy_dir: impl Display,
    ) -> String {
        En.training_failed_partial_outputs(iterations, output_dir, policy_dir)
    }

    const POLICY_LOADING_WARM_START: &'static str = En::POLICY_LOADING_WARM_START;
    const POLICY_LOADING_RESUME: &'static str = En::POLICY_LOADING_RESUME;
    const POLICY_LOADING_SIMULATION_ONLY: &'static str = En::POLICY_LOADING_SIMULATION_ONLY;

    fn policy_warm_start_loaded(&self, cuts_per_stage: usize) -> String {
        En.policy_warm_start_loaded(cuts_per_stage)
    }

    fn policy_resume_already_complete(&self, completed: u64, max_iterations: u64) -> String {
        En.policy_resume_already_complete(completed, max_iterations)
    }

    fn policy_resume_loaded(&self, cuts_per_stage: usize, completed: u64) -> String {
        En.policy_resume_loaded(cuts_per_stage, completed)
    }

    const EXPORTING_STOCHASTIC_ARTIFACTS: &'static str = En::EXPORTING_STOCHASTIC_ARTIFACTS;

    fn loading_case(&self, path: impl Display) -> String {
        En.loading_case(path)
    }

    fn boundary_inflow_lag_depth(&self, depth: u32) -> String {
        En.boundary_inflow_lag_depth(depth)
    }
}
