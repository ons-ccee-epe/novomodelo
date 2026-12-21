//! English terminal text.

use std::fmt::Display;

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

use super::{
    CommandText, DiagnosticText, ErrorText, HelpText, NumberText, PayloadText, ProgressText,
    SummaryText, WarningValue,
};

/// The English locale.
#[cfg_attr(
    feature = "pt-br",
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct En;

impl NumberText for En {
    fn num_sci(&self, v: f64) -> String {
        format!("{v:.5e}")
    }

    fn num_fixed(&self, v: f64, decimals: usize) -> String {
        format!("{v:.decimals$}")
    }
}

impl ProgressText for En {
    const TRAINING_TEMPLATE: &'static str =
        "Training   {bar:40} {pos}/{len} iter  {msg}  [{elapsed_precise} < {eta_precise}]";
    const SIMULATION_TEMPLATE: &'static str =
        "Simulation {bar:40} {pos}/{len} scenarios  {msg}  [{elapsed_precise} < {eta_precise}]";
    const LB_LABEL: &'static str = "LB: ";
    const UB_LABEL: &'static str = "UB: ";
    const GAP_LABEL: &'static str = "gap: ";
    const FWD_LABEL: &'static str = "fwd: ";
    const BWD_LABEL: &'static str = "bwd: ";
    const LP_AVG_LABEL: &'static str = "LP: ";
    const TRAINING_BAR_STARTING: &'static str = "starting...";
    const TRAINING_BAR_DONE: &'static str = "done";
    const SIMULATION_BAR_DONE: &'static str = "done";
    const TRAINING_LOG_LABEL: &'static str = "Training   ";
    const SIMULATION_LOG_LABEL: &'static str = "Simulation ";

    fn simulation_bar_starting(&self, ranks: u32, threads_per_rank: u32) -> String {
        format!("starting... ({ranks} ranks \u{d7} {threads_per_rank} threads)")
    }

    fn iteration_status(
        &self,
        lower_bound: f64,
        upper_bound: f64,
        gap_percent: f64,
        forward_ms: u64,
        backward_ms: u64,
    ) -> String {
        format!(
            "{}{}  {}{}  {}{}%  {}{forward_ms}ms / {}{backward_ms}ms",
            Self::LB_LABEL,
            self.num_sci(lower_bound),
            Self::UB_LABEL,
            self.num_sci(upper_bound),
            Self::GAP_LABEL,
            self.num_fixed(gap_percent, 5),
            Self::FWD_LABEL,
            Self::BWD_LABEL
        )
    }

    fn training_bar_finished(&self, final_lower_bound: f64, final_upper_bound: f64) -> String {
        format!(
            "{}{}  {}{}  {}",
            Self::LB_LABEL,
            self.num_sci(final_lower_bound),
            Self::UB_LABEL,
            self.num_sci(final_upper_bound),
            Self::TRAINING_BAR_DONE
        )
    }

    fn lp_avg(&self, avg_ms: f64) -> String {
        format!("{}{}ms avg", Self::LP_AVG_LABEL, self.num_fixed(avg_ms, 1))
    }

    fn training_log_starting(&self, max_iterations: u64) -> String {
        format!(
            "{}starting... (max {max_iterations} iterations)",
            Self::TRAINING_LOG_LABEL
        )
    }

    fn simulation_log_starting(
        &self,
        n_scenarios: u32,
        ranks: u32,
        threads_per_rank: u32,
    ) -> String {
        format!(
            "{}starting... ({n_scenarios} scenarios across {ranks} ranks \u{d7} {threads_per_rank} threads)",
            Self::SIMULATION_LOG_LABEL
        )
    }

    fn training_log_prefix(&self, iteration: u64, max_iterations: u64) -> String {
        format!(
            "{}{iteration}/{max_iterations} iter",
            Self::TRAINING_LOG_LABEL
        )
    }

    fn training_log_line(
        &self,
        iteration: u64,
        max_iterations: u64,
        status: impl Display,
        time_cell: impl Display,
    ) -> String {
        format!(
            "{}  {status}  {time_cell}",
            self.training_log_prefix(iteration, max_iterations)
        )
    }

    fn simulation_log_line(
        &self,
        scenarios_complete: u32,
        scenarios_total: u32,
        avg_lp: impl Display,
        time_cell: impl Display,
    ) -> String {
        format!(
            "{}{scenarios_complete}/{scenarios_total} scenarios  {avg_lp}  {time_cell}",
            Self::SIMULATION_LOG_LABEL
        )
    }
}

impl SummaryText for En {
    const EXECUTION_HEADER: &'static str = "Execution";
    const EXECUTION_SOLVER_LABEL: &'static str = "  Solver:    ";
    const EXECUTION_BACKEND_LABEL: &'static str = "  Backend:   ";
    const EXECUTION_HOST_LABEL: &'static str = "  Host:      ";
    const EXECUTION_THREADS_LABEL: &'static str = "  Threads:   ";
    const EXECUTION_LAYOUT_LABEL: &'static str = "  Layout:    ";
    const EXECUTION_SLURM_LABEL: &'static str = "  SLURM:     ";
    const EXECUTION_BACKEND_LOCAL: &'static str = "local";

    fn execution_solver(&self, name: impl Display, version: Option<impl Display>) -> String {
        match version {
            Some(v) => format!("{}{name} {v}", Self::EXECUTION_SOLVER_LABEL),
            None => format!("{}{name}", Self::EXECUTION_SOLVER_LABEL),
        }
    }

    fn execution_backend(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::EXECUTION_BACKEND_LABEL)
    }

    fn execution_mpi(&self, runtime: Option<(impl Display, impl Display)>) -> String {
        match runtime {
            Some((library_version, standard_version)) => {
                format!("MPI ({library_version}, {standard_version})")
            }
            None => "MPI".to_string(),
        }
    }

    fn execution_host(&self, host: impl Display) -> String {
        format!("{}{host}", Self::EXECUTION_HOST_LABEL)
    }

    fn execution_threads(&self, n_threads: usize) -> String {
        let thread_word = if n_threads == 1 {
            "rayon thread"
        } else {
            "rayon threads"
        };
        format!("{}{n_threads} {thread_word}", Self::EXECUTION_THREADS_LABEL)
    }

    fn execution_threads_per_rank(
        &self,
        thread_level: Option<impl Display>,
        n_threads: usize,
    ) -> String {
        let thread_word = if n_threads == 1 {
            "rayon thread"
        } else {
            "rayon threads"
        };
        match thread_level {
            Some(level) => format!(
                "{}{level}, {n_threads} {thread_word} per rank",
                Self::EXECUTION_THREADS_LABEL
            ),
            None => format!(
                "{}{n_threads} {thread_word} per rank",
                Self::EXECUTION_THREADS_LABEL
            ),
        }
    }

    fn execution_layout_single_host(&self, world_size: usize, host: impl Display) -> String {
        let rank_word = if world_size == 1 { "rank" } else { "ranks" };
        format!(
            "{}{world_size} {rank_word} on {host}",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_layout_multi_host(&self, world_size: usize, num_hosts: usize) -> String {
        let rank_word = if world_size == 1 { "rank" } else { "ranks" };
        format!(
            "{}{world_size} {rank_word} across {num_hosts} nodes",
            Self::EXECUTION_LAYOUT_LABEL
        )
    }

    fn execution_host_ranks(
        &self,
        hostname: impl Display,
        ranks: impl Display,
        count: usize,
    ) -> String {
        let rank_count_word = if count == 1 { "rank" } else { "ranks" };
        format!("    {hostname}: ranks {ranks}  ({count} {rank_count_word})")
    }

    fn execution_slurm(
        &self,
        job_id: impl Display,
        node_list: Option<impl Display>,
        cpus_per_task: Option<u32>,
    ) -> String {
        let mut slurm_parts: Vec<String> = vec![format!("job {job_id}")];
        if let Some(node_list) = node_list {
            slurm_parts.push(format!("nodes {node_list}"));
        }
        if let Some(cpus) = cpus_per_task {
            slurm_parts.push(format!("{cpus} CPUs/task"));
        }
        format!("{}{}", Self::EXECUTION_SLURM_LABEL, slurm_parts.join(", "))
    }

    const HYDRO_MODELS_HEADER: &'static str = "Hydro models";
    const HYDRO_PRODUCTION_LABEL: &'static str = "  Production:    ";
    const HYDRO_EVAPORATION_LABEL: &'static str = "  Evaporation:   ";

    fn hydro_production(&self, n_constant: usize, n_fpha: usize, total_planes: usize) -> String {
        let detail = match (n_constant, n_fpha) {
            (0, 0) => "0 hydros".to_string(),
            (n_const, 0) => format!("{n_const} constant"),
            (0, n_fpha) => format!("{n_fpha} FPHA ({total_planes} planes)"),
            (n_const, n_fpha) => {
                format!("{n_fpha} FPHA ({total_planes} planes), {n_const} constant")
            }
        };
        format!("{}{detail}", Self::HYDRO_PRODUCTION_LABEL)
    }

    fn hydro_evaporation(&self, n_linearized: usize, n_without: usize) -> String {
        format!(
            "{}{n_linearized} linearized, {n_without} without",
            Self::HYDRO_EVAPORATION_LABEL
        )
    }

    const SETUP_HEADER: &'static str = "Setup";
    const SETUP_LOAD_LABEL: &'static str = "  Load:            ";
    const SETUP_STOCHASTIC_FIT_LABEL: &'static str = "  Stochastic fit:  ";
    const SETUP_PRODUCTION_FIT_LABEL: &'static str = "  Production fit:  ";
    const SETUP_EVAPORATION_FIT_LABEL: &'static str = "  Evaporation fit: ";
    const SETUP_BROADCAST_LABEL: &'static str = "  Broadcast:       ";

    fn setup_load(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_LOAD_LABEL)
    }

    fn setup_stochastic_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_STOCHASTIC_FIT_LABEL)
    }

    fn setup_production_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_PRODUCTION_FIT_LABEL)
    }

    fn setup_evaporation_fit(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_EVAPORATION_FIT_LABEL)
    }

    fn setup_broadcast(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SETUP_BROADCAST_LABEL)
    }

    const PROVENANCE_HEADER: &'static str = "Model provenance";
    const PROVENANCE_ESTIMATION_PATH_LABEL: &'static str = "  Estimation path: ";
    const PROVENANCE_SEASONAL_STATS_LABEL: &'static str = "  Seasonal stats:  ";
    const PROVENANCE_AR_COEFFICIENTS_LABEL: &'static str = "  AR coefficients: ";
    const PROVENANCE_CORRELATION_LABEL: &'static str = "  Correlation:     ";
    const PROVENANCE_OPENING_TREE_LABEL: &'static str = "  Opening tree:    ";
    const PROVENANCE_AR_MAX_ORDER_LABEL: &'static str = "max order";

    fn provenance_estimation_path(&self, path: impl Display) -> String {
        format!("{}{path}", Self::PROVENANCE_ESTIMATION_PATH_LABEL)
    }

    fn provenance_seasonal_stats(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_SEASONAL_STATS_LABEL)
    }

    fn provenance_ar_coefficients(
        &self,
        source: impl Display,
        method: Option<impl Display>,
        max_order: Option<usize>,
    ) -> String {
        let ar_detail = match (method, max_order) {
            (Some(method), Some(max_order)) => format!(
                " ({method}, {} {max_order})",
                Self::PROVENANCE_AR_MAX_ORDER_LABEL
            ),
            _ => String::new(),
        };
        format!(
            "{}{source}{ar_detail}",
            Self::PROVENANCE_AR_COEFFICIENTS_LABEL
        )
    }

    fn provenance_correlation(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_CORRELATION_LABEL)
    }

    fn provenance_opening_tree(&self, source: impl Display) -> String {
        format!("{}{source}", Self::PROVENANCE_OPENING_TREE_LABEL)
    }

    const BOUNDARY_HEADER: &'static str = "Boundary policy";
    const BOUNDARY_CUTS_LOADED_LABEL: &'static str = "  Cuts loaded:    ";
    const BOUNDARY_SOURCE_LABEL: &'static str = "  Source:         ";
    const BOUNDARY_RECONCILIATION_LABEL: &'static str = "  Reconciliation: ";
    const BOUNDARY_DROPPED_LABEL: &'static str = "  Dropped:        ";
    const BOUNDARY_DIMENSION_ONLY: &'static str = "dimension-only load (entity manifest absent)";

    fn boundary_cuts_loaded(
        &self,
        loaded: usize,
        active: usize,
        boundary_date: impl Display,
    ) -> String {
        format!(
            "{}{loaded} ({active} active, priced at {boundary_date})",
            Self::BOUNDARY_CUTS_LOADED_LABEL
        )
    }

    fn boundary_source(&self, path: impl Display) -> String {
        format!("{}{path}", Self::BOUNDARY_SOURCE_LABEL)
    }

    fn boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::BOUNDARY_RECONCILIATION_LABEL)
    }

    fn boundary_dropped(&self, detail: impl Display) -> String {
        format!("{}{detail}", Self::BOUNDARY_DROPPED_LABEL)
    }

    fn boundary_tally(
        &self,
        copied: usize,
        mapped_by_date: usize,
        filled_from_storage: usize,
        defaulted_to_zero: usize,
    ) -> String {
        format!(
            "{copied} copied, {mapped_by_date} mapped by date, {filled_from_storage} filled from storage, {defaulted_to_zero} defaulted to 0.0"
        )
    }

    const TRAINING_COMPLETE_PREFIX: &'static str = "Training complete in ";
    const TRAINING_LOWER_BOUND_LABEL: &'static str = "  Lower bound:  ";
    const TRAINING_UPPER_BOUND_LABEL: &'static str = "  Upper bound:  ";
    const TRAINING_GAP_LABEL: &'static str = "  Gap:          ";
    const TRAINING_GAP_STARTED_AT: &'static str = "(started at ";
    const TRAINING_POLICY_ROWS_LABEL: &'static str = "  Policy rows:  ";
    const TRAINING_POLICY_PER_STAGE_UNIT: &'static str = "active/stage";
    const TRAINING_POLICY_LOADED_BOUNDARY_LABEL: &'static str = "loaded boundary";
    const TRAINING_ROWS_IN_LP_LABEL: &'static str = "  Rows in LP/solve:  ";
    const LP_SOLVES_LABEL: &'static str = "  LP solves:    ";
    const TRAINING_AVG_ITER_LABEL: &'static str = "  Avg iter:     ";
    const TRAINING_TIME_SPLIT_FORWARD_PREFIX: &'static str = "  Time split:   Forward  ";
    const TRAINING_TIME_SPLIT_BACKWARD_PREFIX: &'static str = "                Backward ";
    const TRAINING_TIME_SPLIT_SERIAL_PREFIX: &'static str = "                Serial   ";
    const TRAINING_PHASE_SOLVE_LABEL: &'static str = "solve";
    const TRAINING_PHASE_WAIT_LABEL: &'static str = "wait";
    const TRAINING_SERIAL_ALLREDUCE_LABEL: &'static str = "allreduce";
    const TRAINING_SERIAL_SYNC_LABEL: &'static str = "sync";

    fn training_complete(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::TRAINING_COMPLETE_PREFIX)
    }

    fn training_iterations(&self, iterations: u64, detail: impl Display) -> String {
        format!("({iterations} iterations, {detail})")
    }

    fn training_converged_at(&self, iteration: u64) -> String {
        format!("converged at iter {iteration}")
    }

    fn training_lower_bound(&self, lower_bound: f64) -> String {
        format!(
            "{}{} $/stage",
            Self::TRAINING_LOWER_BOUND_LABEL,
            self.num_sci(lower_bound)
        )
    }

    fn training_upper_bound(&self, upper_bound: f64, upper_bound_std: f64) -> String {
        format!(
            "{}{} +/- {} $/stage",
            Self::TRAINING_UPPER_BOUND_LABEL,
            self.num_sci(upper_bound),
            self.num_sci(upper_bound_std)
        )
    }

    fn training_gap(&self, gap_percent: f64, initial_gap_percent: Option<f64>) -> String {
        match initial_gap_percent {
            Some(initial) => format!(
                "{}{}% {}{}%)",
                Self::TRAINING_GAP_LABEL,
                self.num_fixed(gap_percent, 5),
                Self::TRAINING_GAP_STARTED_AT,
                self.num_fixed(initial, 5)
            ),
            None => format!(
                "{}{}%",
                Self::TRAINING_GAP_LABEL,
                self.num_fixed(gap_percent, 5)
            ),
        }
    }

    fn training_policy_rows(
        &self,
        active: u64,
        generated: u64,
        loaded: u64,
        mean_active_per_stage: Option<f64>,
    ) -> String {
        let per_stage = match mean_active_per_stage {
            Some(avg) => format!(
                "  (mean {} {})",
                self.num_fixed(avg, 1),
                Self::TRAINING_POLICY_PER_STAGE_UNIT
            ),
            None => String::new(),
        };
        let loaded_annotation = if loaded > 0 {
            let this_run = generated.saturating_sub(loaded);
            format!(
                " ({this_run} this run + {loaded} {})",
                Self::TRAINING_POLICY_LOADED_BOUNDARY_LABEL
            )
        } else {
            String::new()
        };
        format!(
            "{}{active} active / {generated} generated{loaded_annotation}{per_stage}",
            Self::TRAINING_POLICY_ROWS_LABEL
        )
    }

    fn training_rows_in_lp(&self, mean: f64, max: u64, solve_count: u64) -> String {
        format!(
            "{}mean {}, max {max}  (over {solve_count} solves)",
            Self::TRAINING_ROWS_IN_LP_LABEL,
            self.num_fixed(mean, 1)
        )
    }

    fn lp_solves(&self, total: u64, first_try: u64, retried: u64, failed: u64) -> String {
        format!(
            "{}{total} ({first_try} first-try, {retried} retried, {failed} failed)",
            Self::LP_SOLVES_LABEL
        )
    }

    fn training_avg_iter(&self, avg_ms: f64) -> String {
        format!(
            "{}{}ms",
            Self::TRAINING_AVG_ITER_LABEL,
            self.num_fixed(avg_ms, 0)
        )
    }

    fn training_time_split_forward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){solve_wait}",
            Self::TRAINING_TIME_SPLIT_FORWARD_PREFIX
        )
    }

    fn training_time_split_backward(
        &self,
        duration: impl Display,
        pct: impl Display,
        solve_wait: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){solve_wait}",
            Self::TRAINING_TIME_SPLIT_BACKWARD_PREFIX
        )
    }

    fn training_time_split_serial(
        &self,
        duration: impl Display,
        pct: impl Display,
        breakdown: impl Display,
    ) -> String {
        format!(
            "{}{duration} ({pct}){breakdown}",
            Self::TRAINING_TIME_SPLIT_SERIAL_PREFIX
        )
    }

    fn training_phase_solve_wait(
        &self,
        solve: impl Display,
        wait: impl Display,
        wait_pct: impl Display,
    ) -> String {
        format!(
            "   {} {solve} \u{b7} {} {wait} ({wait_pct} of phase)",
            Self::TRAINING_PHASE_SOLVE_LABEL,
            Self::TRAINING_PHASE_WAIT_LABEL
        )
    }

    fn training_serial_breakdown(
        &self,
        bound: impl Display,
        selection: impl Display,
        allreduce: Option<impl Display>,
        sync: Option<impl Display>,
        other: impl Display,
    ) -> String {
        let mut parts = vec![format!("bound {bound}"), format!("selection {selection}")];
        if let Some(allreduce) = allreduce {
            parts.push(format!(
                "{} {allreduce}",
                Self::TRAINING_SERIAL_ALLREDUCE_LABEL
            ));
        }
        if let Some(sync) = sync {
            parts.push(format!("{} {sync}", Self::TRAINING_SERIAL_SYNC_LABEL));
        }
        parts.push(format!("other {other}"));
        format!("   {}", parts.join(" \u{b7} "))
    }

    const SIMULATION_COMPLETE_PREFIX: &'static str = "Simulation complete in ";
    const SIMULATION_EXPECTED_COST_LABEL: &'static str = "  Expected cost: ";
    const SIMULATION_EXPECTED_COST_STD: &'static str = "(std: ";
    const SIMULATION_AVG_SCENARIO_LABEL: &'static str = "  Avg/scenario: ";
    const SIMULATION_TIME_SPLIT_SOLVER_PREFIX: &'static str = "  Time split:   Solver ";
    const SIMULATION_TIME_SPLIT_OTHER_PREFIX: &'static str = "                Other  ";

    fn simulation_complete(&self, duration: impl Display) -> String {
        format!("{}{duration}", Self::SIMULATION_COMPLETE_PREFIX)
    }

    fn simulation_scenarios(&self, n_scenarios: u32) -> String {
        format!("({n_scenarios} scenarios)")
    }

    fn simulation_completed(&self, completed: u32) -> String {
        format!("  Completed: {completed}")
    }

    fn simulation_expected_cost(&self, mean: f64, ci95: f64, std_dev: f64) -> String {
        format!(
            "{}{} +/- {} {}{})",
            Self::SIMULATION_EXPECTED_COST_LABEL,
            self.num_sci(mean),
            self.num_sci(ci95),
            Self::SIMULATION_EXPECTED_COST_STD,
            self.num_sci(std_dev)
        )
    }

    fn simulation_avg_scenario(&self, avg_secs: f64) -> String {
        format!(
            "{}{}s",
            Self::SIMULATION_AVG_SCENARIO_LABEL,
            self.num_fixed(avg_secs, 3)
        )
    }

    fn simulation_time_split_solver(&self, duration: impl Display, pct: f64) -> String {
        format!(
            "{}{duration} ({}%)",
            Self::SIMULATION_TIME_SPLIT_SOLVER_PREFIX,
            self.num_fixed(pct, 0)
        )
    }

    fn simulation_time_split_other(&self, duration: impl Display, pct: f64) -> String {
        format!(
            "{}{duration} ({}%)",
            Self::SIMULATION_TIME_SPLIT_OTHER_PREFIX,
            self.num_fixed(pct, 0)
        )
    }

    const OUTPUT_WRITTEN_LABEL: &'static str = "Output written to";
    const STATISTICS_WRITTEN_LABEL: &'static str = "Statistics written to";

    fn output_write_duration(&self, write_secs: f64) -> String {
        format!("({}s)", self.num_fixed(write_secs, 1))
    }
}

impl ErrorText for En {
    const ERROR_LABEL: &'static str = "error:";
    const WARNING_LABEL: &'static str = "warning:";
    const VALIDATE_HINT: &'static str =
        "run `novomodelo validate <CASE_DIR>` for a full diagnostic report";
    const IO_HINT: &'static str = "check that the path exists and you have read/write permissions";
    const SOLVER_HINT: &'static str =
        "check constraint bounds (hydros may have conflicting min/max storage)";
    const INTERNAL_HINT: &'static str = "this may indicate a software or environment problem";
    const REPORT_HINT: &'static str =
        "report this at https://github.com/ons-ccee-epe/novomodelo/issues";
    const PEER_FAILURE_MESSAGE: &'static str =
        "rank 0 failed to write the run outputs; failing on every rank in lockstep";
    const PEER_FAILURE_CONTEXT: &'static str = "rank 0";
    const TRACING_WARN_LABEL: &'static str = " WARN";
    const TRACING_ERROR_LABEL: &'static str = "ERROR";

    fn io_error(&self, context: impl Display, source: impl Display) -> String {
        format!("I/O error in {context}: {source}")
    }

    fn backend_error(&self, err: &BackendError) -> String {
        format!("communication backend error: {err}")
    }

    fn comm_error(&self, err: &CommError) -> String {
        err.to_string()
    }

    fn sddp_error(&self, err: &SddpError) -> String {
        err.to_string()
    }

    fn simulation_error(&self, err: &SimulationError) -> String {
        err.to_string()
    }

    fn stochastic_error(&self, err: &StochasticError) -> String {
        err.to_string()
    }

    fn policy_load_error(&self, err: &FullFcfLoadError) -> String {
        err.to_string()
    }

    fn checkpoint_write_prefix(&self, iteration: u64) -> String {
        format!("checkpoint write at iteration {iteration}")
    }

    fn forward_pass_export_write_prefix(&self, iteration: u64) -> String {
        format!("forward-pass export write failed at iteration {iteration}")
    }

    fn lp_infeasible(&self, stage: usize, iteration: u64, scenario: usize) -> String {
        format!("LP infeasible at stage {stage}, iteration {iteration}, scenario {scenario}")
    }

    fn load_error(&self, err: &LoadError) -> String {
        err.to_string()
    }

    fn output_error(&self, err: &OutputError) -> String {
        err.to_string()
    }

    fn statistics_error(&self, err: &StatisticsError) -> String {
        err.to_string()
    }

    fn validation_header(&self, errors: usize, warnings: usize, path: impl Display) -> String {
        format!("Validation: {errors} errors, {warnings} warnings in {path}")
    }

    fn validate_serialize_error(&self, err: impl Display) -> String {
        format!("failed to serialize validate output: {err}")
    }

    fn case_dir_not_found(&self, path: impl Display) -> String {
        format!("case directory not found: {path}")
    }

    fn schema_generation_failed(&self, err: impl Display) -> String {
        format!("schema generation failed: {err}")
    }

    fn schema_serialization_error(&self, filename: impl Display, source: impl Display) -> String {
        format!("serialization error for schema {filename}: {source}")
    }

    const INIT_TEMPLATE_ARG_MISSING: &'static str =
        "template argument missing despite clap contract";
    const INIT_DIRECTORY_ARG_MISSING: &'static str =
        "directory argument missing despite clap contract";

    fn init_unknown_template(&self, name: impl Display, available: impl Display) -> String {
        format!("unknown template '{name}'. Available templates: {available}")
    }

    fn init_directory_not_empty(&self, path: impl Display) -> String {
        format!("directory '{path}' already exists and is not empty")
    }

    fn init_directory_not_empty_context(&self, path: impl Display) -> String {
        format!("use --force to overwrite existing files in '{path}'")
    }

    fn init_creating_directory(&self, path: impl Display) -> String {
        format!("creating directory '{path}'")
    }

    const ROOT_CONFIG_MISSING: &'static str =
        "root_config was None on rank 0 \u{2014} internal invariant violated";

    fn rank_panicked(&self, rank: usize) -> String {
        format!("rank {rank}: panicked; aborting the MPI job")
    }

    fn rank_prefix(&self, rank: usize) -> String {
        format!("rank {rank}:")
    }

    fn solver_stats_counter_overflow(&self, label: impl Display, value: u64) -> String {
        format!(
            "solver stats counter '{label}' = {value} \
             exceeds 2^53 (f64 integer-precision limit). MPI \
             allreduce(Sum) packing would lose precision. \
             Reduce iteration count or split the run."
        )
    }

    fn training_failed_trace(&self, iterations: u64, error: impl Display) -> String {
        format!("training failed after {iterations} iterations: {error}")
    }

    const BOUNDARY_POLICY_MISSING: &'static str = "rank 0 missing policy.boundary while boundary_requirements reports present \u{2014} internal invariant violated";

    fn boundary_reconciliation_write_failed(&self, err: impl Display) -> String {
        format!("failed to write boundary reconciliation: {err}")
    }

    fn solver_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("{solver} initialisation failed: {err}")
    }

    fn post_training_barrier_error(&self, err: impl Display) -> String {
        format!("post-training barrier error: {err}")
    }

    fn training_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("training solver stats allreduce error: {err}")
    }

    fn signal_handler_registration_failed(&self, err: impl Display) -> String {
        format!("signal handler registration failed: {err}")
    }

    fn signal_reraise_failed(&self, signal: usize, err: impl Display) -> String {
        format!("re-raising signal {signal} failed: {err}")
    }

    fn rank_agreement_error(&self, err: impl Display) -> String {
        format!("rank agreement error: {err}")
    }

    fn output_dir_not_shared(&self, output_dir: impl Display) -> String {
        format!(
            "rank 0 wrote a file under {output_dir} that another rank cannot read: \
             --output must name a directory every rank shares"
        )
    }

    const SIMULATION_DRAIN_PANICKED: &'static str = "simulation drain thread panicked";
    const SIMULATION_PEER_FAILED: &'static str =
        "a peer rank failed simulation; failing on every rank in lockstep";
    const SETUP_PEER_FAILED: &'static str =
        "a peer rank failed to load the case or the policy; failing on every rank in lockstep";
    const PEER_RANK_CONTEXT: &'static str = "another rank";
    const SIMULATION_PATH_CONTEXT: &'static str = "simulation path";
    const SIMULATION_SOLVER_STATS_CONTEXT: &'static str = "simulation solver stats";

    fn simulation_pool_init_failed(&self, solver: impl Display, err: impl Display) -> String {
        format!("{solver} initialisation failed for simulation pool: {err}")
    }

    fn post_simulation_barrier_error(&self, err: impl Display) -> String {
        format!("post-simulation barrier error: {err}")
    }

    fn simulation_cost_aggregation_error(&self, err: impl Display) -> String {
        format!("simulation cost aggregation error: {err}")
    }

    fn simulation_metadata_count_allreduce_error(&self, err: impl Display) -> String {
        format!("simulation metadata count allreduce error: {err}")
    }

    fn simulation_metadata_time_allreduce_error(&self, err: impl Display) -> String {
        format!("simulation metadata time allreduce error: {err}")
    }

    fn length_exchange_error(&self, context: impl Display, err: impl Display) -> String {
        format!("{context} length exchange error: {err}")
    }

    fn simulation_path_gather_error(&self, err: impl Display) -> String {
        format!("simulation path gather error: {err}")
    }

    fn simulation_solver_stats_allreduce_error(&self, err: impl Display) -> String {
        format!("simulation solver stats allreduce error: {err}")
    }

    fn simulation_solver_stats_gather_error(&self, err: impl Display) -> String {
        format!("simulation solver stats gather error: {err}")
    }

    const CASE_DIR_DOES_NOT_EXIST: &'static str = "case directory does not exist";
    const RAYON_ZERO_THREADS: &'static str =
        "rayon reported zero active threads \u{2014} unexpected state";
    const RAYON_POOL_INIT_FAILED: &'static str =
        "rayon global thread pool init failed; using existing pool";
    const STOCHASTIC_CONTEXT_MISSING_ON_ROOT: &'static str =
        "stochastic context missing on rank 0 after successful load";
    const HYDRO_MODELS_MISSING_ON_ROOT: &'static str =
        "hydro models missing on rank 0 after successful load";
    const PRE_TRAINING_EXPORT_FAILED: &'static str =
        "rank 0 pre-training export failed; failing on every rank in lockstep";
    const ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN: &'static str =
        "rank 0 resolved an estimation path but no correlation origin";
    const RANK_CHECKED_ARTIFACTS: [&'static str; 8] = [
        "opening tree",
        "PAR model",
        "hydro model set",
        "load model",
        "non-controllable source model",
        "training historical inflow library",
        "simulation historical inflow library",
        "stage LP template set",
    ];

    fn non_root_hydro_preprocessing_error(&self, err: impl Display) -> String {
        format!("hydro model preprocessing error on non-root rank: {err}")
    }

    fn rank_fingerprint_exchange_failed(&self, err: impl Display) -> String {
        format!("rank fingerprint exchange failed: {err}")
    }

    fn rank_fingerprint_mismatch(&self, what: impl Display, min: u64, max: u64) -> String {
        format!(
            "{what} differs across MPI ranks (fingerprints {min:#018x} to {max:#018x}); \
             every rank must build the same {what} from the same inputs"
        )
    }

    fn post_export_barrier_error(&self, err: impl Display) -> String {
        format!("post-export barrier error: {err}")
    }

    fn hydro_model_summary_write_failed(&self, err: impl Display) -> String {
        format!("failed to write hydro model summary: {err}")
    }

    fn provenance_report_write_failed(&self, err: impl Display) -> String {
        format!("failed to write provenance report: {err}")
    }

    fn scaling_report_write_failed(&self, err: impl Display) -> String {
        format!("failed to write scaling report: {err}")
    }

    fn stochastic_export_failed(&self, msg: impl Display) -> String {
        format!("stochastic export failed ({msg})")
    }

    const BROADCAST_ROOT_FAILED: &'static str = "rank 0 signaled broadcast failure (length 0)";
    const BROADCAST_ROOT_VALUE_LOST: &'static str =
        "broadcast_value: root value disappeared after serialization";

    fn broadcast_serialization_error(&self, err: impl Display) -> String {
        format!("serialization error: {err}")
    }

    fn broadcast_length_error(&self, err: impl Display) -> String {
        format!("broadcast error (length): {err}")
    }

    fn broadcast_length_conversion_error(&self, err: impl Display) -> String {
        format!("broadcast error (length conversion): {err}")
    }

    fn broadcast_data_error(&self, err: impl Display) -> String {
        format!("broadcast error (data): {err}")
    }

    fn broadcast_deserialization_error(&self, err: impl Display) -> String {
        format!("deserialization error: {err}")
    }

    const PARSE_TIP_LABEL: &'static str = "tip:";

    fn parse_invalid_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("invalid value {value} for {arg}")
    }

    fn parse_missing_value(&self, arg: impl Display) -> String {
        format!("a value is required for {arg} but none was supplied")
    }

    fn parse_value_validation(
        &self,
        value: impl Display,
        arg: impl Display,
        detail: impl Display,
    ) -> String {
        format!("invalid value {value} for {arg}: {detail}")
    }

    fn parse_possible_values(&self, list: impl Display) -> String {
        format!("[possible values: {list}]")
    }

    fn parse_similar_values(&self, count: usize, list: impl Display) -> String {
        if count == 1 {
            format!("a similar value exists: {list}")
        } else {
            format!("some similar values exist: {list}")
        }
    }

    fn parse_try_help(&self, flag: impl Display) -> String {
        format!("For more information, try {flag}.")
    }

    const PARSE_MISSING_REQUIRED: &'static str =
        "the following required arguments were not provided:";

    fn parse_unknown_argument(&self, arg: impl Display) -> String {
        format!("unexpected argument {arg} found")
    }

    fn parse_unknown_subcommand(&self, name: impl Display) -> String {
        format!("unrecognized subcommand {name}")
    }

    fn parse_argument_conflict(&self, arg: impl Display, prior: impl Display) -> String {
        format!("the argument {arg} cannot be used with {prior}")
    }

    fn parse_argument_repeated(&self, arg: impl Display) -> String {
        format!("the argument {arg} cannot be used multiple times")
    }

    fn parse_similar_arguments(&self, count: usize, list: impl Display) -> String {
        if count == 1 {
            format!("a similar argument exists: {list}")
        } else {
            format!("some similar arguments exist: {list}")
        }
    }

    fn parse_similar_subcommands(&self, count: usize, list: impl Display) -> String {
        if count == 1 {
            format!("a similar subcommand exists: {list}")
        } else {
            format!("some similar subcommands exist: {list}")
        }
    }

    fn parse_trailing_value_tip(&self, arg: impl Display, suggestion: impl Display) -> String {
        format!("to pass {arg} as a value, use {suggestion}")
    }

    fn parse_integer_error(&self, err: &std::num::ParseIntError) -> String {
        err.to_string()
    }

    fn parse_out_of_range(&self, value: i64, min: i64, max: i64) -> String {
        format!("{value} is not in {min}..={max}")
    }

    fn parse_subcommand_argument_tip(&self, usage: impl Display) -> String {
        format!("{usage} exists")
    }

    fn parse_double_dash_tip(&self, subcommand: impl Display, dashes: impl Display) -> String {
        format!("subcommand {subcommand} exists; to use it, remove the {dashes} before it")
    }

    fn parse_missing_subcommand(&self, name: impl Display) -> String {
        format!("{name} requires a subcommand but one was not provided")
    }

    fn parse_subcommand_values(&self, list: impl Display) -> String {
        format!("[subcommands: {list}]")
    }

    fn parse_unexpected_value(&self, value: impl Display, arg: impl Display) -> String {
        format!("unexpected value {value} for {arg} found; no more were expected")
    }

    fn parse_argument_conflicts(&self, arg: impl Display) -> String {
        format!("the argument {arg} cannot be used with:")
    }

    const PARSE_INVALID_UTF8: &'static str = "invalid UTF-8 was detected in one or more arguments";
}

impl DiagnosticText for En {
    fn diagnostic(&self, diagnostic: &Diagnostic) -> String {
        diagnostic.to_string()
    }

    fn entity(&self, _locator: Option<&EntityLocator>, entity: Option<&str>) -> Option<String> {
        entity.map(str::to_owned)
    }

    fn library_warning(
        &self,
        _code: &str,
        _args: &[(&'static str, WarningValue)],
    ) -> Option<String> {
        None
    }
}

impl CommandText for En {
    fn validate_valid_case(
        &self,
        buses: usize,
        hydros: usize,
        thermals: usize,
        lines: usize,
    ) -> String {
        format!("Valid case: {buses} buses, {hydros} hydros, {thermals} thermals, {lines} lines")
    }

    fn validate_boundary_priced(
        &self,
        boundary_date: impl Display,
        cuts: usize,
        active: usize,
    ) -> String {
        format!("boundary policy priced at {boundary_date}: {cuts} cuts, {active} active")
    }

    const VALIDATE_BOUNDARY_DIMENSION_ONLY: &'static str =
        "dimension-only load (entity manifest absent); no per-family tally";

    fn validate_boundary_reconciliation(&self, detail: impl Display) -> String {
        format!("boundary reconciliation: {detail}")
    }

    const BANNER_TAGLINE: &'static str = "Power systems in Rust";

    const VERSION_SOLVER_LABEL: &'static str = "solver: ";
    const VERSION_COMM_LABEL: &'static str = "comm:   ";
    const VERSION_CODECS_LABEL: &'static str = "codecs: ";
    const VERSION_ARCH_LABEL: &'static str = "arch:   ";
    const VERSION_BUILD_LABEL: &'static str = "build:  ";

    fn version_solver(&self, name: impl Display, version: impl Display) -> String {
        format!("{}{name} {version}", Self::VERSION_SOLVER_LABEL)
    }

    fn version_comm(&self, backend: impl Display) -> String {
        format!("{}{backend}", Self::VERSION_COMM_LABEL)
    }

    fn version_codecs(&self, codecs: impl Display) -> String {
        format!("{}{codecs}", Self::VERSION_CODECS_LABEL)
    }

    fn version_arch(&self, arch: impl Display, os: impl Display) -> String {
        format!("{}{arch}-{os}", Self::VERSION_ARCH_LABEL)
    }

    fn version_build(&self, profile: impl Display) -> String {
        format!("{}{profile}", Self::VERSION_BUILD_LABEL)
    }

    fn schema_exported(&self, count: usize, output_dir: impl Display) -> String {
        format!("Exported {count} schema files to {output_dir}")
    }

    const INIT_1DTOY_DESCRIPTION: &'static str = "Single-bus hydrothermal system with one hydro plant and two thermals over a 4-stage finite horizon";
    const INIT_1DTOY_CONFIG_DESCRIPTION: &'static str = "Algorithm configuration: training (forward passes, stopping rules) and simulation settings";
    const INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION: &'static str = "Boundary conditions: initial reservoir storage of each hydro plant at the start of the planning horizon";
    const INIT_1DTOY_PENALTIES_DESCRIPTION: &'static str = "Global penalty costs for constraint violations (deficit, excess, spillage, storage bounds, etc.)";
    const INIT_1DTOY_STAGES_DESCRIPTION: &'static str = "Planning horizon definition: policy graph type, discount rate, stage dates, time blocks, and scenario counts";
    const INIT_1DTOY_BUSES_DESCRIPTION: &'static str =
        "Electrical bus definitions with deficit cost segments";
    const INIT_1DTOY_HYDROS_DESCRIPTION: &'static str = "Hydro plant definitions: reservoir bounds, outflow limits, turbine model, and generation limits";
    const INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION: &'static str =
        "Per-(hydro, stage) production-model configuration carrying the productivity coefficient";
    const INIT_1DTOY_LINES_DESCRIPTION: &'static str =
        "Transmission line definitions (empty in this single-bus example)";
    const INIT_1DTOY_THERMALS_DESCRIPTION: &'static str =
        "Thermal plant definitions with piecewise cost segments and generation bounds";
    const INIT_1DTOY_INFLOW_STATS_DESCRIPTION: &'static str = "Seasonal PAR(p) statistics for hydro inflow scenario generation (mean, std, lag correlations)";
    const INIT_1DTOY_LOAD_STATS_DESCRIPTION: &'static str = "Seasonal PAR(p) statistics for electrical load scenario generation (mean, std, lag correlations)";
    const INIT_NEXT_STEPS: &'static str = "Next steps:";

    fn init_created(&self, directory: impl Display, template: impl Display) -> String {
        format!("Created {directory} case directory from template '{template}':")
    }

    const RUN_NOTHING_TO_DO: &'static str =
        "Training disabled, simulation disabled \u{2014} nothing to do.";
    const WRITING_TRAINING_OUTPUTS: &'static str = "Writing training outputs...";
    const WRITING_SIMULATION_OUTPUTS: &'static str = "Writing simulation outputs...";
    const WRITING_SIMULATION_STATISTICS: &'static str = "Writing simulation statistics...";
    const WRITING_FORWARD_PASS_STATISTICS: &'static str = "Writing forward-pass statistics...";

    fn training_failed_partial_outputs(
        &self,
        iterations: u64,
        output_dir: impl Display,
        policy_dir: impl Display,
    ) -> String {
        format!(
            "Training failed after {iterations} iterations. Partial outputs written to \
             {output_dir}; the partial policy is in {policy_dir}."
        )
    }

    const POLICY_LOADING_WARM_START: &'static str =
        "Loading prior policy for warm-start training...";
    const POLICY_LOADING_RESUME: &'static str = "Loading prior checkpoint for resume training...";
    const POLICY_LOADING_SIMULATION_ONLY: &'static str =
        "Training disabled. Loading policy for simulation-only mode...";

    fn policy_warm_start_loaded(&self, cuts_per_stage: usize) -> String {
        format!("Warm-start: loaded {cuts_per_stage} cuts per stage from prior policy.")
    }

    fn policy_resume_already_complete(&self, completed: u64, max_iterations: u64) -> String {
        format!(
            "WARNING: Checkpoint already completed {completed} iterations \
             (max_iterations = {max_iterations}). No additional training will occur."
        )
    }

    fn policy_resume_loaded(&self, cuts_per_stage: usize, completed: u64) -> String {
        format!(
            "Resume: loaded {cuts_per_stage} cuts per stage, \
             resuming from iteration {completed}."
        )
    }

    const EXPORTING_STOCHASTIC_ARTIFACTS: &'static str = "Exporting stochastic artifacts...";

    fn loading_case(&self, path: impl Display) -> String {
        format!("Loading case: {path}")
    }

    fn no_statistics_source(&self, output_dir: impl Display) -> String {
        format!("no completed simulation or training with a forward-pass export under {output_dir}")
    }

    fn statistics_source_skipped(&self, tree: impl Display) -> String {
        format!("{tree} not found: skipped")
    }

    fn boundary_inflow_lag_depth(&self, depth: u32) -> String {
        format!("Boundary policy: inflow-lag depth {depth}")
    }
}

impl HelpText for En {
    const WRITES_VALUE_LISTS: bool = false;
    const ABOUT: &'static str = "Power system optimization in Rust";
    const COLOR_HELP: &'static str = "Control ANSI color output on stdout and stderr";
    const COLOR_LONG_HELP: &'static str = "Control ANSI color output on stdout and stderr.\n\n`always` forces color on (useful under `mpiexec` which pipes output through a non-TTY). `never` disables all color. `auto` lets the terminal detection decide.";
    const COLOR_AUTO_HELP: &'static str =
        "Enable color on each of stdout and stderr that is a TTY (default)";
    const COLOR_ALWAYS_HELP: &'static str =
        "Always emit ANSI color escapes, even on a stream that is not a TTY";
    const COLOR_NEVER_HELP: &'static str = "Never emit ANSI color escapes";
    const INIT_ABOUT: &'static str = "Scaffold a new case directory from an embedded template";
    const RUN_ABOUT: &'static str = "Load a case directory, train a policy, and run simulation";
    const VALIDATE_ABOUT: &'static str =
        "Validate a case directory and print a structured diagnostic report";
    const STATISTICS_ABOUT: &'static str =
        "Rebuild the statistics trees of an existing run directory without solving";
    const SCHEMA_ABOUT: &'static str = "Manage JSON Schema files for case directory input types";
    const VERSION_ABOUT: &'static str = "Print version, solver backend, and build information";
    const RUN_CASE_DIR_HELP: &'static str =
        "Path to the case directory containing the input data files";
    const STATISTICS_CASE_DIR_HELP: &'static str =
        "Path to the case directory the run was made from";
    const RUN_OUTPUT_HELP: &'static str =
        "Output directory for results (defaults to `<CASE_DIR>/output/`)";
    const RUN_QUIET_HELP: &'static str =
        "Suppress the banner and progress bars. Errors still go to stderr";
    const RUN_THREADS_HELP: &'static str =
        "Worker threads per MPI rank for parallel scenario processing. Defaults to 1 when omitted";
    const STATISTICS_OUTPUT_HELP: &'static str =
        "Run directory whose statistics trees are rebuilt (defaults to `<CASE_DIR>/output/`)";
    const STATISTICS_QUIET_HELP: &'static str = "Suppress the skip lines and the timing lines, so stdout stays empty. Errors still go to stderr";
    const STATISTICS_THREADS_HELP: &'static str =
        "Worker threads of the statistics step. Defaults to 1 when omitted";
    const RUN_COMM_BACKEND_HELP: &'static str = "Communication backend. `auto` (default) selects `mpi` when launched under an MPI launcher (`mpiexec`/`mpirun`/`srun`) and `local` otherwise; `local` forces single-process; `mpi` forces the MPI backend (requires the binary to be built with the `mpi` feature and launched under an MPI launcher)";
    const RUN_COMM_BACKEND_LONG_HELP: &'static str = Self::RUN_COMM_BACKEND_HELP;
    const COMM_BACKEND_AUTO_HELP: &'static str = "Auto-detect (default): the MPI backend when launched under an MPI launcher (`mpiexec`/`mpirun`/`srun`), otherwise the local backend";
    const COMM_BACKEND_LOCAL_HELP: &'static str = "Single-process local backend";
    const COMM_BACKEND_MPI_HELP: &'static str =
        "MPI backend; requires the binary to be built with the `mpi` feature";
    const VALIDATE_CASE_DIR_HELP: &'static str = "Path to the case directory to validate";
    const VALIDATE_JSON_HELP: &'static str = "Emit the boundary reconciliation outcome as a single JSON object to stdout instead of the human-readable report";
    const VALIDATE_OUTPUT_HELP: &'static str = "Output directory whose policy a configured warm-start, resume or simulation-only load is checked against (defaults to `<CASE_DIR>/output/`, as for `novomodelo run`)";
    const INIT_TEMPLATE_HELP: &'static str = "Template name to scaffold (e.g. `1dtoy`)";
    const INIT_LIST_HELP: &'static str = "List all available templates and exit";
    const INIT_FORCE_HELP: &'static str = "Overwrite existing files in the target directory";
    const INIT_DIRECTORY_HELP: &'static str =
        "Target directory where template files will be written";
    const SCHEMA_EXPORT_ABOUT: &'static str =
        "Export JSON Schema files for all input types to a directory";
    const SCHEMA_OUTPUT_DIR_HELP: &'static str = "Directory to write schema files into";
    const SCHEMA_OUTPUT_DIR_LONG_HELP: &'static str = "Directory to write schema files into.\n\nThe directory is created if it does not exist. Existing schema files are overwritten without prompting (schemas are generated, not hand-edited).";
    const USAGE_HEADING: &'static str = "Usage";
    const ARGUMENTS_HEADING: &'static str = "Arguments";
    const OPTIONS_HEADING: &'static str = "Options";
    const COMMANDS_HEADING: &'static str = "Commands";
    const HELP_FLAG_HELP: &'static str = "Print help (see more with '--help')";
    const HELP_FLAG_LONG_HELP: &'static str = "Print help (see a summary with '-h')";
    const HELP_SUBCOMMAND_ABOUT: &'static str =
        "Print this message or the help of the given subcommand(s)";
    const HELP_SUBCOMMAND_ARG_HELP: &'static str = "Print help for the subcommand(s)";
}

impl PayloadText for En {
    fn parse_detail(&self, detail: &ParseDetail) -> String {
        detail.to_string()
    }

    fn schema_reason(&self, reason: &SchemaReason) -> String {
        reason.to_string()
    }

    fn core_validation_error(&self, err: &ValidationError) -> String {
        err.to_string()
    }

    fn constraint_reason(&self, reason: &ConstraintReason) -> String {
        reason.to_string()
    }

    fn validation_reason(&self, reason: &ValidationReason) -> String {
        reason.to_string()
    }

    fn policy_load_warning(&self, warning: &PolicyLoadWarning) -> String {
        warning.to_string()
    }

    fn inflow_residual_warning(&self, warning: &InflowResidualWarning) -> String {
        warning.to_string()
    }

    fn boundary_dropped_detail(&self, detail: &DroppedSourceDetail) -> String {
        detail.to_string()
    }

    fn par_order_detail(&self, detail: &ParOrderDetail) -> Vec<String> {
        detail.lines()
    }

    fn invalid_correlation_reason(&self, reason: &InvalidCorrelationReason) -> String {
        reason.to_string()
    }

    fn invalid_par_parameters_reason(&self, reason: &InvalidParParametersReason) -> String {
        reason.to_string()
    }

    fn insufficient_data_reason(&self, reason: &InsufficientDataReason) -> String {
        reason.to_string()
    }

    fn unsupported_noise_method_reason(&self, reason: &UnsupportedNoiseMethodReason) -> String {
        reason.to_string()
    }
}
