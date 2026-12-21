//! Post-run summary block for the `novomodelo run` command.
//!
//! One printing function per run phase, each emitting its section independently
//! so the caller can place it at the right point in the execution flow. Every
//! `print_*` writer ignores write errors (fire-and-forget); most also share their
//! exact rendered lines with tests through a private `*_lines`/`*_line` helper, so
//! tests assert on the same code path production prints from.

use chrono::NaiveDate;
use console::Term;
use novomodelo_comm::ExecutionTopology;
use novomodelo_core::Hydro;
use novomodelo_io::SetupTimings;

use std::fmt::Display;
use std::ops::Add;
use std::path::Path;

use novomodelo_sddp::{
    BoundaryReconciliation, BoundaryReconciliationReport, HydroModelSummary, ModelProvenanceReport,
};

use crate::i18n::{Active as T, NumberText, PayloadText, SummaryText};

fn hydro_model_summary_lines(summary: &HydroModelSummary) -> Vec<String> {
    vec![
        console::style(T::HYDRO_MODELS_HEADER).bold().to_string(),
        T.hydro_production(summary.n_constant, summary.n_fpha, summary.total_planes),
        T.hydro_evaporation(summary.n_evaporation, summary.n_no_evaporation),
    ]
}

/// Print hydro model summary to `out`.
pub fn print_hydro_model_summary(out: &Term, summary: &HydroModelSummary) {
    for line in hydro_model_summary_lines(summary) {
        let _ = out.write_line(&line);
    }
}

/// Format a sorted list of ids into a compact range string.
///
/// Contiguous sequences use en-dash notation (`0–3`). Non-contiguous ids are
/// comma-separated. Mixed sequences interleave both styles: `0–2, 7, 9–11`.
/// An empty slice returns an empty string.
///
/// # Examples
///
/// ```ignore
/// assert_eq!(format_id_ranges(&[0, 1, 2, 3]), "0–3");
/// assert_eq!(format_id_ranges(&[0, 2, 5]),    "0, 2, 5");
/// assert_eq!(format_id_ranges(&[0, 1, 2, 7, 9, 10, 11]), "0–2, 7, 9–11");
/// ```
fn format_id_ranges<Id>(ids: &[Id]) -> String
where
    Id: Copy + PartialEq + Display + Add<Output = Id> + From<u8>,
{
    if ids.is_empty() {
        return String::new();
    }
    let mut segments: Vec<String> = Vec::new();
    let mut start = ids[0];
    let mut end = ids[0];

    let format_segment = |start: Id, end: Id| {
        if end == start {
            format!("{start}")
        } else {
            format!("{start}\u{2013}{end}")
        }
    };

    for &r in &ids[1..] {
        if r == end + Id::from(1) {
            end = r;
        } else {
            segments.push(format_segment(start, end));
            start = r;
            end = r;
        }
    }
    segments.push(format_segment(start, end));
    segments.join(", ")
}

/// Print the execution topology summary to `out`.
///
/// Renders a bold header followed by indented detail lines showing the
/// communication backend, threading configuration, and process layout.
/// Called once after the banner, before any phase output.
///
/// For a **local** backend the output is:
///
/// ```text
/// Execution
///   Backend:   local
///   Host:      hostname
///   Threads:   5 rayon threads
/// ```
///
/// For **MPI** on a single node:
///
/// ```text
/// Execution
///   Backend:   MPI (Open MPI v4.1.6, MPI 4.0)
///   Threads:   Funneled, 5 rayon threads per rank
///   Layout:    4 ranks on hostname
/// ```
///
/// For **MPI** across multiple nodes, a per-host breakdown is added, and an
/// optional SLURM line is appended when scheduler metadata is present.
pub fn print_execution_topology(
    out: &Term,
    topology: &ExecutionTopology,
    n_threads: usize,
    solver_name: &str,
    solver_version: Option<&str>,
) {
    for line in execution_topology_lines(topology, n_threads, solver_name, solver_version) {
        let _ = out.write_line(&line);
    }
}

fn execution_topology_lines(
    topology: &ExecutionTopology,
    n_threads: usize,
    solver_name: &str,
    solver_version: Option<&str>,
) -> Vec<String> {
    use novomodelo_comm::BackendKind;

    let mut lines = vec![console::style(T::EXECUTION_HEADER).bold().to_string()];
    lines.push(T.execution_solver(solver_name, solver_version));

    match topology.backend {
        BackendKind::Local => {
            lines.push(T.execution_backend(T::EXECUTION_BACKEND_LOCAL));
            lines.push(T.execution_host(topology.leader_hostname()));
            lines.push(T.execution_threads(n_threads));
        }
        BackendKind::Mpi => {
            let runtime = topology
                .mpi
                .as_ref()
                .map(|mpi| (&mpi.library_version, &mpi.standard_version));
            lines.push(T.execution_backend(T.execution_mpi(runtime)));

            let thread_level = topology.mpi.as_ref().map(|mpi| &mpi.thread_level);
            lines.push(T.execution_threads_per_rank(thread_level, n_threads));

            let world_size = topology.world_size;
            let num_hosts = topology.num_hosts();
            if num_hosts <= 1 {
                lines.push(T.execution_layout_single_host(world_size, topology.leader_hostname()));
            } else {
                lines.push(T.execution_layout_multi_host(world_size, num_hosts));
                for host in &topology.hosts {
                    let range = format_id_ranges(&host.ranks);
                    lines.push(T.execution_host_ranks(&host.hostname, range, host.ranks.len()));
                }
            }

            if let Some(ref slurm) = topology.slurm {
                lines.push(T.execution_slurm(
                    &slurm.job_id,
                    slurm.node_list.as_ref(),
                    slurm.cpus_per_task,
                ));
            }
        }
        BackendKind::Auto => {
            lines.push(T.execution_backend(format!("{:?}", topology.backend)));
            lines.push(T.execution_threads(n_threads));
        }
    }
    lines
}

fn setup_summary_lines(timings: &SetupTimings) -> Vec<String> {
    vec![
        console::style(T::SETUP_HEADER).bold().to_string(),
        T.setup_load(format_split_duration(timings.load_seconds)),
        T.setup_stochastic_fit(format_split_duration(timings.stochastic_fit_seconds)),
        T.setup_production_fit(format_split_duration(timings.production_fit_seconds)),
        T.setup_evaporation_fit(format_split_duration(timings.evaporation_fit_seconds)),
        T.setup_broadcast(format_split_duration(timings.broadcast_seconds)),
    ]
}

/// Print setup timing summary to `out`.
pub fn print_setup_summary(out: &Term, timings: &SetupTimings) {
    for line in setup_summary_lines(timings) {
        let _ = out.write_line(&line);
    }
}

fn provenance_summary_lines(report: &ModelProvenanceReport) -> Vec<String> {
    let inflow = &report.inflow;
    vec![
        console::style(T::PROVENANCE_HEADER).bold().to_string(),
        T.provenance_estimation_path(&inflow.estimation_path),
        T.provenance_seasonal_stats(&inflow.seasonal_stats_source),
        T.provenance_ar_coefficients(
            &inflow.ar_coefficients_source,
            inflow.ar_method.as_ref(),
            inflow.ar_max_order,
        ),
        T.provenance_correlation(&inflow.correlation_source),
        T.provenance_opening_tree(&inflow.opening_tree_source),
    ]
}

/// Print model provenance summary to `out`.
pub fn print_provenance_summary(out: &Term, report: &ModelProvenanceReport) {
    for line in provenance_summary_lines(report) {
        let _ = out.write_line(&line);
    }
}

/// Wording is independent of [`BoundaryReconciliationReport::summary_line`]
/// (the line `novomodelo validate` prints); totals come from
/// [`BoundaryReconciliationReport::tally_totals`].
fn format_boundary_reconciliation_row(report: &BoundaryReconciliationReport) -> String {
    if !report.reconciled {
        return T::BOUNDARY_DIMENSION_ONLY.to_string();
    }
    let totals = report.tally_totals();
    T.boundary_tally(
        totals.copy,
        totals.fan_out,
        totals.filled_from_storage,
        totals.default_zero,
    )
}

fn boundary_summary_lines(
    loaded: usize,
    active: usize,
    boundary_date: NaiveDate,
    path: &Path,
    report: &BoundaryReconciliationReport,
    hydros: &[Hydro],
) -> Vec<String> {
    let mut lines = vec![
        console::style(T::BOUNDARY_HEADER).bold().to_string(),
        T.boundary_cuts_loaded(loaded, active, boundary_date),
        T.boundary_source(path.display()),
        T.boundary_reconciliation(format_boundary_reconciliation_row(report)),
    ];
    if let Some(detail) = report.dropped_source_detail() {
        lines.push(T.boundary_dropped(console::style(T.boundary_dropped_detail(&detail)).yellow()));
    }
    if let Some(detail) = report.par_order_detail(hydros) {
        lines.extend(
            T.par_order_detail(&detail)
                .into_iter()
                .map(|line| format!("  {line}")),
        );
    }
    lines
}

/// Print boundary-policy load summary to `out`. `hydros` are the study's plants, by which a
/// PAR-order difference names its plant.
pub fn print_boundary_summary(out: &Term, reconciled: &BoundaryReconciliation, hydros: &[Hydro]) {
    for line in boundary_summary_lines(
        reconciled.cuts.len(),
        reconciled.cuts.active_count(),
        reconciled.boundary_date,
        &reconciled.checkpoint_path,
        reconciled.cuts.report(),
        hydros,
    ) {
        let _ = out.write_line(&line);
    }
}

/// Training convergence metrics and timing for display in the post-run summary.
///
/// The phase-wall, wait, and serial `*_seconds` timing fields are `None` when
/// per-iteration timing is unavailable.
pub struct TrainingSummary {
    /// Total number of iterations completed.
    pub iterations: u64,

    /// Whether training converged within the configured tolerance.
    pub converged: bool,

    /// Iteration at which convergence was detected; `None` when training terminated for another reason.
    pub converged_at: Option<u64>,

    /// Human-readable termination reason (e.g., `"iteration_limit"`).
    pub reason: String,

    /// Final lower bound on the optimal value ($/stage).
    pub lower_bound: f64,

    /// Final upper bound estimate ($/stage).
    pub upper_bound: f64,

    /// Standard deviation of the upper bound estimate across forward-pass scenarios.
    pub upper_bound_std: f64,

    /// Relative gap between upper and lower bounds as a percentage.
    pub gap_percent: f64,

    /// Number of policy rows active in the pool at the end of training.
    pub total_rows_active: u64,

    /// Total number of policy rows generated over the entire training run.
    pub total_rows_generated: u64,

    /// Rows loaded from a boundary policy; zero when no boundary policy loaded.
    pub total_rows_loaded: u64,

    /// Sum of resident rows-in-LP over every lazy-selection solve (reduced across
    /// ranks). Zero for pool-deactivating methods; only the `dynamic` method
    /// populates it.
    pub rows_in_lp_total: u64,

    /// Number of lazy-selection solves (reduced across ranks).
    pub rows_in_lp_solve_count: u64,

    /// Largest resident rows-in-LP over any single lazy-selection solve (reduced
    /// across ranks).
    pub rows_in_lp_max: u64,

    /// Number of stages in the planning horizon.
    pub num_stages: u32,

    /// Total number of LP solves across all ranks, stages, iterations, and
    /// passes.  Aggregated via `allreduce(Sum)` so that the reported value is
    /// invariant regardless of the parallel configuration.
    pub total_lp_solves: u64,

    /// Total elapsed wall-clock time for the training run (milliseconds).
    pub total_time_ms: u64,

    /// Number of solves that returned optimal on the first attempt.
    pub total_first_try: u64,

    /// Number of solves that required retry escalation.
    pub total_retried: u64,

    /// Number of solves that exhausted all retry levels.
    pub total_failed: u64,

    /// Forward-phase cumulative LP solve wall time in seconds, summed across all (rank, worker) pairs.
    pub total_forward_solve_seconds: f64,

    /// Backward-phase cumulative LP solve wall time in seconds, summed
    /// across all (rank, worker) pairs. See [`Self::total_forward_solve_seconds`].
    pub total_backward_solve_seconds: f64,

    /// Effective parallelism (`n_ranks * n_workers_local`).
    pub parallelism: u32,

    /// Initial optimality gap (iteration 1) in percent; `None` when convergence data is unavailable or the run completed in zero iterations.
    pub initial_gap_percent: Option<f64>,

    /// Coordinator-measured forward-phase wall, from `forward_wall_ms`.
    pub forward_phase_wall_seconds: Option<f64>,

    /// Coordinator-measured backward-phase wall, from `backward_wall_ms`.
    pub backward_phase_wall_seconds: Option<f64>,

    /// Forward-phase worker wait (load imbalance), from `fwd_load_imbalance_ms`.
    pub forward_wait_seconds: Option<f64>,

    /// Backward-phase worker wait (load imbalance across all ranks), from `bwd_load_imbalance_ms`.
    pub backward_wait_seconds: Option<f64>,

    /// `Serial`-bucket lower-bound evaluation time, from `lower_bound_ms`.
    pub serial_lower_bound_seconds: Option<f64>,

    /// `Serial`-bucket row-selection time, from `cut_selection_ms`.
    pub serial_cut_selection_seconds: Option<f64>,

    /// `Serial`-bucket per-stage row-sync `allgatherv` time, from `cut_sync_ms`.
    pub serial_cut_sync_seconds: Option<f64>,

    /// `Serial`-bucket MPI allreduce (forward bound synchronization) time,
    /// from `mpi_allreduce_ms`.
    pub serial_allreduce_seconds: Option<f64>,

    /// `Serial`-bucket rayon scheduling overhead, summed over both phases
    /// (`fwd_scheduling_overhead_ms + bwd_scheduling_overhead_ms`).
    pub serial_scheduling_seconds: Option<f64>,
}

/// Simulation completion statistics for display in the post-run summary.
pub struct SimulationSummary {
    /// Total number of scenarios dispatched for simulation.
    pub n_scenarios: u32,

    /// Number of scenarios that completed without error.
    pub completed: u32,

    /// Total elapsed wall-clock time for the simulation phase (milliseconds).
    pub total_time_ms: u64,

    /// Global mean cost across all scenarios (aggregated across MPI ranks).
    pub mean_cost: Option<f64>,

    /// Global standard deviation of cost across all scenarios.
    pub std_cost: Option<f64>,

    /// Total LP solves across all scenarios.
    pub total_lp_solves: u64,

    /// Solves that returned optimal on the first attempt.
    pub total_first_try: u64,

    /// Solves that required retry escalation before succeeding.
    pub total_retried: u64,

    /// Solves that exhausted all retry levels.
    pub total_failed_solves: u64,

    /// Cumulative LP solve wall time in seconds, summed across all (rank, worker) pairs.
    pub total_solve_time_seconds: f64,

    /// Effective parallelism (`n_ranks * n_workers_local`).
    pub parallelism: u32,
}

#[allow(clippy::cast_precision_loss)]
fn format_duration(ms: u64) -> String {
    let total_secs = ms / 1000;
    if total_secs < 60 {
        let tenths = ms / 100;
        format!("{}s", T.num_fixed(tenths as f64 / 10.0, 1))
    } else if total_secs < 3600 {
        let mins = total_secs / 60;
        let secs = total_secs % 60;
        format!("{mins}m {secs}s")
    } else {
        let hours = total_secs / 3600;
        let mins = (total_secs % 3600) / 60;
        format!("{hours}h {mins}m")
    }
}

fn format_convergence_detail(converged: bool, converged_at: Option<u64>, reason: &str) -> String {
    if converged && let Some(iter) = converged_at {
        return T.training_converged_at(iter);
    }
    reason.to_string()
}

/// Format a duration for the time-split breakdown lines.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn format_split_duration(seconds: f64) -> String {
    if seconds < 1.0 {
        let ms = (seconds * 1000.0).round() as u64;
        format!("{ms}ms")
    } else if seconds < 60.0 {
        format!("{}s", T.num_fixed(seconds, 1))
    } else if seconds < 3600.0 {
        let total = seconds.round() as u64;
        format!("{}m {}s", total / 60, total % 60)
    } else {
        let total = seconds.round() as u64;
        format!("{}h {}m", total / 3600, (total % 3600) / 60)
    }
}

/// Per-worker average wall time = `cumulative_seconds / parallelism`, capped at `cap_seconds`.
fn per_worker_mean_seconds(cumulative_seconds: f64, parallelism: u32, cap_seconds: f64) -> f64 {
    if parallelism == 0 {
        return 0.0;
    }
    (cumulative_seconds / f64::from(parallelism))
        .min(cap_seconds)
        .max(0.0)
}

/// Render a percentage for the time-split breakdown, showing `<1%` instead of
/// rounding a nonzero share down to `0%`.
fn format_pct(pct: f64) -> String {
    if pct > 0.0 && pct < 1.0 {
        "<1%".to_string()
    } else {
        format!("{}%", T.num_fixed(pct, 0))
    }
}

fn pct_of(part: f64, total: f64) -> f64 {
    if total > 0.0 {
        100.0 * part / total
    } else {
        0.0
    }
}

/// The three training Time-split component walls (forward, backward, serial),
/// in seconds. `None` when per-iteration phase-wall timing is unavailable.
#[allow(clippy::cast_precision_loss)]
fn time_split_training_walls(t: &TrainingSummary) -> Option<(f64, f64, f64)> {
    let forward_wall = t.forward_phase_wall_seconds?;
    let backward_wall = t.backward_phase_wall_seconds?;
    let total_s = t.total_time_ms as f64 / 1000.0;
    let serial_wall = (total_s - forward_wall - backward_wall).max(0.0);
    Some((forward_wall, backward_wall, serial_wall))
}

/// The `solve {..} · wait {..}` suffix for a phase Time-split line; empty when per-worker solve data is unavailable.
fn format_phase_solve_wait(
    solve_cumulative: f64,
    wait: Option<f64>,
    parallelism: u32,
    phase_wall: f64,
) -> String {
    let Some(wait) = wait else {
        return String::new();
    };
    if parallelism == 0 {
        return String::new();
    }
    let solve = per_worker_mean_seconds(solve_cumulative, parallelism, phase_wall);
    T.training_phase_solve_wait(
        format_split_duration(solve),
        format_split_duration(wait),
        format_pct(pct_of(wait, phase_wall)),
    )
}

/// Serial Time-split breakdown; `allreduce`/`sync` inserted only when nonzero (MPI runs).
fn format_serial_breakdown(t: &TrainingSummary, serial_wall: f64) -> String {
    let bound = t.serial_lower_bound_seconds.unwrap_or(0.0);
    let selection = t.serial_cut_selection_seconds.unwrap_or(0.0);
    let allreduce = t.serial_allreduce_seconds.unwrap_or(0.0);
    let cut_sync = t.serial_cut_sync_seconds.unwrap_or(0.0);
    let scheduling = t.serial_scheduling_seconds.unwrap_or(0.0);

    let allreduce = (allreduce > 0.0).then_some(allreduce);
    let cut_sync = (cut_sync > 0.0).then_some(cut_sync);
    let mut accounted = bound + selection;
    if let Some(allreduce) = allreduce {
        accounted += allreduce;
    }
    if let Some(cut_sync) = cut_sync {
        accounted += cut_sync;
    }
    // Floor at `scheduling` so known component is never hidden below the residual clamp.
    let other = (serial_wall - accounted).max(scheduling).max(0.0);

    T.training_serial_breakdown(
        format_split_duration(bound),
        format_split_duration(selection),
        allreduce.map(format_split_duration),
        cut_sync.map(format_split_duration),
        format_split_duration(other),
    )
}

/// Three-line training `Time split` block; empty when phase-wall timing unavailable.
#[allow(clippy::cast_precision_loss)]
fn format_time_split_training(t: &TrainingSummary) -> Vec<String> {
    let Some((forward_wall, backward_wall, serial_wall)) = time_split_training_walls(t) else {
        return Vec::new();
    };
    let total_s = t.total_time_ms as f64 / 1000.0;

    vec![
        T.training_time_split_forward(
            format_split_duration(forward_wall),
            format_pct(pct_of(forward_wall, total_s)),
            format_phase_solve_wait(
                t.total_forward_solve_seconds,
                t.forward_wait_seconds,
                t.parallelism,
                forward_wall,
            ),
        ),
        T.training_time_split_backward(
            format_split_duration(backward_wall),
            format_pct(pct_of(backward_wall, total_s)),
            format_phase_solve_wait(
                t.total_backward_solve_seconds,
                t.backward_wait_seconds,
                t.parallelism,
                backward_wall,
            ),
        ),
        T.training_time_split_serial(
            format_split_duration(serial_wall),
            format_pct(pct_of(serial_wall, total_s)),
            format_serial_breakdown(t, serial_wall),
        ),
    ]
}

/// Pool-level `active / generated` counts, plus a rows-in-LP line when lazy selection ran (`rows_in_lp_solve_count > 0`).
/// Lazy runs annotate the pool total per-stage so it's comparable to per-solve rows-in-LP figures.
/// Boundary-loaded cuts split the generated count when `total_rows_loaded > 0`.
fn policy_rows_lines(t: &TrainingSummary) -> Vec<String> {
    let mean_active_per_stage = if t.rows_in_lp_solve_count > 0 && t.num_stages > 0 {
        #[allow(clippy::cast_precision_loss)]
        let avg = t.total_rows_active as f64 / f64::from(t.num_stages);
        Some(avg)
    } else {
        None
    };
    let mut out = vec![T.training_policy_rows(
        t.total_rows_active,
        t.total_rows_generated,
        t.total_rows_loaded,
        mean_active_per_stage,
    )];
    if t.rows_in_lp_solve_count > 0 {
        #[allow(clippy::cast_precision_loss)]
        let mean = t.rows_in_lp_total as f64 / t.rows_in_lp_solve_count as f64;
        out.push(T.training_rows_in_lp(mean, t.rows_in_lp_max, t.rows_in_lp_solve_count));
    }
    out
}

fn training_summary_lines(t: &TrainingSummary) -> Vec<String> {
    let duration = format_duration(t.total_time_ms);
    let convergence_detail = format_convergence_detail(t.converged, t.converged_at, &t.reason);

    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "{} {}",
        console::style(T.training_complete(duration)).bold(),
        T.training_iterations(t.iterations, convergence_detail)
    ));
    lines.push(T.training_lower_bound(t.lower_bound));
    lines.push(T.training_upper_bound(t.upper_bound, t.upper_bound_std));
    lines.push(T.training_gap(t.gap_percent, t.initial_gap_percent));
    lines.extend(policy_rows_lines(t));
    lines.push(T.lp_solves(
        t.total_lp_solves,
        t.total_first_try,
        t.total_retried,
        t.total_failed,
    ));
    if t.iterations > 0 {
        #[allow(clippy::cast_precision_loss)]
        let avg_iter_ms = t.total_time_ms as f64 / t.iterations as f64;
        lines.push(T.training_avg_iter(avg_iter_ms));
    }
    lines.extend(format_time_split_training(t));
    lines
}

/// Print training summary to `out`.
pub fn print_training_summary(out: &Term, t: &TrainingSummary) {
    for line in training_summary_lines(t) {
        let _ = out.write_line(&line);
    }
}

fn simulation_summary_lines(sim: &SimulationSummary) -> Vec<String> {
    let duration = format_duration(sim.total_time_ms);

    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "{} {}",
        console::style(T.simulation_complete(duration)).bold(),
        T.simulation_scenarios(sim.n_scenarios)
    ));
    lines.push(T.simulation_completed(sim.completed));
    if let (Some(mean), Some(std)) = (sim.mean_cost, sim.std_cost) {
        let ci95 = if sim.n_scenarios >= 2 {
            1.96 * std / (f64::from(sim.n_scenarios)).sqrt()
        } else {
            0.0
        };
        lines.push(T.simulation_expected_cost(mean, ci95, std));
    }
    lines.push(T.lp_solves(
        sim.total_lp_solves,
        sim.total_first_try,
        sim.total_retried,
        sim.total_failed_solves,
    ));
    if sim.completed > 0 {
        #[allow(clippy::cast_precision_loss)]
        let avg_s = sim.total_time_ms as f64 / 1000.0 / f64::from(sim.completed);
        lines.push(T.simulation_avg_scenario(avg_s));
    }
    #[allow(clippy::cast_precision_loss)]
    let total_s = sim.total_time_ms as f64 / 1000.0;
    let solver = per_worker_mean_seconds(sim.total_solve_time_seconds, sim.parallelism, total_s);
    let other = (total_s - solver).max(0.0);
    lines.push(
        T.simulation_time_split_solver(format_split_duration(solver), pct_of(solver, total_s)),
    );
    lines.push(T.simulation_time_split_other(format_split_duration(other), pct_of(other, total_s)));
    lines
}

/// Print simulation summary to `out`.
pub fn print_simulation_summary(out: &Term, sim: &SimulationSummary) {
    for line in simulation_summary_lines(sim) {
        let _ = out.write_line(&line);
    }
}

fn written_path_line(label: &str, dir: &Path, write_secs: f64) -> String {
    format!(
        "{} {}/ {}",
        console::style(label).bold(),
        console::style(dir.display()).dim(),
        console::style(T.output_write_duration(write_secs)).dim()
    )
}

fn output_path_line(output_dir: &Path, write_secs: f64) -> String {
    written_path_line(T::OUTPUT_WRITTEN_LABEL, output_dir, write_secs)
}

/// Print output path and write duration to `out`.
pub fn print_output_path(out: &Term, output_dir: &Path, write_secs: f64) {
    let _ = out.write_line(&output_path_line(output_dir, write_secs));
}

/// Print a statistics tree path and its write duration to `out`.
pub fn print_statistics_path(out: &Term, statistics_dir: &Path, write_secs: f64) {
    let _ = out.write_line(&written_path_line(
        T::STATISTICS_WRITTEN_LABEL,
        statistics_dir,
        write_secs,
    ));
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use console::Term;

    use crate::i18n::{Active as T, NumberText, PayloadText, SummaryText};

    use super::{
        SimulationSummary, TrainingSummary, format_duration, format_split_duration,
        output_path_line, policy_rows_lines, print_output_path, print_simulation_summary,
        print_training_summary, simulation_summary_lines, time_split_training_walls,
        training_summary_lines,
    };

    fn make_training_summary() -> TrainingSummary {
        TrainingSummary {
            iterations: 50,
            converged: false,
            converged_at: None,
            reason: "iteration_limit".to_string(),
            lower_bound: 100.0,
            upper_bound: 105.0,
            upper_bound_std: 2.5,
            gap_percent: 4.8,
            total_rows_active: 480,
            total_rows_generated: 1200,
            total_rows_loaded: 0,
            rows_in_lp_total: 1_440,
            rows_in_lp_solve_count: 120,
            rows_in_lp_max: 18,
            num_stages: 40,
            total_lp_solves: 36_000,
            total_time_ms: 5_000,
            total_first_try: 35_900,
            total_retried: 100,
            total_failed: 0,
            total_forward_solve_seconds: 12.0,
            total_backward_solve_seconds: 16.8,
            parallelism: 1,
            initial_gap_percent: Some(28.0),
            forward_phase_wall_seconds: Some(15.0),
            backward_phase_wall_seconds: Some(20.0),
            forward_wait_seconds: Some(3.0),
            backward_wait_seconds: Some(5.0),
            serial_lower_bound_seconds: Some(0.5),
            serial_cut_selection_seconds: Some(0.3),
            serial_cut_sync_seconds: Some(0.2),
            serial_allreduce_seconds: Some(0.1),
            serial_scheduling_seconds: Some(0.4),
        }
    }

    fn make_simulation_summary() -> SimulationSummary {
        SimulationSummary {
            n_scenarios: 100,
            completed: 100,
            total_time_ms: 5_000,
            mean_cost: None,
            std_cost: None,
            total_lp_solves: 4000,
            total_first_try: 3950,
            total_retried: 40,
            total_failed_solves: 10,
            total_solve_time_seconds: 4.2,
            parallelism: 2,
        }
    }

    #[test]
    fn policy_rows_lines_adds_rows_in_lp_only_for_lazy_runs() {
        let mut t = make_training_summary();

        // Lazy run (solve_count > 0): the pool line is kept AND a rows-in-LP line
        // is added (mean = 1440/120 = 12.0, max 18, over 120 solves).
        t.rows_in_lp_total = 1_440;
        t.rows_in_lp_solve_count = 120;
        t.rows_in_lp_max = 18;
        let lines = policy_rows_lines(&t);
        assert_eq!(lines.len(), 2, "lazy run shows pool line + rows-in-LP line");
        // Pool total annotated per-stage (480 / 40 stages = 12.0) — same basis as
        // the per-solve rows-in-LP figures below.
        assert!(
            lines[0].contains(&T.training_policy_rows(480, 1200, 0, Some(12.0))),
            "pool line must carry the counts and the per-stage average for lazy runs: {:?}",
            lines[0]
        );
        assert!(
            lines[1].contains(&T.training_rows_in_lp(12.0, 18, 120)),
            "rows-in-LP line: {:?}",
            lines[1]
        );

        t.rows_in_lp_total = 0;
        t.rows_in_lp_solve_count = 0;
        t.rows_in_lp_max = 0;
        let lines = policy_rows_lines(&t);
        assert_eq!(lines.len(), 1, "non-lazy run shows only the pool line");
        assert!(
            !lines
                .iter()
                .any(|l| l.contains(T::TRAINING_ROWS_IN_LP_LABEL)),
            "non-lazy run must not show the rows-in-LP line: {lines:?}"
        );
        assert!(
            !lines[0].contains(T::TRAINING_POLICY_PER_STAGE_UNIT),
            "non-lazy run must not annotate the pool line per-stage: {:?}",
            lines[0]
        );
    }

    #[test]
    fn policy_rows_lines_splits_generated_when_boundary_cuts_are_loaded() {
        let mut t = make_training_summary();
        t.total_rows_active = 10_009;
        t.total_rows_generated = 10_009;
        t.total_rows_loaded = 10_000;
        t.rows_in_lp_total = 0;
        t.rows_in_lp_solve_count = 0;
        t.rows_in_lp_max = 0;

        let lines = policy_rows_lines(&t);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains(&T.training_policy_rows(10_009, 10_009, 10_000, None)),
            "loaded > 0 must split the generated count: {:?}",
            lines[0]
        );
    }

    #[test]
    fn policy_rows_lines_omits_loaded_annotation_when_nothing_was_loaded() {
        let mut t = make_training_summary();
        t.total_rows_loaded = 0;

        let lines = policy_rows_lines(&t);
        assert!(
            !lines[0].contains(T::TRAINING_POLICY_LOADED_BOUNDARY_LABEL),
            "loaded == 0 must render exactly as today, with no annotation: {:?}",
            lines[0]
        );
    }

    #[test]
    fn test_format_duration_seconds() {
        assert_eq!(format_duration(12_300), "12.3s");
    }

    #[test]
    fn test_format_duration_minutes() {
        assert_eq!(format_duration(222_000), "3m 42s");
    }

    #[test]
    fn test_format_duration_hours() {
        assert_eq!(format_duration(4_980_000), "1h 23m");
    }

    #[test]
    fn test_format_duration_exactly_zero() {
        assert_eq!(format_duration(0), "0.0s");
    }

    #[test]
    fn test_format_duration_exactly_60s() {
        assert_eq!(format_duration(60_000), "1m 0s");
    }

    #[test]
    fn test_format_duration_exactly_1h() {
        assert_eq!(format_duration(3_600_000), "1h 0m");
    }

    #[test]
    fn training_summary_lines_never_mentions_simulation() {
        let s = training_summary_lines(&make_training_summary()).join("\n");

        assert!(
            s.contains(T::TRAINING_COMPLETE_PREFIX),
            "training summary must contain {:?}",
            T::TRAINING_COMPLETE_PREFIX
        );
        assert!(
            !s.contains(T::SIMULATION_COMPLETE_PREFIX),
            "training summary must never mention {:?}, got: {s}",
            T::SIMULATION_COMPLETE_PREFIX
        );
    }

    #[test]
    fn training_and_simulation_lines_each_contain_their_header() {
        let sim = SimulationSummary {
            n_scenarios: 200,
            completed: 200,
            total_time_ms: 10_000,
            total_lp_solves: 7920,
            total_first_try: 7850,
            total_retried: 60,
            total_solve_time_seconds: 8.5,
            parallelism: 4,
            ..make_simulation_summary()
        };
        let training_s = training_summary_lines(&make_training_summary()).join("\n");
        let simulation_s = simulation_summary_lines(&sim).join("\n");

        assert!(
            training_s.contains(T::TRAINING_COMPLETE_PREFIX),
            "training summary must contain {:?}",
            T::TRAINING_COMPLETE_PREFIX
        );
        assert!(
            simulation_s.contains(T::SIMULATION_COMPLETE_PREFIX),
            "simulation summary must contain {:?}",
            T::SIMULATION_COMPLETE_PREFIX
        );
    }

    #[test]
    fn training_summary_lines_contains_bounds() {
        let training = TrainingSummary {
            lower_bound: 100.5,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let needle = T.num_sci(100.5);
        assert!(
            s.contains(&needle),
            "summary must contain {needle:?} (scientific notation) for lower_bound = 100.5, got: {s}"
        );
    }

    #[test]
    fn training_summary_lines_converged_detail() {
        let training = TrainingSummary {
            converged: true,
            converged_at: Some(38),
            reason: "bound_stalling".to_string(),
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let needle = T.training_converged_at(38);
        assert!(
            s.contains(&needle),
            "summary must contain {needle:?}, got: {s}"
        );
    }

    #[test]
    fn training_summary_lines_non_converged_shows_reason() {
        let training = TrainingSummary {
            converged: false,
            converged_at: None,
            reason: "iteration_limit".to_string(),
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        assert!(
            s.contains("iteration_limit"),
            "summary must contain the termination reason when not converged, got: {s}"
        );
    }

    #[test]
    fn training_summary_lines_time_3m42s() {
        let training = TrainingSummary {
            total_time_ms: 222_000,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        assert!(
            s.contains("3m 42s"),
            "summary must contain '3m 42s' for total_time_ms = 222_000, got: {s}"
        );
    }

    #[test]
    fn training_summary_lines_scientific_notation() {
        let training = TrainingSummary {
            lower_bound: 45230.41,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let needle = T.num_sci(45230.41);
        assert!(
            s.contains(&needle),
            "summary must contain {needle:?} (scientific notation) for lower_bound = 45230.41, got: {s}"
        );
    }

    #[test]
    fn output_path_line_contains_output_dir() {
        let s = output_path_line(&PathBuf::from("/my/output/dir"), 0.0);

        assert!(
            s.contains("/my/output/dir"),
            "output path line must contain the output_dir path, got: {s}"
        );
    }

    #[test]
    fn training_summary_lines_includes_row_stats() {
        let training = TrainingSummary {
            total_rows_active: 480,
            total_rows_generated: 1200,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let needle = T.training_policy_rows(480, 1200, 0, Some(12.0));
        assert!(
            s.contains(&needle),
            "summary must contain policy row counts {needle:?}, got: {s}"
        );
    }

    // ── Time split (training) tests ───────────────────────────────────────

    #[test]
    fn format_time_split_training_forward_line_shows_solve_and_wait() {
        let s = training_summary_lines(&make_training_summary()).join("\n");

        let forward_line = s
            .lines()
            .find(|l| l.contains(T::TRAINING_TIME_SPLIT_FORWARD_PREFIX));
        assert!(forward_line.is_some(), "expected a Forward line in: {s}");
        let forward_line = forward_line.expect("checked above");
        assert!(
            forward_line.contains(T::TRAINING_PHASE_SOLVE_LABEL)
                && forward_line.contains(T::TRAINING_PHASE_WAIT_LABEL),
            "Forward line must show the solve/wait decomposition, got: {forward_line:?}"
        );
        assert!(
            s.lines()
                .any(|l| l.contains(T::TRAINING_TIME_SPLIT_SERIAL_PREFIX)),
            "summary must contain a Serial line, got: {s}"
        );
    }

    #[test]
    fn format_time_split_training_backward_degrades_without_backward_wait() {
        let training = TrainingSummary {
            backward_wait_seconds: None,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let backward_line = s
            .lines()
            .find(|l| l.contains(T::TRAINING_TIME_SPLIT_BACKWARD_PREFIX));
        assert!(backward_line.is_some(), "expected a Backward line in: {s}");
        let backward_line = backward_line.expect("checked above");
        assert!(
            !backward_line.contains(T::TRAINING_PHASE_SOLVE_LABEL)
                && !backward_line.contains(T::TRAINING_PHASE_WAIT_LABEL),
            "Backward line must omit the solve/wait decomposition when solve data is absent, got: {backward_line:?}"
        );

        let forward_line = s
            .lines()
            .find(|l| l.contains(T::TRAINING_TIME_SPLIT_FORWARD_PREFIX));
        assert!(forward_line.is_some(), "expected a Forward line in: {s}");
        let forward_line = forward_line.expect("checked above");
        assert!(
            forward_line.contains(T::TRAINING_PHASE_SOLVE_LABEL)
                && forward_line.contains(T::TRAINING_PHASE_WAIT_LABEL),
            "Forward line must still decompose into solve/wait when its own data is present, got: {forward_line:?}"
        );
    }

    #[test]
    fn format_phase_solve_wait_degrades_when_parallelism_zero() {
        let training = TrainingSummary {
            parallelism: 0,
            ..make_training_summary()
        };
        let s = training_summary_lines(&training).join("\n");

        let forward_line = s
            .lines()
            .find(|l| l.contains(T::TRAINING_TIME_SPLIT_FORWARD_PREFIX));
        assert!(forward_line.is_some(), "expected a Forward line in: {s}");
        let forward_line = forward_line.expect("checked above");
        assert!(
            !forward_line.contains(T::TRAINING_PHASE_SOLVE_LABEL),
            "zero parallelism must never be rendered as 'solve 0', got: {forward_line:?}"
        );
    }

    #[test]
    fn time_split_training_walls_sum_to_total_wall() {
        let training = TrainingSummary {
            total_time_ms: 40_000,
            forward_phase_wall_seconds: Some(25.0),
            backward_phase_wall_seconds: Some(12.0),
            ..make_training_summary()
        };
        let (forward_wall, backward_wall, serial_wall) =
            time_split_training_walls(&training).expect("phase walls are present");
        assert!(
            (forward_wall + backward_wall + serial_wall - 40.0).abs() < 1e-9,
            "the three phase walls must sum to total_time_ms/1000, got {forward_wall} + {backward_wall} + {serial_wall}"
        );

        let s = training_summary_lines(&training).join("\n");
        assert!(s.contains(&format_split_duration(forward_wall)), "got: {s}");
        assert!(
            s.contains(&format_split_duration(backward_wall)),
            "got: {s}"
        );
        assert!(s.contains(&format_split_duration(serial_wall)), "got: {s}");
    }

    #[test]
    fn format_time_split_training_omits_block_when_phase_wall_absent() {
        let training = TrainingSummary {
            forward_phase_wall_seconds: None,
            backward_phase_wall_seconds: None,
            ..make_training_summary()
        };
        assert!(time_split_training_walls(&training).is_none());

        let s = training_summary_lines(&training).join("\n");
        assert!(
            !s.contains(T::TRAINING_TIME_SPLIT_FORWARD_PREFIX),
            "the training Time split block must be omitted entirely when phase-wall data is unavailable, got: {s}"
        );
    }

    #[test]
    fn format_serial_breakdown_computes_other_residual() {
        let bound = 1.5;
        let selection = 0.4;
        let scheduling = 0.3;
        let training = TrainingSummary {
            total_time_ms: 20_000,
            forward_phase_wall_seconds: Some(10.0),
            backward_phase_wall_seconds: Some(4.0),
            serial_lower_bound_seconds: Some(bound),
            serial_cut_selection_seconds: Some(selection),
            serial_allreduce_seconds: Some(0.0),
            serial_cut_sync_seconds: Some(0.0),
            serial_scheduling_seconds: Some(scheduling),
            ..make_training_summary()
        };
        let (_, _, serial_wall) =
            time_split_training_walls(&training).expect("phase walls are present");
        let expected_other = (serial_wall - bound - selection).max(scheduling).max(0.0);

        let s = training_summary_lines(&training).join("\n");
        let serial_line = s
            .lines()
            .find(|l| l.contains(T::TRAINING_TIME_SPLIT_SERIAL_PREFIX));
        assert!(serial_line.is_some(), "expected a Serial line in: {s}");
        let serial_line = serial_line.expect("checked above");

        let breakdown = T.training_serial_breakdown(
            format_split_duration(bound),
            format_split_duration(selection),
            None::<String>,
            None::<String>,
            format_split_duration(expected_other),
        );
        assert!(serial_line.contains(&breakdown), "got: {serial_line}");
        assert!(
            !serial_line.contains(T::TRAINING_SERIAL_ALLREDUCE_LABEL)
                && !serial_line.contains(T::TRAINING_SERIAL_SYNC_LABEL),
            "zero MPI serial components must collapse into other, got: {serial_line}"
        );
    }

    // ── Progress-line / summary-builder phase-wall invariant ───────────────

    use std::sync::mpsc;

    use novomodelo_core::TrainingEvent;
    use novomodelo_io::IterationRecord;
    use novomodelo_sddp::sum_phase_timing_ms;

    use crate::progress::{RenderMode, run_progress_thread};

    fn make_synthetic_iteration_summary(
        iteration: u64,
        forward_ms: u64,
        backward_ms: u64,
    ) -> TrainingEvent {
        TrainingEvent::IterationSummary {
            iteration,
            lower_bound: 100.0,
            upper_bound: 110.0,
            gap: 0.09,
            wall_time_ms: forward_ms + backward_ms,
            iteration_time_ms: forward_ms + backward_ms,
            forward_ms,
            backward_ms,
            lp_solves: 12,
            solve_time_ms: 0.0,
            lower_bound_eval_ms: 0,
            fwd_setup_time_ms: 0,
            fwd_load_imbalance_ms: 0,
            fwd_scheduling_overhead_ms: 0,
            rows_in_lp_sum: 0,
            rows_in_lp_count: 0,
            rows_in_lp_max: 0,
            lazy_round_cap_hits: 0,
        }
    }

    fn zero_iteration_record_with_walls(
        iteration: u32,
        forward_wall_ms: u64,
        backward_wall_ms: u64,
    ) -> IterationRecord {
        IterationRecord {
            iteration,
            lower_bound: 0.0,
            upper_bound: 0.0,
            upper_bound_std: 0.0,
            gap_percent: None,
            cuts_added: 0,
            cuts_removed: 0,
            cuts_active: 0,
            time_forward_ms: 0,
            time_backward_ms: 0,
            time_total_ms: 0,
            time_forward_wall_ms: forward_wall_ms,
            time_backward_wall_ms: backward_wall_ms,
            time_cut_selection_ms: 0,
            time_mpi_allreduce_ms: 0,
            time_cut_sync_ms: 0,
            time_lower_bound_ms: 0,
            time_state_exchange_ms: 0,
            time_cut_batch_build_ms: 0,
            time_bwd_load_imbalance_ms: 0,
            time_bwd_scheduling_overhead_ms: 0,
            time_fwd_load_imbalance_ms: 0,
            time_fwd_scheduling_overhead_ms: 0,
            time_overhead_ms: 0,
            forward_passes: 0,
            lp_solves: 0,
            solve_time_ms: 0.0,
            mean_rows_in_lp: 0.0,
            lazy_round_cap_hits: 0,
        }
    }

    /// Feeds the same synthetic per-iteration `forward_ms`/`backward_ms` sequence
    /// through the real progress-line accumulator (`run_progress_thread`, the
    /// code the per-iteration `fwd: {forward_ms}ms / bwd: {backward_ms}ms` line
    /// renders from) and the real summary-builder accumulation path
    /// (`sum_phase_timing_ms`, what `commands/run/training.rs` calls to
    /// populate `TrainingSummary::forward_phase_wall_seconds`), then asserts
    /// both totals agree.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn forward_backward_phase_wall_seconds_match_summed_progress_line_walls() {
        let iter_1 = (1_u64, 1_250_u64, 3_400_u64);
        let iter_2 = (2_u64, 980_u64, 2_100_u64);
        let iter_3 = (3_u64, 1_430_u64, 3_050_u64);

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let handle = run_progress_thread(rx, RenderMode::Log, 3, 120);
        for &(iteration, forward_ms, backward_ms) in &[iter_1, iter_2, iter_3] {
            tx.send(make_synthetic_iteration_summary(
                iteration,
                forward_ms,
                backward_ms,
            ))
            .unwrap();
        }
        drop(tx);

        let (progress_forward_ms, progress_backward_ms) =
            handle.join().iter().fold((0_u64, 0_u64), |(f, b), event| {
                if let TrainingEvent::IterationSummary {
                    forward_ms,
                    backward_ms,
                    ..
                } = event
                {
                    (f + forward_ms, b + backward_ms)
                } else {
                    (f, b)
                }
            });

        let expected_forward_ms = iter_1.1 + iter_2.1 + iter_3.1;
        let expected_backward_ms = iter_1.2 + iter_2.2 + iter_3.2;
        assert_eq!(
            progress_forward_ms, expected_forward_ms,
            "the progress accumulator must not drop or alter forward_ms"
        );
        assert_eq!(
            progress_backward_ms, expected_backward_ms,
            "the progress accumulator must not drop or alter backward_ms"
        );

        let records = vec![
            zero_iteration_record_with_walls(1, iter_1.1, iter_1.2),
            zero_iteration_record_with_walls(2, iter_2.1, iter_2.2),
            zero_iteration_record_with_walls(3, iter_3.1, iter_3.2),
        ];
        let totals = sum_phase_timing_ms(&records);

        let training = TrainingSummary {
            forward_phase_wall_seconds: Some(totals.forward_wall_ms as f64 / 1000.0),
            backward_phase_wall_seconds: Some(totals.backward_wall_ms as f64 / 1000.0),
            ..make_training_summary()
        };

        assert_eq!(
            training.forward_phase_wall_seconds,
            Some(progress_forward_ms as f64 / 1000.0),
            "forward_phase_wall_seconds must equal the summed progress-line forward walls"
        );
        assert_eq!(
            training.backward_phase_wall_seconds,
            Some(progress_backward_ms as f64 / 1000.0),
            "backward_phase_wall_seconds must equal the summed progress-line backward walls"
        );
    }

    #[test]
    fn print_training_summary_does_not_panic() {
        let training = make_training_summary();
        print_training_summary(&Term::buffered_stderr(), &training);
    }

    #[test]
    fn print_simulation_summary_does_not_panic() {
        let sim = make_simulation_summary();
        print_simulation_summary(&Term::buffered_stderr(), &sim);
    }

    #[test]
    fn print_output_path_does_not_panic() {
        print_output_path(&Term::buffered_stderr(), &PathBuf::from("/tmp/out"), 1.2);
    }

    // ── HydroModelSummary tests ────────────────────────────────────────────

    use super::{HydroModelSummary, hydro_model_summary_lines, print_hydro_model_summary};
    use novomodelo_core::EntityId;
    use novomodelo_sddp::{
        DroppedFloor, DroppedFloorKind, DroppedFloorLevel, DroppedFloorReason, FphaHydroDetail,
        FrozenTurbiningHydro, ProductionModelSource,
    };

    fn make_hydro_model_summary_mixed() -> HydroModelSummary {
        HydroModelSummary {
            n_constant: 2,
            n_fpha: 2,
            total_planes: 10,
            fpha_details: vec![
                FphaHydroDetail {
                    hydro_id: EntityId(3),
                    name: "Hydro3".to_string(),
                    source: ProductionModelSource::PrecomputedHyperplanes,
                    n_planes: 5,
                },
                FphaHydroDetail {
                    hydro_id: EntityId(4),
                    name: "Hydro4".to_string(),
                    source: ProductionModelSource::PrecomputedHyperplanes,
                    n_planes: 5,
                },
            ],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 3,
            n_no_evaporation: 1,
            n_user_supplied_ref: 0,
            n_default_midpoint_ref: 3,
        }
    }

    fn make_hydro_model_summary_all_constant() -> HydroModelSummary {
        HydroModelSummary {
            n_constant: 4,
            n_fpha: 0,
            total_planes: 0,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 0,
            n_no_evaporation: 4,
            n_user_supplied_ref: 0,
            n_default_midpoint_ref: 0,
        }
    }

    fn make_hydro_model_summary_all_fpha() -> HydroModelSummary {
        HydroModelSummary {
            n_constant: 0,
            n_fpha: 165,
            total_planes: 825,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 162,
            n_no_evaporation: 3,
            n_user_supplied_ref: 0,
            n_default_midpoint_ref: 162,
        }
    }

    /// 2 FPHA hydros → output contains "2 FPHA" and "planes"
    /// and does NOT contain the relocated source qualifiers.
    #[test]
    fn format_hydro_model_summary_with_fpha_contains_key_terms() {
        let summary = make_hydro_model_summary_mixed();
        let s = hydro_model_summary_lines(&summary).join("\n");

        let production = T.hydro_production(2, 2, 10);
        assert!(
            s.contains(&production),
            "mixed summary must contain {production:?}, got: {s}"
        );
        assert!(
            !s.contains("loaded"),
            "production source qualifier 'loaded' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("precomputed"),
            "production source qualifier 'precomputed' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("computed from geometry"),
            "production source qualifier 'computed from geometry' must be relocated out of the display, got: {s}"
        );
    }

    /// 0 FPHA hydros → output contains "constant" and NOT "FPHA".
    #[test]
    fn format_hydro_model_summary_without_fpha_contains_constant_not_fpha() {
        let summary = make_hydro_model_summary_all_constant();
        let s = hydro_model_summary_lines(&summary).join("\n");

        let production = T.hydro_production(4, 0, 0);
        assert!(
            s.contains(&production),
            "all-constant summary must contain {production:?}, got: {s}"
        );
        assert!(
            !s.contains("FPHA"),
            "all-constant summary must NOT contain 'FPHA', got: {s}"
        );
    }

    /// Pure-FPHA (`n_constant = 0`) — output contains "2 FPHA" and "7 planes"
    /// and does NOT contain any relocated production-source qualifier.
    #[test]
    fn format_hydro_model_summary_pure_fpha_counts_only() {
        let summary = HydroModelSummary {
            n_constant: 0,
            n_fpha: 2,
            total_planes: 7,
            fpha_details: vec![
                FphaHydroDetail {
                    hydro_id: EntityId(1),
                    name: "Hydro1".to_string(),
                    source: ProductionModelSource::PrecomputedHyperplanes,
                    n_planes: 4,
                },
                FphaHydroDetail {
                    hydro_id: EntityId(2),
                    name: "Hydro2".to_string(),
                    source: ProductionModelSource::ComputedFromGeometry,
                    n_planes: 3,
                },
            ],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 0,
            n_no_evaporation: 2,
            n_user_supplied_ref: 0,
            n_default_midpoint_ref: 0,
        };
        let s = hydro_model_summary_lines(&summary).join("\n");

        let production = T.hydro_production(0, 2, 7);
        assert!(
            s.contains(&production),
            "pure-fpha summary must contain {production:?}, got: {s}"
        );
        assert!(
            !s.contains("loaded"),
            "production source qualifier 'loaded' must be absent, got: {s}"
        );
        assert!(
            !s.contains("precomputed"),
            "production source qualifier 'precomputed' must be absent, got: {s}"
        );
        assert!(
            !s.contains("computed from geometry"),
            "production source qualifier 'computed from geometry' must be absent, got: {s}"
        );
    }

    /// Header line is always present.
    #[test]
    fn format_hydro_model_summary_contains_header() {
        let summary = make_hydro_model_summary_mixed();
        let s = hydro_model_summary_lines(&summary).join("\n");

        assert!(
            s.contains(T::HYDRO_MODELS_HEADER),
            "summary must contain {:?} header, got: {s}",
            T::HYDRO_MODELS_HEADER
        );
    }

    /// Mixed summary: production line shows plane count and "loaded".
    #[test]
    fn format_hydro_model_summary_mixed_production_line() {
        let summary = make_hydro_model_summary_mixed();
        let s = hydro_model_summary_lines(&summary).join("\n");

        assert!(
            s.contains("10"),
            "mixed summary must contain plane count '10', got: {s}"
        );
        let production = T.hydro_production(2, 2, 10);
        assert!(
            s.contains(&production),
            "mixed summary must contain {production:?}, got: {s}"
        );
    }

    /// All-FPHA large system: production line shows counts only, no source filename.
    #[test]
    fn format_hydro_model_summary_all_fpha_counts_only() {
        let summary = make_hydro_model_summary_all_fpha();
        let s = hydro_model_summary_lines(&summary).join("\n");

        let production = T.hydro_production(0, 165, 825);
        assert!(
            s.contains(&production),
            "all-fpha summary must contain {production:?}, got: {s}"
        );
        assert!(
            s.contains("825"),
            "all-fpha summary must contain '825' (plane count), got: {s}"
        );
        assert!(
            !s.contains("fpha_hyperplanes.parquet"),
            "production source filename must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("loaded"),
            "production source qualifier 'loaded' must be relocated out of the display, got: {s}"
        );
    }

    /// `n_evaporation=1, n_no_evaporation=1, n_user_supplied_ref=1` →
    /// output contains the literal `"1 linearized"` (count-only, no noun) and
    /// none of the relocated reference-source qualifiers.
    #[test]
    fn format_hydro_model_summary_evaporation_count_only_singular() {
        let summary = HydroModelSummary {
            n_constant: 0,
            n_fpha: 0,
            total_planes: 0,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 1,
            n_no_evaporation: 1,
            n_user_supplied_ref: 1,
            n_default_midpoint_ref: 0,
        };
        let s = hydro_model_summary_lines(&summary).join("\n");

        let evaporation = T.hydro_evaporation(1, 1);
        assert!(
            s.contains(&evaporation),
            "evaporation line must contain the literal {evaporation:?}, got: {s}"
        );
        assert!(
            !s.contains("v_ref"),
            "evaporation reference qualifier 'v_ref' must be absent, got: {s}"
        );
        assert!(
            !s.contains("user"),
            "evaporation reference qualifier 'user' must be absent, got: {s}"
        );
        assert!(
            !s.contains("midpoint"),
            "evaporation reference qualifier 'midpoint' must be absent, got: {s}"
        );
    }

    #[test]
    fn format_hydro_model_summary_plural_evaporation() {
        let summary = make_hydro_model_summary_mixed();
        let s = hydro_model_summary_lines(&summary).join("\n");

        let evaporation = T.hydro_evaporation(3, 1);
        assert!(
            s.contains(&evaporation),
            "evaporation line must contain {evaporation:?} (count-only), got: {s}"
        );
    }

    /// `print_hydro_model_summary` does not panic with buffered stderr.
    #[test]
    fn print_hydro_model_summary_does_not_panic() {
        let summary = make_hydro_model_summary_mixed();
        print_hydro_model_summary(&Term::buffered_stderr(), &summary);
    }

    #[test]
    fn print_hydro_model_summary_all_constant_does_not_panic() {
        let summary = make_hydro_model_summary_all_constant();
        print_hydro_model_summary(&Term::buffered_stderr(), &summary);
    }

    #[test]
    fn print_hydro_model_summary_all_fpha_does_not_panic() {
        let summary = make_hydro_model_summary_all_fpha();
        print_hydro_model_summary(&Term::buffered_stderr(), &summary);
    }

    // ── format_evaporation_line count-only tests ─────────────────────────────

    /// All-midpoint refs — line shows counts only, no `v_ref` qualifier.
    #[test]
    fn test_evaporation_line_all_midpoint() {
        let summary = HydroModelSummary {
            n_constant: 2,
            n_fpha: 0,
            total_planes: 0,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 2,
            n_no_evaporation: 0,
            n_user_supplied_ref: 0,
            n_default_midpoint_ref: 2,
        };
        let s = hydro_model_summary_lines(&summary).join("\n");
        let evaporation = T.hydro_evaporation(2, 0);
        assert!(
            s.contains(&evaporation),
            "all-midpoint must contain {evaporation:?}, got: {s}"
        );
        assert!(
            !s.contains("v_ref"),
            "evaporation reference qualifier 'v_ref' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("midpoint"),
            "evaporation reference qualifier 'midpoint' must be relocated out of the display, got: {s}"
        );
    }

    /// All-user-supplied refs — line shows counts only, no `v_ref` qualifier.
    #[test]
    fn test_evaporation_line_all_user_supplied() {
        let summary = HydroModelSummary {
            n_constant: 3,
            n_fpha: 0,
            total_planes: 0,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 3,
            n_no_evaporation: 1,
            n_user_supplied_ref: 3,
            n_default_midpoint_ref: 0,
        };
        let s = hydro_model_summary_lines(&summary).join("\n");
        assert!(
            !s.contains("v_ref"),
            "evaporation reference qualifier 'v_ref' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("user"),
            "evaporation reference qualifier 'user' must be relocated out of the display, got: {s}"
        );
        let evaporation = T.hydro_evaporation(3, 1);
        assert!(
            s.contains(&evaporation),
            "all-user-supplied must contain {evaporation:?}, got: {s}"
        );
    }

    /// Mixed refs — line shows counts only, no `v_ref` qualifiers.
    #[test]
    fn test_evaporation_line_mixed() {
        let summary = HydroModelSummary {
            n_constant: 3,
            n_fpha: 0,
            total_planes: 0,
            fpha_details: vec![],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 3,
            n_no_evaporation: 1,
            n_user_supplied_ref: 2,
            n_default_midpoint_ref: 1,
        };
        let s = hydro_model_summary_lines(&summary).join("\n");
        assert!(
            !s.contains("v_ref"),
            "evaporation reference qualifier 'v_ref' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("user"),
            "evaporation reference qualifier 'user' must be relocated out of the display, got: {s}"
        );
        assert!(
            !s.contains("midpoint"),
            "evaporation reference qualifier 'midpoint' must be relocated out of the display, got: {s}"
        );
        let evaporation = T.hydro_evaporation(3, 1);
        assert!(
            s.contains(&evaporation),
            "mixed must contain {evaporation:?}, got: {s}"
        );
    }

    /// No evaporation — line does NOT contain "`v_ref`".
    #[test]
    fn test_evaporation_line_no_evaporation() {
        let summary = make_hydro_model_summary_all_constant();
        let s = hydro_model_summary_lines(&summary).join("\n");
        assert!(
            !s.contains("v_ref"),
            "zero-evaporation must NOT contain 'v_ref', got: {s}"
        );
        let evaporation = T.hydro_evaporation(0, 4);
        assert!(
            s.contains(&evaporation),
            "zero-evaporation must contain {evaporation:?}, got: {s}"
        );
    }

    fn frozen_row(
        name: &str,
        id: i32,
        no_capacity: &[i32],
        partial: &[i32],
        n_dropped: usize,
    ) -> FrozenTurbiningHydro {
        FrozenTurbiningHydro {
            hydro_id: EntityId(id),
            name: name.to_owned(),
            no_capacity_stage_ids: no_capacity.to_vec(),
            partial_capacity_stage_ids: partial.to_vec(),
            dropped_floors: vec![
                DroppedFloor {
                    stage_id: 0,
                    block_id: 0,
                    floor: DroppedFloorKind::MinTurbinedM3s,
                    level: DroppedFloorLevel::Plant,
                    hydro_unit_group_id: None,
                    bus_id: None,
                    value: 1.0,
                    reason: DroppedFloorReason::NoCapacity,
                };
                n_dropped
            ],
        }
    }

    #[test]
    fn hydro_model_summary_lines_leave_frozen_turbining_rows_to_the_json_report() {
        let mut summary = make_hydro_model_summary_mixed();
        summary.frozen_turbining = vec![
            frozen_row("Jacui", 77, &[3], &[], 0),
            frozen_row("B", 5, &[0, 1, 2, 5], &[7], 1),
        ];
        let lines = hydro_model_summary_lines(&summary);
        assert_eq!(lines.len(), 3, "got: {lines:?}");
        assert!(
            lines.iter().all(|l| !l.contains("Frozen")),
            "got: {lines:?}"
        );
    }

    // ── SetupTimings tests ─────────────────────────────────────────────────

    use super::{SetupTimings, print_setup_summary, setup_summary_lines};

    fn make_setup_timings() -> SetupTimings {
        SetupTimings {
            load_seconds: 1.2,
            stochastic_fit_seconds: 0.5,
            production_fit_seconds: 2.0,
            evaporation_fit_seconds: 0.0,
            broadcast_seconds: 0.1,
        }
    }

    /// The rendered body carries the header and every phase label.
    #[test]
    fn format_setup_summary_contains_phase_labels() {
        let timings = make_setup_timings();
        let s = setup_summary_lines(&timings).join("\n");

        assert!(
            s.contains(T::SETUP_HEADER),
            "output must contain {:?} header, got: {s}",
            T::SETUP_HEADER
        );
        assert!(
            s.contains(T::SETUP_LOAD_LABEL),
            "output must contain {:?} label, got: {s}",
            T::SETUP_LOAD_LABEL
        );
        assert!(
            s.contains(T::SETUP_STOCHASTIC_FIT_LABEL),
            "output must contain {:?} label, got: {s}",
            T::SETUP_STOCHASTIC_FIT_LABEL
        );
        assert!(
            s.contains(T::SETUP_PRODUCTION_FIT_LABEL),
            "output must contain {:?} label, got: {s}",
            T::SETUP_PRODUCTION_FIT_LABEL
        );
        assert!(
            s.contains(T::SETUP_EVAPORATION_FIT_LABEL),
            "output must contain {:?} label, got: {s}",
            T::SETUP_EVAPORATION_FIT_LABEL
        );
        assert!(
            s.contains(T::SETUP_BROADCAST_LABEL),
            "output must contain {:?} label, got: {s}",
            T::SETUP_BROADCAST_LABEL
        );
    }

    #[test]
    fn print_setup_summary_does_not_panic() {
        let timings = make_setup_timings();
        print_setup_summary(&Term::buffered_stderr(), &timings);
    }

    // ── ModelProvenanceReport tests ───────────────────────────────────────────

    use novomodelo_sddp::{HydroProductionProvenance, InflowProvenance, ProvenanceSource};

    use super::{ModelProvenanceReport, print_provenance_summary, provenance_summary_lines};

    fn make_provenance_report_full_estimation() -> ModelProvenanceReport {
        ModelProvenanceReport {
            inflow: InflowProvenance {
                estimation_path: "full_estimation".to_string(),
                seasonal_stats_source: ProvenanceSource::Estimated,
                ar_coefficients_source: ProvenanceSource::Estimated,
                correlation_source: ProvenanceSource::Estimated,
                opening_tree_source: ProvenanceSource::Estimated,
                n_hydros: 3,
                ar_method: Some("PACF".to_string()),
                ar_max_order: Some(6),
                white_noise_fallbacks: vec![],
                historical_library_seed_digest: None,
            },
            hydro_production: HydroProductionProvenance::default(),
            post_study: None,
        }
    }

    fn make_provenance_report_deterministic() -> ModelProvenanceReport {
        ModelProvenanceReport {
            inflow: InflowProvenance {
                estimation_path: "deterministic".to_string(),
                seasonal_stats_source: ProvenanceSource::NotApplicable,
                ar_coefficients_source: ProvenanceSource::NotApplicable,
                correlation_source: ProvenanceSource::NotApplicable,
                opening_tree_source: ProvenanceSource::NotApplicable,
                n_hydros: 0,
                ar_method: None,
                ar_max_order: None,
                white_noise_fallbacks: vec![],
                historical_library_seed_digest: None,
            },
            hydro_production: HydroProductionProvenance::default(),
            post_study: None,
        }
    }

    #[test]
    fn print_provenance_summary_does_not_panic() {
        let report = make_provenance_report_full_estimation();
        print_provenance_summary(&Term::buffered_stderr(), &report);
    }

    #[test]
    fn print_provenance_summary_deterministic_does_not_panic() {
        let report = make_provenance_report_deterministic();
        print_provenance_summary(&Term::buffered_stderr(), &report);
    }

    #[test]
    fn format_provenance_summary_contains_all_section_keys() {
        let report = make_provenance_report_full_estimation();
        let s = provenance_summary_lines(&report).join("\n");
        assert!(
            s.contains(T::PROVENANCE_HEADER),
            "output must contain header {:?}, got: {s}",
            T::PROVENANCE_HEADER
        );
        assert!(
            s.contains(T::PROVENANCE_ESTIMATION_PATH_LABEL),
            "output must contain {:?} line, got: {s}",
            T::PROVENANCE_ESTIMATION_PATH_LABEL
        );
        assert!(
            s.contains(T::PROVENANCE_SEASONAL_STATS_LABEL),
            "output must contain {:?} line, got: {s}",
            T::PROVENANCE_SEASONAL_STATS_LABEL
        );
        assert!(
            s.contains(T::PROVENANCE_AR_COEFFICIENTS_LABEL),
            "output must contain {:?} line, got: {s}",
            T::PROVENANCE_AR_COEFFICIENTS_LABEL
        );
        assert!(
            s.contains(T::PROVENANCE_CORRELATION_LABEL),
            "output must contain {:?} line, got: {s}",
            T::PROVENANCE_CORRELATION_LABEL
        );
        assert!(
            s.contains(T::PROVENANCE_OPENING_TREE_LABEL),
            "output must contain {:?} line, got: {s}",
            T::PROVENANCE_OPENING_TREE_LABEL
        );
    }

    #[test]
    fn format_provenance_summary_full_estimation_includes_ar_detail() {
        let report = make_provenance_report_full_estimation();
        let s = provenance_summary_lines(&report).join("\n");
        assert!(
            s.contains("full_estimation"),
            "output must contain 'full_estimation' estimation path, got: {s}"
        );
        assert!(
            s.contains(&T.provenance_ar_coefficients(
                ProvenanceSource::Estimated,
                Some("PACF"),
                Some(6)
            )),
            "output must include AR method and max order parenthetical, got: {s}"
        );
    }

    #[test]
    fn format_provenance_summary_deterministic_no_ar_detail() {
        let report = make_provenance_report_deterministic();
        let s = provenance_summary_lines(&report).join("\n");
        assert!(
            s.contains("deterministic"),
            "output must contain 'deterministic' estimation path, got: {s}"
        );
        assert!(
            s.contains("n/a"),
            "output must contain 'n/a' for NotApplicable sources, got: {s}"
        );
        assert!(
            !s.contains(T::PROVENANCE_AR_MAX_ORDER_LABEL),
            "output must NOT contain {:?} for deterministic case, got: {s}",
            T::PROVENANCE_AR_MAX_ORDER_LABEL
        );
    }

    #[test]
    fn format_provenance_summary_user_file_source() {
        let report = ModelProvenanceReport {
            inflow: InflowProvenance {
                estimation_path: "user_provided_no_history".to_string(),
                seasonal_stats_source: ProvenanceSource::UserFile,
                ar_coefficients_source: ProvenanceSource::UserFile,
                correlation_source: ProvenanceSource::Estimated,
                opening_tree_source: ProvenanceSource::Estimated,
                n_hydros: 2,
                ar_method: None,
                ar_max_order: None,
                white_noise_fallbacks: vec![],
                historical_library_seed_digest: None,
            },
            hydro_production: HydroProductionProvenance::default(),
            post_study: None,
        };
        let s = provenance_summary_lines(&report).join("\n");
        assert!(
            s.contains("user_file"),
            "output must contain 'user_file' for UserFile source, got: {s}"
        );
        assert!(
            !s.contains(T::PROVENANCE_AR_MAX_ORDER_LABEL),
            "output must NOT contain {:?} when ar_method is None, got: {s}",
            T::PROVENANCE_AR_MAX_ORDER_LABEL
        );
    }

    #[test]
    fn provenance_summary_names_the_correlation_and_opening_tree_sources() {
        for (source, name) in [
            (ProvenanceSource::Estimated, "estimated"),
            (ProvenanceSource::UserFile, "user_file"),
            (ProvenanceSource::NotApplicable, "n/a"),
        ] {
            let mut report = make_provenance_report_full_estimation();
            report.inflow.correlation_source = source.clone();
            report.inflow.opening_tree_source = source;
            let lines = provenance_summary_lines(&report);
            for expected in [
                T.provenance_correlation(name),
                T.provenance_opening_tree(name),
            ] {
                assert!(
                    lines.contains(&expected),
                    "expected the line {expected:?}, got: {lines:?}"
                );
            }
        }
    }

    fn make_provenance_report_with_hydro_production(
        hydro_production: HydroProductionProvenance,
    ) -> ModelProvenanceReport {
        ModelProvenanceReport {
            inflow: InflowProvenance {
                estimation_path: "full_estimation".to_string(),
                seasonal_stats_source: ProvenanceSource::Estimated,
                ar_coefficients_source: ProvenanceSource::Estimated,
                correlation_source: ProvenanceSource::Estimated,
                opening_tree_source: ProvenanceSource::Estimated,
                n_hydros: 3,
                ar_method: Some("PACF".to_string()),
                ar_max_order: Some(6),
                white_noise_fallbacks: vec![],
                historical_library_seed_digest: None,
            },
            hydro_production,
            post_study: None,
        }
    }

    /// The provenance display shows only the inflow lines; the hydro-production
    /// source counts are persisted in `model_provenance.json` but never rendered
    /// in the human summary, even when non-zero.
    #[test]
    fn format_provenance_summary_omits_hydro_production_section() {
        let report = make_provenance_report_with_hydro_production(HydroProductionProvenance {
            n_fpha_computed_from_geometry: 2,
            n_fpha_precomputed_hyperplanes: 1,
            n_evaporation_ref_user_supplied: 4,
            n_evaporation_ref_default_midpoint: 3,
        });
        let s = provenance_summary_lines(&report).join("\n");
        assert!(s.contains(T::PROVENANCE_HEADER), "got: {s}");
        assert!(s.contains(T::PROVENANCE_ESTIMATION_PATH_LABEL), "got: {s}");
        assert!(
            !s.contains("Hydro production"),
            "hydro-production sub-section must not be rendered, got: {s}"
        );
        assert!(!s.contains("FPHA planes:"), "got: {s}");
        assert!(!s.contains("Evaporation ref:"), "got: {s}");
    }

    #[test]
    fn print_provenance_summary_with_hydro_counts_does_not_panic() {
        let report = make_provenance_report_with_hydro_production(HydroProductionProvenance {
            n_fpha_computed_from_geometry: 5,
            n_fpha_precomputed_hyperplanes: 2,
            n_evaporation_ref_user_supplied: 4,
            n_evaporation_ref_default_midpoint: 1,
        });
        print_provenance_summary(&Term::buffered_stderr(), &report);
    }

    // ── BoundaryReconciliationReport / boundary summary tests ───────────────

    use std::path::Path;

    use chrono::NaiveDate;

    use super::{BoundaryReconciliationReport, boundary_summary_lines, print_boundary_summary};
    use novomodelo_io::config::RawSamplingScheme;
    use novomodelo_sddp::{
        AnticipatedCoverage, BoundaryReconciliation, FamilyTally, ParOrderDifference,
        ValidatedBoundaryCuts,
    };

    fn make_reconciled_boundary_report() -> BoundaryReconciliationReport {
        BoundaryReconciliationReport {
            reconciled: true,
            storage: FamilyTally {
                copy: 2184,
                ..FamilyTally::default()
            },
            inflow_lag: FamilyTally {
                fan_out: 7,
                ..FamilyTally::default()
            },
            transit_bucket: FamilyTally {
                filled_from_storage: 3,
                dropped_source: 2,
                ..FamilyTally::default()
            },
            anticipated: FamilyTally {
                default_zero: 5,
                ..FamilyTally::default()
            },
            anticipated_coverage: AnticipatedCoverage::default(),
            other_identity: FamilyTally::default(),
            dropped_source_slots: Vec::new(),
            straddling_slots: Vec::new(),
            filled_from_storage_slots: Vec::new(),
            par_order_differences: Vec::new(),
            destination_inflow_scheme: None,
            transit_bucket_mapping: Vec::new(),
        }
    }

    #[test]
    fn format_boundary_summary_reconciled_renders_house_style() {
        let report = make_reconciled_boundary_report();
        let boundary_date = NaiveDate::from_ymd_opt(2031, 12, 1).unwrap();
        let lines = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        );
        let s = lines.join("\n");

        assert!(
            s.contains(T::BOUNDARY_HEADER),
            "output must contain the {:?} header, got: {s}",
            T::BOUNDARY_HEADER
        );
        assert!(
            s.contains(&T.boundary_cuts_loaded(10_000, 405, boundary_date)),
            "output must contain the aligned 'Cuts loaded:' row, got: {s}"
        );
        assert!(
            s.contains(&T.boundary_source(Path::new("/case/boundary").display())),
            "output must contain the aligned 'Source:' row, got: {s}"
        );
        assert_eq!(
            lines[3],
            T.boundary_reconciliation(T.boundary_tally(2184, 7, 3, 5)),
            "the reconciliation row carries the mapped tally only, got: {s}"
        );
    }

    #[test]
    fn format_boundary_summary_puts_the_dropped_row_after_the_reconciliation_row() {
        let report = make_reconciled_boundary_report();
        let boundary_date = NaiveDate::from_ymd_opt(2031, 12, 1).unwrap();

        let lines = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        );

        assert_eq!(lines.len(), 5, "{lines:?}");
        assert!(
            lines[3].starts_with(T::BOUNDARY_RECONCILIATION_LABEL),
            "{lines:?}"
        );
        assert!(lines[4].starts_with(T::BOUNDARY_DROPPED_LABEL), "{lines:?}");
        assert!(
            lines[4].contains(&T.boundary_dropped_detail(&report.dropped_source_detail().unwrap())),
            "{lines:?}"
        );

        let without_drop = BoundaryReconciliationReport {
            transit_bucket: FamilyTally {
                filled_from_storage: 3,
                ..FamilyTally::default()
            },
            ..report
        };
        let lines = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &without_drop,
            &[],
        );
        assert!(
            lines
                .iter()
                .all(|line| !line.starts_with(T::BOUNDARY_DROPPED_LABEL)),
            "{lines:?}"
        );
    }

    #[test]
    fn format_boundary_summary_hides_par_order_differences_under_the_external_scheme() {
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![ParOrderDifference {
                hydro_id: 1,
                season: 0,
                source_order: 4,
                destination_order: 2,
            }],
            destination_inflow_scheme: Some(RawSamplingScheme::External),
            ..make_reconciled_boundary_report()
        };
        let boundary_date = NaiveDate::from_ymd_opt(2031, 12, 1).unwrap();

        let lines = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        );

        assert_eq!(lines.len(), 5, "{lines:?}");
        assert!(
            lines.iter().all(|line| !line.contains("PAR order")),
            "{lines:?}"
        );
    }

    #[test]
    fn format_boundary_summary_appends_par_order_differences_after_the_reconciliation_row() {
        let report = BoundaryReconciliationReport {
            par_order_differences: vec![
                ParOrderDifference {
                    hydro_id: 1,
                    season: 0,
                    source_order: 4,
                    destination_order: 2,
                },
                ParOrderDifference {
                    hydro_id: 3,
                    season: 1,
                    source_order: 3,
                    destination_order: 1,
                },
            ],
            destination_inflow_scheme: Some(RawSamplingScheme::OutOfSample),
            ..make_reconciled_boundary_report()
        };
        let boundary_date = NaiveDate::from_ymd_opt(2031, 12, 1).unwrap();

        let lines = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        );

        assert_eq!(lines.len(), 4 + 1 + 1 + 2);
        assert!(
            lines[3].starts_with(T::BOUNDARY_RECONCILIATION_LABEL),
            "{lines:?}"
        );
        assert!(lines[4].starts_with(T::BOUNDARY_DROPPED_LABEL), "{lines:?}");
        let expected: Vec<String> = T
            .par_order_detail(&report.par_order_detail(&[]).unwrap())
            .into_iter()
            .map(|line| format!("  {line}"))
            .collect();
        assert_eq!(lines[5..], expected[..], "{lines:?}");
    }

    #[test]
    fn format_boundary_summary_dimension_only_renders_notice() {
        let report = BoundaryReconciliationReport::default();
        let boundary_date = NaiveDate::from_ymd_opt(2030, 2, 1).unwrap();
        let s = boundary_summary_lines(
            500,
            500,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        )
        .join("\n");

        assert!(
            s.contains(&T.boundary_reconciliation(T::BOUNDARY_DIMENSION_ONLY)),
            "output must render the dimension-only notice, got: {s}"
        );
    }

    #[test]
    fn print_boundary_summary_does_not_panic() {
        let report = make_reconciled_boundary_report();
        let boundary_date = NaiveDate::from_ymd_opt(2031, 12, 1).unwrap();
        print_boundary_summary(
            &Term::buffered_stderr(),
            &BoundaryReconciliation {
                cuts: ValidatedBoundaryCuts::from_broadcast_records(Vec::new()),
                checkpoint_path: Path::new("/case/boundary").to_path_buf(),
                boundary_date,
            },
            &[],
        );

        let s = boundary_summary_lines(
            10_000,
            405,
            boundary_date,
            Path::new("/case/boundary"),
            &report,
            &[],
        )
        .join("\n");
        assert!(
            s.contains("2031-12-01"),
            "the rendered line must contain the ISO date: {s}"
        );
    }

    // ── format_id_ranges tests ────────────────────────────────────────────────

    use super::format_id_ranges;

    #[test]
    fn test_format_id_ranges_empty() {
        assert_eq!(format_id_ranges::<usize>(&[]), "");
    }

    #[test]
    fn test_format_id_ranges_single() {
        assert_eq!(format_id_ranges(&[5]), "5");
    }

    #[test]
    fn test_format_id_ranges_contiguous() {
        assert_eq!(format_id_ranges(&[0, 1, 2, 3]), "0\u{2013}3");
    }

    #[test]
    fn test_format_id_ranges_non_contiguous() {
        assert_eq!(format_id_ranges(&[0, 2, 5]), "0, 2, 5");
    }

    #[test]
    fn test_format_id_ranges_mixed() {
        assert_eq!(
            format_id_ranges(&[0, 1, 2, 7, 9, 10, 11]),
            "0\u{2013}2, 7, 9\u{2013}11"
        );
    }

    #[test]
    fn test_format_id_ranges_of_stage_ids() {
        assert_eq!(format_id_ranges(&[0i32, 1, 2, 5]), "0\u{2013}2, 5");
    }

    use crate::golden::{assert_golden, render_cases};

    #[test]
    fn golden_summary_hydro_model() {
        let no_hydros = HydroModelSummary {
            n_constant: 0,
            n_no_evaporation: 0,
            ..make_hydro_model_summary_all_constant()
        };
        let singular = HydroModelSummary {
            n_constant: 1,
            n_fpha: 1,
            total_planes: 1,
            n_evaporation: 1,
            n_no_evaporation: 1,
            ..make_hydro_model_summary_all_constant()
        };
        let cases = [
            ("no-hydros", hydro_model_summary_lines(&no_hydros)),
            (
                "all-constant",
                hydro_model_summary_lines(&make_hydro_model_summary_all_constant()),
            ),
            (
                "all-fpha",
                hydro_model_summary_lines(&make_hydro_model_summary_all_fpha()),
            ),
            (
                "mixed",
                hydro_model_summary_lines(&make_hydro_model_summary_mixed()),
            ),
            ("singular", hydro_model_summary_lines(&singular)),
        ];
        assert_golden("unit/summary-hydro-model.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_setup() {
        let all_duration_shapes = SetupTimings {
            load_seconds: 0.85,
            stochastic_fit_seconds: 1.2,
            production_fit_seconds: 63.0,
            evaporation_fit_seconds: 3_720.0,
            broadcast_seconds: 0.0,
        };
        let cases = [
            ("typical", setup_summary_lines(&make_setup_timings())),
            (
                "all-duration-shapes",
                setup_summary_lines(&all_duration_shapes),
            ),
        ];
        assert_golden("unit/summary-setup.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_provenance() {
        let mut user_file = make_provenance_report_full_estimation();
        user_file.inflow.estimation_path = "user_provided_no_history".to_string();
        user_file.inflow.seasonal_stats_source = ProvenanceSource::UserFile;
        user_file.inflow.ar_coefficients_source = ProvenanceSource::UserFile;
        user_file.inflow.ar_method = None;
        user_file.inflow.ar_max_order = None;
        let mut order_unknown = make_provenance_report_full_estimation();
        order_unknown.inflow.ar_max_order = None;
        let cases = [
            (
                "full-estimation",
                provenance_summary_lines(&make_provenance_report_full_estimation()),
            ),
            (
                "deterministic",
                provenance_summary_lines(&make_provenance_report_deterministic()),
            ),
            ("user-file", provenance_summary_lines(&user_file)),
            ("ar-order-unknown", provenance_summary_lines(&order_unknown)),
        ];
        assert_golden("unit/summary-provenance.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_boundary() {
        let path = Path::new("/case/boundary");
        let par_order_differences = BoundaryReconciliationReport {
            par_order_differences: vec![
                ParOrderDifference {
                    hydro_id: 1,
                    season: 0,
                    source_order: 4,
                    destination_order: 2,
                },
                ParOrderDifference {
                    hydro_id: 3,
                    season: 1,
                    source_order: 3,
                    destination_order: 1,
                },
            ],
            destination_inflow_scheme: Some(RawSamplingScheme::OutOfSample),
            ..make_reconciled_boundary_report()
        };
        let cases = [
            (
                "reconciled",
                boundary_summary_lines(
                    10_000,
                    405,
                    NaiveDate::from_ymd_opt(2031, 12, 1).unwrap(),
                    path,
                    &make_reconciled_boundary_report(),
                    &[],
                ),
            ),
            (
                "par-order-differences",
                boundary_summary_lines(
                    10_000,
                    405,
                    NaiveDate::from_ymd_opt(2031, 12, 1).unwrap(),
                    path,
                    &par_order_differences,
                    &[],
                ),
            ),
            (
                "dimension-only",
                boundary_summary_lines(
                    500,
                    500,
                    NaiveDate::from_ymd_opt(2030, 2, 1).unwrap(),
                    path,
                    &BoundaryReconciliationReport::default(),
                    &[],
                ),
            ),
        ];
        assert_golden("unit/summary-boundary.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_policy_rows() {
        let non_lazy = TrainingSummary {
            rows_in_lp_total: 0,
            rows_in_lp_solve_count: 0,
            rows_in_lp_max: 0,
            ..make_training_summary()
        };
        let boundary_loaded = TrainingSummary {
            total_rows_active: 10_009,
            total_rows_generated: 10_009,
            total_rows_loaded: 10_000,
            rows_in_lp_total: 0,
            rows_in_lp_solve_count: 0,
            rows_in_lp_max: 0,
            ..make_training_summary()
        };
        let lazy_and_boundary_loaded = TrainingSummary {
            total_rows_active: 10_009,
            total_rows_generated: 10_009,
            total_rows_loaded: 10_000,
            ..make_training_summary()
        };
        let single_solve = TrainingSummary {
            rows_in_lp_total: 7,
            rows_in_lp_solve_count: 1,
            rows_in_lp_max: 7,
            ..make_training_summary()
        };
        let zero_stages = TrainingSummary {
            num_stages: 0,
            ..make_training_summary()
        };
        let cases = [
            ("lazy", policy_rows_lines(&make_training_summary())),
            ("non-lazy", policy_rows_lines(&non_lazy)),
            ("boundary-loaded", policy_rows_lines(&boundary_loaded)),
            (
                "lazy-and-boundary-loaded",
                policy_rows_lines(&lazy_and_boundary_loaded),
            ),
            ("lazy-single-solve", policy_rows_lines(&single_solve)),
            ("lazy-zero-stages", policy_rows_lines(&zero_stages)),
        ];
        assert_golden("unit/summary-policy-rows.txt", &render_cases(&cases));
    }

    fn make_time_split_training_summary(
        total_time_ms: u64,
        forward_wall: f64,
        backward_wall: f64,
    ) -> TrainingSummary {
        TrainingSummary {
            total_time_ms,
            forward_phase_wall_seconds: Some(forward_wall),
            backward_phase_wall_seconds: Some(backward_wall),
            serial_lower_bound_seconds: Some(0.5),
            serial_cut_selection_seconds: Some(0.5),
            serial_cut_sync_seconds: Some(0.0),
            serial_allreduce_seconds: Some(0.0),
            serial_scheduling_seconds: Some(0.0),
            ..make_training_summary()
        }
    }

    #[test]
    fn golden_summary_training() {
        let typical = || TrainingSummary {
            total_time_ms: 222_000,
            ..make_training_summary()
        };
        let converged = TrainingSummary {
            iterations: 38,
            converged: true,
            converged_at: Some(38),
            reason: "bound_stalling".to_string(),
            ..typical()
        };
        let converged_without_iteration = TrainingSummary {
            converged: true,
            converged_at: None,
            reason: "bound_stalling".to_string(),
            ..typical()
        };
        let bound_stalling = TrainingSummary {
            reason: "bound_stalling".to_string(),
            ..typical()
        };
        let no_initial_gap = TrainingSummary {
            initial_gap_percent: None,
            ..typical()
        };
        let zero_iterations = TrainingSummary {
            iterations: 0,
            initial_gap_percent: None,
            total_time_ms: 0,
            forward_phase_wall_seconds: None,
            backward_phase_wall_seconds: None,
            ..typical()
        };
        let no_phase_walls = TrainingSummary {
            forward_phase_wall_seconds: None,
            backward_phase_wall_seconds: None,
            ..typical()
        };
        let multiple_workers = TrainingSummary {
            parallelism: 2,
            ..typical()
        };
        let parallelism_zero = TrainingSummary {
            parallelism: 0,
            ..typical()
        };
        let time_split_serial_only = TrainingSummary {
            total_forward_solve_seconds: 0.5,
            forward_wait_seconds: Some(0.05),
            backward_wait_seconds: None,
            serial_lower_bound_seconds: Some(0.1),
            serial_cut_selection_seconds: Some(0.05),
            ..make_time_split_training_summary(2_500, 0.85, 1.2)
        };
        let time_split_minutes = TrainingSummary {
            parallelism: 2,
            total_forward_solve_seconds: 100.0,
            total_backward_solve_seconds: 290.0,
            forward_wait_seconds: Some(12.0),
            backward_wait_seconds: Some(0.0),
            ..make_time_split_training_summary(222_000, 63.0, 150.0)
        };
        let time_split_hours = TrainingSummary {
            parallelism: 4,
            total_forward_solve_seconds: 12_000.0,
            total_backward_solve_seconds: 4_000.0,
            forward_wait_seconds: Some(2.0),
            backward_wait_seconds: Some(60.0),
            serial_cut_selection_seconds: Some(0.3),
            ..make_time_split_training_summary(4_980_000, 3_720.0, 1_259.0)
        };
        let time_split_mpi = TrainingSummary {
            parallelism: 4,
            total_forward_solve_seconds: 80.0,
            total_backward_solve_seconds: 40.0,
            forward_wait_seconds: Some(2.4),
            backward_wait_seconds: Some(1.2),
            serial_allreduce_seconds: Some(0.1),
            serial_cut_sync_seconds: Some(0.2),
            serial_scheduling_seconds: Some(0.4),
            ..make_time_split_training_summary(40_000, 24.0, 12.0)
        };
        let cases = [
            ("converged", training_summary_lines(&converged)),
            (
                "converged-without-iteration",
                training_summary_lines(&converged_without_iteration),
            ),
            (
                "not-converged-iteration-limit",
                training_summary_lines(&typical()),
            ),
            (
                "not-converged-bound-stalling",
                training_summary_lines(&bound_stalling),
            ),
            ("no-initial-gap", training_summary_lines(&no_initial_gap)),
            ("zero-iterations", training_summary_lines(&zero_iterations)),
            ("no-phase-walls", training_summary_lines(&no_phase_walls)),
            (
                "multiple-workers",
                training_summary_lines(&multiple_workers),
            ),
            (
                "parallelism-zero",
                training_summary_lines(&parallelism_zero),
            ),
            (
                "time-split-serial-only",
                training_summary_lines(&time_split_serial_only),
            ),
            (
                "time-split-minutes",
                training_summary_lines(&time_split_minutes),
            ),
            (
                "time-split-hours",
                training_summary_lines(&time_split_hours),
            ),
            ("time-split-mpi", training_summary_lines(&time_split_mpi)),
        ];
        assert_golden("unit/summary-training.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_simulation() {
        let sub_second = SimulationSummary {
            n_scenarios: 2,
            completed: 2,
            total_time_ms: 800,
            mean_cost: Some(1.5e6),
            std_cost: Some(2.5e5),
            total_solve_time_seconds: 1.2,
            ..make_simulation_summary()
        };
        let minute_scale = SimulationSummary {
            total_time_ms: 222_000,
            total_solve_time_seconds: 300.0,
            ..make_simulation_summary()
        };
        let single_scenario = SimulationSummary {
            n_scenarios: 1,
            completed: 1,
            total_time_ms: 12_300,
            mean_cost: Some(1.5e6),
            std_cost: Some(0.0),
            ..make_simulation_summary()
        };
        let four_workers = SimulationSummary {
            n_scenarios: 200,
            completed: 200,
            total_time_ms: 10_000,
            mean_cost: Some(2.0e6),
            std_cost: Some(1.0e5),
            total_lp_solves: 7920,
            total_first_try: 7850,
            total_retried: 60,
            total_solve_time_seconds: 8.5,
            parallelism: 4,
            ..make_simulation_summary()
        };
        let none_completed = SimulationSummary {
            n_scenarios: 2,
            completed: 0,
            total_time_ms: 1_500,
            total_solve_time_seconds: 0.0,
            parallelism: 0,
            ..make_simulation_summary()
        };
        let cases = [
            ("sub-second", simulation_summary_lines(&sub_second)),
            ("minute-scale", simulation_summary_lines(&minute_scale)),
            (
                "single-scenario",
                simulation_summary_lines(&single_scenario),
            ),
            ("four-workers", simulation_summary_lines(&four_workers)),
            ("none-completed", simulation_summary_lines(&none_completed)),
        ];
        assert_golden("unit/summary-simulation.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_summary_output_path() {
        let cases = [
            (
                "absolute-path",
                vec![output_path_line(Path::new("/tmp/out"), 1.2)],
            ),
            (
                "relative-path-instant",
                vec![output_path_line(Path::new("results"), 0.0)],
            ),
            (
                "slow-write",
                vec![output_path_line(Path::new("/case/output"), 125.46)],
            ),
        ];
        assert_golden("unit/summary-output-path.txt", &render_cases(&cases));
    }

    use novomodelo_comm::{BackendKind, ExecutionTopology, HostInfo, MpiRuntimeInfo, SlurmJobInfo};

    use super::execution_topology_lines;

    fn make_topology(
        backend: BackendKind,
        hosts: &[(&str, &[usize])],
        mpi: Option<MpiRuntimeInfo>,
        slurm: Option<SlurmJobInfo>,
    ) -> ExecutionTopology {
        ExecutionTopology {
            backend,
            world_size: hosts.iter().map(|(_, ranks)| ranks.len()).sum(),
            hosts: hosts
                .iter()
                .map(|&(hostname, ranks)| HostInfo {
                    hostname: hostname.to_string(),
                    ranks: ranks.to_vec(),
                })
                .collect(),
            mpi,
            slurm,
        }
    }

    fn make_mpi_runtime(library: &str, standard: &str) -> MpiRuntimeInfo {
        MpiRuntimeInfo {
            library_version: library.to_string(),
            standard_version: standard.to_string(),
            thread_level: "Funneled".to_string(),
        }
    }

    #[test]
    fn golden_execution_topology() {
        let version = Some("1.17.9");
        let local = make_topology(BackendKind::Local, &[("node-a", &[0])], None, None);
        let mpi_single = make_topology(
            BackendKind::Mpi,
            &[("node-a", &[0])],
            Some(make_mpi_runtime("Open MPI v4.1.6", "MPI 4.0")),
            Some(SlurmJobInfo {
                job_id: "4242".to_string(),
                node_list: None,
                cpus_per_task: None,
            }),
        );
        let mpi_slurm = make_topology(
            BackendKind::Mpi,
            &[("node-a", &[0, 1, 2]), ("node-b", &[3])],
            Some(make_mpi_runtime("MPICH 4.2.1", "MPI 4.1")),
            Some(SlurmJobInfo {
                job_id: "123456".to_string(),
                node_list: Some("node-[a-b]".to_string()),
                cpus_per_task: Some(8),
            }),
        );
        let mpi_bare = make_topology(BackendKind::Mpi, &[("node-a", &[0, 1])], None, None);
        let auto = make_topology(BackendKind::Auto, &[("node-a", &[0])], None, None);
        let cases = [
            (
                "local-1-thread",
                execution_topology_lines(&local, 1, "CLP", version),
            ),
            (
                "local-4-threads",
                execution_topology_lines(&local, 4, "CLP", None),
            ),
            (
                "mpi-1-rank-1-host",
                execution_topology_lines(&mpi_single, 1, "CLP", version),
            ),
            (
                "mpi-4-ranks-2-hosts-slurm",
                execution_topology_lines(&mpi_slurm, 8, "CLP", version),
            ),
            (
                "mpi-without-metadata",
                execution_topology_lines(&mpi_bare, 2, "CLP", version),
            ),
            (
                "auto-backend",
                execution_topology_lines(&auto, 2, "CLP", None),
            ),
        ];
        assert_golden("unit/execution-topology.txt", &render_cases(&cases));
    }

    fn base_fmt_sci(v: f64) -> String {
        let raw = format!("{v:.5e}");
        if let Some(pos) = raw.find('e') {
            let mantissa = &raw[..pos];
            let exp_str = &raw[pos + 1..];
            if let Ok(exp) = exp_str.parse::<i32>() {
                return format!("{mantissa}e{exp}");
            }
        }
        raw
    }

    const SAMPLE_FLOATS: [f64; 12] = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        1e-5,
        1e10,
        2.06161e7,
        5e-324,
        f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];

    #[test]
    fn num_sci_matches_the_base_summary_formatter() {
        for v in SAMPLE_FLOATS {
            assert_eq!(
                crate::i18n::en::En.num_sci(v),
                base_fmt_sci(v),
                "value {v:e}"
            );
        }
    }

    #[test]
    fn num_fixed_matches_format_precision() {
        for v in SAMPLE_FLOATS {
            for d in 0..=6 {
                assert_eq!(
                    crate::i18n::en::En.num_fixed(v, d),
                    format!("{v:.d$}"),
                    "value {v:e}, decimals {d}"
                );
            }
        }
    }

    #[test]
    fn en_execution_slurm_line_lists_only_the_present_parts() {
        use crate::i18n::en::En;

        let cases = [
            (None, None, "job 7"),
            (Some("n[1-2]"), None, "job 7, nodes n[1-2]"),
            (None, Some(4), "job 7, 4 CPUs/task"),
            (Some("n[1-2]"), Some(4), "job 7, nodes n[1-2], 4 CPUs/task"),
        ];
        for (node_list, cpus_per_task, expected) in cases {
            let line = En.execution_slurm("7", node_list, cpus_per_task);
            assert_eq!(line.strip_prefix(En::EXECUTION_SLURM_LABEL), Some(expected));
        }
    }

    #[test]
    fn en_training_serial_breakdown_lists_only_the_present_mpi_parts() {
        use crate::i18n::en::En;

        let cases = [
            (
                None,
                None,
                "   bound 1ms \u{b7} selection 2ms \u{b7} other 5ms",
            ),
            (
                Some("3ms"),
                None,
                "   bound 1ms \u{b7} selection 2ms \u{b7} allreduce 3ms \u{b7} other 5ms",
            ),
            (
                None,
                Some("4ms"),
                "   bound 1ms \u{b7} selection 2ms \u{b7} sync 4ms \u{b7} other 5ms",
            ),
            (
                Some("3ms"),
                Some("4ms"),
                "   bound 1ms \u{b7} selection 2ms \u{b7} allreduce 3ms \u{b7} sync 4ms \u{b7} other 5ms",
            ),
        ];
        for (allreduce, sync, expected) in cases {
            assert_eq!(
                En.training_serial_breakdown("1ms", "2ms", allreduce, sync, "5ms"),
                expected
            );
        }
    }

    #[test]
    fn format_duration_matches_base_for_every_millisecond_below_a_minute() {
        fn base_format_duration(ms: u64) -> String {
            let total_secs = ms / 1000;
            if total_secs < 60 {
                let frac = (ms % 1000) / 100;
                format!("{total_secs}.{frac}s")
            } else if total_secs < 3600 {
                let mins = total_secs / 60;
                let secs = total_secs % 60;
                format!("{mins}m {secs}s")
            } else {
                let hours = total_secs / 3600;
                let mins = (total_secs % 3600) / 60;
                format!("{hours}h {mins}m")
            }
        }

        for ms in (0..60_000).chain((60_000..=7_200_000).step_by(997)) {
            assert_eq!(format_duration(ms), base_format_duration(ms), "ms {ms}");
        }
    }
}
