//! `novomodelo run <CASE_DIR>` subcommand: load, train the SDDP policy, optionally
//! simulate, and write outputs.

use novomodelo_core::System;
use novomodelo_io::Config;
use novomodelo_io::DistributionInfo;
use novomodelo_io::HostLayout;
use novomodelo_io::OutputContext;
use novomodelo_io::PolicyMode;
use novomodelo_io::SetupTimings;
use novomodelo_io::StatisticsContext;
use novomodelo_io::StatisticsOutcome;
use novomodelo_io::now_iso8601;
use novomodelo_sddp::SddpError;
use novomodelo_sddp::SolverStatsDelta;
use novomodelo_sddp::StudySetup;
use novomodelo_sddp::build_deviation_summary;
use novomodelo_sddp::config::ShutdownSource;
use novomodelo_sddp::setup::PostTrainingSimulation;
use novomodelo_sddp::setup::RunPhasePlan;
use novomodelo_sddp::setup::signal_stop_requested;
use novomodelo_solver::active_solver_metadata_id;

use crate::commands::shared_output::refuse_unshared_output_dir;
use crate::progress::RenderMode;
mod outputs;
mod policy;
mod setup;
mod simulation;
mod training;

use std::num::NonZeroUsize;
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;

use clap::{Args, ValueEnum};
use console::Term;

use novomodelo_comm::{BackendKind, Communicator, ExecutionTopology};

use crate::commands::graceful_stop::{
    self, SignalWindow, agree_post_write, failure_code, into_agreed_result, into_agreed_result_with,
};
use crate::commands::parse_threads;
use crate::commands::statistics_step::{
    StatisticsPhases, StatisticsRequest, StepContext, run_statistics_step,
};
use crate::error::{CliError, ExitCode};
use crate::i18n::{Active as T, CommandText, ErrorText, HelpText};

/// Communication backend selected by `--comm-backend`.
#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum CommBackendArg {
    #[value(help = <T as HelpText>::COMM_BACKEND_AUTO_HELP)]
    #[default]
    Auto,
    #[value(help = <T as HelpText>::COMM_BACKEND_LOCAL_HELP)]
    Local,
    #[value(help = <T as HelpText>::COMM_BACKEND_MPI_HELP)]
    Mpi,
}

impl From<CommBackendArg> for BackendKind {
    fn from(arg: CommBackendArg) -> Self {
        match arg {
            CommBackendArg::Auto => BackendKind::Auto,
            CommBackendArg::Local => BackendKind::Local,
            CommBackendArg::Mpi => BackendKind::Mpi,
        }
    }
}

use outputs::{WriteTrainingArgs, write_training_outputs};
use policy::{apply_training_policy, load_policy_for_simulation};
pub(crate) use setup::resolve_thread_count;
use setup::{LoadBroadcastResult, broadcast_and_build_setup, run_pre_training, setup_communicator};
use simulation::{run_simulation_phase, skip_simulation_phase};
use training::run_training_phase;

/// Arguments for the `novomodelo run` subcommand.
#[derive(Debug, Args)]
#[command(
    disable_help_flag = true,
    next_help_heading = <T as HelpText>::OPTIONS_HEADING,
    help_template = crate::help::template()
)]
pub struct RunArgs {
    #[arg(
        help = <T as HelpText>::RUN_CASE_DIR_HELP,
        help_heading = <T as HelpText>::ARGUMENTS_HEADING
    )]
    pub case_dir: PathBuf,

    #[arg(long, value_name = "DIR", help = <T as HelpText>::RUN_OUTPUT_HELP)]
    pub output: Option<PathBuf>,

    #[arg(long, help = <T as HelpText>::RUN_QUIET_HELP)]
    pub quiet: bool,

    #[arg(
        long,
        value_parser = parse_threads,
        help = <T as HelpText>::RUN_THREADS_HELP
    )]
    pub threads: Option<u32>,

    #[arg(
        long,
        value_enum,
        default_value_t = CommBackendArg::Auto,
        hide_default_value = <T as HelpText>::WRITES_VALUE_LISTS,
        hide_possible_values = <T as HelpText>::WRITES_VALUE_LISTS,
        help = <T as HelpText>::RUN_COMM_BACKEND_HELP,
        long_help = <T as HelpText>::RUN_COMM_BACKEND_LONG_HELP
    )]
    pub comm_backend: CommBackendArg,
}

/// Shared context for execute phases (communicator, output, topology, etc.).
pub(super) struct RunContext<C: Communicator> {
    pub(super) comm: C,
    pub(super) is_root: bool,
    pub(super) quiet: bool,
    pub(super) n_threads: usize,
    pub(super) output_dir: PathBuf,
    /// Input root every path resolves against, never the output directory.
    pub(super) case_dir: PathBuf,
    pub(super) term_width: u16,
    /// Split from `stderr` so a SLURM `--output`/`--error` run does not file
    /// informational lines as errors.
    pub(super) stdout: Term,
    /// Warnings and `CliError` reporting.
    pub(super) stderr: Term,
    /// Progress strategy: bars on a TTY stderr, append-only stdout lines otherwise.
    pub(super) render_mode: RenderMode,
    pub(super) topology: ExecutionTopology,
    pub(super) solver_version: String,
}

impl<C: Communicator> RunContext<C> {
    fn step_context(&self) -> StepContext<'_, C> {
        StepContext {
            comm: &self.comm,
            output_dir: &self.output_dir,
            threads: NonZeroUsize::new(self.n_threads).unwrap_or(NonZeroUsize::MIN),
            quiet: self.quiet,
            stdout: &self.stdout,
        }
    }
}

/// How a `novomodelo run` that returned no error ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum RunOutcome {
    /// The run finished every configured phase.
    Completed,
    /// A signal stopped training, and the training outputs and policy checkpoint were written.
    StoppedOnRequest,
}

impl RunOutcome {
    /// The process exit code for this outcome.
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Completed => ExitCode::Success.code(),
            Self::StoppedOnRequest => ExitCode::StoppedOnRequest.code(),
        }
    }
}

/// Execute the `run` subcommand (load, train, optionally simulate, write outputs).
///
/// # Errors
///
/// Returns [`CliError`] when loading, training, simulation, or I/O fails.
pub fn execute(args: &RunArgs) -> Result<RunOutcome, CliError> {
    let ctx = setup_communicator(args)?;
    let (signals, (outcome, statistics)) = abort_peers_on_panic(&ctx, || {
        let signals = graceful_stop::install(ctx.comm.size() == 1)?;
        execute_inner(&ctx, args, signals).map(|run| (signals, run))
    })
    .map_err(|failure| leave_failed_run(&ctx, failure))?;
    let local = abort_peers_on_panic(&ctx, || {
        run_statistics_step(&ctx.step_context(), signals, statistics.as_ref())
    });
    // The level comes from the step's outcome, never from `sample_level`: a signal
    // after the last confirmed tree changes nothing.
    let level = if matches!(local, Ok(StatisticsOutcome::Stopped)) {
        ShutdownSource::Signal.level()
    } else {
        0
    };
    let agreed = agree_post_write(&ctx.comm, failure_code(&local), level)
        .map_err(|e| leave_failed_run(&ctx, RunFailure::from(e)))?;
    into_agreed_result(local.map(|_| ()), &agreed)
        .map_err(|e| leave_failed_run(&ctx, RunFailure::Agreed(e)))?;
    Ok(if agreed.level > 0 {
        RunOutcome::StoppedOnRequest
    } else {
        outcome
    })
}

/// A failed run, by whether every rank holds it. `Agreed`: every rank returns an
/// error of the same exit code after the same agreement and enters no further
/// collective, so each can leave through `main`, whose exit codes the launcher ORs.
/// `Local`: a peer may still wait in a collective, so the job is aborted.
#[derive(Debug)]
pub(crate) enum RunFailure {
    Local(CliError),
    Agreed(CliError),
}

impl From<CliError> for RunFailure {
    fn from(error: CliError) -> Self {
        Self::Local(error)
    }
}

/// Agrees a level-0 outcome across ranks: a rank whose only failure is a peer's
/// returns `peer_failure` of the agreed exit code.
fn agree_outcome<T, C: Communicator>(
    comm: &C,
    local: Result<T, CliError>,
    peer_failure: fn(i32) -> CliError,
) -> Result<T, RunFailure> {
    let agreed = agree_post_write(comm, failure_code(&local), 0)?;
    into_agreed_result_with(local, &agreed, peer_failure).map_err(RunFailure::Agreed)
}

fn leave_failed_run<C: Communicator>(ctx: &RunContext<C>, failure: RunFailure) -> CliError {
    if ctx.comm.size() == 1 {
        let (RunFailure::Local(error) | RunFailure::Agreed(error)) = failure;
        return error;
    }
    let _ = ctx.stderr.write_line(&T.rank_prefix(ctx.comm.rank()));
    match failure {
        RunFailure::Agreed(error) => error,
        RunFailure::Local(error) => {
            // `abort` diverges, so `main` never prints this error.
            error.format_error(&ctx.stderr);
            ctx.comm.abort(error.exit_code())
        }
    }
}

fn abort_peers_on_panic<C: Communicator, R>(ctx: &RunContext<C>, body: impl FnOnce() -> R) -> R {
    match panic::catch_unwind(AssertUnwindSafe(body)) {
        Ok(value) => value,
        // A rank that unwound would finalize and exit while its peers wait in a
        // collective forever; the panic hook has already printed the message.
        Err(_) if ctx.comm.size() > 1 => {
            let _ = ctx.stderr.write_line(&T.rank_panicked(ctx.comm.rank()));
            ctx.comm.abort(ExitCode::Panic.code());
        }
        Err(payload) => panic::resume_unwind(payload),
    }
}

impl StatisticsPhases {
    fn resolve(ran: Self, outcome: RunOutcome, is_root: bool) -> Option<Self> {
        (is_root && outcome == RunOutcome::Completed && (ran.simulation || ran.forward_passes))
            .then_some(ran)
    }
}

fn execute_inner<C: Communicator>(
    ctx: &RunContext<C>,
    args: &RunArgs,
    signals: &SignalWindow,
) -> Result<(RunOutcome, Option<StatisticsRequest>), RunFailure> {
    let LoadBroadcastResult {
        system,
        mut setup,
        root_config,
        root_estimation_report,
        root_estimation_path,
        root_correlation_origin,
        training_enabled,
        policy_mode,
        setup_timings,
    } = broadcast_and_build_setup(ctx, args)?;

    let simulated = setup.simulation_config.n_scenarios > 0;
    // Decided from broadcast values only, so every rank or none enters the probe's
    // collectives, and before run_pre_training, so a refused run writes nothing.
    let every_rank_writes =
        simulated || (training_enabled && setup.forward_pass_iterations().is_some());
    if every_rank_writes {
        refuse_unshared_output_dir(&ctx.comm, &ctx.output_dir)?;
    }

    run_pre_training(
        ctx,
        &system,
        &setup,
        root_config.as_ref(),
        root_estimation_report.as_ref(),
        root_estimation_path,
        root_correlation_origin,
        setup_timings.as_ref(),
    )?;

    let hostname = ctx.topology.leader_hostname().to_string();

    let plan = RunPhasePlan::resolve(training_enabled, simulated);
    let outcome = match plan {
        RunPhasePlan::TrainedThenSimulated => train_then_simulate(
            ctx,
            signals,
            &system,
            &mut setup,
            root_config.as_ref(),
            policy_mode,
            setup_timings,
            &hostname,
        ),
        RunPhasePlan::SimulateFromPolicy => {
            let training_result = load_policy_for_simulation(ctx, &system, &mut setup)?;
            run_simulation_phase(
                ctx,
                &system,
                &mut setup,
                root_config.as_ref(),
                &training_result,
                &hostname,
            )?;
            Ok(RunOutcome::Completed)
        }
        RunPhasePlan::Nothing => {
            if ctx.is_root && !ctx.quiet {
                let _ = ctx.stdout.write_line(T::RUN_NOTHING_TO_DO);
            }
            Ok(RunOutcome::Completed)
        }
    }?;

    let ran = StatisticsPhases {
        simulation: simulated,
        forward_passes: plan == RunPhasePlan::TrainedThenSimulated
            && root_config
                .as_ref()
                .is_some_and(|config| config.exports.forward_passes.is_some()),
    };
    let statistics =
        StatisticsPhases::resolve(ran, outcome, ctx.is_root).map(|phases| StatisticsRequest {
            context: StatisticsContext::new(&system),
            phases,
        });
    Ok((outcome, statistics))
}

fn train_then_simulate<C: Communicator>(
    ctx: &RunContext<C>,
    signals: &SignalWindow,
    system: &System,
    setup: &mut StudySetup,
    root_config: Option<&Config>,
    policy_mode: PolicyMode,
    setup_timings: Option<SetupTimings>,
    hostname: &str,
) -> Result<RunOutcome, RunFailure> {
    apply_training_policy(ctx, system, setup, root_config, policy_mode)?;
    setup.enable_periodic_checkpoints(system, &ctx.output_dir);
    setup.enable_forward_pass_export(system, &ctx.output_dir);
    let training_started_at = now_iso8601();
    signals.open();
    let training = run_training_phase(ctx, setup, signals.shutdown_flag())?;
    let training_completed_at = now_iso8601();

    let decision = &training.result.stop_decision;
    let n_scenarios = setup.simulation_config.n_scenarios;
    let decided_skip = training.error.is_none()
        && PostTrainingSimulation::resolve(n_scenarios > 0, decision, 0)
            == PostTrainingSimulation::SkipAfterSignalStop;

    let mpi_world_size = u32::try_from(ctx.topology.world_size).unwrap_or(u32::MAX);
    let mut policy_dir = None;
    let mut local = if ctx.is_root {
        root_config
            .ok_or_else(|| CliError::Internal {
                message: T::ROOT_CONFIG_MISSING.to_string(),
            })
            .and_then(|config| {
                let training_ctx = OutputContext {
                    hostname: hostname.to_string(),
                    solver: active_solver_metadata_id().to_string(),
                    solver_version: Some(ctx.solver_version.clone()),
                    started_at: training_started_at,
                    completed_at: training_completed_at,
                    distribution: build_distribution_info(
                        &ctx.topology,
                        ctx.n_threads,
                        mpi_world_size,
                    ),
                    setup: setup_timings,
                    production_fit_deviation: build_deviation_summary(
                        &setup.hydro_models.fpha_fit_deviations,
                    ),
                };
                write_training_outputs(&WriteTrainingArgs {
                    output_dir: &ctx.output_dir,
                    system,
                    config,
                    training_output: &training.output,
                    setup,
                    training_result: &training.result,
                    output_ctx: &training_ctx,
                    quiet: ctx.quiet,
                    out: &ctx.stdout,
                })
                .map(|dir| policy_dir = Some(dir))
            })
    } else {
        Ok(())
    };
    let level = signals.sample_level();
    // Every rank-0 write of the stop path precedes the agreement, with no
    // early return: a peer would otherwise wait in the allreduce, or exit
    // while rank 0 still writes.
    if decided_skip && ctx.is_root && local.is_ok() {
        local = skip_simulation_phase(ctx, hostname, n_scenarios);
    }
    let training_failed = training.error.is_some();
    let own = training.error.and_then(|training_error| {
        if ctx.is_root {
            tracing::error!(
                "{}",
                T.training_failed_trace(training.result.iterations, T.sddp_error(&training_error))
            );
            if let Some(policy_dir) = policy_dir.filter(|_| !ctx.quiet) {
                let _ = ctx.stderr.write_line(&T.training_failed_partial_outputs(
                    training.result.iterations,
                    ctx.output_dir.display(),
                    policy_dir.display(),
                ));
            }
        }
        own_training_error(training_error)
    });
    let contributed = failure_code(&local).max(own.as_ref().map_or(0, CliError::exit_code));
    let agreed = agree_post_write(&ctx.comm, contributed, level)?;
    if training_failed {
        return Err(RunFailure::Agreed(match (own, local) {
            (Some(own), _) if own.exit_code() == agreed.failure_code => own,
            (_, Err(local)) if local.exit_code() == agreed.failure_code => local,
            _ => CliError::for_peer_failure(agreed.failure_code),
        }));
    }
    into_agreed_result(local, &agreed).map_err(RunFailure::Agreed)?;

    let signal_stop = signal_stop_requested(decision, agreed.level);
    if !signal_stop {
        signals.close()?;
    }

    match PostTrainingSimulation::resolve(n_scenarios > 0, decision, agreed.level) {
        PostTrainingSimulation::Run => {
            run_simulation_phase(ctx, system, setup, root_config, &training.result, hostname)?;
        }
        PostTrainingSimulation::SkipAfterSignalStop if !decided_skip => {
            let local = if ctx.is_root {
                skip_simulation_phase(ctx, hostname, n_scenarios)
            } else {
                Ok(())
            };
            let late = agree_post_write(&ctx.comm, failure_code(&local), agreed.level)?;
            into_agreed_result(local, &late).map_err(RunFailure::Agreed)?;
        }
        PostTrainingSimulation::SkipAfterSignalStop | PostTrainingSimulation::NotRequested => {}
    }

    Ok(if signal_stop {
        RunOutcome::StoppedOnRequest
    } else {
        RunOutcome::Completed
    })
}

/// The exit code this rank's training error contributes to the agreement:
/// none for a peer failure, whose own code would outrank the failing rank's.
fn own_training_error(error: SddpError) -> Option<CliError> {
    match error {
        SddpError::PeerFailed { .. } => None,
        other => Some(CliError::from(other)),
    }
}

/// Guard `u64 as f64` cast before MPI `allreduce(Sum)`: reject counters ≥ `2^53` that lose precision.
///
/// # Errors
///
/// Returns [`CliError`] when any guarded counter exceeds `2^53`.
pub(super) fn check_stats_overflow(delta: &SolverStatsDelta) -> Result<(), CliError> {
    const F64_INTEGER_LIMIT: u64 = 1u64 << 53;
    for (label, value) in [
        ("lp_solves", delta.lp_solves),
        ("lp_successes", delta.lp_successes),
        ("first_try_successes", delta.first_try_successes),
        ("lp_failures", delta.lp_failures),
        ("retry_attempts", delta.retry_attempts),
        ("basis_offered", delta.basis_offered),
        (
            "basis_consistency_failures",
            delta.basis_consistency_failures,
        ),
        ("lp_row_violations", delta.row_violations),
        ("simplex_iterations", delta.simplex_iterations),
        ("load_model_count", delta.load_model_count),
    ] {
        if value > F64_INTEGER_LIMIT {
            return Err(CliError::Internal {
                message: T.solver_stats_counter_overflow(label, value),
            });
        }
    }
    Ok(())
}

/// Build a [`novomodelo_io::DistributionInfo`] from the cached execution topology.
pub(super) fn build_distribution_info(
    topology: &ExecutionTopology,
    n_threads: usize,
    ranks_participated: u32,
) -> DistributionInfo {
    DistributionInfo {
        backend: match topology.backend {
            BackendKind::Mpi => "mpi",
            BackendKind::Local => "local",
            BackendKind::Auto => "unknown",
        }
        .to_string(),
        world_size: u32::try_from(topology.world_size).unwrap_or(u32::MAX),
        ranks_participated,
        num_hosts: u32::try_from(topology.num_hosts()).unwrap_or(u32::MAX),
        threads_per_rank: u32::try_from(n_threads).unwrap_or(u32::MAX),
        mpi_library: topology.mpi.as_ref().map(|m| m.library_version.clone()),
        mpi_standard: topology.mpi.as_ref().map(|m| m.standard_version.clone()),
        thread_level: topology.mpi.as_ref().map(|m| m.thread_level.clone()),
        slurm_job_id: topology.slurm.as_ref().map(|s| s.job_id.clone()),
        hosts: host_layouts(topology),
    }
}

pub(super) fn compute_parallelism(n_threads: usize, comm_size: usize) -> u32 {
    u32::try_from(n_threads)
        .unwrap_or(u32::MAX)
        .saturating_mul(u32::try_from(comm_size).unwrap_or(u32::MAX))
}

fn host_layouts(topology: &ExecutionTopology) -> Vec<HostLayout> {
    topology
        .hosts
        .iter()
        .map(|h| HostLayout {
            hostname: h.hostname.clone(),
            ranks: h
                .ranks
                .iter()
                .map(|&r| u32::try_from(r).unwrap_or(u32::MAX))
                .collect(),
        })
        .collect()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic
)]
mod tests {
    use super::setup::resolve_thread_count;
    use super::{
        RunOutcome, StatisticsPhases, check_stats_overflow, host_layouts, own_training_error,
        parse_threads,
    };
    use crate::i18n::en::En;
    use crate::i18n::{Active as T, CommandText, ErrorText};
    use novomodelo_comm::{BackendKind, ExecutionTopology, HostInfo};
    use novomodelo_io::OutputError;
    use novomodelo_sddp::{SddpError, SolverStatsDelta, delta_to_stats_row};
    use std::path::PathBuf;

    fn topology_with_hosts(hosts: Vec<HostInfo>) -> ExecutionTopology {
        let world_size = hosts.iter().map(|h| h.ranks.len()).sum();
        ExecutionTopology {
            backend: BackendKind::Local,
            world_size,
            hosts,
            mpi: None,
            slurm: None,
        }
    }

    #[test]
    fn test_host_layouts_two_hosts_preserve_order_and_u32_ranks() {
        let topology = topology_with_hosts(vec![
            HostInfo {
                hostname: "node-a".to_string(),
                ranks: vec![0, 1],
            },
            HostInfo {
                hostname: "node-b".to_string(),
                ranks: vec![2, 3],
            },
        ]);
        let layouts = host_layouts(&topology);
        assert_eq!(layouts.len(), 2);
        assert_eq!(layouts[0].hostname, "node-a");
        assert_eq!(layouts[0].ranks, vec![0u32, 1u32]);
        assert_eq!(layouts[1].hostname, "node-b");
        assert_eq!(layouts[1].ranks, vec![2u32, 3u32]);
    }

    #[test]
    fn test_host_layouts_single_host_ranks_is_zero() {
        let topology = topology_with_hosts(vec![HostInfo {
            hostname: "localhost".to_string(),
            ranks: vec![0],
        }]);
        let layouts = host_layouts(&topology);
        assert_eq!(layouts.len(), 1);
        assert_eq!(layouts[0].hostname, "localhost");
        assert_eq!(layouts[0].ranks, vec![0u32]);
    }

    fn make_delta(lp_solves: u64) -> SolverStatsDelta {
        SolverStatsDelta {
            lp_solves,
            ..SolverStatsDelta::default()
        }
    }

    fn phases(simulation: bool, forward_passes: bool) -> StatisticsPhases {
        StatisticsPhases {
            simulation,
            forward_passes,
        }
    }

    #[test]
    fn statistics_phases_are_the_phases_that_ran() {
        for ran in [phases(true, true), phases(true, false), phases(false, true)] {
            assert_eq!(
                StatisticsPhases::resolve(ran, RunOutcome::Completed, true),
                Some(ran)
            );
        }
    }

    #[test]
    fn statistics_phases_are_none_unless_rank_zero_completed_a_phase() {
        let rows = [
            (phases(true, true), RunOutcome::StoppedOnRequest, true),
            (phases(true, true), RunOutcome::Completed, false),
            (phases(false, false), RunOutcome::Completed, true),
        ];
        for (ran, outcome, is_root) in rows {
            assert_eq!(StatisticsPhases::resolve(ran, outcome, is_root), None);
        }
    }

    #[test]
    fn a_peer_failure_contributes_no_exit_code() {
        let peer = own_training_error(SddpError::PeerFailed {
            operation: "reconcile_error_flag",
        });
        assert!(peer.is_none(), "{peer:?}");

        let own = own_training_error(SddpError::CheckpointWrite {
            iteration: 2,
            source: OutputError::IoError {
                path: PathBuf::from("out/policy.staging"),
                source: std::io::Error::other("no space left on device"),
            },
        });
        assert_eq!(own.map(|e| e.exit_code()), Some(2));
    }

    #[test]
    fn run_outcome_maps_to_its_exit_code() {
        assert_eq!(RunOutcome::Completed.exit_code(), 0);
        assert_eq!(RunOutcome::StoppedOnRequest.exit_code(), 5);
    }

    #[test]
    fn test_resolve_thread_count_cli_value() {
        assert_eq!(resolve_thread_count(Some(4)), 4);
    }

    #[test]
    fn test_resolve_thread_count_default() {
        assert_eq!(resolve_thread_count(None), 1);
        assert_eq!(resolve_thread_count(Some(1)), 1);
    }

    #[test]
    #[cfg_attr(feature = "pt-br", ignore = "compares against clap's English")]
    fn threads_parser_matches_clap_ranged_parser() {
        fn command(parser: impl Into<clap::builder::ValueParser>) -> clap::Command {
            clap::Command::new("x")
                .color(clap::ColorChoice::Always)
                .arg(
                    clap::Arg::new("threads")
                        .long("threads")
                        .value_name("THREADS")
                        .value_parser(parser),
                )
        }

        let inputs = [
            "",
            "abc",
            "0",
            "1",
            "+5",
            "-0",
            "-5",
            "4294967295",
            "4294967296",
            "9223372036854775807",
            "9223372036854775808",
            "-9223372036854775808",
            "-9223372036854775809",
            " 5",
            "٣",
        ];
        for input in inputs {
            let argv = ["x".to_string(), format!("--threads={input}")];
            let clap_result =
                command(clap::value_parser!(u32).range(1..)).try_get_matches_from(&argv);
            let ours = command(parse_threads).try_get_matches_from(&argv);
            match (clap_result, ours) {
                (Ok(clap_matches), Ok(our_matches)) => assert_eq!(
                    our_matches.get_one::<u32>("threads"),
                    clap_matches.get_one::<u32>("threads"),
                    "{input:?}"
                ),
                (Err(clap_err), Err(our_err)) => {
                    assert_eq!(
                        our_err.render().to_string(),
                        clap_err.render().to_string(),
                        "{input:?} plain"
                    );
                    assert_eq!(
                        our_err.render().ansi().to_string(),
                        clap_err.render().ansi().to_string(),
                        "{input:?} ansi"
                    );
                }
                (clap_result, ours) => panic!("{input:?}: clap {clap_result:?}, ours {ours:?}"),
            }
        }
    }

    #[test]
    fn test_delta_to_stats_row_backward_carries_opening_rank_worker() {
        let delta = make_delta(10);
        let row = delta_to_stats_row(
            Some(1),
            None,
            "backward",
            Some(2),
            Some(0),
            Some(1),
            Some(3),
            &delta,
        );
        assert_eq!(row.opening_index, Some(0));
        assert_eq!(row.rank, Some(1));
        assert_eq!(row.worker_id, Some(3));
        assert_eq!(row.stage_id, Some(2));
        assert_eq!(row.phase, "backward");
        assert_eq!(row.lp_solves, 10);
    }

    #[test]
    fn test_delta_to_stats_row_forward_opening_and_worker_id_are_none() {
        // Forward rows carry the real (domain) stage_id, not the -1 sentinel.
        let delta = make_delta(4);
        let row = delta_to_stats_row(
            Some(1),
            None,
            "forward",
            Some(0),
            None,
            Some(0),
            None,
            &delta,
        );
        assert_eq!(row.opening_index, None);
        assert_eq!(row.rank, Some(0));
        assert_eq!(row.worker_id, None);
        assert_eq!(row.stage_id, Some(0));
        assert_eq!(row.lp_solves, 4);
    }

    #[test]
    fn test_delta_to_stats_row_simulation_rank_and_worker_id_are_none() {
        let delta = make_delta(7);
        let row = delta_to_stats_row(None, Some(42), "simulation", None, None, None, None, &delta);
        assert_eq!(row.opening_index, None);
        assert_eq!(row.rank, None);
        assert_eq!(row.worker_id, None);
        assert_eq!(row.scenario_id, Some(42));
        assert_eq!(row.iteration, None);
    }

    fn delta_with_field(field: &str, value: u64) -> SolverStatsDelta {
        let mut d = SolverStatsDelta::default();
        match field {
            "lp_solves" => d.lp_solves = value,
            "lp_successes" => d.lp_successes = value,
            "first_try_successes" => d.first_try_successes = value,
            "lp_failures" => d.lp_failures = value,
            "retry_attempts" => d.retry_attempts = value,
            "basis_offered" => d.basis_offered = value,
            "basis_consistency_failures" => d.basis_consistency_failures = value,
            "lp_row_violations" => d.row_violations = value,
            "simplex_iterations" => d.simplex_iterations = value,
            "load_model_count" => d.load_model_count = value,
            other => panic!("unknown field: {other}"),
        }
        d
    }

    #[test]
    fn test_overflow_guard_rejects_excessive_counter() {
        let over_limit = (1u64 << 53) + 1;

        let fields = [
            "lp_solves",
            "lp_successes",
            "first_try_successes",
            "lp_failures",
            "retry_attempts",
            "basis_offered",
            "basis_consistency_failures",
            "lp_row_violations",
            "simplex_iterations",
            "load_model_count",
        ];

        for field in fields {
            let delta = delta_with_field(field, over_limit);
            let err = check_stats_overflow(&delta).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains(&T.solver_stats_counter_overflow(field, over_limit)),
                "field '{field}': message was: {msg}"
            );
            assert!(
                msg.contains(field),
                "field '{field}': label missing in message: {msg}"
            );
        }
    }

    #[test]
    fn en_run_messages_match_base_literals() {
        assert_eq!(
            En.rank_panicked(3),
            "rank 3: panicked; aborting the MPI job"
        );
        assert_eq!(En.rank_prefix(3), "rank 3:");
        assert_eq!(
            En::RUN_NOTHING_TO_DO,
            "Training disabled, simulation disabled — nothing to do."
        );
        assert_eq!(
            En::ROOT_CONFIG_MISSING,
            "root_config was None on rank 0 — internal invariant violated"
        );
        assert_eq!(
            En.training_failed_trace(7, "solver failed"),
            "training failed after 7 iterations: solver failed"
        );
        assert_eq!(
            En.training_failed_partial_outputs(7, "out", "out/policy"),
            "Training failed after 7 iterations. Partial outputs written to out; the partial \
             policy is in out/policy."
        );
        assert_eq!(
            En.solver_stats_counter_overflow("lp_solves", (1u64 << 53) + 1),
            "solver stats counter 'lp_solves' = 9007199254740993 exceeds 2^53 (f64 \
             integer-precision limit). MPI allreduce(Sum) packing would lose precision. Reduce \
             iteration count or split the run."
        );
    }

    /// `2^53` is the largest integer exactly representable as `f64`, so it must
    /// NOT trip the guard.
    #[test]
    fn test_overflow_guard_allows_exact_limit() {
        let at_limit = 1u64 << 53;
        let delta = SolverStatsDelta {
            lp_solves: at_limit,
            lp_successes: at_limit,
            first_try_successes: at_limit,
            lp_failures: at_limit,
            retry_attempts: at_limit,
            basis_offered: at_limit,
            basis_consistency_failures: at_limit,
            row_violations: at_limit,
            simplex_iterations: at_limit,
            load_model_count: at_limit,
            ..SolverStatsDelta::default()
        };
        check_stats_overflow(&delta)
            .expect("2^53 is representable in f64 and must not trigger the guard");
    }
}
