//! The statistics step shared by the commands that write the statistics trees.

use std::num::NonZeroUsize;
use std::panic;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::{self, ScopedJoinHandle};
use std::time::{Duration, Instant};

use console::Term;

use novomodelo_comm::Communicator;
use novomodelo_io::StatisticsContext;
use novomodelo_io::StatisticsOutcome;
use novomodelo_io::read_simulation_metadata;
use novomodelo_io::read_training_metadata;
use novomodelo_io::write_forward_pass_statistics;
use novomodelo_io::write_simulation_statistics;
use novomodelo_io::write_success_marker;

use crate::commands::graceful_stop::{SignalWindow, heartbeat_round};
use crate::error::CliError;
use crate::i18n::{Active as T, CommandText};
use crate::summary::print_statistics_path;

const HEARTBEAT_INTERVAL: Duration = Duration::from_millis(200);

enum WorkerMessage {
    Confirm(SyncSender<bool>),
    Done,
}

pub(crate) struct StepContext<'a, C: Communicator> {
    pub(crate) comm: &'a C,
    pub(crate) output_dir: &'a Path,
    pub(crate) threads: NonZeroUsize,
    pub(crate) quiet: bool,
    pub(crate) stdout: &'a Term,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StatisticsPhases {
    pub(crate) simulation: bool,
    pub(crate) forward_passes: bool,
}

pub(crate) struct StatisticsRequest {
    pub(crate) context: StatisticsContext,
    pub(crate) phases: StatisticsPhases,
}

/// Runs the statistics step on every rank: rank 0's worker writes the trees while
/// each main thread joins heartbeat rounds, so a signal on any rank stops it.
/// The window stays open afterwards, since `close` would re-raise a recorded signal.
pub(crate) fn run_statistics_step<C: Communicator>(
    ctx: &StepContext<'_, C>,
    signals: &SignalWindow,
    request: Option<&StatisticsRequest>,
) -> Result<StatisticsOutcome, CliError> {
    signals.open();
    // This round precedes the worker, so every rank's window is open before the
    // first table exists.
    let (mut done, level) = heartbeat_round(
        ctx.comm,
        ctx.comm.rank() == 0 && request.is_none(),
        signals.sample_level(),
    )?;
    let Some(request) = request else {
        while !done {
            (done, _) = heartbeat_round(ctx.comm, false, signals.sample_level())?;
        }
        return Ok(StatisticsOutcome::Complete);
    };
    let threads = ctx.threads;
    let stop = AtomicBool::new(level > 0);
    thread::scope(|scope| {
        let (to_main, from_worker) = mpsc::sync_channel(1);
        let stop = &stop;
        let output_dir = ctx.output_dir;
        let out = (!ctx.quiet).then(|| ctx.stdout.clone());
        let worker = scope.spawn(move || {
            let confirm = || {
                let (reply, answer) = mpsc::sync_channel(1);
                to_main.send(WorkerMessage::Confirm(reply)).is_ok()
                    && answer.recv().unwrap_or(false)
            };
            let outcome = write_statistics_trees(
                output_dir,
                out.as_ref(),
                request,
                threads,
                &|| stop.load(Ordering::Relaxed),
                &confirm,
            );
            let _ = to_main.send(WorkerMessage::Done);
            outcome
        });
        let rounds = run_worker_heartbeats(ctx, signals, &from_worker, stop);
        stop.store(true, Ordering::Relaxed);
        drop(from_worker);
        let outcome = join_worker(worker);
        rounds?;
        outcome
    })
}

/// Runs a round at the earliest of [`HEARTBEAT_INTERVAL`], a confirm request or
/// the worker's end, until the round after the worker's end; returns early when
/// the worker disconnects without its done message.
fn run_worker_heartbeats<C: Communicator>(
    ctx: &StepContext<'_, C>,
    signals: &SignalWindow,
    from_worker: &mpsc::Receiver<WorkerMessage>,
    stop: &AtomicBool,
) -> Result<(), CliError> {
    let mut worker_done = false;
    loop {
        let mut reply = None;
        match from_worker.recv_timeout(HEARTBEAT_INTERVAL) {
            Ok(WorkerMessage::Confirm(sender)) => reply = Some(sender),
            Ok(WorkerMessage::Done) => worker_done = true,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
        let (done, level) = heartbeat_round(ctx.comm, worker_done, signals.sample_level())?;
        if level > 0 {
            stop.store(true, Ordering::Relaxed);
        }
        if let Some(reply) = reply {
            let _ = reply.send(level == 0);
        }
        if done {
            return Ok(());
        }
    }
}

fn join_worker<T>(worker: ScopedJoinHandle<'_, T>) -> T {
    match worker.join() {
        Ok(value) => value,
        Err(payload) => panic::resume_unwind(payload),
    }
}

fn write_statistics_trees(
    output_dir: &Path,
    out: Option<&Term>,
    request: &StatisticsRequest,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
    confirm: &impl Fn() -> bool,
) -> Result<StatisticsOutcome, CliError> {
    if request.phases.simulation
        && timed_statistics_tree(
            out,
            T::WRITING_SIMULATION_STATISTICS,
            &output_dir.join("simulation/statistics"),
            || {
                write_simulation_statistics_outputs(
                    output_dir,
                    &request.context,
                    threads,
                    stop,
                    confirm,
                )
            },
        )? == StatisticsOutcome::Stopped
    {
        return Ok(StatisticsOutcome::Stopped);
    }
    if request.phases.forward_passes {
        return timed_statistics_tree(
            out,
            T::WRITING_FORWARD_PASS_STATISTICS,
            &output_dir.join("training/forward_passes/statistics"),
            || {
                write_forward_pass_statistics_outputs(
                    output_dir,
                    &request.context,
                    threads,
                    stop,
                    confirm,
                )
            },
        );
    }
    Ok(StatisticsOutcome::Complete)
}

/// Prints the start line, runs `write`, and prints the elapsed line only for a
/// completed tree.
fn timed_statistics_tree(
    out: Option<&Term>,
    start_line: &str,
    tree_dir: &Path,
    write: impl FnOnce() -> Result<StatisticsOutcome, CliError>,
) -> Result<StatisticsOutcome, CliError> {
    if let Some(out) = out {
        let _ = out.write_line(start_line);
    }
    let started = Instant::now();
    let outcome = write()?;
    if let Some(out) = out.filter(|_| outcome == StatisticsOutcome::Complete) {
        print_statistics_path(out, tree_dir, started.elapsed().as_secs_f64());
    }
    Ok(outcome)
}

/// Write `simulation/statistics/` from the simulation tree on disk, then its `_SUCCESS`
/// once `confirm` returns true.
fn write_simulation_statistics_outputs(
    output_dir: &Path,
    context: &StatisticsContext,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
    confirm: &impl Fn() -> bool,
) -> Result<StatisticsOutcome, CliError> {
    let source = read_simulation_metadata(&output_dir.join("simulation/metadata.json"))?;
    if write_simulation_statistics(output_dir, context, &source.completed_at, threads, stop)?
        == StatisticsOutcome::Complete
        && confirm()
    {
        write_success_marker(&output_dir.join("simulation/statistics"))?;
        return Ok(StatisticsOutcome::Complete);
    }
    Ok(StatisticsOutcome::Stopped)
}

/// Write `training/forward_passes/statistics/` from the forward export on disk, then
/// its `_SUCCESS` once `confirm` returns true.
fn write_forward_pass_statistics_outputs(
    output_dir: &Path,
    context: &StatisticsContext,
    threads: NonZeroUsize,
    stop: &impl Fn() -> bool,
    confirm: &impl Fn() -> bool,
) -> Result<StatisticsOutcome, CliError> {
    let source = read_training_metadata(&output_dir.join("training/metadata.json"))?;
    if write_forward_pass_statistics(output_dir, context, &source.completed_at, threads, stop)?
        == StatisticsOutcome::Complete
        && confirm()
    {
        write_success_marker(&output_dir.join("training/forward_passes/statistics"))?;
        return Ok(StatisticsOutcome::Complete);
    }
    Ok(StatisticsOutcome::Stopped)
}
