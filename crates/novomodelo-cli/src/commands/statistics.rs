//! `novomodelo statistics <CASE_DIR>` subcommand: rebuild the statistics trees of an
//! existing run directory without solving.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use clap::Args;
use console::Term;

use novomodelo_comm::{Communicator, create_communicator};
use novomodelo_io::output::statistics_sources;
use novomodelo_io::{StatisticsContext, StatisticsOutcome, load_case};

use crate::commands::graceful_stop::{self, agree_post_write, failure_code, into_agreed_result};
use crate::commands::run::{CommBackendArg, resolve_thread_count};
use crate::commands::statistics_step::{
    StatisticsPhases, StatisticsRequest, StepContext, run_statistics_step,
};
use crate::commands::{parse_threads, resolve_output_dir};
use crate::error::{CliError, ExitCode};
use crate::i18n::{Active as T, CommandText, HelpText};

/// Arguments for the `novomodelo statistics` subcommand.
#[derive(Debug, Args)]
#[command(
    disable_help_flag = true,
    next_help_heading = <T as HelpText>::OPTIONS_HEADING,
    help_template = crate::help::template()
)]
pub struct StatisticsArgs {
    #[arg(
        help = <T as HelpText>::STATISTICS_CASE_DIR_HELP,
        help_heading = <T as HelpText>::ARGUMENTS_HEADING
    )]
    pub case_dir: PathBuf,

    #[arg(long, value_name = "DIR", help = <T as HelpText>::STATISTICS_OUTPUT_HELP)]
    pub output: Option<PathBuf>,

    #[arg(long, help = <T as HelpText>::STATISTICS_QUIET_HELP)]
    pub quiet: bool,

    #[arg(
        long,
        value_parser = parse_threads,
        help = <T as HelpText>::STATISTICS_THREADS_HELP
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

/// The process exit code for a finished `novomodelo statistics`.
pub fn exit_code(outcome: StatisticsOutcome) -> i32 {
    match outcome {
        StatisticsOutcome::Complete => ExitCode::Success.code(),
        StatisticsOutcome::Stopped => ExitCode::StoppedOnRequest.code(),
    }
}

/// Execute the `statistics` subcommand: rank 0 rebuilds, every rank exits with one code.
///
/// # Errors
///
/// Returns [`CliError`] when the run directory holds no source, the case fails to
/// load, or a tree fails to write; every rank returns the code of rank 0's failure.
pub fn execute(args: &StatisticsArgs) -> Result<StatisticsOutcome, CliError> {
    let comm = create_communicator(args.comm_backend.into())?;
    let is_root = comm.rank() == 0;
    if !is_root {
        crate::mark_non_root_rank();
    }
    if comm.size() > 1 && is_root && !args.quiet {
        console::set_colors_enabled(true);
        console::set_colors_enabled_stderr(true);
    }
    let stdout = Term::stdout();
    let output_dir = resolve_output_dir(&args.case_dir, args.output.as_deref());
    let signals = graceful_stop::install(comm.size() == 1)?;

    let prelude = if is_root {
        prepare_request(args, &output_dir, &stdout).map(Some)
    } else {
        Ok(None)
    };
    let agreed = agree_post_write(&comm, failure_code(&prelude), 0)?;
    let request =
        graceful_stop::into_agreed_result_with(prelude, &agreed, CliError::for_peer_failure)?;

    let ctx = StepContext {
        comm: &comm,
        output_dir: &output_dir,
        threads: NonZeroUsize::new(resolve_thread_count(args.threads)).unwrap_or(NonZeroUsize::MIN),
        quiet: args.quiet || !is_root,
        stdout: &stdout,
    };
    let local = run_statistics_step(&ctx, signals, request.as_ref());
    let level = if matches!(local, Ok(StatisticsOutcome::Stopped)) {
        novomodelo_sddp::config::ShutdownSource::Signal.level()
    } else {
        0
    };
    let agreed = agree_post_write(&comm, failure_code(&local), level)?;
    into_agreed_result(local.map(|_| ()), &agreed)?;
    Ok(if agreed.level > 0 {
        StatisticsOutcome::Stopped
    } else {
        StatisticsOutcome::Complete
    })
}

fn prepare_request(
    args: &StatisticsArgs,
    output_dir: &Path,
    stdout: &Term,
) -> Result<StatisticsRequest, CliError> {
    let sources = statistics_sources(output_dir)?;
    if !sources.simulation && !sources.forward_passes {
        return Err(CliError::Io {
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                T.no_statistics_source(output_dir.display()),
            ),
            context: output_dir.display().to_string(),
        });
    }
    if !args.quiet {
        for (found, tree) in [
            (sources.simulation, "simulation/"),
            (sources.forward_passes, "training/forward_passes/"),
        ] {
            if !found {
                let _ = stdout.write_line(&T.statistics_source_skipped(tree));
            }
        }
    }
    let system = load_case(&args.case_dir)?;
    Ok(StatisticsRequest {
        context: StatisticsContext::new(&system),
        phases: StatisticsPhases {
            simulation: sources.simulation,
            forward_passes: sources.forward_passes,
        },
    })
}
