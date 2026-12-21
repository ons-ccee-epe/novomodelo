//! # novomodelo
//!
//! Command-line interface for the [Novomodelo](https://github.com/ons-ccee-epe/novomodelo) power systems ecosystem.
//!
//! Provides commands for running optimization studies, validating input data,
//! and inspecting results from the terminal.

#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

mod banner;
mod commands;
mod error;
mod help;
mod i18n;
#[cfg(test)]
mod i18n_checks;
mod parse_error;
mod progress;
mod summary;
mod templates;
mod tracing_fields;
mod tracing_level;

use std::sync::atomic::{AtomicBool, Ordering};

use clap::{FromArgMatches, Parser, Subcommand, ValueEnum};
use tracing::{Level, Subscriber};
use tracing_subscriber::{
    Layer,
    filter::dynamic_filter_fn,
    fmt::{self, MakeWriter},
    layer::SubscriberExt,
    registry::LookupSpan,
    util::SubscriberInitExt,
};

use commands::{
    init::{self, InitArgs},
    run::{self, RunArgs, RunOutcome},
    schema::{self, SchemaArgs},
    statistics::{self, StatisticsArgs},
    validate::{self, ValidateArgs},
    version,
};
use error::{CliError, ExitCode};
use i18n::{Active, HelpText};
use tracing_fields::LibraryFields;
use tracing_level::LevelLabels;

/// Color output mode for stdout and stderr (no environment variable override).
#[derive(Clone, Copy, Debug, ValueEnum)]
pub(crate) enum ColorWhen {
    #[value(help = <Active as HelpText>::COLOR_AUTO_HELP)]
    Auto,
    #[value(help = <Active as HelpText>::COLOR_ALWAYS_HELP)]
    Always,
    #[value(help = <Active as HelpText>::COLOR_NEVER_HELP)]
    Never,
}

pub(crate) fn resolve_color(cli_color: ColorWhen) {
    let enabled = match cli_color {
        ColorWhen::Always => true,
        ColorWhen::Never => false,
        ColorWhen::Auto => return,
    };
    console::set_colors_enabled(enabled);
    console::set_colors_enabled_stderr(enabled);
}

static NON_ROOT_RANK: AtomicBool = AtomicBool::new(false);

#[allow(clippy::trivially_copy_pass_by_ref)]
fn keeps_event(level: &Level, non_root: bool) -> bool {
    !non_root || *level == Level::ERROR
}

pub(crate) fn mark_non_root_rank() {
    NON_ROOT_RANK.store(true, Ordering::Relaxed);
}

#[derive(Debug, Parser)]
#[command(
    name = "novomodelo",
    about = <Active as HelpText>::ABOUT,
    disable_help_flag = true,
    next_help_heading = <Active as HelpText>::OPTIONS_HEADING,
    subcommand_help_heading = <Active as HelpText>::COMMANDS_HEADING,
    help_template = help::template()
)]
struct Cli {
    #[arg(
        long,
        global = true,
        default_value = "auto",
        hide_default_value = <Active as HelpText>::WRITES_VALUE_LISTS,
        hide_possible_values = <Active as HelpText>::WRITES_VALUE_LISTS,
        help = <Active as HelpText>::COLOR_HELP,
        long_help = <Active as HelpText>::COLOR_LONG_HELP
    )]
    color: ColorWhen,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    #[command(about = <Active as HelpText>::INIT_ABOUT)]
    Init(InitArgs),
    #[command(about = <Active as HelpText>::RUN_ABOUT)]
    Run(RunArgs),
    #[command(about = <Active as HelpText>::STATISTICS_ABOUT)]
    Statistics(StatisticsArgs),
    #[command(about = <Active as HelpText>::VALIDATE_ABOUT)]
    Validate(ValidateArgs),
    #[command(about = <Active as HelpText>::SCHEMA_ABOUT)]
    Schema(SchemaArgs),
    #[command(
        about = <Active as HelpText>::VERSION_ABOUT,
        disable_help_flag = true,
        help_template = help::template()
    )]
    Version,
}

fn stderr_layer<S, W>(writer: W) -> fmt::Layer<S, LibraryFields, LevelLabels, W>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    W: for<'w> MakeWriter<'w> + 'static,
{
    fmt::layer()
        .with_writer(writer)
        .event_format(LevelLabels::new())
        .fmt_fields(LibraryFields)
}

fn main() {
    let cli = help::command()
        .try_get_matches_from_mut(std::env::args_os())
        .and_then(|matches| Cli::from_arg_matches(&matches))
        .unwrap_or_else(|err| parse_error::exit(err));

    resolve_color(cli.color);

    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    // A subscriber can only install once, so a failed init must not stop the command.
    let _ = tracing_subscriber::registry()
        .with(
            stderr_layer(std::io::stderr)
                .with_filter(env_filter)
                // The rank is set after this install, so the predicate must run per
                // event; a statically cached callsite interest would outlive the flag.
                .with_filter(dynamic_filter_fn(|metadata, _| {
                    keeps_event(metadata.level(), NON_ROOT_RANK.load(Ordering::Relaxed))
                })),
        )
        .try_init();

    let result: Result<i32, CliError> = match cli.command {
        Command::Init(args) => init::execute(args).map(|()| ExitCode::Success.code()),
        Command::Run(ref args) => run::execute(args).map(RunOutcome::exit_code),
        Command::Statistics(ref args) => statistics::execute(args).map(statistics::exit_code),
        Command::Validate(ref args) => validate::execute(args).map(|()| ExitCode::Success.code()),
        Command::Schema(ref args) => schema::execute(args).map(|()| ExitCode::Success.code()),
        Command::Version => version::execute().map(|()| ExitCode::Success.code()),
    };

    match result {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            e.format_error(&console::Term::stderr());
            std::process::exit(e.exit_code());
        }
    }
}

#[cfg(test)]
#[path = "../tests/common/varying_external_deck.rs"]
mod varying_external_deck;

#[cfg(test)]
#[allow(
    dead_code,
    reason = "shared with the integration tests; the bin uses a subset"
)]
#[path = "../tests/common/golden.rs"]
mod golden;

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use tracing::{Dispatch, Level, debug, error, info, trace, warn};
    use tracing_subscriber::layer::SubscriberExt;

    use super::{ColorWhen, LibraryFields, keeps_event, resolve_color, stderr_layer};

    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn render_levels(build: impl FnOnce(Captured) -> Dispatch) -> String {
        let captured = Captured::default();
        tracing::dispatcher::with_default(&build(captured.clone()), || {
            error!("level label");
            error!(hydro_id = 3, "level label");
            warn!("level label");
            warn!(hydro_id = 3, "level label");
            info!("level label");
            info!(hydro_id = 3, "level label");
            debug!("level label");
            debug!(hydro_id = 3, "level label");
            trace!("level label");
            trace!(hydro_id = 3, "level label");
        });
        String::from_utf8(captured.0.lock().unwrap().clone()).unwrap()
    }

    fn labelled(ansi: bool) -> String {
        render_levels(|sink| {
            Dispatch::new(
                tracing_subscriber::registry()
                    .with(stderr_layer(move || sink.clone()).with_ansi(ansi)),
            )
        })
    }

    fn stock(ansi: bool) -> String {
        render_levels(|sink| {
            Dispatch::new(
                tracing_subscriber::registry().with(
                    tracing_subscriber::fmt::layer()
                        .with_writer(move || sink.clone())
                        .with_target(false)
                        .without_time()
                        .fmt_fields(LibraryFields)
                        .with_ansi(ansi),
                ),
            )
        })
    }

    #[test]
    fn tracing_level_labels_match_golden() {
        let text = format!("{}{}", labelled(true), labelled(false));
        crate::golden::assert_golden("unit/tracing-levels.txt", &text);
    }

    #[test]
    #[cfg_attr(
        feature = "pt-br",
        ignore = "compares against tracing-subscriber's English labels"
    )]
    fn tracing_level_labels_match_stock_format() {
        for ansi in [true, false] {
            assert_eq!(labelled(ansi), stock(ansi), "ansi = {ansi}");
        }
    }

    #[test]
    fn non_root_ranks_keep_only_errors() {
        for level in [Level::WARN, Level::INFO, Level::DEBUG, Level::TRACE] {
            assert!(!keeps_event(&level, true), "{level} must be dropped");
        }
        assert!(keeps_event(&Level::ERROR, true));
        for level in [
            Level::ERROR,
            Level::WARN,
            Level::INFO,
            Level::DEBUG,
            Level::TRACE,
        ] {
            assert!(keeps_event(&level, false), "{level} must be kept");
        }
    }

    #[test]
    fn test_resolve_color_always_enables_color() {
        resolve_color(ColorWhen::Always);
        assert!(
            console::colors_enabled() && console::colors_enabled_stderr(),
            "Always must enable color on stdout and stderr"
        );
    }

    #[test]
    fn test_resolve_color_never_disables_color() {
        resolve_color(ColorWhen::Never);
        assert!(
            !console::colors_enabled() && !console::colors_enabled_stderr(),
            "Never must disable color on stdout and stderr"
        );
    }
}
