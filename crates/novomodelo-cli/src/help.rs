//! The `clap::Command` the binary parses with and the help template its commands share.

use clap::builder::Styles;
use clap::{Arg, ArgAction, CommandFactory};

use crate::Cli;
use crate::i18n::{Active, HelpText};

/// Clap's default template with the usage heading taken from the catalog; `{usage-heading}` hard-codes `Usage:`.
pub(crate) fn template() -> String {
    let styles = Styles::default();
    let usage = styles.get_usage();
    format!(
        "{{before-help}}{{about-with-newline}}\n{}{}:{} {{usage}}\n\n{{all-args}}{{after-help}}",
        usage.render(),
        <Active as HelpText>::USAGE_HEADING,
        usage.render_reset()
    )
}

/// The only parse entry point: the derive disables clap's built-in help flag, which this adds back with catalog text.
pub(crate) fn command() -> clap::Command {
    Cli::command().arg(
        Arg::new("help")
            .short('h')
            .long("help")
            .global(true)
            .action(ArgAction::Help)
            .display_order(999)
            .help(<Active as HelpText>::HELP_FLAG_HELP)
            .long_help(<Active as HelpText>::HELP_FLAG_LONG_HELP),
    )
}
