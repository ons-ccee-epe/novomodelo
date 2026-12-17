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
    translate_help_subcommands(
        Cli::command().arg(
            Arg::new("help")
                .short('h')
                .long("help")
                .global(true)
                .action(ArgAction::Help)
                .display_order(999)
                .help(<Active as HelpText>::HELP_FLAG_HELP)
                .long_help(<Active as HelpText>::HELP_FLAG_LONG_HELP),
        ),
    )
}

/// Rewrites the `help` subcommand clap generates for every command that has subcommands. `render_usage`
/// builds one command without expanding the help tree (`build()` would change `help help`); the help
/// subcommand is visited last because `mut_subcommand` re-pushes, which keeps the `Commands` order.
fn translate_help_subcommands(mut cmd: clap::Command) -> clap::Command {
    if !cmd.has_subcommands() {
        return cmd;
    }
    let _ = cmd.render_usage();
    let names: Vec<String> = cmd
        .get_subcommands()
        .map(|sub| sub.get_name().to_owned())
        .filter(|name| name != "help")
        .collect();
    for name in names {
        cmd = cmd.mut_subcommand(name, translate_help_subcommands);
    }
    cmd.mut_subcommand("help", |help| {
        help.about(<Active as HelpText>::HELP_SUBCOMMAND_ABOUT)
            .help_template(template())
            .mut_arg("subcommand", |arg| {
                arg.help(<Active as HelpText>::HELP_SUBCOMMAND_ARG_HELP)
                    .help_heading(<Active as HelpText>::ARGUMENTS_HEADING)
            })
    })
}
