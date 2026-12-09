//! `novomodelo schema export [--output-dir DIR]` subcommand.
//!
//! `export` is a sub-subcommand to leave room for future `validate`/`list` siblings.

use std::path::PathBuf;

use clap::{Args, Subcommand};
use console::Term;
use novomodelo_io::schema::SchemaExportError;

use crate::error::CliError;
use crate::i18n::{Active as T, CommandText, ErrorText};

/// Arguments for the `novomodelo schema` subcommand.
#[derive(Debug, Args)]
#[command(about = "Manage JSON Schema files for case directory input types")]
pub struct SchemaArgs {
    /// Schema operation to perform.
    #[command(subcommand)]
    pub command: SchemaCommand,
}

/// Sub-subcommands for `novomodelo schema`.
#[derive(Debug, Subcommand)]
pub enum SchemaCommand {
    /// Export JSON Schema files for all input types to a directory.
    Export(ExportArgs),
}

/// Arguments for the `novomodelo schema export` sub-subcommand.
#[derive(Debug, Args)]
#[command(about = "Export JSON Schema files for all input types")]
pub struct ExportArgs {
    /// Directory to write schema files into.
    ///
    /// The directory is created if it does not exist. Existing schema files
    /// are overwritten without prompting (schemas are generated, not hand-edited).
    #[arg(long, default_value = ".")]
    pub output_dir: PathBuf,
}

/// Execute the `schema` subcommand.
///
/// # Errors
///
/// Returns [`CliError::Internal`] if schema generation fails.
/// Returns [`CliError::Io`] if the output directory cannot be created or a
/// file write fails.
pub fn execute(args: &SchemaArgs) -> Result<(), CliError> {
    match args.command {
        SchemaCommand::Export(ref export_args) => execute_export(export_args),
    }
}

fn execute_export(args: &ExportArgs) -> Result<(), CliError> {
    let count =
        novomodelo_io::schema::export_schemas(&args.output_dir).map_err(|err| match err {
            SchemaExportError::Generation(e) => CliError::Internal {
                message: T.schema_generation_failed(e),
            },
            SchemaExportError::Serialization { filename, source } => CliError::Internal {
                message: T.schema_serialization_error(filename, source),
            },
            SchemaExportError::Io { path, source } => CliError::Io {
                source,
                context: path.display().to_string(),
            },
        })?;

    let _ = Term::stderr().write_line(&T.schema_exported(count, args.output_dir.display()));

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::i18n::ErrorText;
    use crate::i18n::en::En;

    #[test]
    fn en_schema_error_messages_match_base_literals() {
        assert_eq!(
            En.schema_generation_failed("boom"),
            "schema generation failed: boom"
        );
        assert_eq!(
            En.schema_serialization_error("hydro.schema.json", "bad value"),
            "serialization error for schema hydro.schema.json: bad value"
        );
    }
}
