//! `novomodelo init --template <NAME> <DIRECTORY>` subcommand.
//!
//! Scaffolds a new case directory from an embedded template. `--list` prints the
//! available templates to stdout; the summary and banner go to stderr.

use std::path::PathBuf;

use clap::Args;
use console::{Term, style};

use crate::banner::print_banner;
use crate::error::CliError;
use crate::i18n::{Active as T, CommandText, ErrorText};
use crate::templates;

/// Arguments for the `novomodelo init` subcommand.
#[derive(Debug, Args)]
#[command(
    about = "Scaffold a new case directory from an embedded template",
    long_about = "Scaffold a new case directory from an embedded template.\n\n\
        Use --list to see all available templates, or --template <NAME> <DIRECTORY> \
        to create a new case directory from a template."
)]
pub struct InitArgs {
    /// Template name to scaffold (e.g. `1dtoy`).
    #[arg(
        long,
        value_name = "NAME",
        required_unless_present = "list",
        conflicts_with = "list"
    )]
    pub template: Option<String>,

    /// List all available templates and exit.
    #[arg(long, conflicts_with = "template")]
    pub list: bool,

    /// Overwrite existing files in the target directory.
    #[arg(long)]
    pub force: bool,

    /// Target directory where template files will be written.
    #[arg(required_unless_present = "list", conflicts_with = "list")]
    pub directory: Option<PathBuf>,
}

/// Execute the `init` subcommand.
///
/// # Errors
///
/// Returns [`CliError::Validation`] when the template name is not found.
/// Returns [`CliError::Io`] when the target directory is non-empty and
/// `--force` is not set, or when a write operation fails.
#[allow(clippy::needless_pass_by_value)]
pub fn execute(args: InitArgs) -> Result<(), CliError> {
    if args.list {
        let stdout = Term::stdout();
        for tmpl in templates::available_templates() {
            let _ = stdout.write_line(&format!("{:<16}  {}", tmpl.name, tmpl.description));
        }
        return Ok(());
    }

    let template_name = args.template.ok_or_else(|| CliError::Internal {
        message: T::INIT_TEMPLATE_ARG_MISSING.to_string(),
    })?;
    let directory = args.directory.ok_or_else(|| CliError::Internal {
        message: T::INIT_DIRECTORY_ARG_MISSING.to_string(),
    })?;

    execute_scaffold(&template_name, &directory, args.force)
}

fn execute_scaffold(
    template_name: &str,
    directory: &std::path::Path,
    force: bool,
) -> Result<(), CliError> {
    let stderr = Term::stderr();

    let template = templates::find_template(template_name).ok_or_else(|| {
        let available: Vec<&str> = templates::available_templates()
            .iter()
            .map(|t| t.name)
            .collect();
        CliError::Validation {
            report: T.init_unknown_template(template_name, available.join(", ")),
            // Nothing rendered yet, so the caller still owns the stderr render + hint.
            already_rendered: false,
        }
    })?;

    if directory.exists() {
        let is_nonempty = directory.read_dir().is_ok_and(|mut d| d.next().is_some());

        if is_nonempty && !force {
            return Err(CliError::Io {
                source: std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    T.init_directory_not_empty(directory.display()),
                ),
                context: T.init_directory_not_empty_context(directory.display()),
            });
        }
    }

    std::fs::create_dir_all(directory).map_err(|source| CliError::Io {
        source,
        context: T.init_creating_directory(directory.display()),
    })?;

    for file in template.files {
        let dest = directory.join(file.relative_path);

        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|source| CliError::Io {
                source,
                context: T.init_creating_directory(parent.display()),
            })?;
        }

        let is_json = std::path::Path::new(file.relative_path)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        let pinned;
        let content: &[u8] = match std::str::from_utf8(file.content) {
            Ok(text) if is_json => {
                pinned = pin_schema_urls(text);
                pinned.as_bytes()
            }
            _ => file.content,
        };
        std::fs::write(&dest, content).map_err(|source| CliError::Io {
            source,
            context: dest.display().to_string(),
        })?;
    }

    print_banner(&stderr);
    print_summary(&stderr, template, directory);

    Ok(())
}

/// Rewrite a template's floating `$schema` URLs (`refs/heads/main`) to this
/// binary's own release tag, so a scaffolded case's editor completion and
/// validation match the `novomodelo` version that will consume it rather than
/// whatever `main` has since become.
fn pin_schema_urls(content: &str) -> String {
    content.replace(
        "/ons-ccee-epe/novomodelo/refs/heads/main/schemas/",
        concat!(
            "/ons-ccee-epe/novomodelo/refs/tags/v",
            env!("CARGO_PKG_VERSION"),
            "/schemas/"
        ),
    )
}

fn init_summary_lines(template: &templates::Template, directory: &std::path::Path) -> Vec<String> {
    let check = style("✔").green().bold();
    let dim_arrow = style("->").yellow();

    let mut lines = vec![
        T.init_created(
            style(directory.display().to_string()).bold(),
            style(template.name).cyan(),
        ),
        String::new(),
    ];

    for file in template.files {
        lines.push(format!(
            "  {} {}  {}",
            check,
            style(file.relative_path).bold(),
            style(file.description).dim()
        ));
    }

    lines.push(String::new());
    lines.push(T::INIT_NEXT_STEPS.to_string());
    lines.push(format!(
        "  {} novomodelo validate {}",
        dim_arrow,
        directory.display()
    ));
    lines.push(format!(
        "  {} novomodelo run {} --output {}/results",
        dim_arrow,
        directory.display(),
        directory.display()
    ));
    lines
}

fn print_summary(stderr: &Term, template: &templates::Template, directory: &std::path::Path) {
    for line in init_summary_lines(template, directory) {
        let _ = stderr.write_line(&line);
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::i18n::en::En;

    #[test]
    fn en_init_error_messages_match_base_literals() {
        assert_eq!(
            En::INIT_TEMPLATE_ARG_MISSING,
            "template argument missing despite clap contract"
        );
        assert_eq!(
            En::INIT_DIRECTORY_ARG_MISSING,
            "directory argument missing despite clap contract"
        );
        assert_eq!(
            En.init_unknown_template("bogus", "1dtoy, other"),
            "unknown template 'bogus'. Available templates: 1dtoy, other"
        );
        assert_eq!(
            En.init_directory_not_empty("case"),
            "directory 'case' already exists and is not empty"
        );
        assert_eq!(
            En.init_directory_not_empty_context("case"),
            "use --force to overwrite existing files in 'case'"
        );
        assert_eq!(
            En.init_creating_directory("case"),
            "creating directory 'case'"
        );
    }

    #[test]
    fn test_init_list_prints_template_names() {
        let templates = templates::available_templates();
        let names: Vec<&str> = templates.iter().map(|t| t.name).collect();
        assert!(names.contains(&"1dtoy"));
    }

    #[test]
    fn test_init_list_execute_returns_ok() {
        let args = InitArgs {
            template: None,
            list: true,
            force: false,
            directory: None,
        };
        assert!(execute(args).is_ok());
    }

    #[test]
    fn test_init_unknown_template_returns_validation_error() {
        let tmp = TempDir::new().unwrap();
        let args = InitArgs {
            template: Some("bogus_template_xyz".to_string()),
            list: false,
            force: false,
            directory: Some(tmp.path().to_path_buf()),
        };
        let Err(CliError::Validation { report, .. }) = execute(args) else {
            panic!("expected CliError::Validation");
        };
        assert!(report.contains("bogus_template_xyz"));
        assert!(report.contains("1dtoy"));
    }

    #[test]
    fn test_init_creates_directory_and_files() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("new_case");
        let args = InitArgs {
            template: Some("1dtoy".to_string()),
            list: false,
            force: false,
            directory: Some(target.clone()),
        };

        assert!(execute(args).is_ok());

        assert!(target.exists());
        assert!(target.is_dir());

        assert!(target.join("config.json").exists());
        assert!(target.join("system").join("hydros.json").exists());
        assert!(
            target
                .join("scenarios")
                .join("inflow_seasonal_stats.parquet")
                .exists()
        );

        let template = templates::find_template("1dtoy").unwrap();
        for file in template.files {
            let dest = target.join(file.relative_path);
            assert!(dest.exists());
        }
    }

    #[test]
    fn test_init_config_json_contains_schema_url() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("schema_case");
        let args = InitArgs {
            template: Some("1dtoy".to_string()),
            list: false,
            force: false,
            directory: Some(target.clone()),
        };
        assert!(execute(args).is_ok());

        let config_content = std::fs::read_to_string(target.join("config.json")).unwrap();
        let expected = format!(
            "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/tags/v{}/schemas/config.schema.json",
            env!("CARGO_PKG_VERSION")
        );
        assert!(
            config_content.contains(&expected),
            "generated config.json must contain the version-pinned $schema URL '{expected}'"
        );
        assert!(
            !config_content.contains("refs/heads/main"),
            "generated config.json must not keep the floating main $schema URL"
        );
    }

    #[test]
    fn test_init_system_json_files_contain_schema_urls() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("schema_system_case");
        let args = InitArgs {
            template: Some("1dtoy".to_string()),
            list: false,
            force: false,
            directory: Some(target.clone()),
        };
        assert!(execute(args).is_ok());

        let base = concat!(
            "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/tags/v",
            env!("CARGO_PKG_VERSION"),
            "/schemas/"
        );

        let checks: &[(&str, &str)] = &[
            ("system/buses.json", "buses.schema.json"),
            ("system/hydros.json", "hydros.schema.json"),
            ("system/thermals.json", "thermals.schema.json"),
            ("system/lines.json", "lines.schema.json"),
            ("stages.json", "stages.schema.json"),
            ("penalties.json", "penalties.schema.json"),
        ];

        for (file, schema_suffix) in checks {
            let content = std::fs::read_to_string(target.join(file)).unwrap();
            let expected_url = format!("{base}{schema_suffix}");
            assert!(
                content.contains(&expected_url),
                "generated {file} must contain the $schema URL '{expected_url}'"
            );
        }
    }

    #[test]
    fn test_init_existing_non_empty_dir_without_force_returns_io_error() {
        let tmp = TempDir::new().unwrap();
        std::fs::write(tmp.path().join("existing.txt"), b"some content").unwrap();

        let args = InitArgs {
            template: Some("1dtoy".to_string()),
            list: false,
            force: false,
            directory: Some(tmp.path().to_path_buf()),
        };

        let Err(CliError::Io { context, .. }) = execute(args) else {
            panic!("expected CliError::Io");
        };
        assert!(context.contains("--force"));
    }

    #[test]
    fn test_init_existing_non_empty_dir_with_force_succeeds() {
        let tmp = TempDir::new().unwrap();
        let pre_existing = tmp.path().join("existing.txt");
        std::fs::write(&pre_existing, b"some content").unwrap();

        let args = InitArgs {
            template: Some("1dtoy".to_string()),
            list: false,
            force: true,
            directory: Some(tmp.path().to_path_buf()),
        };

        assert!(execute(args).is_ok());
        assert!(pre_existing.exists());
        assert!(tmp.path().join("config.json").exists());
    }

    #[test]
    fn golden_init_summary_lines() {
        let template = templates::find_template("1dtoy").unwrap();
        let lines = init_summary_lines(template, std::path::Path::new("case"));
        let text = format!("# case: 1dtoy\n{}", lines.join("\n"));
        let text = format!("{}\n", console::strip_ansi_codes(&text));
        crate::golden::assert_golden("unit/init-summary-lines.txt", &text);
    }
}
