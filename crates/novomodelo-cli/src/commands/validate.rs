//! `novomodelo validate <CASE_DIR>` subcommand.
//!
//! Runs the six-layer validation pipeline followed by the pre-solver
//! preparation phases and prints a structured diagnostic report to stdout —
//! or, with `--json`, a single machine-readable JSON object: the boundary
//! reconciliation outcome on success, or an `error` object naming the first
//! failing phase. Stdout under `--json` is always one such object or empty,
//! never human report text. No banner or progress bar — the output is the
//! deliverable.
//!
//! ## Validation contract
//!
//! If `novomodelo validate <CASE_DIR>` exits 0, then `novomodelo run <CASE_DIR>` will not
//! fail in any phase before the solver begins iterating. After the case loads and
//! `config.json` parses, every pre-solver check runs through
//! [`novomodelo_sddp::validate_phases::validate_study`], the pipeline `novomodelo.io.validate`
//! shares: it builds the study with the constructor `novomodelo run` uses, checks the
//! warm-start, resume or simulation-only policy the run would load, and, when
//! `config.policy.boundary` is configured and the run trains, reconciles the
//! boundary policy against its terminal manifest, without solving. A failure exits
//! by its
//! [`novomodelo_sddp::ErrorClass`].

use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use clap::Args;
use console::{Term, style};
use novomodelo_core::Hydro;
use novomodelo_io::{ConstraintReason, LoadError, ReportEntry, validate_case_with_artifacts};
use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadKind;
use novomodelo_sddp::validate_phases::{
    PhaseFailure, PolicyLoadFailure, PolicyLoadSummary, StudyWarning, ValidateFailure,
    ValidateRequest, prep_phase_metadata, validate_study,
};
use novomodelo_sddp::{BoundaryReconciliation, BoundaryReconciliationReport, ErrorClass};
use serde::Serialize;

use crate::commands::resolve_output_dir;
use crate::error::CliError;
use crate::i18n::en::En;
use crate::i18n::{
    Active as T, CommandText, DiagnosticText, ErrorText, HelpText, PayloadText, SummaryText,
};

/// Arguments for the `novomodelo validate` subcommand.
#[derive(Debug, Args)]
#[command(
    disable_help_flag = true,
    next_help_heading = <T as HelpText>::OPTIONS_HEADING,
    help_template = crate::help::template()
)]
pub struct ValidateArgs {
    #[arg(
        help = <T as HelpText>::VALIDATE_CASE_DIR_HELP,
        help_heading = <T as HelpText>::ARGUMENTS_HEADING
    )]
    pub case_dir: PathBuf,

    #[arg(long, help = <T as HelpText>::VALIDATE_JSON_HELP)]
    pub json: bool,

    #[arg(long, value_name = "DIR", help = <T as HelpText>::VALIDATE_OUTPUT_HELP)]
    pub output: Option<PathBuf>,
}

/// Success outcome (`configured`/`boundary_date`/`report` populated, `error` None) and error outcome (`configured`/`boundary_date`/`report` None, `error` populated) never overlap.
#[derive(Debug, Serialize)]
struct ValidateBoundaryOutput {
    /// Whether `policy.boundary` is configured in this case's `config.json` and
    /// the run applies it, which only a run that trains does.
    configured: Option<bool>,
    /// The date the boundary pool was selected against, when `configured`
    /// is `Some(true)`.
    boundary_date: Option<NaiveDate>,
    /// The reconciliation report when `configured` is `Some(true)`.
    report: Option<BoundaryReconciliationReport>,
    /// The policy load `novomodelo run` would apply, present only when one is configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    policy_load: Option<PolicyLoadOutput>,
    /// The failing phase and message, populated only on an early abort.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<ValidateErrorOutput>,
}

#[derive(Debug, Serialize)]
struct PolicyLoadOutput {
    mode: &'static str,
    unused_stored_bases: usize,
}

/// Early-abort failure. `phase` is the stable kind string from [`novomodelo_sddp::validate_phases::PhaseFailure::kind`], [`novomodelo_sddp::validate_phases::PolicyLoadFailure::kind`] or [`LoadError::kind`] (same string programmatic callers filter on).
#[derive(Debug, Serialize)]
struct ValidateErrorOutput {
    phase: String,
    message: String,
}

impl ValidateBoundaryOutput {
    fn success(
        boundary: Option<&BoundaryReconciliation>,
        policy_load: Option<PolicyLoadSummary>,
    ) -> Self {
        Self {
            configured: Some(boundary.is_some()),
            boundary_date: boundary.map(|b| b.boundary_date),
            report: boundary.map(|b| b.cuts.report().clone()),
            policy_load: policy_load.map(|summary| PolicyLoadOutput {
                mode: match summary.load {
                    FullFcfLoadKind::WarmStart => "warm_start",
                    FullFcfLoadKind::Resume => "resume",
                    FullFcfLoadKind::SimulationOnly => "simulation_only",
                },
                unused_stored_bases: summary.unused_stored_bases,
            }),
            error: None,
        }
    }

    fn error(phase: &str, message: &str) -> Self {
        Self {
            configured: None,
            boundary_date: None,
            report: None,
            policy_load: None,
            error: Some(ValidateErrorOutput {
                phase: phase.to_string(),
                message: message.to_string(),
            }),
        }
    }
}

fn constraint_description_lines(
    description: &str,
    warning_count: usize,
    path: &Path,
) -> Vec<String> {
    let error_lines: Vec<&str> = description.lines().collect();
    let mut lines = vec![T.validation_header(error_lines.len(), warning_count, path.display())];
    for line in error_lines {
        lines.push(format!("{} {line}", style(T::ERROR_LABEL).red().bold()));
    }
    lines
}

fn format_constraint_description(
    term: &Term,
    description: &str,
    warning_count: usize,
    path: &Path,
) {
    for line in constraint_description_lines(description, warning_count, path) {
        let _ = term.write_line(&line);
    }
}

/// Formats validation warnings as report lines (empty when no warnings). The error count is always
/// zero here — [`validate_case_with_artifacts`] returns `Err` on any error.
fn report_lines(warnings: &[ReportEntry], case_dir: &Path) -> Vec<String> {
    if warnings.is_empty() {
        return Vec::new();
    }
    let mut lines = vec![T.validation_header(0, warnings.len(), case_dir.display())];
    for entry in warnings {
        let line = match &entry.diagnostic {
            Some(diagnostic) => entry.line_in(
                T.entity(entry.locator.as_ref(), entry.entity.as_deref())
                    .as_deref(),
                &T.diagnostic(diagnostic),
            ),
            None => entry.line(),
        };
        lines.push(format!(
            "{} {line}",
            style(T::WARNING_LABEL).yellow().bold()
        ));
    }
    lines
}

fn study_warning_entry(warning: &StudyWarning) -> ReportEntry {
    let message = match warning {
        StudyWarning::PolicyLoad { warning, .. } => T.policy_load_warning(warning),
        StudyWarning::InflowResidual(warning) => T.inflow_residual_warning(warning),
    };
    ReportEntry {
        message,
        ..warning.to_report_entry()
    }
}

fn prep_error_lines(report: &str, case_dir: &Path) -> Vec<String> {
    vec![
        T.validation_header(1, 0, case_dir.display()),
        format!("{} {report}", style(T::ERROR_LABEL).red().bold()),
    ]
}

fn print_prep_error(term: &Term, report: &str, case_dir: &Path) {
    for line in prep_error_lines(report, case_dir) {
        let _ = term.write_line(&line);
    }
}

/// The exit a failure takes, from its [`ErrorClass`]. `report` has already been
/// rendered, so a refusal of the case carries `already_rendered: true`; every
/// other class exits with `other`.
fn failure_cli_error(class: ErrorClass, report: String, other: CliError) -> CliError {
    match class {
        ErrorClass::InvalidInput | ErrorClass::IncompatiblePolicy => CliError::Validation {
            report,
            already_rendered: true,
        },
        ErrorClass::Io | ErrorClass::Solver | ErrorClass::Internal => other,
    }
}

/// The human report of a load failure, which follows the locale, and its `--json` message, which
/// stays library text.
fn load_failure_texts(err: &LoadError) -> (String, String) {
    (T.load_error(err), err.to_string())
}

/// The human report of a constraint violation, which follows the locale, and its `--json`
/// message, which stays library text.
fn constraint_failure_texts(reason: &ConstraintReason) -> (String, String) {
    (T.constraint_reason(reason), En.constraint_reason(reason))
}

/// The human report of a failed preparation phase, which follows the locale, and its `--json`
/// message, which stays library text.
fn phase_failure_texts(failure: &PhaseFailure) -> (String, String) {
    let file = prep_phase_metadata(failure.phase, &failure.error).1;
    (
        format!("{file}: {}", T.sddp_error(&failure.error)),
        failure.report(),
    )
}

/// The human report of a refused policy load, which follows the locale, and its `--json`
/// message, which stays library text.
fn policy_load_failure_texts(failure: &PolicyLoadFailure) -> (String, String) {
    (
        format!(
            "{}: {}",
            failure.policy_dir.display(),
            T.policy_load_error(&failure.error)
        ),
        failure.report(),
    )
}

/// Render a pre-solver failure (human, or the `--json` error object).
/// `stdout_sink` is `None` under `--json`, where the error object replaces the
/// human report.
fn render_failure(
    stdout_sink: Option<&Term>,
    json: bool,
    kind: &str,
    report: &str,
    json_message: &str,
    case_dir: &Path,
) -> Result<(), CliError> {
    if let Some(term) = stdout_sink {
        print_prep_error(term, report, case_dir);
    }
    emit_json_error(json, kind, json_message)
}

/// Serialize `output` as `novomodelo validate --json`'s single stdout JSON object.
/// Stdout carries exactly one JSON object and no human-readable text.
fn emit_validate_json(output: &ValidateBoundaryOutput) -> Result<(), CliError> {
    let json = serde_json::to_string_pretty(output).map_err(|e| CliError::Internal {
        message: T.validate_serialize_error(e),
    })?;
    println!("{json}");
    Ok(())
}

/// Emit `--json`'s error object ahead of the caller's own `CliError` return.
/// No-op when `json` is false.
fn emit_json_error(json: bool, kind: &str, message: &str) -> Result<(), CliError> {
    if json {
        emit_validate_json(&ValidateBoundaryOutput::error(kind, message))?;
    }
    Ok(())
}

/// Execute the `validate` subcommand, printing a structured diagnostic report
/// (with any pipeline warnings) to stdout. Honors the module's validation contract:
/// exit 0 implies `novomodelo run` will not fail before the solver begins iterating.
///
/// # Errors
///
/// Returns [`CliError::Validation`] when the case directory fails validation,
/// [`CliError::Io`] on filesystem errors, or [`CliError::Internal`] for
/// unexpected parse or schema failures.
pub fn execute(args: &ValidateArgs) -> Result<(), CliError> {
    let stdout = Term::stdout();
    let stdout_sink = (!args.json).then_some(&stdout);

    if !args.case_dir.exists() {
        return Err(CliError::Io {
            source: std::io::Error::new(
                std::io::ErrorKind::NotFound,
                T.case_dir_not_found(args.case_dir.display()),
            ),
            context: args.case_dir.display().to_string(),
        });
    }

    // Reuses the pre-parsed CaseArtifacts to avoid re-reading disk.
    let (loaded, report) = match validate_case_with_artifacts(&args.case_dir) {
        Ok(result) => result,
        Err(err) => {
            let kind = err.kind();
            let (report, message) = load_failure_texts(&err);
            match err {
                LoadError::IoError { path, source } => {
                    emit_json_error(args.json, kind, &message)?;
                    return Err(CliError::Io {
                        source,
                        context: path.display().to_string(),
                    });
                }
                LoadError::ConstraintError { reason } => {
                    let (localized, description) = constraint_failure_texts(&reason);
                    // Warnings are not available when errors abort the pipeline, so report 0.
                    if let Some(term) = stdout_sink {
                        format_constraint_description(term, &localized, 0, &args.case_dir);
                    }
                    emit_json_error(args.json, kind, &description)?;
                    return Err(CliError::Validation {
                        report: description,
                        already_rendered: true,
                    });
                }
                _ => {
                    emit_json_error(args.json, kind, &message)?;
                    return Err(CliError::Internal { message: report });
                }
            }
        }
    };

    let config_path = args.case_dir.join("config.json");
    let config = match novomodelo_io::parse_config(&config_path) {
        Ok(config) => config,
        Err(err) => {
            emit_json_error(args.json, err.kind(), &err.to_string())?;
            return Err(CliError::from(err));
        }
    };

    let validated = match validate_study(ValidateRequest {
        case_dir: &args.case_dir,
        config: &config,
        system: loaded.system,
        artifacts: loaded.artifacts,
        output_dir: &resolve_output_dir(&args.case_dir, args.output.as_deref()),
    }) {
        Ok(validated) => validated,
        Err(ValidateFailure::ConfigLoad(err)) => {
            let (report, json_message) = load_failure_texts(&err);
            render_failure(
                stdout_sink,
                args.json,
                err.kind(),
                &report,
                &json_message,
                &args.case_dir,
            )?;
            return Err(match err {
                LoadError::IoError { .. } => CliError::from(err),
                _ => CliError::Validation {
                    report,
                    already_rendered: true,
                },
            });
        }
        Err(ValidateFailure::Phase(failure)) => {
            let (report, json_message) = phase_failure_texts(&failure);
            render_failure(
                stdout_sink,
                args.json,
                failure.kind(),
                &report,
                &json_message,
                &args.case_dir,
            )?;
            return Err(failure_cli_error(
                failure.error.class(),
                report,
                CliError::from(failure.error),
            ));
        }
        Err(ValidateFailure::PolicyLoad(failure)) => {
            let (report, json_message) = policy_load_failure_texts(&failure);
            render_failure(
                stdout_sink,
                args.json,
                &failure.kind(),
                &report,
                &json_message,
                &args.case_dir,
            )?;
            return Err(failure_cli_error(
                failure.error.class(),
                report,
                CliError::from(*failure.error),
            ));
        }
    };

    if args.json {
        emit_validate_json(&ValidateBoundaryOutput::success(
            validated.boundary.as_ref(),
            validated.policy_load,
        ))?;
        return Ok(());
    }

    let system = &validated.system;
    let _ = stdout.write_line(&T.validate_valid_case(
        system.n_buses(),
        system.n_hydros(),
        system.n_thermals(),
        system.n_lines(),
    ));
    let warnings: Vec<ReportEntry> = report
        .warnings
        .into_iter()
        .chain(validated.warnings.iter().map(study_warning_entry))
        .collect();
    for line in report_lines(&warnings, &args.case_dir) {
        let _ = stdout.write_line(&line);
    }
    if let Some(boundary) = &validated.boundary {
        print_boundary_reconciliation(&stdout, boundary, system.hydros());
    }

    Ok(())
}

fn print_boundary_reconciliation(
    stdout: &Term,
    boundary: &BoundaryReconciliation,
    hydros: &[Hydro],
) {
    let _ = stdout.write_line(&T.validate_boundary_priced(
        boundary.boundary_date,
        boundary.cuts.len(),
        boundary.cuts.active_count(),
    ));
    let reconciliation = boundary.cuts.report();
    let _ = stdout.write_line(&boundary_reconciliation_line(reconciliation));
    if let Some(detail) = reconciliation.dropped_source_detail() {
        let _ = stdout.write_line(
            &style(T.validate_boundary_reconciliation(T.boundary_dropped_detail(&detail)))
                .yellow()
                .to_string(),
        );
    }
    if let Some(detail) = reconciliation.par_order_detail(hydros) {
        for line in T.par_order_detail(&detail) {
            let _ = stdout.write_line(&line);
        }
    }
    for line in reconciliation.detail_lines() {
        tracing::debug!("{line}");
    }
}

fn boundary_reconciliation_line(report: &BoundaryReconciliationReport) -> String {
    if !report.reconciled {
        return T.validate_boundary_reconciliation(T::VALIDATE_BOUNDARY_DIMENSION_ONLY);
    }
    let totals = report.tally_totals();
    T.validate_boundary_reconciliation(T.boundary_tally(
        totals.copy,
        totals.fan_out,
        totals.filled_from_storage,
        totals.default_zero,
    ))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use novomodelo_core::{EntityId, EntityLabel};
    use novomodelo_io::config::RawSamplingScheme;
    #[cfg(feature = "pt-br")]
    use novomodelo_io::generate_report;
    use novomodelo_io::schema_reason::config::ConfigReason;
    use novomodelo_io::validation::ValidationContext;
    use novomodelo_io::validation::diagnostic::{
        Diagnostic, ReferentialDiagnostic, StructuralDiagnostic,
    };
    use novomodelo_io::validation::referential::EntityLocator;
    use novomodelo_io::{ReportEntry, SchemaReason, ValidationReport};
    use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadError;
    use novomodelo_sddp::validate_phases::PrepPhase;
    use novomodelo_sddp::{ParOrderDifference, SddpError, ValidationReason};

    use super::*;
    use crate::golden::render_cases;

    fn make_report() -> ValidationReport {
        ValidationReport {
            error_count: 0,
            warning_count: 1,
            errors: Vec::new(),
            warnings: vec![ReportEntry {
                kind: "UnusedEntity".to_string(),
                file: "system/thermals.json".to_string(),
                entity: None,
                message: "thermal has zero capacity".to_string(),
                locator: None,
                diagnostic: None,
            }],
        }
    }

    #[test]
    fn phase_failure_exit_code_follows_the_error_class() {
        let stochastic = SddpError::Stochastic(novomodelo_stochastic::StochasticError::from(
            novomodelo_stochastic::InsufficientDataReason::Internal(
                "no valid historical windows found".to_owned(),
            ),
        ));
        let class = stochastic.class();
        let refusal = failure_cli_error(
            class,
            "scenarios/: refused".to_string(),
            CliError::from(stochastic),
        );
        assert!(matches!(
            refusal,
            CliError::Validation {
                already_rendered: true,
                ..
            }
        ));
        assert_eq!(refusal.exit_code(), 1);

        let unreadable = SddpError::Io(LoadError::IoError {
            path: PathBuf::from("scenarios/inflow_history.parquet"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        });
        let class = unreadable.class();
        let io = failure_cli_error(
            class,
            "scenarios/: not found".to_string(),
            CliError::from(unreadable),
        );
        assert_eq!(io.exit_code(), 2);
    }

    #[test]
    fn json_error_message_is_library_text() {
        let err = LoadError::IoError {
            path: PathBuf::from("system/buses.json"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        };
        let value =
            serde_json::to_value(ValidateBoundaryOutput::error(err.kind(), &err.to_string()))
                .unwrap();
        assert_eq!(value["error"]["phase"], err.kind());
        assert_eq!(value["error"]["message"], err.to_string());
    }

    #[test]
    fn config_load_failure_keeps_the_json_message_in_library_text() {
        let err = LoadError::SchemaError {
            path: PathBuf::from("output/policy"),
            field: "policy.path".to_string(),
            reason: SchemaReason::Config(ConfigReason::PolicyPathCoversOutputDir {
                value: "output".to_string(),
            }),
        };

        let (report, json_message) = load_failure_texts(&err);

        let value =
            serde_json::to_value(ValidateBoundaryOutput::error(err.kind(), &json_message)).unwrap();
        assert_eq!(value["error"]["message"], err.to_string());
        assert_eq!(report, T.load_error(&err));
    }

    #[test]
    fn phase_failure_keeps_the_json_message_in_library_text() {
        let failure = PhaseFailure {
            phase: PrepPhase::Config,
            error: SddpError::Validation(ValidationReason::Internal(
                "unsupported stopping rule".to_owned(),
            )),
        };

        let (report, json_message) = phase_failure_texts(&failure);

        assert_eq!(json_message, failure.report());
        #[cfg(not(feature = "pt-br"))]
        assert_eq!(report, failure.report());
        #[cfg(feature = "pt-br")]
        assert_ne!(report, failure.report());
    }

    #[test]
    fn policy_load_human_report_matches_json_in_english() {
        let failure = PolicyLoadFailure {
            load: FullFcfLoadKind::WarmStart,
            policy_dir: PathBuf::from("output/policy"),
            error: Box::new(FullFcfLoadError::MissingPolicyDirectory {
                kind: FullFcfLoadKind::WarmStart,
                path: PathBuf::from("output/policy"),
            }),
        };

        let (report, json_message) = policy_load_failure_texts(&failure);

        assert_eq!(json_message, failure.report());
        #[cfg(not(feature = "pt-br"))]
        assert_eq!(report, failure.report());
        #[cfg(feature = "pt-br")]
        assert_ne!(report, failure.report());
    }

    #[test]
    fn en_validate_messages_match_base_literals() {
        assert_eq!(
            En.validate_boundary_priced(NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(), 10, 4),
            "boundary policy priced at 2024-03-01: 10 cuts, 4 active"
        );
        assert_eq!(
            En.validate_serialize_error("boom"),
            "failed to serialize validate output: boom"
        );
    }

    #[test]
    fn format_report_contains_warning_label() {
        let path = PathBuf::from("/case/dir");
        let output = report_lines(&make_report().warnings, &path).join("\n");
        assert!(
            output.contains(T::WARNING_LABEL),
            "expected {:?} in output, got: {output}",
            T::WARNING_LABEL
        );
    }

    #[test]
    fn format_report_contains_file_path() {
        let path = PathBuf::from("/case/dir");
        let output = report_lines(&make_report().warnings, &path).join("\n");
        assert!(
            output.contains("system/thermals.json"),
            "expected file path in output, got: {output}"
        );
    }

    #[test]
    fn format_report_summary_header_present() {
        let path = PathBuf::from("/case/dir");
        let output = report_lines(&make_report().warnings, &path).join("\n");
        assert!(
            output.contains(&T.validation_header(0, 1, path.display())),
            "expected summary header with counts, got: {output}"
        );
    }

    fn constraint_error(ctx: ValidationContext) -> ConstraintReason {
        let Err(LoadError::ConstraintError { reason }) = ctx.into_result() else {
            unreachable!("an error finding fails the context");
        };
        reason
    }

    #[test]
    fn validate_renders_findings_through_the_catalog() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        let reason = constraint_error(ctx);
        let ConstraintReason::Findings(entries) = &reason else {
            unreachable!("an error finding yields the Findings reason");
        };

        let (rendered, message) = constraint_failure_texts(&reason);

        assert_eq!(message, reason.to_string());
        let expected: Vec<String> = entries
            .iter()
            .map(|entry| entry.line(T.diagnostic(entry.diagnostic())))
            .collect();
        assert_eq!(rendered.lines().collect::<Vec<_>>(), expected);
        #[cfg(not(feature = "pt-br"))]
        assert_eq!(
            rendered,
            entries
                .iter()
                .map(|entry| entry.line(entry.message()))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    #[test]
    fn validate_renders_every_constraint_reason_through_the_catalog() {
        for (name, reason) in ConstraintReason::samples() {
            let (report, message) = constraint_failure_texts(&reason);
            assert_eq!(report, T.constraint_reason(&reason), "{name}");
            assert_eq!(message, reason.to_string(), "{name}");
        }
    }

    #[test]
    fn validate_renders_the_entity_from_the_locator() {
        let location = EntityLocator::UnitGroup {
            hydro: EntityLabel::hydro("FURNAS", EntityId(5)),
            unit_group_id: 2,
        };
        let mut ctx = ValidationContext::new();
        ctx.record_at(
            "system/hydros.json",
            location.clone(),
            ReferentialDiagnostic::UndeclaredEntity {
                location,
                target_entity: "Bus",
                id: 42,
                field: "bus_id",
            },
        );
        let reason = constraint_error(ctx);
        let ConstraintReason::Findings(entries) = &reason else {
            unreachable!("an error finding yields the Findings reason");
        };
        let entry = &entries[0];

        let rendered = constraint_failure_texts(&reason).0;

        let entity = T.entity(entry.locator(), entry.entity.as_deref());
        assert_eq!(
            rendered,
            entry.line_at(entity.as_deref(), T.diagnostic(entry.diagnostic()))
        );
        assert_eq!(
            entry.entity.as_deref(),
            Some(r#"Hydro "FURNAS" (id=5) unit group 2"#)
        );
        #[cfg(not(feature = "pt-br"))]
        {
            assert_eq!(rendered, entry.line(entry.message()));
            assert_eq!(
                entity.as_deref(),
                Some(r#"Hydro "FURNAS" (id=5) unit group 2"#)
            );
        }
        #[cfg(feature = "pt-br")]
        assert_eq!(
            entity.as_deref(),
            Some(r#"grupo de unidades geradoras 2 da UHE "FURNAS" (id=5)"#)
        );

        assert_eq!(T.entity(None, Some("x")), Some("x".to_owned()));
        assert_eq!(T.entity(None, None), None);
    }

    #[test]
    fn report_lines_render_warnings_through_the_catalog() {
        let diagnostic = Diagnostic::from(ReferentialDiagnostic::UndeclaredStubContract {
            constraint_id: 1,
            term_index: 0,
            contract_id: 3,
        });
        let locator = EntityLocator::ConstraintTerm {
            constraint_id: 1,
            term_index: 0,
        };
        let warning = ReportEntry {
            kind: "UnusedEntity".to_string(),
            file: "constraints/generic_constraints.json".to_string(),
            entity: Some("GenericConstraint 1 term[0]".to_string()),
            message: diagnostic.to_string(),
            locator: Some(locator.clone()),
            diagnostic: Some(diagnostic.clone()),
        };

        let lines = report_lines(&[warning], Path::new("/case/dir"));

        let entity = T.entity(Some(&locator), Some("GenericConstraint 1 term[0]"));
        let expected = format!(
            "{} constraints/generic_constraints.json ({}): {}",
            style(T::WARNING_LABEL).yellow().bold(),
            entity.unwrap(),
            T.diagnostic(&diagnostic)
        );
        assert_eq!(lines[1], expected);
    }

    #[cfg(feature = "pt-br")]
    #[test]
    fn report_lines_render_the_warning_locator() {
        let mut ctx = ValidationContext::new();
        ctx.record_at(
            "system/hydros.json",
            EntityLocator::Entity {
                entity_type: "Hydro",
                id: 0,
            },
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
            },
        );

        let report = generate_report(&ctx);
        let lines = report_lines(&report.warnings, Path::new("/case/dir"));

        assert!(
            lines[1].contains("(UHE 0)") && !lines[1].contains("Hydro 0"),
            "{}",
            lines[1]
        );
    }

    fn boundary_envelope(report: BoundaryReconciliationReport) -> serde_json::Value {
        serde_json::to_value(ValidateBoundaryOutput {
            configured: Some(true),
            boundary_date: None,
            report: Some(report),
            policy_load: None,
            error: None,
        })
        .unwrap()
    }

    #[test]
    fn validate_json_envelope_carries_par_order_differences_and_destination_inflow_scheme() {
        let difference = |hydro_id, season, source_order, destination_order| ParOrderDifference {
            hydro_id,
            season,
            source_order,
            destination_order,
        };
        let value = boundary_envelope(BoundaryReconciliationReport {
            par_order_differences: vec![difference(1, 0, 4, 2), difference(3, 1, 3, 1)],
            destination_inflow_scheme: Some(RawSamplingScheme::External),
            ..BoundaryReconciliationReport::default()
        });

        let entries = value["report"]["par_order_differences"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["hydro_id"], 1);
        assert_eq!(entries[1]["hydro_id"], 3);
        for entry in entries {
            let mut keys: Vec<&str> = entry
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                ["destination_order", "hydro_id", "season", "source_order"]
            );
        }
        assert_eq!(value["report"]["destination_inflow_scheme"], "external");

        let default = boundary_envelope(BoundaryReconciliationReport::default());
        assert_eq!(
            default["report"]["par_order_differences"],
            serde_json::json!([])
        );
        assert_eq!(
            default["report"]
                .as_object()
                .unwrap()
                .get("destination_inflow_scheme"),
            Some(&serde_json::Value::Null)
        );
    }

    #[test]
    fn report_lines_leave_out_an_entity_the_message_cites() {
        let label = r#"Hydro "FURNAS" (id=6)"#;
        let warning = ReportEntry {
            kind: "ModelQuality".to_string(),
            file: "system/hydros.json".to_string(),
            entity: Some(label.to_string()),
            message: format!("{label}: max_storage_hm3 is 0"),
            locator: None,
            diagnostic: None,
        };

        let lines = report_lines(&[warning], Path::new("/case/dir"));

        assert_eq!(
            lines[1],
            format!(
                "{} system/hydros.json: {label}: max_storage_hm3 is 0",
                style(T::WARNING_LABEL).yellow().bold()
            )
        );
    }

    #[test]
    fn report_lines_entity_present_renders_file_and_entity() {
        let report = ValidationReport {
            error_count: 0,
            warning_count: 1,
            errors: Vec::new(),
            warnings: vec![ReportEntry {
                kind: "UnusedEntity".to_string(),
                file: "system/buses.json".to_string(),
                entity: Some("bus_01".to_string()),
                message: "bus is unreferenced".to_string(),
                locator: None,
                diagnostic: None,
            }],
        };
        let output = report_lines(&report.warnings, &PathBuf::from("/case/dir")).join("\n");
        assert!(
            output.contains("system/buses.json (bus_01)"),
            "entity-present location must render 'file (entity)', got: {output}"
        );
    }

    #[test]
    fn golden_validate_report_lines() {
        let case_dir = Path::new("/case/dir");
        let warning = |file: &str, entity: Option<&str>, message: &str| ReportEntry {
            kind: "UnusedEntity".to_string(),
            file: file.to_string(),
            entity: entity.map(str::to_string),
            message: message.to_string(),
            locator: None,
            diagnostic: None,
        };
        let cases = [
            ("empty", report_lines(&[], case_dir)),
            (
                "one-warning-with-entity",
                report_lines(
                    &[warning(
                        "system/buses.json",
                        Some("bus_01"),
                        "bus is unreferenced",
                    )],
                    case_dir,
                ),
            ),
            (
                "two-warnings-without-entity",
                report_lines(
                    &[
                        warning("system/thermals.json", None, "thermal has zero capacity"),
                        warning("system/hydros.json", None, "hydro has no downstream"),
                    ],
                    case_dir,
                ),
            ),
        ];
        crate::golden::assert_golden("unit/validate-report-lines.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_validate_constraint_lines() {
        let case_dir = Path::new("/case/dir");
        let cases = [
            (
                "one-error-no-warnings",
                constraint_description_lines("thermal 'T1' has negative capacity", 0, case_dir),
            ),
            (
                "two-errors-three-warnings",
                constraint_description_lines(
                    "bus 'B1' has no deficit segments\nhydro 'H1' references unknown bus 'B9'",
                    3,
                    case_dir,
                ),
            ),
        ];
        crate::golden::assert_golden("unit/validate-constraint-lines.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_validate_prep_error_lines() {
        let cases = [(
            "report",
            prep_error_lines(
                "scenarios/inflow_seasonal_stats.parquet: file not found",
                Path::new("/case/dir"),
            ),
        )];
        crate::golden::assert_golden("unit/validate-prep-error-lines.txt", &render_cases(&cases));
    }

    #[cfg(not(feature = "pt-br"))]
    #[test]
    fn english_boundary_reconciliation_line_matches_the_library_summary_line() {
        let reconciled = BoundaryReconciliationReport {
            reconciled: true,
            storage: novomodelo_sddp::FamilyTally {
                copy: 2184,
                fan_out: 7,
                filled_from_storage: 3,
                default_zero: 5,
                dropped_source: 2,
                ..novomodelo_sddp::FamilyTally::default()
            },
            ..BoundaryReconciliationReport::default()
        };
        for report in [BoundaryReconciliationReport::default(), reconciled] {
            assert_eq!(
                super::boundary_reconciliation_line(&report),
                report.summary_line()
            );
        }
    }
}
