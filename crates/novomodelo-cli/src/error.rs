//! CLI error type with exit code mapping and terminal formatting.
//!
//! [`CliError`] is the single error type returned by all subcommand functions;
//! [`ExitCode`] owns every process exit code.

use console::Term;

use novomodelo_comm::BackendError;
use novomodelo_io::LoadError;
use novomodelo_io::OutputError;
use novomodelo_io::StatisticsError;
use novomodelo_io::StatisticsErrorClass;
use novomodelo_sddp::ErrorClass;
use novomodelo_sddp::ForwardPassExportError;
use novomodelo_sddp::SddpError;
use novomodelo_sddp::SddpError::BasisShapeMismatch;
use novomodelo_sddp::SddpError::CheckpointWrite;
use novomodelo_sddp::SddpError::Communication;
use novomodelo_sddp::SddpError::ForwardPassExport;
use novomodelo_sddp::SddpError::Infeasible;
use novomodelo_sddp::SddpError::Io;
use novomodelo_sddp::SddpError::LpIndexOverflow;
use novomodelo_sddp::SddpError::NonFiniteGenericConstraint;
use novomodelo_sddp::SddpError::PeerFailed;
use novomodelo_sddp::SddpError::PolicySoftwareMismatch;
use novomodelo_sddp::SddpError::Simulation;
use novomodelo_sddp::SddpError::Solver;
use novomodelo_sddp::SddpError::Stochastic;
use novomodelo_sddp::SddpError::UnresolvedGenericCapacity;
use novomodelo_sddp::SddpError::Validation;
use novomodelo_sddp::SddpError::WireVersionMismatch;
use novomodelo_sddp::SimulationError;
use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadError;

use std::io::Error;

use crate::i18n::{Active as T, ErrorText, PayloadText};

/// Every way a command ends, with the code the process exits with. The exit
/// code table of the crate README lists the same codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCode {
    /// The command completed without errors.
    Success,
    /// [`CliError::Validation`].
    Validation,
    /// [`CliError::Io`].
    Io,
    /// [`CliError::Solver`].
    Solver,
    /// [`CliError::Internal`].
    Internal,
    /// A signal stopped `novomodelo run` at an iteration boundary.
    StoppedOnRequest,
    /// A panic: the code Rust exits a panicking process with, and the one a
    /// panicking rank aborts an MPI job with.
    Panic,
}

impl ExitCode {
    const ALL: [Self; 7] = [
        Self::Success,
        Self::Validation,
        Self::Io,
        Self::Solver,
        Self::Internal,
        Self::StoppedOnRequest,
        Self::Panic,
    ];

    /// The process exit code.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Success => 0,
            Self::Validation => 1,
            Self::Io => 2,
            Self::Solver => 3,
            Self::Internal => 4,
            Self::StoppedOnRequest => 5,
            Self::Panic => 101,
        }
    }

    fn from_code(code: i32) -> Option<Self> {
        Self::ALL.into_iter().find(|exit| exit.code() == code)
    }
}

/// Errors that can occur during CLI command execution.
///
/// Each variant maps to an [`ExitCode`].
///
/// # Examples
///
/// ```ignore
/// use novomodelo_cli::error::CliError;
///
/// let err = CliError::Validation {
///     report: "constraint violation: hydro cascade contains a cycle".to_string(),
///     already_rendered: false,
/// };
/// assert_eq!(err.exit_code(), 1);
/// assert!(!err.to_string().is_empty());
/// ```
#[derive(Debug, thiserror::Error)]
pub enum CliError {
    /// Case directory failed the validation pipeline (exit code 1).
    #[error("validation error: {report}")]
    Validation {
        /// Validation failure summary.
        report: String,
        /// `true` when the originating subcommand already printed `report` to
        /// stdout (the `validate` subcommand): [`CliError::format_error`] then
        /// suppresses the stderr re-print and the hint so the report surfaces
        /// once and the hint never points back at the command just run. `false`
        /// elsewhere, where the stderr render is the only surfacing.
        already_rendered: bool,
    },

    /// Filesystem I/O error (exit code 2).
    #[error("I/O error in {context}: {source}")]
    Io {
        /// Underlying I/O error.
        source: Error,
        /// Path or operation description that provides context for the failure.
        context: String,
    },

    /// LP solver error during training or simulation (exit code 3).
    #[error("solver error: {message}")]
    Solver {
        /// Solver failure description.
        message: String,
    },

    /// Internal or communication error (exit code 4).
    ///
    /// A software or environment problem rather than a user error.
    #[error("internal error: {message}")]
    Internal {
        /// Internal failure description.
        message: String,
    },
}

impl CliError {
    /// Return the process exit code for this error.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use novomodelo_cli::error::CliError;
    ///
    /// assert_eq!(
    ///     CliError::Validation { report: "bad".to_string(), already_rendered: false }.exit_code(),
    ///     1
    /// );
    /// assert_eq!(CliError::Solver { message: "infeasible".to_string() }.exit_code(), 3);
    /// ```
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Validation { .. } => ExitCode::Validation,
            Self::Io { .. } => ExitCode::Io,
            Self::Solver { .. } => ExitCode::Solver,
            Self::Internal { .. } => ExitCode::Internal,
        }
        .code()
    }

    /// The error a rank returns for a failure code agreed from rank 0's writes;
    /// the inverse of [`CliError::exit_code`], so every rank exits with that code.
    pub(crate) fn for_peer_failure(exit_code: i32) -> Self {
        Self::peer_failure_with(exit_code, T::PEER_FAILURE_MESSAGE, T::PEER_FAILURE_CONTEXT)
    }

    /// [`CliError::for_peer_failure`] for a rank that did not fail itself while
    /// another rank failed the simulation.
    pub(crate) fn for_simulation_peer_failure(exit_code: i32) -> Self {
        Self::peer_failure_with(exit_code, T::SIMULATION_PEER_FAILED, T::PEER_RANK_CONTEXT)
    }

    /// [`CliError::for_peer_failure`] for a rank that did not fail itself while
    /// another rank failed to load the case or the policy.
    pub(crate) fn for_setup_peer_failure(exit_code: i32) -> Self {
        Self::peer_failure_with(exit_code, T::SETUP_PEER_FAILED, T::PEER_RANK_CONTEXT)
    }

    /// [`CliError::for_peer_failure`] for a rank whose peer, rank 0, failed the
    /// pre-training exports.
    pub(crate) fn for_pre_training_peer_failure(exit_code: i32) -> Self {
        Self::peer_failure_with(
            exit_code,
            T::PRE_TRAINING_EXPORT_FAILED,
            T::PEER_FAILURE_CONTEXT,
        )
    }

    fn peer_failure_with(exit_code: i32, message: &'static str, context: &'static str) -> Self {
        match ExitCode::from_code(exit_code) {
            Some(ExitCode::Validation) => Self::Validation {
                report: message.to_string(),
                already_rendered: false,
            },
            Some(ExitCode::Io) => Self::Io {
                source: Error::other(message),
                context: context.into(),
            },
            Some(ExitCode::Solver) => Self::Solver {
                message: message.to_string(),
            },
            _ => Self::Internal {
                message: message.to_string(),
            },
        }
    }

    /// Keeps the exit code [`CliError::from`] gives `err`, so a case file only a
    /// non-root rank lacks exits as it does when every rank lacks it.
    pub(crate) fn for_non_root_hydro_preprocessing(err: SddpError) -> Self {
        Self::from(err).map_text(|text| T.non_root_hydro_preprocessing_error(text))
    }

    fn prefixed(self, prefix: &str) -> Self {
        self.map_text(|text| format!("{prefix}: {text}"))
    }

    fn map_text(self, wrap: impl Fn(String) -> String) -> Self {
        match self {
            Self::Validation {
                report,
                already_rendered,
            } => Self::Validation {
                report: wrap(report),
                already_rendered,
            },
            Self::Io { source, context } => Self::Io {
                source,
                context: wrap(context),
            },
            Self::Solver { message } => Self::Solver {
                message: wrap(message),
            },
            Self::Internal { message } => Self::Internal {
                message: wrap(message),
            },
        }
    }

    fn validation_lines(report: &str, already_rendered: bool) -> Vec<String> {
        if already_rendered {
            return Vec::new();
        }
        let label = console::style(T::ERROR_LABEL).red().bold();
        let hint_arrow = console::style("->").yellow();
        vec![
            format!("{label} {report}"),
            format!("  {hint_arrow} {}", T::VALIDATE_HINT),
        ]
    }

    /// Print a structured, colored diagnostic to `stderr`.
    ///
    /// # Examples
    ///
    /// ```ignore
    /// use novomodelo_cli::error::CliError;
    /// use console::Term;
    ///
    /// let err = CliError::Solver { message: "LP infeasible at stage 12".to_string() };
    /// let stderr = Term::stderr();
    /// err.format_error(&stderr);
    /// ```
    pub fn format_error(&self, stderr: &Term) {
        for line in self.error_lines() {
            let _ = stderr.write_line(&line);
        }
    }

    pub(crate) fn error_lines(&self) -> Vec<String> {
        let label = console::style(T::ERROR_LABEL).red().bold();
        let hint_arrow = console::style("->").yellow();

        match self {
            Self::Validation {
                report,
                already_rendered,
            } => Self::validation_lines(report, *already_rendered),
            Self::Io { source, context } => vec![
                format!("{label} {}", T.io_error(context, source)),
                format!("  {hint_arrow} {}", T::IO_HINT),
            ],
            Self::Solver { message } => vec![
                format!("{label} {message}"),
                format!("  {hint_arrow} {}", T::SOLVER_HINT),
                format!("  {hint_arrow} {}", T::VALIDATE_HINT),
            ],
            Self::Internal { message } => vec![
                format!("{label} {message}"),
                format!("  {hint_arrow} {}", T::INTERNAL_HINT),
                format!("  {hint_arrow} {}", T::REPORT_HINT),
            ],
        }
    }
}

impl From<novomodelo_io::LoadError> for CliError {
    fn from(err: LoadError) -> Self {
        match err {
            LoadError::IoError { path, source } => Self::Io {
                source,
                context: path.display().to_string(),
            },
            other => Self::Validation {
                report: T.load_error(&other),
                already_rendered: false,
            },
        }
    }
}

impl From<novomodelo_io::OutputError> for CliError {
    fn from(err: OutputError) -> Self {
        match err {
            OutputError::IoError { path, source } => Self::Io {
                source,
                context: path.display().to_string(),
            },
            refusal @ OutputError::ForeignEntry { .. } => Self::Validation {
                report: T.output_error(&refusal),
                already_rendered: false,
            },
            other => Self::Internal {
                message: T.output_error(&other),
            },
        }
    }
}

impl From<StatisticsError> for CliError {
    fn from(err: StatisticsError) -> Self {
        match (err.class(), err) {
            (
                StatisticsErrorClass::Io,
                StatisticsError::Io { path, source }
                | StatisticsError::Write(OutputError::IoError { path, source }),
            ) => Self::Io {
                source,
                context: path.display().to_string(),
            },
            (_, other) => Self::Internal {
                message: T.statistics_error(&other),
            },
        }
    }
}

impl From<novomodelo_comm::BackendError> for CliError {
    fn from(err: BackendError) -> Self {
        Self::Internal {
            message: T.backend_error(&err),
        }
    }
}

impl From<novomodelo_sddp::SddpError> for CliError {
    fn from(err: SddpError) -> Self {
        let class = err.class();
        let message = match err {
            Io(load_err) => return Self::from(load_err),
            CheckpointWrite { iteration, source } => {
                return Self::from(source).prefixed(&T.checkpoint_write_prefix(iteration));
            }
            ForwardPassExport(ForwardPassExportError::WriteFailed { iteration, source }) => {
                return Self::from(source).prefixed(&T.forward_pass_export_write_prefix(iteration));
            }
            Infeasible {
                stage,
                iteration,
                scenario,
            } => T.lp_infeasible(stage, iteration, scenario),
            Solver(solver_err) => solver_err.to_string(),
            Communication(comm_err) => T.comm_error(&comm_err),
            Validation(reason) => T.validation_reason(&reason),
            Simulation(sim) => T.simulation_error(&sim),
            other @ (Stochastic(_)
            | BasisShapeMismatch { .. }
            | WireVersionMismatch { .. }
            | PolicySoftwareMismatch { .. }
            | LpIndexOverflow { .. }
            | PeerFailed { .. }
            | NonFiniteGenericConstraint { .. }
            | UnresolvedGenericCapacity { .. }
            | ForwardPassExport(_)) => T.sddp_error(&other),
        };
        match class {
            ErrorClass::InvalidInput | ErrorClass::IncompatiblePolicy => Self::Validation {
                report: message,
                already_rendered: false,
            },
            ErrorClass::Solver => Self::Solver { message },
            ErrorClass::Io | ErrorClass::Internal => Self::Internal { message },
        }
    }
}

impl From<FullFcfLoadError> for CliError {
    fn from(err: FullFcfLoadError) -> Self {
        let class = err.class();
        let message = match err {
            FullFcfLoadError::Refused(inner)
            | FullFcfLoadError::FcfConstruction { source: inner, .. } => return Self::from(inner),
            FullFcfLoadError::Read { source } if class == ErrorClass::Io => {
                return Self::from(source);
            }
            other @ (FullFcfLoadError::MissingPolicyDirectory { .. }
            | FullFcfLoadError::Read { .. }) => T.policy_load_error(&other),
        };
        match class {
            ErrorClass::InvalidInput | ErrorClass::IncompatiblePolicy => Self::Validation {
                report: message,
                already_rendered: false,
            },
            ErrorClass::Solver => Self::Solver { message },
            ErrorClass::Io | ErrorClass::Internal => Self::Internal { message },
        }
    }
}

impl From<novomodelo_sddp::SimulationError> for CliError {
    fn from(err: SimulationError) -> Self {
        Self::from(SddpError::from(err))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::golden::render_cases;
    use crate::i18n::en::En;
    use novomodelo_comm::CommError;
    use novomodelo_io::schema_reason::common::CommonReason;
    use novomodelo_io::validation::ValidationContext;
    use novomodelo_io::validation::diagnostic::StructuralDiagnostic;
    use novomodelo_io::{ConstraintReason, SchemaReason};
    use novomodelo_sddp::SimulationError::{LpInfeasible, SolverError};
    use novomodelo_sddp::ValidationReason;
    use novomodelo_stochastic::{InsufficientDataReason, StochasticError};
    use std::collections::BTreeSet;

    fn non_positive_voltage() -> LoadError {
        LoadError::SchemaError {
            path: std::path::PathBuf::from("system/buses.json"),
            field: "voltage".to_string(),
            reason: SchemaReason::Common(Box::new(CommonReason::MustBeFinitePositive {
                name: "voltage",
                value: -1.0,
            })),
        }
    }

    fn expected_exit_code(class: ErrorClass) -> i32 {
        match class {
            ErrorClass::InvalidInput | ErrorClass::IncompatiblePolicy => 1,
            ErrorClass::Io => 2,
            ErrorClass::Solver => 3,
            ErrorClass::Internal => 4,
        }
    }

    #[test]
    fn validation_exit_code_is_1() {
        let err = CliError::Validation {
            report: "constraint violation".to_string(),
            already_rendered: false,
        };
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn validation_exit_code_is_1_when_already_rendered() {
        let err = CliError::Validation {
            report: "constraint violation".to_string(),
            already_rendered: true,
        };
        assert_eq!(err.exit_code(), 1);
    }

    #[test]
    fn validation_lines_skipped_when_already_rendered() {
        let lines = CliError::validation_lines("constraint violation", true);
        assert!(
            lines.is_empty(),
            "expected no stderr lines when already_rendered=true, got: {lines:?}"
        );
    }

    #[test]
    fn validation_lines_emitted_when_not_rendered() {
        console::set_colors_enabled_stderr(false);
        let lines = CliError::validation_lines("hydro cascade contains a cycle", false);
        let joined = lines.join("\n");
        assert!(
            joined.contains("hydro cascade contains a cycle"),
            "expected the report in the rendered lines, got: {joined}"
        );
        assert!(
            joined.contains(T::VALIDATE_HINT),
            "expected the validate hint in the rendered lines, got: {joined}"
        );
    }

    #[test]
    fn golden_error_validation_lines() {
        let cases = [
            (
                "not-rendered",
                CliError::validation_lines("hydro cascade contains a cycle", false),
            ),
            (
                "already-rendered",
                CliError::validation_lines("hydro cascade contains a cycle", true),
            ),
        ];
        crate::golden::assert_golden("unit/error-validation-lines.txt", &render_cases(&cases));
    }

    #[test]
    fn golden_error_lines() {
        let validation = |already_rendered| CliError::Validation {
            report: "hydro cascade contains a cycle".to_string(),
            already_rendered,
        };
        let cases = [
            ("validation", validation(false)),
            ("validation-already-rendered", validation(true)),
            (
                "io",
                CliError::Io {
                    source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
                    context: "system/hydros.json".to_string(),
                },
            ),
            (
                "solver",
                CliError::Solver {
                    message: "LP infeasible at stage 12".to_string(),
                },
            ),
            (
                "internal",
                CliError::Internal {
                    message: "channel closed unexpectedly".to_string(),
                },
            ),
            ("peer-failure-1", CliError::for_peer_failure(1)),
            ("peer-failure-2", CliError::for_peer_failure(2)),
            ("peer-failure-3", CliError::for_peer_failure(3)),
            ("peer-failure-4", CliError::for_peer_failure(4)),
            (
                "backend-error",
                CliError::from(BackendError::InvalidBackend {
                    requested: "foobar".to_string(),
                    available: vec!["local".to_string()],
                }),
            ),
            (
                "sddp-infeasible",
                CliError::from(Infeasible {
                    stage: 5,
                    iteration: 3,
                    scenario: 47,
                }),
            ),
            (
                "checkpoint-write",
                CliError::from(CheckpointWrite {
                    iteration: 2,
                    source: OutputError::IoError {
                        path: std::path::PathBuf::from("out/policy.staging"),
                        source: std::io::Error::other("no space left on device"),
                    },
                }),
            ),
        ];
        let rendered = cases
            .iter()
            .map(|(name, err)| (*name, err.error_lines()))
            .collect::<Vec<_>>();
        crate::golden::assert_golden("unit/error-lines.txt", &render_cases(&rendered));
    }

    #[test]
    fn en_warning_label_matches_base_literal() {
        assert_eq!(En::WARNING_LABEL, "warning:");
    }

    #[test]
    fn io_exit_code_is_2() {
        let err = CliError::Io {
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
            context: "system/hydros.json".to_string(),
        };
        assert_eq!(err.exit_code(), 2);
    }

    #[test]
    fn solver_exit_code_is_3() {
        let err = CliError::Solver {
            message: "LP infeasible at stage 5".to_string(),
        };
        assert_eq!(err.exit_code(), 3);
    }

    #[test]
    fn internal_exit_code_is_4() {
        let err = CliError::Internal {
            message: "channel closed unexpectedly".to_string(),
        };
        assert_eq!(err.exit_code(), 4);
    }

    #[test]
    fn statistics_errors_take_the_exit_code_of_their_class() {
        let path = || std::path::PathBuf::from("simulation/hydros/scenario_id=0000/data.parquet");
        let cases = [
            (
                StatisticsError::Io {
                    path: path(),
                    source: Error::other("disk"),
                },
                2,
            ),
            (
                StatisticsError::Write(OutputError::io(path(), Error::other("disk"))),
                2,
            ),
            (StatisticsError::NoScenarioLeft { path: path() }, 4),
            (
                StatisticsError::Write(OutputError::ForeignEntry {
                    dir: "out".into(),
                    entry: "out/x".into(),
                }),
                4,
            ),
        ];
        for (err, code) in cases {
            let rendered = err.to_string();
            assert_eq!(CliError::from(err).exit_code(), code, "{rendered}");
        }
    }

    #[test]
    fn statistics_errors_render_through_the_catalogue() {
        let err = || StatisticsError::NoScenarioLeft {
            path: std::path::PathBuf::from("out/simulation/costs"),
        };
        assert!(matches!(
            CliError::from(err()),
            CliError::Internal { message } if message == T.statistics_error(&err())
        ));
    }

    #[test]
    fn exit_codes_are_pinned() {
        let codes: Vec<(ExitCode, i32)> = ExitCode::ALL
            .iter()
            .map(|&exit| (exit, exit.code()))
            .collect();
        assert_eq!(
            codes,
            [
                (ExitCode::Success, 0),
                (ExitCode::Validation, 1),
                (ExitCode::Io, 2),
                (ExitCode::Solver, 3),
                (ExitCode::Internal, 4),
                (ExitCode::StoppedOnRequest, 5),
                (ExitCode::Panic, 101),
            ]
        );
    }

    #[test]
    fn readme_exit_code_table_lists_every_exit_code() {
        let readme = include_str!("../README.md");
        let (_, section) = readme
            .split_once("## Exit Code Contract")
            .expect("the README has an exit code section");
        let listed: BTreeSet<i32> = section
            .lines()
            .take_while(|line| !line.starts_with("## "))
            .filter_map(|line| line.strip_prefix("| `")?.split_once('`'))
            .filter_map(|(code, _)| code.parse().ok())
            .collect();
        let expected: BTreeSet<i32> = ExitCode::ALL.iter().map(|exit| exit.code()).collect();
        assert_eq!(listed, expected, "README exit code table against ExitCode");
    }

    #[test]
    fn peer_failure_keeps_the_agreed_exit_code() {
        let constructors: [fn(i32) -> CliError; 4] = [
            CliError::for_peer_failure,
            CliError::for_simulation_peer_failure,
            CliError::for_setup_peer_failure,
            CliError::for_pre_training_peer_failure,
        ];
        for constructor in constructors {
            for code in 1..=4 {
                assert_eq!(constructor(code).exit_code(), code);
            }
        }
    }

    #[test]
    fn display_validation_non_empty() {
        let err = CliError::Validation {
            report: "hydro cascade contains a cycle".to_string(),
            already_rendered: false,
        };
        let s = err.to_string();
        assert!(!s.is_empty());
        assert!(s.contains("hydro cascade contains a cycle"), "{s}");
    }

    #[test]
    fn display_io_non_empty() {
        let err = CliError::Io {
            source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied"),
            context: "output/results".to_string(),
        };
        let s = err.to_string();
        assert!(!s.is_empty());
        assert!(s.contains("output/results"), "{s}");
        assert!(s.contains("permission denied"), "{s}");
    }

    #[test]
    fn display_solver_non_empty() {
        let err = CliError::Solver {
            message: "LP infeasible at stage 12, iteration 3, scenario 47".to_string(),
        };
        let s = err.to_string();
        assert!(!s.is_empty());
        assert!(s.contains("stage 12"), "{s}");
    }

    #[test]
    fn display_internal_non_empty() {
        let err = CliError::Internal {
            message: "allgatherv timed out".to_string(),
        };
        let s = err.to_string();
        assert!(!s.is_empty());
        assert!(s.contains("allgatherv timed out"), "{s}");
    }

    #[test]
    fn from_load_error_io_maps_to_cli_io() {
        use std::path::PathBuf;

        let load_err = LoadError::IoError {
            path: PathBuf::from("system/hydros.json"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
        };
        let cli_err = CliError::from(load_err);
        assert!(
            matches!(cli_err, CliError::Io { .. }),
            "LoadError::IoError must map to CliError::Io, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 2);
    }

    #[test]
    fn from_load_error_constraint_maps_to_validation() {
        let load_err = LoadError::ConstraintError {
            reason: ConstraintReason::SchemaPhaseIncomplete,
        };
        let cli_err = CliError::from(load_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "LoadError::ConstraintError must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
    }

    #[test]
    fn from_load_error_schema_maps_to_validation() {
        let cli_err = CliError::from(non_positive_voltage());
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "LoadError::SchemaError must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
    }

    #[test]
    fn from_load_error_parse_maps_to_validation() {
        let load_err = LoadError::json(
            "stages.json",
            &serde::de::Error::custom("unexpected end of input"),
        );
        let cli_err = CliError::from(load_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "LoadError::ParseError must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
    }

    #[test]
    fn run_constraint_render_ends_with_the_validate_render() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        ctx.record(
            "system/buses.json",
            None::<&str>,
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/buses.json",
            },
        );
        let Err(err) = ctx.into_result() else {
            unreachable!("an error finding fails the context");
        };
        let LoadError::ConstraintError { reason } = &err else {
            unreachable!("an error finding fails with a constraint error");
        };
        let validate_render = T.constraint_reason(reason);

        let cli_err = CliError::from(err);

        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("a constraint violation maps to CliError::Validation");
        };
        assert!(report.ends_with(&validate_render), "{report}");
    }

    #[test]
    fn from_sddp_error_infeasible_maps_to_solver() {
        let sddp_err = Infeasible {
            stage: 5,
            iteration: 42,
            scenario: 3,
        };
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Solver { .. }),
            "SddpError::Infeasible must map to CliError::Solver, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 3);
    }

    #[test]
    fn from_sddp_error_solver_maps_to_solver() {
        let sddp_err = Solver(novomodelo_solver::SolverError::Infeasible);
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Solver { .. }),
            "SddpError::Solver must map to CliError::Solver, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 3);
    }

    #[test]
    fn from_sddp_error_io_maps_to_cli_io_or_validation() {
        use std::path::PathBuf;

        let load_io = LoadError::IoError {
            path: PathBuf::from("system/hydros.json"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        };
        let sddp_err = Io(load_io);
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Io { .. }),
            "SddpError::Io(LoadError::IoError) must map to CliError::Io, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 2);
    }

    #[test]
    fn from_sddp_error_validation_maps_to_validation() {
        let sddp_err = Validation(ValidationReason::Internal(
            "forward_passes must be > 0".to_owned(),
        ));
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "SddpError::Validation must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
    }

    #[test]
    fn from_sddp_error_policy_software_mismatch_maps_to_validation() {
        let sddp_err = PolicySoftwareMismatch {
            policy_software: Some("novomodelo".to_string()),
            policy_version: "0.0.1".to_string(),
        };
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "SddpError::PolicySoftwareMismatch must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert!(report.contains("0.0.1"), "{report}");
        assert!(report.contains(novomodelo_io::SOFTWARE_VERSION), "{report}");
    }

    #[test]
    fn non_root_hydro_preprocessing_keeps_the_exit_code_of_the_error() {
        let io_failure = || LoadError::IoError {
            path: std::path::PathBuf::from("system/hydros.json"),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "not found"),
        };
        let lost_peer = || {
            Communication(CommError::CollectiveFailed {
                operation: "allgatherv",
                mpi_error_code: 1,
                message: "timed out".to_string(),
            })
        };
        for (err, plain, code) in [
            (
                Io(non_positive_voltage()),
                CliError::from(Io(non_positive_voltage())),
                1,
            ),
            (Io(io_failure()), CliError::from(Io(io_failure())), 2),
            (lost_peer(), CliError::from(lost_peer()), 4),
        ] {
            let cli_err = CliError::for_non_root_hydro_preprocessing(err);
            assert_eq!(cli_err.exit_code(), code, "{cli_err:?}");
            assert_eq!(
                cli_err.to_string(),
                plain
                    .map_text(|text| T.non_root_hydro_preprocessing_error(text))
                    .to_string(),
            );
        }
    }

    #[test]
    fn from_sddp_error_communication_maps_to_internal() {
        let sddp_err = Communication(CommError::CollectiveFailed {
            operation: "allgatherv",
            mpi_error_code: 1,
            message: "timed out".to_string(),
        });
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Internal { .. }),
            "SddpError::Communication must map to CliError::Internal, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 4);
    }

    #[test]
    fn from_sddp_error_stochastic_maps_to_validation() {
        let stoch_err = StochasticError::from(InsufficientDataReason::Internal(
            "hydro 7 has only 2 observations".to_owned(),
        ));
        let sddp_err = Stochastic(stoch_err);
        let text = T.sddp_error(&sddp_err);
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "SddpError::Stochastic must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(report, text);
        assert!(
            report.contains("hydro 7 has only 2 observations"),
            "{report}"
        );
    }

    #[test]
    fn cli_exit_code_follows_the_error_class() {
        use std::path::PathBuf;

        let errors = vec![
            Stochastic(StochasticError::from(InsufficientDataReason::Internal(
                "no data".to_owned(),
            ))),
            Validation(ValidationReason::Internal("bad config".to_owned())),
            LpIndexOverflow {
                stage_id: 0,
                dimension: "row index",
                value: i32::MAX as usize + 1,
            },
            Io(LoadError::json(
                "config.json",
                &serde::de::Error::custom("unexpected end of input"),
            )),
            Io(non_positive_voltage()),
            Io(LoadError::ConstraintError {
                reason: ConstraintReason::SchemaPhaseIncomplete,
            }),
            PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.0.1".to_string(),
            },
            Io(LoadError::IoError {
                path: PathBuf::from("system/hydros.json"),
                source: std::io::Error::other("permission denied"),
            }),
            Infeasible {
                stage: 0,
                iteration: 1,
                scenario: 0,
            },
            NonFiniteGenericConstraint {
                constraint_id: 7,
                location: "the upper bound",
                value: f64::INFINITY,
                stage: 0,
                block: 0,
                iteration: 1,
                scenario: 0,
            },
            Solver(novomodelo_solver::SolverError::Infeasible),
            Communication(CommError::InvalidCommunicator),
            Simulation(SimulationError::ChannelClosed),
            WireVersionMismatch {
                encoded: 0,
                expected: 1,
            },
            BasisShapeMismatch {
                num_row: 10,
                total_basic: 9,
                col_basic: 4,
                row_basic: 5,
            },
            UnresolvedGenericCapacity {
                constraint_id: 7,
                hydro_id: 14,
                stage: 0,
                block: 0,
            },
            CheckpointWrite {
                iteration: 2,
                source: OutputError::IoError {
                    path: PathBuf::from("out/policy.staging"),
                    source: std::io::Error::other("no space left on device"),
                },
            },
            CheckpointWrite {
                iteration: 2,
                source: OutputError::ForeignEntry {
                    dir: PathBuf::from("out/policy"),
                    entry: PathBuf::from("out/policy/notes.txt"),
                },
            },
            CheckpointWrite {
                iteration: 2,
                source: OutputError::SerializationError {
                    entity: "stage_cuts".to_string(),
                    message: "buffer too large".to_string(),
                },
            },
        ];
        for err in errors {
            let expected = expected_exit_code(err.class());
            let description = err.to_string();
            assert_eq!(CliError::from(err).exit_code(), expected, "{description}");
        }
    }

    #[test]
    fn cli_exit_code_follows_the_policy_load_error_class() {
        use novomodelo_sddp::policy::full_fcf_load::FullFcfLoadKind;
        use std::path::PathBuf;

        let mut policy_load_errors = vec![
            FullFcfLoadError::Refused(Validation(ValidationReason::Internal(
                "state_dimension mismatch".to_owned(),
            ))),
            FullFcfLoadError::Refused(PolicySoftwareMismatch {
                policy_software: None,
                policy_version: "0.0.1".to_string(),
            }),
            FullFcfLoadError::Read {
                source: OutputError::IoError {
                    path: PathBuf::from("policy/manifest.bin"),
                    source: std::io::Error::from(std::io::ErrorKind::NotFound),
                },
            },
            FullFcfLoadError::Read {
                source: OutputError::IoError {
                    path: PathBuf::from("policy/manifest.bin"),
                    source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
                },
            },
            FullFcfLoadError::Read {
                source: OutputError::SerializationError {
                    entity: "checkpoint_manifest".to_string(),
                    message: "missing file identifier".to_string(),
                },
            },
            FullFcfLoadError::Read {
                source: OutputError::SchemaError {
                    file: "cuts/0.bin".to_string(),
                    column: "coefficients".to_string(),
                    message: "unexpected type".to_string(),
                },
            },
            FullFcfLoadError::Read {
                source: OutputError::ManifestError {
                    manifest_type: "checkpoint".to_string(),
                    message: "inconsistent dates".to_string(),
                },
            },
            FullFcfLoadError::Read {
                source: OutputError::ForeignEntry {
                    dir: PathBuf::from("out/policy"),
                    entry: PathBuf::from("out/policy/notes.txt"),
                },
            },
        ];
        for kind in [
            FullFcfLoadKind::WarmStart,
            FullFcfLoadKind::Resume,
            FullFcfLoadKind::SimulationOnly,
        ] {
            policy_load_errors.push(FullFcfLoadError::MissingPolicyDirectory {
                kind,
                path: PathBuf::from("out/policy"),
            });
            policy_load_errors.push(FullFcfLoadError::FcfConstruction {
                kind,
                source: Validation(ValidationReason::Internal(
                    "stage_results is empty".to_owned(),
                )),
            });
        }
        for err in policy_load_errors {
            let expected = expected_exit_code(err.class());
            let description = err.to_string();
            assert_eq!(CliError::from(err).exit_code(), expected, "{description}");
        }
    }

    #[test]
    fn checkpoint_write_failure_maps_like_its_output_error() {
        let err = CheckpointWrite {
            iteration: 2,
            source: OutputError::IoError {
                path: std::path::PathBuf::from("/proc/novomodelo-unwritable-policy.staging"),
                source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            },
        };
        let cli_err = CliError::from(err);
        assert!(matches!(cli_err, CliError::Io { .. }), "{cli_err:?}");
        assert_eq!(cli_err.exit_code(), 2);
        let CliError::Io { context, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(
            context,
            format!(
                "{}: /proc/novomodelo-unwritable-policy.staging",
                T.checkpoint_write_prefix(2)
            )
        );

        let refusal = OutputError::ForeignEntry {
            dir: std::path::PathBuf::from("out/policy"),
            entry: std::path::PathBuf::from("out/policy/notes.txt"),
        };
        let display = T.output_error(&refusal);
        let cli_err = CliError::from(CheckpointWrite {
            iteration: 2,
            source: refusal,
        });
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "{cli_err:?}"
        );
        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(
            report,
            format!("{}: {display}", T.checkpoint_write_prefix(2))
        );
    }

    #[test]
    fn foreign_entry_output_error_maps_to_validation_exit_1() {
        let err = OutputError::ForeignEntry {
            dir: std::path::PathBuf::from("out/policy"),
            entry: std::path::PathBuf::from("out/policy/notes.txt"),
        };
        let display = T.output_error(&err);
        let cli_err = CliError::from(err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "OutputError::ForeignEntry must map to CliError::Validation, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(report, display);
    }

    #[test]
    fn full_fcf_load_refusals_keep_the_run_message() {
        let err = FullFcfLoadError::Refused(Validation(ValidationReason::Internal(
            "entity manifest length mismatch: x".to_owned(),
        )));
        let cli_err = CliError::from(err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "a refused checkpoint must map to CliError::Validation, got: {cli_err:?}"
        );
        let CliError::Validation { report, .. } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(report, "entity manifest length mismatch: x");
    }

    #[test]
    fn from_sddp_error_simulation_maps_to_internal() {
        let sddp_err = Simulation(SimulationError::ChannelClosed);
        let cli_err = CliError::from(sddp_err);
        assert!(
            matches!(cli_err, CliError::Internal { .. }),
            "SddpError::Simulation must map to CliError::Internal, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 4);
    }

    #[test]
    fn from_sddp_error_forward_pass_export_maps_to_internal() {
        let closed = || {
            ForwardPassExport(ForwardPassExportError::ReceiverClosed {
                iteration: 3,
                forward_pass: 1,
            })
        };
        let cli_err = CliError::from(closed());
        assert!(
            matches!(cli_err, CliError::Internal { .. }),
            "SddpError::ForwardPassExport must map to CliError::Internal, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 4);
        let CliError::Internal { message } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(message, T.sddp_error(&closed()));
    }

    #[test]
    fn forward_pass_export_write_failure_keeps_its_source_and_class() {
        let sources = [
            OutputError::IoError {
                path: std::path::PathBuf::from("out/training/forward_passes/costs.parquet"),
                source: std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            },
            OutputError::ForeignEntry {
                dir: std::path::PathBuf::from("out/training/forward_passes"),
                entry: std::path::PathBuf::from("out/training/forward_passes/notes.txt"),
            },
            OutputError::SerializationError {
                entity: "forward_pass_paths".to_string(),
                message: "buffer too large".to_string(),
            },
        ];
        for source in sources {
            let detail = match &source {
                OutputError::IoError { path, .. } => path.display().to_string(),
                other => T.output_error(other),
            };
            let err = ForwardPassExport(ForwardPassExportError::WriteFailed {
                iteration: 7,
                source,
            });
            let expected = expected_exit_code(err.class());
            let cli_err = CliError::from(err);
            assert_eq!(cli_err.exit_code(), expected, "{cli_err:?}");
            let rendered = match cli_err {
                CliError::Io { context, .. } => context,
                CliError::Validation { report, .. } => report,
                CliError::Internal { message } => message,
                CliError::Solver { .. } => {
                    unreachable!("a write failure is never a solver failure")
                }
            };
            assert!(
                rendered.starts_with(&format!("{}: ", T.forward_pass_export_write_prefix(7))),
                "{rendered}"
            );
            assert!(rendered.contains(&detail), "{rendered}");
        }
    }

    #[test]
    fn from_simulation_error_lp_infeasible_maps_to_solver() {
        let sim_err = LpInfeasible {
            scenario_id: 5,
            stage_id: 3,
            solver_message: "primal infeasible".to_string(),
        };
        let text = T.simulation_error(&sim_err);
        let cli_err = CliError::from(sim_err);
        assert!(
            matches!(cli_err, CliError::Solver { .. }),
            "SimulationError::LpInfeasible must map to CliError::Solver, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 3);
        let CliError::Solver { message } = cli_err else {
            unreachable!("checked above")
        };
        assert_eq!(message, text);
    }

    #[test]
    fn from_simulation_error_solver_error_maps_to_solver() {
        let sim_err = SolverError {
            scenario_id: 10,
            stage_id: 7,
            solver_message: "numerical difficulties".to_string(),
        };
        let cli_err = CliError::from(sim_err);
        assert!(
            matches!(cli_err, CliError::Solver { .. }),
            "SimulationError::SolverError must map to CliError::Solver, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 3);
    }

    #[test]
    fn from_simulation_error_non_finite_generic_constraint_maps_to_validation() {
        let sim_err = SimulationError::NonFiniteGenericConstraint {
            scenario_id: 2,
            stage_id: 1,
            block: 0,
            constraint_id: 7,
            location: "the upper bound",
            value: f64::INFINITY,
        };
        let cli_err = CliError::from(sim_err);
        assert!(
            matches!(cli_err, CliError::Validation { .. }),
            "SimulationError::NonFiniteGenericConstraint must map to CliError::Validation, got: \
             {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 1);
    }

    #[test]
    fn from_simulation_error_aggregation_collective_failure_maps_to_internal() {
        let sim_err = SimulationError::Communication(CommError::CollectiveFailed {
            operation: "allgatherv",
            mpi_error_code: 1,
            message: "timed out".to_string(),
        });
        let cli_err = CliError::from(sim_err);
        assert!(
            matches!(cli_err, CliError::Internal { .. }),
            "SimulationError::Communication must map to CliError::Internal, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 4);
    }

    #[test]
    fn from_simulation_error_channel_closed_maps_to_internal() {
        let sim_err = SimulationError::ChannelClosed;
        let cli_err = CliError::from(sim_err);
        assert!(
            matches!(cli_err, CliError::Internal { .. }),
            "SimulationError::ChannelClosed must map to CliError::Internal, got: {cli_err:?}"
        );
        assert_eq!(cli_err.exit_code(), 4);
    }

    #[test]
    fn from_backend_error_maps_to_internal() {
        let err = BackendError::InvalidBackend {
            requested: "foobar".to_string(),
            available: vec!["local".to_string()],
        };
        let cli_err = CliError::from(err);
        assert!(matches!(cli_err, CliError::Internal { .. }));
        assert_eq!(cli_err.exit_code(), 4);
    }

    #[test]
    fn cli_error_renders_typed_errors_through_active() {
        fn message(err: CliError) -> String {
            match err {
                CliError::Validation {
                    report: message, ..
                }
                | CliError::Solver { message }
                | CliError::Internal { message } => message,
                other @ CliError::Io { .. } => {
                    unreachable!("typed library errors never map to CliError::Io: {other:?}")
                }
            }
        }
        let wire = || WireVersionMismatch {
            encoded: 3,
            expected: 4,
        };
        let infeasible = || LpInfeasible {
            scenario_id: 5,
            stage_id: 3,
            solver_message: "primal infeasible".to_string(),
        };
        let solver = || SolverError {
            scenario_id: 10,
            stage_id: 7,
            solver_message: "numerical difficulties".to_string(),
        };
        let infeasible_text = T.simulation_error(&infeasible());
        let solver_text = T.simulation_error(&solver());
        assert_eq!(message(CliError::from(wire())), T.sddp_error(&wire()));
        assert_eq!(
            message(CliError::from(Simulation(infeasible()))),
            infeasible_text
        );
        assert_eq!(message(CliError::from(Simulation(solver()))), solver_text);
        assert_eq!(message(CliError::from(infeasible())), infeasible_text);
        assert_eq!(message(CliError::from(solver())), solver_text);
    }
}
