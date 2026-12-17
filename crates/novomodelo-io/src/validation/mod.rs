//! Validation infrastructure for the novomodelo-io loading pipeline.
//!
//! This module provides the [`ValidationContext`] collector that every validation layer
//! reports into, the [`ErrorKind`] and [`Severity`] enums, and the [`rules`] table. A layer
//! adds a finding only through [`ValidationContext::record`], with a typed
//! [`diagnostic::Diagnostic`] whose rule, one of [`rules::RULES`], supplies the finding's kind
//! and severity.
//!
//! ## Design
//!
//! Validation in Novomodelo collects **all** errors before failing rather than stopping on the
//! first problem.  This lets users see and fix every issue in a single iteration.
//!
//! ```
//! use novomodelo_io::validation::ValidationContext;
//! use novomodelo_io::validation::diagnostic::StructuralDiagnostic;
//!
//! let mut ctx = ValidationContext::new();
//! ctx.record(
//!     "system/hydros.json",
//!     None::<&str>,
//!     StructuralDiagnostic::RequiredFileMissing {
//!         file: "system/hydros.json",
//!     },
//! );
//! assert!(ctx.has_errors());
//! assert!(ctx.into_result().is_err());
//! ```

pub mod diagnostic;
pub mod dimensional;
pub mod productivity_resolution;
pub mod referential;
pub mod rules;
pub mod scalar_parameters;
pub mod schema;
pub mod semantic;
pub mod structural;

use std::path::PathBuf;

use novomodelo_core::entity_label::EntityKind;

use crate::{ConstraintReason, LoadError};

use self::diagnostic::Diagnostic;

// ── Severity ─────────────────────────────────────────────────────────────────

/// Diagnostic severity attached to every [`ValidationEntry`].
///
/// `Error` entries prevent execution; `Warning` entries are reported but do not
/// block the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// A validation failure that prevents execution.
    Error,
    /// A non-fatal observation that is reported but does not block execution.
    Warning,
}

// ── ErrorKind ────────────────────────────────────────────────────────────────

/// Categorises the kind of validation problem found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Required file is missing from the case directory.
    FileNotFound,
    /// File exists but cannot be parsed (invalid JSON syntax, unreadable Parquet header).
    ParseError,
    /// File parses successfully but does not conform to its expected schema
    /// (missing required field, wrong type, value out of valid range).
    SchemaViolation,
    /// A cross-entity foreign-key reference points to a non-existent entity.
    InvalidReference,
    /// Two entities in the same registry share the same ID.
    DuplicateId,
    /// A field value falls outside its valid range or violates a value constraint.
    InvalidValue,
    /// A directed graph (e.g., hydro cascade) contains a cycle.
    CycleDetected,
    /// A cross-file coverage check fails (e.g., missing inflow params for a hydro).
    DimensionMismatch,
    /// A domain-specific business rule is violated.
    BusinessRuleViolation,
    /// A stored policy loaded to seed training cannot be used with the current case.
    WarmStartIncompatible,
    /// A stored policy loaded to run simulation only cannot be used with the current case.
    SimulationPolicyIncompatible,
    /// A stored checkpoint loaded to resume training cannot be used with the current case.
    ResumeIncompatible,
    /// A feature that is used in the input files is not yet implemented.
    NotImplemented,
    /// An entity is defined but appears to be inactive (warning only).
    UnusedEntity,
    /// A statistical quality concern in the input model (warning only).
    ModelQuality,
    /// A valid construct whose semantics are ambiguous or stage-dependent
    /// (warning only); surfaces the `thermal_generation` / `anticipated_decision`
    /// stage-drift case.
    SemanticAmbiguity,
}

// ── ValidationEntry ──────────────────────────────────────────────────────────

/// A single diagnostic emitted during validation.
///
/// Each entry records the source file, the affected entity (if any) and the
/// typed finding; its severity, kind and text derive from the finding.
#[derive(Debug, Clone)]
pub struct ValidationEntry {
    /// Path to the file in which the problem was detected.
    pub file: PathBuf,
    /// Optional identifier of the entity involved (e.g., `"hydro_042"`).
    pub entity: Option<String>,
    diagnostic: Diagnostic,
}

impl ValidationEntry {
    /// The severity of the finding's rule.
    #[must_use]
    pub fn severity(&self) -> Severity {
        self.diagnostic.rule().severity
    }

    /// The kind of the finding's rule.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.diagnostic.rule().kind
    }

    /// The finding's English text.
    #[must_use]
    pub fn message(&self) -> String {
        self.diagnostic.to_string()
    }

    /// The typed finding.
    #[must_use]
    pub fn diagnostic(&self) -> &Diagnostic {
        &self.diagnostic
    }

    /// The finding as one `[Kind] file (entity): text` line; `(entity)` is left out when the entity
    /// is a plant or a bus that `text` already cites.
    #[must_use]
    pub fn line(&self, text: impl std::fmt::Display) -> String {
        self.line_at(self.entity.as_deref(), text)
    }

    /// The finding's line with `entity` in place of the recorded entity.
    #[must_use]
    pub fn line_at(&self, entity: Option<&str>, text: impl std::fmt::Display) -> String {
        let line = located_message(&self.file.display().to_string(), entity, &text.to_string());
        format!("[{:?}] {line}", self.kind())
    }
}

/// A diagnostic's `file (entity): message` text, without `(entity)` when the entity is a plant or
/// a bus that the message already cites, so a line names it once.
pub(crate) fn located_message(file: &str, entity: Option<&str>, message: &str) -> String {
    match entity {
        Some(entity) if !(is_plant_or_bus(entity) && cites(message, entity)) => {
            format!("{file} ({entity}): {message}")
        }
        _ => format!("{file}: {message}"),
    }
}

/// Whether `entity` is a plant or a bus as [`EntityLabel`](novomodelo_core::EntityLabel) writes
/// it, alone or leading a longer locator such as `Hydro "FURNAS" (id=6) unit group 0`.
pub(crate) fn is_plant_or_bus(entity: &str) -> bool {
    EntityKind::ALL.iter().any(|kind| {
        entity
            .strip_prefix(kind.word())
            .is_some_and(|rest| rest.starts_with(' '))
    })
}

/// Whether `message` holds `entity` as whole words: `stage 1` is not cited by `stage 10`.
pub(crate) fn cites(message: &str, entity: &str) -> bool {
    message.match_indices(entity).any(|(start, found)| {
        let before = message[..start].chars().next_back();
        let after = message[start + found.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

// ── ValidationContext ─────────────────────────────────────────────────────────

/// Collects all validation diagnostics emitted during the loading pipeline.
///
/// Pass a `&mut ValidationContext` to each validation function.  After all layers
/// have run, call [`into_result`] to convert the collected diagnostics into a
/// `Result<(), LoadError>`.
///
/// [`into_result`]: ValidationContext::into_result
///
/// # Examples
///
/// ```
/// use novomodelo_io::validation::ValidationContext;
///
/// let mut ctx = ValidationContext::new();
/// assert!(!ctx.has_errors());
/// assert!(ctx.into_result().is_ok());
/// ```
#[derive(Debug, Default)]
pub struct ValidationContext {
    entries: Vec<ValidationEntry>,
}

impl ValidationContext {
    /// Creates an empty validation context with no diagnostics.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a typed diagnostic.
    pub fn record(
        &mut self,
        file: impl Into<PathBuf>,
        entity: Option<impl Into<String>>,
        diagnostic: impl Into<Diagnostic>,
    ) {
        self.entries.push(ValidationEntry {
            file: file.into(),
            entity: entity.map(Into::into),
            diagnostic: diagnostic.into(),
        });
    }

    /// Returns `true` if any error-severity diagnostics have been collected.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.entries.iter().any(|e| e.severity() == Severity::Error)
    }

    /// Returns the number of error-severity diagnostics without allocating.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.severity() == Severity::Error)
            .count()
    }

    /// Returns all error-severity [`ValidationEntry`] items.
    #[must_use]
    pub fn errors(&self) -> Vec<&ValidationEntry> {
        self.entries
            .iter()
            .filter(|e| e.severity() == Severity::Error)
            .collect()
    }

    /// Returns a slice of all warning-severity [`ValidationEntry`] items.
    #[must_use]
    pub fn warnings(&self) -> Vec<&ValidationEntry> {
        self.entries
            .iter()
            .filter(|e| e.severity() == Severity::Warning)
            .collect()
    }

    /// Converts the collected diagnostics into a `Result`.
    ///
    /// Warnings are not surfaced by this method — inspect [`warnings()`] before
    /// calling `into_result()`.
    ///
    /// [`warnings()`]: ValidationContext::warnings
    ///
    /// # Errors
    ///
    /// Returns [`LoadError::ConstraintError`] if any error-severity diagnostics
    /// were collected.  Its text is all error messages joined by newlines, formatted as
    /// `[ErrorKind] file (entity): message` with `(entity)` left out when the entity is a plant or a
    /// bus that the message already cites, and its [`ConstraintReason::Findings`] reason carries the
    /// error findings themselves.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::validation::ValidationContext;
    /// use novomodelo_io::validation::diagnostic::ReferentialDiagnostic;
    ///
    /// let mut ctx = ValidationContext::new();
    /// ctx.record(
    ///     "constraints/generic_constraints.json",
    ///     Some("GenericConstraint 1 term[0]"),
    ///     ReferentialDiagnostic::UndeclaredStubContract {
    ///         constraint_id: 1,
    ///         term_index: 0,
    ///         contract_id: 3,
    ///     },
    /// );
    /// assert!(ctx.into_result().is_ok());
    /// ```
    pub fn into_result(self) -> Result<(), LoadError> {
        let entries: Vec<ValidationEntry> = self
            .entries
            .into_iter()
            .filter(|e| e.severity() == Severity::Error)
            .collect();

        if entries.is_empty() {
            return Ok(());
        }
        Err(LoadError::ConstraintError {
            reason: ConstraintReason::Findings(entries),
        })
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::diagnostic::{
        DimensionalDiagnostic, ProductivityResolutionDiagnostic, ReferentialDiagnostic,
        SchemaDiagnostic, SobolDiagnostic, StructuralDiagnostic,
    };
    use super::*;
    use crate::schema_reason::common::CommonReason;
    use crate::{JsonSyntaxError, ParseDetail, SchemaReason};
    use novomodelo_core::{EntityId, EntityLabel};

    #[test]
    fn test_context_empty() {
        let ctx = ValidationContext::new();
        assert!(!ctx.has_errors(), "new context should have no errors");
        assert!(
            ctx.errors().is_empty(),
            "new context should have empty errors list"
        );
        assert!(
            ctx.warnings().is_empty(),
            "new context should have empty warnings list"
        );
        assert!(
            ctx.into_result().is_ok(),
            "empty context should produce Ok result"
        );
    }

    #[test]
    fn test_context_errors_collected() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            None::<&str>,
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        ctx.record(
            "stages.json",
            None::<&str>,
            SchemaDiagnostic::FileUnparsable {
                detail: ParseDetail::Json(JsonSyntaxError::from_serde_json(
                    &serde::de::Error::custom("malformed JSON"),
                )),
            },
        );
        ctx.record(
            "system/buses.json",
            Some("bus_42"),
            SchemaDiagnostic::FileNonconforming {
                field: "bus_id".to_owned(),
                reason: SchemaReason::Common(Box::new(CommonReason::ValueNull)),
            },
        );
        assert!(
            ctx.has_errors(),
            "context with 3 errors should report has_errors=true"
        );
        assert_eq!(
            ctx.errors().len(),
            3,
            "errors() should return exactly 3 entries"
        );
    }

    #[test]
    fn test_context_warnings_not_errors() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/thermals.json",
            Some("thermal_old"),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
            },
        );
        ctx.record(
            "stages.json",
            None::<&str>,
            SobolDiagnostic::OpeningCountNotPowerOfTwo {
                stage_id: 3,
                num_openings: 50,
            },
        );
        assert!(
            !ctx.has_errors(),
            "context with only warnings should report has_errors=false"
        );
        assert_eq!(
            ctx.warnings().len(),
            2,
            "warnings() should return exactly 2 entries"
        );
        assert!(
            ctx.errors().is_empty(),
            "errors() should be empty when only warnings exist"
        );
    }

    #[test]
    fn test_context_into_result_with_errors() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            None::<&str>,
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        let result = ctx.into_result();
        assert!(result.is_err(), "context with errors should produce Err");
        let err = result.unwrap_err();
        let display = err.to_string();
        assert!(
            display.contains("required file 'system/hydros.json' not found in case directory"),
            "error description should contain the finding's text, got: {display}"
        );
    }

    #[test]
    fn test_context_into_result_warnings_only_is_ok() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/thermals.json",
            Some("T1"),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
            },
        );
        assert!(
            ctx.into_result().is_ok(),
            "context with only warnings should produce Ok"
        );
    }

    #[test]
    fn test_context_into_result_multiple_errors_joined() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            None::<&str>,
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
        let result = ctx.into_result();
        assert!(result.is_err());
        let description = result.unwrap_err().to_string();
        assert!(
            description.contains("required file 'system/hydros.json' not found"),
            "description should contain first error, got: {description}"
        );
        assert!(
            description.contains("required file 'system/buses.json' not found"),
            "description should contain second error, got: {description}"
        );
    }

    #[test]
    fn constraint_error_carries_the_error_entries() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        ctx.record(
            "system/thermals.json",
            Some("T1"),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
            },
        );
        ctx.record(
            "system/buses.json",
            None::<&str>,
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/buses.json",
            },
        );
        let err = ctx.into_result().unwrap_err();
        let LoadError::ConstraintError {
            reason: ConstraintReason::Findings(entries),
        } = &err
        else {
            unreachable!("into_result fails only with a Findings ConstraintError");
        };
        assert_eq!(entries.len(), 2);
        let text = err.to_string();
        let description = text.strip_prefix("constraint violation: ").unwrap();
        assert_eq!(
            description,
            "[FileNotFound] system/hydros.json (hydro_042): required file \
             'system/hydros.json' not found in case directory\n\
             [FileNotFound] system/buses.json: required file 'system/buses.json' not found in \
             case directory"
        );
        for (entry, line) in entries.iter().zip(description.lines()) {
            assert_eq!(entry.line(entry.message()), line);
        }
    }

    #[test]
    fn located_message_names_a_plant_or_a_bus_once() {
        for (entity, message, expected) in [
            (
                r#"Hydro "LAJES" (id=124)"#,
                r#"Hydro "LAJES" (id=124): initial storage lies above the maximum storage"#,
                r#"f.json: Hydro "LAJES" (id=124): initial storage lies above the maximum storage"#,
            ),
            (
                r#"Thermal "ST.CRUZ NOVA" (id=86)"#,
                r#"anticipated Thermal "ST.CRUZ NOVA" (id=86) has no lead"#,
                r#"f.json: anticipated Thermal "ST.CRUZ NOVA" (id=86) has no lead"#,
            ),
            (
                r#"Bus "D'OESTE" (id=2)"#,
                r#"Bus "D'OESTE" (id=2): deficit segments are not increasing"#,
                r#"f.json: Bus "D'OESTE" (id=2): deficit segments are not increasing"#,
            ),
            (
                r#"Hydro "FURNAS" (id=6) unit group 3"#,
                r#"Hydro "FURNAS" (id=6) unit group 3: min_turbined_m3s (9) > max_turbined_m3s (6)"#,
                r#"f.json: Hydro "FURNAS" (id=6) unit group 3: min_turbined_m3s (9) > max_turbined_m3s (6)"#,
            ),
        ] {
            assert_eq!(located_message("f.json", Some(entity), message), expected);
        }
    }

    #[test]
    fn located_message_keeps_every_other_entity() {
        for (entity, message, expected) in [
            (
                Some("hydro_id=6, stage_id=0"),
                r#"Hydro "FURNAS" (id=6): min_storage_hm3 is negative"#,
                r#"f.json (hydro_id=6, stage_id=0): Hydro "FURNAS" (id=6): min_storage_hm3 is negative"#,
            ),
            (
                Some(r#"Hydro "FURNAS" (id=6) unit group 3"#),
                r#"Hydro "FURNAS" (id=6) unit group 30 has no bus"#,
                r#"f.json (Hydro "FURNAS" (id=6) unit group 3): Hydro "FURNAS" (id=6) unit group 30 has no bus"#,
            ),
            (
                Some(r#"Hydro "FURNAS" (id=6)"#),
                "initial storage lies above the maximum storage",
                r#"f.json (Hydro "FURNAS" (id=6)): initial storage lies above the maximum storage"#,
            ),
            (
                Some("post_study_water_stages"),
                "stages.json omits `post_study_water_stages`",
                "f.json (post_study_water_stages): stages.json omits `post_study_water_stages`",
            ),
            (
                Some("BusDeficitOverrideRow[0]"),
                "BusDeficitOverrideRow[0] references non-existent Bus 9",
                "f.json (BusDeficitOverrideRow[0]): BusDeficitOverrideRow[0] references non-existent Bus 9",
            ),
            (None, "no stage is declared", "f.json: no stage is declared"),
        ] {
            assert_eq!(located_message("f.json", entity, message), expected);
        }
    }

    #[test]
    fn into_result_names_the_entity_once_per_line() {
        let furnas = EntityLabel::hydro("FURNAS", EntityId(6));
        let doeste = EntityLabel::hydro("D'OESTE", EntityId(124));
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/fpha_hyperplanes.parquet",
            Some(furnas.to_string()),
            DimensionalDiagnostic::FphaHyperplanesMissing { hydro: furnas },
        );
        ctx.record(
            "system/hydro_production_models.json",
            Some("hydro_id=124, stage_id=0"),
            ProductivityResolutionDiagnostic::NotSupplied {
                hydro: doeste,
                stage_id: 0,
            },
        );
        let err = ctx.into_result().unwrap_err();
        let expected = concat!(
            r#"[DimensionMismatch] system/fpha_hyperplanes.parquet: Hydro "FURNAS" (id=6) is configured with FPHA model but has no FPHA hyperplanes"#,
            "\n",
            r#"[DimensionMismatch] system/hydro_production_models.json (hydro_id=124, stage_id=0): no productivity_mw_per_m3s available for Hydro "D'OESTE" (id=124) at stage_id=0: not supplied by system/hydro_production_models.json and not present in system/hydro_energy_productivity.parquet"#,
        );
        assert_eq!(
            err.to_string().strip_prefix("constraint violation: "),
            Some(expected),
            "{err:?}"
        );
    }
}
