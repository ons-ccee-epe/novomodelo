//! Structured validation report for programmatic consumption.
//!
//! [`generate_report`] converts a [`ValidationContext`] into a
//! [`ValidationReport`] that can be serialized to JSON for the CLI,
//! TUI, or MCP server.
//!
//! # Examples
//!
//! ```
//! use novomodelo_io::validation::ValidationContext;
//! use novomodelo_io::validation::diagnostic::{ReferentialDiagnostic, StructuralDiagnostic};
//! use novomodelo_io::generate_report;
//!
//! let mut ctx = ValidationContext::new();
//! ctx.record(
//!     "system/hydros.json",
//!     None::<&str>,
//!     StructuralDiagnostic::RequiredFileMissing {
//!         file: "system/hydros.json",
//!     },
//! );
//! ctx.record(
//!     "constraints/generic_constraints.json",
//!     Some("GenericConstraint 1 term[0]"),
//!     ReferentialDiagnostic::UndeclaredStubContract {
//!         constraint_id: 1,
//!         term_index: 0,
//!         contract_id: 3,
//!     },
//! );
//!
//! let report = generate_report(&ctx);
//! assert_eq!(report.error_count, 1);
//! assert_eq!(report.warning_count, 1);
//!
//! let json = report.to_json().unwrap();
//! assert!(json.contains("error_count"));
//! ```

use std::fmt::Display;

use serde::Serialize;

use crate::LoadError;
use crate::validation::diagnostic::Diagnostic;
use crate::validation::{EntityLocator, ValidationContext, located_message, names_cited_entity};

// ── ReportEntry ───────────────────────────────────────────────────────────────

/// A single diagnostic entry in a [`ValidationReport`].
#[derive(Debug, Clone, Serialize)]
pub struct ReportEntry {
    /// `Debug` representation of the `ErrorKind` variant (e.g., `"FileNotFound"`).
    pub kind: String,
    /// Path to the file where the problem was detected, as a string.
    pub file: String,
    /// Optional identifier of the entity involved (e.g., `"hydro_042"`).
    pub entity: Option<String>,
    /// Human-readable description of the problem.
    pub message: String,
    /// The typed locator behind `entity`; `None` when the finding was recorded without one.
    #[serde(skip)]
    pub locator: Option<EntityLocator>,
    /// The typed finding behind `message`; `None` for warnings not built from validation.
    #[serde(skip)]
    pub diagnostic: Option<Diagnostic>,
}

impl ReportEntry {
    /// The entry as one line, `file (entity): message`; `(entity)` is left out when the entity is
    /// a plant or a bus that the message already cites.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::ReportEntry;
    ///
    /// let entry = ReportEntry {
    ///     kind: "ModelQuality".to_string(),
    ///     file: "system/hydros.json".to_string(),
    ///     entity: Some(r#"Hydro "FURNAS" (id=6)"#.to_string()),
    ///     message: r#"Hydro "FURNAS" (id=6): max_storage_hm3 is 0"#.to_string(),
    ///     locator: None,
    ///     diagnostic: None,
    /// };
    /// assert_eq!(
    ///     entry.line(),
    ///     r#"system/hydros.json: Hydro "FURNAS" (id=6): max_storage_hm3 is 0"#
    /// );
    /// ```
    #[must_use]
    pub fn line(&self) -> String {
        self.line_at(self.entity.as_deref(), &self.message)
    }

    /// The entry's line with `entity` and `text` in place of its own; `(entity)` is left out when
    /// the entry's own entity and English message say so, whatever the language of the given ones.
    #[must_use]
    pub fn line_at(&self, entity: Option<&str>, text: impl Display) -> String {
        let entity = entity.filter(|_| !names_cited_entity(self.entity.as_deref(), &self.message));
        located_message(&self.file, entity, &text.to_string())
    }
}

// ── ValidationReport ─────────────────────────────────────────────────────────

/// A structured summary of all validation diagnostics collected by a
/// [`ValidationContext`].
///
/// Produced by [`generate_report`] and serializable to JSON via [`to_json`].
///
/// [`to_json`]: ValidationReport::to_json
#[derive(Debug, Clone, Serialize)]
pub struct ValidationReport {
    /// Total number of error-severity diagnostics.
    pub error_count: usize,
    /// Total number of warning-severity diagnostics.
    pub warning_count: usize,
    /// All error-severity diagnostics.
    pub errors: Vec<ReportEntry>,
    /// All warning-severity diagnostics.
    pub warnings: Vec<ReportEntry>,
}

impl ValidationReport {
    /// Serialize this report to a pretty-printed JSON string.
    ///
    /// # Errors
    ///
    /// Returns [`LoadError::ParseError`] with path `"<report>"` if `serde_json`
    /// fails to serialize the report. This should not occur in practice given
    /// the types used in [`ValidationReport`].
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::validation::ValidationContext;
    /// use novomodelo_io::generate_report;
    ///
    /// let ctx = ValidationContext::new();
    /// let report = generate_report(&ctx);
    /// let json = report.to_json().unwrap();
    /// assert!(json.contains("error_count"));
    /// assert!(json.contains("errors"));
    /// assert!(json.contains("warnings"));
    /// ```
    pub fn to_json(&self) -> Result<String, LoadError> {
        serde_json::to_string_pretty(self).map_err(|e| LoadError::report_serialization(&e))
    }
}

// ── generate_report ───────────────────────────────────────────────────────────

/// Convert a [`ValidationContext`] into a [`ValidationReport`].
///
/// Borrows `ctx` so the caller can still call
/// [`ValidationContext::into_result`] afterward.
///
/// # Examples
///
/// ```
/// use novomodelo_io::validation::ValidationContext;
/// use novomodelo_io::validation::diagnostic::{
///     ReferentialDiagnostic, SchemaDiagnostic, StructuralDiagnostic,
/// };
/// use novomodelo_io::{JsonSyntaxError, ParseDetail, generate_report};
///
/// let mut ctx = ValidationContext::new();
/// ctx.record(
///     "system/hydros.json",
///     None::<&str>,
///     StructuralDiagnostic::RequiredFileMissing {
///         file: "system/hydros.json",
///     },
/// );
/// ctx.record(
///     "stages.json",
///     None::<&str>,
///     SchemaDiagnostic::FileUnparsable {
///         detail: ParseDetail::Json(JsonSyntaxError::from_serde_json(
///             &serde::de::Error::custom("unexpected token"),
///         )),
///     },
/// );
/// ctx.record(
///     "constraints/generic_constraints.json",
///     Some("GenericConstraint 1 term[0]"),
///     ReferentialDiagnostic::UndeclaredStubContract {
///         constraint_id: 1,
///         term_index: 0,
///         contract_id: 3,
///     },
/// );
///
/// let report = generate_report(&ctx);
/// assert_eq!(report.error_count, 2);
/// assert_eq!(report.warning_count, 1);
/// ```
#[must_use]
pub fn generate_report(ctx: &ValidationContext) -> ValidationReport {
    let errors: Vec<ReportEntry> = ctx
        .errors()
        .into_iter()
        .map(|entry| ReportEntry {
            kind: format!("{:?}", entry.kind()),
            file: entry.file.display().to_string(),
            entity: entry.entity.clone(),
            message: entry.message(),
            locator: entry.locator().cloned(),
            diagnostic: Some(entry.diagnostic().clone()),
        })
        .collect();

    let warnings: Vec<ReportEntry> = ctx
        .warnings()
        .into_iter()
        .map(|entry| ReportEntry {
            kind: format!("{:?}", entry.kind()),
            file: entry.file.display().to_string(),
            entity: entry.entity.clone(),
            message: entry.message(),
            locator: entry.locator().cloned(),
            diagnostic: Some(entry.diagnostic().clone()),
        })
        .collect();

    let error_count = errors.len();
    let warning_count = warnings.len();

    ValidationReport {
        error_count,
        warning_count,
        errors,
        warnings,
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::validation::ValidationContext;
    use crate::validation::diagnostic::{
        ReferentialDiagnostic, SchemaDiagnostic, StructuralDiagnostic,
    };
    use crate::{JsonSyntaxError, ParseDetail};

    fn make_context_with_errors_and_warnings() -> ValidationContext {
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
            Some("stage_001"),
            SchemaDiagnostic::FileUnparsable {
                detail: ParseDetail::Json(JsonSyntaxError::from_serde_json(
                    &serde::de::Error::custom("unexpected token at line 42"),
                )),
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
        ctx
    }

    #[test]
    fn test_generate_report_errors_and_warnings() {
        let ctx = make_context_with_errors_and_warnings();
        let report = generate_report(&ctx);

        assert_eq!(report.error_count, 2);
        assert_eq!(report.warning_count, 1);
        assert_eq!(report.errors.len(), 2);
        assert_eq!(report.warnings.len(), 1);
    }

    #[test]
    fn report_entries_carry_the_locator() {
        let locator = EntityLocator::Season { id: 2 };
        let mut ctx = ValidationContext::new();
        ctx.record_at(
            "system/seasons.json",
            locator.clone(),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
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

        let report = generate_report(&ctx);
        assert_eq!(report.warnings.len(), 2);
        assert_eq!(report.warnings[0].locator, Some(locator));
        assert_eq!(report.warnings[1].locator, None);
        assert!(!report.to_json().unwrap().contains("locator"));
    }

    #[test]
    fn test_generate_report_empty_context() {
        let ctx = ValidationContext::new();
        let report = generate_report(&ctx);

        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
        assert!(report.errors.is_empty());
        assert!(report.warnings.is_empty());
    }

    #[test]
    fn test_report_to_json_valid() {
        let ctx = make_context_with_errors_and_warnings();
        let report = generate_report(&ctx);
        let json = report.to_json().unwrap();

        assert!(json.contains("\"error_count\""));
        assert!(json.contains("\"errors\""));
        assert!(json.contains("\"warnings\""));
        assert!(json.contains("\"warning_count\""));
    }

    #[test]
    fn test_report_entry_fields() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            Some("hydro_042"),
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );
        let report = generate_report(&ctx);

        assert_eq!(report.errors.len(), 1);
        let entry = &report.errors[0];

        assert_eq!(entry.kind, "FileNotFound");
        assert!(entry.file.contains("system/hydros.json"));
        assert_eq!(entry.entity.as_deref(), Some("hydro_042"));
        assert_eq!(
            entry.message,
            "required file 'system/hydros.json' not found in case directory"
        );
    }

    #[test]
    fn test_generate_report_does_not_consume_context() {
        let mut ctx = ValidationContext::new();
        ctx.record(
            "system/hydros.json",
            None::<&str>,
            StructuralDiagnostic::RequiredFileMissing {
                file: "system/hydros.json",
            },
        );

        let report = generate_report(&ctx);
        assert_eq!(report.error_count, 1);

        assert!(ctx.into_result().is_err());
    }

    #[test]
    fn report_json_omits_the_typed_diagnostic() {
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
        let report = generate_report(&ctx);
        assert!(report.warnings[0].diagnostic.is_some());

        let json: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
        let entry = json["warnings"][0].as_object().unwrap();
        let mut keys: Vec<&str> = entry.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["entity", "file", "kind", "message"]);
    }
}
