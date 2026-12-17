//! Validation infrastructure for the novomodelo-io loading pipeline.
//!
//! This module provides the [`ValidationContext`] collector that every validation layer
//! reports into, the [`ErrorKind`] and [`Severity`] enums, and the [`rules`] table. A layer
//! adds a finding only through [`ValidationContext::record`] or [`ValidationContext::record_at`],
//! with a typed [`diagnostic::Diagnostic`] whose rule, one of [`rules::RULES`], supplies the
//! finding's kind and severity.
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
use self::referential::EntityLocator;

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
    locator: Option<EntityLocator>,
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

    /// The typed locator the finding was recorded at, if any.
    #[must_use]
    pub fn locator(&self) -> Option<&EntityLocator> {
        self.locator.as_ref()
    }

    /// The finding as one `[Kind] file (entity): text` line; `(entity)` is left out when the recorded
    /// entity is a plant or a bus that the finding's English text already cites.
    #[must_use]
    pub fn line(&self, text: impl std::fmt::Display) -> String {
        self.line_at(self.entity.as_deref(), text)
    }

    /// The finding's line with `entity` and `text` in place of the recorded ones; `(entity)` is left out
    /// when the recorded entity and the English text say so, whatever the language of `entity` and `text`.
    #[must_use]
    pub fn line_at(&self, entity: Option<&str>, text: impl std::fmt::Display) -> String {
        let cited = names_cited_entity(self.entity.as_deref(), &self.message());
        let line = located_message(
            &self.file.display().to_string(),
            entity,
            &text.to_string(),
            cited,
        );
        format!("[{:?}] {line}", self.kind())
    }
}

/// Whether `entity` is a plant or a bus that the English `message` already cites.
pub(crate) fn names_cited_entity(entity: Option<&str>, message: &str) -> bool {
    entity.is_some_and(|entity| is_plant_or_bus(entity) && cites(message, entity))
}

/// A diagnostic's `file (entity): message` text, without `(entity)` when `cited` (the entity is a
/// plant or a bus that the message already cites), so a line names it once.
pub(crate) fn located_message(
    file: &str,
    entity: Option<&str>,
    message: &str,
    cited: bool,
) -> String {
    match entity {
        Some(entity) if !cited => format!("{file} ({entity}): {message}"),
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
        self.push(file.into(), entity.map(Into::into), None, diagnostic.into());
    }

    /// Adds a typed diagnostic at `locator`; the recorded entity is the locator's `Display`.
    pub fn record_at(
        &mut self,
        file: impl Into<PathBuf>,
        locator: EntityLocator,
        diagnostic: impl Into<Diagnostic>,
    ) {
        self.push(
            file.into(),
            Some(locator.to_string()),
            Some(locator),
            diagnostic.into(),
        );
    }

    fn push(
        &mut self,
        file: PathBuf,
        entity: Option<String>,
        locator: Option<EntityLocator>,
        diagnostic: Diagnostic,
    ) {
        self.entries.push(ValidationEntry {
            file,
            entity,
            locator,
            diagnostic,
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
    use std::path::Path;

    use super::diagnostic::{
        DimensionalDiagnostic, ProductivityResolutionDiagnostic, ReferentialDiagnostic,
        SchemaDiagnostic, SobolDiagnostic, StructuralDiagnostic,
    };
    use super::*;
    use crate::schema_reason::common::CommonReason;
    use crate::{JsonSyntaxError, ParseDetail, SchemaReason};
    use novomodelo_core::{EntityId, EntityLabel};

    #[test]
    fn record_at_records_the_locator_and_its_display() {
        let undeclared = |location| ReferentialDiagnostic::UndeclaredEntity {
            location,
            target_entity: "Bus",
            id: 9,
            field: "bus_id",
        };
        let hydro = EntityLocator::Entity {
            entity_type: "Hydro",
            id: 3,
        };
        let season = EntityLocator::Season { id: 2 };

        let mut ctx = ValidationContext::new();
        ctx.record_at(
            "system/hydros.json",
            hydro.clone(),
            undeclared(hydro.clone()),
        );
        ctx.record_at(
            "system/seasons.json",
            season.clone(),
            undeclared(season.clone()),
        );
        ctx.record(
            "system/buses.json",
            Some("x"),
            ReferentialDiagnostic::UndeclaredStubContract {
                constraint_id: 1,
                term_index: 0,
                contract_id: 3,
            },
        );

        let entries: Vec<_> = ctx.errors().into_iter().chain(ctx.warnings()).collect();
        assert_eq!(entries[0].entity.as_deref(), Some("Hydro 3"));
        assert_eq!(entries[0].locator(), Some(&hydro));
        assert_eq!(entries[1].entity.as_deref(), Some("Season 2"));
        assert_eq!(entries[1].locator(), Some(&season));
        assert_eq!(entries[2].entity.as_deref(), Some("x"));
        assert_eq!(entries[2].locator(), None);
    }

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

    // (file under `src`, whitespace-free entity expression, why its value is a literal token)
    const LITERAL_TOKEN_ENTITY_EXPRESSIONS: &[(&str, &str, &str)] = &[
        (
            "validation/scalar_parameters.rs",
            "param.name.as_str()",
            "user-written name",
        ),
        (
            "validation/semantic/constraints.rs",
            "&constraint.name",
            "user-written name",
        ),
        (
            "validation/semantic/bus_deficit_overrides.rs",
            "key_entity(first)",
            "key=value row key",
        ),
        (
            "validation/semantic/post_study_calendar.rs",
            "key",
            "input key string",
        ),
        (
            "validation/semantic/post_study_format.rs",
            "missing",
            "input key string",
        ),
        (
            "validation/semantic/post_study_format.rs",
            "format.thermal_calendar_key()",
            "file key",
        ),
        (
            "validation/semantic/post_study_format.rs",
            "format.water_calendar_key()",
            "file key",
        ),
        (
            "validation/semantic/thermal.rs",
            "missing_commitments_entity(format,thermal_id)",
            "JSON path",
        ),
        (
            "validation/semantic/thermal.rs",
            "unanticipated_commitments_entity(format,history.thermal_id)",
            "JSON path",
        ),
    ];

    fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = std::fs::read_dir(dir)
            .map_err(|err| format!("{}: {err}", dir.display()))
            .unwrap();
        for entry in entries {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_sources(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    fn non_test_source(text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let test_module = (0..lines.len()).find(|&i| {
            lines[i].trim() == "#[cfg(test)]"
                && lines[i + 1..]
                    .iter()
                    .find(|line| !line.trim_start().starts_with("#["))
                    .is_some_and(|line| line.trim_start().starts_with("mod tests"))
        });
        lines[..test_module.unwrap_or(lines.len())]
            .iter()
            .map(|line| {
                if line.trim_start().starts_with("//") {
                    ""
                } else {
                    line
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn without_whitespace(text: &str) -> String {
        let (mut out, mut in_literal, mut chars) = (String::new(), false, text.chars());
        while let Some(c) = chars.next() {
            if in_literal {
                out.push(c);
                match c {
                    '\\' => out.extend(chars.next()),
                    '"' => in_literal = false,
                    _ => {}
                }
            } else if c == '"' {
                in_literal = true;
                out.push(c);
            } else if !c.is_whitespace() {
                out.push(c);
            }
        }
        out
    }

    fn top_level_parts(text: &str, from: usize, end: char) -> Vec<&str> {
        let (mut parts, mut depth, mut start) = (Vec::new(), 0usize, from);
        let mut chars = text[from..].char_indices().map(|(i, c)| (from + i, c));
        while let Some((i, c)) = chars.next() {
            match c {
                '"' => {
                    while let Some((_, quoted)) = chars.next() {
                        match quoted {
                            '\\' => {
                                chars.next();
                            }
                            '"' => break,
                            _ => {}
                        }
                    }
                }
                _ if c == end && depth == 0 => {
                    parts.push(&text[start..i]);
                    return parts;
                }
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth = depth.checked_sub(1).unwrap(),
                ',' if depth == 0 => {
                    parts.push(&text[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        unreachable!("no `{end}` closes the text opened at byte {from}");
    }

    fn bound_expression(inner: &str, preceding: &str) -> String {
        let name = inner.strip_prefix('&').unwrap_or(inner);
        let name = name.strip_suffix(".clone()").unwrap_or(name);
        if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return inner.to_owned();
        }
        let binding = format!("let {name} =");
        match preceding.rfind(&binding) {
            Some(at) => without_whitespace(top_level_parts(preceding, at + binding.len(), ';')[0]),
            None => inner.to_owned(),
        }
    }

    fn leading_literal(expression: &str) -> Option<&str> {
        let quoted = expression
            .strip_prefix("format!(")
            .unwrap_or(expression)
            .strip_prefix('"')?;
        let mut chars = quoted.char_indices();
        while let Some((i, c)) = chars.next() {
            match c {
                '\\' => {
                    chars.next();
                }
                '"' => return Some(&quoted[..i]),
                _ => {}
            }
        }
        None
    }

    fn prose_rule(literal: &str) -> Option<&'static str> {
        let (upper, lower) = (
            |c: char| c.is_ascii_uppercase(),
            |c: char| c.is_ascii_lowercase(),
        );
        let letters = literal.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let lowers = literal.trim_start_matches(lower);
        if literal.starts_with(upper) && letters.starts_with(' ') {
            return Some("P1");
        }
        if lowers.len() < literal.len() && (lowers.starts_with(" {") || lowers.starts_with(" '")) {
            return Some("P2");
        }
        let after_group = literal
            .strip_prefix('{')
            .and_then(|rest| rest.split_once('}'))
            .and_then(|(_, rest)| rest.strip_prefix(' '));
        if after_group.is_some_and(|rest| {
            let word_end = rest.trim_start_matches(lower);
            rest.starts_with('{') || (word_end.len() < rest.len() && word_end.starts_with(' '))
        }) {
            return Some("P3");
        }
        (literal.contains("CorrelationEntity(") || literal.contains(" unit group ")).then_some("P4")
    }

    #[test]
    fn prose_entities_are_recorded_with_a_locator() {
        let src = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
        let mut files = Vec::new();
        rust_sources(src, &mut files);
        files.sort();

        let (mut records, mut located) = (0, 0);
        let mut offenders = Vec::new();
        let mut allowlist_used = vec![false; LITERAL_TOKEN_ENTITY_EXPRESSIONS.len()];
        for path in files {
            let rel = path.strip_prefix(src).unwrap().to_str().unwrap();
            let text = non_test_source(
                &std::fs::read_to_string(&path)
                    .map_err(|err| format!("{}: {err}", path.display()))
                    .unwrap(),
            );
            located += text.matches(".record_at(").count();
            for (at, call) in text.match_indices(".record(") {
                records += 1;
                let line = text[..at].matches('\n').count() + 1;
                let args = top_level_parts(&text, at + call.len(), ')');
                let entity = without_whitespace(args[1]);
                if entity == "None" || entity.starts_with("None::<") {
                    continue;
                }
                let inner = entity
                    .strip_prefix("Some(")
                    .and_then(|some| some.strip_suffix(')'))
                    .unwrap_or(&entity);
                let expression = bound_expression(inner, &text[..at]);
                if let Some(literal) = leading_literal(&expression) {
                    if let Some(rule) = prose_rule(literal) {
                        offenders.push(format!("{rel}:{line}: {literal} ({rule})"));
                    }
                } else if let Some(i) = LITERAL_TOKEN_ENTITY_EXPRESSIONS
                    .iter()
                    .position(|(file, allowed, _)| *file == rel && *allowed == expression)
                {
                    allowlist_used[i] = true;
                } else {
                    offenders.push(format!(
                        "{rel}:{line}: {expression} (unclassified expression)"
                    ));
                }
            }
        }

        assert!(
            records >= 80,
            "scanned {records} `.record(` calls, expected at least 80"
        );
        assert!(
            located >= 85,
            "scanned {located} `.record_at(` calls, expected at least 85"
        );
        assert!(
            offenders.is_empty(),
            "entities recorded without a typed locator:\n{}",
            offenders.join("\n")
        );
        let unused: Vec<_> = LITERAL_TOKEN_ENTITY_EXPRESSIONS
            .iter()
            .zip(allowlist_used)
            .filter(|(_, used)| !used)
            .map(|((file, expression, _), _)| format!("{file}: {expression}"))
            .collect();
        assert!(
            unused.is_empty(),
            "allowlisted entity expressions no longer recorded:\n{}",
            unused.join("\n")
        );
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
            assert_eq!(
                located_message(
                    "f.json",
                    Some(entity),
                    message,
                    names_cited_entity(Some(entity), message)
                ),
                expected
            );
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
            assert_eq!(
                located_message(
                    "f.json",
                    entity,
                    message,
                    names_cited_entity(entity, message)
                ),
                expected
            );
        }
    }

    #[test]
    fn a_localized_line_follows_the_english_cited_decision() {
        let furnas = EntityLabel::hydro("FURNAS", EntityId(5));
        let mut ctx = ValidationContext::new();
        ctx.record_at(
            "system/fpha_hyperplanes.parquet",
            EntityLocator::Labelled {
                label: furnas.clone(),
            },
            DimensionalDiagnostic::FphaHyperplanesMissing {
                hydro: furnas.clone(),
            },
        );
        ctx.record_at(
            "constraints/ncs_bounds.parquet",
            EntityLocator::Labelled { label: furnas },
            ReferentialDiagnostic::NcsBoundsInvalidStage {
                row: 0,
                stage_id: 9,
            },
        );
        let entries = ctx.errors();
        let uhe = r#"UHE "FURNAS" (id=5)"#;

        assert_eq!(
            entries[0].line_at(Some(uhe), format!("{uhe}: sem hiperplanos FPHA")),
            format!(
                "[DimensionMismatch] system/fpha_hyperplanes.parquet: {uhe}: sem hiperplanos FPHA"
            )
        );
        assert_eq!(
            entries[1].line_at(Some(uhe), "estagio invalido"),
            format!("[InvalidReference] constraints/ncs_bounds.parquet ({uhe}): estagio invalido")
        );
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
