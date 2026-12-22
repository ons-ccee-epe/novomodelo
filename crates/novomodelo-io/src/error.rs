//! Error types for the `novomodelo-io` loading pipeline.
//!
//! [`LoadError`] is the primary error type returned by [`crate::load_case`] and every
//! internal parsing function. Each variant carries enough context for the caller to
//! produce a diagnostic message without re-reading the input files.

use std::io::Error;
use std::path::{Path, PathBuf};

use novomodelo_core::EntityLabel;

use crate::constraint_reason::ConstraintReason;
use crate::parse_detail::{JsonSyntaxError, ParseDetail};
use crate::schema_reason::SchemaReason;

/// Errors that can occur during case loading.
///
/// Variants are ordered by the pipeline phase in which they typically occur:
/// I/O read → parse → schema validation → semantic constraint validation.
///
/// # Examples
///
/// ```
/// use novomodelo_io::LoadError;
/// use novomodelo_io::schema_reason::{SchemaReason, common::CommonReason};
/// use std::path::PathBuf;
///
/// let err = LoadError::SchemaError {
///     path: PathBuf::from("system/hydros.json"),
///     field: "bus_id".to_string(),
///     reason: SchemaReason::Common(Box::new(CommonReason::ValueNull)),
/// };
/// assert!(err.to_string().contains("bus_id"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// Filesystem read failure (file not found, permission denied, I/O error).
    #[error("I/O error reading {path}: {source}")]
    IoError {
        /// File that could not be read.
        path: PathBuf,
        /// Underlying I/O error.
        source: Error,
    },

    /// JSON or Parquet parsing failure (malformed content, encoding error).
    #[error("parse error in {path}: {detail}")]
    ParseError {
        /// File that failed to parse.
        path: PathBuf,
        /// Classified description of the parse failure.
        detail: ParseDetail,
    },

    /// Schema validation failure (missing required field, wrong type, value out of range).
    #[error("schema error in {path}, field {field}: {reason}")]
    SchemaError {
        /// File containing the invalid entry.
        path: PathBuf,
        /// Dot-separated field path within the JSON object (e.g., `"hydros[3].bus_id"`).
        field: String,
        /// Why the entry violates its schema.
        reason: SchemaReason,
    },

    /// Semantic constraint violation (acyclic cascade, complete coverage, consistency).
    #[error("constraint violation: {reason}")]
    ConstraintError {
        /// Why the constraint failed.
        reason: ConstraintReason,
    },
}

// The budget is the Linux layout: `PathBuf` is 8 bytes larger on Windows.
#[cfg(not(windows))]
const _: () = assert!(std::mem::size_of::<LoadError>() <= 128);

impl LoadError {
    /// Construct an [`LoadError::IoError`] wrapping an [`std::io::Error`] with path context.
    ///
    /// Do **not** implement `From<std::io::Error>` instead — that conversion loses
    /// the path context required for diagnostic messages.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::LoadError;
    /// use std::io;
    ///
    /// let io_err = io::Error::new(io::ErrorKind::NotFound, "no such file");
    /// let err = LoadError::io("system/hydros.json", io_err);
    /// assert!(err.to_string().contains("system/hydros.json"));
    /// ```
    pub fn io(path: impl AsRef<Path>, source: Error) -> Self {
        Self::IoError {
            path: path.as_ref().to_path_buf(),
            source,
        }
    }

    /// Construct a [`LoadError::ParseError`] from a failed JSON deserialization of `path`.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::LoadError;
    ///
    /// let e = serde_json::from_str::<u32>("{").unwrap_err();
    /// let err = LoadError::json("stages.json", &e);
    /// assert!(err.to_string().contains(&e.to_string()));
    /// ```
    pub fn json(path: impl Into<PathBuf>, err: &serde_json::Error) -> Self {
        Self::ParseError {
            path: path.into(),
            detail: ParseDetail::Json(JsonSyntaxError::from_serde_json(err)),
        }
    }

    /// Construct a [`LoadError::ParseError`] from a Parquet or Arrow read failure on `path`.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::LoadError;
    ///
    /// let err = LoadError::parquet("inflows.parquet", "invalid footer");
    /// assert!(err.to_string().contains("invalid footer"));
    /// ```
    pub fn parquet(path: impl Into<PathBuf>, err: impl std::fmt::Display) -> Self {
        Self::ParseError {
            path: path.into(),
            detail: ParseDetail::Parquet(err.to_string()),
        }
    }

    /// Construct a [`LoadError::ParseError`] for a failed serialization of the validation report.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_io::LoadError;
    ///
    /// let e = serde_json::from_str::<u32>("{").unwrap_err();
    /// let err = LoadError::report_serialization(&e);
    /// assert!(err.to_string().contains("JSON serialization failed"));
    /// ```
    #[must_use]
    pub fn report_serialization(err: &serde_json::Error) -> Self {
        Self::ParseError {
            path: PathBuf::from("<report>"),
            detail: ParseDetail::ReportSerialization(JsonSyntaxError::from_serde_json(err)),
        }
    }

    /// Cites the entity a [`LoadError::SchemaError`] is about in its reason;
    /// other variants pass through.
    #[must_use]
    pub fn citing(self, label: EntityLabel) -> Self {
        match self {
            Self::SchemaError {
                path,
                field,
                reason,
            } => Self::SchemaError {
                path,
                field,
                reason: SchemaReason::Cited {
                    entity: label,
                    reason: Box::new(reason),
                },
            },
            other => other,
        }
    }

    /// The stable `--json` classifier string for this variant — the single map
    /// both `novomodelo validate --json` and `novomodelo.io.validate` draw `kind` from.
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            Self::IoError { .. } => "IoError",
            Self::ParseError { .. } => "ParseError",
            Self::SchemaError { .. } => "SchemaError",
            Self::ConstraintError { .. } => "ConstraintError",
        }
    }

    /// The reason text of a [`LoadError::SchemaError`]; `None` for every other variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn schema_message(&self) -> Option<String> {
        match self {
            Self::SchemaError { reason, .. } => Some(reason.to_string()),
            Self::IoError { .. } | Self::ParseError { .. } | Self::ConstraintError { .. } => None,
        }
    }
}

/// Extract a field-name hint (the first backtick-quoted identifier) from a
/// `serde_json` error message, or `"<unknown>"` when none is present.
pub(crate) fn extract_field_from_serde_msg(msg: &str) -> String {
    if let Some(start) = msg.find('`')
        && let Some(end) = msg[start + 1..].find('`')
    {
        return msg[start + 1..start + 1 + end].to_string();
    }
    "<unknown>".to_string()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use novomodelo_core::{EntityId, ValidationError};
    use std::io;

    fn required_field_reason() -> SchemaReason {
        SchemaReason::Deserializer(JsonSyntaxError::from_serde_json(&serde::de::Error::custom(
            "required field is missing",
        )))
    }

    #[test]
    fn test_load_error_io_display() {
        let io_err = io::Error::new(io::ErrorKind::NotFound, "no such file or directory");
        let err = LoadError::io("system/hydros.json", io_err);
        let display = err.to_string();
        assert!(
            display.contains("system/hydros.json"),
            "display should contain path, got: {display}"
        );
        assert!(
            display.contains("no such file or directory"),
            "display should contain source message, got: {display}"
        );
    }

    #[test]
    fn test_load_error_parse_display() {
        let err = LoadError::parquet("stages.json", "unexpected end of input");
        let display = err.to_string();
        assert!(
            display.contains("stages.json"),
            "display should contain path, got: {display}"
        );
        assert!(
            display.contains("unexpected end of input"),
            "display should contain message, got: {display}"
        );
    }

    #[test]
    fn test_load_error_schema_display() {
        let err = LoadError::SchemaError {
            path: PathBuf::from("system/hydros.json"),
            field: "bus_id".to_string(),
            reason: required_field_reason(),
        };
        let display = err.to_string();
        assert!(
            display.contains("system/hydros.json"),
            "display should contain path, got: {display}"
        );
        assert!(
            display.contains("bus_id"),
            "display should contain field name, got: {display}"
        );
        assert!(
            display.contains("required field is missing"),
            "display should contain message, got: {display}"
        );
    }

    #[test]
    fn schema_message_returns_the_schema_text() {
        let schema = LoadError::SchemaError {
            path: PathBuf::from("system/hydros.json"),
            field: "bus_id".to_string(),
            reason: required_field_reason(),
        };
        assert_eq!(
            schema.schema_message().as_deref(),
            Some("required field is missing")
        );
        assert_eq!(
            LoadError::parquet("stages.json", "bad footer").schema_message(),
            None
        );
    }

    #[test]
    fn citing_prefixes_the_schema_reason_and_passes_other_errors_through() {
        let schema = LoadError::SchemaError {
            path: PathBuf::from("system/hydros.json"),
            field: "bus_id".to_string(),
            reason: required_field_reason(),
        };
        assert_eq!(
            schema
                .citing(EntityLabel::hydro("LAJES", EntityId(124)))
                .schema_message()
                .as_deref(),
            Some("Hydro \"LAJES\" (id=124): required field is missing")
        );
        let io_err = LoadError::io("system/hydros.json", io::Error::other("unreadable"));
        assert_eq!(
            io_err
                .citing(EntityLabel::hydro("LAJES", EntityId(124)))
                .kind(),
            "IoError"
        );
    }

    #[test]
    fn test_load_error_is_std_error() {
        let err = LoadError::ConstraintError {
            reason: ConstraintReason::SystemBuild(vec![ValidationError::CascadeCycle {
                cycle_ids: vec![EntityId(1), EntityId(2)],
            }]),
        };
        let dyn_err: &dyn std::error::Error = &err;
        assert!(dyn_err.source().is_none());
        assert!(err.to_string().contains("hydro cascade contains a cycle"));
    }

    #[test]
    fn test_load_error_kind_is_exhaustive() {
        assert_eq!(
            LoadError::IoError {
                path: PathBuf::from("x"),
                source: io::Error::new(io::ErrorKind::NotFound, "x"),
            }
            .kind(),
            "IoError"
        );
        assert_eq!(LoadError::parquet("x", "x").kind(), "ParseError");
        assert_eq!(
            LoadError::SchemaError {
                path: PathBuf::from("x"),
                field: "x".to_string(),
                reason: required_field_reason(),
            }
            .kind(),
            "SchemaError"
        );
        assert_eq!(
            LoadError::ConstraintError {
                reason: ConstraintReason::SchemaPhaseIncomplete,
            }
            .kind(),
            "ConstraintError"
        );
    }

    #[test]
    fn test_load_error_io_helper() {
        let io_err = io::Error::new(io::ErrorKind::PermissionDenied, "permission denied");
        let err = LoadError::io("config.json", io_err);
        assert!(matches!(err, LoadError::IoError { .. }));
        let display = err.to_string();
        assert!(display.contains("config.json"));
        assert!(display.contains("permission denied"));
    }
}
