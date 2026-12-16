//! Parsing for `system/loads.json` — load registry.
//!
//! [`parse_loads`] reads the file from the case directory and returns a
//! validated `Vec<Load>` sorted by `id`.
//!
//! This file is **optional** — callers should use the [`super::load_loads`]
//! wrapper which accepts `Option<&Path>` and returns `Ok(Vec::new())` when the
//! file is absent.
//!
//! ## JSON structure
//!
//! ```json
//! {
//!   "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/loads.schema.json",
//!   "loads": [
//!     { "id": 0, "name": "SE", "bus_id": 0 }
//!   ]
//! }
//! ```
//!
//! ## Validation
//!
//! 1. No two loads share the same `id`.
//! 2. `name` is not empty.
//!
//! Cross-reference validation (checking that `bus_id` exists in the bus
//! registry) is deferred to Layer 3.

use novomodelo_core::{EntityId, Load};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;

use crate::LoadError;

/// Root object of `loads.json`.
#[derive(Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct RawLoadFile {
    /// `$schema` field — informational, not validated.
    #[serde(rename = "$schema")]
    _schema: Option<String>,
    /// Array of load entries.
    loads: Vec<RawLoad>,
}

/// A single load entry.
#[derive(Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(crate) struct RawLoad {
    /// Load identifier. Must be unique within the file.
    id: i32,
    /// Human-readable load name. Must not be empty.
    name: String,
    /// Bus at which this load is served.
    bus_id: i32,
}

/// Load and validate `system/loads.json` from `path`.
///
/// The result is sorted by `id` ascending, so parser output does not depend on
/// file row order (declaration-order invariance).
///
/// # Errors
///
/// | Condition                                          | Error variant              |
/// | -------------------------------------------------- | -------------------------- |
/// | File not found / read failure                      | [`LoadError::IoError`]     |
/// | Invalid JSON, unknown field or missing field       | [`LoadError::ParseError`]  |
/// | Duplicate `id` within the loads array              | [`LoadError::SchemaError`] |
/// | Empty `name`                                       | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::system::parse_loads;
/// use std::path::Path;
///
/// let loads = parse_loads(Path::new("case/system/loads.json")).unwrap();
/// ```
pub fn parse_loads(path: &Path) -> Result<Vec<Load>, LoadError> {
    let raw_text = std::fs::read_to_string(path).map_err(|e| LoadError::io(path, e))?;

    let raw: RawLoadFile =
        serde_json::from_str(&raw_text).map_err(|e| LoadError::parse(path, e.to_string()))?;

    validate_raw_loads(&raw.loads, path)?;

    let mut loads: Vec<Load> = raw
        .loads
        .into_iter()
        .map(|raw_load| Load {
            id: EntityId(raw_load.id),
            name: raw_load.name,
            bus_id: EntityId(raw_load.bus_id),
        })
        .collect();
    loads.sort_by_key(|load| load.id.0);
    Ok(loads)
}

fn validate_raw_loads(loads: &[RawLoad], path: &Path) -> Result<(), LoadError> {
    let mut seen = HashSet::new();
    for (i, load) in loads.iter().enumerate() {
        if !seen.insert(load.id) {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("loads[{i}].id"),
                message: format!("duplicate id {} in loads array", load.id),
            });
        }
        if load.name.is_empty() {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("loads[{i}].name"),
                message: "name must not be empty".to_string(),
            });
        }
    }
    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::test_support::write_json;

    #[test]
    fn test_parse_valid_loads_sorted_by_id() {
        let json = r#"{
          "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/loads.schema.json",
          "loads": [
            { "id": 2, "name": "NE", "bus_id": 1 },
            { "id": 0, "name": "SE", "bus_id": 0 },
            { "id": 1, "name": "SE industrial", "bus_id": 0 }
          ]
        }"#;
        let f = write_json(json);
        let loads = parse_loads(f.path()).unwrap();

        assert_eq!(
            loads,
            vec![
                Load {
                    id: EntityId(0),
                    name: "SE".to_string(),
                    bus_id: EntityId(0),
                },
                Load {
                    id: EntityId(1),
                    name: "SE industrial".to_string(),
                    bus_id: EntityId(0),
                },
                Load {
                    id: EntityId(2),
                    name: "NE".to_string(),
                    bus_id: EntityId(1),
                },
            ]
        );
    }

    #[test]
    fn test_declaration_order_invariance() {
        let forward = write_json(
            r#"{ "loads": [
              { "id": 0, "name": "A", "bus_id": 0 },
              { "id": 1, "name": "B", "bus_id": 1 }
            ] }"#,
        );
        let reversed = write_json(
            r#"{ "loads": [
              { "id": 1, "name": "B", "bus_id": 1 },
              { "id": 0, "name": "A", "bus_id": 0 }
            ] }"#,
        );
        assert_eq!(
            parse_loads(forward.path()).unwrap(),
            parse_loads(reversed.path()).unwrap()
        );
    }

    #[test]
    fn test_duplicate_id_is_schema_error_naming_the_file() {
        let f = write_json(
            r#"{ "loads": [
              { "id": 3, "name": "A", "bus_id": 0 },
              { "id": 3, "name": "B", "bus_id": 1 }
            ] }"#,
        );
        let err = parse_loads(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError {
                path,
                field,
                message,
            } => {
                assert_eq!(path, f.path());
                assert_eq!(field, "loads[1].id");
                assert!(message.contains("duplicate"), "got: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_unknown_field_is_parse_error_naming_the_file() {
        let f = write_json(r#"{ "loads": [ { "id": 0, "name": "A", "bus_id": 0, "mw": 1.0 } ] }"#);
        let err = parse_loads(f.path()).unwrap_err();
        match &err {
            LoadError::ParseError { path, message } => {
                assert_eq!(path, f.path());
                assert!(message.contains("mw"), "got: {message}");
            }
            other => panic!("expected ParseError, got: {other:?}"),
        }
    }

    #[test]
    fn test_missing_field_is_parse_error() {
        let f = write_json(r#"{ "loads": [ { "id": 0, "name": "A" } ] }"#);
        let err = parse_loads(f.path()).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError, got: {err:?}"
        );
    }

    #[test]
    fn test_empty_name_is_schema_error_naming_the_file() {
        let f = write_json(r#"{ "loads": [ { "id": 0, "name": "", "bus_id": 0 } ] }"#);
        let err = parse_loads(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { path, field, .. } => {
                assert_eq!(path, f.path());
                assert_eq!(field, "loads[0].name");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_empty_loads_array() {
        let f = write_json(r#"{ "loads": [] }"#);
        assert!(parse_loads(f.path()).unwrap().is_empty());
    }
}
