//! Parsing for `boundary_conditions.json` — the values a study needs at the
//! edges of its horizon, keyed by plant.
//!
//! [`parse_boundary_conditions_file`] reads the file and returns a
//! [`BoundaryConditionsFile`] in declaration order; the plants of the case only
//! name the plant an error cites. Sorting, resolving plant ids against
//! `hydros.json` and `thermals.json`, and `stage_id` against `stages.json`, is
//! left to the step that assembles the file into core types.
//!
//! ## JSON structure
//!
//! ```json
//! {
//!   "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/boundary_conditions.schema.json",
//!   "hydros": [
//!     {
//!       "hydro_id": 0,
//!       "storage_hm3": 80.0,
//!       "recent_inflows": [
//!         { "start_date": "2025-12-15", "end_date": "2026-01-01", "value_m3s": 12.0 }
//!       ],
//!       "past_defluences": [
//!         { "start_date": "2025-11-01", "end_date": "2026-01-01", "value_m3s": 20.0 }
//!       ]
//!     }
//!   ],
//!   "thermals": [
//!     {
//!       "thermal_id": 86,
//!       "commitments": [
//!         { "start_date": "2026-01-01", "end_date": "2026-02-01", "value_mw": 0.0 }
//!       ],
//!       "post_study_bounds": [
//!         { "stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 350.0 }
//!       ]
//!     }
//!   ]
//! }
//! ```

use std::collections::HashSet;
use std::path::Path;

use chrono::NaiveDate;
use novomodelo_core::{EntityId, Hydro, Thermal, hydro_label, thermal_label};
use serde::Deserialize;

use crate::LoadError;
use crate::boundary::checks::{
    check_bound_values, reject_duplicate_window_starts, reject_negative_window_values,
};
use crate::schema_reason::SchemaReason;
use crate::schema_reason::boundary::BoundaryReason;
use crate::schema_reason::common::CommonReason;
use crate::windowed_history::{WindowedRecord, parse_iso_date, validate_windowed_records};

// ── Intermediate serde types ──────────────────────────────────────────────────

/// Root object of `boundary_conditions.json`.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RawBoundaryConditionsFile {
    /// JSON schema URI — informational, not validated.
    #[serde(rename = "$schema")]
    _schema: Option<String>,

    /// Boundary values per hydro plant. A plant with none may be left out.
    /// Optional; defaults to empty.
    #[serde(default)]
    hydros: Vec<RawHydroBoundary>,

    /// Boundary values per thermal plant. A plant with none may be left out.
    /// Optional; defaults to empty.
    #[serde(default)]
    thermals: Vec<RawThermalBoundary>,
}

/// Boundary values of one hydro plant.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHydroBoundary {
    /// Hydro plant identifier. Must be unique within `hydros`.
    hydro_id: i32,

    /// Reservoir volume at the study start (hm³). Must be >= 0.0. Optional.
    storage_hm3: Option<f64>,

    /// Observed incremental inflow for partial periods before the study start,
    /// so a value may be negative. Windows must not overlap; adjacent windows
    /// (start == previous end) are accepted. Optional; defaults to empty.
    #[serde(default)]
    recent_inflows: Vec<RawWindowM3s>,

    /// Past release windows of the plant, on the pre-study calendar. Values
    /// must be >= 0.0. Windows must not overlap; adjacent windows (start ==
    /// previous end) are accepted. Optional; defaults to empty.
    #[serde(default)]
    past_defluences: Vec<RawWindowM3s>,
}

/// Boundary values of one thermal plant.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawThermalBoundary {
    /// Thermal plant identifier. Must be unique within `thermals`.
    thermal_id: i32,

    /// Committed MW windows decided before the study, covering the leading
    /// in-study delivery stages or the post-horizon deliveries. Windows must
    /// not overlap or share a `start_date`; adjacent windows (start ==
    /// previous end) are accepted. Optional; defaults to empty.
    #[serde(default)]
    commitments: Vec<RawWindowMw>,

    /// Cost and generation bounds per post-study stage the study decides. A
    /// `stage_id` may appear once per plant. Optional; defaults to empty.
    #[serde(default)]
    post_study_bounds: Vec<RawPostStudyBound>,
}

/// A `[start_date, end_date)` window carrying a flow rate in m³/s.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWindowM3s {
    /// Start of the window (inclusive), as an ISO 8601 date (YYYY-MM-DD).
    start_date: String,
    /// End of the window (exclusive), as an ISO 8601 date (YYYY-MM-DD). Must be
    /// after `start_date`.
    end_date: String,
    /// Average rate over the window (m³/s). Must be finite.
    value_m3s: f64,
}

/// A `[start_date, end_date)` window carrying a power rate in MW.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWindowMw {
    /// Start of the window (inclusive), as an ISO 8601 date (YYYY-MM-DD).
    start_date: String,
    /// End of the window (exclusive), as an ISO 8601 date (YYYY-MM-DD). Must be
    /// after `start_date`.
    end_date: String,
    /// Committed rate held constant over the window (MW). Must be finite.
    value_mw: f64,
}

/// Cost and generation bounds for one post-study stage of a thermal plant.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPostStudyBound {
    /// Id of an entry of `post_study_thermal_stages` in `stages.json`. That id
    /// follows the stage's position, so it changes when the study gains a stage.
    stage_id: i32,
    /// Fuel cost (`$/MWh`) at this stage. Must be finite.
    cost_per_mwh: f64,
    /// Lower bound of the delivered MW rate at this stage. Must be finite.
    min_mw: f64,
    /// Upper bound of the delivered MW rate at this stage. Must be finite and
    /// `>= min_mw`.
    max_mw: f64,
}

// ── Parsed types ──────────────────────────────────────────────────────────────

/// A validated `boundary_conditions.json`, in declaration order.
#[derive(Debug, PartialEq)]
pub(crate) struct BoundaryConditionsFile {
    pub(crate) hydros: Vec<HydroBoundary>,
    pub(crate) thermals: Vec<ThermalBoundary>,
}

/// Boundary values of one hydro plant.
#[derive(Debug, PartialEq)]
pub(crate) struct HydroBoundary {
    pub(crate) hydro_id: i32,
    pub(crate) storage_hm3: Option<f64>,
    pub(crate) recent_inflows: Vec<Window>,
    pub(crate) past_defluences: Vec<Window>,
}

/// Boundary values of one thermal plant.
#[derive(Debug, PartialEq)]
pub(crate) struct ThermalBoundary {
    pub(crate) thermal_id: i32,
    pub(crate) commitments: Vec<Window>,
    pub(crate) post_study_bounds: Vec<PostStudyBound>,
}

/// A `[start_date, end_date)` window and its rate (m³/s or MW by list).
#[derive(Debug, PartialEq)]
pub(crate) struct Window {
    pub(crate) start_date: NaiveDate,
    pub(crate) end_date: NaiveDate,
    pub(crate) value: f64,
}

/// Cost and generation bounds for one post-study stage.
#[derive(Debug, PartialEq)]
pub(crate) struct PostStudyBound {
    pub(crate) stage_id: i32,
    pub(crate) cost_per_mwh: f64,
    pub(crate) min_mw: f64,
    pub(crate) max_mw: f64,
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Load and validate `boundary_conditions.json` from `path`.
///
/// `hydros` and `thermals` are the plants of the case; an error about a plant cites it by the
/// name it has there.
///
/// # Errors
///
/// | Condition                                                      | Error variant              |
/// | -------------------------------------------------------------- | -------------------------- |
/// | File not found / read failure                                  | [`LoadError::IoError`]     |
/// | Invalid JSON, unknown key, missing required field              | [`LoadError::ParseError`]  |
/// | Repeated `hydro_id`, `thermal_id` or `stage_id`                | [`LoadError::SchemaError`] |
/// | Negative `storage_hm3` or `past_defluences` value              | [`LoadError::SchemaError`] |
/// | Invalid date, `end_date` not after `start_date`, overlap       | [`LoadError::SchemaError`] |
/// | Non-finite window or bound value, `min_mw > max_mw`            | [`LoadError::SchemaError`] |
/// | Two `commitments` of a plant sharing a `start_date`            | [`LoadError::SchemaError`] |
pub(crate) fn parse_boundary_conditions_file(
    path: &Path,
    hydros: &[Hydro],
    thermals: &[Thermal],
) -> Result<BoundaryConditionsFile, LoadError> {
    let raw_text = std::fs::read_to_string(path).map_err(|e| LoadError::io(path, e))?;

    let raw: RawBoundaryConditionsFile =
        serde_json::from_str(&raw_text).map_err(|e| LoadError::json(path, &e))?;

    if let Some((k, id)) = first_duplicate(raw.hydros.iter().map(|hydro| hydro.hydro_id)) {
        return Err(duplicate_id_error(k, id, "hydros", "hydro_id", path)
            .citing(hydro_label(hydros, EntityId(id))));
    }
    if let Some((k, id)) = first_duplicate(raw.thermals.iter().map(|thermal| thermal.thermal_id)) {
        return Err(duplicate_id_error(k, id, "thermals", "thermal_id", path)
            .citing(thermal_label(thermals, EntityId(id))));
    }

    let hydro_boundaries = raw
        .hydros
        .iter()
        .enumerate()
        .map(|(k, hydro)| {
            convert_hydro(k, hydro, path)
                .map_err(|e| e.citing(hydro_label(hydros, EntityId(hydro.hydro_id))))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let thermal_boundaries = raw
        .thermals
        .iter()
        .enumerate()
        .map(|(k, thermal)| {
            convert_thermal(k, thermal, path)
                .map_err(|e| e.citing(thermal_label(thermals, EntityId(thermal.thermal_id))))
        })
        .collect::<Result<Vec<_>, _>>()?;

    Ok(BoundaryConditionsFile {
        hydros: hydro_boundaries,
        thermals: thermal_boundaries,
    })
}

// ── Validation and conversion ─────────────────────────────────────────────────

fn convert_hydro(
    k: usize,
    raw: &RawHydroBoundary,
    path: &Path,
) -> Result<HydroBoundary, LoadError> {
    if let Some(storage) = raw.storage_hm3.filter(|storage| *storage < 0.0) {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{k}].storage_hm3"),
            reason: SchemaReason::Common(Box::new(CommonReason::MustBeNonNegative {
                name: "storage_hm3".to_owned(),
                value: storage,
            })),
        });
    }

    let recent_surface = format!("hydros[{k}].recent_inflows");
    let recent_inflows = parse_windows(
        raw.hydro_id,
        raw.recent_inflows
            .iter()
            .map(|w| (w.start_date.as_str(), w.end_date.as_str(), w.value_m3s)),
        &recent_surface,
        path,
    )?;
    validate_windowed_records(
        &recent_inflows,
        &recent_surface,
        "hydro_id",
        "value_m3s",
        path,
    )?;

    let defluence_surface = format!("hydros[{k}].past_defluences");
    let past_defluences = parse_windows(
        raw.hydro_id,
        raw.past_defluences
            .iter()
            .map(|w| (w.start_date.as_str(), w.end_date.as_str(), w.value_m3s)),
        &defluence_surface,
        path,
    )?;
    validate_windowed_records(
        &past_defluences,
        &defluence_surface,
        "hydro_id",
        "value_m3s",
        path,
    )?;
    reject_negative_window_values(&past_defluences, &defluence_surface, "value_m3s", path)?;

    Ok(HydroBoundary {
        hydro_id: raw.hydro_id,
        storage_hm3: raw.storage_hm3,
        recent_inflows: into_windows(recent_inflows),
        past_defluences: into_windows(past_defluences),
    })
}

fn convert_thermal(
    k: usize,
    raw: &RawThermalBoundary,
    path: &Path,
) -> Result<ThermalBoundary, LoadError> {
    let commitments_surface = format!("thermals[{k}].commitments");
    let commitments = parse_windows(
        raw.thermal_id,
        raw.commitments
            .iter()
            .map(|w| (w.start_date.as_str(), w.end_date.as_str(), w.value_mw)),
        &commitments_surface,
        path,
    )?;
    reject_duplicate_window_starts(&commitments, &commitments_surface, "thermal_id", path)?;
    validate_windowed_records(
        &commitments,
        &commitments_surface,
        "thermal_id",
        "value_mw",
        path,
    )?;

    let bounds_surface = format!("thermals[{k}].post_study_bounds");
    for (i, bound) in raw.post_study_bounds.iter().enumerate() {
        check_bound_values(
            bound.cost_per_mwh,
            bound.min_mw,
            bound.max_mw,
            &format!("{bounds_surface}[{i}]"),
            &format!("stage_id {}", bound.stage_id),
            path,
        )?;
    }
    if let Some((i, id)) = first_duplicate(raw.post_study_bounds.iter().map(|bound| bound.stage_id))
    {
        return Err(duplicate_id_error(i, id, &bounds_surface, "stage_id", path));
    }
    Ok(ThermalBoundary {
        thermal_id: raw.thermal_id,
        commitments: into_windows(commitments),
        post_study_bounds: raw
            .post_study_bounds
            .iter()
            .map(|bound| PostStudyBound {
                stage_id: bound.stage_id,
                cost_per_mwh: bound.cost_per_mwh,
                min_mw: bound.min_mw,
                max_mw: bound.max_mw,
            })
            .collect(),
    })
}

/// Parse the dates of `rows` (`start_date`, `end_date`, value) into the shared
/// windowed view; `surface` is the declared field path of the list.
fn parse_windows<'a>(
    entity_id: i32,
    rows: impl Iterator<Item = (&'a str, &'a str, f64)>,
    surface: &str,
    path: &Path,
) -> Result<Vec<WindowedRecord>, LoadError> {
    rows.enumerate()
        .map(|(i, (start_date, end_date, value))| {
            Ok(WindowedRecord {
                entity_id,
                start_date: parse_iso_date(
                    &format!("{surface}[{i}].start_date"),
                    start_date,
                    path,
                )?,
                end_date: parse_iso_date(&format!("{surface}[{i}].end_date"), end_date, path)?,
                value,
            })
        })
        .collect()
}

fn into_windows(records: Vec<WindowedRecord>) -> Vec<Window> {
    records
        .into_iter()
        .map(|record| Window {
            start_date: record.start_date,
            end_date: record.end_date,
            value: record.value,
        })
        .collect()
}

/// The position and value of the first of `ids` that repeats an earlier one.
fn first_duplicate(ids: impl Iterator<Item = i32>) -> Option<(usize, i32)> {
    let mut seen = HashSet::new();
    ids.enumerate().find(|&(_, id)| !seen.insert(id))
}

fn duplicate_id_error(
    i: usize,
    id: i32,
    list: &str,
    id_label: &'static str,
    path: &Path,
) -> LoadError {
    LoadError::SchemaError {
        path: path.to_path_buf(),
        field: format!("{list}[{i}].{id_label}"),
        reason: SchemaReason::Boundary(BoundaryReason::DuplicateListId {
            id_label,
            id,
            list: list.to_owned(),
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic)]
mod tests {
    use std::path::Path;

    use super::{
        BoundaryConditionsFile, HydroBoundary, PostStudyBound, ThermalBoundary, Window,
        parse_boundary_conditions_file,
    };
    use crate::LoadError;
    use crate::test_support::{date, make_hydro, make_thermal, write_json};

    fn parse(json: &str) -> Result<BoundaryConditionsFile, LoadError> {
        let file = write_json(json);
        parse_boundary_conditions_file(file.path(), &[], &[])
    }

    const SPEC_EXAMPLE: &str = r#"{
        "$schema": "https://example.invalid/boundary_conditions.schema.json",
        "hydros": [{
            "hydro_id": 0,
            "storage_hm3": 80.0,
            "recent_inflows": [
                { "start_date": "2025-12-15", "end_date": "2026-01-01", "value_m3s": 12.0 }
            ],
            "past_defluences": [
                { "start_date": "2025-11-01", "end_date": "2026-01-01", "value_m3s": 20.0 }
            ]
        }],
        "thermals": [{
            "thermal_id": 86,
            "commitments": [
                { "start_date": "2026-01-01", "end_date": "2026-02-01", "value_mw": 0.0 },
                { "start_date": "2026-11-01", "end_date": "2026-11-07", "value_mw": 120.0 }
            ],
            "post_study_bounds": [
                { "stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 350.0 }
            ]
        }]
    }"#;

    #[test]
    fn parses_spec_example() {
        let file = parse(SPEC_EXAMPLE).unwrap();
        assert_eq!(
            file,
            BoundaryConditionsFile {
                hydros: vec![HydroBoundary {
                    hydro_id: 0,
                    storage_hm3: Some(80.0),
                    recent_inflows: vec![Window {
                        start_date: date(2025, 12, 15),
                        end_date: date(2026, 1, 1),
                        value: 12.0,
                    }],
                    past_defluences: vec![Window {
                        start_date: date(2025, 11, 1),
                        end_date: date(2026, 1, 1),
                        value: 20.0,
                    }],
                }],
                thermals: vec![ThermalBoundary {
                    thermal_id: 86,
                    commitments: vec![
                        Window {
                            start_date: date(2026, 1, 1),
                            end_date: date(2026, 2, 1),
                            value: 0.0,
                        },
                        Window {
                            start_date: date(2026, 11, 1),
                            end_date: date(2026, 11, 7),
                            value: 120.0,
                        },
                    ],
                    post_study_bounds: vec![PostStudyBound {
                        stage_id: 121,
                        cost_per_mwh: 210.0,
                        min_mw: 0.0,
                        max_mw: 350.0,
                    }],
                }],
            }
        );
    }

    #[test]
    fn empty_object_parses_to_empty_file() {
        let file = parse("{}").unwrap();
        assert!(file.hydros.is_empty());
        assert!(file.thermals.is_empty());
    }

    #[test]
    fn plant_without_optional_keys_parses() {
        let file =
            parse(r#"{"hydros": [{"hydro_id": 4}], "thermals": [{"thermal_id": 9}]}"#).unwrap();
        assert_eq!(
            file.hydros,
            [HydroBoundary {
                hydro_id: 4,
                storage_hm3: None,
                recent_inflows: vec![],
                past_defluences: vec![],
            }]
        );
        assert_eq!(
            file.thermals,
            [ThermalBoundary {
                thermal_id: 9,
                commitments: vec![],
                post_study_bounds: vec![],
            }]
        );
    }

    #[test]
    fn negative_recent_inflow_is_accepted() {
        let file = parse(
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04", "value_m3s": -2.5 }
            ]}]}"#,
        )
        .unwrap();
        assert!((file.hydros[0].recent_inflows[0].value - -2.5).abs() < f64::EPSILON);
    }

    #[test]
    fn missing_bound_field_is_a_parse_error_naming_it() {
        let err = parse(
            r#"{"thermals": [{"thermal_id": 1, "post_study_bounds": [
                { "stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 0.0 }
            ]}]}"#,
        )
        .unwrap_err();
        match err {
            LoadError::ParseError { detail, .. } => {
                let message = detail.to_string();
                assert!(message.contains("max_mw"), "got: {message}");
            }
            other => panic!("expected ParseError, got: {other:?}"),
        }
    }

    #[test]
    fn unreadable_file_is_an_io_error() {
        let err = parse_boundary_conditions_file(
            Path::new("/nonexistent/dir/boundary_conditions.json"),
            &[],
            &[],
        )
        .unwrap_err();
        assert_eq!(err.kind(), "IoError");
    }

    /// `(case, file, error kind, detail)`: `detail` is the exact `field` of a
    /// `SchemaError` and a message substring of a `ParseError`.
    const REJECTIONS: &[(&str, &str, &str, &str)] = &[
        (
            "duplicate hydro_id",
            r#"{"hydros": [{"hydro_id": 5}, {"hydro_id": 3}, {"hydro_id": 5}]}"#,
            "SchemaError",
            "hydros[2].hydro_id",
        ),
        (
            "duplicate thermal_id",
            r#"{"thermals": [{"thermal_id": 9}, {"thermal_id": 9}]}"#,
            "SchemaError",
            "thermals[1].thermal_id",
        ),
        (
            "negative storage",
            r#"{"hydros": [{"hydro_id": 5}, {"hydro_id": 3, "storage_hm3": -1.0}]}"#,
            "SchemaError",
            "hydros[1].storage_hm3",
        ),
        (
            "recent inflow with a bad date",
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-13-01", "end_date": "2026-02-01", "value_m3s": 1.0 }
            ]}]}"#,
            "SchemaError",
            "hydros[0].recent_inflows[0].start_date",
        ),
        (
            "recent inflow ending before it starts",
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04", "value_m3s": 1.0 },
                { "start_date": "2026-02-01", "end_date": "2026-01-15", "value_m3s": 1.0 }
            ]}]}"#,
            "SchemaError",
            "hydros[0].recent_inflows[1].end_date",
        ),
        (
            "recent inflows overlapping",
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-01-01", "end_date": "2026-01-10", "value_m3s": 1.0 },
                { "start_date": "2026-01-05", "end_date": "2026-01-15", "value_m3s": 1.0 }
            ]}]}"#,
            "SchemaError",
            "hydros[0].recent_inflows[1].start_date",
        ),
        (
            "past defluences overlapping on the second hydro",
            r#"{"hydros": [{"hydro_id": 9}, {"hydro_id": 0, "past_defluences": [
                { "start_date": "2026-01-01", "end_date": "2026-01-10", "value_m3s": 1.0 },
                { "start_date": "2026-01-05", "end_date": "2026-01-15", "value_m3s": 1.0 }
            ]}]}"#,
            "SchemaError",
            "hydros[1].past_defluences[1].start_date",
        ),
        (
            "negative past defluence",
            r#"{"hydros": [{"hydro_id": 0, "past_defluences": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04", "value_m3s": -1.0 }
            ]}]}"#,
            "SchemaError",
            "hydros[0].past_defluences[0].value_m3s",
        ),
        (
            "commitment with a bad date",
            r#"{"thermals": [{"thermal_id": 1, "commitments": [
                { "start_date": "2026-01-01", "end_date": "soon", "value_mw": 1.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[0].commitments[0].end_date",
        ),
        (
            "commitment ending on its start",
            r#"{"thermals": [{"thermal_id": 1, "commitments": [
                { "start_date": "2026-01-01", "end_date": "2026-01-01", "value_mw": 1.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[0].commitments[0].end_date",
        ),
        (
            "commitments overlapping",
            r#"{"thermals": [{"thermal_id": 1, "commitments": [
                { "start_date": "2026-01-01", "end_date": "2026-02-01", "value_mw": 1.0 },
                { "start_date": "2026-01-15", "end_date": "2026-03-01", "value_mw": 1.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[0].commitments[1].start_date",
        ),
        (
            "commitments sharing a start",
            r#"{"thermals": [{"thermal_id": 1, "commitments": [
                { "start_date": "2026-01-01", "end_date": "2026-02-01", "value_mw": 1.0 },
                { "start_date": "2026-01-01", "end_date": "2026-03-01", "value_mw": 1.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[0].commitments[1].start_date",
        ),
        (
            "bound with min above max",
            r#"{"thermals": [{"thermal_id": 1, "post_study_bounds": [
                { "stage_id": 121, "cost_per_mwh": 1.0, "min_mw": 9.0, "max_mw": 3.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[0].post_study_bounds[0].max_mw",
        ),
        (
            "repeated stage_id on the second thermal",
            r#"{"thermals": [{"thermal_id": 9}, {"thermal_id": 1, "post_study_bounds": [
                { "stage_id": 121, "cost_per_mwh": 1.0, "min_mw": 0.0, "max_mw": 3.0 },
                { "stage_id": 122, "cost_per_mwh": 1.0, "min_mw": 0.0, "max_mw": 3.0 },
                { "stage_id": 121, "cost_per_mwh": 2.0, "min_mw": 0.0, "max_mw": 4.0 }
            ]}]}"#,
            "SchemaError",
            "thermals[1].post_study_bounds[2].stage_id",
        ),
        (
            "unknown top-level key",
            r#"{"plants": []}"#,
            "ParseError",
            "`plants`",
        ),
        (
            "unknown hydro key",
            r#"{"hydros": [{"hydro_id": 0, "bus_id": 1}]}"#,
            "ParseError",
            "`bus_id`",
        ),
        (
            "unknown thermal key",
            r#"{"thermals": [{"thermal_id": 0, "bus_id": 1}]}"#,
            "ParseError",
            "`bus_id`",
        ),
        (
            "unknown recent inflow key",
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04",
                  "value_m3s": 1.0, "note": "x" }
            ]}]}"#,
            "ParseError",
            "`note`",
        ),
        (
            "unknown past defluence key",
            r#"{"hydros": [{"hydro_id": 0, "past_defluences": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04",
                  "value_m3s": 1.0, "note": "x" }
            ]}]}"#,
            "ParseError",
            "`note`",
        ),
        (
            "unknown commitment key",
            r#"{"thermals": [{"thermal_id": 0, "commitments": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04",
                  "value_mw": 1.0, "note": "x" }
            ]}]}"#,
            "ParseError",
            "`note`",
        ),
        (
            "unknown bound key",
            r#"{"thermals": [{"thermal_id": 0, "post_study_bounds": [
                { "stage_id": 1, "cost_per_mwh": 1.0, "min_mw": 0.0, "max_mw": 1.0,
                  "note": "x" }
            ]}]}"#,
            "ParseError",
            "`note`",
        ),
        (
            "hydro window carrying value_mw",
            r#"{"hydros": [{"hydro_id": 0, "recent_inflows": [
                { "start_date": "2026-01-01", "end_date": "2026-01-04", "value_mw": 1.0 }
            ]}]}"#,
            "ParseError",
            "`value_mw`",
        ),
        (
            "hydro without hydro_id",
            r#"{"hydros": [{"storage_hm3": 1.0}]}"#,
            "ParseError",
            "`hydro_id`",
        ),
    ];

    /// `(file, field, message)`: hydro 6 and thermal 86 are plants of the case, hydro 7 and
    /// thermal 9 are not.
    const CITED_REJECTIONS: &[(&str, &str, &str)] = &[
        (
            r#"{"hydros": [{"hydro_id": 7}, {"hydro_id": 6, "storage_hm3": -5.0}]}"#,
            "hydros[1].storage_hm3",
            r#"Hydro "D'OESTE" (id=6): storage_hm3 must be >= 0.0, got -5"#,
        ),
        (
            r#"{"hydros": [{"hydro_id": 7, "storage_hm3": -5.0}]}"#,
            "hydros[0].storage_hm3",
            "Hydro (id=7): storage_hm3 must be >= 0.0, got -5",
        ),
        (
            r#"{"hydros": [{"hydro_id": 6}, {"hydro_id": 6}]}"#,
            "hydros[1].hydro_id",
            r#"Hydro "D'OESTE" (id=6): duplicate hydro_id 6 in hydros"#,
        ),
        (
            r#"{"hydros": [{"hydro_id": 6, "past_defluences": [
                {"start_date": "2025-11-01", "end_date": "2026-01-01", "value_m3s": -1.0}
            ]}]}"#,
            "hydros[0].past_defluences[0].value_m3s",
            r#"Hydro "D'OESTE" (id=6): hydros[0].past_defluences[0].value_m3s must be >= 0.0, got -1"#,
        ),
        (
            r#"{"thermals": [{"thermal_id": 86}, {"thermal_id": 86}]}"#,
            "thermals[1].thermal_id",
            r#"Thermal "ST.CRUZ NOVA" (id=86): duplicate thermal_id 86 in thermals"#,
        ),
        (
            r#"{"thermals": [{"thermal_id": 86, "post_study_bounds": [
                {"stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 400.0, "max_mw": 350.0}
            ]}]}"#,
            "thermals[0].post_study_bounds[0].max_mw",
            r#"Thermal "ST.CRUZ NOVA" (id=86): max_mw (350) must be >= min_mw (400) for stage_id 121"#,
        ),
        (
            r#"{"thermals": [{"thermal_id": 9, "post_study_bounds": [
                {"stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 350.0},
                {"stage_id": 121, "cost_per_mwh": 210.0, "min_mw": 0.0, "max_mw": 350.0}
            ]}]}"#,
            "thermals[0].post_study_bounds[1].stage_id",
            "Thermal (id=9): duplicate stage_id 121 in thermals[0].post_study_bounds",
        ),
    ];

    #[test]
    fn a_rejection_about_a_plant_cites_it_by_name_and_id() {
        let mut hydro = make_hydro(6, None);
        hydro.name = "D'OESTE".to_string();
        let mut thermal = make_thermal(86, 0.0, 350.0);
        thermal.name = "ST.CRUZ NOVA".to_string();
        for &(json, expected_field, expected_message) in CITED_REJECTIONS {
            let file = write_json(json);
            let err = parse_boundary_conditions_file(
                file.path(),
                std::slice::from_ref(&hydro),
                std::slice::from_ref(&thermal),
            )
            .unwrap_err();
            let LoadError::SchemaError { field, reason, .. } = err else {
                panic!("{json}: expected SchemaError, got {err:?}");
            };
            assert_eq!(
                (field.as_str(), reason.to_string().as_str()),
                (expected_field, expected_message)
            );
        }
    }

    /// How a rejection at `field` cites its plant: the hydro or thermal at that position of
    /// `json`, by id alone because `parse` declares no plant.
    fn cited_plant(json: &str, field: &str) -> Option<String> {
        let (list, kind, id_key) = if field.starts_with("hydros[") {
            ("hydros", "Hydro", "hydro_id")
        } else if field.starts_with("thermals[") {
            ("thermals", "Thermal", "thermal_id")
        } else {
            return None;
        };
        let position: usize = field[list.len() + 1..].split(']').next()?.parse().ok()?;
        let file: serde_json::Value = serde_json::from_str(json).ok()?;
        let id = file[list][position][id_key].as_i64()?;
        Some(format!("{kind} (id={id}): "))
    }

    #[test]
    fn boundary_file_rejections() {
        for &(case, json, kind, detail) in REJECTIONS {
            let err = parse(json).unwrap_err();
            assert_eq!(err.kind(), kind, "{case}: {err}");
            match err {
                LoadError::SchemaError { field, reason, .. } => {
                    assert_eq!(field, detail, "{case}");
                    if let Some(plant) = cited_plant(json, &field) {
                        let message = reason.to_string();
                        assert!(message.starts_with(&plant), "{case}: {message}");
                    }
                }
                LoadError::ParseError { detail: parsed, .. } => {
                    let message = parsed.to_string();
                    assert!(message.contains(detail), "{case}: {message}");
                }
                other => panic!("{case}: unexpected {other:?}"),
            }
        }
    }
}
