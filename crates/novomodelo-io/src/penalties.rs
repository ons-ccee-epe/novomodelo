//! Parsing for `penalties.json` — global penalty defaults.
//!
//! [`parse_penalties`] reads `penalties.json`, bridges the four nested JSON
//! sections (`bus`, `line`, `hydro`, `non_controllable_source`) through
//! intermediate serde types to the flat [`GlobalPenaltyDefaults`], and validates
//! it. Each cost must lie in the range its description in
//! `schemas/penalties.schema.json` states, `Must be > 0.` or `Must be >= 0.`;
//! the deficit segments follow the deficit-curve rules.

use novomodelo_core::{
    entities::{DeficitSegment, HydroPenalties},
    penalty::GlobalPenaltyDefaults,
};
use serde::Deserialize;
use std::path::Path;

use crate::LoadError;
use crate::deficit_curve::check_deficit_curve;
use crate::penalty_range::PenaltyRange;

/// Root object of `penalties.json`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawPenalties {
    /// `$schema` field — informational, not validated.
    #[serde(rename = "$schema")]
    _schema: Option<String>,

    /// Bus penalty defaults.
    bus: RawBusPenalties,

    /// Line penalty defaults.
    line: RawLinePenalties,

    /// Hydro penalty defaults.
    hydro: RawHydroPenalties,

    /// Non-controllable source penalty defaults.
    non_controllable_source: RawNcsPenalties,
}

/// The `bus` section.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawBusPenalties {
    /// Piecewise-linear deficit cost segments.
    deficit_segments: Vec<RawDeficitSegment>,
    /// Excess generation cost ($/`MWh`). Must be > 0.
    excess_cost: f64,
}

/// One deficit segment entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawDeficitSegment {
    /// MW depth of this segment, at least 0. `null` means the segment is unbounded (last segment).
    depth_mw: Option<f64>,
    /// Cost per `MWh` of deficit in this segment ($/`MWh`).
    cost: f64,
}

/// The `line` section.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawLinePenalties {
    /// Exchange cost ($/`MWh`). Must be > 0.
    exchange_cost: f64,
}

/// The `hydro` section: the default penalty costs of every hydro plant.
#[allow(clippy::struct_field_names)]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawHydroPenalties {
    /// Spillage penalty ($/(m³/s·h)). Must be >= 0.
    spillage_cost: f64,
    /// Turbined-flow regularization cost ($/(m³/s·h)). Must be >= 0.
    turbined_cost: f64,
    /// Diversion flow penalty ($/(m³/s·h)). Must be >= 0.
    diversion_cost: f64,
    /// Storage below-minimum violation penalty ($/hm³). Must be > 0.
    storage_violation_below_cost: f64,
    /// Filling-target violation penalty ($/hm³). Must be > 0.
    filling_target_violation_cost: f64,
    /// Turbined-flow below-minimum violation penalty ($/(m³/s·h)). Must be > 0.
    turbined_violation_below_cost: f64,
    /// Outflow below-minimum violation penalty ($/(m³/s·h)). Must be > 0.
    outflow_violation_below_cost: f64,
    /// Outflow above-maximum violation penalty ($/(m³/s·h)). Must be > 0.
    outflow_violation_above_cost: f64,
    /// Generation below-minimum violation penalty ($/`MWh`). Must be > 0.
    generation_violation_below_cost: f64,
    /// FPHA plane violation cost ($/`MWh`): the price of generation above an
    /// FPHA plane, per MW and hour. Must be > 0.
    fpha_violation_cost: f64,
    /// Symmetric evaporation violation penalty, the default of both directional
    /// evaporation costs ($/(m³/s·h)). Must be > 0.
    evaporation_violation_cost: f64,
    /// Symmetric water withdrawal violation penalty, the default of both
    /// directional withdrawal costs ($/(m³/s·h)). Must be > 0.
    water_withdrawal_violation_cost: f64,
    /// Over-withdrawal penalty ($/(m³/s·h)). Must be > 0. Defaults to `water_withdrawal_violation_cost`.
    water_withdrawal_violation_pos_cost: Option<f64>,
    /// Under-withdrawal penalty ($/(m³/s·h)). Must be > 0. Defaults to `water_withdrawal_violation_cost`.
    water_withdrawal_violation_neg_cost: Option<f64>,
    /// Over-evaporation penalty ($/(m³/s·h)). Must be > 0. Defaults to `evaporation_violation_cost`.
    evaporation_violation_pos_cost: Option<f64>,
    /// Under-evaporation penalty ($/(m³/s·h)). Must be > 0. Defaults to `evaporation_violation_cost`.
    evaporation_violation_neg_cost: Option<f64>,
    /// Inflow non-negativity penalty ($/(m³/s·h)). Must be > 0. Defaults to 1000.0.
    inflow_nonnegativity_cost: Option<f64>,
}

impl RawHydroPenalties {
    fn costs(&self) -> [(&'static str, Option<f64>); 17] {
        let Self {
            spillage_cost,
            turbined_cost,
            diversion_cost,
            storage_violation_below_cost,
            filling_target_violation_cost,
            turbined_violation_below_cost,
            outflow_violation_below_cost,
            outflow_violation_above_cost,
            generation_violation_below_cost,
            fpha_violation_cost,
            evaporation_violation_cost,
            water_withdrawal_violation_cost,
            water_withdrawal_violation_pos_cost,
            water_withdrawal_violation_neg_cost,
            evaporation_violation_pos_cost,
            evaporation_violation_neg_cost,
            inflow_nonnegativity_cost,
        } = self;
        [
            ("spillage_cost", Some(*spillage_cost)),
            ("turbined_cost", Some(*turbined_cost)),
            ("diversion_cost", Some(*diversion_cost)),
            (
                "storage_violation_below_cost",
                Some(*storage_violation_below_cost),
            ),
            (
                "filling_target_violation_cost",
                Some(*filling_target_violation_cost),
            ),
            (
                "turbined_violation_below_cost",
                Some(*turbined_violation_below_cost),
            ),
            (
                "outflow_violation_below_cost",
                Some(*outflow_violation_below_cost),
            ),
            (
                "outflow_violation_above_cost",
                Some(*outflow_violation_above_cost),
            ),
            (
                "generation_violation_below_cost",
                Some(*generation_violation_below_cost),
            ),
            ("fpha_violation_cost", Some(*fpha_violation_cost)),
            (
                "evaporation_violation_cost",
                Some(*evaporation_violation_cost),
            ),
            (
                "water_withdrawal_violation_cost",
                Some(*water_withdrawal_violation_cost),
            ),
            (
                "water_withdrawal_violation_pos_cost",
                *water_withdrawal_violation_pos_cost,
            ),
            (
                "water_withdrawal_violation_neg_cost",
                *water_withdrawal_violation_neg_cost,
            ),
            (
                "evaporation_violation_pos_cost",
                *evaporation_violation_pos_cost,
            ),
            (
                "evaporation_violation_neg_cost",
                *evaporation_violation_neg_cost,
            ),
            ("inflow_nonnegativity_cost", *inflow_nonnegativity_cost),
        ]
    }
}

/// The `non_controllable_source` section.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawNcsPenalties {
    /// Curtailment cost ($/`MWh`). Must be >= 0.
    curtailment_cost: f64,
}

/// Load and validate `penalties.json` from `path` into [`GlobalPenaltyDefaults`].
///
/// # Errors
///
/// | Condition                                       | Error variant              |
/// | ----------------------------------------------- | -------------------------- |
/// | File not found / read failure                   | [`LoadError::IoError`]     |
/// | Invalid JSON syntax or missing required field   | [`LoadError::ParseError`]  |
/// | A penalty cost outside its range, or non-finite | [`LoadError::SchemaError`] |
/// | Last deficit segment has `depth_mw` set         | [`LoadError::SchemaError`] |
/// | Deficit costs are not monotonically increasing  | [`LoadError::SchemaError`] |
/// | Non-last deficit `depth_mw` null or negative    | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::penalties::parse_penalties;
/// use std::path::Path;
///
/// let defaults = parse_penalties(Path::new("case/penalties.json")).unwrap();
/// assert!(defaults.bus_excess_cost > 0.0);
/// ```
pub fn parse_penalties(path: &Path) -> Result<GlobalPenaltyDefaults, LoadError> {
    let raw_text = std::fs::read_to_string(path).map_err(|e| LoadError::io(path, e))?;

    let raw: RawPenalties =
        serde_json::from_str(&raw_text).map_err(|e| LoadError::parse(path, e.to_string()))?;

    validate_raw(&raw, path)?;

    Ok(convert(raw))
}

/// Validate on the raw deserialized data, before conversion, so error messages
/// can name JSON field paths rather than Rust field names.
fn validate_raw(raw: &RawPenalties, path: &Path) -> Result<(), LoadError> {
    validate_bus(raw, path)?;
    validate_line(raw, path)?;
    validate_hydro(raw, path)?;
    validate_ncs(raw, path)?;
    Ok(())
}

fn validate_bus(raw: &RawPenalties, path: &Path) -> Result<(), LoadError> {
    let bus = &raw.bus;

    check_global(path, "bus", "excess_cost", bus.excess_cost)?;

    check_deficit_curve(bus.deficit_segments.iter().map(|s| (s.depth_mw, s.cost))).map_err(
        |defect| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: defect.field_path("bus.deficit_segments"),
            message: defect.message,
        },
    )
}

fn validate_line(raw: &RawPenalties, path: &Path) -> Result<(), LoadError> {
    check_global(path, "line", "exchange_cost", raw.line.exchange_cost)
}

fn validate_hydro(raw: &RawPenalties, path: &Path) -> Result<(), LoadError> {
    for (key, value) in raw.hydro.costs() {
        if let Some(value) = value {
            check_global(path, "hydro", key, value)?;
        }
    }
    Ok(())
}

fn validate_ncs(raw: &RawPenalties, path: &Path) -> Result<(), LoadError> {
    check_global(
        path,
        "non_controllable_source",
        "curtailment_cost",
        raw.non_controllable_source.curtailment_cost,
    )
}

fn check_global(path: &Path, section: &str, key: &str, value: f64) -> Result<(), LoadError> {
    PenaltyRange::of(key)
        .check(value)
        .map_err(|message| LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("{section}.{key}"),
            message,
        })
}

/// Convert into [`GlobalPenaltyDefaults`]; assumes [`validate_raw`] returned `Ok`.
fn convert(raw: RawPenalties) -> GlobalPenaltyDefaults {
    let bus_deficit_segments = raw
        .bus
        .deficit_segments
        .into_iter()
        .map(|seg| DeficitSegment {
            depth_mw: seg.depth_mw,
            cost_per_mwh: seg.cost,
        })
        .collect();

    let hydro = HydroPenalties {
        spillage_cost: raw.hydro.spillage_cost,
        turbined_cost: raw.hydro.turbined_cost,
        diversion_cost: raw.hydro.diversion_cost,
        storage_violation_below_cost: raw.hydro.storage_violation_below_cost,
        filling_target_violation_cost: raw.hydro.filling_target_violation_cost,
        turbined_violation_below_cost: raw.hydro.turbined_violation_below_cost,
        outflow_violation_below_cost: raw.hydro.outflow_violation_below_cost,
        outflow_violation_above_cost: raw.hydro.outflow_violation_above_cost,
        generation_violation_below_cost: raw.hydro.generation_violation_below_cost,
        fpha_violation_cost: raw.hydro.fpha_violation_cost,
        evaporation_violation_cost: raw.hydro.evaporation_violation_cost,
        water_withdrawal_violation_cost: raw.hydro.water_withdrawal_violation_cost,
        water_withdrawal_violation_pos_cost: raw
            .hydro
            .water_withdrawal_violation_pos_cost
            .unwrap_or(raw.hydro.water_withdrawal_violation_cost),
        water_withdrawal_violation_neg_cost: raw
            .hydro
            .water_withdrawal_violation_neg_cost
            .unwrap_or(raw.hydro.water_withdrawal_violation_cost),
        evaporation_violation_pos_cost: raw
            .hydro
            .evaporation_violation_pos_cost
            .unwrap_or(raw.hydro.evaporation_violation_cost),
        evaporation_violation_neg_cost: raw
            .hydro
            .evaporation_violation_neg_cost
            .unwrap_or(raw.hydro.evaporation_violation_cost),
        inflow_nonnegativity_cost: raw.hydro.inflow_nonnegativity_cost.unwrap_or(1000.0),
    };

    GlobalPenaltyDefaults {
        bus_deficit_segments,
        bus_excess_cost: raw.bus.excess_cost,
        line_exchange_cost: raw.line.exchange_cost,
        hydro,
        ncs_curtailment_cost: raw.non_controllable_source.curtailment_cost,
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]
mod tests {
    use super::*;
    use crate::test_support::{PENALTY_RANGE_ORACLE, VALID_PENALTIES_JSON, write_json};

    const VALID_JSON: &str = r#"{
      "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/penalties.schema.json",
      "bus": {
        "deficit_segments": [
          { "depth_mw": 500.0, "cost": 1000.0 },
          { "depth_mw": null, "cost": 5000.0 }
        ],
        "excess_cost": 100.0
      },
      "line": {
        "exchange_cost": 2.0
      },
      "hydro": {
        "spillage_cost": 0.01,
        "turbined_cost": 0.05,
        "diversion_cost": 0.1,
        "storage_violation_below_cost": 10000.0,
        "filling_target_violation_cost": 50000.0,
        "turbined_violation_below_cost": 500.0,
        "outflow_violation_below_cost": 500.0,
        "outflow_violation_above_cost": 500.0,
        "generation_violation_below_cost": 1000.0,
        "fpha_violation_cost": 60000.0,
        "evaporation_violation_cost": 5000.0,
        "water_withdrawal_violation_cost": 1000.0
      },
      "non_controllable_source": {
        "curtailment_cost": 0.005
      }
    }"#;

    // ── parse valid penalties — all fields match ───────────────────────────────

    /// Given a valid `penalties.json` with 2 deficit segments and all penalty
    /// fields, `parse_penalties` returns `Ok(defaults)` with correct field mapping.
    #[test]
    fn test_parse_valid_penalties() {
        let f = write_json(VALID_JSON);
        let defaults = parse_penalties(f.path()).unwrap();

        // Bus
        assert_eq!(defaults.bus_deficit_segments.len(), 2);
        assert_eq!(defaults.bus_deficit_segments[0].depth_mw, Some(500.0));
        assert!(
            (defaults.bus_deficit_segments[0].cost_per_mwh - 1000.0).abs() < f64::EPSILON,
            "expected 1000.0, got {}",
            defaults.bus_deficit_segments[0].cost_per_mwh
        );
        assert!(defaults.bus_deficit_segments[1].depth_mw.is_none());
        assert!(
            (defaults.bus_deficit_segments[1].cost_per_mwh - 5000.0).abs() < f64::EPSILON,
            "expected 5000.0, got {}",
            defaults.bus_deficit_segments[1].cost_per_mwh
        );
        assert!((defaults.bus_excess_cost - 100.0).abs() < f64::EPSILON);

        // Line
        assert!((defaults.line_exchange_cost - 2.0).abs() < f64::EPSILON);

        // Hydro
        assert!((defaults.hydro.spillage_cost - 0.01).abs() < f64::EPSILON);
        assert!((defaults.hydro.turbined_cost - 0.05).abs() < f64::EPSILON);
        assert!((defaults.hydro.diversion_cost - 0.1).abs() < f64::EPSILON);
        assert!((defaults.hydro.storage_violation_below_cost - 10_000.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.filling_target_violation_cost - 50_000.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.turbined_violation_below_cost - 500.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.outflow_violation_below_cost - 500.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.outflow_violation_above_cost - 500.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.generation_violation_below_cost - 1000.0).abs() < f64::EPSILON);
        assert_eq!(
            defaults.hydro.fpha_violation_cost.to_bits(),
            60_000.0_f64.to_bits()
        );
        assert!((defaults.hydro.evaporation_violation_cost - 5000.0).abs() < f64::EPSILON);
        assert!((defaults.hydro.water_withdrawal_violation_cost - 1000.0).abs() < f64::EPSILON);

        // Non-controllable source
        assert!((defaults.ncs_curtailment_cost - 0.005).abs() < f64::EPSILON);
    }

    /// Given a valid `penalties.json`, when parsed and compared with a manually
    /// constructed `GlobalPenaltyDefaults`, all 15+ fields match.
    #[test]
    fn test_parse_penalties_matches_manual_construction() {
        let f = write_json(VALID_JSON);
        let defaults = parse_penalties(f.path()).unwrap();

        let expected = GlobalPenaltyDefaults {
            bus_deficit_segments: vec![
                DeficitSegment {
                    depth_mw: Some(500.0),
                    cost_per_mwh: 1000.0,
                },
                DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                },
            ],
            bus_excess_cost: 100.0,
            line_exchange_cost: 2.0,
            hydro: HydroPenalties {
                spillage_cost: 0.01,
                turbined_cost: 0.05,
                diversion_cost: 0.1,
                storage_violation_below_cost: 10_000.0,
                filling_target_violation_cost: 50_000.0,
                turbined_violation_below_cost: 500.0,
                outflow_violation_below_cost: 500.0,
                outflow_violation_above_cost: 500.0,
                generation_violation_below_cost: 1000.0,
                fpha_violation_cost: 60_000.0,
                evaporation_violation_cost: 5000.0,
                water_withdrawal_violation_cost: 1000.0,
                water_withdrawal_violation_pos_cost: 1000.0,
                water_withdrawal_violation_neg_cost: 1000.0,
                evaporation_violation_pos_cost: 5000.0,
                evaporation_violation_neg_cost: 5000.0,
                inflow_nonnegativity_cost: 1000.0,
            },
            ncs_curtailment_cost: 0.005,
        };

        assert_eq!(defaults, expected);
    }

    // ── negative penalty values → SchemaError ─────────────────────────────────

    /// Given a `penalties.json` with a negative penalty value, `parse_penalties`
    /// returns `Err(LoadError::SchemaError)` with the offending field name.
    #[test]
    fn test_parse_penalties_negative_value() {
        let json = r#"{
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": -1.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 20000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(
                    field.contains("excess_cost"),
                    "field should name excess_cost, got: {field}"
                );
                assert!(
                    message.contains("-1"),
                    "message should contain the offending value, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Negative cost in a deficit segment — `SchemaError` mentioning the segment field.
    #[test]
    fn test_parse_penalties_negative_deficit_segment_cost() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 100.0, "cost": -500.0 },
              { "depth_mw": null, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                assert!(
                    field.contains("deficit_segments[0].cost"),
                    "field should name the offending segment, got: {field}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── last deficit segment not uncapped → SchemaError ───────────────────────

    /// Given a `penalties.json` where the last deficit segment has
    /// `depth_mw: 200.0` (not null), `parse_penalties` returns
    /// `Err(LoadError::SchemaError)` mentioning the uncapped final segment.
    #[test]
    fn test_parse_penalties_capped_last_segment() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 500.0, "cost": 1000.0 },
              { "depth_mw": 200.0, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(
                    field.contains("deficit_segments[1].depth_mw"),
                    "field should name the last segment depth_mw, got: {field}"
                );
                assert!(
                    message.contains("uncapped final segment"),
                    "message should mention uncapped final segment, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given a valid `penalties.json` with last segment uncapped (`depth_mw: null`),
    /// `parse_penalties` returns `Ok`.
    #[test]
    fn test_parse_penalties_uncapped_last_segment() {
        let f = write_json(VALID_JSON);
        let result = parse_penalties(f.path());
        assert!(
            result.is_ok(),
            "expected Ok for valid uncapped last segment, got: {result:?}"
        );
    }

    // ── non-monotonic deficit costs → SchemaError ─────────────────────────────

    /// Given a `penalties.json` with non-monotonically increasing deficit segment
    /// costs, `parse_penalties` returns `Err(LoadError::SchemaError)`.
    #[test]
    fn test_parse_penalties_monotonic_deficit() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 500.0, "cost": 5000.0 },
              { "depth_mw": 1000.0, "cost": 1000.0 },
              { "depth_mw": null, "cost": 3000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(
                    field.contains("deficit_segments[1].cost"),
                    "field should name the non-monotonic segment, got: {field}"
                );
                assert!(
                    message.contains("monotonically increasing"),
                    "message should mention monotonic ordering, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── missing required field → ParseError ───────────────────────────────────

    /// Given a `penalties.json` with a missing required field (`hydro` section
    /// omitted), `parse_penalties` returns `Err(LoadError::ParseError)`.
    #[test]
    fn test_parse_penalties_missing_field() {
        let json = r#"{
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError for missing hydro section, got: {err:?}"
        );
    }

    #[test]
    fn test_missing_fpha_violation_cost_is_refused() {
        let json = VALID_JSON.replace("\"fpha_violation_cost\": 60000.0,\n", "");
        assert_ne!(json, VALID_JSON, "the fixture must carry the key to remove");

        let f = write_json(&json);
        let err = parse_penalties(f.path()).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError, got: {err:?}"
        );
        assert!(
            err.to_string().contains("fpha_violation_cost"),
            "error should name fpha_violation_cost, got: {err}"
        );
    }

    #[test]
    fn test_fpha_violation_cost_must_be_positive() {
        for value in ["0.0", "-1.0"] {
            let json = VALID_JSON.replace(
                "\"fpha_violation_cost\": 60000.0,",
                &format!("\"fpha_violation_cost\": {value},"),
            );
            assert_ne!(
                json, VALID_JSON,
                "the fixture must carry the key to replace"
            );

            let f = write_json(&json);
            let err = parse_penalties(f.path()).unwrap_err();
            match &err {
                LoadError::SchemaError { field, message, .. } => {
                    assert_eq!(field, "hydro.fpha_violation_cost", "value {value}");
                    assert!(
                        message.contains("must be > 0.0"),
                        "value {value}: message should state the > 0.0 bound, got: {message}"
                    );
                }
                other => panic!("value {value}: expected SchemaError, got: {other:?}"),
            }
        }
    }

    // ── file not found → IoError ─────────────────────────────────────────────

    /// Given a nonexistent path, `parse_penalties` returns `Err(LoadError::IoError)`.
    #[test]
    fn test_parse_penalties_file_not_found() {
        let path = Path::new("/nonexistent/penalties.json");
        let err = parse_penalties(path).unwrap_err();
        match &err {
            LoadError::IoError { path: p, .. } => {
                assert_eq!(p, path);
            }
            other => panic!("expected IoError, got: {other:?}"),
        }
    }

    // ── Additional validation edge cases ─────────────────────────────────────

    /// Negative hydro penalty value — `SchemaError` with the correct field.
    #[test]
    fn test_parse_penalties_negative_hydro_value() {
        let json = r#"{
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": -0.01,
            "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 20000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                assert!(
                    field.contains("hydro.spillage_cost"),
                    "field should name hydro.spillage_cost, got: {field}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// `turbined_cost` == 0.0 is valid (constant-head plants have no
    /// volume-dependent regularization need).
    #[test]
    fn test_parse_penalties_turbined_cost_zero_valid() {
        let json = r#"{
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.0,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 20000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let defaults = parse_penalties(f.path())
            .expect("turbined_cost = 0.0 should be valid for constant-head plants");
        assert!(
            (defaults.hydro.turbined_cost - 0.0).abs() < f64::EPSILON,
            "turbined_cost should be 0.0, got: {}",
            defaults.hydro.turbined_cost
        );
    }

    /// Negative `turbined_cost` is rejected with `SchemaError` naming the field.
    #[test]
    fn test_parse_penalties_turbined_cost_negative_invalid() {
        let json = r#"{
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": -0.01,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 20000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(
                    field.contains("turbined_cost"),
                    "field should name turbined_cost, got: {field}"
                );
                assert!(
                    message.contains(">= 0.0"),
                    "message should mention '>= 0.0', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    fn penalties_json_with_costs(diversion_cost: f64, curtailment_cost: f64) -> String {
        format!(
            r#"{{
          "bus": {{
            "deficit_segments": [{{ "depth_mw": null, "cost": 1000.0 }}],
            "excess_cost": 100.0
          }},
          "line": {{ "exchange_cost": 2.0 }},
          "hydro": {{
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": {diversion_cost:?}, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0,
            "fpha_violation_cost": 60000.0
          }},
          "non_controllable_source": {{ "curtailment_cost": {curtailment_cost:?} }}
        }}"#
        )
    }

    #[test]
    fn test_parse_penalties_ncs_curtailment_cost_zero_valid() {
        let f = write_json(&penalties_json_with_costs(0.1, 0.0));
        let defaults = parse_penalties(f.path()).expect("curtailment_cost = 0.0 should be valid");
        assert_eq!(defaults.ncs_curtailment_cost.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn test_parse_penalties_ncs_curtailment_cost_negative_invalid() {
        let f = write_json(&penalties_json_with_costs(0.1, -0.0001));
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "non_controllable_source.curtailment_cost");
                assert!(message.contains(">= 0.0"), "got: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_penalties_diversion_cost_zero_valid() {
        let f = write_json(&penalties_json_with_costs(0.0, 0.005));
        let defaults = parse_penalties(f.path()).expect("diversion_cost = 0.0 should be valid");
        assert_eq!(defaults.hydro.diversion_cost.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn test_parse_penalties_diversion_cost_negative_invalid() {
        let f = write_json(&penalties_json_with_costs(-0.0001, 0.005));
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "hydro.diversion_cost");
                assert!(message.contains(">= 0.0"), "got: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn global_bus_line_ncs_refusals_keep_their_messages() {
        for (pointer, field, value, message) in [
            (
                "/bus/excess_cost",
                "bus.excess_cost",
                0.0,
                "penalty value must be > 0.0, got 0",
            ),
            (
                "/line/exchange_cost",
                "line.exchange_cost",
                0.0,
                "penalty value must be > 0.0, got 0",
            ),
            (
                "/non_controllable_source/curtailment_cost",
                "non_controllable_source.curtailment_cost",
                -1.0,
                "penalty value must be >= 0.0, got -1",
            ),
        ] {
            let mut json: serde_json::Value = serde_json::from_str(VALID_PENALTIES_JSON).unwrap();
            *json.pointer_mut(pointer).unwrap() = serde_json::json!(value);

            let f = write_json(&json.to_string());
            let err = parse_penalties(f.path()).unwrap_err();
            match &err {
                LoadError::SchemaError {
                    field: got_field,
                    message: got_message,
                    ..
                } => {
                    assert_eq!(got_field, field);
                    assert_eq!(got_message, message);
                }
                other => panic!("{field}: expected SchemaError, got: {other:?}"),
            }
        }
    }

    #[test]
    fn test_parse_penalties_every_hydro_cost_follows_its_range() {
        let hydro_keys: Vec<(&str, bool)> = PENALTY_RANGE_ORACLE
            .into_iter()
            .filter(|(key, _)| {
                !matches!(*key, "excess_cost" | "exchange_cost" | "curtailment_cost")
            })
            .collect();
        assert_eq!(hydro_keys.len(), 17);

        for (key, zero_ok) in hydro_keys {
            let load = |value: f64| {
                let mut json: serde_json::Value =
                    serde_json::from_str(VALID_PENALTIES_JSON).unwrap();
                json["hydro"][key] = serde_json::json!(value);
                let f = write_json(&json.to_string());
                parse_penalties(f.path())
            };

            match load(-1.0) {
                Err(LoadError::SchemaError { field, .. }) => {
                    assert_eq!(field, format!("hydro.{key}"));
                }
                other => panic!("{key} = -1.0: expected SchemaError, got: {other:?}"),
            }

            match (load(0.0), zero_ok) {
                (Ok(_), true) => {}
                (Err(LoadError::SchemaError { field, message, .. }), false) => {
                    assert_eq!(field, format!("hydro.{key}"));
                    assert_eq!(message, "penalty value must be > 0.0, got 0");
                }
                (other, _) => panic!("{key} = 0.0 (zero_ok = {zero_ok}): got: {other:?}"),
            }

            load(1e-6).unwrap_or_else(|e| panic!("{key} = 1e-6 should load, got: {e:?}"));
        }
    }

    #[test]
    fn test_parse_penalties_absent_optional_costs_load() {
        let f = write_json(VALID_PENALTIES_JSON);
        let defaults = parse_penalties(f.path()).unwrap();
        assert_eq!(
            defaults.hydro.inflow_nonnegativity_cost.to_bits(),
            1000.0_f64.to_bits()
        );
    }

    // ── unknown fields → ParseError ──────────────────────────────────────────

    /// An unknown top-level field (e.g. `version`) is rejected by
    /// `deny_unknown_fields`.
    #[test]
    fn test_parse_penalties_unknown_field_rejected() {
        let json = r#"{
          "version": "1.0",
          "bus": {
            "deficit_segments": [{ "depth_mw": null, "cost": 1000.0 }],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 20000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError for unknown 'version' field, got: {err:?}"
        );
    }

    /// Three deficit segments — valid, with monotonically increasing costs and
    /// the last uncapped — deserializes correctly.
    #[test]
    fn test_parse_penalties_three_deficit_segments() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 500.0, "cost": 1000.0 },
              { "depth_mw": 1000.0, "cost": 3000.0 },
              { "depth_mw": null, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let defaults = parse_penalties(f.path()).unwrap();
        assert_eq!(defaults.bus_deficit_segments.len(), 3);
        assert_eq!(defaults.bus_deficit_segments[0].depth_mw, Some(500.0));
        assert_eq!(defaults.bus_deficit_segments[1].depth_mw, Some(1000.0));
        assert!(defaults.bus_deficit_segments[2].depth_mw.is_none());
    }

    #[test]
    fn test_parse_penalties_negative_deficit_depth_refused() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": -1.0, "cost": 500.0 },
              { "depth_mw": null, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "bus.deficit_segments[0].depth_mw");
                assert!(
                    message.contains(">= 0.0, got -1"),
                    "message should name the negative depth, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_penalties_middle_null_deficit_depth_refused() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 500.0, "cost": 1000.0 },
              { "depth_mw": null, "cost": 3000.0 },
              { "depth_mw": null, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let err = parse_penalties(f.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "bus.deficit_segments[1].depth_mw");
                assert_eq!(
                    message,
                    "only the last deficit segment may have depth_mw: null"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_penalties_zero_deficit_depth_accepted() {
        let json = r#"{
          "bus": {
            "deficit_segments": [
              { "depth_mw": 0.0, "cost": 1000.0 },
              { "depth_mw": null, "cost": 5000.0 }
            ],
            "excess_cost": 100.0
          },
          "line": { "exchange_cost": 2.0 },
          "hydro": {
            "spillage_cost": 0.01, "turbined_cost": 0.05,
            "diversion_cost": 0.1, "storage_violation_below_cost": 10000.0,
            "filling_target_violation_cost": 50000.0,
            "turbined_violation_below_cost": 500.0,
            "outflow_violation_below_cost": 500.0,
            "outflow_violation_above_cost": 500.0,
            "generation_violation_below_cost": 1000.0,
            "fpha_violation_cost": 60000.0,
            "evaporation_violation_cost": 5000.0,
            "water_withdrawal_violation_cost": 1000.0
          },
          "non_controllable_source": { "curtailment_cost": 0.005 }
        }"#;

        let f = write_json(json);
        let defaults = parse_penalties(f.path()).unwrap();
        assert_eq!(defaults.bus_deficit_segments[0].depth_mw, Some(0.0));
    }
}
