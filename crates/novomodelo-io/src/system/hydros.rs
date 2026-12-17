//! Parsing for `system/hydros.json` — hydro plant entity registry.
//!
//! [`parse_hydros`] reads `system/hydros.json` from the case directory and
//! returns a fully-validated, sorted `Vec<Hydro>`.
//!
//! ## JSON structure
//!
//! ```json
//! {
//!   "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/hydros.schema.json",
//!   "hydros": [{
//!     "id": 0, "name": "FURNAS", "operational_start_date": "2030-01-01",
//!     "downstream_id": 2,
//!     "entry_stage_id": null, "exit_stage_id": null,
//!     "filling": null,
//!     "diversion": null,
//!     "unit_groups": [
//!       { "id": 0, "name": "FURNAS", "bus_id": 0,
//!         "min_generation_mw": 0.0, "max_generation_mw": 1312.0,
//!         "min_turbined_m3s": 0.0, "max_turbined_m3s": 1692.0 }
//!     ],
//!     "reservoir": { "min_storage_hm3": 5733.0, "max_storage_hm3": 22950.0 },
//!     "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
//!     "spillage": { "max_spillage_m3s": 500.0 },
//!     "generation": {
//!       "model": "constant_productivity",
//!       "min_turbined_m3s": 0.0, "max_turbined_m3s": 1692.0,
//!       "min_generation_mw": 0.0, "max_generation_mw": 1312.0
//!     },
//!     "tailrace": { "type": "polynomial", "coefficients": [326.0, 0.0032, -1.2e-7] },
//!     "hydraulic_losses": { "type": "factor", "value": 0.03 },
//!     "efficiency": { "type": "constant", "value": 0.92 },
//!     "evaporation": { "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150] },
//!     "penalties": { "spillage_cost": 0.05 }
//!   }]
//! }
//! ```
//!
//! ## Validation
//!
//! After deserializing, the following invariants are checked before conversion:
//!
//! 1. No two hydros share the same `id`.
//! 2. `min_storage_hm3 >= 0`, `max_storage_hm3 >= 0`, `min_storage_hm3 <= max_storage_hm3`.
//! 3. `min_outflow_m3s >= 0`; `diversion.max_flow_m3s >= 0` when present;
//!    `spillage.min_spillage_m3s >= 0` and `spillage.max_spillage_m3s >= 0` when present.
//! 4. `min_turbined_m3s >= 0`, `max_turbined_m3s >= 0`, `min_turbined_m3s <= max_turbined_m3s`.
//! 5. `min_generation_mw <= max_generation_mw`.
//! 6. Evaporation array, if present, must have exactly 12 elements.
//! 7. `unit_groups` is required and must contain at least one group — an
//!    absent key, an explicit `null`, and an empty array are all rejected.
//! 8. Each declared group's `min_turbined_m3s >= 0` and `max_turbined_m3s >= 0`
//!    (mirrors item 4 at the plant level).
//! 9. Every cost given in `penalties` lies in its field's range, the same as in `penalties.json`.
//!
//! Cross-reference validation (`downstream_id`, `diversion.downstream_id`,
//! `unit_groups[].bus_id`) is deferred to Layer 3.

use novomodelo_core::{
    EntityId, EntityLabel,
    entities::{
        DiversionChannel, EfficiencyModel, FillingConfig, HydraulicLossesModel, Hydro,
        HydroGenerationModel, HydroUnitGroup, TailraceFlow, TailraceFlowInfluence, TailraceModel,
        TailracePoint,
    },
    entity_label::EntityKind,
    penalty::{GlobalPenaltyDefaults, HydroPenaltyOverrides, resolve_hydro_penalties},
};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::Path;

use super::parse_operational_start_date;
use crate::error::extract_field_from_serde_msg;
use crate::penalty_range::PenaltyRange;
use crate::schema_reason::SchemaReason;
use crate::schema_reason::common::CommonReason;
use crate::schema_reason::hydros::HydrosReason;
use crate::schema_reason::penalties::PenaltiesReason;
use crate::{JsonSyntaxError, LoadError};

// ── Intermediate serde types ──────────────────────────────────────────────────

/// Root object of `hydros.json`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawHydroFile {
    /// `$schema` field — informational, not validated.
    #[serde(rename = "$schema")]
    _schema: Option<String>,

    /// Array of hydro plant entries.
    hydros: Vec<RawHydro>,
}

/// A single hydro plant entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawHydro {
    /// Hydro plant identifier. Must be unique within the file.
    id: i32,
    /// Human-readable plant name.
    name: String,
    /// Date the entity enters service (ISO 8601 `YYYY-MM-DD`).
    operational_start_date: String,
    /// Downstream hydro plant in the cascade. `null` = no downstream.
    downstream_id: Option<i32>,
    /// Travel time on the cascade arc to `downstream_id` (hours). Absent or
    /// null = instantaneous (v1 excludes diversion and pumping arcs).
    #[serde(default)]
    travel_time_hours: Option<f64>,
    /// Stage index when the plant enters service. Absent or null = always exists.
    #[serde(default)]
    entry_stage_id: Option<i32>,
    /// Stage index when the plant is decommissioned. Absent or null = never.
    #[serde(default)]
    exit_stage_id: Option<i32>,
    /// Reservoir storage bounds.
    reservoir: RawReservoir,
    /// Total outflow bounds.
    outflow: RawOutflow,
    /// Spillage bounds. Absent or null = unbounded.
    #[serde(default)]
    spillage: Option<RawSpillage>,
    /// Generation model configuration (tagged union on `model` field).
    generation: RawGeneration,
    /// Tailrace elevation model. Absent or null = no tailrace.
    #[serde(default)]
    tailrace: Option<RawTailrace>,
    /// Hydraulic loss model. Absent or null = lossless penstock.
    #[serde(default)]
    hydraulic_losses: Option<RawHydraulicLosses>,
    /// Turbine efficiency model. Absent or null = 100% efficiency.
    #[serde(default)]
    efficiency: Option<RawEfficiency>,
    /// Monthly evaporation coefficients. Absent or null = no evaporation.
    #[serde(default)]
    evaporation: Option<RawEvaporation>,
    /// Diversion channel configuration. Absent or null = no diversion channel.
    #[serde(default)]
    diversion: Option<RawDiversionChannel>,
    /// Flow that drives the tailrace level. Absent or null = the plant's own
    /// total outflow, no influences.
    #[serde(default)]
    tailrace_flow: Option<RawTailraceFlow>,
    /// Reservoir filling configuration. Absent or null = no filling operation.
    #[serde(default)]
    filling: Option<RawFillingConfig>,
    /// Turbine groups partitioning this plant's generation envelope. Required:
    /// every hydro declares at least one group, each with its own `id`, `name`,
    /// `bus_id`, and generation/turbined bounds; an absent or empty array is
    /// rejected.
    #[cfg_attr(feature = "schema", schemars(required))]
    unit_groups: Option<Vec<RawUnitGroup>>,
    /// Specific productivity `ρ_esp` (MW / ((m³/s) · m)).
    ///
    /// **Resolution** (first non-`null` value wins):
    ///
    /// 1. The `(hydro, stage)` row in `system/hydro_energy_productivity.parquet`.
    /// 2. That file's per-hydro row (`stage_id` null).
    /// 3. This field, applied to every stage.
    ///
    /// With VHA geometry rows, `ρ_esp` gives any hydro its useful-range mean
    /// productivity. An `fpha` hydro also derives its reference-point `ρ_eq`
    /// from it; setup fails when neither `ρ_esp` with geometry nor a `ρ_eq`
    /// override supplies that value. A `constant_productivity` hydro dispatches on
    /// its declared `ρ_eq`, never on this value.
    #[serde(default)]
    specific_productivity_mw_per_m3s_per_m: Option<f64>,
    /// Entity-level penalty overrides. When absent, every penalty uses the `hydro` section of `penalties.json`.
    #[serde(default)]
    penalties: Option<RawHydroPenaltyOverrides>,
}

/// The `reservoir` sub-object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawReservoir {
    /// Minimum operational storage (dead volume) (hm³).
    min_storage_hm3: f64,
    /// Maximum operational storage (hm³).
    max_storage_hm3: f64,
}

/// The `outflow` sub-object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawOutflow {
    /// Minimum total outflow (m³/s).
    min_outflow_m3s: f64,
    /// Maximum total outflow (m³/s). `null` = no upper bound.
    max_outflow_m3s: Option<f64>,
}

/// The `spillage` sub-object.
///
/// A `null` or omitted key leaves that side unbounded. Spillage values in
/// `constraints/hydro_bounds.parquet` replace these per stage or block.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawSpillage {
    /// Minimum spillage (m³/s).
    #[serde(default)]
    min_spillage_m3s: Option<f64>,
    /// Maximum spillage (m³/s).
    #[serde(default)]
    max_spillage_m3s: Option<f64>,
}

/// The `generation` sub-object.
///
/// The `model` key selects the production model, and each model accepts only
/// its own fields. The `productivity_mw_per_m3s` field is NOT accepted here —
/// productivity coefficients are read from `system/hydro_production_models.json`
/// and are associated per `(hydro, stage)` outside this file.
/// A `hydros.json` input that includes `productivity_mw_per_m3s` in its
/// `generation` block will be rejected with a parse error.
#[derive(Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) enum RawGeneration {
    /// Constant productivity: `power = productivity * turbined_m3s`.
    ///
    /// The productivity coefficient is read from
    /// `system/hydro_production_models.json` per `(hydro, stage)`. It is not
    /// accepted in `hydros.json`; supplying `productivity_mw_per_m3s` here
    /// produces a hard parse error.
    ConstantProductivity {
        /// Minimum turbined flow (m³/s).
        min_turbined_m3s: f64,
        /// Maximum turbined flow (m³/s).
        max_turbined_m3s: f64,
        /// Minimum electrical generation (MW).
        min_generation_mw: f64,
        /// Maximum electrical generation (MW).
        max_generation_mw: f64,
    },
    /// Full production function with head-area-productivity tables (FPHA model).
    ///
    /// Productivity is derived from the FPHA tables in
    /// `system/hydro_production_models.json`. The `productivity_mw_per_m3s`
    /// field is not accepted here or in any other `generation` variant.
    Fpha {
        /// Minimum turbined flow (m³/s).
        min_turbined_m3s: f64,
        /// Maximum turbined flow (m³/s).
        max_turbined_m3s: f64,
        /// Minimum electrical generation (MW).
        min_generation_mw: f64,
        /// Maximum electrical generation (MW).
        max_generation_mw: f64,
    },
}

impl RawGeneration {
    /// Extract the turbine and generation bounds shared across all variants.
    fn bounds(&self) -> (f64, f64, f64, f64) {
        match self {
            Self::ConstantProductivity {
                min_turbined_m3s,
                max_turbined_m3s,
                min_generation_mw,
                max_generation_mw,
            }
            | Self::Fpha {
                min_turbined_m3s,
                max_turbined_m3s,
                min_generation_mw,
                max_generation_mw,
            } => (
                *min_turbined_m3s,
                *max_turbined_m3s,
                *min_generation_mw,
                *max_generation_mw,
            ),
        }
    }
}

/// The `tailrace` sub-object. The `type` key selects the tailrace model.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) enum RawTailrace {
    /// Polynomial tailrace curve.
    Polynomial {
        /// Polynomial coefficients in ascending power order.
        coefficients: Vec<f64>,
    },
    /// Piecewise-linear tailrace curve.
    Piecewise {
        /// Breakpoints defining the piecewise-linear curve.
        points: Vec<RawTailracePoint>,
    },
}

/// A single piecewise tailrace breakpoint.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawTailracePoint {
    /// Total outflow at this point (m³/s).
    outflow_m3s: f64,
    /// Downstream water level (tailrace height) at this outflow (m).
    height_m: f64,
}

/// The `hydraulic_losses` sub-object.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) enum RawHydraulicLosses {
    /// Losses as a fraction of net head.
    Factor {
        /// Dimensionless loss factor.
        value: f64,
    },
    /// Constant head loss independent of flow or head.
    Constant {
        /// Fixed head loss (m).
        value_m: f64,
    },
}

/// The `efficiency` sub-object.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) enum RawEfficiency {
    /// Constant efficiency across all operating points.
    Constant {
        /// Turbine efficiency as a fraction in (0, 1].
        value: f64,
    },
}

/// The `evaporation` sub-object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawEvaporation {
    /// Monthly evaporation coefficients (mm/month), one per calendar month.
    /// Index 0 = January, index 11 = December.
    coefficients_mm: Vec<f64>,
    /// Monthly reservoir reference volumes (hm³) used as the linearization
    /// reference point for evaporation, one per calendar month.
    /// Index 0 = January, index 11 = December.
    /// Absent = no reference volume override; the calling algorithm uses its
    /// own default (e.g., mid-point of the storage range).
    #[serde(default)]
    reference_volumes_hm3: Option<Vec<f64>>,
}

/// The `diversion` sub-object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawDiversionChannel {
    /// Identifier of the downstream hydro plant receiving diverted water.
    downstream_id: i32,
    /// Maximum diversion flow capacity (m³/s). `null` or absent = no upper bound.
    max_flow_m3s: Option<f64>,
}

/// The `tailrace_flow` sub-object: the flow (m³/s) whose value sets the
/// tailrace level, `own_outflow_factor · own outflow + Σ factor · outflow of
/// each listed hydro + Σ factor · incremental inflow of each listed hydro`.
/// Factors are non-negative dimensionless weights and need not sum to 1.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawTailraceFlow {
    /// Weight on this plant's own turbined plus spilled outflow (m³/s).
    /// Absent or null = 1.0.
    #[serde(default)]
    own_outflow_factor: Option<f64>,
    /// Other hydros whose total outflow (m³/s) adds to this plant's tailrace
    /// flow. Absent = none. May not name the declaring hydro: its own outflow
    /// is weighted by `own_outflow_factor` alone.
    #[serde(default)]
    outflow_influences: Vec<RawTailraceFlowInfluence>,
    /// Hydros whose incremental inflow (m³/s) adds to this plant's tailrace
    /// flow. Absent = none. May name the declaring hydro.
    #[serde(default)]
    incremental_inflow_influences: Vec<RawTailraceFlowInfluence>,
}

/// One weighted entry of a `tailrace_flow` influence list.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawTailraceFlowInfluence {
    /// Identifier of the influencing hydro plant; at most once per list.
    hydro_id: i32,
    /// Non-negative dimensionless weight on that plant's flow.
    factor: f64,
}

/// The `filling` sub-object.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawFillingConfig {
    /// Stage index at which filling begins (inclusive).
    start_stage_id: i32,
    /// Minimum accumulation rate applied during filling (m³/s).
    /// Absent = passive filling (no minimum rate, defaults to 0.0 per spec).
    #[serde(default)]
    filling_min_rate_m3s: f64,
}

/// A single declared entry in the `unit_groups` array.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawUnitGroup {
    /// Identifier, unique within the owning plant (not globally).
    id: i32,
    /// Human-readable group name.
    name: String,
    /// Bus to which this group's generation is injected.
    bus_id: i32,
    /// Minimum electrical generation (MW).
    min_generation_mw: f64,
    /// Maximum electrical generation (MW).
    max_generation_mw: f64,
    /// Minimum turbined flow (m³/s).
    min_turbined_m3s: f64,
    /// Maximum turbined flow (m³/s).
    max_turbined_m3s: f64,
}

/// Entity-level hydro penalty overrides.
///
/// Each field is named after a field of the `hydro` section of `penalties.json`; an absent field falls back to that section's value, and a given one must lie in the range that field states.
#[allow(clippy::struct_field_names)]
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub(crate) struct RawHydroPenaltyOverrides {
    /// Spillage penalty ($/(m³/s·h)). Must be >= 0.
    #[serde(default)]
    spillage_cost: Option<f64>,
    /// Diversion flow penalty ($/(m³/s·h)). Must be >= 0.
    #[serde(default)]
    diversion_cost: Option<f64>,
    /// Turbined-flow regularization cost ($/(m³/s·h)). Must be >= 0.
    #[serde(default)]
    turbined_cost: Option<f64>,
    /// Storage below-minimum violation penalty ($/hm³). Must be > 0.
    #[serde(default)]
    storage_violation_below_cost: Option<f64>,
    /// Filling-target violation penalty ($/hm³). Must be > 0.
    #[serde(default)]
    filling_target_violation_cost: Option<f64>,
    /// Turbined-flow below-minimum violation penalty ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    turbined_violation_below_cost: Option<f64>,
    /// Outflow below-minimum violation penalty ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    outflow_violation_below_cost: Option<f64>,
    /// Outflow above-maximum violation penalty ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    outflow_violation_above_cost: Option<f64>,
    /// Generation below-minimum violation penalty ($/`MWh`). Must be > 0.
    #[serde(default)]
    generation_violation_below_cost: Option<f64>,
    /// FPHA plane violation cost ($/`MWh`). Must be > 0.
    #[serde(default)]
    fpha_violation_cost: Option<f64>,
    /// Symmetric evaporation violation penalty of this plant, applied in both
    /// directions ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    evaporation_violation_cost: Option<f64>,
    /// Symmetric water withdrawal violation penalty of this plant, applied in
    /// both directions ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    water_withdrawal_violation_cost: Option<f64>,
    /// Inflow non-negativity penalty ($/(m³/s·h)). Must be > 0.
    #[serde(default)]
    inflow_nonnegativity_cost: Option<f64>,
}

impl RawHydroPenaltyOverrides {
    fn costs(&self) -> [(&'static str, Option<f64>); 13] {
        let Self {
            spillage_cost,
            diversion_cost,
            turbined_cost,
            storage_violation_below_cost,
            filling_target_violation_cost,
            turbined_violation_below_cost,
            outflow_violation_below_cost,
            outflow_violation_above_cost,
            generation_violation_below_cost,
            fpha_violation_cost,
            evaporation_violation_cost,
            water_withdrawal_violation_cost,
            inflow_nonnegativity_cost,
        } = self;
        [
            ("spillage_cost", *spillage_cost),
            ("diversion_cost", *diversion_cost),
            ("turbined_cost", *turbined_cost),
            (
                "storage_violation_below_cost",
                *storage_violation_below_cost,
            ),
            (
                "filling_target_violation_cost",
                *filling_target_violation_cost,
            ),
            (
                "turbined_violation_below_cost",
                *turbined_violation_below_cost,
            ),
            (
                "outflow_violation_below_cost",
                *outflow_violation_below_cost,
            ),
            (
                "outflow_violation_above_cost",
                *outflow_violation_above_cost,
            ),
            (
                "generation_violation_below_cost",
                *generation_violation_below_cost,
            ),
            ("fpha_violation_cost", *fpha_violation_cost),
            ("evaporation_violation_cost", *evaporation_violation_cost),
            (
                "water_withdrawal_violation_cost",
                *water_withdrawal_violation_cost,
            ),
            ("inflow_nonnegativity_cost", *inflow_nonnegativity_cost),
        ]
    }
}

// ── Public API ────────────────────────────────────────────────────────────────

/// Load and validate `system/hydros.json` from `path`.
///
/// Reads the JSON file, deserializes it through intermediate serde types,
/// performs post-deserialization validation, then converts to `Vec<Hydro>` using
/// the three-tier penalty resolution cascade (global → entity). The result is
/// sorted by `id` ascending, so parser output is deterministic regardless of
/// file row order (declaration-order invariance); canonical order is
/// [`SystemBuilder::build`](novomodelo_core::SystemBuilder::build)'s to establish.
///
/// # Errors
///
/// | Condition                                           | Error variant              |
/// | --------------------------------------------------- | -------------------------- |
/// | File not found / read failure                       | [`LoadError::IoError`]     |
/// | Invalid JSON syntax or missing required field       | [`LoadError::ParseError`]  |
/// | Unknown `generation.model` variant                  | [`LoadError::SchemaError`] |
/// | Duplicate `id` within the hydros array              | [`LoadError::SchemaError`] |
/// | `min_storage_hm3 < 0` or `max_storage_hm3 < 0`    | [`LoadError::SchemaError`] |
/// | `min_storage_hm3 > max_storage_hm3`                | [`LoadError::SchemaError`] |
/// | `min_outflow_m3s < 0`                              | [`LoadError::SchemaError`] |
/// | `spillage.min_spillage_m3s < 0` or `spillage.max_spillage_m3s < 0` | [`LoadError::SchemaError`] |
/// | `diversion.max_flow_m3s < 0`                       | [`LoadError::SchemaError`] |
/// | `min_turbined_m3s < 0` or `max_turbined_m3s < 0`  | [`LoadError::SchemaError`] |
/// | `max_turbined_m3s < min_turbined_m3s`              | [`LoadError::SchemaError`] |
/// | `max_generation_mw < min_generation_mw`            | [`LoadError::SchemaError`] |
/// | Evaporation array not exactly 12 elements          | [`LoadError::SchemaError`] |
/// | `unit_groups` absent, null, or an empty array      | [`LoadError::SchemaError`] |
/// | A declared group's `min_turbined_m3s < 0` or `max_turbined_m3s < 0` | [`LoadError::SchemaError`] |
/// | A `penalties` cost outside its range              | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::system::parse_hydros;
/// use novomodelo_core::penalty::GlobalPenaltyDefaults;
/// use std::path::Path;
///
/// # fn make_global() -> GlobalPenaltyDefaults { unimplemented!() }
/// let global = make_global();
/// let hydros = parse_hydros(Path::new("case/system/hydros.json"), &global).unwrap();
/// assert!(!hydros.is_empty());
/// ```
pub fn parse_hydros(
    path: &Path,
    global_penalties: &GlobalPenaltyDefaults,
) -> Result<Vec<Hydro>, LoadError> {
    let raw_text = std::fs::read_to_string(path).map_err(|e| LoadError::io(path, e))?;

    let raw: RawHydroFile = serde_json::from_str(&raw_text).map_err(|e| {
        let msg = e.to_string();
        // Reclassify unknown-variant / missing-field as SchemaError, not ParseError,
        // so callers distinguish bad JSON syntax from unknown enum discriminants.
        if msg.contains("unknown variant") || msg.contains("missing field") {
            LoadError::SchemaError {
                path: path.to_path_buf(),
                field: extract_field_from_serde_msg(&msg),
                reason: SchemaReason::Deserializer(JsonSyntaxError::from_serde_json(&e)),
            }
        } else {
            LoadError::json(path, &e)
        }
    })?;

    validate_raw_hydros(&raw, path)?;

    convert_hydros(raw, global_penalties, path)
}

// ── Validation ────────────────────────────────────────────────────────────────

fn validate_raw_hydros(raw: &RawHydroFile, path: &Path) -> Result<(), LoadError> {
    validate_no_duplicate_hydro_ids(&raw.hydros, path)?;
    for (i, hydro) in raw.hydros.iter().enumerate() {
        validate_raw_hydro(hydro, &raw.hydros, i, path)
            .map_err(|e| e.citing(EntityLabel::hydro(&hydro.name, EntityId(hydro.id))))?;
    }
    Ok(())
}

fn validate_raw_hydro(
    hydro: &RawHydro,
    hydros: &[RawHydro],
    i: usize,
    path: &Path,
) -> Result<(), LoadError> {
    validate_reservoir(&hydro.reservoir, i, path)?;
    validate_outflow(&hydro.outflow, i, path)?;
    validate_spillage(hydro.spillage.as_ref(), i, path)?;
    validate_diversion(hydro.diversion.as_ref(), i, path)?;
    validate_penalty_overrides(hydro.penalties.as_ref(), i, path)?;
    validate_tailrace_flow(hydro.tailrace_flow.as_ref(), hydro.id, hydros, i, path)?;
    validate_generation(&hydro.generation, i, path)?;
    if let Some(evap) = &hydro.evaporation {
        validate_evaporation(
            evap,
            i,
            path,
            hydro.reservoir.min_storage_hm3,
            hydro.reservoir.max_storage_hm3,
        )?;
    }
    validate_unit_groups(hydro.unit_groups.as_deref(), i, path)
}

/// Per-group bound signs mirror `validate_generation`'s plant-level turbined-bound
/// signs — a negative group maximum would otherwise cancel a sibling group's
/// excess in the [`UNIT_GROUP_MAXIMA_EXCEED_PLANT`] envelope sum (see
/// `check_hydro_unit_groups`).
///
/// [`UNIT_GROUP_MAXIMA_EXCEED_PLANT`]: crate::validation::rules::UNIT_GROUP_MAXIMA_EXCEED_PLANT
fn validate_unit_groups(
    unit_groups: Option<&[RawUnitGroup]>,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    let Some(groups) = unit_groups.filter(|g| !g.is_empty()) else {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].unit_groups"),
            reason: SchemaReason::Hydros(HydrosReason::UnitGroupsRequired),
        });
    };
    for (j, group) in groups.iter().enumerate() {
        if group.min_turbined_m3s < 0.0 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("hydros[{hydro_index}].unit_groups[{j}].min_turbined_m3s"),
                reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                    name: "min_turbined_m3s",
                    value: group.min_turbined_m3s,
                }),
            });
        }
        if group.max_turbined_m3s < 0.0 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("hydros[{hydro_index}].unit_groups[{j}].max_turbined_m3s"),
                reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                    name: "max_turbined_m3s",
                    value: group.max_turbined_m3s,
                }),
            });
        }
    }
    Ok(())
}

fn validate_no_duplicate_hydro_ids(hydros: &[RawHydro], path: &Path) -> Result<(), LoadError> {
    let mut seen: HashSet<i32> = HashSet::new();
    for (i, hydro) in hydros.iter().enumerate() {
        if !seen.insert(hydro.id) {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("hydros[{i}].id"),
                reason: SchemaReason::Common(Box::new(CommonReason::DuplicateId {
                    id: hydro.id,
                    array: "hydros",
                })),
            }
            .citing(EntityLabel::hydro(&hydro.name, EntityId(hydro.id))));
        }
    }
    Ok(())
}

/// How a message cites the hydro `id` of the file; unnamed when the file does not declare it.
fn raw_hydro_label(hydros: &[RawHydro], id: i32) -> EntityLabel {
    EntityLabel::new(
        EntityKind::Hydro,
        hydros
            .iter()
            .find(|hydro| hydro.id == id)
            .map(|hydro| hydro.name.as_str()),
        EntityId(id),
    )
}

fn validate_reservoir(
    reservoir: &RawReservoir,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    if reservoir.min_storage_hm3 < 0.0 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].reservoir.min_storage_hm3"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "min_storage_hm3",
                value: reservoir.min_storage_hm3,
            }),
        });
    }
    if reservoir.max_storage_hm3 < 0.0 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].reservoir.max_storage_hm3"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "max_storage_hm3",
                value: reservoir.max_storage_hm3,
            }),
        });
    }
    if reservoir.min_storage_hm3 > reservoir.max_storage_hm3 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].reservoir"),
            reason: SchemaReason::Hydros(HydrosReason::StorageBoundsInverted {
                min: reservoir.min_storage_hm3,
                max: reservoir.max_storage_hm3,
            }),
        });
    }
    Ok(())
}

fn validate_outflow(
    outflow: &RawOutflow,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    if outflow.min_outflow_m3s < 0.0 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].outflow.min_outflow_m3s"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "min_outflow_m3s",
                value: outflow.min_outflow_m3s,
            }),
        });
    }
    Ok(())
}

fn validate_spillage(
    spillage: Option<&RawSpillage>,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    let Some(spillage) = spillage else {
        return Ok(());
    };
    for (key, value) in [
        ("min_spillage_m3s", spillage.min_spillage_m3s),
        ("max_spillage_m3s", spillage.max_spillage_m3s),
    ] {
        if let Some(value) = value
            && value < 0.0
        {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("hydros[{hydro_index}].spillage.{key}"),
                reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero { name: key, value }),
            });
        }
    }
    Ok(())
}

fn validate_diversion(
    diversion: Option<&RawDiversionChannel>,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    if let Some(max_flow) = diversion.and_then(|d| d.max_flow_m3s)
        && max_flow < 0.0
    {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].diversion.max_flow_m3s"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "max_flow_m3s",
                value: max_flow,
            }),
        });
    }
    Ok(())
}

fn validate_penalty_overrides(
    penalties: Option<&RawHydroPenaltyOverrides>,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    let Some(penalties) = penalties else {
        return Ok(());
    };
    for (key, value) in penalties.costs() {
        if let Some(value) = value {
            PenaltyRange::of(key)
                .check(value)
                .map_err(|defect| LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("hydros[{hydro_index}].penalties.{key}"),
                    reason: SchemaReason::Penalties(PenaltiesReason::Penalty { defect }),
                })?;
        }
    }
    Ok(())
}

/// `hydros` is every hydro of the file: an influence listed twice is cited by the name it has
/// there.
fn validate_tailrace_flow(
    flow: Option<&RawTailraceFlow>,
    hydro_id: i32,
    hydros: &[RawHydro],
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    let Some(flow) = flow else {
        return Ok(());
    };
    let prefix = format!("hydros[{hydro_index}].tailrace_flow");
    let schema_error = |field: String, reason: SchemaReason| LoadError::SchemaError {
        path: path.to_path_buf(),
        field,
        reason,
    };
    if let Some(own) = flow.own_outflow_factor
        && (!own.is_finite() || own < 0.0)
    {
        return Err(schema_error(
            format!("{prefix}.own_outflow_factor"),
            SchemaReason::Hydros(HydrosReason::MustBeFiniteAtLeastZero {
                name: "own_outflow_factor",
                value: own,
            }),
        ));
    }
    for (list_name, list) in [
        ("outflow_influences", &flow.outflow_influences),
        (
            "incremental_inflow_influences",
            &flow.incremental_inflow_influences,
        ),
    ] {
        let mut seen: HashSet<i32> = HashSet::new();
        for (j, influence) in list.iter().enumerate() {
            let entry = format!("{prefix}.{list_name}[{j}]");
            if !influence.factor.is_finite() || influence.factor < 0.0 {
                return Err(schema_error(
                    format!("{entry}.factor"),
                    SchemaReason::Hydros(HydrosReason::MustBeFiniteAtLeastZero {
                        name: "factor",
                        value: influence.factor,
                    }),
                ));
            }
            if !seen.insert(influence.hydro_id) {
                return Err(schema_error(
                    format!("{entry}.hydro_id"),
                    SchemaReason::Hydros(HydrosReason::InfluenceListedTwice {
                        hydro: raw_hydro_label(hydros, influence.hydro_id),
                        list: list_name,
                    }),
                ));
            }
            if list_name == "outflow_influences" && influence.hydro_id == hydro_id {
                return Err(schema_error(
                    format!("{entry}.hydro_id"),
                    SchemaReason::Hydros(HydrosReason::InfluenceListsItself),
                ));
            }
        }
    }
    Ok(())
}

fn validate_generation(
    generation: &RawGeneration,
    hydro_index: usize,
    path: &Path,
) -> Result<(), LoadError> {
    let (min_turbined, max_turbined, min_gen, max_gen) = generation.bounds();

    if min_turbined < 0.0 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].generation.min_turbined_m3s"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "min_turbined_m3s",
                value: min_turbined,
            }),
        });
    }
    if max_turbined < 0.0 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].generation.max_turbined_m3s"),
            reason: SchemaReason::Hydros(HydrosReason::MustBeAtLeastZero {
                name: "max_turbined_m3s",
                value: max_turbined,
            }),
        });
    }
    if max_turbined < min_turbined {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].generation.max_turbined_m3s"),
            reason: SchemaReason::Common(Box::new(CommonReason::UpperBelowLower {
                upper: "max_turbined_m3s",
                upper_value: max_turbined,
                lower: "min_turbined_m3s",
                lower_value: min_turbined,
            })),
        });
    }
    if max_gen < min_gen {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].generation.max_generation_mw"),
            reason: SchemaReason::Common(Box::new(CommonReason::UpperBelowLower {
                upper: "max_generation_mw",
                upper_value: max_gen,
                lower: "min_generation_mw",
                lower_value: min_gen,
            })),
        });
    }
    Ok(())
}

fn validate_evaporation(
    evaporation: &RawEvaporation,
    hydro_index: usize,
    path: &Path,
    min_storage_hm3: f64,
    max_storage_hm3: f64,
) -> Result<(), LoadError> {
    let len = evaporation.coefficients_mm.len();
    if len != 12 {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydros[{hydro_index}].evaporation.coefficients_mm"),
            reason: SchemaReason::Hydros(HydrosReason::EvaporationArrayLength {
                array: "coefficients_mm",
                len,
            }),
        });
    }

    if let Some(ref_vols) = &evaporation.reference_volumes_hm3 {
        let ref_len = ref_vols.len();
        if ref_len != 12 {
            return Err(LoadError::SchemaError {
                path: path.to_path_buf(),
                field: format!("hydros[{hydro_index}].evaporation.reference_volumes_hm3"),
                reason: SchemaReason::Hydros(HydrosReason::EvaporationArrayLength {
                    array: "reference_volumes_hm3",
                    len: ref_len,
                }),
            });
        }
        for (month, &vol) in ref_vols.iter().enumerate() {
            if !vol.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("hydros[{hydro_index}].evaporation.reference_volumes_hm3"),
                    reason: SchemaReason::Hydros(HydrosReason::ReferenceVolumeNotFinite {
                        month,
                        value: vol,
                    }),
                });
            }
            if vol < min_storage_hm3 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("hydros[{hydro_index}].evaporation.reference_volumes_hm3"),
                    reason: SchemaReason::Hydros(HydrosReason::ReferenceVolumeBelowMin {
                        month,
                        value: vol,
                        min_storage: min_storage_hm3,
                    }),
                });
            }
            if vol > max_storage_hm3 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("hydros[{hydro_index}].evaporation.reference_volumes_hm3"),
                    reason: SchemaReason::Hydros(HydrosReason::ReferenceVolumeAboveMax {
                        month,
                        value: vol,
                        max_storage: max_storage_hm3,
                    }),
                });
            }
        }
    }

    Ok(())
}

// ── Conversion ────────────────────────────────────────────────────────────────

/// Precondition: [`validate_raw_hydros`] has returned `Ok(())` for this data.
fn convert_hydros(
    raw: RawHydroFile,
    global: &GlobalPenaltyDefaults,
    path: &Path,
) -> Result<Vec<Hydro>, LoadError> {
    let mut hydros: Vec<Hydro> = raw
        .hydros
        .into_iter()
        .enumerate()
        .map(|(i, raw_hydro)| {
            let operational_start_date = parse_operational_start_date(
                &raw_hydro.operational_start_date,
                path,
                &format!("hydros[{i}].operational_start_date"),
            )
            .map_err(|e| e.citing(EntityLabel::hydro(&raw_hydro.name, EntityId(raw_hydro.id))))?;

            let (
                generation_model,
                min_turbined_m3s,
                max_turbined_m3s,
                min_generation_mw,
                max_generation_mw,
            ) = convert_generation(&raw_hydro.generation);

            let tailrace = raw_hydro.tailrace.map(convert_tailrace);

            let hydraulic_losses = raw_hydro.hydraulic_losses.map(convert_hydraulic_losses);

            let efficiency = raw_hydro.efficiency.map(convert_efficiency);

            let (evaporation_coefficients_mm, evaporation_reference_volumes_hm3) =
                match raw_hydro.evaporation {
                    None => (None, None),
                    Some(evap) => {
                        let coeffs: [f64; 12] =
                            evap.coefficients_mm.try_into().unwrap_or_else(|_| {
                                unreachable!("evaporation length validated to be 12")
                            });
                        let ref_vols: Option<[f64; 12]> = evap.reference_volumes_hm3.map(|v| {
                            v.try_into().unwrap_or_else(|_| {
                                unreachable!("reference_volumes_hm3 length validated to be 12")
                            })
                        });
                        (Some(coeffs), ref_vols)
                    }
                };

            let diversion = raw_hydro.diversion.map(|d| DiversionChannel {
                downstream_id: EntityId(d.downstream_id),
                max_flow_m3s: d.max_flow_m3s,
            });

            let tailrace_flow = raw_hydro
                .tailrace_flow
                .map_or_else(TailraceFlow::default, convert_tailrace_flow);

            let filling = raw_hydro.filling.map(|f| FillingConfig {
                start_stage_id: f.start_stage_id,
                filling_min_rate_m3s: f.filling_min_rate_m3s,
            });

            let unit_groups: Vec<HydroUnitGroup> = raw_hydro
                .unit_groups
                .unwrap_or_default()
                .into_iter()
                .map(|g| HydroUnitGroup {
                    id: EntityId(g.id),
                    name: g.name,
                    bus_id: EntityId(g.bus_id),
                    min_generation_mw: g.min_generation_mw,
                    max_generation_mw: g.max_generation_mw,
                    min_turbined_m3s: g.min_turbined_m3s,
                    max_turbined_m3s: g.max_turbined_m3s,
                })
                .collect();

            let entity_overrides: Option<HydroPenaltyOverrides> =
                raw_hydro.penalties.map(convert_penalty_overrides);
            let penalties = resolve_hydro_penalties(&entity_overrides, global);

            let mut hydro = Hydro {
                id: EntityId(raw_hydro.id),
                name: raw_hydro.name,
                operational_start_date,
                downstream_id: raw_hydro.downstream_id.map(EntityId),
                travel_time_hours: raw_hydro.travel_time_hours,
                entry_stage_id: raw_hydro.entry_stage_id,
                exit_stage_id: raw_hydro.exit_stage_id,
                min_storage_hm3: raw_hydro.reservoir.min_storage_hm3,
                max_storage_hm3: raw_hydro.reservoir.max_storage_hm3,
                min_outflow_m3s: raw_hydro.outflow.min_outflow_m3s,
                max_outflow_m3s: raw_hydro.outflow.max_outflow_m3s,
                min_spillage_m3s: raw_hydro.spillage.as_ref().and_then(|s| s.min_spillage_m3s),
                max_spillage_m3s: raw_hydro.spillage.as_ref().and_then(|s| s.max_spillage_m3s),
                generation_model,
                min_turbined_m3s,
                max_turbined_m3s,
                specific_productivity_mw_per_m3s_per_m: raw_hydro
                    .specific_productivity_mw_per_m3s_per_m,
                min_generation_mw,
                max_generation_mw,
                unit_groups,
                tailrace,
                hydraulic_losses,
                efficiency,
                evaporation_coefficients_mm,
                evaporation_reference_volumes_hm3,
                diversion,
                filling,
                penalties,
                tailrace_flow,
            };
            hydro.sort_unit_groups();
            hydro.tailrace_flow.sort_influences();
            Ok(hydro)
        })
        .collect::<Result<_, LoadError>>()?;

    // Sort by id: output must not depend on file row order (declaration-order
    // invariance).
    hydros.sort_by_key(|h| h.id.0);
    Ok(hydros)
}

/// Returns `(model, min_turbined_m3s, max_turbined_m3s, min_generation_mw, max_generation_mw)`.
fn convert_generation(raw: &RawGeneration) -> (HydroGenerationModel, f64, f64, f64, f64) {
    let model = match raw {
        RawGeneration::ConstantProductivity { .. } => HydroGenerationModel::ConstantProductivity,
        RawGeneration::Fpha { .. } => HydroGenerationModel::Fpha,
    };
    let (min_turbined_m3s, max_turbined_m3s, min_generation_mw, max_generation_mw) = raw.bounds();
    (
        model,
        min_turbined_m3s,
        max_turbined_m3s,
        min_generation_mw,
        max_generation_mw,
    )
}

fn convert_tailrace(raw: RawTailrace) -> TailraceModel {
    match raw {
        RawTailrace::Polynomial { coefficients } => TailraceModel::Polynomial { coefficients },
        RawTailrace::Piecewise { points } => TailraceModel::Piecewise {
            points: points
                .into_iter()
                .map(|p| TailracePoint {
                    outflow_m3s: p.outflow_m3s,
                    height_m: p.height_m,
                })
                .collect(),
        },
    }
}

fn convert_tailrace_flow(raw: RawTailraceFlow) -> TailraceFlow {
    let convert_list = |list: Vec<RawTailraceFlowInfluence>| {
        list.into_iter()
            .map(|i| TailraceFlowInfluence {
                hydro_id: EntityId(i.hydro_id),
                factor: i.factor,
            })
            .collect()
    };
    TailraceFlow {
        own_outflow_factor: raw.own_outflow_factor.unwrap_or(1.0),
        outflow_influences: convert_list(raw.outflow_influences),
        incremental_inflow_influences: convert_list(raw.incremental_inflow_influences),
    }
}

// Clippy flags this as needless_pass_by_value; the function consumes its argument
// by destructuring (no heap allocation involved). Allow here since the by-value
// API correctly signals ownership transfer.
#[allow(clippy::needless_pass_by_value)]
fn convert_hydraulic_losses(raw: RawHydraulicLosses) -> HydraulicLossesModel {
    match raw {
        RawHydraulicLosses::Factor { value } => HydraulicLossesModel::Factor { value },
        RawHydraulicLosses::Constant { value_m } => HydraulicLossesModel::Constant { value_m },
    }
}

// Clippy flags this as needless_pass_by_value; same rationale as convert_hydraulic_losses.
#[allow(clippy::needless_pass_by_value)]
fn convert_efficiency(raw: RawEfficiency) -> EfficiencyModel {
    match raw {
        RawEfficiency::Constant { value } => EfficiencyModel::Constant { value },
    }
}

#[allow(clippy::needless_pass_by_value)]
fn convert_penalty_overrides(raw: RawHydroPenaltyOverrides) -> HydroPenaltyOverrides {
    HydroPenaltyOverrides {
        spillage_cost: raw.spillage_cost,
        diversion_cost: raw.diversion_cost,
        turbined_cost: raw.turbined_cost,
        storage_violation_below_cost: raw.storage_violation_below_cost,
        filling_target_violation_cost: raw.filling_target_violation_cost,
        turbined_violation_below_cost: raw.turbined_violation_below_cost,
        outflow_violation_below_cost: raw.outflow_violation_below_cost,
        outflow_violation_above_cost: raw.outflow_violation_above_cost,
        generation_violation_below_cost: raw.generation_violation_below_cost,
        fpha_violation_cost: raw.fpha_violation_cost,
        evaporation_violation_cost: raw.evaporation_violation_cost,
        water_withdrawal_violation_cost: raw.water_withdrawal_violation_cost,
        water_withdrawal_violation_pos_cost: None,
        water_withdrawal_violation_neg_cost: None,
        evaporation_violation_pos_cost: None,
        evaporation_violation_neg_cost: None,
        inflow_nonnegativity_cost: raw.inflow_nonnegativity_cost,
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::expect_used
)]
mod tests {
    use super::*;
    use crate::test_support::{PENALTY_RANGE_ORACLE, make_global, write_json};

    /// Minimal hydro entry (`constant_productivity`, no optional fields).
    const MINIMAL_HYDRO_JSON: &str = r#"{
      "id": 1,
      "name": "Minimal",
      "operational_start_date": "2024-01-01",
      "downstream_id": null,
      "reservoir": { "min_storage_hm3": 100.0, "max_storage_hm3": 2000.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
      "generation": {
        "model": "constant_productivity",
        "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 1000.0,
        "min_generation_mw": 0.0,
        "max_generation_mw": 750.0
      },
      "unit_groups": [
        { "id": 0, "name": "Minimal", "bus_id": 0,
          "min_generation_mw": 0.0, "max_generation_mw": 750.0,
          "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0 }
      ]
    }"#;

    /// Full hydro entry (all optional fields populated, polynomial tailrace).
    const FULL_HYDRO_JSON: &str = r#"{
      "id": 0,
      "name": "FURNAS",
      "operational_start_date": "2024-01-01",
      "downstream_id": 2,
      "entry_stage_id": 1,
      "exit_stage_id": 600,
      "reservoir": { "min_storage_hm3": 5733.0, "max_storage_hm3": 22950.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": 4000.0 },
      "generation": {
        "model": "constant_productivity",
        "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 1692.0,
        "min_generation_mw": 0.0,
        "max_generation_mw": 1312.0
      },
      "tailrace": { "type": "polynomial", "coefficients": [326.0, 0.0032, -1.2e-7] },
      "hydraulic_losses": { "type": "factor", "value": 0.03 },
      "efficiency": { "type": "constant", "value": 0.92 },
      "evaporation": { "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150] },
      "diversion": { "downstream_id": 3, "max_flow_m3s": 200.0 },
      "filling": { "start_stage_id": 48, "filling_min_rate_m3s": 100.0 },
      "penalties": { "spillage_cost": 0.05 },
      "unit_groups": [
        { "id": 0, "name": "FURNAS", "bus_id": 0,
          "min_generation_mw": 0.0, "max_generation_mw": 1312.0,
          "min_turbined_m3s": 0.0, "max_turbined_m3s": 1692.0 }
      ]
    }"#;

    // ── parse valid hydros — full and minimal ──────────────────────────────────

    /// Given a valid `hydros.json` with 2 hydros (one full, one minimal), `parse_hydros`
    /// returns `Ok(vec)` sorted by `id`; the full hydro has all optional fields mapped.
    #[test]
    fn test_parse_valid_full_and_minimal() {
        let json = format!(r#"{{ "hydros": [{FULL_HYDRO_JSON}, {MINIMAL_HYDRO_JSON}] }}"#);
        let f = write_json(&json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert_eq!(hydros.len(), 2);

        let h0 = &hydros[0];
        assert_eq!(h0.id, EntityId(0));
        assert_eq!(h0.name, "FURNAS");
        assert_eq!(h0.downstream_id, Some(EntityId(2)));
        assert_eq!(h0.entry_stage_id, Some(1));
        assert_eq!(h0.exit_stage_id, Some(600));
        assert!((h0.min_storage_hm3 - 5733.0).abs() < f64::EPSILON);
        assert!((h0.max_storage_hm3 - 22950.0).abs() < f64::EPSILON);
        assert!((h0.min_outflow_m3s - 0.0).abs() < f64::EPSILON);
        assert_eq!(h0.max_outflow_m3s, Some(4000.0));
        assert!(
            matches!(
                h0.generation_model,
                HydroGenerationModel::ConstantProductivity
            ),
            "expected ConstantProductivity generation model"
        );
        assert!((h0.min_turbined_m3s - 0.0).abs() < f64::EPSILON);
        assert!((h0.max_turbined_m3s - 1692.0).abs() < f64::EPSILON);
        assert!((h0.min_generation_mw - 0.0).abs() < f64::EPSILON);
        assert!((h0.max_generation_mw - 1312.0).abs() < f64::EPSILON);
        assert!(
            matches!(&h0.tailrace, Some(TailraceModel::Polynomial { coefficients }) if coefficients.len() == 3),
            "expected Polynomial tailrace with 3 coefficients"
        );
        assert!(matches!(
            h0.hydraulic_losses,
            Some(HydraulicLossesModel::Factor { value }) if (value - 0.03).abs() < f64::EPSILON
        ));
        assert!(matches!(
            h0.efficiency,
            Some(EfficiencyModel::Constant { value }) if (value - 0.92).abs() < f64::EPSILON
        ));
        assert!(h0.evaporation_coefficients_mm.is_some());
        assert_eq!(h0.evaporation_coefficients_mm.map(|a| a.len()), Some(12));
        assert!(matches!(
            &h0.diversion,
            Some(DiversionChannel { downstream_id, max_flow_m3s })
            if *downstream_id == EntityId(3) && *max_flow_m3s == Some(200.0)
        ));
        assert!(matches!(
            &h0.filling,
            Some(FillingConfig { start_stage_id: 48, filling_min_rate_m3s })
            if (filling_min_rate_m3s - 100.0).abs() < f64::EPSILON
        ));
        assert!((h0.penalties.spillage_cost - 0.05).abs() < f64::EPSILON);
        assert!((h0.penalties.diversion_cost - 0.1).abs() < f64::EPSILON);

        let h1 = &hydros[1];
        assert_eq!(h1.id, EntityId(1));
        assert_eq!(h1.name, "Minimal");
        assert_eq!(h1.downstream_id, None);
        assert_eq!(h1.entry_stage_id, None);
        assert_eq!(h1.exit_stage_id, None);
        assert_eq!(h1.max_outflow_m3s, None);
        assert!(h1.tailrace.is_none());
        assert!(h1.hydraulic_losses.is_none());
        assert!(h1.efficiency.is_none());
        assert!(h1.evaporation_coefficients_mm.is_none());
        assert!(h1.diversion.is_none());
        assert!(h1.filling.is_none());
        assert!((h1.penalties.spillage_cost - 0.01).abs() < f64::EPSILON);
    }

    // ── FPHA generation model ──────────────────────────────────────────────────

    /// Given a hydro with `generation.model: "fpha"`, the resulting `Hydro` has
    /// `generation_model: HydroGenerationModel::Fpha` (no `productivity_mw_per_m3s`).
    #[test]
    fn test_parse_fpha_generation_model() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "FPHA Plant",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 100.0, "max_storage_hm3": 5000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "fpha",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 2000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 8000.0
            },
            "unit_groups": [
              { "id": 0, "name": "FPHA Plant", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 8000.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 2000.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert_eq!(hydros.len(), 1);
        assert_eq!(hydros[0].generation_model, HydroGenerationModel::Fpha);
        assert!((hydros[0].min_turbined_m3s - 0.0).abs() < f64::EPSILON);
        assert!((hydros[0].max_turbined_m3s - 2000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_linearized_head_generation_model_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "LH Plant",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "linearized_head",
              "min_turbined_m3s": 100.0,
              "max_turbined_m3s": 3000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 1950.0
            },
            "unit_groups": [
              { "id": 0, "name": "LH Plant", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 1950.0,
                "min_turbined_m3s": 100.0, "max_turbined_m3s": 3000.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            matches!(err, LoadError::SchemaError { .. }),
            "linearized_head should produce SchemaError, got: {err:?}"
        );
    }

    // ── tailrace piecewise variant ────────────────────────────────────────────

    /// Tailrace with `"type": "piecewise"` is parsed correctly.
    #[test]
    fn test_parse_tailrace_piecewise() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Piecewise",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "tailrace": {
              "type": "piecewise",
              "points": [
                { "outflow_m3s": 0.0, "height_m": 3.0 },
                { "outflow_m3s": 5000.0, "height_m": 4.5 }
              ]
            },
            "unit_groups": [
              { "id": 0, "name": "Piecewise", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(
            matches!(
                &hydros[0].tailrace,
                Some(TailraceModel::Piecewise { points }) if points.len() == 2
            ),
            "expected Piecewise tailrace with 2 points"
        );
    }

    // ── hydraulic losses constant variant ─────────────────────────────────────

    /// Hydraulic losses with `"type": "constant"` is parsed correctly.
    #[test]
    fn test_parse_hydraulic_losses_constant() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ConstantLoss",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 500.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "hydraulic_losses": { "type": "constant", "value_m": 2.5 },
            "unit_groups": [
              { "id": 0, "name": "ConstantLoss", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(
            matches!(
                hydros[0].hydraulic_losses,
                Some(HydraulicLossesModel::Constant { value_m }) if (value_m - 2.5).abs() < f64::EPSILON
            ),
            "expected Constant hydraulic losses with value_m = 2.5"
        );
    }

    // ── entity-level penalty partial override ─────────────────────────────────

    /// Entity-level penalty partial override: overridden fields use entity value,
    /// non-overridden fields use global default.
    #[test]
    fn test_entity_level_penalty_partial_override() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Override",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "penalties": { "spillage_cost": 0.05 },
            "unit_groups": [
              { "id": 0, "name": "Override", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(
            (hydros[0].penalties.spillage_cost - 0.05).abs() < f64::EPSILON,
            "spillage_cost should be 0.05 (entity override)"
        );
        assert!(
            (hydros[0].penalties.diversion_cost - 0.1).abs() < f64::EPSILON,
            "diversion_cost should be 0.1 (global default)"
        );
        assert!(
            (hydros[0].penalties.storage_violation_below_cost - 10_000.0).abs() < f64::EPSILON,
            "storage_violation_below_cost should be 10_000.0 (global default)"
        );
    }

    fn make_global_with_directional_costs() -> GlobalPenaltyDefaults {
        let mut global = make_global();
        global.hydro.water_withdrawal_violation_pos_cost = 1_100.0;
        global.hydro.water_withdrawal_violation_neg_cost = 1_200.0;
        global.hydro.evaporation_violation_pos_cost = 5_100.0;
        global.hydro.evaporation_violation_neg_cost = 5_200.0;
        global
    }

    #[test]
    fn plant_penalties_block_without_symmetric_cost_keeps_global_directional_costs() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Override",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "penalties": { "spillage_cost": 0.05 },
            "unit_groups": [
              { "id": 0, "name": "Override", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global_with_directional_costs();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        let p = &hydros[0].penalties;
        assert!((p.water_withdrawal_violation_pos_cost - 1_100.0).abs() < f64::EPSILON);
        assert!((p.water_withdrawal_violation_neg_cost - 1_200.0).abs() < f64::EPSILON);
        assert!((p.evaporation_violation_pos_cost - 5_100.0).abs() < f64::EPSILON);
        assert!((p.evaporation_violation_neg_cost - 5_200.0).abs() < f64::EPSILON);
        assert!((p.spillage_cost - 0.05).abs() < f64::EPSILON);
    }

    #[test]
    fn plant_symmetric_penalty_sets_both_directions() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Override",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "penalties": { "water_withdrawal_violation_cost": 2000.0, "evaporation_violation_cost": 6000.0 },
            "unit_groups": [
              { "id": 0, "name": "Override", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global_with_directional_costs();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        let p = &hydros[0].penalties;
        assert!((p.water_withdrawal_violation_pos_cost - 2_000.0).abs() < f64::EPSILON);
        assert!((p.water_withdrawal_violation_neg_cost - 2_000.0).abs() < f64::EPSILON);
        assert!((p.evaporation_violation_pos_cost - 6_000.0).abs() < f64::EPSILON);
        assert!((p.evaporation_violation_neg_cost - 6_000.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_entity_fpha_violation_cost_override_parsed() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "WithKey",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "penalties": { "fpha_violation_cost": 250.0 },
            "unit_groups": [
              { "id": 0, "name": "WithKey", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }, {
            "id": 1, "name": "WithoutKey",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "penalties": { "spillage_cost": 0.05 },
            "unit_groups": [
              { "id": 0, "name": "WithoutKey", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;

        let raw: RawHydroFile = serde_json::from_str(json).unwrap();
        let overrides: Vec<HydroPenaltyOverrides> = raw
            .hydros
            .into_iter()
            .map(|hydro| convert_penalty_overrides(hydro.penalties.unwrap()))
            .collect();
        assert_eq!(overrides[0].fpha_violation_cost, Some(250.0));
        assert_eq!(overrides[1].fpha_violation_cost, None);

        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();
        assert_eq!(
            hydros[0].penalties.fpha_violation_cost.to_bits(),
            250.0_f64.to_bits()
        );
        assert_eq!(
            hydros[1].penalties.fpha_violation_cost.to_bits(),
            global.hydro.fpha_violation_cost.to_bits()
        );
    }

    // ── entity-level penalty all-default (no penalties block) ─────────────────

    /// No `penalties` block in JSON → all hydro penalties use global defaults.
    #[test]
    fn test_entity_level_penalty_all_global_defaults() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "NoOverride",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 0, "name": "NoOverride", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        let g = &global.hydro;
        let p = &hydros[0].penalties;
        assert!((p.spillage_cost - g.spillage_cost).abs() < f64::EPSILON);
        assert!((p.diversion_cost - g.diversion_cost).abs() < f64::EPSILON);
        assert!((p.turbined_cost - g.turbined_cost).abs() < f64::EPSILON);
        assert!(
            (p.storage_violation_below_cost - g.storage_violation_below_cost).abs() < f64::EPSILON
        );
        assert!(
            (p.filling_target_violation_cost - g.filling_target_violation_cost).abs()
                < f64::EPSILON
        );
        assert!(
            (p.turbined_violation_below_cost - g.turbined_violation_below_cost).abs()
                < f64::EPSILON
        );
        assert!(
            (p.outflow_violation_below_cost - g.outflow_violation_below_cost).abs() < f64::EPSILON
        );
        assert!(
            (p.outflow_violation_above_cost - g.outflow_violation_above_cost).abs() < f64::EPSILON
        );
        assert!(
            (p.generation_violation_below_cost - g.generation_violation_below_cost).abs()
                < f64::EPSILON
        );
        assert!((p.evaporation_violation_cost - g.evaporation_violation_cost).abs() < f64::EPSILON);
        assert!(
            (p.water_withdrawal_violation_cost - g.water_withdrawal_violation_cost).abs()
                < f64::EPSILON
        );
    }

    // ── filling config with absent filling_min_rate_m3s ───────────────────────

    /// Filling config with no `filling_min_rate_m3s` field defaults to 0.0 (passive filling).
    #[test]
    fn test_filling_min_rate_defaults_to_zero() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Fill",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 250.0
            },
            "filling": { "start_stage_id": 10 },
            "unit_groups": [
              { "id": 0, "name": "Fill", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(matches!(
            &hydros[0].filling,
            Some(FillingConfig {
                start_stage_id: 10,
                filling_min_rate_m3s,
            }) if (*filling_min_rate_m3s - 0.0).abs() < f64::EPSILON
        ));
    }

    // ── duplicate ID detection ─────────────────────────────────────────────────

    /// Given `hydros.json` with duplicate `id` values, `parse_hydros` returns
    /// `Err(LoadError::SchemaError)` with field containing `"hydros[N].id"` and
    /// message containing `"duplicate"`.
    #[test]
    fn test_duplicate_hydro_id() {
        let entry = r#"{
          "id": 5, "name": "Alpha",
          "operational_start_date": "2024-01-01",
          "downstream_id": null,
          "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
          "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
          "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
            "min_generation_mw": 0.0, "max_generation_mw": 250.0
          }
        }"#;
        let json = format!(r#"{{ "hydros": [{entry}, {entry}] }}"#);
        let f = write_json(&json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    field.contains("hydros[1].id"),
                    "field should contain 'hydros[1].id', got: {field}"
                );
                assert_eq!(
                    message,
                    r#"Hydro "Alpha" (id=5): duplicate id 5 in hydros array"#
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── reservoir validation ───────────────────────────────────────────────────

    /// `min_storage_hm3 > max_storage_hm3` → `SchemaError` with field containing
    /// `"reservoir"` and message containing `"min_storage_hm3"`.
    #[test]
    fn test_invalid_reservoir_bounds_min_gt_max() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 5000.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "Bad" (id=0): min_storage_hm3 (5000) must be <= max_storage_hm3 (1000)"#
                );
                assert!(
                    field.contains("reservoir"),
                    "field should contain 'reservoir', got: {field}"
                );
                assert!(
                    message.contains("min_storage_hm3"),
                    "message should contain 'min_storage_hm3', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Negative `min_storage_hm3` → `SchemaError`.
    #[test]
    fn test_invalid_reservoir_negative_min() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": -1.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "Bad" (id=0): min_storage_hm3 must be >= 0, got -1"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field.contains("min_storage_hm3")),
            "expected SchemaError for negative min_storage_hm3, got: {err:?}"
        );
    }

    /// Negative `max_storage_hm3` → `SchemaError`.
    #[test]
    fn test_invalid_reservoir_negative_max() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": -100.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "Bad" (id=0): max_storage_hm3 must be >= 0, got -100"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field.contains("max_storage_hm3")),
            "expected SchemaError for negative max_storage_hm3, got: {err:?}"
        );
    }

    // ── generation bound validation ───────────────────────────────────────────

    /// `max_generation_mw < min_generation_mw` → `SchemaError`.
    #[test]
    fn test_invalid_generation_bounds_max_lt_min() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 500.0, "max_generation_mw": 100.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "Bad" (id=0): max_generation_mw (100) must be >= min_generation_mw (500)"#
                );
                assert!(
                    field.contains("max_generation_mw"),
                    "field should contain 'max_generation_mw', got: {field}"
                );
                assert!(
                    message.contains("min_generation_mw"),
                    "message should reference min_generation_mw, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// `max_turbined_m3s < min_turbined_m3s` → `SchemaError`.
    #[test]
    fn test_invalid_turbined_bounds_max_lt_min() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 600.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(
                    r#"Hydro "Bad" (id=0): max_turbined_m3s (500) must be >= min_turbined_m3s (600)"#
                ),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field.contains("max_turbined_m3s")),
            "expected SchemaError for max_turbined < min_turbined, got: {err:?}"
        );
    }

    /// Negative `min_outflow_m3s` → `SchemaError`.
    #[test]
    fn test_invalid_outflow_negative_min() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": -10.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "Bad" (id=0): min_outflow_m3s must be >= 0, got -10"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field.contains("min_outflow_m3s")),
            "expected SchemaError for negative min_outflow_m3s, got: {err:?}"
        );
    }

    /// One hydro per entry, ids `0..`; each entry is one raw optional member such as
    /// `"spillage": ...,` (trailing comma included) or an empty string for none.
    fn parse_with_member(members: &[&str]) -> Result<Vec<Hydro>, LoadError> {
        let hydros: Vec<_> = (0..).zip(members.iter().copied()).collect();
        parse_with_ids_and_members(&hydros)
    }

    fn parse_with_ids_and_members(hydros: &[(i32, &str)]) -> Result<Vec<Hydro>, LoadError> {
        let hydros = hydros
            .iter()
            .map(|(id, member)| {
                format!(
                    r#"{{
            "id": {id}, "name": "H{id}",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": {{ "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 }},
            "outflow": {{ "min_outflow_m3s": 0.0, "max_outflow_m3s": null }},
            {member}
            "generation": {{
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }},
            "unit_groups": [
              {{ "id": 0, "name": "G", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }}
            ]
          }}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let f = write_json(&format!(r#"{{ "hydros": [{hydros}] }}"#));
        parse_hydros(f.path(), &make_global())
    }

    #[test]
    fn spillage_absent_null_and_empty_are_unbounded() {
        let hydros =
            parse_with_member(&["", r#""spillage": null,"#, r#""spillage": {},"#]).unwrap();
        assert_eq!(hydros.len(), 3);
        for hydro in &hydros {
            assert_eq!(hydro.min_spillage_m3s, None);
            assert_eq!(hydro.max_spillage_m3s, None);
        }
    }

    #[test]
    fn spillage_values_are_copied() {
        let hydros = parse_with_member(&[
            r#""spillage": { "min_spillage_m3s": 2.0, "max_spillage_m3s": 500.0 },"#,
            r#""spillage": { "max_spillage_m3s": 500.0 },"#,
            r#""spillage": { "min_spillage_m3s": 2.0, "max_spillage_m3s": null },"#,
            r#""spillage": { "min_spillage_m3s": 0.0, "max_spillage_m3s": 0.0 },"#,
        ])
        .unwrap();
        let bounds: Vec<_> = hydros
            .iter()
            .map(|h| (h.min_spillage_m3s, h.max_spillage_m3s))
            .collect();
        assert_eq!(
            bounds,
            [
                (Some(2.0), Some(500.0)),
                (None, Some(500.0)),
                (Some(2.0), None),
                (Some(0.0), Some(0.0)),
            ]
        );
    }

    #[test]
    fn negative_max_spillage_is_schema_error() {
        let err = parse_with_member(&[r#""spillage": { "max_spillage_m3s": -1.0 },"#]).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "H0" (id=0): max_spillage_m3s must be >= 0, got -1"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. }
                if field == "hydros[0].spillage.max_spillage_m3s"),
            "expected SchemaError for negative max_spillage_m3s, got: {err:?}"
        );
    }

    #[test]
    fn negative_min_spillage_is_schema_error() {
        let err = parse_with_member(&[r#""spillage": { "min_spillage_m3s": -1.0 },"#]).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "H0" (id=0): min_spillage_m3s must be >= 0, got -1"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. }
                if field == "hydros[0].spillage.min_spillage_m3s"),
            "expected SchemaError for negative min_spillage_m3s, got: {err:?}"
        );
    }

    const PENALTY_KEYS: [&str; 13] = [
        "spillage_cost",
        "diversion_cost",
        "turbined_cost",
        "storage_violation_below_cost",
        "filling_target_violation_cost",
        "turbined_violation_below_cost",
        "outflow_violation_below_cost",
        "outflow_violation_above_cost",
        "generation_violation_below_cost",
        "fpha_violation_cost",
        "evaporation_violation_cost",
        "water_withdrawal_violation_cost",
        "inflow_nonnegativity_cost",
    ];

    #[test]
    fn negative_plant_penalty_is_schema_error() {
        for key in PENALTY_KEYS {
            let &(_, zero_ok) = PENALTY_RANGE_ORACLE
                .iter()
                .find(|(oracle_key, _)| *oracle_key == key)
                .unwrap_or_else(|| panic!("{key} is missing from the oracle"));
            let bound = if zero_ok { ">=" } else { ">" };
            let member = format!(r#""penalties": {{ "{key}": -0.01 }},"#);
            let err = parse_with_member(&[&member]).unwrap_err();
            assert!(
                matches!(&err, LoadError::SchemaError { field, .. }
                    if *field == format!("hydros[0].penalties.{key}")),
                "expected SchemaError for negative {key}, got: {err:?}"
            );
            assert!(
                err.schema_message()
                    == Some(format!(
                        r#"Hydro "H0" (id=0): penalty value must be {bound} 0.0, got -0.01"#
                    )),
                "{err:?}"
            );
        }
    }

    #[test]
    fn plant_penalty_zero_follows_the_range_of_its_key() {
        for key in PENALTY_KEYS {
            let &(_, zero_ok) = PENALTY_RANGE_ORACLE
                .iter()
                .find(|(oracle_key, _)| *oracle_key == key)
                .unwrap_or_else(|| panic!("{key} is missing from the oracle"));
            let zero = parse_with_member(&[&format!(r#""penalties": {{ "{key}": 0.0 }},"#)]);
            if zero_ok {
                zero.unwrap_or_else(|err| panic!("{key} = 0 should load, got: {err:?}"));
            } else {
                let err = zero.unwrap_err();
                assert!(
                    matches!(&err, LoadError::SchemaError { field, .. }
                        if *field == format!("hydros[0].penalties.{key}")),
                    "expected SchemaError for {key} = 0, got: {err:?}"
                );
            }
            parse_with_member(&[&format!(r#""penalties": {{ "{key}": 1e-6 }},"#)])
                .unwrap_or_else(|err| panic!("{key} = 1e-6 should load, got: {err:?}"));
        }
        let hydros = parse_with_member(&[r#""penalties": { "diversion_cost": 0.0 },"#]).unwrap();
        assert_eq!(
            hydros[0].penalties.diversion_cost.to_bits(),
            0.0_f64.to_bits()
        );
        parse_with_member(&[r#""penalties": {},"#]).unwrap();
    }

    #[test]
    fn plant_penalty_refusal_names_the_hydro_id() {
        let err = parse_with_ids_and_members(&[(
            1037,
            r#""penalties": { "fpha_violation_cost": 0.0 },"#,
        )])
        .unwrap_err();
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. }
                if field == "hydros[0].penalties.fpha_violation_cost")
                && err.schema_message().as_deref()
                    == Some(r#"Hydro "H1037" (id=1037): penalty value must be > 0.0, got 0"#),
            "got: {err:?}"
        );
    }

    #[test]
    fn unknown_spillage_key_is_refused() {
        let err = parse_with_member(&[r#""spillage": { "max_spill": 1.0 },"#]).unwrap_err();
        assert!(
            err.to_string().contains("unknown field"),
            "expected an unknown-field error, got: {err}"
        );
    }

    #[test]
    fn unknown_tailrace_key_is_refused() {
        let err = parse_with_member(&[
            r#""tailrace": { "type": "polynomial", "coefficients": [300.0, 0.1], "units": "m" },"#,
        ])
        .unwrap_err();
        assert!(
            err.to_string().contains("unknown field `units`"),
            "expected an unknown-field error naming `units`, got: {err}"
        );
    }

    #[test]
    fn unknown_hydraulic_losses_key_is_refused() {
        let err = parse_with_member(&[
            r#""hydraulic_losses": { "type": "factor", "value": 0.03, "value_m": 1.0 },"#,
        ])
        .unwrap_err();
        assert!(
            err.to_string().contains("unknown field `value_m`"),
            "expected an unknown-field error naming `value_m`, got: {err}"
        );
    }

    #[test]
    fn unknown_efficiency_key_is_refused() {
        let err = parse_with_member(&[
            r#""efficiency": { "type": "constant", "value": 0.92, "curve": [] },"#,
        ])
        .unwrap_err();
        assert!(
            err.to_string().contains("unknown field `curve`"),
            "expected an unknown-field error naming `curve`, got: {err}"
        );
    }

    fn parse_with_diversion(diversion: &str) -> Result<Vec<Hydro>, LoadError> {
        let json = format!(
            r#"{{
          "hydros": [{{
            "id": 0, "name": "Diverting",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": {{ "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 }},
            "outflow": {{ "min_outflow_m3s": 0.0, "max_outflow_m3s": null }},
            "generation": {{
              "model": "fpha",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }},
            "unit_groups": [
              {{ "id": 0, "name": "G", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }}
            ],
            "diversion": {diversion}
          }}]
        }}"#
        );
        let f = write_json(&json);
        parse_hydros(f.path(), &make_global())
    }

    #[test]
    fn test_diversion_null_or_absent_max_flow_parses_as_unlimited() {
        for diversion in [
            r#"{ "downstream_id": 3, "max_flow_m3s": null }"#,
            r#"{ "downstream_id": 3 }"#,
        ] {
            let hydros = parse_with_diversion(diversion).unwrap();
            assert_eq!(
                hydros[0].diversion,
                Some(DiversionChannel {
                    downstream_id: EntityId(3),
                    max_flow_m3s: None,
                }),
                "diversion = {diversion}"
            );
        }
    }

    #[test]
    fn test_diversion_negative_max_flow_is_rejected() {
        let err =
            parse_with_diversion(r#"{ "downstream_id": 3, "max_flow_m3s": -1.0 }"#).unwrap_err();
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. }
                if field == "hydros[0].diversion.max_flow_m3s")
                && err.schema_message().as_deref()
                    == Some(r#"Hydro "Diverting" (id=0): max_flow_m3s must be >= 0, got -1"#),
            "got: {err:?}"
        );
    }

    fn hydro_with_tailrace_flow(id: i32, tailrace_flow: &str) -> String {
        format!(
            r#"{{
            "id": {id}, "name": "H{id}",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": {{ "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 }},
            "outflow": {{ "min_outflow_m3s": 0.0, "max_outflow_m3s": null }},
            "generation": {{
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }},
            "unit_groups": [
              {{ "id": 0, "name": "G", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }}
            ]{tailrace_flow}
          }}"#
        )
    }

    fn parse_tailrace_flow_hydros(entries: &[String]) -> Result<Vec<Hydro>, LoadError> {
        let json = format!(r#"{{ "hydros": [{}] }}"#, entries.join(","));
        let f = write_json(&json);
        parse_hydros(f.path(), &make_global())
    }

    fn parse_single_tailrace_flow(tailrace_flow: &str) -> Result<Vec<Hydro>, LoadError> {
        parse_tailrace_flow_hydros(&[hydro_with_tailrace_flow(
            10,
            &format!(r#", "tailrace_flow": {tailrace_flow}"#),
        )])
    }

    #[test]
    fn tailrace_flow_parses_and_sorts_influences() {
        let hydros = parse_single_tailrace_flow(
            r#"{
              "own_outflow_factor": 1.03,
              "outflow_influences": [
                { "hydro_id": 30, "factor": 0.25 },
                { "hydro_id": 20, "factor": 1.17 }
              ],
              "incremental_inflow_influences": [{ "hydro_id": 40, "factor": 0.07 }]
            }"#,
        )
        .unwrap();
        let flow = &hydros[0].tailrace_flow;
        assert_eq!(flow.own_outflow_factor.to_bits(), 1.03_f64.to_bits());
        let outflow: Vec<(i32, u64)> = flow
            .outflow_influences
            .iter()
            .map(|i| (i.hydro_id.0, i.factor.to_bits()))
            .collect();
        assert_eq!(
            outflow,
            vec![(20, 1.17_f64.to_bits()), (30, 0.25_f64.to_bits())]
        );
        let incremental: Vec<(i32, u64)> = flow
            .incremental_inflow_influences
            .iter()
            .map(|i| (i.hydro_id.0, i.factor.to_bits()))
            .collect();
        assert_eq!(incremental, vec![(40, 0.07_f64.to_bits())]);
    }

    #[test]
    fn tailrace_flow_absent_is_the_inert_default() {
        let absent = parse_tailrace_flow_hydros(&[hydro_with_tailrace_flow(10, "")]).unwrap();
        assert_eq!(absent[0].tailrace_flow, TailraceFlow::default());
        let empty = parse_single_tailrace_flow("{}").unwrap();
        assert_eq!(empty[0].tailrace_flow, TailraceFlow::default());
    }

    #[test]
    fn tailrace_flow_refuses_self_outflow_duplicate_and_bad_factors() {
        for (flow, expected_field, expected_message) in [
            (
                r#"{ "outflow_influences": [{ "hydro_id": 10, "factor": 1.0 }] }"#,
                "hydros[0].tailrace_flow.outflow_influences[0].hydro_id",
                "Hydro \"H10\" (id=10): the hydro lists itself in outflow_influences; a hydro's own \
                 outflow is set by own_outflow_factor, not by listing itself",
            ),
            (
                r#"{ "incremental_inflow_influences": [
                    { "hydro_id": 20, "factor": 1.0 }, { "hydro_id": 20, "factor": 0.5 }
                ] }"#,
                "hydros[0].tailrace_flow.incremental_inflow_influences[1].hydro_id",
                "Hydro \"H10\" (id=10): Hydro (id=20) is listed more than once in \
                 incremental_inflow_influences",
            ),
            (
                r#"{ "outflow_influences": [{ "hydro_id": 20, "factor": -0.1 }] }"#,
                "hydros[0].tailrace_flow.outflow_influences[0].factor",
                r#"Hydro "H10" (id=10): factor must be finite and >= 0, got -0.1"#,
            ),
            (
                r#"{ "own_outflow_factor": -1.0 }"#,
                "hydros[0].tailrace_flow.own_outflow_factor",
                r#"Hydro "H10" (id=10): own_outflow_factor must be finite and >= 0, got -1"#,
            ),
        ] {
            let err = parse_single_tailrace_flow(flow).unwrap_err();
            assert!(
                matches!(&err, LoadError::SchemaError { field, .. } if field == expected_field)
                    && err.schema_message().as_deref() == Some(expected_message),
                "tailrace_flow = {flow}: got {err:?}"
            );
        }

        let err = parse_single_tailrace_flow(r#"{ "factor_turbined": 1.0 }"#).unwrap_err();
        assert!(
            matches!(&err, LoadError::ParseError { .. }),
            "expected ParseError for an unknown tailrace_flow key, got: {err:?}"
        );
        assert!(err.to_string().contains("factor_turbined"), "got: {err}");

        parse_single_tailrace_flow(
            r#"{
              "own_outflow_factor": 0.0,
              "outflow_influences": [{ "hydro_id": 20, "factor": 0.0 }],
              "incremental_inflow_influences": [{ "hydro_id": 30, "factor": 0.0 }]
            }"#,
        )
        .unwrap();

        parse_tailrace_flow_hydros(&[
            hydro_with_tailrace_flow(
                10,
                r#", "tailrace_flow": { "outflow_influences": [{ "hydro_id": 20, "factor": 1.0 }] }"#,
            ),
            hydro_with_tailrace_flow(
                20,
                r#", "tailrace_flow": { "outflow_influences": [{ "hydro_id": 10, "factor": 1.0 }] }"#,
            ),
        ])
        .unwrap();
    }

    #[test]
    fn tailrace_flow_cites_the_plant_and_the_influence_listed_twice() {
        let twice = r#", "tailrace_flow": { "incremental_inflow_influences": [
            { "hydro_id": 20, "factor": 1.0 }, { "hydro_id": 20, "factor": 0.5 }
        ] }"#;
        for (entries, listed) in [
            (
                vec![
                    hydro_with_tailrace_flow(10, twice),
                    hydro_with_tailrace_flow(20, ""),
                ],
                r#"Hydro "H20" (id=20)"#,
            ),
            (vec![hydro_with_tailrace_flow(10, twice)], "Hydro (id=20)"),
        ] {
            let err = parse_tailrace_flow_hydros(&entries).unwrap_err();
            let Some(message) = err.schema_message() else {
                panic!("expected SchemaError, got: {err:?}");
            };
            assert_eq!(
                message,
                format!(
                    "Hydro \"H10\" (id=10): {listed} is listed more than once in \
                     incremental_inflow_influences"
                )
            );
        }

        let err = parse_single_tailrace_flow(
            r#"{ "outflow_influences": [{ "hydro_id": 10, "factor": 1.0 }] }"#,
        )
        .unwrap_err();
        let Some(message) = err.schema_message() else {
            panic!("expected SchemaError, got: {err:?}");
        };
        assert_eq!(
            message,
            "Hydro \"H10\" (id=10): the hydro lists itself in outflow_influences; a hydro's own \
             outflow is set by own_outflow_factor, not by listing itself"
        );
    }

    #[test]
    fn tailrace_flow_accepts_a_self_incremental_inflow_influence() {
        let hydros = parse_single_tailrace_flow(
            r#"{ "incremental_inflow_influences": [
                { "hydro_id": 10, "factor": 0.07 }, { "hydro_id": 20, "factor": 0.5 }
            ] }"#,
        )
        .unwrap();
        let incremental: Vec<(i32, u64)> = hydros[0]
            .tailrace_flow
            .incremental_inflow_influences
            .iter()
            .map(|i| (i.hydro_id.0, i.factor.to_bits()))
            .collect();
        assert_eq!(
            incremental,
            vec![(10, 0.07_f64.to_bits()), (20, 0.5_f64.to_bits())]
        );
    }

    // ── evaporation array length validation ────────────────────────────────────

    /// Evaporation array with wrong element count → `SchemaError`.
    #[test]
    fn test_invalid_evaporation_wrong_length() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "evaporation": { "coefficients_mm": [10.0, 20.0] }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "Bad" (id=0): evaporation coefficients_mm must have exactly 12 elements (one per calendar month), got 2"#
                );
                assert!(
                    field.contains("coefficients_mm"),
                    "field should contain 'coefficients_mm', got: {field}"
                );
                assert!(
                    message.contains("12"),
                    "message should mention 12 elements, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── unknown generation model → SchemaError ────────────────────────────────

    /// Unknown `generation.model` value → `SchemaError`.
    #[test]
    fn test_unknown_generation_model() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "unknown_model_xyz",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            matches!(err, LoadError::SchemaError { .. }),
            "unknown generation model should produce SchemaError, got: {err:?}"
        );
    }

    // ── travel_time_hours (cascade arc) ───────────────────────────────────────

    /// Given a hydro with `"travel_time_hours": 360.0`, `parse_hydros` returns a
    /// `Hydro` with `travel_time_hours == Some(360.0)`.
    #[test]
    fn test_travel_time_hours_deserializes_when_present() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Upstream",
            "operational_start_date": "2024-01-01",
            "downstream_id": 1,
            "travel_time_hours": 360.0,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 0, "name": "Upstream", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert_eq!(hydros[0].travel_time_hours, Some(360.0));
    }

    /// Given a hydro with no `travel_time_hours` key, `parse_hydros` returns a
    /// `Hydro` with `travel_time_hours == None`.
    #[test]
    fn test_travel_time_hours_absent_is_none() {
        let json = format!(r#"{{ "hydros": [{MINIMAL_HYDRO_JSON}] }}"#);
        let f = write_json(&json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert_eq!(hydros[0].travel_time_hours, None);
    }

    // ── declaration-order invariance ──────────────────────────────────────────

    /// Given hydros in reverse ID order in JSON, `parse_hydros` returns a
    /// `Vec<Hydro>` sorted by ascending `id`.
    #[test]
    fn test_declaration_order_invariance() {
        let entry_a = r#"{
          "id": 0, "name": "Alpha",
          "operational_start_date": "2024-01-01",
          "downstream_id": null,
          "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 500.0 },
          "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
          "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
            "min_generation_mw": 0.0, "max_generation_mw": 250.0
          },
          "unit_groups": [
            { "id": 0, "name": "Alpha", "bus_id": 0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0,
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
          ]
        }"#;
        let entry_b = r#"{
          "id": 1, "name": "Beta",
          "operational_start_date": "2024-01-01",
          "downstream_id": null,
          "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
          "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
          "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0,
            "min_generation_mw": 0.0, "max_generation_mw": 800.0
          },
          "unit_groups": [
            { "id": 0, "name": "Beta", "bus_id": 0,
              "min_generation_mw": 0.0, "max_generation_mw": 800.0,
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0 }
          ]
        }"#;

        let json_forward = format!(r#"{{ "hydros": [{entry_a}, {entry_b}] }}"#);
        let json_reversed = format!(r#"{{ "hydros": [{entry_b}, {entry_a}] }}"#);
        let global = make_global();

        let f1 = write_json(&json_forward);
        let f2 = write_json(&json_reversed);
        let hydros1 = parse_hydros(f1.path(), &global).unwrap();
        let hydros2 = parse_hydros(f2.path(), &global).unwrap();

        assert_eq!(
            hydros1, hydros2,
            "results must be identical regardless of input ordering"
        );
        assert_eq!(hydros1[0].id, EntityId(0));
        assert_eq!(hydros1[1].id, EntityId(1));
    }

    // ── file not found → IoError ─────────────────────────────────────────────

    /// Given a nonexistent path, `parse_hydros` returns `Err(LoadError::IoError)`.
    #[test]
    fn test_file_not_found() {
        let path = Path::new("/nonexistent/system/hydros.json");
        let global = make_global();
        let err = parse_hydros(path, &global).unwrap_err();
        match &err {
            LoadError::IoError { path: p, .. } => {
                assert_eq!(p, path);
            }
            other => panic!("expected IoError, got: {other:?}"),
        }
    }

    // ── invalid JSON → ParseError ─────────────────────────────────────────────

    /// Given invalid JSON, `parse_hydros` returns `Err(LoadError::ParseError)`.
    #[test]
    fn test_invalid_json() {
        let f = write_json(r#"{"hydros": [not valid json}}"#);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError for invalid JSON, got: {err:?}"
        );
    }

    // ── Additional edge cases ─────────────────────────────────────────────────

    /// Empty `hydros` array is valid — returns an empty Vec.
    #[test]
    fn test_empty_hydros_array() {
        let json = r#"{ "hydros": [] }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();
        assert!(hydros.is_empty());
    }

    /// `min_storage_hm3 == max_storage_hm3` (degenerate reservoir) is valid.
    #[test]
    fn test_reservoir_min_equals_max_is_valid() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Deg",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 500.0, "max_storage_hm3": 500.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 0, "name": "Deg", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let result = parse_hydros(f.path(), &global);
        assert!(
            result.is_ok(),
            "min_storage == max_storage should be valid, got: {result:?}"
        );
    }

    // ── evaporation reference_volumes_hm3 ─────────────────────────────────────

    /// Helper: reservoir with min=1000 hm³, max=20000 hm³ and evaporation coefficients.
    const HYDRO_WITH_EVAP_BASE: &str = r#"{
      "id": 0, "name": "ReservoirEvap",
      "operational_start_date": "2024-01-01",
      "downstream_id": null,
      "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
      "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
      "generation": {
        "model": "constant_productivity",
        "min_turbined_m3s": 0.0,
        "max_turbined_m3s": 1000.0,
        "min_generation_mw": 0.0,
        "max_generation_mw": 750.0
      },
      "unit_groups": [
        { "id": 0, "name": "ReservoirEvap", "bus_id": 0,
          "min_generation_mw": 0.0, "max_generation_mw": 750.0,
          "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0 }
      ]
    }"#;

    /// Given a `hydros.json` with `evaporation.reference_volumes_hm3` containing 12
    /// valid values within reservoir bounds, the returned `Hydro` has
    /// `evaporation_reference_volumes_hm3 == Some([f64; 12])`.
    #[test]
    fn test_evaporation_reference_volumes_happy_path() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ReservoirEvap",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 1000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 750.0
            },
            "evaporation": {
              "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150],
              "reference_volumes_hm3": [15000, 12000, 10000, 8000, 6000, 5000, 5500, 7000, 9000, 11000, 13000, 14500]
            },
            "unit_groups": [
              { "id": 0, "name": "ReservoirEvap", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 750.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        let ref_vols = hydros[0]
            .evaporation_reference_volumes_hm3
            .expect("reference_volumes_hm3 should be Some");
        assert_eq!(ref_vols.len(), 12);
        assert!((ref_vols[0] - 15000.0).abs() < f64::EPSILON);
        assert!((ref_vols[5] - 5000.0).abs() < f64::EPSILON);
        assert!((ref_vols[11] - 14500.0).abs() < f64::EPSILON);
    }

    /// Given a `hydros.json` where the evaporation block has no
    /// `reference_volumes_hm3` key, the returned `Hydro` has
    /// `evaporation_reference_volumes_hm3 == None`.
    #[test]
    fn test_evaporation_reference_volumes_absent_is_none() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ReservoirEvap",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 1000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 750.0
            },
            "evaporation": { "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150] },
            "unit_groups": [
              { "id": 0, "name": "ReservoirEvap", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 750.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 1000.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(
            hydros[0].evaporation_reference_volumes_hm3.is_none(),
            "reference_volumes_hm3 should be None when key is absent from JSON"
        );
    }

    /// Given `reference_volumes_hm3` with 11 elements (wrong length), `parse_hydros`
    /// returns `LoadError::SchemaError` with a message containing "exactly 12 elements".
    #[test]
    fn test_evaporation_reference_volumes_wrong_length() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ReservoirEvap",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 1000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 750.0
            },
            "evaporation": {
              "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150],
              "reference_volumes_hm3": [10000, 9000, 8000, 7000, 6000, 5000, 5500, 6500, 7500, 8500, 9500]
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "ReservoirEvap" (id=0): evaporation reference_volumes_hm3 must have exactly 12 elements (one per calendar month), got 11"#
                );
                assert!(
                    field.contains("reference_volumes_hm3"),
                    "field should contain 'reference_volumes_hm3', got: {field}"
                );
                assert!(
                    message.contains("exactly 12 elements"),
                    "message should contain 'exactly 12 elements', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given `reference_volumes_hm3` with a NaN value, `validate_evaporation`
    /// returns `LoadError::SchemaError`.
    #[test]
    fn test_evaporation_reference_volumes_nan_value() {
        // NaN is injected via RawEvaporation directly — JSON has no NaN literal.
        let evap = RawEvaporation {
            coefficients_mm: vec![0.0; 12],
            reference_volumes_hm3: Some({
                let mut v = vec![5000.0; 12];
                v[3] = f64::NAN;
                v
            }),
        };
        let path = Path::new("hydros.json");
        let err = validate_evaporation(&evap, 0, path, 1000.0, 20000.0).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert!(
                    field.contains("reference_volumes_hm3"),
                    "field should contain 'reference_volumes_hm3', got: {field}"
                );
                assert!(
                    message.contains("finite"),
                    "message should contain 'finite', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given `reference_volumes_hm3` with a value exceeding `max_storage_hm3`,
    /// `parse_hydros` returns `LoadError::SchemaError` with a message containing
    /// "`max_storage_hm3`".
    #[test]
    fn test_evaporation_reference_volumes_exceeds_max_storage() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ReservoirEvap",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 1000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 750.0
            },
            "evaporation": {
              "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150],
              "reference_volumes_hm3": [25000, 12000, 10000, 8000, 6000, 5000, 5500, 7000, 9000, 11000, 13000, 14500]
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "ReservoirEvap" (id=0): evaporation reference_volumes_hm3[0] (25000) must be <= max_storage_hm3 (20000)"#
                );
                assert!(
                    field.contains("reference_volumes_hm3"),
                    "field should contain 'reference_volumes_hm3', got: {field}"
                );
                assert!(
                    message.contains("max_storage_hm3"),
                    "message should contain 'max_storage_hm3', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given `reference_volumes_hm3` with a value below `min_storage_hm3`,
    /// `parse_hydros` returns `LoadError::SchemaError` with a message containing
    /// "`min_storage_hm3`".
    #[test]
    fn test_evaporation_reference_volumes_below_min_storage() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "ReservoirEvap",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 1000.0, "max_storage_hm3": 20000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 1000.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 750.0
            },
            "evaporation": {
              "coefficients_mm": [150, 130, 120, 90, 60, 40, 30, 40, 70, 100, 130, 150],
              "reference_volumes_hm3": [500, 12000, 10000, 8000, 6000, 5000, 5500, 7000, 9000, 11000, 13000, 14500]
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "ReservoirEvap" (id=0): evaporation reference_volumes_hm3[0] (500) must be >= min_storage_hm3 (1000)"#
                );
                assert!(
                    field.contains("reference_volumes_hm3"),
                    "field should contain 'reference_volumes_hm3', got: {field}"
                );
                assert!(
                    message.contains("min_storage_hm3"),
                    "message should contain 'min_storage_hm3', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Additional edge case: no evaporation block → reference volumes also None ─

    /// When the entire `evaporation` block is absent, both evaporation fields are
    /// `None`.
    #[test]
    fn test_no_evaporation_block_both_fields_none() {
        let json = format!(r#"{{ "hydros": [{HYDRO_WITH_EVAP_BASE}] }}"#);
        let f = write_json(&json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert!(hydros[0].evaporation_coefficients_mm.is_none());
        assert!(hydros[0].evaporation_reference_volumes_hm3.is_none());
    }

    // ── inline productivity_mw_per_m3s is rejected ───────────────────────────

    /// Given a `hydros.json` whose `generation` block contains a
    /// `productivity_mw_per_m3s` field, `parse_hydros` returns an `Err` whose
    /// message contains the substring `"productivity_mw_per_m3s"`: no
    /// `RawGeneration` variant has the field, and `#[serde(deny_unknown_fields)]`
    /// makes it a hard parse error rather than a silently ignored key.
    #[test]
    fn hydros_json_rejects_inline_productivity() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Plant",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "productivity_mw_per_m3s": 1.0,
              "min_turbined_m3s": 0.0,
              "max_turbined_m3s": 100.0,
              "min_generation_mw": 0.0,
              "max_generation_mw": 100.0
            }
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("productivity_mw_per_m3s"),
            "error message should name the rejected field 'productivity_mw_per_m3s', got: {msg}"
        );
    }

    // ── a plant-level bus_id is rejected ─────────────────────────────────────

    /// Given a `hydros.json` whose hydro carries a plant-level `"bus_id"` key,
    /// `parse_hydros` returns `Err(LoadError::ParseError)` — serde's
    /// `deny_unknown_fields` message is "unknown field", which does not match
    /// `parse_hydros`'s "unknown variant" / "missing field" reclassification, so it
    /// falls through to `LoadError::parse` rather than `LoadError::SchemaError`.
    /// The message names `bus_id`; the bus is declared per unit group
    /// (`unit_groups[].bus_id`).
    #[test]
    fn test_plant_level_bus_id_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Plant", "bus_id": 0,
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 0, "name": "G0", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 250.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            matches!(err, LoadError::ParseError { .. }),
            "expected ParseError for a plant-level bus_id, got: {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("bus_id"),
            "error message should name the rejected field 'bus_id', got: {msg}"
        );
    }

    /// `$schema` field is accepted and ignored.
    #[test]
    fn test_schema_field_is_ignored() {
        let json = r#"{
          "$schema": "https://raw.githubusercontent.com/ons-ccee-epe/novomodelo/refs/heads/main/schemas/hydros.schema.json",
          "hydros": [{
            "id": 0, "name": "H",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 100.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 100.0,
              "min_generation_mw": 0.0, "max_generation_mw": 50.0
            },
            "unit_groups": [
              { "id": 0, "name": "H", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 50.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": 100.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let result = parse_hydros(f.path(), &global);
        assert!(
            result.is_ok(),
            "$schema field should be ignored, got: {result:?}"
        );
    }

    // ── unit_groups — absent, null, empty-array rejection ─────────────────────

    /// Given two hydros declaring no `unit_groups` key, `parse_hydros` rejects
    /// the first one with a `SchemaError` naming `hydros[0].unit_groups`.
    #[test]
    fn test_absent_unit_groups_is_rejected() {
        let hydro_a = r#"{
          "id": 1, "name": "AlphaPlant",
          "operational_start_date": "2024-01-01",
          "downstream_id": null,
          "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
          "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
          "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 5.0, "max_turbined_m3s": 200.0,
            "min_generation_mw": 10.0, "max_generation_mw": 90.0
          }
        }"#;
        let hydro_b = r#"{
          "id": 2, "name": "BetaPlant",
          "operational_start_date": "2024-01-01",
          "downstream_id": null,
          "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 2000.0 },
          "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
          "generation": {
            "model": "constant_productivity",
            "min_turbined_m3s": 15.0, "max_turbined_m3s": 300.0,
            "min_generation_mw": 25.0, "max_generation_mw": 150.0
          }
        }"#;
        let json = format!(r#"{{ "hydros": [{hydro_a}, {hydro_b}] }}"#);
        let f = write_json(&json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    message,
                    r#"Hydro "AlphaPlant" (id=1): unit_groups is required: declare at least one group with id, name, bus_id, min/max_generation_mw and min/max_turbined_m3s"#
                );
                assert_eq!(field, "hydros[0].unit_groups");
                assert!(
                    message.contains("unit_groups is required"),
                    "message should state the declare-or-reject rule, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given a hydro with `"unit_groups": null`, `parse_hydros` returns the same
    /// `SchemaError` as the absent case, not a serde type error.
    #[test]
    fn test_null_unit_groups_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "NullGroups",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": null
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(field, "hydros[0].unit_groups");
                assert!(
                    message.contains("unit_groups is required"),
                    "message should state the declare-or-reject rule, got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given a hydro declaring three groups in file order `id = [7, 3, 5]` (groups
    /// 7 and 3 sharing one bus, group 5 on a different bus, all bound values
    /// pairwise distinct), `parse_hydros` returns them sorted ascending by `id`
    /// with no group carrying the plant-mirror id.
    #[test]
    fn test_declared_unit_groups_are_parsed_and_sorted_by_id() {
        let json = r#"{
          "hydros": [{
            "id": 9, "name": "Plant9",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 7, "name": "G7", "bus_id": 40,
                "min_generation_mw": 11.0, "max_generation_mw": 21.0,
                "min_turbined_m3s": 31.0, "max_turbined_m3s": 41.0 },
              { "id": 3, "name": "G3", "bus_id": 40,
                "min_generation_mw": 12.0, "max_generation_mw": 22.0,
                "min_turbined_m3s": 32.0, "max_turbined_m3s": 42.0 },
              { "id": 5, "name": "G5", "bus_id": 50,
                "min_generation_mw": 13.0, "max_generation_mw": 23.0,
                "min_turbined_m3s": 33.0, "max_turbined_m3s": 43.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let hydros = parse_hydros(f.path(), &global).unwrap();

        assert_eq!(hydros.len(), 1);
        let groups = &hydros[0].unit_groups;
        assert_eq!(groups.len(), 3);

        assert_eq!(groups[0].id, EntityId(3));
        assert_eq!(groups[0].name, "G3");
        assert_eq!(groups[0].bus_id, EntityId(40));
        assert_eq!(groups[0].min_generation_mw.to_bits(), 12.0_f64.to_bits());
        assert_eq!(groups[0].max_generation_mw.to_bits(), 22.0_f64.to_bits());
        assert_eq!(groups[0].min_turbined_m3s.to_bits(), 32.0_f64.to_bits());
        assert_eq!(groups[0].max_turbined_m3s.to_bits(), 42.0_f64.to_bits());

        assert_eq!(groups[1].id, EntityId(5));
        assert_eq!(groups[1].name, "G5");
        assert_eq!(groups[1].bus_id, EntityId(50));
        assert_eq!(groups[1].min_generation_mw.to_bits(), 13.0_f64.to_bits());
        assert_eq!(groups[1].max_generation_mw.to_bits(), 23.0_f64.to_bits());
        assert_eq!(groups[1].min_turbined_m3s.to_bits(), 33.0_f64.to_bits());
        assert_eq!(groups[1].max_turbined_m3s.to_bits(), 43.0_f64.to_bits());

        assert_eq!(groups[2].id, EntityId(7));
        assert_eq!(groups[2].name, "G7");
        assert_eq!(groups[2].bus_id, EntityId(40));
        assert_eq!(groups[2].min_generation_mw.to_bits(), 11.0_f64.to_bits());
        assert_eq!(groups[2].max_generation_mw.to_bits(), 21.0_f64.to_bits());
        assert_eq!(groups[2].min_turbined_m3s.to_bits(), 31.0_f64.to_bits());
        assert_eq!(groups[2].max_turbined_m3s.to_bits(), 41.0_f64.to_bits());

        assert!(
            groups.iter().all(|g| g.id != EntityId(0)),
            "no declared group should carry the plant-mirror group's id 0"
        );
    }

    /// Given `"unit_groups": []` (explicitly declared empty array), `parse_hydros`
    /// returns `Err(LoadError::SchemaError)` naming `hydros[0].unit_groups`.
    #[test]
    fn test_empty_unit_groups_array_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": []
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(field, "hydros[0].unit_groups");
                assert!(
                    message.contains("unit_groups"),
                    "message should mention 'unit_groups', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Given a declared unit group with a negative `min_turbined_m3s`,
    /// `parse_hydros` returns `Err(LoadError::SchemaError)` naming
    /// `hydros[0].unit_groups[0].min_turbined_m3s`.
    #[test]
    fn test_unit_group_negative_min_turbined_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 1, "name": "G1", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 100.0,
                "min_turbined_m3s": -1.0, "max_turbined_m3s": 100.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "Bad" (id=0): min_turbined_m3s must be >= 0, got -1"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field == "hydros[0].unit_groups[0].min_turbined_m3s"),
            "expected SchemaError naming hydros[0].unit_groups[0].min_turbined_m3s, got: {err:?}"
        );
    }

    /// Given a declared unit group with a negative `max_turbined_m3s`,
    /// `parse_hydros` returns `Err(LoadError::SchemaError)` naming
    /// `hydros[0].unit_groups[0].max_turbined_m3s`. This is the guard that
    /// closes the envelope hole: a negative group maximum would otherwise
    /// cancel a sibling group's excess in the `UNIT_GROUP_MAXIMA_EXCEED_PLANT` sum.
    #[test]
    fn test_unit_group_negative_max_turbined_is_rejected() {
        let json = r#"{
          "hydros": [{
            "id": 0, "name": "Bad",
            "operational_start_date": "2024-01-01",
            "downstream_id": null,
            "reservoir": { "min_storage_hm3": 0.0, "max_storage_hm3": 1000.0 },
            "outflow": { "min_outflow_m3s": 0.0, "max_outflow_m3s": null },
            "generation": {
              "model": "constant_productivity",
              "min_turbined_m3s": 0.0, "max_turbined_m3s": 500.0,
              "min_generation_mw": 0.0, "max_generation_mw": 250.0
            },
            "unit_groups": [
              { "id": 1, "name": "G1", "bus_id": 0,
                "min_generation_mw": 0.0, "max_generation_mw": 100.0,
                "min_turbined_m3s": 0.0, "max_turbined_m3s": -100.0 }
            ]
          }]
        }"#;
        let f = write_json(json);
        let global = make_global();
        let err = parse_hydros(f.path(), &global).unwrap_err();
        assert!(
            err.schema_message().as_deref()
                == Some(r#"Hydro "Bad" (id=0): max_turbined_m3s must be >= 0, got -100"#),
            "{err:?}"
        );
        assert!(
            matches!(&err, LoadError::SchemaError { field, .. } if field == "hydros[0].unit_groups[0].max_turbined_m3s"),
            "expected SchemaError naming hydros[0].unit_groups[0].max_turbined_m3s, got: {err:?}"
        );
    }
}
