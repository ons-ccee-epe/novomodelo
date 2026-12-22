//! [`write_dictionaries`] writes the self-documenting files to
//! `training/dictionaries/`:
//!
//! - `codes.json` — categorical code mappings (operative state, bound type, etc.)
//! - `entities.csv` — one row per entity with id, name, bus, and system columns
//! - `variables.csv` — one row per column across all output Parquet schemas
//! - `bounds.parquet` — per-entity, per-stage bound values
//!
//! [`write_forward_pass_dictionary`] writes `forward_passes.csv` beside them,
//! documenting only the columns the forward-pass export adds.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Builder, Int8Builder, Int32Builder, RecordBatch};
use arrow::datatypes::{DataType, Field};
use novomodelo_core::{Stage, System};

use crate::output::atomic::{ensure_parent_dir, write_bytes_atomic, write_parquet_atomic};
use crate::output::error::OutputError;
use crate::output::file_registry::OUTPUT_FILES;
use crate::output::schemas::{OUTPUT_SCHEMAS, SchemaRegistryEntry, bounds_schema, schema_entry};
#[cfg(test)]
use crate::output::schemas::{hydro_bus_generation_schema, hydros_schema};
use crate::output::statistics::{ColumnRule, RawLayout, STATISTICS_FAMILIES};

// ─── Entity type codes (SS3) ─────────────────────────────────────────────────

const OUTPUT_ENTITY_HYDRO: i8 = 0;
const OUTPUT_ENTITY_THERMAL: i8 = 1;
const OUTPUT_ENTITY_BUS: i8 = 2;
const OUTPUT_ENTITY_LINE: i8 = 3;
const OUTPUT_ENTITY_PUMPING_STATION: i8 = 4;
const OUTPUT_ENTITY_CONTRACT: i8 = 5;
const OUTPUT_ENTITY_NON_CONTROLLABLE: i8 = 7;
const OUTPUT_ENTITY_HYDRO_UNIT_GROUP: i8 = 8;
// 9 is reserved for a future thermal unit group; do not reuse it.

// ─── Bound type codes (SS3) ──────────────────────────────────────────────────

const BOUND_STORAGE_MIN: i8 = 0;
const BOUND_STORAGE_MAX: i8 = 1;
const BOUND_TURBINED_MIN: i8 = 2;
const BOUND_TURBINED_MAX: i8 = 3;
const BOUND_OUTFLOW_MIN: i8 = 4;
const BOUND_OUTFLOW_MAX: i8 = 5;
const BOUND_GENERATION_MIN: i8 = 6;
const BOUND_GENERATION_MAX: i8 = 7;
const BOUND_FLOW_MIN: i8 = 8;
const BOUND_FLOW_MAX: i8 = 9;

// ─── Public entry point ───────────────────────────────────────────────────────

/// Write the dictionary files — `codes.json`, `entities.csv`, `variables.csv`,
/// `bounds.parquet` (see module doc) — to `path`.
///
/// `path` must point to an already-created dictionaries directory (typically
/// `output_dir/training/dictionaries/`).
///
/// # Errors
///
/// - [`OutputError::IoError`] for file write failures.
/// - [`OutputError::SerializationError`] for Arrow `RecordBatch` construction
///   failures in `bounds.parquet`, or a bounds table longer than the study
///   stages.
/// - [`OutputError::ManifestError`] for JSON serialization failures.
pub fn write_dictionaries(path: &Path, system: &System) -> Result<(), OutputError> {
    write_codes_json(path)?;
    write_entities_csv(path, system)?;
    write_variables_csv(path)?;
    write_bounds_parquet(path, system)?;
    Ok(())
}

// ─── codes.json ──────────────────────────────────────────────────────────────

/// Write `codes.json`: code-to-label mappings for every categorical integer
/// code used in the Parquet output files.
fn write_codes_json(path: &Path) -> Result<(), OutputError> {
    let generated_at = chrono::Utc::now().to_rfc3339();

    let content = serde_json::json!({
        "version": "1.0",
        "generated_at": generated_at,
        "operative_state": {
            "0": "deactivated",
            "1": "maintenance",
            "2": "operating",
            "3": "saturated"
        },
        "storage_binding": {
            "0": "none",
            "1": "below_minimum",
            "2": "above_maximum",
            "3": "both"
        },
        "contract_type": {
            "0": "import",
            "1": "export"
        },
        "entity_type": {
            "0": "hydro",
            "1": "thermal",
            "2": "bus",
            "3": "line",
            "4": "pumping_station",
            "5": "contract",
            "7": "non_controllable",
            "8": "hydro_unit_group"
        },
        "bound_type": {
            "0": "storage_min",
            "1": "storage_max",
            "2": "turbined_min",
            "3": "turbined_max",
            "4": "outflow_min",
            "5": "outflow_max",
            "6": "generation_min",
            "7": "generation_max",
            "8": "flow_min",
            "9": "flow_max"
        }
    });

    let json_str =
        serde_json::to_string_pretty(&content).map_err(|e| OutputError::ManifestError {
            manifest_type: "codes.json".to_string(),
            message: e.to_string(),
        })?;

    write_bytes_atomic(path.join("codes.json").as_path(), json_str.as_bytes())
}

// ─── entities.csv ────────────────────────────────────────────────────────────

fn finish_csv_atomic(mut wtr: csv::Writer<Vec<u8>>, file_path: &Path) -> Result<(), OutputError> {
    wtr.flush().map_err(|e| OutputError::io(file_path, e))?;
    let bytes = wtr
        .into_inner()
        .map_err(|e| OutputError::io(file_path, std::io::Error::other(e)))?;
    write_bytes_atomic(file_path, &bytes)
}

/// Write `entities.csv`, one row per entity, ordered by `entity_type_code`
/// ascending then by entity ID (canonical accessor order). The
/// `entity_type_code` 8 block breaks that second axis: a group's `entity_id`
/// is plant-scoped, so it orders plant-major (canonical `System::hydros()`
/// order) then group-minor (each plant's own id-sorted `unit_groups` order).
fn write_entities_csv(path: &Path, system: &System) -> Result<(), OutputError> {
    let file_path = path.join("entities.csv");
    let mut wtr = csv::Writer::from_writer(Vec::new());

    wtr.write_record([
        "entity_type_code",
        "entity_id",
        "name",
        "bus_id",
        "system_id",
    ])
    .map_err(|e| OutputError::io(&file_path, std::io::Error::other(e)))?;

    let mut write_row = |entity_type: i8, id: i32, name: &str, bus_id: i32| {
        wtr.write_record([
            entity_type.to_string(),
            id.to_string(),
            name.to_string(),
            bus_id.to_string(),
            "0".to_string(),
        ])
        .map_err(|e| OutputError::io(&file_path, std::io::Error::other(e)))
    };

    for h in system.hydros() {
        // The plant's hydro_unit_group rows own the bus association; a split
        // plant has no single owning bus.
        write_row(OUTPUT_ENTITY_HYDRO, h.id.0, &h.name, -1)?;
    }

    for t in system.thermals() {
        write_row(OUTPUT_ENTITY_THERMAL, t.id.0, &t.name, t.bus_id.0)?;
    }

    for b in system.buses() {
        write_row(OUTPUT_ENTITY_BUS, b.id.0, &b.name, b.id.0)?;
    }

    for l in system.lines() {
        // A line connects two buses, so it has no single owning bus.
        write_row(OUTPUT_ENTITY_LINE, l.id.0, &l.name, -1)?;
    }

    for p in system.pumping_stations() {
        write_row(OUTPUT_ENTITY_PUMPING_STATION, p.id.0, &p.name, p.bus_id.0)?;
    }

    for c in system.contracts() {
        write_row(OUTPUT_ENTITY_CONTRACT, c.id.0, &c.name, c.bus_id.0)?;
    }

    for n in system.non_controllable_sources() {
        write_row(OUTPUT_ENTITY_NON_CONTROLLABLE, n.id.0, &n.name, n.bus_id.0)?;
    }

    for h in system.hydros() {
        for g in &h.unit_groups {
            write_row(
                OUTPUT_ENTITY_HYDRO_UNIT_GROUP,
                g.id.0,
                &format!("{}/{}", h.id.0, g.name),
                g.bus_id.0,
            )?;
        }
    }

    finish_csv_atomic(wtr, &file_path)
}

// ─── variables.csv ───────────────────────────────────────────────────────────

/// Every `(file, entry)` pair `variables.csv` documents.
fn variables_csv_schemas() -> Vec<(&'static str, &'static SchemaRegistryEntry)> {
    OUTPUT_SCHEMAS
        .iter()
        .filter_map(|entry| entry.csv_label.map(|label| (label, entry)))
        .collect()
}

/// Write `variables.csv`, one row per column across every output schema, grouped
/// by file and ordered by column position within each schema.
fn write_variables_csv(path: &Path) -> Result<(), OutputError> {
    let file_path = path.join("variables.csv");
    let mut wtr = csv::Writer::from_writer(Vec::new());

    write_column_header(&mut wtr, &file_path)?;

    for (label, entry) in &variables_csv_schemas() {
        for field in &documented_fields(entry) {
            write_field_row(&mut wtr, label, entry.name, field, &file_path)?;
        }
    }

    finish_csv_atomic(wtr, &file_path)
}

fn write_column_header(
    wtr: &mut csv::Writer<Vec<u8>>,
    file_path: &Path,
) -> Result<(), OutputError> {
    wtr.write_record([
        "file",
        "column",
        "type",
        "unit",
        "description",
        "nullable",
        "block_aggregation",
        "entity_aggregation",
    ])
    .map_err(|e| OutputError::io(file_path, std::io::Error::other(e)))
}

/// The fields of `entry`'s schema absent from the schema it takes metadata
/// from, or every field when it carries its own metadata.
fn documented_fields(entry: &SchemaRegistryEntry) -> Vec<Field> {
    let source = entry
        .metadata_from
        .and_then(schema_entry)
        .map(|source| (source.schema_fn)());
    (entry.schema_fn)()
        .fields()
        .iter()
        .filter(|field| {
            source
                .as_ref()
                .is_none_or(|source| source.field_with_name(field.name()).is_err())
        })
        .map(|field| field.as_ref().clone())
        .collect()
}

/// The rule of `column` when `schema_name` backs the raw rows of a statistics
/// family, found through the family's raw `OUTPUT_FILES` path.
fn column_rule_for(schema_name: &str, column: &str) -> Option<&'static ColumnRule> {
    let family = STATISTICS_FAMILIES.iter().find(|family| {
        OUTPUT_FILES.iter().any(|file| {
            file.schema == schema_name
                && file.path.strip_prefix("simulation/").is_some_and(|raw| {
                    let subpath = match family.layout {
                        RawLayout::ScenarioPartitions => Some(raw),
                        RawLayout::ScenarioRows => raw.strip_suffix(".parquet"),
                    };
                    subpath == Some(family.subpath)
                })
        })
    })?;
    family.rules.iter().find(|rule| rule.column == column)
}

fn write_field_row(
    wtr: &mut csv::Writer<Vec<u8>>,
    label: &str,
    schema_name: &str,
    field: &Field,
    file_path: &Path,
) -> Result<(), OutputError> {
    let nullable = if field.is_nullable() { "true" } else { "false" };
    let (block, entity) = column_rule_for(schema_name, field.name())
        .map(|rule| (rule.block.to_string(), rule.entity.to_string()))
        .unwrap_or_default();
    wtr.write_record([
        label,
        field.name().as_str(),
        arrow_type_str(field.data_type()),
        unit_for(schema_name, field.name()),
        description_for(schema_name, field.name()),
        nullable,
        &block,
        &entity,
    ])
    .map_err(|e| OutputError::io(file_path, std::io::Error::other(e)))
}

// ─── forward_passes.csv ──────────────────────────────────────────────────────

const FORWARD_PASS_EXPORT_PREFIX: &str = "training/forward_passes/";

/// Every forward-pass export dataset in registry order, labelled by its path
/// below `training/`.
fn forward_pass_dictionary_schemas() -> Vec<(&'static str, &'static SchemaRegistryEntry)> {
    OUTPUT_FILES
        .iter()
        .filter(|file| file.path.starts_with(FORWARD_PASS_EXPORT_PREFIX))
        .filter_map(|file| {
            let label = file.path.strip_prefix("training/")?;
            schema_entry(file.schema).map(|entry| (label, entry))
        })
        .collect()
}

/// Write `training/dictionaries/forward_passes.csv` under `output_dir` (directories created
/// if missing): the `variables.csv` layout, one row per column a forward-pass export dataset
/// adds to the schema it takes metadata from. Every other column is already
/// documented in `variables.csv` under the source schema's label.
///
/// # Errors
///
/// [`OutputError::IoError`] for directory creation or file write failures.
pub fn write_forward_pass_dictionary(output_dir: &Path) -> Result<(), OutputError> {
    let file_path = output_dir.join("training/dictionaries/forward_passes.csv");
    ensure_parent_dir(&file_path)?;
    let mut wtr = csv::Writer::from_writer(Vec::new());
    write_column_header(&mut wtr, &file_path)?;

    for (label, entry) in &forward_pass_dictionary_schemas() {
        for field in &documented_fields(entry) {
            write_field_row(&mut wtr, label, entry.name, field, &file_path)?;
        }
    }

    finish_csv_atomic(wtr, &file_path)
}

fn arrow_type_str(dt: &DataType) -> &'static str {
    match dt {
        DataType::Int8 => "i8",
        DataType::Int32 => "i32",
        DataType::Int64 => "i64",
        DataType::UInt32 => "u32",
        DataType::UInt64 => "u64",
        DataType::Float64 => "f64",
        DataType::Boolean => "bool",
        DataType::Utf8 => "string",
        DataType::Date32 => "date32",
        _ => "unknown",
    }
}

const VARIES: &str = "varies";

const UNIT_SUFFIXES: [(&str, &str); 7] = [
    ("_mwh", "MWh"),
    ("_mw", "MW"),
    ("_hm3", "hm3"),
    ("_m3s", "m3/s"),
    ("_ms", "ms"),
    ("_percent", "%"),
    ("_cost", "$"),
];

const NAMED_UNITS: &[(&str, &str, &str)] = &[
    ("buses", "spot_price", "$/MWh"),
    ("contracts", "price_per_mwh", "$/MWh"),
    ("hydros", "water_value_per_hm3", "$/hm3"),
    ("hydros", "tailrace_level_m", "m"),
    ("hydros", "net_head_m", "m"),
    ("hydros", "min_outflow_marginal_cost_per_hm3", "$/hm3"),
    ("hydros", "max_outflow_benefit_per_hm3", "$/hm3"),
    ("hydros", "min_turbined_marginal_cost_per_hm3", "$/hm3"),
    ("hydros", "max_turbined_benefit_per_hm3", "$/hm3"),
    ("hydros", "min_generation_marginal_cost_per_mwh", "$/MWh"),
    ("hydros", "max_generation_benefit_per_mwh", "$/MWh"),
    ("hydros", "min_storage_marginal_cost_per_hm3", "$/hm3"),
    ("hydros", "max_storage_benefit_per_hm3", "$/hm3"),
    ("hydros", "filling_target_marginal_cost_per_hm3", "$/hm3"),
    ("hydros", "evaporation_marginal_cost_per_hm3", "$/hm3"),
    ("thermals", "min_generation_marginal_cost_per_mwh", "$/MWh"),
    ("thermals", "max_generation_benefit_per_mwh", "$/MWh"),
    ("thermals", "anticipated_decision_benefit_per_mwh", "$/MWh"),
    ("thermals", "anticipated_committed_benefit_per_mwh", "$/MWh"),
    (
        "hydro_bus_generation",
        "min_turbined_marginal_cost_per_hm3",
        "$/hm3",
    ),
    (
        "hydro_bus_generation",
        "max_turbined_benefit_per_hm3",
        "$/hm3",
    ),
    (
        "hydro_bus_generation",
        "min_generation_marginal_cost_per_mwh",
        "$/MWh",
    ),
    (
        "hydro_bus_generation",
        "max_generation_benefit_per_mwh",
        "$/MWh",
    ),
    ("exchanges", "direct_exchange_benefit_per_mwh", "$/MWh"),
    ("exchanges", "reverse_exchange_benefit_per_mwh", "$/MWh"),
    (
        "anticipated_lanes",
        "anticipated_decision_benefit_per_mwh",
        "$/MWh",
    ),
    (
        "anticipated_in_transit",
        "committed_benefit_per_mwh",
        "$/MWh",
    ),
    ("convergence", "lower_bound", "$"),
    ("convergence", "upper_bound", "$"),
    ("convergence", "upper_bound_std", "$"),
    ("fpha_hyperplanes", "gamma_0", "MW"),
    ("fpha_hyperplanes", "gamma_v", "MW/hm3"),
    ("fpha_hyperplanes", "gamma_q", "MW/(m3/s)"),
    ("fpha_hyperplanes", "gamma_s", "MW/(m3/s)"),
    ("fpha_deviation_points", "v", "hm3"),
    ("fpha_deviation_points", "q", "m3/s"),
    ("fpha_deviation_points", "fph_exact", "MW"),
    ("fpha_deviation_points", "fpha_fitted", "MW"),
    ("fpha_deviation_points", "deviation", "MW"),
    ("bounds", "bound_value", VARIES),
    ("generic_violations", "slack_value", VARIES),
    ("generic_violations", "bound_lower_marginal_cost", VARIES),
    ("generic_violations", "bound_upper_benefit", VARIES),
    ("in_transit", "in_transit_water_value_per_hm3", "$/hm3"),
    ("generic_activation", "bound_lower", VARIES),
    ("generic_activation", "bound_upper", VARIES),
    ("fpha_active_planes", "plane_benefit_per_mwh", "$/MWh"),
    ("generic_constraint_rows", "bound_lower", VARIES),
    ("generic_constraint_rows", "bound_upper", VARIES),
    ("generic_constraint_rows", "slack_penalty", VARIES),
    ("generic_constraint_terms", "coefficient", VARIES),
    ("generic_constraint_data_reads", "value", "MW"),
];

fn suffix_unit(name: &str) -> &'static str {
    UNIT_SUFFIXES
        .iter()
        .find(|(suffix, _)| name.ends_with(suffix))
        .map_or("", |&(_, unit)| unit)
}

fn metadata_schema(entry: &SchemaRegistryEntry) -> &'static str {
    entry.metadata_from.unwrap_or(entry.name)
}

/// The names a column's unit and description are looked up under: `schema`
/// itself, then the schema its registry row takes metadata from.
fn metadata_lookup_names(schema: &str) -> [&str; 2] {
    let inherited: &str = schema_entry(schema).map_or(schema, |entry| metadata_schema(entry));
    [schema, inherited]
}

fn find_named<'t, T>(table: &'t [(&str, &str, T)], schema: &str, column: &str) -> Option<&'t T> {
    metadata_lookup_names(schema).into_iter().find_map(|name| {
        table
            .iter()
            .find(|&&(s, c, _)| s == name && c == column)
            .map(|(_, _, value)| value)
    })
}

/// Unit of `column` in the registry schema named `schema`: `""` when the
/// column has no unit, [`VARIES`] when the unit depends on the row.
fn unit_for(schema: &str, column: &str) -> &'static str {
    if let Some(&unit) = find_named(NAMED_UNITS, schema, column) {
        return unit;
    }
    if let Some((numerator, denominator)) = column.rsplit_once("_per_") {
        return match (suffix_unit(numerator), denominator) {
            ("MW", "m3s") => "MW/(m3/s)",
            ("m3/s", "hm3") => "(m3/s)/hm3",
            _ => "",
        };
    }
    suffix_unit(column)
}

const DESCRIPTIONS: &[(&str, &str, &str)] = &[
    ("paths", "stage_id", "Declared study stage id"),
    ("costs", "stage_id", "Declared study stage id"),
    ("costs", "block_id", "Block index within stage (nullable)"),
    ("costs", "total_cost", "Total stage cost"),
    ("costs", "immediate_cost", "Immediate (operation) cost"),
    (
        "costs",
        "future_cost",
        "Expected future cost (envelope value)",
    ),
    (
        "costs",
        "discount_factor",
        "Discount factor applied to this stage",
    ),
    ("costs", "thermal_cost", "Total thermal generation cost"),
    (
        "costs",
        "anticipated_thermal_cost",
        "Total anticipated (forward-committed) thermal generation cost",
    ),
    ("costs", "contract_cost", "Total contract cost"),
    ("costs", "deficit_cost", "Total load-deficit penalty cost"),
    ("costs", "excess_cost", "Total excess-generation cost"),
    (
        "costs",
        "storage_violation_cost",
        "Soft minimum-storage floor slack cost of filling plants, counted in the violation category",
    ),
    (
        "costs",
        "filling_target_cost",
        "Filling-target slack cost of filling plants, counted in the violation category",
    ),
    (
        "costs",
        "hydro_violation_cost",
        "Total hydro constraint violation cost",
    ),
    (
        "costs",
        "outflow_violation_below_cost",
        "Cost of minimum outflow violations",
    ),
    (
        "costs",
        "outflow_violation_above_cost",
        "Cost of maximum outflow violations",
    ),
    (
        "costs",
        "turbined_violation_cost",
        "Cost of minimum turbining violations",
    ),
    (
        "costs",
        "generation_violation_cost",
        "Cost of minimum generation violations",
    ),
    (
        "costs",
        "evaporation_violation_cost",
        "Cost of evaporation constraint violations",
    ),
    (
        "costs",
        "withdrawal_violation_cost",
        "Cost of water withdrawal constraint violations",
    ),
    (
        "costs",
        "fpha_violation_cost",
        "Cost of FPHA plane violations, counted in hydro_violation_cost",
    ),
    (
        "costs",
        "inflow_penalty_cost",
        "Total inflow non-negativity penalty",
    ),
    (
        "costs",
        "generic_violation_cost",
        "Total generic constraint violation cost",
    ),
    (
        "costs",
        "spillage_cost",
        "Total spillage regularization cost",
    ),
    (
        "costs",
        "turbined_cost",
        "Total turbined regularization cost",
    ),
    ("costs", "curtailment_cost", "Total curtailment cost"),
    (
        "costs",
        "exchange_cost",
        "Total exchange regularization cost",
    ),
    ("costs", "pumping_cost", "Total pumping cost"),
    ("hydros", "stage_id", "Declared study stage id"),
    (
        "hydros",
        "block_id",
        "Block index within the stage, null on the stage row",
    ),
    ("hydros", "hydro_id", "Hydro plant identifier"),
    ("hydros", "turbined_m3s", "Turbined flow, on block rows"),
    ("hydros", "spillage_m3s", "Spilled flow, on block rows"),
    (
        "hydros",
        "outflow_m3s",
        "Total outflow (turbined + spilled), on block rows",
    ),
    (
        "hydros",
        "evaporation_m3s",
        "Evaporation loss, on the stage row in parallel stages, on block rows in chronological stages",
    ),
    (
        "hydros",
        "diverted_inflow_m3s",
        "Diverted inflow received, on block rows",
    ),
    (
        "hydros",
        "diverted_outflow_m3s",
        "Diverted outflow sent, on block rows",
    ),
    (
        "hydros",
        "incremental_inflow_m3s",
        "Incremental (local) inflow: the raw PAR value, which may be negative; gross of withdrawal and of the inflow non-negativity slack, on the stage row",
    ),
    (
        "hydros",
        "total_inflow_m3s",
        "Total inflow of the plant in the block: its incremental inflow plus the upstream releases, travel-time arrivals and diversions that reach it. Not summable over plants (m3/s), on block rows",
    ),
    (
        "hydros",
        "storage_initial_hm3",
        "Reservoir storage at the start of the stage or block, on the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "storage_final_hm3",
        "Reservoir storage at the end of the stage or block, on the stage row, and on block rows in chronological stages",
    ),
    ("hydros", "generation_mw", "Hydro generation, on block rows"),
    (
        "hydros",
        "generation_mwh",
        "Hydro energy generated, on block rows",
    ),
    (
        "hydros",
        "equivalent_productivity_mw_per_m3s",
        "Equivalent productivity `ρ_eq`, on the stage row",
    ),
    (
        "hydros",
        "accumulated_productivity_mw_per_m3s",
        "Accumulated productivity `ρ_acum` along downstream cascade, on the stage row",
    ),
    (
        "hydros",
        "integrated_equivalent_productivity_mw_per_m3s",
        "Equivalent productivity `ρ_eq` averaged over the reservoir storage range, on the stage row",
    ),
    (
        "hydros",
        "integrated_accumulated_productivity_mw_per_m3s",
        "Storage-range averaged productivity summed along the downstream cascade, on the stage row",
    ),
    (
        "hydros",
        "incremental_inflow_energy_mw",
        "Incremental natural energy inflow (`ρ_acum` · incremental inflow); negative when the incremental inflow is, on the stage row",
    ),
    (
        "hydros",
        "stored_energy_initial_mwh",
        "Stored energy at the start of the stage or block, on the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "stored_energy_final_mwh",
        "Stored energy at the end of the stage or block, on the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "stored_energy_initial_mw",
        "Stored energy at the start of the stage or block, averaged over the stage's total hours, on the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "stored_energy_final_mw",
        "Stored energy at the end of the stage or block, averaged over the stage's total hours, on the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "spillage_cost",
        "Spillage regularization cost, on block rows",
    ),
    (
        "hydros",
        "water_value_per_hm3",
        "Marginal water value: the dual of the row's own water-balance constraint, on the stage row in parallel stages, on block rows in chronological stages",
    ),
    (
        "hydros",
        "storage_binding_code",
        "Storage bound binding code, on the stage row",
    ),
    (
        "hydros",
        "operative_state_code",
        "Operative state code, on the stage row",
    ),
    (
        "hydros",
        "turbined_slack_m3s",
        "Turbined minimum slack, on block rows",
    ),
    (
        "hydros",
        "outflow_slack_below_m3s",
        "Outflow below-minimum slack, on block rows",
    ),
    (
        "hydros",
        "outflow_slack_above_m3s",
        "Outflow above-maximum slack, on block rows",
    ),
    (
        "hydros",
        "generation_slack_mw",
        "Generation minimum slack, on block rows",
    ),
    (
        "hydros",
        "fpha_violation_mw",
        "FPHA plane violation slack, summed over the plant's cells, on block rows",
    ),
    (
        "hydros",
        "storage_violation_below_hm3",
        "Storage below dead-volume violation, on the stage row",
    ),
    (
        "hydros",
        "filling_target_violation_hm3",
        "Filling target violation, on the stage row",
    ),
    (
        "hydros",
        "evaporation_violation_pos_m3s",
        "Over-evaporation constraint violation, on the stage row in parallel stages, on block rows in chronological stages",
    ),
    (
        "hydros",
        "evaporation_violation_neg_m3s",
        "Under-evaporation constraint violation, on the stage row in parallel stages, on block rows in chronological stages",
    ),
    (
        "hydros",
        "inflow_nonnegativity_slack_m3s",
        "Water added to the incremental inflow in the water balance: the non-negativity correction under truncation, at most that correction under truncation_with_penalty, the penalty slack under the penalty method, 0 without one; for a plant before filling it lands, like the inflow, on the plant that receives its inflow, if there is one, on the stage row",
    ),
    (
        "hydros",
        "water_withdrawal_violation_pos_m3s",
        "Over-withdrawal constraint violation, on the stage row",
    ),
    (
        "hydros",
        "water_withdrawal_violation_neg_m3s",
        "Under-withdrawal constraint violation, on the stage row",
    ),
    (
        "hydros",
        "tailrace_flow_m3s",
        "Tailrace flow: the hydro's own release scaled by its outflow factor plus the lateral flow of the plants and incremental inflows that influence it; null unless the hydro uses computed FPHA at the stage, on block rows",
    ),
    (
        "hydros",
        "tailrace_level_m",
        "Tailrace level at the tailrace flow; null unless the hydro uses computed FPHA at the stage, on block rows",
    ),
    (
        "hydros",
        "net_head_m",
        "Net head: forebay level at the block-average storage minus the tailrace level and hydraulic losses, floored at 0; null unless the hydro uses computed FPHA at the stage, on block rows",
    ),
    (
        "hydros",
        "min_outflow_marginal_cost_per_hm3",
        "Cost increase per additional hm3 of minimum outflow in the block; never negative, \
         0 where the minimum does not bind; null before the plant starts filling, outside \
         its operating window or when the hydro_outflow family is not exported, on block rows",
    ),
    (
        "hydros",
        "max_outflow_benefit_per_hm3",
        "Cost decrease per additional hm3 of maximum outflow in the block; never negative, \
         0 where the maximum does not bind; null where no maximum is declared, before the \
         plant starts filling, outside its operating window or when the hydro_outflow \
         family is not exported, on block rows",
    ),
    (
        "hydros",
        "min_turbined_marginal_cost_per_hm3",
        "Cost increase per additional hm3 of minimum turbined flow in the block; never \
         negative, 0 where the minimum does not bind; for a plant with units on several \
         buses, null where the plant's total has no such limit of its own at the stage; \
         null while the plant is not operating at the stage or when the hydro_turbined \
         family is not exported, on block rows",
    ),
    (
        "hydros",
        "max_turbined_benefit_per_hm3",
        "Cost decrease per additional hm3 of maximum turbined flow in the block; never \
         negative, 0 where the maximum does not bind; with constant productivity the \
         generation maximum is part of this limit; for a plant with units on several buses, \
         null where the plant's total has no such limit of its own at the stage; null while \
         the plant is not operating at the stage or when the hydro_turbined family is not \
         exported, on block rows",
    ),
    (
        "hydros",
        "min_generation_marginal_cost_per_mwh",
        "Cost increase per additional MWh of minimum generation; never negative, 0 where \
         the minimum does not bind; for a plant with units on several buses, null where the \
         plant's total has no such limit of its own at the stage; null while the plant is \
         not operating at the stage or when the hydro_generation family is not exported, on block rows",
    ),
    (
        "hydros",
        "max_generation_benefit_per_mwh",
        "Cost decrease per additional MWh of maximum generation; never negative, 0 where \
         the maximum does not bind; null for a plant with constant productivity on one bus, \
         whose price is in max_turbined_benefit_per_hm3; for a plant with units on several \
         buses, null where the plant's total has no such limit of its own at the stage; \
         null while the plant is not operating at the stage or when the hydro_generation \
         family is not exported, on block rows",
    ),
    (
        "hydros",
        "min_storage_marginal_cost_per_hm3",
        "Cost increase per additional hm3 of minimum storage, at the end of the block on a \
         chronological stage and at the end of the stage on the stage row; after a filling, \
         the minimum holds at the end of the stage and its price is on the stage row alone; \
         never negative, 0 where the minimum does not bind; null while the plant is not \
         operating at the stage or when the hydro_storage family is not exported, on the \
         stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "max_storage_benefit_per_hm3",
        "Cost decrease per additional hm3 of maximum storage, at the end of the block on a \
         chronological stage and at the end of the stage on the stage row; never \
         negative, 0 where the maximum does not bind; null before the plant starts filling, \
         outside its operating window or when the hydro_storage family is not exported, on \
         the stage row, and on block rows in chronological stages",
    ),
    (
        "hydros",
        "filling_target_marginal_cost_per_hm3",
        "Cost increase per additional hm3 of the stage's filling target; never negative, 0 \
         where the target does not bind; null while the plant is not filling or when the \
         filling_target family is not exported, on the stage row",
    ),
    (
        "hydros",
        "evaporation_marginal_cost_per_hm3",
        "Cost increase per additional hm3 evaporated, in the block on a chronological stage \
         and in the stage on a parallel stage; negative where evaporating more lowers the \
         cost; null without evaporation or when the hydro_evaporation family is not \
         exported, on the stage row in parallel stages, on block rows in chronological stages",
    ),
    (
        "hydros",
        "turbinable_spillage_m3s",
        "Part of the spilled flow the plant could have turbined: the spillage, capped by the room the block's turbine and generation limits leave above the turbined flow, on block rows",
    ),
    (
        "hydros",
        "non_turbinable_spillage_m3s",
        "Part of the spilled flow above that room, spillage_m3s minus turbinable_spillage_m3s, on block rows",
    ),
    (
        "hydros",
        "spillage_energy_mw",
        "Spilled flow converted at the stage's equivalent_productivity_mw_per_m3s, on block rows",
    ),
    (
        "hydros",
        "turbinable_spillage_energy_mw",
        "turbinable_spillage_m3s converted at the stage's equivalent_productivity_mw_per_m3s, on block rows",
    ),
    (
        "hydros",
        "non_turbinable_spillage_energy_mw",
        "non_turbinable_spillage_m3s converted at the stage's equivalent_productivity_mw_per_m3s, on block rows",
    ),
    (
        "hydro_bus_generation",
        "stage_id",
        "Declared study stage id",
    ),
    (
        "hydro_bus_generation",
        "block_id",
        "Block index within stage (nullable)",
    ),
    ("hydro_bus_generation", "hydro_id", "Hydro plant identifier"),
    ("hydro_bus_generation", "bus_id", "Bus identifier"),
    ("hydro_bus_generation", "turbined_m3s", "Turbined flow"),
    ("hydro_bus_generation", "generation_mw", "Hydro generation"),
    (
        "hydro_bus_generation",
        "generation_mwh",
        "Hydro energy generated",
    ),
    (
        "hydro_bus_generation",
        "min_turbined_marginal_cost_per_hm3",
        "Cost increase per additional hm3 of the bus's minimum turbined flow in the block; \
         never negative, 0 where the minimum does not bind; in a plant with several cells it \
         is also 0 where the cell minimum is violated while the whole plant is below its own \
         minimum, and the violation cost is then in the plant's row of hydros; null while the \
         plant is not operating at the stage or when the hydro_turbined family is not exported",
    ),
    (
        "hydro_bus_generation",
        "max_turbined_benefit_per_hm3",
        "Cost decrease per additional hm3 of the bus's maximum turbined flow in the block; \
         never negative, 0 where the maximum does not bind; with constant productivity the \
         generation maximum is part of this limit; null while the plant is not operating at \
         the stage or when the hydro_turbined family is not exported",
    ),
    (
        "hydro_bus_generation",
        "min_generation_marginal_cost_per_mwh",
        "Cost increase per additional MWh of the bus's minimum generation; never negative, \
         0 where the minimum does not bind; in a plant with several cells it is also 0 where \
         the cell minimum is violated while the whole plant is below its own minimum, and the \
         violation cost is then in the plant's row of hydros; null while the plant is not \
         operating at the stage or when the hydro_generation family is not exported",
    ),
    (
        "hydro_bus_generation",
        "max_generation_benefit_per_mwh",
        "Cost decrease per additional MWh of the bus's maximum generation; never negative, \
         0 where the maximum does not bind; null for a plant with constant productivity, \
         whose price is in max_turbined_benefit_per_hm3, while the plant is not operating \
         at the stage or when the hydro_generation family is not exported",
    ),
    ("thermals", "stage_id", "Declared study stage id"),
    (
        "thermals",
        "block_id",
        "Block index within the stage, null on the stage row",
    ),
    ("thermals", "thermal_id", "Thermal plant identifier"),
    (
        "thermals",
        "generation_mw",
        "Thermal generation, on block rows",
    ),
    (
        "thermals",
        "generation_mwh",
        "Thermal energy generated, on block rows",
    ),
    (
        "thermals",
        "generation_cost",
        "Thermal generation cost, on block rows",
    ),
    (
        "thermals",
        "is_anticipated",
        "Whether plant uses anticipated dispatch",
    ),
    (
        "thermals",
        "anticipated_committed_mw",
        "Anticipated committed capacity (nullable), on the stage row",
    ),
    (
        "thermals",
        "anticipated_decision_mw",
        "Anticipated dispatch decision (nullable), on the stage row",
    ),
    ("thermals", "operative_state_code", "Operative state code"),
    (
        "thermals",
        "min_generation_marginal_cost_per_mwh",
        "Cost increase per additional MWh of minimum generation; never negative, 0 where the \
         minimum does not bind; null outside the commissioning window of the plant or when the \
         thermal_generation family is not exported, on block rows",
    ),
    (
        "thermals",
        "max_generation_benefit_per_mwh",
        "Cost decrease per additional MWh of maximum generation; never negative, 0 where the \
         maximum does not bind; null outside the commissioning window of the plant or when the \
         thermal_generation family is not exported, on block rows",
    ),
    (
        "thermals",
        "anticipated_decision_benefit_per_mwh",
        "Cost decrease per additional MWh delivered by the commitment decided at this stage for a \
         study stage, negative where more delivery raises the cost; a stage value that does not \
         add up over blocks; null without such a decision, on the stage row",
    ),
    (
        "thermals",
        "anticipated_committed_benefit_per_mwh",
        "Cost decrease per additional MWh of the commitment delivered at this stage, negative where \
         more delivery raises the cost; includes the part of the generation limit prices that all \
         blocks share, so it is not to be added to them; null without such a commitment, on the \
         stage row",
    ),
    ("exchanges", "stage_id", "Declared study stage id"),
    (
        "exchanges",
        "block_id",
        "Block index within stage (nullable)",
    ),
    ("exchanges", "line_id", "Transmission line identifier"),
    ("exchanges", "direct_flow_mw", "Flow in direct direction"),
    ("exchanges", "reverse_flow_mw", "Flow in reverse direction"),
    (
        "exchanges",
        "net_flow_mw",
        "Net flow (direct minus reverse)",
    ),
    ("exchanges", "net_flow_mwh", "Net energy exchanged"),
    ("exchanges", "losses_mw", "Transmission losses"),
    ("exchanges", "losses_mwh", "Transmission energy losses"),
    ("exchanges", "exchange_cost", "Exchange regularization cost"),
    ("exchanges", "operative_state_code", "Operative state code"),
    (
        "exchanges",
        "direct_capacity_mw",
        "Line capacity in direct direction",
    ),
    (
        "exchanges",
        "reverse_capacity_mw",
        "Line capacity in reverse direction",
    ),
    (
        "exchanges",
        "loading_percent",
        "Line loading: larger of flow over capacity in each direction",
    ),
    (
        "exchanges",
        "direct_exchange_benefit_per_mwh",
        "Cost decrease per additional MWh of direct line capacity; never negative, 0 where the \
         capacity does not bind; null outside the commissioning window of the line",
    ),
    (
        "exchanges",
        "reverse_exchange_benefit_per_mwh",
        "Cost decrease per additional MWh of reverse line capacity; never negative, 0 where the \
         capacity does not bind; null outside the commissioning window of the line",
    ),
    ("buses", "stage_id", "Declared study stage id"),
    ("buses", "block_id", "Block index within stage (nullable)"),
    ("buses", "bus_id", "Bus identifier"),
    ("buses", "load_mw", "Load demand"),
    ("buses", "load_mwh", "Load energy demand"),
    ("buses", "deficit_mw", "Unmet demand (deficit)"),
    ("buses", "deficit_mwh", "Unmet energy demand"),
    ("buses", "excess_mw", "Excess generation absorbed"),
    ("buses", "excess_mwh", "Excess energy absorbed"),
    (
        "buses",
        "spot_price",
        "Bus spot price: the energy-balance dual, excluding load-dependent generic-constraint terms",
    ),
    ("pumping_stations", "stage_id", "Declared study stage id"),
    (
        "pumping_stations",
        "block_id",
        "Block index within stage (nullable)",
    ),
    (
        "pumping_stations",
        "pumping_station_id",
        "Pumping station identifier",
    ),
    ("pumping_stations", "pumped_flow_m3s", "Pumped water flow"),
    (
        "pumping_stations",
        "pumped_volume_hm3",
        "Pumped water volume",
    ),
    (
        "pumping_stations",
        "power_consumption_mw",
        "Electrical power consumed",
    ),
    (
        "pumping_stations",
        "energy_consumption_mwh",
        "Electrical energy consumed",
    ),
    ("pumping_stations", "pumping_cost", "Pumping operation cost"),
    (
        "pumping_stations",
        "operative_state_code",
        "Operative state code",
    ),
    ("contracts", "stage_id", "Declared study stage id"),
    (
        "contracts",
        "block_id",
        "Block index within stage (nullable)",
    ),
    ("contracts", "contract_id", "Contract identifier"),
    ("contracts", "power_mw", "Contracted power"),
    ("contracts", "energy_mwh", "Contracted energy"),
    ("contracts", "price_per_mwh", "Effective contract price"),
    ("contracts", "total_cost", "Total contract cost"),
    ("contracts", "operative_state_code", "Operative state code"),
    ("non_controllables", "stage_id", "Declared study stage id"),
    (
        "non_controllables",
        "block_id",
        "Block index within stage (nullable)",
    ),
    (
        "non_controllables",
        "non_controllable_id",
        "Non-controllable source identifier",
    ),
    (
        "non_controllables",
        "generation_mw",
        "Non-controllable generation dispatched",
    ),
    (
        "non_controllables",
        "generation_mwh",
        "Non-controllable energy generated",
    ),
    (
        "non_controllables",
        "available_mw",
        "Available generation capacity",
    ),
    (
        "non_controllables",
        "curtailment_mw",
        "Curtailed generation",
    ),
    ("non_controllables", "curtailment_mwh", "Curtailed energy"),
    ("non_controllables", "curtailment_cost", "Curtailment cost"),
    (
        "non_controllables",
        "operative_state_code",
        "Operative state code",
    ),
    ("inflow_lags", "stage_id", "Declared study stage id"),
    ("inflow_lags", "hydro_id", "Hydro plant identifier"),
    (
        "inflow_lags",
        "lag_index",
        "AR lag index (0-based; 0 = most recent past period)",
    ),
    (
        "inflow_lags",
        "inflow_m3s",
        "Inflow at this lag: the seed derived from history (0 without one) at the first stage, built afterwards from the raw simulated PAR values of earlier stages (aggregated over the lag's period when the period spans several stages)",
    ),
    ("in_transit", "stage_id", "Declared study stage id"),
    (
        "in_transit",
        "hydro_id",
        "Downstream hydro plant identifier",
    ),
    ("in_transit", "lag", "Maturity bucket index (1-based)"),
    (
        "in_transit",
        "in_transit_volume_hm3",
        "Outgoing in-transit water volume at this maturity",
    ),
    (
        "in_transit",
        "delayed_arrival_hm3",
        "Water delivered this stage (non-zero only at lag 1)",
    ),
    (
        "in_transit",
        "arrival_start_date",
        "Start date of the stage where in_transit_volume_hm3 arrives; may fall after the study end; null past the post-study water calendar",
    ),
    (
        "in_transit",
        "arrival_end_date",
        "End date of that stage (exclusive; null past the post-study water calendar)",
    ),
    (
        "in_transit",
        "in_transit_water_value_per_hm3",
        "Value of one more hm3 in this bucket, signed like hydros.water_value_per_hm3; null \
         where the lag has no LP row at the stage",
    ),
    (
        "transit_seed",
        "hydro_id",
        "Upstream entity identifier whose release the window covers",
    ),
    (
        "transit_seed",
        "start_date",
        "Start of the release window (inclusive)",
    ),
    (
        "transit_seed",
        "end_date",
        "End of the release window (exclusive)",
    ),
    (
        "transit_seed",
        "value_m3s",
        "Mean release rate over the window",
    ),
    ("generic_violations", "stage_id", "Declared study stage id"),
    (
        "generic_violations",
        "block_id",
        "Block index within stage (nullable)",
    ),
    (
        "generic_violations",
        "constraint_id",
        "Generic constraint identifier",
    ),
    (
        "generic_violations",
        "slack_value",
        "Constraint slack value; its unit is that of the constraint identified by constraint_id",
    ),
    (
        "generic_violations",
        "slack_cost",
        "Constraint slack penalty cost",
    ),
    (
        "generic_violations",
        "bound_lower_marginal_cost",
        "Cost increase per additional unit of the lower bound; never negative; null on a row \
         without a lower bound and on an inactive row; divided by the row's hours only when \
         slack_penalty_basis in generic_constraints/rows.parquet is per_hour; in the unit of \
         the constraint identified by constraint_id",
    ),
    (
        "generic_violations",
        "bound_upper_benefit",
        "Cost decrease per additional unit of the upper bound; never negative; null on a row \
         without an upper bound and on an inactive row; divided by the row's hours only when \
         slack_penalty_basis in generic_constraints/rows.parquet is per_hour; in the unit of \
         the constraint identified by constraint_id",
    ),
    ("generic_activation", "stage_id", "Declared study stage id"),
    (
        "generic_activation",
        "block_id",
        "Block index within stage; NULL on a row that holds for every block of the stage",
    ),
    (
        "generic_activation",
        "constraint_id",
        "Generic constraint identifier",
    ),
    (
        "generic_activation",
        "active",
        "Whether the constraint is active in this stage and block; false where its \
         active_when condition does not hold, and then both bounds are NULL",
    ),
    (
        "generic_activation",
        "bound_lower",
        "Lower bound of the constraint row, NULL on an inactive row or where the row has \
         no lower side; its unit is that of the constraint identified by constraint_id",
    ),
    (
        "generic_activation",
        "bound_upper",
        "Upper bound of the constraint row, NULL on an inactive row or where the row has \
         no upper side; its unit is that of the constraint identified by constraint_id",
    ),
    ("fpha_active_planes", "stage_id", "Declared study stage id"),
    ("fpha_active_planes", "block_id", "Block index within stage"),
    ("fpha_active_planes", "hydro_id", "Hydro plant identifier"),
    (
        "fpha_active_planes",
        "bus_id",
        "Bus identifier of the hydro cell",
    ),
    (
        "fpha_active_planes",
        "plane_id",
        "Plane identifier, as in hydro_models/fpha_hyperplanes",
    ),
    (
        "fpha_active_planes",
        "plane_benefit_per_mwh",
        "Cost decrease per additional MWh the plane allows; a plane whose price is zero has no row",
    ),
    ("cut_weights", "stage_id", "Declared study stage id"),
    (
        "cut_weights",
        "slot_index",
        "The slot_index of the cut's record in the policy files",
    ),
    (
        "cut_weights",
        "weight",
        "Dual of the cut's LP row, without the cost scale factor; 0 on a cut that does not bind. \
         The weights of a node sum to the discount factor from its stage to the next where \
         its future cost is above 0, and to no more than that factor where it is 0",
    ),
    (
        "scenario_summary",
        "probability",
        "Per-scenario leaf-path probability under a declared census; NULL under sampled selection",
    ),
    (
        "scenario_summary",
        "discounted_immediate_cost",
        "Per-scenario discounted immediate cost; excludes the future-cost term that \
         costs.parquet total_cost includes",
    ),
    ("convergence", "iteration", "Iteration number (1-based)"),
    (
        "convergence",
        "lower_bound",
        "Lower bound on the optimal value",
    ),
    (
        "convergence",
        "upper_bound",
        "Upper bound estimate (sample mean under a sampled forward, exact \
         probability-weighted bound under an enumerated forward)",
    ),
    (
        "convergence",
        "upper_bound_std",
        "Std deviation of upper bound (NULL under an exact bound)",
    ),
    (
        "convergence",
        "upper_bound_kind",
        "Upper bound regime: statistical (sampled forward) or exact (enumerated forward)",
    ),
    (
        "convergence",
        "gap_percent",
        "Relative optimality gap in percent, 100 * (UB - LB) / max(1, |LB|); \
         negative when LB > UB, null when LB <= 0",
    ),
    ("convergence", "cuts_added", "Cuts added in this iteration"),
    (
        "convergence",
        "cuts_removed",
        "Rows deactivated in this iteration by the selection method or by max_active_per_stage",
    ),
    (
        "convergence",
        "cuts_active",
        "Active rows after selection and the cap, reactivations included",
    ),
    (
        "convergence",
        "time_forward_ms",
        "Forward-pass wall-clock time",
    ),
    (
        "convergence",
        "time_backward_ms",
        "Backward-pass wall-clock time",
    ),
    (
        "convergence",
        "time_total_ms",
        "Total iteration wall-clock time",
    ),
    (
        "convergence",
        "forward_passes",
        "Number of forward-pass scenarios",
    ),
    ("convergence", "lp_solves", "Total LP solves in iteration"),
    (
        "convergence",
        "mean_rows_in_lp",
        "Mean resident rows loaded per lazy-selection LP solve this iteration \
         (0 when no lazy selection ran)",
    ),
    (
        "convergence",
        "lazy_round_cap_hits",
        "Lazy-selection LP solves of the iteration, on all ranks, that reached \
         the round cap with a candidate row still violated (0 when no lazy \
         selection ran)",
    ),
    (
        "iteration_timing",
        "iteration",
        "Iteration number (1-based)",
    ),
    (
        "iteration_timing",
        "rank",
        "MPI rank that produced this row. Always set; \
         single-rank runs use 0.",
    ),
    (
        "iteration_timing",
        "worker_id",
        "Worker thread index within the rank's pool. NULL on \
         rank-aggregated rows that carry rank-only timings (cut_selection, \
         mpi_allreduce, cut_sync, lower_bound, state_exchange, cut_batch_build, \
         load_imbalance / scheduling_overhead, overhead). Set on per-worker \
         rows that carry parallel-region timings (forward_wall, backward_wall, \
         fwd_setup, bwd_setup, lazy_scoring).",
    ),
    (
        "iteration_timing",
        "forward_wall_ms",
        "Forward pass wall-clock time",
    ),
    (
        "iteration_timing",
        "backward_wall_ms",
        "Backward pass wall-clock time",
    ),
    ("iteration_timing", "cut_selection_ms", "Row-selection time"),
    ("iteration_timing", "mpi_allreduce_ms", "MPI allreduce time"),
    (
        "iteration_timing",
        "cut_sync_ms",
        "Per-stage row-sync allgatherv time",
    ),
    (
        "iteration_timing",
        "lower_bound_ms",
        "Lower bound evaluation time",
    ),
    (
        "iteration_timing",
        "state_exchange_ms",
        "State exchange allgatherv time",
    ),
    (
        "iteration_timing",
        "cut_batch_build_ms",
        "Row-batch assembly time",
    ),
    (
        "iteration_timing",
        "bwd_setup_ms",
        "Thread-pool setup time before backward pass",
    ),
    (
        "iteration_timing",
        "bwd_load_imbalance_ms",
        "Estimated load imbalance across backward pass worker threads on all MPI ranks",
    ),
    (
        "iteration_timing",
        "bwd_scheduling_overhead_ms",
        "Scheduling and synchronisation overhead in the backward pass",
    ),
    (
        "iteration_timing",
        "fwd_setup_ms",
        "Thread-pool setup time before forward pass",
    ),
    (
        "iteration_timing",
        "fwd_load_imbalance_ms",
        "Estimated load imbalance across forward pass worker threads",
    ),
    (
        "iteration_timing",
        "fwd_scheduling_overhead_ms",
        "Scheduling and synchronisation overhead in the forward pass",
    ),
    (
        "iteration_timing",
        "overhead_ms",
        "Residual iteration time not attributed to any phase",
    ),
    (
        "iteration_timing",
        "lazy_scoring_ms",
        "Per-worker time spent in lazy candidate scoring inside the \
         lazy-selection solve; 0 when that solve path is not used. A \
         sub-component of the forward/backward phases.",
    ),
    ("row_selection", "iteration", "Iteration number (1-based)"),
    ("row_selection", "pool_id", "Row-pool id (0-based)"),
    (
        "row_selection",
        "stage_id",
        "Declared study stage id of the pool's nodes",
    ),
    (
        "row_selection",
        "node_id",
        "Declared id of the pool's sole owning node; null when several nodes \
         share the pool",
    ),
    (
        "row_selection",
        "cuts_in_pool",
        "Rows the pool holds, loaded and generated",
    ),
    (
        "row_selection",
        "cuts_active_before",
        "Active rows when row management starts",
    ),
    (
        "row_selection",
        "cuts_deactivated",
        "Rows the selection pass deactivated; null when no pass ran on the pool",
    ),
    (
        "row_selection",
        "cuts_reactivated",
        "Rows the selection pass reactivated; null when no pass ran on the pool",
    ),
    (
        "row_selection",
        "cuts_active_after",
        "Active rows after the selection pass (equal to cuts_active_before \
         when none ran)",
    ),
    (
        "row_selection",
        "selection_time_ms",
        "Wall-clock time of the selection pass on the pool; null when no pass \
         ran on the pool",
    ),
    (
        "row_selection",
        "budget_evicted",
        "Rows max_active_per_stage evicted; null when the cap was not applied \
         to the pool",
    ),
    (
        "row_selection",
        "active_after_budget",
        "Active rows after the cap; null when the cap was not applied to the pool",
    ),
    (
        "row_selection",
        "cuts_in_lp",
        "Rows of the pool in the LP the next iteration's solves load; null \
         under the dynamic method",
    ),
    (
        "solver_iterations",
        "iteration",
        "Training iteration number (1-based); NULL on a simulation row",
    ),
    (
        "solver_iterations",
        "scenario_id",
        "Simulation trajectory id (0-based); NULL on a training row",
    ),
    (
        "solver_iterations",
        "phase",
        "Solver phase (forward, backward, lower_bound, simulation)",
    ),
    (
        "solver_iterations",
        "stage_id",
        "Declared study stage id (NULL for the lower_bound and simulation phases)",
    ),
    ("solver_iterations", "lp_solves", "Number of LP solves"),
    (
        "solver_iterations",
        "lp_successes",
        "Solves that returned optimal",
    ),
    (
        "solver_iterations",
        "lp_retries",
        "Solves requiring retry escalation",
    ),
    (
        "solver_iterations",
        "lp_failures",
        "Solves that exhausted all retry levels",
    ),
    (
        "solver_iterations",
        "lp_row_violations",
        "LP solves whose returned primal solution misses a row bound by more than the primal feasibility tolerance plus 1e-11 times the row's magnitude Σ|a_ij·x_j| (taken as at least 1)",
    ),
    (
        "solver_iterations",
        "retry_attempts",
        "Total retry attempts across all solves",
    ),
    (
        "solver_iterations",
        "basis_offered",
        "Number of warm-start solve calls (basis-offered)",
    ),
    (
        "solver_iterations",
        "basis_consistency_failures",
        "Number of warm-start solve calls rejected because isBasisConsistent returned false",
    ),
    (
        "solver_iterations",
        "simplex_iterations",
        "Total simplex iterations",
    ),
    (
        "solver_iterations",
        "solve_time_ms",
        "Cumulative solve wall-clock time",
    ),
    (
        "solver_iterations",
        "load_model_time_ms",
        "Cumulative load_model call time",
    ),
    (
        "solver_iterations",
        "set_bounds_time_ms",
        "Cumulative set_bounds call time",
    ),
    (
        "solver_iterations",
        "basis_set_time_ms",
        "Cumulative set_basis call time",
    ),
    (
        "solver_iterations",
        "opening_index",
        "Opening (noise realization) index within the stage, for backward-pass \
         rows. NULL for forward, lower_bound, and simulation rows — these phases \
         do not have an opening dimension. Backward rows range 0..n_openings.",
    ),
    (
        "solver_iterations",
        "rank",
        "MPI rank that produced this row. NULL for rank-aggregated rows.",
    ),
    (
        "solver_iterations",
        "worker_id",
        "Worker thread index within the rank's pool that produced this row. \
         NULL for rank-aggregated rows.",
    ),
    (
        "retry_histogram",
        "iteration",
        "Iteration number (1-based) or scenario ID (0-based)",
    ),
    (
        "retry_histogram",
        "phase",
        "Solver phase (forward, backward, lower_bound, simulation)",
    ),
    (
        "retry_histogram",
        "stage_id",
        "Declared study stage id (NULL for the forward, lower_bound, and simulation phases)",
    ),
    (
        "retry_histogram",
        "retry_level",
        "Retry level in the solver backend's own numbering (0-based)",
    ),
    (
        "retry_histogram",
        "count",
        "Number of solves recovered at this level",
    ),
    (
        "fixed_delivery",
        "thermal_id",
        "Anticipated thermal plant identifier",
    ),
    (
        "fixed_delivery",
        "start_date",
        "First delivery date of the fixed commitment window",
    ),
    (
        "fixed_delivery",
        "end_date",
        "Last delivery date of the fixed commitment window",
    ),
    (
        "fixed_delivery",
        "value_mw",
        "Committed delivery of the fixed window",
    ),
    (
        "anticipated_lanes",
        "stage_id",
        "Declared study stage id of the lane's in-study decider",
    ),
    (
        "anticipated_lanes",
        "thermal_id",
        "Thermal plant identifier owning the lane",
    ),
    (
        "anticipated_lanes",
        "deposited_decision_mw",
        "Commitment decision deposited into the lane",
    ),
    (
        "anticipated_lanes",
        "carried_committed_mw",
        "Committed value carried by the lane",
    ),
    (
        "anticipated_lanes",
        "delivery_start_date",
        "Start date of the delivery stage",
    ),
    (
        "anticipated_lanes",
        "delivery_end_date",
        "End date of the delivery stage (exclusive)",
    ),
    (
        "anticipated_lanes",
        "anticipated_decision_benefit_per_mwh",
        "Cost decrease per additional MWh delivered by the commitment decided for this post-study \
         stage, negative where more delivery raises the cost; null without a decision row",
    ),
    (
        "anticipated_in_transit",
        "stage_id",
        "Declared study stage id",
    ),
    (
        "anticipated_in_transit",
        "thermal_id",
        "Anticipated thermal plant identifier",
    ),
    (
        "anticipated_in_transit",
        "delivery_start_date",
        "Start date of the delivery stage, which can be after the study's last stage",
    ),
    (
        "anticipated_in_transit",
        "delivery_end_date",
        "End date of the delivery stage (exclusive)",
    ),
    (
        "anticipated_in_transit",
        "committed_mw",
        "Power committed in an earlier stage for delivery in a later one; 0 for a delivery outside \
         the plant's operating window",
    ),
    (
        "anticipated_in_transit",
        "committed_benefit_per_mwh",
        "Cost decrease per additional MWh committed for the delivery stage, negative where more \
         delivery raises the cost",
    ),
    ("generic_constraint_rows", "stage_id", "Study stage id"),
    (
        "generic_constraint_rows",
        "block_id",
        "Block id; NULL on a collapsed stage-level row",
    ),
    (
        "generic_constraint_rows",
        "constraint_id",
        "Generic constraint id",
    ),
    (
        "generic_constraint_rows",
        "constraint_name",
        "Generic constraint name",
    ),
    (
        "generic_constraint_rows",
        "bound_lower",
        "Lower interval endpoint, NULL when the row has no lower side or it is evaluated per \
         solve (see lower_per_solve); its unit is that of the constraint identified by \
         constraint_id",
    ),
    (
        "generic_constraint_rows",
        "bound_upper",
        "Upper interval endpoint, NULL when the row has no upper side or it is evaluated per \
         solve (see upper_per_solve); its unit is that of the constraint identified by \
         constraint_id",
    ),
    (
        "generic_constraint_rows",
        "derived_shape",
        "Shape label derived from which sides the row carries, fixed or evaluated per solve",
    ),
    (
        "generic_constraint_rows",
        "slack_enabled",
        "Whether the constraint carries a slack term",
    ),
    (
        "generic_constraint_rows",
        "slack_penalty",
        "Penalty per unit of slack, NULL when slack is disabled; its unit is $ per unit \
         of the constraint identified by constraint_id, per hour when slack_penalty_basis \
         is per_hour",
    ),
    (
        "generic_constraint_rows",
        "slack_penalty_basis",
        "How slack_penalty is charged: per_hour (times the hours the row spans) or \
         per_unit; NULL when slack is disabled",
    ),
    (
        "generic_constraint_rows",
        "lower_per_solve",
        "Whether the lower bound is evaluated per solve, so bound_lower holds no static value; \
         false where the row has no lower bound",
    ),
    (
        "generic_constraint_rows",
        "upper_per_solve",
        "Whether the upper bound is evaluated per solve, so bound_upper holds no static value; \
         false where the row has no upper bound",
    ),
    (
        "generic_constraint_rows",
        "has_active_when",
        "Whether the constraint has an active_when condition, so it is inactive in a stage and \
         block where the condition does not hold",
    ),
    ("generic_constraint_terms", "stage_id", "Study stage id"),
    (
        "generic_constraint_terms",
        "block_id",
        "Block id of the term's row; NULL on a collapsed stage-level row",
    ),
    (
        "generic_constraint_terms",
        "constraint_id",
        "Generic constraint id",
    ),
    (
        "generic_constraint_terms",
        "term_index",
        "Position of the term in the constraint's merged left-hand side, ordered by \
         variable independently of authoring order. Repeated references to one variable \
         merge into one term; two variable names that address the same LP column, such as \
         hydro_storage and hydro_storage_final, stay separate terms",
    ),
    (
        "generic_constraint_terms",
        "variable_kind",
        "Kind of the term's variable, such as thermal_generation",
    ),
    (
        "generic_constraint_terms",
        "variable",
        "Rendered label of the term's variable",
    ),
    (
        "generic_constraint_terms",
        "variable_entity_id",
        "Id of the entity the term's variable belongs to, of the kind variable_kind names",
    ),
    (
        "generic_constraint_terms",
        "variable_block_id",
        "Block id the term's variable selects; NULL when it selects none, whose meaning \
         variable_kind sets",
    ),
    (
        "generic_constraint_terms",
        "variable_bus_id",
        "Bus id the term's variable selects on a plant split across buses; NULL when it \
         selects none or its kind takes no bus",
    ),
    (
        "generic_constraint_terms",
        "coefficient",
        "Resolved term coefficient. A coefficient that reads a parameter keeps its row when \
         it resolves to 0.0; a constant coefficient that folds to exactly zero drops its term \
         at load. It is the coefficient before any factor the LP applies to the variable's \
         columns; its unit converts the unit of the variable named by variable_kind into the \
         unit of the constraint identified by constraint_id",
    ),
    (
        "generic_constraint_data_reads",
        "stage_id",
        "Study stage id",
    ),
    (
        "generic_constraint_data_reads",
        "block_id",
        "Block id of the reading row; NULL on a collapsed stage-level row",
    ),
    (
        "generic_constraint_data_reads",
        "constraint_id",
        "Generic constraint id",
    ),
    (
        "generic_constraint_data_reads",
        "data_kind",
        "Kind of the value read: hydro_availability, the effective capacity of a hydro plant",
    ),
    (
        "generic_constraint_data_reads",
        "data_entity_id",
        "Id of the entity read: the hydro plant of a hydro_availability read",
    ),
    (
        "generic_constraint_data_reads",
        "data_block_id",
        "Block id the read selects; NULL when it selects none",
    ),
    (
        "generic_constraint_data_reads",
        "value",
        "Value read at the row's stage and block, fixed at setup; MW for \
         hydro_availability",
    ),
    (
        "bounds",
        "entity_type_code",
        "Entity type code (see codes.json)",
    ),
    (
        "bounds",
        "entity_id",
        "Entity identifier within its entity type",
    ),
    (
        "bounds",
        "hydro_id",
        "Owning plant id for a hydro-unit-group row (entity_type_code 8). \
         NULL for the five plant-level entity families.",
    ),
    ("bounds", "stage_id", "Stage id"),
    (
        "bounds",
        "block_id",
        "Block id; NULL for a stage-level bound",
    ),
    (
        "bounds",
        "bound_type_code",
        "Bound type code (see codes.json)",
    ),
    (
        "bounds",
        "bound_value",
        "Resolved bound value; its unit is that of the bound type identified by bound_type_code",
    ),
    ("fpha_hyperplanes", "hydro_id", "Hydro plant identifier"),
    (
        "fpha_hyperplanes",
        "stage_id",
        "Stage id; NULL when the plane is valid for all stages",
    ),
    (
        "fpha_hyperplanes",
        "plane_id",
        "Plane index within the hydro (and stage)",
    ),
    ("fpha_hyperplanes", "gamma_0", "Intercept coefficient"),
    ("fpha_hyperplanes", "gamma_v", "Stored-volume coefficient"),
    ("fpha_hyperplanes", "gamma_q", "Turbined-flow coefficient"),
    (
        "fpha_hyperplanes",
        "gamma_s",
        "Tailrace lateral-flow coefficient (spill when no tailrace_flow is declared)",
    ),
    (
        "fpha_hyperplanes",
        "kappa",
        "Correction factor; 1.0 when absent",
    ),
    (
        "fpha_hyperplanes",
        "valid_v_min_hm3",
        "Minimum of the stored-volume range the plane is valid for",
    ),
    (
        "fpha_hyperplanes",
        "valid_v_max_hm3",
        "Maximum of the stored-volume range the plane is valid for",
    ),
    (
        "fpha_hyperplanes",
        "valid_q_max_m3s",
        "Maximum turbined flow the plane is valid for",
    ),
    ("evaporation_models", "hydro_id", "Hydro plant identifier"),
    (
        "evaporation_models",
        "stage_id",
        "Stage id; NULL when the model is valid for all stages",
    ),
    (
        "evaporation_models",
        "intercept_m3s",
        "Constant evaporation-outflow term of the linearized evaporation model",
    ),
    (
        "evaporation_models",
        "volume_slope_m3s_per_hm3",
        "Stored-volume slope of the linearized evaporation model",
    ),
    (
        "evaporation_models",
        "reference_volume_hm3",
        "Stored volume the linearized evaporation model is fitted around",
    ),
    (
        "evaporation_models",
        "source",
        "Provenance of the reference volume, such as user_supplied or default_midpoint",
    ),
    (
        "fpha_deviation_points",
        "hydro_id",
        "Hydro plant identifier",
    ),
    (
        "fpha_deviation_points",
        "stage_id",
        "Stage id; NULL when the fit is valid for all stages",
    ),
    (
        "fpha_deviation_points",
        "v",
        "Stored volume of the fit grid point",
    ),
    (
        "fpha_deviation_points",
        "q",
        "Turbined flow of the fit grid point",
    ),
    (
        "fpha_deviation_points",
        "fph_exact",
        "Exact production at the grid point",
    ),
    (
        "fpha_deviation_points",
        "fpha_fitted",
        "Production of the fitted hyperplanes at the grid point",
    ),
    (
        "fpha_deviation_points",
        "deviation",
        "Fitted minus exact production",
    ),
    (
        "fpha_deviation_points",
        "relative",
        "Absolute deviation relative to the grid's peak exact production (dimensionless)",
    ),
    ("noise_openings", "stage_id", "Declared study stage id"),
    (
        "noise_openings",
        "opening_index",
        "Opening index within the stage (0-based)",
    ),
    (
        "noise_openings",
        "entity_index",
        "Entity index within the noise vector (0-based)",
    ),
    (
        "noise_openings",
        "value",
        "Noise realisation for the stage, opening and entity",
    ),
    (
        "inflow_seasonal_stats",
        "hydro_id",
        "Hydro plant identifier",
    ),
    ("inflow_seasonal_stats", "stage_id", "Stage id"),
    ("inflow_seasonal_stats", "mean_m3s", "Seasonal mean inflow"),
    (
        "inflow_seasonal_stats",
        "std_m3s",
        "Seasonal standard deviation of inflow",
    ),
    (
        "inflow_ar_coefficients",
        "hydro_id",
        "Hydro plant identifier",
    ),
    ("inflow_ar_coefficients", "stage_id", "Stage id"),
    ("inflow_ar_coefficients", "lag", "AR lag (1-based)"),
    (
        "inflow_ar_coefficients",
        "coefficient",
        "Standardized AR coefficient (dimensionless)",
    ),
    (
        "inflow_annual_component",
        "hydro_id",
        "Hydro plant identifier",
    ),
    ("inflow_annual_component", "stage_id", "Stage id"),
    (
        "inflow_annual_component",
        "annual_coefficient",
        "Annual component coefficient (dimensionless)",
    ),
    (
        "inflow_annual_component",
        "annual_mean_m3s",
        "Mean of the rolling 12-month average inflow",
    ),
    (
        "inflow_annual_component",
        "annual_std_m3s",
        "Standard deviation of the rolling 12-month average inflow",
    ),
    ("load_seasonal_stats", "bus_id", "Bus identifier"),
    ("load_seasonal_stats", "stage_id", "Stage id"),
    (
        "load_seasonal_stats",
        "mean_mw",
        "Seasonal mean load demand",
    ),
    (
        "load_seasonal_stats",
        "std_mw",
        "Seasonal standard deviation of load demand",
    ),
    (
        "forward_pass_paths",
        "inflow_draw_id",
        "Index of the inflow scenario drawn at this stage; NULL when the class is not sampled",
    ),
    (
        "forward_pass_paths",
        "load_draw_id",
        "Index of the load scenario drawn at this stage; NULL when the class is not sampled",
    ),
    (
        "forward_pass_paths",
        "ncs_draw_id",
        "Index of the NCS scenario drawn at this stage; NULL when the class is not sampled",
    ),
    (
        "statistics_by_bus_thermals",
        "bus_id",
        "Bus whose thermal plants the row sums",
    ),
    (
        "statistics_by_bus_pumping_stations",
        "bus_id",
        "Bus whose pumping stations the row sums",
    ),
    (
        "statistics_by_bus_contracts",
        "bus_id",
        "Bus whose contracts the row sums",
    ),
    (
        "statistics_by_bus_non_controllables",
        "bus_id",
        "Bus whose non-controllable plants the row sums",
    ),
    (
        "forward_pass_statistics_by_bus_thermals",
        "bus_id",
        "Bus whose thermal plants the row sums",
    ),
    (
        "forward_pass_statistics_by_bus_pumping_stations",
        "bus_id",
        "Bus whose pumping stations the row sums",
    ),
    (
        "forward_pass_statistics_by_bus_contracts",
        "bus_id",
        "Bus whose contracts the row sums",
    ),
    (
        "forward_pass_statistics_by_bus_non_controllables",
        "bus_id",
        "Bus whose non-controllable plants the row sums",
    ),
];

const SHARED_COLUMN_DESCRIPTIONS: &[(&str, &str)] = &[
    ("scenario_id", "0-based scenario identifier"),
    ("node_id", "Declared node id visited at this stage"),
    (
        "iteration",
        "Training iteration (1-based) the forward pass belongs to",
    ),
    ("forward_pass", "Forward-pass index within the iteration"),
    ("statistic", "Statistic the row's measures hold"),
    (
        "quantile",
        "Probability level of a quantile statistic, NULL for every other statistic",
    ),
    (
        "sample_count",
        "Number of scenario values the row's statistics are computed from",
    ),
];

/// Description of `column` in the registry schema named `schema`, or `""`
/// when none is registered.
fn description_for(schema: &str, column: &str) -> &'static str {
    if let Some(&text) = find_named(DESCRIPTIONS, schema, column) {
        return text;
    }
    SHARED_COLUMN_DESCRIPTIONS
        .iter()
        .find(|&&(c, _)| c == column)
        .map_or("", |&(_, text)| text)
}

// ─── bounds.parquet ──────────────────────────────────────────────────────────

/// Write `bounds.parquet` with per-entity, per-stage resolved bounds: one
/// null-`block_id` row per (entity, stage, `bound_type`), plus one non-null-
/// `block_id` row for each (entity, stage, block, `bound_type`) a per-block
/// override resolved. Only the ten coded `bound_type`s (`write_codes_json`) are
/// reported at either row class; `LineBlockOverride::reverse_mw`,
/// `ContractBlockOverride::price_per_mwh`, `ThermalBlockOverride::cost_per_mwh`,
/// and `HydroBlockOverride::max_diversion_m3s` resolve into the LP but have no
/// `bound_type` code and are not emitted here.
///
/// `hydro_id` is populated only for a hydro-unit-group row
/// (`entity_type_code == 8`, the owning plant's id) and `NULL` for the five
/// plant-level families, since a group's `entity_id` is plant-scoped (two
/// different plants may declare a group with the same id). A group's
/// resolved turbined/generation bound follows the same block-precedence law
/// as every other bound-override family: the group's own `stage_override`
/// falling back to its declared value for the null-`block_id` row, then its
/// raw `block_override` (no fallback) for each block a group-axis override
/// resolved — the same two-row-class shape the five plant families already
/// use, so the dictionary reports what the resolved bound actually is rather
/// than a value no code path ever resolves.
// Rationale: all six entity classes share the pre-allocated Arrow column
// builders; per-entity helpers would force passing seven builders through each
// or rebuilding per class, losing the single pre-estimated capacity allocation.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn write_bounds_parquet(path: &Path, system: &System) -> Result<(), OutputError> {
    let schema = Arc::new(bounds_schema());
    let study_stages = system.study_stages();
    let n_stages = system.bounds().n_stages();

    let n_groups: usize = system.hydros().iter().map(|h| h.unit_groups.len()).sum();

    // Over-estimate: the optional max-outflow bound may be skipped per hydro.
    let capacity = (system.n_hydros() * 8
        + system.n_thermals() * 2
        + system.n_lines() * 2
        + system.n_pumping_stations() * 2
        + system.n_contracts() * 2
        + n_groups * 4)
        * n_stages;

    let mut entity_type_codes = Int8Builder::with_capacity(capacity);
    let mut entity_ids = Int32Builder::with_capacity(capacity);
    let mut hydro_ids = Int32Builder::with_capacity(capacity);
    let mut stage_ids = Int32Builder::with_capacity(capacity);
    let mut block_ids = Int32Builder::with_capacity(capacity);
    let mut bound_type_codes = Int8Builder::with_capacity(capacity);
    let mut bound_values = Float64Builder::with_capacity(capacity);

    macro_rules! append_bound {
        ($entity_type:expr, $entity_id:expr, $stage_id:expr, $bound_type:expr, $value:expr) => {
            entity_type_codes.append_value($entity_type);
            entity_ids.append_value($entity_id);
            hydro_ids.append_null();
            stage_ids.append_value($stage_id);
            block_ids.append_null();
            bound_type_codes.append_value($bound_type);
            bound_values.append_value($value);
        };
    }

    macro_rules! append_block_bound {
        ($entity_type:expr, $entity_id:expr, $stage_id:expr, $block_id:expr, $bound_type:expr, $value:expr) => {
            entity_type_codes.append_value($entity_type);
            entity_ids.append_value($entity_id);
            hydro_ids.append_null();
            stage_ids.append_value($stage_id);
            block_ids.append_value($block_id);
            bound_type_codes.append_value($bound_type);
            bound_values.append_value($value);
        };
    }

    macro_rules! append_group_bound {
        ($entity_id:expr, $hydro_id:expr, $stage_id:expr, $bound_type:expr, $value:expr) => {
            entity_type_codes.append_value(OUTPUT_ENTITY_HYDRO_UNIT_GROUP);
            entity_ids.append_value($entity_id);
            hydro_ids.append_value($hydro_id);
            stage_ids.append_value($stage_id);
            block_ids.append_null();
            bound_type_codes.append_value($bound_type);
            bound_values.append_value($value);
        };
    }

    macro_rules! append_group_block_bound {
        ($entity_id:expr, $hydro_id:expr, $stage_id:expr, $block_id:expr, $bound_type:expr, $value:expr) => {
            entity_type_codes.append_value(OUTPUT_ENTITY_HYDRO_UNIT_GROUP);
            entity_ids.append_value($entity_id);
            hydro_ids.append_value($hydro_id);
            stage_ids.append_value($stage_id);
            block_ids.append_value($block_id);
            bound_type_codes.append_value($bound_type);
            bound_values.append_value($value);
        };
    }

    let overlay = system.bounds().block_overlay();
    let has_overlay = !overlay.is_empty();

    for (hydro_idx, hydro) in system.hydros().iter().enumerate() {
        let entity_id = hydro.id.0;
        for stage_idx in 0..n_stages {
            let stage = study_stage_at(study_stages, stage_idx)?;
            let stage_id = stage.id;
            let b = system.bounds().hydro_bounds(hydro_idx, stage_idx);
            let bb = system.bounds().hydro_block_base(hydro_idx, stage_idx);

            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_STORAGE_MIN,
                b.min_storage_hm3
            );
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_STORAGE_MAX,
                b.max_storage_hm3
            );
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_TURBINED_MIN,
                bb.min_turbined_m3s
            );
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_TURBINED_MAX,
                bb.max_turbined_m3s
            );
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_OUTFLOW_MIN,
                bb.min_outflow_m3s
            );
            if let Some(max_outflow) = bb.max_outflow_m3s {
                append_bound!(
                    OUTPUT_ENTITY_HYDRO,
                    entity_id,
                    stage_id,
                    BOUND_OUTFLOW_MAX,
                    max_outflow
                );
            }
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_GENERATION_MIN,
                bb.min_generation_mw
            );
            append_bound!(
                OUTPUT_ENTITY_HYDRO,
                entity_id,
                stage_id,
                BOUND_GENERATION_MAX,
                bb.max_generation_mw
            );

            if has_overlay {
                for blk in 0..stage.blocks.len() {
                    let block_id = blk as i32;
                    let o = overlay.hydro_override(hydro_idx, stage_idx, blk);
                    if let Some(v) = o.min_turbined_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_TURBINED_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_turbined_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_TURBINED_MAX,
                            v
                        );
                    }
                    if let Some(v) = o.min_outflow_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_OUTFLOW_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_outflow_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_OUTFLOW_MAX,
                            v
                        );
                    }
                    if let Some(v) = o.min_generation_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_GENERATION_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_generation_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_HYDRO,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_GENERATION_MAX,
                            v
                        );
                    }
                }
            }
        }
    }

    for (thermal_idx, thermal) in system.thermals().iter().enumerate() {
        let entity_id = thermal.id.0;
        for stage_idx in 0..n_stages {
            let stage = study_stage_at(study_stages, stage_idx)?;
            let stage_id = stage.id;
            let b = system.bounds().thermal_block_base(thermal_idx, stage_idx);

            append_bound!(
                OUTPUT_ENTITY_THERMAL,
                entity_id,
                stage_id,
                BOUND_GENERATION_MIN,
                b.min_generation_mw
            );
            append_bound!(
                OUTPUT_ENTITY_THERMAL,
                entity_id,
                stage_id,
                BOUND_GENERATION_MAX,
                b.max_generation_mw
            );

            if has_overlay {
                for blk in 0..stage.blocks.len() {
                    let block_id = blk as i32;
                    let o = overlay.thermal_override(thermal_idx, stage_idx, blk);
                    if let Some(v) = o.min_generation_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_THERMAL,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_GENERATION_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_generation_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_THERMAL,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_GENERATION_MAX,
                            v
                        );
                    }
                }
            }
        }
    }

    for (line_idx, line) in system.lines().iter().enumerate() {
        let entity_id = line.id.0;
        for stage_idx in 0..n_stages {
            let stage = study_stage_at(study_stages, stage_idx)?;
            let stage_id = stage.id;
            let b = system.bounds().line_block_base(line_idx, stage_idx);

            append_bound!(
                OUTPUT_ENTITY_LINE,
                entity_id,
                stage_id,
                BOUND_FLOW_MIN,
                0.0_f64
            );
            append_bound!(
                OUTPUT_ENTITY_LINE,
                entity_id,
                stage_id,
                BOUND_FLOW_MAX,
                b.direct_mw
            );

            if has_overlay {
                for blk in 0..stage.blocks.len() {
                    let block_id = blk as i32;
                    let o = overlay.line_override(line_idx, stage_idx, blk);
                    if let Some(v) = o.direct_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_LINE,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_FLOW_MAX,
                            v
                        );
                    }
                }
            }
        }
    }

    for (pumping_idx, pumping) in system.pumping_stations().iter().enumerate() {
        let entity_id = pumping.id.0;
        for stage_idx in 0..n_stages {
            let stage = study_stage_at(study_stages, stage_idx)?;
            let stage_id = stage.id;
            let b = system.bounds().pumping_block_base(pumping_idx, stage_idx);

            append_bound!(
                OUTPUT_ENTITY_PUMPING_STATION,
                entity_id,
                stage_id,
                BOUND_FLOW_MIN,
                b.min_flow_m3s
            );
            append_bound!(
                OUTPUT_ENTITY_PUMPING_STATION,
                entity_id,
                stage_id,
                BOUND_FLOW_MAX,
                b.max_flow_m3s
            );

            if has_overlay {
                for blk in 0..stage.blocks.len() {
                    let block_id = blk as i32;
                    let o = overlay.pumping_override(pumping_idx, stage_idx, blk);
                    if let Some(v) = o.min_flow_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_PUMPING_STATION,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_FLOW_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_flow_m3s {
                        append_block_bound!(
                            OUTPUT_ENTITY_PUMPING_STATION,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_FLOW_MAX,
                            v
                        );
                    }
                }
            }
        }
    }

    for (contract_idx, contract) in system.contracts().iter().enumerate() {
        let entity_id = contract.id.0;
        for stage_idx in 0..n_stages {
            let stage = study_stage_at(study_stages, stage_idx)?;
            let stage_id = stage.id;
            let b = system.bounds().contract_block_base(contract_idx, stage_idx);

            append_bound!(
                OUTPUT_ENTITY_CONTRACT,
                entity_id,
                stage_id,
                BOUND_FLOW_MIN,
                b.min_mw
            );
            append_bound!(
                OUTPUT_ENTITY_CONTRACT,
                entity_id,
                stage_id,
                BOUND_FLOW_MAX,
                b.max_mw
            );

            if has_overlay {
                for blk in 0..stage.blocks.len() {
                    let block_id = blk as i32;
                    let o = overlay.contract_override(contract_idx, stage_idx, blk);
                    if let Some(v) = o.min_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_CONTRACT,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_FLOW_MIN,
                            v
                        );
                    }
                    if let Some(v) = o.max_mw {
                        append_block_bound!(
                            OUTPUT_ENTITY_CONTRACT,
                            entity_id,
                            stage_id,
                            block_id,
                            BOUND_FLOW_MAX,
                            v
                        );
                    }
                }
            }
        }
    }

    let group_overlay = system.bounds().group_overlay();
    let has_group_overlay = !group_overlay.is_empty();

    for (hydro_idx, hydro) in system.hydros().iter().enumerate() {
        let plant_id = hydro.id.0;
        for (group_pos, group) in hydro.unit_groups.iter().enumerate() {
            let entity_id = group.id.0;
            for stage_idx in 0..n_stages {
                let stage = study_stage_at(study_stages, stage_idx)?;
                let stage_id = stage.id;
                let stage_override = group_overlay.stage_override(hydro_idx, group_pos, stage_idx);

                append_group_bound!(
                    entity_id,
                    plant_id,
                    stage_id,
                    BOUND_TURBINED_MIN,
                    stage_override
                        .min_turbined_m3s
                        .unwrap_or(group.min_turbined_m3s)
                );
                append_group_bound!(
                    entity_id,
                    plant_id,
                    stage_id,
                    BOUND_TURBINED_MAX,
                    stage_override
                        .max_turbined_m3s
                        .unwrap_or(group.max_turbined_m3s)
                );
                append_group_bound!(
                    entity_id,
                    plant_id,
                    stage_id,
                    BOUND_GENERATION_MIN,
                    stage_override
                        .min_generation_mw
                        .unwrap_or(group.min_generation_mw)
                );
                append_group_bound!(
                    entity_id,
                    plant_id,
                    stage_id,
                    BOUND_GENERATION_MAX,
                    stage_override
                        .max_generation_mw
                        .unwrap_or(group.max_generation_mw)
                );

                if has_group_overlay {
                    for blk in 0..stage.blocks.len() {
                        let block_id = blk as i32;
                        let block_override =
                            group_overlay.block_override(hydro_idx, group_pos, stage_idx, blk);
                        if let Some(v) = block_override.min_turbined_m3s {
                            append_group_block_bound!(
                                entity_id,
                                plant_id,
                                stage_id,
                                block_id,
                                BOUND_TURBINED_MIN,
                                v
                            );
                        }
                        if let Some(v) = block_override.max_turbined_m3s {
                            append_group_block_bound!(
                                entity_id,
                                plant_id,
                                stage_id,
                                block_id,
                                BOUND_TURBINED_MAX,
                                v
                            );
                        }
                        if let Some(v) = block_override.min_generation_mw {
                            append_group_block_bound!(
                                entity_id,
                                plant_id,
                                stage_id,
                                block_id,
                                BOUND_GENERATION_MIN,
                                v
                            );
                        }
                        if let Some(v) = block_override.max_generation_mw {
                            append_group_block_bound!(
                                entity_id,
                                plant_id,
                                stage_id,
                                block_id,
                                BOUND_GENERATION_MAX,
                                v
                            );
                        }
                    }
                }
            }
        }
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(entity_type_codes.finish()),
            Arc::new(entity_ids.finish()),
            Arc::new(hydro_ids.finish()),
            Arc::new(stage_ids.finish()),
            Arc::new(block_ids.finish()),
            Arc::new(bound_type_codes.finish()),
            Arc::new(bound_values.finish()),
        ],
    )
    .map_err(|e| OutputError::serialization("bounds", e.to_string()))?;

    let parquet_path = path.join("bounds.parquet");
    write_parquet_atomic(&parquet_path, &batch)
}

fn study_stage_at(study_stages: &[Stage], stage_idx: usize) -> Result<&Stage, OutputError> {
    study_stages.get(stage_idx).ok_or_else(|| {
        OutputError::serialization(
            "bounds",
            format!(
                "the bounds table has a row at study position {stage_idx} but the system \
                 declares {} study stages",
                study_stages.len()
            ),
        )
    })
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
mod tests {
    use super::*;
    use crate::test_support::column_classes::{
        ColumnClass, HYDRO_COLUMN_CLASSES, THERMAL_COLUMN_CLASSES,
    };
    use crate::test_support::{
        make_bus_with_deficit, make_unit_group, output::read_first_batch, penalties_all,
    };
    use arrow::array::Array;
    use novomodelo_core::{
        Bus, EnergyContract, EntityId, Hydro, Line, PumpingStation, Stage, SystemBuilder, Thermal,
        resolved::{
            BlockBoundsCountsSpec, BoundsCountsSpec, BoundsDefaults, ContractBlockBounds,
            HydroBlockBounds, HydroStageBounds, HydroUnitGroupBoundsCountsSpec, LineBlockBounds,
            PumpingBlockBounds, ResolvedBlockBounds, ResolvedBounds, ResolvedHydroUnitGroupBounds,
            ThermalBlockBounds,
        },
    };

    // ── Fixtures ─────────────────────────────────────────────────────────────

    fn make_hydro(id: i32, name: &str, bus_id: i32) -> Hydro {
        let mut hydro = crate::test_support::make_hydro(id, None);
        hydro.name = name.to_string();
        hydro.max_storage_hm3 = 100.0;
        hydro.max_turbined_m3s = 50.0;
        hydro.max_generation_mw = 45.0;
        hydro.penalties = penalties_all(0.0);
        hydro.declare_mirror_unit_group(EntityId(bus_id));
        hydro
    }

    fn make_thermal(id: i32, name: &str, bus_id: i32) -> Thermal {
        let mut thermal = crate::test_support::make_thermal(id, 0.0, 100.0);
        thermal.name = name.to_string();
        thermal.bus_id = EntityId(bus_id);
        thermal.cost_per_mwh = 50.0;
        thermal
    }

    fn make_bus(id: i32) -> Bus {
        let mut bus = make_bus_with_deficit(id, 1000.0);
        bus.name = format!("Bus{id}");
        bus.excess_cost = 0.0;
        bus
    }

    fn make_stage(id: i32) -> Stage {
        let mut stage = crate::test_support::make_stage(id);
        stage.index = id.max(0) as usize;
        stage.season_id = Some(0);
        stage.blocks[0].name = "SINGLE".to_string();
        stage.scenario_config.branching_factor = 10;
        stage
    }

    fn hydro_stage_bounds(min_storage_hm3: f64, max_storage_hm3: f64) -> HydroStageBounds {
        HydroStageBounds {
            min_storage_hm3,
            max_storage_hm3,
            filling_min_rate_m3s: 0.0,
            water_withdrawal_m3s: 0.0,
        }
    }

    fn hydro_block_bounds_default() -> HydroBlockBounds {
        HydroBlockBounds {
            max_turbined_m3s: 50.0,
            max_generation_mw: 45.0,
            ..Default::default()
        }
    }

    /// Build a `System` with 2 hydros and 1 thermal for standard tests.
    fn make_system_2h_1t() -> System {
        let bus = make_bus(1);
        let h1 = make_hydro(1, "Hydro1", 1);
        let h2 = make_hydro(2, "Hydro2", 1);
        let t1 = make_thermal(1, "Thermal1", 1);
        let stage = make_stage(0);

        let hydro_bounds_default = hydro_stage_bounds(0.0, 100.0);
        let thermal_block_default = ThermalBlockBounds {
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            cost_per_mwh: 0.0,
        };
        let line_default = LineBlockBounds {
            direct_mw: 500.0,
            reverse_mw: 500.0,
        };
        let pumping_default = PumpingBlockBounds {
            min_flow_m3s: 0.0,
            max_flow_m3s: 0.0,
        };
        let contract_default = ContractBlockBounds {
            min_mw: 0.0,
            max_mw: 0.0,
            price_per_mwh: 0.0,
        };
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 2,
                n_thermals: 1,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 1,
            },
            &BoundsDefaults {
                hydro: hydro_bounds_default,
                hydro_block: hydro_block_bounds_default(),
                thermal_block: thermal_block_default,
                line_block: line_default,
                pumping_block: pumping_default,
                contract_block: contract_default,
            },
        );

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(vec![h1, h2])
            .thermals(vec![t1])
            .stages(vec![stage])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    /// Build a `System` with 1 hydro, 2 stages, and custom bounds for bounds tests.
    fn make_system_1h_2stages(min_storage: f64, max_storage: f64) -> System {
        let bus = make_bus(1);
        let h1 = make_hydro(1, "Hydro1", 1);
        let stage0 = make_stage(0);
        let stage1 = make_stage(1);

        let hydro_bounds_default = hydro_stage_bounds(min_storage, max_storage);
        let thermal_block_default = ThermalBlockBounds {
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            cost_per_mwh: 0.0,
        };
        let line_default = LineBlockBounds {
            direct_mw: 500.0,
            reverse_mw: 500.0,
        };
        let pumping_default = PumpingBlockBounds {
            min_flow_m3s: 0.0,
            max_flow_m3s: 0.0,
        };
        let contract_default = ContractBlockBounds {
            min_mw: 0.0,
            max_mw: 0.0,
            price_per_mwh: 0.0,
        };
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 1,
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 2,
            },
            &BoundsDefaults {
                hydro: hydro_bounds_default,
                hydro_block: hydro_block_bounds_default(),
                thermal_block: thermal_block_default,
                line_block: line_default,
                pumping_block: pumping_default,
                contract_block: contract_default,
            },
        );

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(vec![h1])
            .stages(vec![stage0, stage1])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    /// Build a stage with `n` equal-duration blocks, indices `0..n`.
    fn make_stage_with_blocks(id: i32, n: usize) -> Stage {
        let mut stage = crate::test_support::make_stage_with_blocks(id, n);
        stage.index = id.max(0) as usize;
        stage.season_id = Some(0);
        for (i, block) in stage.blocks.iter_mut().enumerate() {
            block.name = format!("BLK{i}");
            block.duration_hours = 1.0;
        }
        stage.scenario_config.branching_factor = 10;
        stage
    }

    /// Build a 2-hydro, 2-thermal, 2-stage system (stage 0 has 3 blocks, stage
    /// 1 has 2) installing `overlay` as the bounds' per-block override table.
    fn make_system_2h_2t_blocks(overlay: ResolvedBlockBounds) -> System {
        let bus = make_bus(1);
        let h1 = make_hydro(1, "Hydro1", 1);
        let h2 = make_hydro(2, "Hydro2", 1);
        let t1 = make_thermal(1, "Thermal1", 1);
        let t2 = make_thermal(2, "Thermal2", 1);
        let stage0 = make_stage_with_blocks(0, 3);
        let stage1 = make_stage_with_blocks(1, 2);

        let hydro_bounds_default = hydro_stage_bounds(0.0, 100.0);
        let thermal_block_default = ThermalBlockBounds {
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            cost_per_mwh: 0.0,
        };
        let line_default = LineBlockBounds {
            direct_mw: 500.0,
            reverse_mw: 500.0,
        };
        let pumping_default = PumpingBlockBounds {
            min_flow_m3s: 0.0,
            max_flow_m3s: 0.0,
        };
        let contract_default = ContractBlockBounds {
            min_mw: 0.0,
            max_mw: 0.0,
            price_per_mwh: 0.0,
        };
        let mut bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 2,
                n_thermals: 2,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 2,
            },
            &BoundsDefaults {
                hydro: hydro_bounds_default,
                hydro_block: hydro_block_bounds_default(),
                thermal_block: thermal_block_default,
                line_block: line_default,
                pumping_block: pumping_default,
                contract_block: contract_default,
            },
        );
        bounds.set_block_overlay(overlay);

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(vec![h1, h2])
            .thermals(vec![t1, t2])
            .stages(vec![stage0, stage1])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    /// Build a per-block override table sized for [`make_system_2h_2t_blocks`]
    /// with `max_turbined_m3s = 42.0` on `(hydro_idx=1, stage_idx=1,
    /// block_idx=1)` and `max_generation_mw = 7.0` on `(thermal_idx=0,
    /// stage_idx=0, block_idx=2)` — different entity, stage, and block on each.
    fn make_two_block_overrides() -> ResolvedBlockBounds {
        let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
            n_hydros: 2,
            n_thermals: 2,
            n_lines: 0,
            n_pumping: 0,
            n_contracts: 0,
            n_stages: 2,
            max_blocks: 3,
        });
        overlay
            .hydro_override_mut(1, 1, 1)
            .expect("cell must exist for a fixture-sized overlay")
            .max_turbined_m3s = Some(42.0);
        overlay
            .thermal_override_mut(0, 0, 2)
            .expect("cell must exist for a fixture-sized overlay")
            .max_generation_mw = Some(7.0);
        overlay
    }

    fn make_line(id: i32, bus_id: i32) -> Line {
        let mut line = crate::test_support::make_line(id, bus_id, bus_id);
        line.name = format!("Line{id}");
        line.direct_capacity_mw = 500.0;
        line.reverse_capacity_mw = 500.0;
        line
    }

    fn make_pumping_station(
        id: i32,
        bus_id: i32,
        source_hydro_id: i32,
        destination_hydro_id: i32,
    ) -> PumpingStation {
        let mut station = crate::test_support::make_pumping_station(
            id,
            bus_id,
            source_hydro_id,
            destination_hydro_id,
        );
        station.name = format!("Pumping{id}");
        station
    }

    fn make_contract(id: i32, bus_id: i32) -> EnergyContract {
        let mut contract = crate::test_support::make_contract(id, bus_id);
        contract.name = format!("Contract{id}");
        contract
    }

    /// Build a system with 2 hydros (referenced only as the pumping station's
    /// distinct source/destination reservoirs), 2 lines, 1 pumping station,
    /// and 2 contracts across 2 stages (stage 0 has 3 blocks, stage 1 has 2),
    /// installing `overlay` as the bounds' per-block override table.
    ///
    /// A companion to [`make_system_2h_2t_blocks`] rather than an extension of
    /// it: `bounds_parquet_emits_no_block_rows_when_overlay_empty` hard-codes
    /// its expected row count from that fixture's hydro/thermal counts alone,
    /// so adding line/pumping/contract entities there would require editing
    /// that count instead of only adding coverage.
    fn make_system_lines_pumping_contracts_blocks(overlay: ResolvedBlockBounds) -> System {
        let bus = make_bus(1);
        let h1 = make_hydro(1, "Hydro1", 1);
        let h2 = make_hydro(2, "Hydro2", 1);
        let l1 = make_line(1, 1);
        let l2 = make_line(2, 1);
        let p1 = make_pumping_station(1, 1, 1, 2);
        let c1 = make_contract(1, 1);
        let c2 = make_contract(2, 1);
        let stage0 = make_stage_with_blocks(0, 3);
        let stage1 = make_stage_with_blocks(1, 2);

        let hydro_bounds_default = hydro_stage_bounds(0.0, 100.0);
        let thermal_block_default = ThermalBlockBounds {
            min_generation_mw: 0.0,
            max_generation_mw: 0.0,
            cost_per_mwh: 0.0,
        };
        let line_default = LineBlockBounds {
            direct_mw: 500.0,
            reverse_mw: 500.0,
        };
        let pumping_default = PumpingBlockBounds {
            min_flow_m3s: 0.0,
            max_flow_m3s: 80.0,
        };
        let contract_default = ContractBlockBounds {
            min_mw: 0.0,
            max_mw: 200.0,
            price_per_mwh: 50.0,
        };
        let mut bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 2,
                n_thermals: 0,
                n_lines: 2,
                n_pumping: 1,
                n_contracts: 2,
                n_stages: 2,
            },
            &BoundsDefaults {
                hydro: hydro_bounds_default,
                hydro_block: hydro_block_bounds_default(),
                thermal_block: thermal_block_default,
                line_block: line_default,
                pumping_block: pumping_default,
                contract_block: contract_default,
            },
        );
        bounds.set_block_overlay(overlay);

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(vec![h1, h2])
            .lines(vec![l1, l2])
            .pumping_stations(vec![p1])
            .contracts(vec![c1, c2])
            .stages(vec![stage0, stage1])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    /// Build a per-block override table sized for
    /// [`make_system_lines_pumping_contracts_blocks`]. Each of the three
    /// families sits at a cell where `stage_idx != block_idx` (guards against
    /// a `block_id`-from-`stage_idx` regression), and the entity index varies
    /// (`line_idx=1`, `contract_idx=1`) so a hard-coded-index regression is
    /// also caught:
    ///
    /// - line: `direct_mw = 123.0` at `(line_idx=1, stage_idx=0, block_idx=2)`.
    /// - pumping: `min_flow_m3s = 11.0` at `(pumping_idx=0, stage_idx=1,
    ///   block_idx=0)` — `max_flow_m3s` left unset, to catch a bug that
    ///   re-emits unset columns.
    /// - contract: `min_mw = 5.0`, `max_mw = 50.0` at `(contract_idx=1,
    ///   stage_idx=0, block_idx=1)`.
    fn make_line_pumping_contract_block_overrides() -> ResolvedBlockBounds {
        let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
            n_hydros: 2,
            n_thermals: 0,
            n_lines: 2,
            n_pumping: 1,
            n_contracts: 2,
            n_stages: 2,
            max_blocks: 3,
        });
        overlay
            .line_override_mut(1, 0, 2)
            .expect("cell must exist for a fixture-sized overlay")
            .direct_mw = Some(123.0);
        overlay
            .pumping_override_mut(0, 1, 0)
            .expect("cell must exist for a fixture-sized overlay")
            .min_flow_m3s = Some(11.0);
        let contract = overlay
            .contract_override_mut(1, 0, 1)
            .expect("cell must exist for a fixture-sized overlay");
        contract.min_mw = Some(5.0);
        contract.max_mw = Some(50.0);
        overlay
    }

    /// Stages -1 (no blocks), 0 (three blocks) and 1 (two blocks) with bounds
    /// sized for `n_bound_stages` study stages; the first of two hydros
    /// declares two unit groups.
    fn make_system_with_pre_study_stage(
        n_bound_stages: usize,
        overlay: ResolvedBlockBounds,
        group_overlay: ResolvedHydroUnitGroupBounds,
    ) -> System {
        let mut h1 = make_hydro(1, "Hydro1", 1);
        h1.unit_groups = vec![
            make_unit_group(11, 1, 1.0, 20.0, 2.0, 25.0),
            make_unit_group(12, 1, 3.0, 15.0, 4.0, 18.0),
        ];
        let mut bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 2,
                n_thermals: 1,
                n_lines: 1,
                n_pumping: 1,
                n_contracts: 1,
                n_stages: n_bound_stages,
            },
            &BoundsDefaults {
                hydro: hydro_stage_bounds(0.0, 100.0),
                hydro_block: hydro_block_bounds_default(),
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 100.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 500.0,
                    reverse_mw: 500.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 80.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 200.0,
                    price_per_mwh: 50.0,
                },
            },
        );
        bounds.set_block_overlay(overlay);
        bounds.set_group_overlay(group_overlay);

        SystemBuilder::new()
            .buses(vec![make_bus(1)])
            .hydros(vec![h1, make_hydro(2, "Hydro2", 1)])
            .thermals(vec![make_thermal(1, "Thermal1", 1)])
            .lines(vec![make_line(1, 1)])
            .pumping_stations(vec![make_pumping_station(1, 1, 1, 2)])
            .contracts(vec![make_contract(1, 1)])
            .stages(vec![
                make_stage_with_blocks(-1, 0),
                make_stage_with_blocks(0, 3),
                make_stage_with_blocks(1, 2),
            ])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    fn pre_study_block_overlay() -> ResolvedBlockBounds {
        ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
            n_hydros: 2,
            n_thermals: 1,
            n_lines: 1,
            n_pumping: 1,
            n_contracts: 1,
            n_stages: 2,
            max_blocks: 3,
        })
    }

    fn pre_study_group_overlay() -> ResolvedHydroUnitGroupBounds {
        ResolvedHydroUnitGroupBounds::new(&HydroUnitGroupBoundsCountsSpec {
            groups_per_plant: &[2, 1],
            n_stages: 2,
            max_blocks: 3,
        })
    }

    // ── codes.json ────────────────────────────────────────────────────────────

    #[test]
    fn codes_json_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        write_codes_json(tmp.path()).expect("write_codes_json must succeed");

        let raw = std::fs::read_to_string(tmp.path().join("codes.json")).unwrap();
        let val: serde_json::Value = serde_json::from_str(&raw).unwrap();

        assert_eq!(
            val["operative_state"]["2"],
            serde_json::json!("operating"),
            "operative_state[\"2\"] must equal \"operating\""
        );
        assert_eq!(
            val["storage_binding"]["1"],
            serde_json::json!("below_minimum"),
            "storage_binding[\"1\"] must equal \"below_minimum\""
        );
        assert_eq!(
            val["entity_type"]["0"],
            serde_json::json!("hydro"),
            "entity_type[\"0\"] must equal \"hydro\""
        );
        assert_eq!(
            val["entity_type"]["8"],
            serde_json::json!("hydro_unit_group"),
            "entity_type[\"8\"] must equal \"hydro_unit_group\""
        );
        assert!(
            val["entity_type"].get("9").is_none(),
            "entity_type must have no \"9\" key: no study can emit code 9"
        );
        assert_eq!(
            val["bound_type"]["0"],
            serde_json::json!("storage_min"),
            "bound_type[\"0\"] must equal \"storage_min\""
        );
        assert!(
            val["generated_at"].is_string(),
            "generated_at must be a string"
        );
        assert_eq!(
            val["version"],
            serde_json::json!("1.0"),
            "version must be \"1.0\""
        );
    }

    // ── entities.csv ─────────────────────────────────────────────────────────

    #[test]
    fn entities_csv_correct_rows() {
        let system = make_system_2h_1t();
        let tmp = tempfile::tempdir().unwrap();
        write_entities_csv(tmp.path(), &system).expect("write_entities_csv must succeed");

        assert!(
            !tmp.path().join("entities.csv.tmp").exists(),
            "no .tmp file must remain beside entities.csv"
        );

        let content = std::fs::read_to_string(tmp.path().join("entities.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let headers: Vec<String> = rdr
            .headers()
            .unwrap()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            headers,
            vec![
                "entity_type_code",
                "entity_id",
                "name",
                "bus_id",
                "system_id"
            ],
            "header row must stay exactly entity_type_code,entity_id,name,bus_id,system_id"
        );

        let rows: Vec<Vec<String>> = rdr
            .records()
            .map(|r| r.unwrap().iter().map(ToString::to_string).collect())
            .collect();

        assert_eq!(
            rows.len(),
            6,
            "expected 6 data rows (2 hydros + 1 thermal + 1 bus + 2 hydro-unit-group rows)"
        );

        assert_eq!(rows[0][0], "0", "row 0: entity_type_code must be 0 (hydro)");
        assert_eq!(rows[0][1], "1", "row 0: entity_id must be 1");
        assert_eq!(rows[0][2], "Hydro1", "row 0: name must be Hydro1");
        assert_eq!(
            rows[0][3], "-1",
            "row 0: bus_id must be the -1 sentinel; the group rows own the association"
        );

        assert_eq!(rows[1][0], "0", "row 1: entity_type_code must be 0 (hydro)");
        assert_eq!(rows[1][1], "2", "row 1: entity_id must be 2");
        assert_eq!(rows[1][2], "Hydro2", "row 1: name must be Hydro2");
        assert_eq!(
            rows[1][3], "-1",
            "row 1: bus_id must be the -1 sentinel; the group rows own the association"
        );

        assert_eq!(
            rows[2][0], "1",
            "row 2: entity_type_code must be 1 (thermal)"
        );
        assert_eq!(rows[2][1], "1", "row 2: entity_id must be 1");
        assert_eq!(rows[2][2], "Thermal1", "row 2: name must be Thermal1");
        assert_eq!(
            rows[2][3], "1",
            "row 2: bus_id must still be the thermal's own bus, unlike the hydro rows"
        );

        assert_eq!(
            rows[4][0], "8",
            "row 4: entity_type_code must be 8 (hydro_unit_group)"
        );
        assert_eq!(
            rows[4][1], "0",
            "row 4: entity_id must be the group's own id"
        );
        assert_eq!(rows[4][3], "1", "row 4: bus_id must equal Hydro1's own bus");
        assert_eq!(rows[4][4], "0", "row 4: system_id must be 0");

        assert_eq!(
            rows[5][0], "8",
            "row 5: entity_type_code must be 8 (hydro_unit_group)"
        );
        assert_eq!(
            rows[5][1], "0",
            "row 5: entity_id must be the group's own id"
        );
        assert_eq!(rows[5][3], "1", "row 5: bus_id must equal Hydro2's own bus");
        assert_eq!(rows[5][4], "0", "row 5: system_id must be 0");
    }

    /// Build a 2-hydro system where both plants declare a unit group sharing
    /// the same plant-local id and the same group name, so a rendering that
    /// dropped the plant-numeric prefix would collide.
    fn make_system_2h_same_group_id_and_name() -> System {
        let mut h1 = make_hydro(1, "PlantA", 1);
        let mut group_a = make_unit_group(0, 1, 0.0, 45.0, 0.0, 50.0);
        group_a.name = "GroupX".to_string();
        h1.unit_groups = vec![group_a];
        let mut h2 = make_hydro(2, "PlantB", 1);
        let mut group_b = make_unit_group(0, 1, 0.0, 45.0, 0.0, 50.0);
        group_b.name = "GroupX".to_string();
        h2.unit_groups = vec![group_b];

        let bus = make_bus(1);
        let stage = make_stage(0);
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 2,
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 1,
            },
            &BoundsDefaults {
                hydro: hydro_stage_bounds(0.0, 100.0),
                hydro_block: hydro_block_bounds_default(),
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 100.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 500.0,
                    reverse_mw: 500.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 0.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 0.0,
                    price_per_mwh: 0.0,
                },
            },
        );

        SystemBuilder::new()
            .buses(vec![bus])
            .hydros(vec![h1, h2])
            .stages(vec![stage])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    #[test]
    fn entities_csv_group_rows_are_plant_qualified() {
        let system = make_system_2h_same_group_id_and_name();
        let tmp = tempfile::tempdir().unwrap();
        write_entities_csv(tmp.path(), &system).expect("write_entities_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("entities.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());
        let rows: Vec<Vec<String>> = rdr
            .records()
            .map(|r| r.unwrap().iter().map(ToString::to_string).collect())
            .collect();

        let group_rows: Vec<&Vec<String>> = rows.iter().filter(|r| r[0] == "8").collect();
        assert_eq!(group_rows.len(), 2, "expected 2 hydro-unit-group rows");

        assert_eq!(
            group_rows[0][2], "1/GroupX",
            "Hydro 1's group row must be prefixed with its own hydro_id"
        );
        assert_eq!(
            group_rows[1][2], "2/GroupX",
            "Hydro 2's group row must be prefixed with its own hydro_id"
        );
        assert_ne!(
            group_rows[0][2], group_rows[1][2],
            "two plants sharing a group id and group name must still differ by numeric prefix"
        );
    }

    #[test]
    fn entities_csv_group_row_carries_the_groups_own_bus() {
        let mut h1 = make_hydro(1, "Plant1", 1);
        let mut group_high = make_unit_group(5, 3, 0.0, 20.0, 0.0, 25.0);
        group_high.name = "GroupHigh".to_string();
        let mut group_low = make_unit_group(2, 2, 0.0, 25.0, 0.0, 25.0);
        group_low.name = "GroupLow".to_string();
        h1.unit_groups = vec![group_high, group_low];

        let bus1 = make_bus(1);
        let bus2 = make_bus(2);
        let bus3 = make_bus(3);
        let stage = make_stage(0);
        let bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 1,
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 1,
            },
            &BoundsDefaults {
                hydro: hydro_stage_bounds(0.0, 100.0),
                hydro_block: hydro_block_bounds_default(),
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 100.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 500.0,
                    reverse_mw: 500.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 0.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 0.0,
                    price_per_mwh: 0.0,
                },
            },
        );

        let system = SystemBuilder::new()
            .buses(vec![bus1, bus2, bus3])
            .hydros(vec![h1])
            .stages(vec![stage])
            .bounds(bounds)
            .build()
            .expect("valid system");

        let tmp = tempfile::tempdir().unwrap();
        write_entities_csv(tmp.path(), &system).expect("write_entities_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("entities.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());
        let rows: Vec<Vec<String>> = rdr
            .records()
            .map(|r| r.unwrap().iter().map(ToString::to_string).collect())
            .collect();

        let group_rows: Vec<&Vec<String>> = rows.iter().filter(|r| r[0] == "8").collect();
        assert_eq!(group_rows.len(), 2, "expected 2 hydro-unit-group rows");

        assert_eq!(
            group_rows[0][1], "2",
            "first group row must be the lower group id (ascending group-id order)"
        );
        assert_eq!(
            group_rows[0][3], "2",
            "first group row's bus_id must be its own group's bus, not the plant's"
        );

        assert_eq!(
            group_rows[1][1], "5",
            "second group row must be the higher group id"
        );
        assert_eq!(
            group_rows[1][3], "3",
            "second group row's bus_id must be its own group's bus, not the plant's"
        );

        assert!(
            group_rows.iter().all(|r| r[3] != "1"),
            "neither group row may carry the plant's own bus_id"
        );
    }

    #[test]
    fn entities_csv_entity_type_order() {
        let system = make_system_2h_1t();
        let tmp = tempfile::tempdir().unwrap();
        write_entities_csv(tmp.path(), &system).expect("write_entities_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("entities.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let type_codes: Vec<i8> = rdr
            .records()
            .map(|r| r.unwrap().get(0).unwrap().parse::<i8>().unwrap())
            .collect();

        for window in type_codes.windows(2) {
            assert!(
                window[0] <= window[1],
                "entity_type_codes must be non-decreasing, found {} followed by {}",
                window[0],
                window[1]
            );
        }
    }

    #[test]
    fn entities_csv_system_id_is_zero() {
        let system = make_system_2h_1t();
        let tmp = tempfile::tempdir().unwrap();
        write_entities_csv(tmp.path(), &system).expect("write_entities_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("entities.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        for rec in rdr.records() {
            let row = rec.unwrap();
            assert_eq!(row.get(4).unwrap(), "0", "system_id must be 0 for all rows");
        }
    }

    // ── variables.csv ─────────────────────────────────────────────────────────

    #[test]
    fn variables_csv_total_columns() {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");

        assert!(
            !tmp.path().join("variables.csv.tmp").exists(),
            "no .tmp file must remain beside variables.csv"
        );

        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let row_count = rdr.records().count();
        assert_eq!(
            row_count, 415,
            "variables.csv must have exactly 415 data rows (one per column across all schemas)"
        );
    }

    #[test]
    fn variables_csv_has_no_per_rank_timing_rows() {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let per_rank_rows = rdr
            .records()
            .filter(|r| r.as_ref().unwrap().get(0).unwrap() == "rank_timing")
            .count();
        assert_eq!(
            per_rank_rows, 0,
            "variables.csv must not describe a per-rank timing file no run writes; \
             found {per_rank_rows} per-rank timing rows"
        );
    }

    #[test]
    fn variables_csv_documents_only_files_a_run_writes() {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let mut labels: Vec<String> = Vec::new();
        for rec in rdr.records() {
            let file = rec.unwrap().get(0).unwrap().to_string();
            if !labels.contains(&file) {
                labels.push(file);
            }
        }
        assert_eq!(
            labels,
            [
                "costs",
                "hydros",
                "hydro_bus_generation",
                "thermals",
                "exchanges",
                "buses",
                "pumping_stations",
                "contracts",
                "non_controllables",
                "inflow_lags",
                "in_transit",
                "transit_seed",
                "generic_violations",
                "generic_activation",
                "fpha_active_planes",
                "cut_weights",
                "paths",
                "scenario_summary",
                "convergence",
                "iteration_timing",
                "cut_selection",
                "solver_iterations",
                "retry_histogram",
                "fixed_delivery",
                "anticipated_lanes",
                "anticipated_in_transit",
                "statistics_costs",
                "statistics_hydros",
                "statistics_system_hydros",
                "statistics_hydro_bus_generation",
                "statistics_by_bus_hydro_bus_generation",
                "statistics_thermals",
                "statistics_by_bus_thermals",
                "statistics_system_thermals",
                "statistics_exchanges",
                "statistics_system_exchanges",
                "statistics_buses",
                "statistics_system_buses",
                "statistics_pumping_stations",
                "statistics_by_bus_pumping_stations",
                "statistics_system_pumping_stations",
                "statistics_contracts",
                "statistics_by_bus_contracts",
                "statistics_system_contracts",
                "statistics_non_controllables",
                "statistics_by_bus_non_controllables",
                "statistics_system_non_controllables",
                "statistics_in_transit",
                "statistics_generic_violations",
                "statistics_anticipated_lanes",
                "statistics_anticipated_in_transit",
                "statistics_scenario_summary",
            ],
            "every variables.csv file label must name an output a run writes, never a case \
             input under system/, scenarios/ or constraints/"
        );
    }

    #[test]
    fn scenario_summary_cost_description_states_future_cost_exclusion() {
        let cost = description_for("scenario_summary", "discounted_immediate_cost");
        assert!(
            cost.contains("exclude") && cost.contains("total_cost"),
            "the discounted_immediate_cost description must state it excludes the future-cost \
             term that costs.parquet total_cost includes, got: {cost:?}"
        );
        assert!(
            !description_for("scenario_summary", "probability").is_empty(),
            "scenario_summary.probability must carry a description"
        );
    }

    #[test]
    fn variables_csv_has_required_columns_in_header() {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let headers: Vec<String> = rdr
            .headers()
            .unwrap()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(headers, DICTIONARY_HEADER);
    }

    const DICTIONARY_HEADER: [&str; 8] = [
        "file",
        "column",
        "type",
        "unit",
        "description",
        "nullable",
        "block_aggregation",
        "entity_aggregation",
    ];

    fn variables_csv_rows() -> (String, Vec<csv::StringRecord>) {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");
        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let rows = csv::Reader::from_reader(content.as_bytes())
            .records()
            .map(Result::unwrap)
            .collect();
        (content, rows)
    }

    #[test]
    fn variables_csv_rows_carry_their_column_aggregation_rules() {
        let (content, rows) = variables_csv_rows();
        let mut expected: Vec<(String, String, String, String)> = Vec::new();
        for family in STATISTICS_FAMILIES {
            let raw_path = match family.layout {
                RawLayout::ScenarioPartitions => format!("simulation/{}", family.subpath),
                RawLayout::ScenarioRows => format!("simulation/{}.parquet", family.subpath),
            };
            let schema = OUTPUT_FILES
                .iter()
                .find(|file| file.path == raw_path)
                .expect("every family has a raw file row")
                .schema;
            let label = schema_entry(schema).unwrap().csv_label.unwrap();
            for rule in family.rules {
                expected.push((
                    label.to_string(),
                    rule.column.to_string(),
                    rule.block.to_string(),
                    rule.entity.to_string(),
                ));
            }
        }
        let mut carried = Vec::new();
        for row in &rows {
            assert_eq!(row.len(), 8);
            if row[6].is_empty() && row[7].is_empty() {
                continue;
            }
            carried.push((
                row[0].to_string(),
                row[1].to_string(),
                row[6].to_string(),
                row[7].to_string(),
            ));
        }
        expected.sort();
        carried.sort();
        assert_eq!(carried, expected);

        let fields_of = |file: &str, column: &str| {
            let row = rows
                .iter()
                .find(|row| &row[0] == file && &row[1] == column)
                .unwrap();
            (row[6].to_string(), row[7].to_string())
        };
        assert_eq!(
            fields_of("hydros", "evaporation_m3s"),
            ("stage, else hwm".to_string(), "none".to_string())
        );
        assert!(
            content
                .lines()
                .any(|line| line.starts_with("hydros,evaporation_m3s,")
                    && line.ends_with(",\"stage, else hwm\",none"))
        );
        assert_eq!(
            fields_of("hydros", "storage_binding_code"),
            (String::new(), String::new())
        );
        assert!(
            rows.iter()
                .filter(|row| &row[0] == "generic_activation")
                .all(|row| row[6].is_empty() && row[7].is_empty())
        );
    }

    #[test]
    fn variables_csv_lists_the_columns_a_statistics_table_adds() {
        let identity = [
            ("statistic", "string"),
            ("quantile", "f64"),
            ("sample_count", "i32"),
        ]
        .map(|(column, ty)| (column.to_string(), ty.to_string()));
        assert_eq!(variables_csv_columns_of("statistics_hydros"), identity);
        assert_eq!(
            variables_csv_columns_of("statistics_system_hydros"),
            identity
        );
        let mut by_bus = identity.to_vec();
        by_bus.push(("bus_id".to_string(), "i32".to_string()));
        assert_eq!(
            variables_csv_columns_of("statistics_by_bus_thermals"),
            by_bus
        );
    }

    fn variables_csv_columns_of(label: &str) -> Vec<(String, String)> {
        variables_csv_rows()
            .1
            .into_iter()
            .filter(|row| &row[0] == label)
            .map(|row| (row[1].to_string(), row[2].to_string()))
            .collect()
    }

    #[test]
    fn variables_csv_lists_the_fixed_delivery_columns() {
        let expected = [
            ("thermal_id", "i32"),
            ("start_date", "date32"),
            ("end_date", "date32"),
            ("value_mw", "f64"),
        ]
        .map(|(column, ty)| (column.to_string(), ty.to_string()));
        assert_eq!(variables_csv_columns_of("fixed_delivery"), expected);
    }

    #[test]
    fn variables_csv_lists_the_anticipated_lanes_columns() {
        let expected = [
            ("scenario_id", "i32"),
            ("stage_id", "i32"),
            ("node_id", "i32"),
            ("thermal_id", "i32"),
            ("deposited_decision_mw", "f64"),
            ("carried_committed_mw", "f64"),
            ("delivery_start_date", "date32"),
            ("delivery_end_date", "date32"),
            ("anticipated_decision_benefit_per_mwh", "f64"),
        ]
        .map(|(column, ty)| (column.to_string(), ty.to_string()));
        assert_eq!(variables_csv_columns_of("anticipated_lanes"), expected);
    }

    #[test]
    fn variables_csv_nullable_reflects_schema() {
        let tmp = tempfile::tempdir().unwrap();
        write_variables_csv(tmp.path()).expect("write_variables_csv must succeed");

        let content = std::fs::read_to_string(tmp.path().join("variables.csv")).unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());

        let block_id_nullable = rdr
            .records()
            .find(|r| {
                let row = r.as_ref().unwrap();
                row.get(0).unwrap() == "costs" && row.get(1).unwrap() == "block_id"
            })
            .map(|r| r.unwrap().get(5).unwrap().to_string());

        assert_eq!(
            block_id_nullable,
            Some("true".to_string()),
            "costs.block_id must have nullable=true"
        );
    }

    // ── forward_passes.csv ────────────────────────────────────────────────────

    fn read_forward_pass_dictionary() -> (Vec<String>, Vec<csv::StringRecord>) {
        let tmp = tempfile::tempdir().unwrap();
        write_forward_pass_dictionary(tmp.path())
            .expect("write_forward_pass_dictionary must succeed");
        let content =
            std::fs::read_to_string(tmp.path().join("training/dictionaries/forward_passes.csv"))
                .unwrap();
        let mut rdr = csv::Reader::from_reader(content.as_bytes());
        let headers = rdr.headers().unwrap().iter().map(String::from).collect();
        let rows = rdr.records().map(Result::unwrap).collect();
        (headers, rows)
    }

    #[test]
    fn forward_pass_dictionary_lists_only_export_columns() {
        let (headers, rows) = read_forward_pass_dictionary();
        assert_eq!(headers, DICTIONARY_HEADER);
        assert!(
            rows.iter()
                .all(|row| row[6].is_empty() && row[7].is_empty()),
            "forward_passes.csv rows carry no aggregation rule"
        );

        let mut expected_rows = 0;
        let mut datasets = 0;
        for file in OUTPUT_FILES
            .iter()
            .filter(|file| file.path.starts_with("training/forward_passes/"))
        {
            datasets += 1;
            let entry = schema_entry(file.schema).expect("every file row names a schema");
            let source = (schema_entry(metadata_schema(entry))
                .expect("every metadata source is a schema")
                .schema_fn)();
            let export = (entry.schema_fn)();
            let label = file.path.strip_prefix("training/").unwrap();
            let added: Vec<&str> = export
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .filter(|name| source.field_with_name(name).is_err())
                .collect();
            let listed: Vec<&str> = rows
                .iter()
                .filter(|row| &row[0] == label)
                .map(|row| row.get(1).unwrap())
                .collect();
            assert_eq!(
                listed, added,
                "{label}: rows must be its export-only columns"
            );
            expected_rows += added.len();
        }
        assert_eq!(datasets, 46, "the export has 46 datasets");
        assert_eq!(rows.len(), expected_rows);

        let paths: Vec<&str> = rows
            .iter()
            .filter(|row| &row[0] == "forward_passes/paths")
            .map(|row| row.get(1).unwrap())
            .collect();
        assert_eq!(
            paths,
            [
                "iteration",
                "forward_pass",
                "inflow_draw_id",
                "load_draw_id",
                "ncs_draw_id"
            ]
        );
        let hydros_statistics: Vec<&str> = rows
            .iter()
            .filter(|row| &row[0] == "forward_passes/statistics/hydros")
            .map(|row| row.get(1).unwrap())
            .collect();
        assert_eq!(
            hydros_statistics,
            ["statistic", "quantile", "sample_count", "iteration"]
        );
        assert!(
            rows.iter()
                .any(|row| &row[0] == "forward_passes/violations/generic"),
            "labels keep the dataset's sub-path below training/"
        );
    }

    #[test]
    fn forward_pass_dictionary_rows_have_descriptions() {
        let (_, rows) = read_forward_pass_dictionary();
        assert!(!rows.is_empty());
        for row in &rows {
            assert!(
                !row[4].is_empty(),
                "{}.{} must carry a description",
                &row[0],
                &row[1]
            );
            if &row[1] == "iteration" {
                assert_eq!((&row[2], &row[5]), ("i32", "false"), "{}", &row[0]);
            }
        }
    }

    #[test]
    fn forward_pass_dictionary_is_byte_stable() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("training/dictionaries/forward_passes.csv");
        write_forward_pass_dictionary(tmp.path()).unwrap();
        let first = std::fs::read(&file).unwrap();
        write_forward_pass_dictionary(tmp.path()).unwrap();
        let second = std::fs::read(&file).unwrap();
        assert_eq!(first, second);
    }

    // ── bounds.parquet ────────────────────────────────────────────────────────

    #[test]
    fn bounds_parquet_roundtrip() {
        let system = make_system_1h_2stages(100.0, 500.0);
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let path = tmp.path().join("bounds.parquet");
        assert!(path.exists(), "bounds.parquet must exist");

        let batch = read_first_batch(&path);

        // 1 hydro, 2 stages, 7 bound types per stage (no max_outflow) = 14
        // plant rows, plus `make_hydro`'s 1 mirror unit group × 2 stages × 4
        // group bound types = 8 group rows -- 22 total.
        assert_eq!(
            batch.num_rows(),
            22,
            "1 hydro × 2 stages × 7 bounds + 1 group × 2 stages × 4 bounds = 22 rows"
        );

        let entity_type_col = batch
            .column_by_name("entity_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_type_col = batch
            .column_by_name("bound_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        let block_id_col = batch.column_by_name("block_id").unwrap();

        for row in 0..batch.num_rows() {
            assert!(
                block_id_col.is_null(row),
                "block_id must be null at row {row}"
            );
        }

        let storage_min_row = (0..batch.num_rows()).find(|&i| {
            entity_type_col.value(i) == OUTPUT_ENTITY_HYDRO
                && bound_type_col.value(i) == BOUND_STORAGE_MIN
        });
        assert!(
            storage_min_row.is_some(),
            "must have a storage_min row for hydro"
        );
        let row = storage_min_row.unwrap();
        assert!(
            (bound_value_col.value(row) - 100.0).abs() < f64::EPSILON,
            "storage_min must be 100.0, got {}",
            bound_value_col.value(row)
        );

        let storage_max_row = (0..batch.num_rows()).find(|&i| {
            entity_type_col.value(i) == OUTPUT_ENTITY_HYDRO
                && bound_type_col.value(i) == BOUND_STORAGE_MAX
        });
        assert!(
            storage_max_row.is_some(),
            "must have a storage_max row for hydro"
        );
        let row = storage_max_row.unwrap();
        assert!(
            (bound_value_col.value(row) - 500.0).abs() < f64::EPSILON,
            "storage_max must be 500.0, got {}",
            bound_value_col.value(row)
        );
    }

    #[test]
    fn bounds_parquet_emits_no_block_rows_when_overlay_empty() {
        let system = make_system_2h_2t_blocks(ResolvedBlockBounds::empty());
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let batch = read_first_batch(&tmp.path().join("bounds.parquet"));

        // 2 hydros x 2 stages x 7 stage-level bounds (no max_outflow) = 28,
        // plus 2 thermals x 2 stages x 2 stage-level bounds = 8, plus each
        // hydro's 1 mirror unit group x 2 stages x 4 group bounds = 16.
        let expected_rows = 2 * 2 * 7 + 2 * 2 * 2 + 2 * 2 * 4;
        assert_eq!(
            batch.num_rows(),
            expected_rows,
            "row count must equal the stage-level mapping alone"
        );

        let block_id_col = batch.column_by_name("block_id").unwrap();
        for row in 0..batch.num_rows() {
            assert!(
                block_id_col.is_null(row),
                "block_id must be null at row {row} when the overlay is empty"
            );
        }
    }

    #[test]
    fn bounds_parquet_emits_no_row_for_thermal_block_cost_override() {
        let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
            n_hydros: 2,
            n_thermals: 2,
            n_lines: 0,
            n_pumping: 0,
            n_contracts: 0,
            n_stages: 2,
            max_blocks: 3,
        });
        overlay
            .thermal_override_mut(0, 0, 1)
            .expect("cell must exist for a fixture-sized overlay")
            .cost_per_mwh = Some(123.0);
        overlay
            .thermal_override_mut(1, 1, 0)
            .expect("cell must exist for a fixture-sized overlay")
            .cost_per_mwh = Some(0.0);
        let system = make_system_2h_2t_blocks(overlay);
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let batch = read_first_batch(&tmp.path().join("bounds.parquet"));

        let expected_rows = 2 * 2 * 7 + 2 * 2 * 2 + 2 * 2 * 4;
        assert_eq!(
            batch.num_rows(),
            expected_rows,
            "a cost-only thermal override must add no row"
        );

        let block_id_col = batch.column_by_name("block_id").unwrap();
        for row in 0..batch.num_rows() {
            assert!(
                block_id_col.is_null(row),
                "block_id must be null at row {row} for a cost-only thermal override"
            );
        }
    }

    #[test]
    fn bounds_parquet_emits_per_block_override_rows() {
        let system = make_system_2h_2t_blocks(make_two_block_overrides());
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let batch = read_first_batch(&tmp.path().join("bounds.parquet"));

        let entity_type_col = batch
            .column_by_name("entity_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let entity_id_col = batch
            .column_by_name("entity_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let stage_id_col = batch
            .column_by_name("stage_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let block_id_col = batch
            .column_by_name("block_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let bound_type_col = batch
            .column_by_name("bound_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();

        let block_rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&i| !block_id_col.is_null(i))
            .collect();
        assert_eq!(
            block_rows.len(),
            2,
            "expected exactly two non-null-block_id rows"
        );

        let h2_id = system.hydros()[1].id.0;
        let t1_id = system.thermals()[0].id.0;
        let stage0_id = system.stages()[0].id;
        let stage1_id = system.stages()[1].id;

        let hydro_row = block_rows
            .iter()
            .copied()
            .find(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_HYDRO)
            .expect("must have a hydro block row");
        assert_eq!(entity_id_col.value(hydro_row), h2_id, "hydro entity_id");
        assert_eq!(stage_id_col.value(hydro_row), stage1_id, "hydro stage_id");
        assert_eq!(block_id_col.value(hydro_row), 1, "hydro block_id");
        assert_eq!(
            bound_type_col.value(hydro_row),
            BOUND_TURBINED_MAX,
            "hydro bound_type_code"
        );
        assert_eq!(
            bound_value_col.value(hydro_row).to_bits(),
            42.0_f64.to_bits(),
            "hydro bound_value"
        );

        let thermal_row = block_rows
            .iter()
            .copied()
            .find(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_THERMAL)
            .expect("must have a thermal block row");
        assert_eq!(entity_id_col.value(thermal_row), t1_id, "thermal entity_id");
        assert_eq!(
            stage_id_col.value(thermal_row),
            stage0_id,
            "thermal stage_id"
        );
        assert_eq!(block_id_col.value(thermal_row), 2, "thermal block_id");
        assert_eq!(
            bound_type_col.value(thermal_row),
            BOUND_GENERATION_MAX,
            "thermal bound_type_code"
        );
        assert_eq!(
            bound_value_col.value(thermal_row).to_bits(),
            7.0_f64.to_bits(),
            "thermal bound_value"
        );
    }

    #[test]
    fn bounds_parquet_stage_rows_unchanged_by_overlay() {
        fn read_null_block_rows(path: &std::path::Path) -> Vec<(i8, i32, i32, i8, u64)> {
            let batch = read_first_batch(path);

            let entity_type_col = batch
                .column_by_name("entity_type_code")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Int8Array>()
                .unwrap();
            let entity_id_col = batch
                .column_by_name("entity_id")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Int32Array>()
                .unwrap();
            let stage_id_col = batch
                .column_by_name("stage_id")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Int32Array>()
                .unwrap();
            let block_id_col = batch.column_by_name("block_id").unwrap();
            let bound_type_col = batch
                .column_by_name("bound_type_code")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Int8Array>()
                .unwrap();
            let bound_value_col = batch
                .column_by_name("bound_value")
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Float64Array>()
                .unwrap();

            (0..batch.num_rows())
                .filter(|&i| block_id_col.is_null(i))
                .map(|i| {
                    (
                        entity_type_col.value(i),
                        entity_id_col.value(i),
                        stage_id_col.value(i),
                        bound_type_col.value(i),
                        bound_value_col.value(i).to_bits(),
                    )
                })
                .collect()
        }

        let empty_system = make_system_2h_2t_blocks(ResolvedBlockBounds::empty());
        let tmp_empty = tempfile::tempdir().unwrap();
        write_bounds_parquet(tmp_empty.path(), &empty_system)
            .expect("write_bounds_parquet must succeed");
        let empty_rows = read_null_block_rows(&tmp_empty.path().join("bounds.parquet"));

        let overlaid_system = make_system_2h_2t_blocks(make_two_block_overrides());
        let tmp_overlaid = tempfile::tempdir().unwrap();
        write_bounds_parquet(tmp_overlaid.path(), &overlaid_system)
            .expect("write_bounds_parquet must succeed");
        let overlaid_rows = read_null_block_rows(&tmp_overlaid.path().join("bounds.parquet"));

        assert_eq!(
            empty_rows, overlaid_rows,
            "the null-block_id row subsequence must be bit-identical regardless of the overlay"
        );
    }

    #[test]
    fn bounds_parquet_emits_per_block_override_rows_for_line_pumping_contract() {
        let system = make_system_lines_pumping_contracts_blocks(
            make_line_pumping_contract_block_overrides(),
        );
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let batch = read_first_batch(&tmp.path().join("bounds.parquet"));

        let entity_type_col = batch
            .column_by_name("entity_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let entity_id_col = batch
            .column_by_name("entity_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let stage_id_col = batch
            .column_by_name("stage_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let block_id_col = batch
            .column_by_name("block_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let bound_type_col = batch
            .column_by_name("bound_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();

        let block_rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&i| !block_id_col.is_null(i))
            .collect();
        assert_eq!(
            block_rows.len(),
            4,
            "expected exactly one line row, one pumping row, and two contract rows"
        );

        let line_id = system.lines()[1].id.0;
        let pumping_id = system.pumping_stations()[0].id.0;
        let contract_id = system.contracts()[1].id.0;
        let stage0_id = system.stages()[0].id;
        let stage1_id = system.stages()[1].id;

        let line_row = block_rows
            .iter()
            .copied()
            .find(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_LINE)
            .expect("must have a line block row");
        assert_eq!(entity_id_col.value(line_row), line_id, "line entity_id");
        assert_eq!(stage_id_col.value(line_row), stage0_id, "line stage_id");
        assert_eq!(block_id_col.value(line_row), 2, "line block_id");
        assert_eq!(
            bound_type_col.value(line_row),
            BOUND_FLOW_MAX,
            "line bound_type_code"
        );
        assert_eq!(
            bound_value_col.value(line_row).to_bits(),
            123.0_f64.to_bits(),
            "line bound_value"
        );

        let pumping_row = block_rows
            .iter()
            .copied()
            .find(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_PUMPING_STATION)
            .expect("must have a pumping block row");
        assert_eq!(
            entity_id_col.value(pumping_row),
            pumping_id,
            "pumping entity_id"
        );
        assert_eq!(
            stage_id_col.value(pumping_row),
            stage1_id,
            "pumping stage_id"
        );
        assert_eq!(block_id_col.value(pumping_row), 0, "pumping block_id");
        assert_eq!(
            bound_type_col.value(pumping_row),
            BOUND_FLOW_MIN,
            "pumping bound_type_code"
        );
        assert_eq!(
            bound_value_col.value(pumping_row).to_bits(),
            11.0_f64.to_bits(),
            "pumping bound_value"
        );

        let contract_rows: Vec<usize> = block_rows
            .iter()
            .copied()
            .filter(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_CONTRACT)
            .collect();
        assert_eq!(
            contract_rows.len(),
            2,
            "expected exactly two contract block rows (min_mw and max_mw)"
        );
        for &i in &contract_rows {
            assert_eq!(entity_id_col.value(i), contract_id, "contract entity_id");
            assert_eq!(stage_id_col.value(i), stage0_id, "contract stage_id");
            assert_eq!(block_id_col.value(i), 1, "contract block_id");
        }
        let contract_min_row = contract_rows
            .iter()
            .copied()
            .find(|&i| bound_type_col.value(i) == BOUND_FLOW_MIN)
            .expect("must have a contract min_mw row");
        assert_eq!(
            bound_value_col.value(contract_min_row).to_bits(),
            5.0_f64.to_bits(),
            "contract min_mw value"
        );
        let contract_max_row = contract_rows
            .iter()
            .copied()
            .find(|&i| bound_type_col.value(i) == BOUND_FLOW_MAX)
            .expect("must have a contract max_mw row");
        assert_eq!(
            bound_value_col.value(contract_max_row).to_bits(),
            50.0_f64.to_bits(),
            "contract max_mw value"
        );
    }

    /// One hydro (id 7) declaring two unit groups with distinct declared
    /// bounds -- group id 2 (`GroupLow`, bus 2) and group id 5 (`GroupHigh`,
    /// bus 3) -- and `overlay` as the group-axis resolved override table.
    /// `SystemBuilder::build` canonically id-sorts `unit_groups`, so group id
    /// 2 always resolves to `group_pos` 0 and group id 5 to `group_pos` 1
    /// regardless of declaration order here.
    fn make_system_1h_2groups(overlay: ResolvedHydroUnitGroupBounds) -> System {
        let bus2 = make_bus(2);
        let bus3 = make_bus(3);
        let mut h1 = make_hydro(7, "Plant7", 2);
        let mut group_high = make_unit_group(5, 3, 1.0, 20.0, 2.0, 25.0);
        group_high.name = "GroupHigh".to_string();
        let mut group_low = make_unit_group(2, 2, 3.0, 15.0, 4.0, 18.0);
        group_low.name = "GroupLow".to_string();
        h1.unit_groups = vec![group_high, group_low];
        let stage0 = make_stage(0);

        let mut bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 1,
                n_thermals: 0,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 1,
            },
            &BoundsDefaults {
                hydro: hydro_stage_bounds(0.0, 100.0),
                hydro_block: hydro_block_bounds_default(),
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 100.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 500.0,
                    reverse_mw: 500.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 0.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 0.0,
                    price_per_mwh: 0.0,
                },
            },
        );
        bounds.set_group_overlay(overlay);

        SystemBuilder::new()
            .buses(vec![bus2, bus3])
            .hydros(vec![h1])
            .stages(vec![stage0])
            .bounds(bounds)
            .build()
            .expect("valid system")
    }

    /// Reads `bounds.parquet` and returns the columns this section's group
    /// tests need, downcast once.
    fn read_bounds_parquet_columns(
        path: &std::path::Path,
    ) -> (
        arrow::array::RecordBatch,
        arrow::array::Int8Array,
        arrow::array::Int32Array,
    ) {
        let batch = read_first_batch(path);

        let entity_type_col = batch
            .column_by_name("entity_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap()
            .clone();
        let entity_id_col = batch
            .column_by_name("entity_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap()
            .clone();
        (batch, entity_type_col, entity_id_col)
    }

    #[test]
    fn bounds_parquet_group_rows_report_resolved_values_with_hydro_id() {
        let system = make_system_1h_2groups(ResolvedHydroUnitGroupBounds::empty());
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let (batch, entity_type_col, entity_id_col) =
            read_bounds_parquet_columns(&tmp.path().join("bounds.parquet"));
        let hydro_id_col = batch
            .column_by_name("hydro_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let bound_type_col = batch
            .column_by_name("bound_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();

        let plant_id = system.hydros()[0].id.0;

        for row in 0..batch.num_rows() {
            if entity_type_col.value(row) == OUTPUT_ENTITY_HYDRO_UNIT_GROUP {
                assert!(
                    !hydro_id_col.is_null(row),
                    "group row {row} must carry a non-null hydro_id"
                );
                assert_eq!(
                    hydro_id_col.value(row),
                    plant_id,
                    "group row {row}'s hydro_id must be the owning plant's id"
                );
            } else {
                assert!(
                    hydro_id_col.is_null(row),
                    "plant-family row {row} (entity_type_code {}) must carry a null hydro_id",
                    entity_type_col.value(row)
                );
            }
        }

        let group_rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_HYDRO_UNIT_GROUP)
            .collect();
        assert_eq!(
            group_rows.len(),
            8,
            "2 groups x 1 stage x 4 group bound types = 8 rows"
        );

        let bound_of = |group_id: i32, bound_type: i8| -> f64 {
            let row = group_rows
                .iter()
                .copied()
                .find(|&i| {
                    entity_id_col.value(i) == group_id && bound_type_col.value(i) == bound_type
                })
                .unwrap_or_else(|| panic!("missing group {group_id} bound_type {bound_type} row"));
            bound_value_col.value(row)
        };

        // Group id 2 ("GroupLow") -- no override, so every value is declared.
        assert_eq!(bound_of(2, BOUND_TURBINED_MIN).to_bits(), 4.0_f64.to_bits());
        assert_eq!(
            bound_of(2, BOUND_TURBINED_MAX).to_bits(),
            18.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(2, BOUND_GENERATION_MIN).to_bits(),
            3.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(2, BOUND_GENERATION_MAX).to_bits(),
            15.0_f64.to_bits()
        );

        // Group id 5 ("GroupHigh") -- its own declared values, never group 2's
        // or the plant's.
        assert_eq!(bound_of(5, BOUND_TURBINED_MIN).to_bits(), 2.0_f64.to_bits());
        assert_eq!(
            bound_of(5, BOUND_TURBINED_MAX).to_bits(),
            25.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(5, BOUND_GENERATION_MIN).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(5, BOUND_GENERATION_MAX).to_bits(),
            20.0_f64.to_bits()
        );
    }

    #[test]
    fn bounds_rows_carry_study_stage_ids_after_a_pre_study_stage() {
        let system = make_system_with_pre_study_stage(
            2,
            ResolvedBlockBounds::empty(),
            ResolvedHydroUnitGroupBounds::empty(),
        );
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let (batch, entity_type_col, _) =
            read_bounds_parquet_columns(&tmp.path().join("bounds.parquet"));
        let stage_id_col = batch
            .column_by_name("stage_id")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int32Array>()
            .unwrap();
        let mut stage_ids_by_entity: std::collections::BTreeMap<
            i8,
            std::collections::BTreeSet<i32>,
        > = std::collections::BTreeMap::new();
        for row in 0..batch.num_rows() {
            stage_ids_by_entity
                .entry(entity_type_col.value(row))
                .or_default()
                .insert(stage_id_col.value(row));
        }

        assert_eq!(stage_ids_by_entity.len(), 6, "six entity families");
        for (entity_type, stage_ids) in &stage_ids_by_entity {
            assert_eq!(
                stage_ids.iter().copied().collect::<Vec<_>>(),
                vec![0, 1],
                "entity_type_code {entity_type}"
            );
        }
    }

    #[test]
    fn bounds_block_rows_follow_the_first_study_stages_block_count() {
        let mut overlay = pre_study_block_overlay();
        overlay
            .hydro_override_mut(0, 0, 2)
            .unwrap()
            .max_turbined_m3s = Some(11.0);
        overlay
            .thermal_override_mut(0, 0, 2)
            .unwrap()
            .max_generation_mw = Some(22.0);
        overlay.line_override_mut(0, 0, 2).unwrap().direct_mw = Some(33.0);
        overlay.pumping_override_mut(0, 0, 2).unwrap().max_flow_m3s = Some(44.0);
        overlay.contract_override_mut(0, 0, 2).unwrap().max_mw = Some(55.0);
        let mut group_overlay = pre_study_group_overlay();
        group_overlay
            .block_override_mut(0, 0, 0, 2)
            .unwrap()
            .max_turbined_m3s = Some(66.0);
        let system = make_system_with_pre_study_stage(2, overlay, group_overlay);
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let (batch, entity_type_col, _) =
            read_bounds_parquet_columns(&tmp.path().join("bounds.parquet"));
        let col = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow::array::Int32Array>()
                .unwrap()
                .clone()
        };
        let stage_id_col = col("stage_id");
        let block_id_col = col("block_id");
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();

        let mut block_rows: Vec<(i8, i32, i32, u64)> = (0..batch.num_rows())
            .filter(|&i| !block_id_col.is_null(i))
            .map(|i| {
                (
                    entity_type_col.value(i),
                    stage_id_col.value(i),
                    block_id_col.value(i),
                    bound_value_col.value(i).to_bits(),
                )
            })
            .collect();
        block_rows.sort_unstable();
        let mut expected: Vec<(i8, i32, i32, u64)> = [
            (OUTPUT_ENTITY_HYDRO, 11.0_f64),
            (OUTPUT_ENTITY_THERMAL, 22.0),
            (OUTPUT_ENTITY_LINE, 33.0),
            (OUTPUT_ENTITY_PUMPING_STATION, 44.0),
            (OUTPUT_ENTITY_CONTRACT, 55.0),
            (OUTPUT_ENTITY_HYDRO_UNIT_GROUP, 66.0),
        ]
        .into_iter()
        .map(|(entity_type, value)| (entity_type, 0, 2, value.to_bits()))
        .collect();
        expected.sort_unstable();

        assert_eq!(block_rows, expected);
    }

    #[test]
    fn bounds_parquet_refuses_a_bounds_table_longer_than_the_study_stages() {
        let system = make_system_with_pre_study_stage(
            3,
            ResolvedBlockBounds::empty(),
            ResolvedHydroUnitGroupBounds::empty(),
        );
        let tmp = tempfile::tempdir().unwrap();

        let err = write_bounds_parquet(tmp.path(), &system)
            .expect_err("a third bounds stage has no study stage");

        let OutputError::SerializationError { entity, message } = err else {
            panic!("expected SerializationError, got {err:?}");
        };
        assert_eq!(entity, "bounds");
        assert!(message.contains("study position 2"), "{message}");
        assert!(message.contains("2 study stages"), "{message}");
        assert!(!tmp.path().join("bounds.parquet").exists());
    }

    #[test]
    fn bounds_parquet_group_override_row_reports_resolved_not_declared_value() {
        let mut overlay = ResolvedHydroUnitGroupBounds::new(&HydroUnitGroupBoundsCountsSpec {
            groups_per_plant: &[2],
            n_stages: 1,
            max_blocks: 1,
        });
        // group_pos 0 is group id 2 (the lower id, canonical-sorted first);
        // override only its max_generation_mw.
        overlay
            .stage_override_mut(0, 0, 0)
            .expect("cell must exist for a fixture-sized overlay")
            .max_generation_mw = Some(12.0);

        let system = make_system_1h_2groups(overlay);
        let tmp = tempfile::tempdir().unwrap();

        write_bounds_parquet(tmp.path(), &system).expect("write_bounds_parquet must succeed");

        let (batch, entity_type_col, entity_id_col) =
            read_bounds_parquet_columns(&tmp.path().join("bounds.parquet"));
        let bound_type_col = batch
            .column_by_name("bound_type_code")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Int8Array>()
            .unwrap();
        let bound_value_col = batch
            .column_by_name("bound_value")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        let block_id_col = batch.column_by_name("block_id").unwrap();

        let group_rows: Vec<usize> = (0..batch.num_rows())
            .filter(|&i| entity_type_col.value(i) == OUTPUT_ENTITY_HYDRO_UNIT_GROUP)
            .collect();
        assert_eq!(
            group_rows.len(),
            8,
            "the override is stage-wide, so it still reports as a null-block_id row, \
             not an additional block row -- still 8 group rows total"
        );

        let bound_of = |group_id: i32, bound_type: i8| -> f64 {
            let row = group_rows
                .iter()
                .copied()
                .find(|&i| {
                    entity_id_col.value(i) == group_id && bound_type_col.value(i) == bound_type
                })
                .unwrap_or_else(|| panic!("missing group {group_id} bound_type {bound_type} row"));
            assert!(
                block_id_col.is_null(row),
                "a stage-wide group override must still report at the null-block_id row"
            );
            bound_value_col.value(row)
        };

        // Group 2's overridden column reports the OVERRIDE, not the declared 15.0.
        assert_eq!(
            bound_of(2, BOUND_GENERATION_MAX).to_bits(),
            12.0_f64.to_bits(),
            "group 2's max_generation_mw must report the resolved override, not its \
             declared value"
        );
        // Group 2's other three columns are untouched by the override (column
        // independence).
        assert_eq!(bound_of(2, BOUND_TURBINED_MIN).to_bits(), 4.0_f64.to_bits());
        assert_eq!(
            bound_of(2, BOUND_TURBINED_MAX).to_bits(),
            18.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(2, BOUND_GENERATION_MIN).to_bits(),
            3.0_f64.to_bits()
        );
        // Group 5 (a sibling group, never touched by group 2's override) keeps
        // every declared value.
        assert_eq!(bound_of(5, BOUND_TURBINED_MIN).to_bits(), 2.0_f64.to_bits());
        assert_eq!(
            bound_of(5, BOUND_TURBINED_MAX).to_bits(),
            25.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(5, BOUND_GENERATION_MIN).to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(
            bound_of(5, BOUND_GENERATION_MAX).to_bits(),
            20.0_f64.to_bits()
        );
    }

    #[test]
    fn bounds_hydro_id_column_has_a_description() {
        assert!(
            !description_for("bounds", "hydro_id").is_empty(),
            "hydro_id must have a description"
        );
    }

    // ── dictionary unit/description tests ────────────────────────────────────

    #[test]
    fn energy_columns_have_units() {
        assert_eq!(
            unit_for("hydros", "equivalent_productivity_mw_per_m3s"),
            "MW/(m3/s)"
        );
        assert_eq!(
            unit_for("hydros", "accumulated_productivity_mw_per_m3s"),
            "MW/(m3/s)"
        );
        assert_eq!(unit_for("hydros", "incremental_inflow_energy_mw"), "MW");
        assert_eq!(unit_for("hydros", "stored_energy_initial_mwh"), "MWh");
        assert_eq!(unit_for("hydros", "stored_energy_final_mwh"), "MWh");
    }

    fn registry_columns() -> Vec<(&'static SchemaRegistryEntry, String)> {
        OUTPUT_SCHEMAS
            .iter()
            .flat_map(|entry| {
                (entry.schema_fn)()
                    .fields()
                    .iter()
                    .map(|field| (entry, field.name().clone()))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    const ORACLE_SUFFIXES: &[(&str, &str)] = &[
        ("_mwh", "MWh"),
        ("_mw", "MW"),
        ("_hm3", "hm3"),
        ("_m3s", "m3/s"),
        ("_ms", "ms"),
        ("_percent", "%"),
        ("_cost", "$"),
    ];
    const PINNED_UNITS: &[(&str, &str, &str)] = &[
        ("buses", "spot_price", "$/MWh"),
        ("contracts", "price_per_mwh", "$/MWh"),
        ("hydros", "water_value_per_hm3", "$/hm3"),
        ("hydros", "tailrace_level_m", "m"),
        ("hydros", "net_head_m", "m"),
        ("hydros", "min_outflow_marginal_cost_per_hm3", "$/hm3"),
        ("hydros", "max_outflow_benefit_per_hm3", "$/hm3"),
        ("hydros", "min_turbined_marginal_cost_per_hm3", "$/hm3"),
        ("hydros", "max_turbined_benefit_per_hm3", "$/hm3"),
        ("hydros", "min_generation_marginal_cost_per_mwh", "$/MWh"),
        ("hydros", "max_generation_benefit_per_mwh", "$/MWh"),
        ("hydros", "min_storage_marginal_cost_per_hm3", "$/hm3"),
        ("hydros", "max_storage_benefit_per_hm3", "$/hm3"),
        ("hydros", "filling_target_marginal_cost_per_hm3", "$/hm3"),
        ("hydros", "evaporation_marginal_cost_per_hm3", "$/hm3"),
        ("thermals", "min_generation_marginal_cost_per_mwh", "$/MWh"),
        ("thermals", "max_generation_benefit_per_mwh", "$/MWh"),
        ("thermals", "anticipated_decision_benefit_per_mwh", "$/MWh"),
        ("thermals", "anticipated_committed_benefit_per_mwh", "$/MWh"),
        (
            "hydro_bus_generation",
            "min_turbined_marginal_cost_per_hm3",
            "$/hm3",
        ),
        (
            "hydro_bus_generation",
            "max_turbined_benefit_per_hm3",
            "$/hm3",
        ),
        (
            "hydro_bus_generation",
            "min_generation_marginal_cost_per_mwh",
            "$/MWh",
        ),
        (
            "hydro_bus_generation",
            "max_generation_benefit_per_mwh",
            "$/MWh",
        ),
        ("exchanges", "direct_exchange_benefit_per_mwh", "$/MWh"),
        ("exchanges", "reverse_exchange_benefit_per_mwh", "$/MWh"),
        (
            "anticipated_lanes",
            "anticipated_decision_benefit_per_mwh",
            "$/MWh",
        ),
        (
            "anticipated_in_transit",
            "committed_benefit_per_mwh",
            "$/MWh",
        ),
        ("convergence", "lower_bound", "$"),
        ("convergence", "upper_bound", "$"),
        ("convergence", "upper_bound_std", "$"),
        ("fpha_hyperplanes", "gamma_0", "MW"),
        ("fpha_hyperplanes", "gamma_v", "MW/hm3"),
        ("fpha_hyperplanes", "gamma_q", "MW/(m3/s)"),
        ("fpha_hyperplanes", "gamma_s", "MW/(m3/s)"),
        ("fpha_deviation_points", "v", "hm3"),
        ("fpha_deviation_points", "q", "m3/s"),
        ("fpha_deviation_points", "fph_exact", "MW"),
        ("fpha_deviation_points", "fpha_fitted", "MW"),
        ("fpha_deviation_points", "deviation", "MW"),
        ("bounds", "bound_value", "varies"),
        ("generic_violations", "slack_value", "varies"),
        ("generic_violations", "bound_lower_marginal_cost", "varies"),
        ("generic_violations", "bound_upper_benefit", "varies"),
        ("in_transit", "in_transit_water_value_per_hm3", "$/hm3"),
        ("generic_activation", "bound_lower", "varies"),
        ("generic_activation", "bound_upper", "varies"),
        ("fpha_active_planes", "plane_benefit_per_mwh", "$/MWh"),
        ("generic_constraint_rows", "bound_lower", "varies"),
        ("generic_constraint_rows", "bound_upper", "varies"),
        ("generic_constraint_rows", "slack_penalty", "varies"),
        ("generic_constraint_terms", "coefficient", "varies"),
        ("generic_constraint_data_reads", "value", "MW"),
        ("hydros", "equivalent_productivity_mw_per_m3s", "MW/(m3/s)"),
        ("hydros", "accumulated_productivity_mw_per_m3s", "MW/(m3/s)"),
        (
            "hydros",
            "integrated_equivalent_productivity_mw_per_m3s",
            "MW/(m3/s)",
        ),
        (
            "hydros",
            "integrated_accumulated_productivity_mw_per_m3s",
            "MW/(m3/s)",
        ),
        (
            "evaporation_models",
            "volume_slope_m3s_per_hm3",
            "(m3/s)/hm3",
        ),
    ];

    fn oracle_names(entry: &SchemaRegistryEntry) -> [&'static str; 2] {
        [entry.name, metadata_schema(entry)]
    }

    const FORWARD_PASS_IDENTITY_COLUMNS: &[&str] = &["iteration", "forward_pass"];

    const STATISTIC_IDENTITY_COLUMNS: &[&str] = &["statistic", "quantile", "sample_count"];

    const NO_UNIT_COLUMNS: &[(&str, &[&str])] = &[
        (
            "costs",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "discount_factor",
            ],
        ),
        (
            "hydros",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "hydro_id",
                "storage_binding_code",
                "operative_state_code",
            ],
        ),
        (
            "hydro_bus_generation",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "hydro_id",
                "bus_id",
            ],
        ),
        (
            "thermals",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "thermal_id",
                "is_anticipated",
                "operative_state_code",
            ],
        ),
        (
            "exchanges",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "line_id",
                "operative_state_code",
            ],
        ),
        (
            "buses",
            &["scenario_id", "stage_id", "node_id", "block_id", "bus_id"],
        ),
        (
            "pumping_stations",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "pumping_station_id",
                "operative_state_code",
            ],
        ),
        (
            "contracts",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "contract_id",
                "operative_state_code",
            ],
        ),
        (
            "non_controllables",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "non_controllable_id",
                "operative_state_code",
            ],
        ),
        (
            "inflow_lags",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "hydro_id",
                "lag_index",
            ],
        ),
        (
            "in_transit",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "hydro_id",
                "lag",
                "arrival_start_date",
                "arrival_end_date",
            ],
        ),
        (
            "transit_seed",
            &["scenario_id", "hydro_id", "start_date", "end_date"],
        ),
        (
            "generic_violations",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "constraint_id",
            ],
        ),
        (
            "generic_activation",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "constraint_id",
                "active",
            ],
        ),
        (
            "fpha_active_planes",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "hydro_id",
                "bus_id",
                "plane_id",
            ],
        ),
        (
            "cut_weights",
            &["scenario_id", "stage_id", "node_id", "slot_index", "weight"],
        ),
        ("paths", &["scenario_id", "stage_id", "node_id"]),
        ("scenario_summary", &["scenario_id", "probability"]),
        (
            "convergence",
            &[
                "iteration",
                "upper_bound_kind",
                "cuts_added",
                "cuts_removed",
                "cuts_active",
                "forward_passes",
                "lp_solves",
                "mean_rows_in_lp",
                "lazy_round_cap_hits",
            ],
        ),
        ("iteration_timing", &["iteration", "rank", "worker_id"]),
        (
            "row_selection",
            &[
                "iteration",
                "pool_id",
                "stage_id",
                "node_id",
                "cuts_in_pool",
                "cuts_active_before",
                "cuts_deactivated",
                "cuts_reactivated",
                "cuts_active_after",
                "budget_evicted",
                "active_after_budget",
                "cuts_in_lp",
            ],
        ),
        (
            "solver_iterations",
            &[
                "iteration",
                "scenario_id",
                "phase",
                "stage_id",
                "opening_index",
                "rank",
                "worker_id",
                "lp_solves",
                "lp_successes",
                "lp_retries",
                "lp_failures",
                "lp_row_violations",
                "retry_attempts",
                "basis_offered",
                "basis_consistency_failures",
                "simplex_iterations",
            ],
        ),
        (
            "retry_histogram",
            &["iteration", "phase", "stage_id", "retry_level", "count"],
        ),
        ("fixed_delivery", &["thermal_id", "start_date", "end_date"]),
        (
            "anticipated_lanes",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "thermal_id",
                "delivery_start_date",
                "delivery_end_date",
            ],
        ),
        (
            "anticipated_in_transit",
            &[
                "scenario_id",
                "stage_id",
                "node_id",
                "thermal_id",
                "delivery_start_date",
                "delivery_end_date",
            ],
        ),
        (
            "generic_constraint_rows",
            &[
                "stage_id",
                "block_id",
                "constraint_id",
                "constraint_name",
                "derived_shape",
                "slack_enabled",
                "slack_penalty_basis",
                "lower_per_solve",
                "upper_per_solve",
                "has_active_when",
            ],
        ),
        (
            "generic_constraint_terms",
            &[
                "stage_id",
                "block_id",
                "constraint_id",
                "term_index",
                "variable_kind",
                "variable",
                "variable_entity_id",
                "variable_block_id",
                "variable_bus_id",
            ],
        ),
        (
            "generic_constraint_data_reads",
            &[
                "stage_id",
                "block_id",
                "constraint_id",
                "data_kind",
                "data_entity_id",
                "data_block_id",
            ],
        ),
        (
            "bounds",
            &[
                "entity_type_code",
                "entity_id",
                "hydro_id",
                "stage_id",
                "block_id",
                "bound_type_code",
            ],
        ),
        (
            "fpha_hyperplanes",
            &["hydro_id", "stage_id", "plane_id", "kappa"],
        ),
        ("evaporation_models", &["hydro_id", "stage_id", "source"]),
        (
            "fpha_deviation_points",
            &["hydro_id", "stage_id", "relative"],
        ),
        (
            "noise_openings",
            &["stage_id", "opening_index", "entity_index", "value"],
        ),
        ("inflow_seasonal_stats", &["hydro_id", "stage_id"]),
        (
            "inflow_ar_coefficients",
            &["hydro_id", "stage_id", "lag", "coefficient"],
        ),
        (
            "inflow_annual_component",
            &["hydro_id", "stage_id", "annual_coefficient"],
        ),
        ("load_seasonal_stats", &["bus_id", "stage_id"]),
        (
            "forward_pass_paths",
            &["inflow_draw_id", "load_draw_id", "ncs_draw_id"],
        ),
        ("statistics_by_bus_thermals", &["bus_id"]),
        ("statistics_by_bus_pumping_stations", &["bus_id"]),
        ("statistics_by_bus_contracts", &["bus_id"]),
        ("statistics_by_bus_non_controllables", &["bus_id"]),
        ("forward_pass_statistics_by_bus_thermals", &["bus_id"]),
        (
            "forward_pass_statistics_by_bus_pumping_stations",
            &["bus_id"],
        ),
        ("forward_pass_statistics_by_bus_contracts", &["bus_id"]),
        (
            "forward_pass_statistics_by_bus_non_controllables",
            &["bus_id"],
        ),
    ];

    #[test]
    fn every_registry_column_has_a_classified_unit() {
        let oracle_suffix_unit = |column: &str| {
            ORACLE_SUFFIXES
                .iter()
                .find(|(suffix, _)| column.ends_with(suffix))
                .copied()
        };
        let pinned_unit = |entry: &SchemaRegistryEntry, column: &str| {
            oracle_names(entry).into_iter().find_map(|schema| {
                PINNED_UNITS
                    .iter()
                    .find(|&&(s, c, _)| s == schema && c == column)
                    .map(|&(_, _, unit)| unit)
            })
        };
        let is_no_unit = |entry: &SchemaRegistryEntry, column: &str| {
            (entry.metadata_from.is_some()
                && (FORWARD_PASS_IDENTITY_COLUMNS.contains(&column)
                    || STATISTIC_IDENTITY_COLUMNS.contains(&column)))
                || oracle_names(entry).into_iter().any(|schema| {
                    NO_UNIT_COLUMNS
                        .iter()
                        .any(|&(s, columns)| s == schema && columns.contains(&column))
                })
        };

        let columns = registry_columns();
        let mut problems: Vec<String> = Vec::new();
        let mut powered_suffixes: Vec<&str> = Vec::new();

        for (entry, column) in &columns {
            let (schema, column) = (entry.name, column.as_str());
            let pinned = pinned_unit(entry, column);
            let no_unit = is_no_unit(entry, column);
            if pinned.is_some() && no_unit {
                problems.push(format!(
                    "{schema}.{column}: both pinned and listed as no-unit"
                ));
            }
            let expected = if let Some(unit) = pinned {
                unit
            } else if no_unit {
                if let Some((suffix, _)) = oracle_suffix_unit(column) {
                    problems.push(format!(
                        "{schema}.{column}: listed as no-unit but ends in unit suffix {suffix:?}"
                    ));
                }
                ""
            } else if column.contains("_per_") {
                problems.push(format!("{schema}.{column}: unpinned `_per_` column"));
                continue;
            } else if let Some((suffix, unit)) = oracle_suffix_unit(column) {
                powered_suffixes.push(suffix);
                unit
            } else {
                problems.push(format!("{schema}.{column}: unclassified column"));
                continue;
            };
            let actual = unit_for(schema, column);
            if actual != expected {
                problems.push(format!(
                    "{schema}.{column}: unit_for returned {actual:?}, expected {expected:?}"
                ));
            }
        }

        let names_registry_column = |schema: &str, column: &str| {
            columns
                .iter()
                .any(|(entry, c)| entry.name == schema && c == column)
        };
        for &(schema, column, _) in PINNED_UNITS {
            if !names_registry_column(schema, column) {
                problems.push(format!(
                    "PINNED_UNITS row {schema}.{column} names no registry column"
                ));
            }
        }
        for &(schema, no_unit_columns) in NO_UNIT_COLUMNS {
            for &column in no_unit_columns {
                if !names_registry_column(schema, column) {
                    problems.push(format!(
                        "NO_UNIT_COLUMNS entry {schema}.{column} names no registry column"
                    ));
                }
            }
        }
        for &(suffix, _) in ORACLE_SUFFIXES {
            if !powered_suffixes.contains(&suffix) {
                problems.push(format!(
                    "oracle suffix {suffix:?} matches no plain registry column"
                ));
            }
        }

        assert!(
            problems.is_empty(),
            "{} unit classification problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn statistic_identity_columns_have_no_unit_and_a_description() {
        let statistics: Vec<&SchemaRegistryEntry> = OUTPUT_SCHEMAS
            .iter()
            .filter(|entry| (entry.schema_fn)().field_with_name("statistic").is_ok())
            .collect();
        assert!(
            !statistics.is_empty(),
            "no registry schema has a statistic column"
        );
        for entry in statistics {
            for &column in STATISTIC_IDENTITY_COLUMNS {
                assert_eq!(unit_for(entry.name, column), "", "{}.{column}", entry.name);
                assert!(
                    !description_for(entry.name, column).is_empty(),
                    "{}.{column}",
                    entry.name
                );
            }
        }
    }

    #[test]
    fn every_registry_unit_is_in_the_unit_vocabulary() {
        const UNIT_VOCABULARY: &[&str] = &[
            "",
            "MW",
            "MWh",
            "m3/s",
            "hm3",
            "$",
            "$/MWh",
            "$/hm3",
            "MW/(m3/s)",
            "MW/hm3",
            "(m3/s)/hm3",
            "%",
            "ms",
            "m",
            "varies",
        ];
        let problems: Vec<String> = registry_columns()
            .iter()
            .filter_map(|(entry, column)| {
                let unit = unit_for(entry.name, column);
                (!UNIT_VOCABULARY.contains(&unit)).then(|| {
                    format!(
                        "{}.{column}: unit {unit:?} is outside the vocabulary",
                        entry.name
                    )
                })
            })
            .collect();
        assert!(
            problems.is_empty(),
            "{} unit(s) outside the vocabulary:\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn named_units_rows_name_registry_columns() {
        let columns = registry_columns();
        let mut problems: Vec<String> = Vec::new();
        for (i, &(schema, column, _)) in NAMED_UNITS.iter().enumerate() {
            if !columns
                .iter()
                .any(|(entry, c)| entry.name == schema && c == column)
            {
                problems.push(format!(
                    "NAMED_UNITS row {schema}.{column} names no registry column"
                ));
            }
            if NAMED_UNITS[..i]
                .iter()
                .any(|&(s, c, _)| s == schema && c == column)
            {
                problems.push(format!("NAMED_UNITS row {schema}.{column} appears twice"));
            }
        }
        assert!(
            problems.is_empty(),
            "{} NAMED_UNITS problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn every_registry_column_has_a_description() {
        let problems: Vec<String> = registry_columns()
            .iter()
            .filter(|(entry, column)| description_for(entry.name, column).is_empty())
            .map(|(entry, column)| format!("{}.{column}", entry.name))
            .collect();
        assert!(
            problems.is_empty(),
            "{} registry column(s) without a description:\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn description_rows_name_registry_columns() {
        let columns = registry_columns();
        let mut problems: Vec<String> = Vec::new();
        for (i, &(schema, column, _)) in DESCRIPTIONS.iter().enumerate() {
            if !columns
                .iter()
                .any(|(entry, c)| entry.name == schema && c == column)
            {
                problems.push(format!(
                    "DESCRIPTIONS row {schema}.{column} names no registry column"
                ));
            }
            if DESCRIPTIONS[..i]
                .iter()
                .any(|&(s, c, _)| s == schema && c == column)
            {
                problems.push(format!("DESCRIPTIONS row {schema}.{column} appears twice"));
            }
        }
        for (i, &(column, _)) in SHARED_COLUMN_DESCRIPTIONS.iter().enumerate() {
            if !columns.iter().any(|(_, c)| c == column) {
                problems.push(format!(
                    "SHARED_COLUMN_DESCRIPTIONS column {column} is in no registry schema"
                ));
            }
            if SHARED_COLUMN_DESCRIPTIONS[..i]
                .iter()
                .any(|&(c, _)| c == column)
            {
                problems.push(format!(
                    "SHARED_COLUMN_DESCRIPTIONS column {column} appears twice"
                ));
            }
        }
        assert!(
            problems.is_empty(),
            "{} description table problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn every_varies_column_names_the_column_that_sets_its_unit() {
        const VARIES_COLUMNS: &[(&str, &str, &[&str])] = &[
            ("bounds", "bound_value", &["bound_type_code"]),
            ("generic_violations", "slack_value", &["constraint_id"]),
            (
                "generic_violations",
                "bound_lower_marginal_cost",
                &["constraint_id"],
            ),
            (
                "generic_violations",
                "bound_upper_benefit",
                &["constraint_id"],
            ),
            ("generic_activation", "bound_lower", &["constraint_id"]),
            ("generic_activation", "bound_upper", &["constraint_id"]),
            (
                "generic_constraint_terms",
                "coefficient",
                &["variable_kind", "constraint_id"],
            ),
            ("generic_constraint_rows", "bound_lower", &["constraint_id"]),
            ("generic_constraint_rows", "bound_upper", &["constraint_id"]),
            (
                "generic_constraint_rows",
                "slack_penalty",
                &["constraint_id"],
            ),
        ];

        let columns = registry_columns();
        let names_registry_column = |schema: &str, column: &str| {
            columns
                .iter()
                .any(|(entry, c)| entry.name == schema && c == column)
        };
        let mut problems: Vec<String> = Vec::new();
        for (entry, column) in &columns {
            if unit_for(entry.name, column) == VARIES
                && !VARIES_COLUMNS
                    .iter()
                    .any(|&(s, c, _)| oracle_names(entry).contains(&s) && c == column)
            {
                problems.push(format!(
                    "{}.{column}: unexpected `varies` column",
                    entry.name
                ));
            }
        }
        for &(schema, column, determiners) in VARIES_COLUMNS {
            if !names_registry_column(schema, column) || unit_for(schema, column) != VARIES {
                problems.push(format!(
                    "{schema}.{column}: expected a registry column with unit `varies`"
                ));
            }
            let description = description_for(schema, column);
            for &determiner in determiners {
                if !names_registry_column(schema, determiner) {
                    problems.push(format!(
                        "{schema}.{column}: {determiner} is not a column of {schema}"
                    ));
                }
                if !description.contains(determiner) {
                    problems.push(format!(
                        "{schema}.{column}: description {description:?} does not name \
                         {determiner}"
                    ));
                }
            }
        }
        assert!(
            problems.is_empty(),
            "{} `varies` problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn a_schema_specific_description_takes_precedence_over_the_shared_column_text() {
        assert_eq!(
            description_for("solver_iterations", "scenario_id"),
            "Simulation trajectory id (0-based); NULL on a training row"
        );
        assert_eq!(
            description_for("costs", "scenario_id"),
            "0-based scenario identifier"
        );
    }

    #[test]
    fn a_derived_schema_resolves_its_own_rows_then_its_source_metadata() {
        assert_eq!(
            unit_for("forward_pass_hydros", "water_value_per_hm3"),
            "$/hm3"
        );
        assert_eq!(
            description_for("forward_pass_hydros", "total_inflow_m3s"),
            description_for("hydros", "total_inflow_m3s")
        );
        assert!(!description_for("hydros", "total_inflow_m3s").is_empty());
        assert_eq!(
            description_for("forward_pass_hydros", "iteration"),
            "Training iteration (1-based) the forward pass belongs to"
        );
        assert_eq!(
            description_for("forward_pass_paths", "forward_pass"),
            "Forward-pass index within the iteration"
        );
        assert_eq!(
            description_for("forward_pass_paths", "stage_id"),
            description_for("paths", "stage_id")
        );
        assert_eq!(
            description_for("forward_pass_paths", "inflow_draw_id"),
            "Index of the inflow scenario drawn at this stage; NULL when the class is not sampled"
        );
        assert_eq!(unit_for("forward_pass_paths", "inflow_draw_id"), "");
        assert_ne!(
            description_for("convergence", "iteration"),
            description_for("forward_pass_hydros", "iteration")
        );
    }

    #[test]
    fn tailrace_columns_state_their_null_condition() {
        for column in ["tailrace_flow_m3s", "tailrace_level_m", "net_head_m"] {
            assert!(
                description_for("hydros", column).contains("computed FPHA"),
                "{column} must state when it is null"
            );
        }
    }

    #[test]
    fn hydro_bus_generation_minimum_prices_point_to_the_plant_row_when_the_cell_minimum_is_violated()
     {
        for column in [
            "min_turbined_marginal_cost_per_hm3",
            "min_generation_marginal_cost_per_mwh",
        ] {
            assert!(
                description_for("hydro_bus_generation", column).contains("plant's row of hydros"),
                "{column} must say where the violation cost of a cell minimum lives"
            );
        }
    }

    #[test]
    fn energy_columns_have_descriptions() {
        assert!(
            !description_for("hydros", "equivalent_productivity_mw_per_m3s").is_empty(),
            "equivalent_productivity_mw_per_m3s must have a description"
        );
        assert!(
            !description_for("hydros", "accumulated_productivity_mw_per_m3s").is_empty(),
            "accumulated_productivity_mw_per_m3s must have a description"
        );
        assert!(
            !description_for("hydros", "incremental_inflow_energy_mw").is_empty(),
            "incremental_inflow_energy_mw must have a description"
        );
        assert!(
            !description_for("hydros", "stored_energy_initial_mwh").is_empty(),
            "stored_energy_initial_mwh must have a description"
        );
        assert!(
            !description_for("hydros", "stored_energy_final_mwh").is_empty(),
            "stored_energy_final_mwh must have a description"
        );
    }

    #[test]
    fn hydros_total_inflow_m3s_description_states_the_total_inflow() {
        let total = description_for("hydros", "total_inflow_m3s");
        assert!(
            total.contains("Total inflow") && total.contains("Not summable over plants"),
            "hydros.total_inflow_m3s holds the total inflow of the plant, got: {total:?}"
        );
        let incremental = description_for("hydros", "incremental_inflow_m3s");
        assert!(
            incremental.starts_with("Incremental (local) inflow: the raw PAR value"),
            "hydros.incremental_inflow_m3s holds the raw PAR value, got: {incremental:?}"
        );
    }

    #[test]
    fn inflow_lags_lag_index_description_states_zero_based_order() {
        let desc = description_for("inflow_lags", "lag_index");
        assert!(
            desc.contains("0-based")
                && desc.contains("0 = most recent")
                && !desc.contains("1-based"),
            "inflow_lags.lag_index is 0-based with 0 = the most recent past period, got: {desc:?}"
        );
    }

    #[test]
    fn generic_constraint_term_and_bound_descriptions_state_the_row_contract() {
        let term_index = description_for("generic_constraint_terms", "term_index");
        assert!(
            term_index.contains("merged")
                && term_index.contains("independently of authoring order")
                && term_index.contains("stay separate terms"),
            "generic_constraint_terms.term_index must state the merged, variable-ordered \
             left-hand side, got: {term_index:?}"
        );
        let coefficient = description_for("generic_constraint_terms", "coefficient");
        assert!(
            coefficient.contains("keeps its row when it resolves to 0.0")
                && coefficient.contains("before any factor the LP applies"),
            "generic_constraint_terms.coefficient must state the zero-row and pre-factor \
             contract, got: {coefficient:?}"
        );
        for (bound, flag) in [
            ("bound_lower", "lower_per_solve"),
            ("bound_upper", "upper_per_solve"),
        ] {
            let description = description_for("generic_constraint_rows", bound);
            assert!(
                description.contains("NULL when") && description.contains(flag),
                "generic_constraint_rows.{bound} must state that it is NULL on a side \
                 evaluated per solve, got: {description:?}"
            );
        }
    }

    fn row_phrase(class: ColumnClass) -> Option<&'static str> {
        match class {
            ColumnClass::Key | ColumnClass::EveryRow => None,
            ColumnClass::Block => Some("on block rows"),
            ColumnClass::Stage => Some("on the stage row"),
            ColumnClass::Storage => {
                Some("on the stage row, and on block rows in chronological stages")
            }
            ColumnClass::ModeDependent => {
                Some("on the stage row in parallel stages, on block rows in chronological stages")
            }
        }
    }

    #[test]
    fn hydros_and_thermals_descriptions_name_their_row() {
        let phrases = [
            ColumnClass::Block,
            ColumnClass::Stage,
            ColumnClass::Storage,
            ColumnClass::ModeDependent,
        ]
        .map(|class| row_phrase(class).unwrap());
        let mut problems: Vec<String> = Vec::new();
        for (schema, table) in [
            ("hydros", HYDRO_COLUMN_CLASSES),
            ("thermals", THERMAL_COLUMN_CLASSES),
        ] {
            for &(column, class) in table {
                if class == ColumnClass::Key {
                    continue;
                }
                let description = description_for(schema, column);
                let ending = phrases.iter().copied().find(|p| description.ends_with(p));
                if ending != row_phrase(class) {
                    problems.push(format!(
                        "simulation/{schema} column {column} ({class:?}): {description:?} \
                         must end with {:?}",
                        row_phrase(class)
                    ));
                }
            }
        }
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn no_hydros_description_claims_a_repeated_or_always_present_value() {
        let problems: Vec<String> = hydros_schema()
            .fields()
            .iter()
            .filter_map(|field| {
                let description = description_for("hydros", field.name());
                ["repeated", "always populated", "(nullable)"]
                    .iter()
                    .any(|claim| description.contains(claim))
                    .then(|| format!("simulation/hydros column {}: {description:?}", field.name()))
            })
            .collect();
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn every_hydros_schema_column_has_description() {
        let schema = hydros_schema();
        for field in schema.fields() {
            let desc = description_for("hydros", field.name());
            assert!(
                !desc.is_empty(),
                "hydros column '{}' has no description in description_for",
                field.name()
            );
        }
    }

    #[test]
    fn every_hydro_bus_generation_schema_column_has_description() {
        let schema = hydro_bus_generation_schema();
        for field in schema.fields() {
            let desc = description_for("hydro_bus_generation", field.name());
            assert!(
                !desc.is_empty(),
                "hydro_bus_generation column '{}' has no description in description_for",
                field.name()
            );
        }
    }
}
