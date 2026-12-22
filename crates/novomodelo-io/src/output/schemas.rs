//! Arrow schema definitions for all Parquet output files per output-schemas spec
//! (SS5.1–5.11 and SS6.1–6.2).
//!
//! Every `*_schema()` function in this module has exactly one row in
//! [`OUTPUT_SCHEMAS`], the crate-internal registry that pairs each schema
//! constructor with its registry name and its optional `variables.csv` label.
//! [`OUTPUT_FILES`](super::file_registry::OUTPUT_FILES) owns output paths: it
//! maps every written Parquet file to the schema that backs it. The
//! axis-spelling gate test, `variables.csv` generation and that file table all
//! derive from `OUTPUT_SCHEMAS`.
//!
//! The per-scenario simulation entity schemas are cached behind a
//! process-lifetime [`LazyLock`] and returned as `Arc<Schema>`, since
//! `simulation_writer`'s `build_*_batch` functions build one per scenario;
//! `OUTPUT_SCHEMAS` still registers each one's uncached builder so the table's
//! `fn() -> Schema` entries stay uniform.

use std::sync::{Arc, LazyLock};

use arrow::datatypes::{DataType, Field, Schema};

use crate::output::statistics::{
    ANTICIPATED_IN_TRANSIT_STATISTICS, ANTICIPATED_LANES_STATISTICS, BUSES_STATISTICS, BlockRule,
    CONTRACTS_STATISTICS, COSTS_STATISTICS, ColumnRule, EXCHANGES_STATISTICS, EntityRule,
    FamilyStatistics, GENERIC_VIOLATIONS_STATISTICS, HYDRO_BUS_GENERATION_STATISTICS,
    HYDROS_STATISTICS, IN_TRANSIT_STATISTICS, NON_CONTROLLABLES_STATISTICS,
    PUMPING_STATIONS_STATISTICS, SCENARIO_SUMMARY_STATISTICS, StatisticsTree, THERMALS_STATISTICS,
    TableKind,
};

/// The `(scenario_id, stage_id, node_id)` axis prefix shared by every simulation
/// entity row and by `paths.parquet`. `scenario_id` duplicates the Hive partition
/// as a column so joins don't parse directory names, and `node_id` is the visited
/// node's declared id (the degenerate per-stage id on a chain — never gated on
/// `nodes[]`).
fn simulation_row_prefix() -> Vec<Field> {
    vec![
        Field::new("scenario_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("node_id", DataType::Int32, false),
    ]
}

/// Derives a forward-pass export schema from its simulation family schema:
/// the leading `scenario_id` is replaced by the non-null `Int32` pair
/// `(iteration, forward_pass)`, and every later field is kept unchanged.
/// Draw identity lives only in the paths table, never in a family's rows.
pub(crate) fn with_forward_pass_identity(simulation: &Schema) -> Schema {
    debug_assert_eq!(simulation.field(0).name(), "scenario_id");
    let mut fields = vec![
        Field::new("iteration", DataType::Int32, false),
        Field::new("forward_pass", DataType::Int32, false),
    ];
    fields.extend(
        simulation.fields()[1..]
            .iter()
            .map(|field| field.as_ref().clone()),
    );
    Schema::new(fields)
}

fn statistic_identity_prefix(tree: StatisticsTree) -> Vec<Field> {
    let mut fields = vec![
        Field::new("statistic", DataType::Utf8, false),
        Field::new("quantile", DataType::Float64, true),
        Field::new("sample_count", DataType::Int32, false),
    ];
    if tree == StatisticsTree::ForwardPasses {
        fields.push(Field::new("iteration", DataType::Int32, false));
    }
    fields
}

/// Derives a statistics table schema from its raw family schema: the keys and
/// accompanying columns, then the measures, each group in raw order. `block_id`
/// is nullable because the statistics stage row carries a null `block_id`, and
/// every measure is nullable because a statistic of an all-null or
/// single-scenario series is null.
pub(crate) fn with_statistic_identity(family: &FamilyStatistics, tree: StatisticsTree) -> Schema {
    let raw = (family.schema)();
    debug_assert_eq!(raw.field(0).name(), "scenario_id");
    let mut fields = statistic_identity_prefix(tree);
    let mut measures = Vec::new();
    for field in raw.fields() {
        let name = field.name().as_str();
        if name == "scenario_id"
            || name == "node_id"
            || family
                .excluded
                .iter()
                .any(|&(excluded, _)| excluded == name)
        {
            continue;
        }
        if name == "block_id" {
            fields.push(field.as_ref().clone().with_nullable(true));
        } else if family.keys.contains(&name) || family.accompanying.contains(&name) {
            fields.push(field.as_ref().clone());
        } else {
            measures.push(Field::new(name, DataType::Float64, true));
        }
    }
    fields.extend(measures);
    Schema::new(fields)
}

/// Schema of one statistics table of a family.
pub(crate) fn statistics_table_schema(
    family: &FamilyStatistics,
    kind: TableKind,
    tree: StatisticsTree,
) -> Schema {
    match kind {
        TableKind::Entity | TableKind::Summary => with_statistic_identity(family, tree),
        TableKind::ByBus | TableKind::System => {
            aggregated_statistics_schema(family, kind.key_columns(family), tree)
        }
    }
}

/// Schema of a family's `by_bus/` or `system/` statistics table: the measures
/// summed across entities, in raw order. `block_id` is nullable for the stage row.
fn aggregated_statistics_schema(
    family: &FamilyStatistics,
    keys: &[&'static str],
    tree: StatisticsTree,
) -> Schema {
    let mut fields = statistic_identity_prefix(tree);
    fields.extend(
        keys.iter()
            .map(|&key| Field::new(key, DataType::Int32, key == "block_id")),
    );
    let raw = (family.schema)();
    fields.extend(
        raw.fields()
            .iter()
            .filter(|field| {
                family
                    .rules
                    .iter()
                    .any(|rule| rule.column == field.name() && rule.entity == EntityRule::Sum)
            })
            .map(|field| Field::new(field.name(), DataType::Float64, true)),
    );
    Schema::new(fields)
}

const fn column_rule(column: &'static str, block: BlockRule, entity: EntityRule) -> ColumnRule {
    ColumnRule {
        column,
        block,
        entity,
    }
}

pub(crate) fn build_costs_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("total_cost", DataType::Float64, false),
        Field::new("immediate_cost", DataType::Float64, false),
        Field::new("future_cost", DataType::Float64, false),
        Field::new("discount_factor", DataType::Float64, false),
        Field::new("thermal_cost", DataType::Float64, false),
        Field::new("anticipated_thermal_cost", DataType::Float64, false),
        Field::new("contract_cost", DataType::Float64, false),
        Field::new("deficit_cost", DataType::Float64, false),
        Field::new("excess_cost", DataType::Float64, false),
        Field::new("storage_violation_cost", DataType::Float64, false),
        Field::new("filling_target_cost", DataType::Float64, false),
        Field::new("hydro_violation_cost", DataType::Float64, false),
        Field::new("outflow_violation_below_cost", DataType::Float64, false),
        Field::new("outflow_violation_above_cost", DataType::Float64, false),
        Field::new("turbined_violation_cost", DataType::Float64, false),
        Field::new("generation_violation_cost", DataType::Float64, false),
        Field::new("evaporation_violation_cost", DataType::Float64, false),
        Field::new("withdrawal_violation_cost", DataType::Float64, false),
        Field::new("fpha_violation_cost", DataType::Float64, false),
        Field::new("inflow_penalty_cost", DataType::Float64, false),
        Field::new("generic_violation_cost", DataType::Float64, false),
        Field::new("spillage_cost", DataType::Float64, false),
        Field::new("turbined_cost", DataType::Float64, false),
        Field::new("curtailment_cost", DataType::Float64, false),
        Field::new("exchange_cost", DataType::Float64, false),
        Field::new("pumping_cost", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

pub(crate) const COSTS_RULES: &[ColumnRule] = &[
    column_rule("total_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule(
        "immediate_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule("future_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule(
        "discount_factor",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule("thermal_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule(
        "anticipated_thermal_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule("contract_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule("deficit_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule("excess_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule(
        "storage_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "filling_target_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "hydro_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "outflow_violation_below_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "outflow_violation_above_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "turbined_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "generation_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "evaporation_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "withdrawal_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "fpha_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "inflow_penalty_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "generic_violation_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule("spillage_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule("turbined_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule(
        "curtailment_cost",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule("exchange_cost", BlockRule::Stage, EntityRule::NotAggregated),
    column_rule("pumping_cost", BlockRule::Stage, EntityRule::NotAggregated),
];

static COSTS_SCHEMA: LazyLock<Arc<Schema>> = LazyLock::new(|| Arc::new(build_costs_schema()));

/// Schema of the stage and block-level cost breakdown.
///
/// See output-schemas.md SS5.1.
pub(crate) fn costs_schema() -> Arc<Schema> {
    Arc::clone(&COSTS_SCHEMA)
}

pub(crate) fn build_hydros_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("turbined_m3s", DataType::Float64, true),
        Field::new("spillage_m3s", DataType::Float64, true),
        Field::new("outflow_m3s", DataType::Float64, true),
        Field::new("evaporation_m3s", DataType::Float64, true),
        Field::new("diverted_inflow_m3s", DataType::Float64, true),
        Field::new("diverted_outflow_m3s", DataType::Float64, true),
        Field::new("incremental_inflow_m3s", DataType::Float64, true),
        Field::new("total_inflow_m3s", DataType::Float64, true),
        Field::new("storage_initial_hm3", DataType::Float64, true),
        Field::new("storage_final_hm3", DataType::Float64, true),
        Field::new("generation_mw", DataType::Float64, true),
        Field::new("generation_mwh", DataType::Float64, true),
        Field::new(
            "equivalent_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
        Field::new(
            "accumulated_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
        Field::new("incremental_inflow_energy_mw", DataType::Float64, true),
        Field::new("stored_energy_initial_mwh", DataType::Float64, true),
        Field::new("stored_energy_final_mwh", DataType::Float64, true),
        Field::new("spillage_cost", DataType::Float64, true),
        Field::new("water_value_per_hm3", DataType::Float64, true),
        Field::new("storage_binding_code", DataType::Int8, true),
        Field::new("operative_state_code", DataType::Int8, true),
        Field::new("turbined_slack_m3s", DataType::Float64, true),
        Field::new("outflow_slack_below_m3s", DataType::Float64, true),
        Field::new("outflow_slack_above_m3s", DataType::Float64, true),
        Field::new("generation_slack_mw", DataType::Float64, true),
        Field::new("fpha_violation_mw", DataType::Float64, true),
        Field::new("storage_violation_below_hm3", DataType::Float64, true),
        Field::new("filling_target_violation_hm3", DataType::Float64, true),
        Field::new("evaporation_violation_pos_m3s", DataType::Float64, true),
        Field::new("evaporation_violation_neg_m3s", DataType::Float64, true),
        Field::new("inflow_nonnegativity_slack_m3s", DataType::Float64, true),
        Field::new(
            "water_withdrawal_violation_pos_m3s",
            DataType::Float64,
            true,
        ),
        Field::new(
            "water_withdrawal_violation_neg_m3s",
            DataType::Float64,
            true,
        ),
        Field::new(
            "integrated_equivalent_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
        Field::new(
            "integrated_accumulated_productivity_mw_per_m3s",
            DataType::Float64,
            true,
        ),
        Field::new("stored_energy_initial_mw", DataType::Float64, true),
        Field::new("stored_energy_final_mw", DataType::Float64, true),
        Field::new("tailrace_flow_m3s", DataType::Float64, true),
        Field::new("tailrace_level_m", DataType::Float64, true),
        Field::new("net_head_m", DataType::Float64, true),
        Field::new("min_outflow_marginal_cost_per_hm3", DataType::Float64, true),
        Field::new("max_outflow_benefit_per_hm3", DataType::Float64, true),
        Field::new(
            "min_turbined_marginal_cost_per_hm3",
            DataType::Float64,
            true,
        ),
        Field::new("max_turbined_benefit_per_hm3", DataType::Float64, true),
        Field::new(
            "min_generation_marginal_cost_per_mwh",
            DataType::Float64,
            true,
        ),
        Field::new("max_generation_benefit_per_mwh", DataType::Float64, true),
        Field::new("min_storage_marginal_cost_per_hm3", DataType::Float64, true),
        Field::new("max_storage_benefit_per_hm3", DataType::Float64, true),
        Field::new(
            "filling_target_marginal_cost_per_hm3",
            DataType::Float64,
            true,
        ),
        Field::new("evaporation_marginal_cost_per_hm3", DataType::Float64, true),
        Field::new("turbinable_spillage_m3s", DataType::Float64, true),
        Field::new("non_turbinable_spillage_m3s", DataType::Float64, true),
        Field::new("spillage_energy_mw", DataType::Float64, true),
        Field::new("turbinable_spillage_energy_mw", DataType::Float64, true),
        Field::new("non_turbinable_spillage_energy_mw", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

pub(crate) const HYDROS_RULES: &[ColumnRule] = &[
    column_rule(
        "turbined_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "spillage_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "outflow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "evaporation_m3s",
        BlockRule::StageElseHoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "diverted_inflow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "diverted_outflow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "incremental_inflow_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "total_inflow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "storage_initial_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "storage_final_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "generation_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("generation_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "equivalent_productivity_mw_per_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "accumulated_productivity_mw_per_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "incremental_inflow_energy_mw",
        BlockRule::Stage,
        EntityRule::Sum,
    ),
    column_rule(
        "stored_energy_initial_mwh",
        BlockRule::Stage,
        EntityRule::Sum,
    ),
    column_rule("stored_energy_final_mwh", BlockRule::Stage, EntityRule::Sum),
    column_rule("spillage_cost", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "water_value_per_hm3",
        BlockRule::StageElseHoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "turbined_slack_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "outflow_slack_below_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "outflow_slack_above_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "generation_slack_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "fpha_violation_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "storage_violation_below_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "filling_target_violation_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "evaporation_violation_pos_m3s",
        BlockRule::StageElseHoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "evaporation_violation_neg_m3s",
        BlockRule::StageElseHoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "inflow_nonnegativity_slack_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "water_withdrawal_violation_pos_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "water_withdrawal_violation_neg_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "integrated_equivalent_productivity_mw_per_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "integrated_accumulated_productivity_mw_per_m3s",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "stored_energy_initial_mw",
        BlockRule::Stage,
        EntityRule::Sum,
    ),
    column_rule("stored_energy_final_mw", BlockRule::Stage, EntityRule::Sum),
    column_rule(
        "tailrace_flow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "tailrace_level_m",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "net_head_m",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_outflow_marginal_cost_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_outflow_benefit_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_turbined_marginal_cost_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_turbined_benefit_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_generation_marginal_cost_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_generation_benefit_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_storage_marginal_cost_per_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_storage_benefit_per_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "filling_target_marginal_cost_per_hm3",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "evaporation_marginal_cost_per_hm3",
        BlockRule::StageElseHoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "turbinable_spillage_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "non_turbinable_spillage_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "spillage_energy_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "turbinable_spillage_energy_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "non_turbinable_spillage_energy_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
];

static HYDROS_SCHEMA: LazyLock<Arc<Schema>> = LazyLock::new(|| Arc::new(build_hydros_schema()));

/// Schema of the hydro plant dispatch results.
pub(crate) fn hydros_schema() -> Arc<Schema> {
    Arc::clone(&HYDROS_SCHEMA)
}

pub(crate) fn build_hydro_bus_generation_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("bus_id", DataType::Int32, false),
        Field::new("turbined_m3s", DataType::Float64, false),
        Field::new("generation_mw", DataType::Float64, false),
        Field::new("generation_mwh", DataType::Float64, false),
        Field::new(
            "min_turbined_marginal_cost_per_hm3",
            DataType::Float64,
            true,
        ),
        Field::new("max_turbined_benefit_per_hm3", DataType::Float64, true),
        Field::new(
            "min_generation_marginal_cost_per_mwh",
            DataType::Float64,
            true,
        ),
        Field::new("max_generation_benefit_per_mwh", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

pub(crate) const HYDRO_BUS_GENERATION_RULES: &[ColumnRule] = &[
    column_rule(
        "turbined_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "generation_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("generation_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "min_turbined_marginal_cost_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_turbined_benefit_per_hm3",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_generation_marginal_cost_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_generation_benefit_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
];

static HYDRO_BUS_GENERATION_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_hydro_bus_generation_schema()));

/// Schema of the per-cell hydro dispatch results.
///
/// One row per (stage, block, hydro, bus) — one LP cell.
pub(crate) fn hydro_bus_generation_schema() -> Arc<Schema> {
    Arc::clone(&HYDRO_BUS_GENERATION_SCHEMA)
}

pub(crate) fn build_thermals_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("thermal_id", DataType::Int32, false),
        Field::new("generation_mw", DataType::Float64, true),
        Field::new("generation_mwh", DataType::Float64, true),
        Field::new("generation_cost", DataType::Float64, true),
        Field::new("is_anticipated", DataType::Boolean, false),
        Field::new("anticipated_committed_mw", DataType::Float64, true),
        Field::new("anticipated_decision_mw", DataType::Float64, true),
        Field::new("operative_state_code", DataType::Int8, false),
        Field::new(
            "min_generation_marginal_cost_per_mwh",
            DataType::Float64,
            true,
        ),
        Field::new("max_generation_benefit_per_mwh", DataType::Float64, true),
        Field::new(
            "anticipated_decision_benefit_per_mwh",
            DataType::Float64,
            true,
        ),
        Field::new(
            "anticipated_committed_benefit_per_mwh",
            DataType::Float64,
            true,
        ),
    ]);
    Schema::new(fields)
}

pub(crate) const THERMALS_RULES: &[ColumnRule] = &[
    column_rule(
        "generation_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("generation_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("generation_cost", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "anticipated_committed_mw",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "anticipated_decision_mw",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "min_generation_marginal_cost_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "max_generation_benefit_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "anticipated_decision_benefit_per_mwh",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "anticipated_committed_benefit_per_mwh",
        BlockRule::Stage,
        EntityRule::NotAggregated,
    ),
];

static THERMALS_SCHEMA: LazyLock<Arc<Schema>> = LazyLock::new(|| Arc::new(build_thermals_schema()));

/// Schema of the thermal unit dispatch results.
pub(crate) fn thermals_schema() -> Arc<Schema> {
    Arc::clone(&THERMALS_SCHEMA)
}

pub(crate) fn build_exchanges_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("line_id", DataType::Int32, false),
        Field::new("direct_flow_mw", DataType::Float64, false),
        Field::new("reverse_flow_mw", DataType::Float64, false),
        Field::new("net_flow_mw", DataType::Float64, false),
        Field::new("net_flow_mwh", DataType::Float64, false),
        Field::new("losses_mw", DataType::Float64, false),
        Field::new("losses_mwh", DataType::Float64, false),
        Field::new("exchange_cost", DataType::Float64, false),
        Field::new("operative_state_code", DataType::Int8, false),
        Field::new("direct_capacity_mw", DataType::Float64, true),
        Field::new("reverse_capacity_mw", DataType::Float64, true),
        Field::new("loading_percent", DataType::Float64, true),
        Field::new("direct_exchange_benefit_per_mwh", DataType::Float64, true),
        Field::new("reverse_exchange_benefit_per_mwh", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

pub(crate) const EXCHANGES_RULES: &[ColumnRule] = &[
    column_rule(
        "direct_flow_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "reverse_flow_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "net_flow_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule("net_flow_mwh", BlockRule::Sum, EntityRule::NotAggregated),
    column_rule("losses_mw", BlockRule::HoursWeightedMean, EntityRule::Sum),
    column_rule("losses_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("exchange_cost", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "direct_capacity_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "reverse_capacity_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "loading_percent",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "direct_exchange_benefit_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "reverse_exchange_benefit_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
];

static EXCHANGES_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_exchanges_schema()));

/// Schema of the transmission line flow results.
///
/// See output-schemas.md SS5.4.
pub(crate) fn exchanges_schema() -> Arc<Schema> {
    Arc::clone(&EXCHANGES_SCHEMA)
}

pub(crate) fn build_buses_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("bus_id", DataType::Int32, false),
        Field::new("load_mw", DataType::Float64, false),
        Field::new("load_mwh", DataType::Float64, false),
        Field::new("deficit_mw", DataType::Float64, false),
        Field::new("deficit_mwh", DataType::Float64, false),
        Field::new("excess_mw", DataType::Float64, false),
        Field::new("excess_mwh", DataType::Float64, false),
        Field::new("spot_price", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

pub(crate) const BUSES_RULES: &[ColumnRule] = &[
    column_rule("load_mw", BlockRule::HoursWeightedMean, EntityRule::Sum),
    column_rule("load_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("deficit_mw", BlockRule::HoursWeightedMean, EntityRule::Sum),
    column_rule("deficit_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("excess_mw", BlockRule::HoursWeightedMean, EntityRule::Sum),
    column_rule("excess_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "spot_price",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
];

static BUSES_SCHEMA: LazyLock<Arc<Schema>> = LazyLock::new(|| Arc::new(build_buses_schema()));

/// Schema of the bus load balance results.
///
/// See output-schemas.md SS5.5.
pub(crate) fn buses_schema() -> Arc<Schema> {
    Arc::clone(&BUSES_SCHEMA)
}

pub(crate) fn build_pumping_stations_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("pumping_station_id", DataType::Int32, false),
        Field::new("pumped_flow_m3s", DataType::Float64, false),
        Field::new("pumped_volume_hm3", DataType::Float64, false),
        Field::new("power_consumption_mw", DataType::Float64, false),
        Field::new("energy_consumption_mwh", DataType::Float64, false),
        Field::new("pumping_cost", DataType::Float64, false),
        Field::new("operative_state_code", DataType::Int8, false),
    ]);
    Schema::new(fields)
}

pub(crate) const PUMPING_STATIONS_RULES: &[ColumnRule] = &[
    column_rule(
        "pumped_flow_m3s",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "pumped_volume_hm3",
        BlockRule::Sum,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "power_consumption_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("energy_consumption_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("pumping_cost", BlockRule::Sum, EntityRule::Sum),
];

static PUMPING_STATIONS_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_pumping_stations_schema()));

/// Schema of the pumping station results.
///
/// See output-schemas.md SS5.6.
pub(crate) fn pumping_stations_schema() -> Arc<Schema> {
    Arc::clone(&PUMPING_STATIONS_SCHEMA)
}

pub(crate) fn build_contracts_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("contract_id", DataType::Int32, false),
        Field::new("power_mw", DataType::Float64, false),
        Field::new("energy_mwh", DataType::Float64, false),
        Field::new("price_per_mwh", DataType::Float64, false),
        Field::new("total_cost", DataType::Float64, false),
        Field::new("operative_state_code", DataType::Int8, false),
    ]);
    Schema::new(fields)
}

pub(crate) const CONTRACTS_RULES: &[ColumnRule] = &[
    column_rule("power_mw", BlockRule::HoursWeightedMean, EntityRule::Sum),
    column_rule("energy_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "price_per_mwh",
        BlockRule::HoursWeightedMean,
        EntityRule::NotAggregated,
    ),
    column_rule("total_cost", BlockRule::Sum, EntityRule::Sum),
];

static CONTRACTS_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_contracts_schema()));

/// Schema of the energy contract results.
///
/// See output-schemas.md SS5.7.
pub(crate) fn contracts_schema() -> Arc<Schema> {
    Arc::clone(&CONTRACTS_SCHEMA)
}

pub(crate) fn build_non_controllables_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("non_controllable_id", DataType::Int32, false),
        Field::new("generation_mw", DataType::Float64, false),
        Field::new("generation_mwh", DataType::Float64, false),
        Field::new("available_mw", DataType::Float64, false),
        Field::new("curtailment_mw", DataType::Float64, false),
        Field::new("curtailment_mwh", DataType::Float64, false),
        Field::new("curtailment_cost", DataType::Float64, false),
        Field::new("operative_state_code", DataType::Int8, false),
    ]);
    Schema::new(fields)
}

pub(crate) const NON_CONTROLLABLES_RULES: &[ColumnRule] = &[
    column_rule(
        "generation_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("generation_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule(
        "available_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule(
        "curtailment_mw",
        BlockRule::HoursWeightedMean,
        EntityRule::Sum,
    ),
    column_rule("curtailment_mwh", BlockRule::Sum, EntityRule::Sum),
    column_rule("curtailment_cost", BlockRule::Sum, EntityRule::Sum),
];

static NON_CONTROLLABLES_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_non_controllables_schema()));

/// Schema of the non-controllable source results.
///
/// See output-schemas.md SS5.8.
pub(crate) fn non_controllables_schema() -> Arc<Schema> {
    Arc::clone(&NON_CONTROLLABLES_SCHEMA)
}

fn build_inflow_lags_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("lag_index", DataType::Int32, false),
        Field::new("inflow_m3s", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

static INFLOW_LAGS_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_inflow_lags_schema()));

/// Schema of the autoregressive inflow state variables.
///
/// See output-schemas.md SS5.10.
pub(crate) fn inflow_lags_schema() -> Arc<Schema> {
    Arc::clone(&INFLOW_LAGS_SCHEMA)
}

pub(crate) fn build_in_transit_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("lag", DataType::Int32, false),
        Field::new("in_transit_volume_hm3", DataType::Float64, false),
        Field::new("delayed_arrival_hm3", DataType::Float64, false),
        Field::new("arrival_start_date", DataType::Date32, true),
        Field::new("arrival_end_date", DataType::Date32, true),
        Field::new("in_transit_water_value_per_hm3", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

pub(crate) const IN_TRANSIT_RULES: &[ColumnRule] = &[
    column_rule(
        "in_transit_volume_hm3",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "delayed_arrival_hm3",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "in_transit_water_value_per_hm3",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
];

static IN_TRANSIT_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_in_transit_schema()));

/// Schema of the travel-time in-transit water volumes.
///
/// One row per (stage, downstream plant, maturity lag). Written only when the
/// system declares a travel-time arc.
pub(crate) fn in_transit_schema() -> Arc<Schema> {
    Arc::clone(&IN_TRANSIT_SCHEMA)
}

fn build_transit_seed_schema() -> Schema {
    Schema::new(vec![
        Field::new("scenario_id", DataType::Int32, false),
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("start_date", DataType::Date32, false),
        Field::new("end_date", DataType::Date32, false),
        Field::new("value_m3s", DataType::Float64, false),
    ])
}

static TRANSIT_SEED_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_transit_seed_schema()));

/// Schema of the rolling release-window seed for a continuing run's own
/// upstream-release input.
///
/// Scenario-level: unlike every other simulation partition, a window's own
/// `[start_date, end_date)` span anchors the row, not a stage/node index, so
/// this schema carries `scenario_id` alone (no `stage_id`/`node_id`). Written
/// only when the system declares a travel-time arc.
pub(crate) fn transit_seed_schema() -> Arc<Schema> {
    Arc::clone(&TRANSIT_SEED_SCHEMA)
}

/// Schema of the run-level echo of declared fixed post-horizon commitment
/// windows.
///
/// One row per anticipated plant × fixed window, carrying the window's real
/// delivery dates (`start_date`/`end_date` as `Date32`) and its committed
/// `value_mw`. Unpartitioned and axis-free: the values are scenario- and
/// stage-independent constants, so there is no `simulation_row_prefix`. No cost
/// or energy column — a fixed commitment is never booked (the fuel was charged
/// at the revision that decided it) — and no source marker, since the file's
/// existence is the marker.
pub(crate) fn fixed_delivery_schema() -> Schema {
    Schema::new(vec![
        Field::new("thermal_id", DataType::Int32, false),
        Field::new("start_date", DataType::Date32, false),
        Field::new("end_date", DataType::Date32, false),
        Field::new("value_mw", DataType::Float64, false),
    ])
}

pub(crate) fn build_anticipated_lanes_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("thermal_id", DataType::Int32, false),
        Field::new("deposited_decision_mw", DataType::Float64, false),
        Field::new("carried_committed_mw", DataType::Float64, false),
        Field::new("delivery_start_date", DataType::Date32, false),
        Field::new("delivery_end_date", DataType::Date32, false),
        Field::new(
            "anticipated_decision_benefit_per_mwh",
            DataType::Float64,
            true,
        ),
    ]);
    Schema::new(fields)
}

pub(crate) const ANTICIPATED_LANES_RULES: &[ColumnRule] = &[
    column_rule(
        "deposited_decision_mw",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "carried_committed_mw",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "anticipated_decision_benefit_per_mwh",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
];

static ANTICIPATED_LANES_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_anticipated_lanes_schema()));

/// Schema of the post-horizon commitment lane results, keyed
/// `(thermal_id, delivery_start_date)`.
///
/// One row per resolved post-study commitment lane per terminal scenario,
/// written only when the system declares `post_study_stages`.
pub(crate) fn anticipated_lanes_schema() -> Arc<Schema> {
    Arc::clone(&ANTICIPATED_LANES_SCHEMA)
}

pub(crate) fn build_anticipated_in_transit_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("thermal_id", DataType::Int32, false),
        Field::new("delivery_start_date", DataType::Date32, false),
        Field::new("delivery_end_date", DataType::Date32, false),
        Field::new("committed_mw", DataType::Float64, false),
        Field::new("committed_benefit_per_mwh", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

pub(crate) const ANTICIPATED_IN_TRANSIT_RULES: &[ColumnRule] = &[
    column_rule(
        "committed_mw",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "committed_benefit_per_mwh",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
];

static ANTICIPATED_IN_TRANSIT_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_anticipated_in_transit_schema()));

/// Schema of the anticipated commitments in transit.
///
/// One row per stage, thermal and delivery stage for a commitment decided in an
/// earlier stage and not yet delivered, deliveries after the study included.
pub(crate) fn anticipated_in_transit_schema() -> Arc<Schema> {
    Arc::clone(&ANTICIPATED_IN_TRANSIT_SCHEMA)
}

pub(crate) fn build_generic_violations_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("constraint_id", DataType::Int32, false),
        Field::new("slack_value", DataType::Float64, false),
        Field::new("slack_cost", DataType::Float64, false),
        Field::new("bound_lower_marginal_cost", DataType::Float64, true),
        Field::new("bound_upper_benefit", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

pub(crate) const GENERIC_VIOLATIONS_RULES: &[ColumnRule] = &[
    column_rule(
        "slack_value",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule("slack_cost", BlockRule::Sum, EntityRule::NotAggregated),
    column_rule(
        "bound_lower_marginal_cost",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
    column_rule(
        "bound_upper_benefit",
        BlockRule::NotAggregated,
        EntityRule::NotAggregated,
    ),
];

static GENERIC_VIOLATIONS_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_generic_violations_schema()));

/// Schema of the generic constraint violations.
///
/// See output-schemas.md SS5.11.
pub(crate) fn generic_violations_schema() -> Arc<Schema> {
    Arc::clone(&GENERIC_VIOLATIONS_SCHEMA)
}

fn build_generic_activation_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, true),
        Field::new("constraint_id", DataType::Int32, false),
        Field::new("active", DataType::Boolean, false),
        Field::new("bound_lower", DataType::Float64, true),
        Field::new("bound_upper", DataType::Float64, true),
    ]);
    Schema::new(fields)
}

static GENERIC_ACTIVATION_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_generic_activation_schema()));

/// Schema of the per-scenario generic constraint activation, keyed
/// `(stage, block, constraint)`.
///
/// Row invariant:
/// - one row per `(stage, block, constraint)` for every generic constraint row
///   whose bounds the solve writes: the constraint has `active_when`, or one of
///   its bounds reads scenario data;
/// - a constraint with neither a condition nor a scenario-dependent bound has
///   no row;
/// - `block_id` is null on a row that holds for every block of the stage;
/// - `active` is `false` where `active_when` does not hold, and both bounds are
///   then null;
/// - on an active row, a bound is null where the row has no such side.
pub(crate) fn generic_activation_schema() -> Arc<Schema> {
    Arc::clone(&GENERIC_ACTIVATION_SCHEMA)
}

fn build_fpha_active_planes_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("block_id", DataType::Int32, false),
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("bus_id", DataType::Int32, false),
        Field::new("plane_id", DataType::Int32, false),
        Field::new("plane_benefit_per_mwh", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

static FPHA_ACTIVE_PLANES_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_fpha_active_planes_schema()));

/// Schema of the per-scenario prices of the production-function planes, one row
/// per plane whose price differs from zero.
pub(crate) fn fpha_active_planes_schema() -> Arc<Schema> {
    Arc::clone(&FPHA_ACTIVE_PLANES_SCHEMA)
}

fn build_row_weights_schema() -> Schema {
    let mut fields = simulation_row_prefix();
    fields.extend([
        Field::new("slot_index", DataType::Int32, false),
        Field::new("weight", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

static ROW_WEIGHTS_SCHEMA: LazyLock<Arc<Schema>> =
    LazyLock::new(|| Arc::new(build_row_weights_schema()));

/// Schema of the per-scenario weights of the future-cost function's pieces, one
/// row per piece in the stage LP, in LP row order.
pub(crate) fn row_weights_schema() -> Arc<Schema> {
    Arc::clone(&ROW_WEIGHTS_SCHEMA)
}

/// Schema of the per-scenario node-path trace.
///
/// Run-level and unpartitioned (never Hive-partitioned): exactly the
/// `(scenario_id, stage_id, node_id)` axis prefix, all non-null `Int32`. Joins to
/// any entity file on `(scenario_id, stage_id)`.
pub(crate) fn paths_schema() -> Schema {
    Schema::new(simulation_row_prefix())
}

/// Schema of the run-level, unpartitioned per-scenario summary.
///
/// `scenario_id` is the non-null `Int32` join key shared with every entity file
/// and `paths.parquet` (the `simulation_row_prefix` convention); a wider type
/// here would break the join on the primary key. `probability` is populated only
/// under a declared census (the per-scenario leaf-path weight) and is NULL on
/// every row under sampled selection.
pub(crate) fn scenario_summary_schema() -> Schema {
    Schema::new(vec![
        Field::new("scenario_id", DataType::Int32, false),
        Field::new("probability", DataType::Float64, true),
        Field::new("discounted_immediate_cost", DataType::Float64, false),
    ])
}

pub(crate) const SCENARIO_SUMMARY_RULES: &[ColumnRule] = &[column_rule(
    "discounted_immediate_cost",
    BlockRule::NotAggregated,
    EntityRule::NotAggregated,
)];

/// Schema of the per-iteration forward-pass path table; a draw index is NULL
/// when its class is not sampled.
pub(crate) fn forward_pass_paths_schema() -> Schema {
    let mut fields: Vec<Field> = with_forward_pass_identity(&paths_schema())
        .fields()
        .iter()
        .map(|field| field.as_ref().clone())
        .collect();
    fields.extend([
        Field::new("inflow_draw_id", DataType::Int32, true),
        Field::new("load_draw_id", DataType::Int32, true),
        Field::new("ncs_draw_id", DataType::Int32, true),
    ]);
    Schema::new(fields)
}

/// Schema of the per-iteration forward-pass summary table, one row per pass.
pub(crate) fn forward_pass_summary_schema() -> Schema {
    with_forward_pass_identity(&scenario_summary_schema())
}

/// Schema of the iteration-level convergence log, one row per `iteration`.
///
/// `gap_percent` is `100·(upper_bound − lower_bound) / max(1, |lower_bound|)`,
/// unclamped: negative when the lower bound exceeds the upper.
/// `upper_bound_std` is null under an exact bound and `gap_percent` where the
/// gap is undefined (a lower bound at or below zero); every other column is
/// non-null. See output-schemas.md SS6.1.
pub(crate) fn convergence_schema() -> Schema {
    Schema::new(vec![
        Field::new("iteration", DataType::Int32, false),
        Field::new("lower_bound", DataType::Float64, false),
        Field::new("upper_bound", DataType::Float64, false),
        Field::new("upper_bound_std", DataType::Float64, true),
        Field::new("upper_bound_kind", DataType::Utf8, false),
        Field::new("gap_percent", DataType::Float64, true),
        Field::new("cuts_added", DataType::Int32, false),
        Field::new("cuts_removed", DataType::Int32, false),
        Field::new("cuts_active", DataType::Int64, false),
        Field::new("time_forward_ms", DataType::Int64, false),
        Field::new("time_backward_ms", DataType::Int64, false),
        Field::new("time_total_ms", DataType::Int64, false),
        Field::new("forward_passes", DataType::Int32, false),
        Field::new("lp_solves", DataType::Int64, false),
        Field::new("mean_rows_in_lp", DataType::Float64, false),
        Field::new("lazy_round_cap_hits", DataType::Int64, false),
    ])
}

/// Schema of the per-iteration timing breakdown.
///
/// Row semantics: one row per `(iteration, rank)` for rank-only sequential values
/// (`worker_id = NULL`), and one row per `(iteration, rank, worker_id)` for
/// per-worker parallel-region values. `SUM(col) GROUP BY iteration` recovers the
/// single-row-per-iteration value for each timing column.
///
/// Only the top-level non-overlapping phases (`forward_wall_ms`,
/// `backward_wall_ms`, `cut_selection_ms`, `mpi_allreduce_ms`, `lower_bound_ms`)
/// and `overhead_ms` are addends of the iteration total; the `*_setup_ms`,
/// `*_load_imbalance_ms`, `*_scheduling_overhead_ms`, `cut_sync_ms`,
/// `state_exchange_ms`, `cut_batch_build_ms`, and `lazy_scoring_ms` columns are
/// sub-components nested under a pass, not top-level addends.
pub(crate) fn iteration_timing_schema() -> Schema {
    Schema::new(vec![
        Field::new("iteration", DataType::Int32, false),
        Field::new("rank", DataType::Int32, true),
        Field::new("worker_id", DataType::Int32, true),
        Field::new("forward_wall_ms", DataType::Int64, false),
        Field::new("backward_wall_ms", DataType::Int64, false),
        Field::new("cut_selection_ms", DataType::Int64, false),
        Field::new("mpi_allreduce_ms", DataType::Int64, false),
        Field::new("cut_sync_ms", DataType::Int64, false),
        Field::new("lower_bound_ms", DataType::Int64, false),
        Field::new("state_exchange_ms", DataType::Int64, false),
        Field::new("cut_batch_build_ms", DataType::Int64, false),
        Field::new("bwd_setup_ms", DataType::Int64, false),
        Field::new("bwd_load_imbalance_ms", DataType::Int64, false),
        Field::new("bwd_scheduling_overhead_ms", DataType::Int64, false),
        Field::new("fwd_setup_ms", DataType::Int64, false),
        Field::new("fwd_load_imbalance_ms", DataType::Int64, false),
        Field::new("fwd_scheduling_overhead_ms", DataType::Int64, false),
        Field::new("overhead_ms", DataType::Int64, false),
        Field::new("lazy_scoring_ms", DataType::Int64, false),
    ])
}

/// Schema of the per-iteration, per-phase solver statistics for diagnosing LP
/// conditioning and retry behavior.
///
/// One row per (iteration, phase, `stage_id`, `opening_index`) tuple for backward
/// rows; forward and `lower_bound` rows carry `opening_index = NULL`, and
/// `lower_bound` rows also carry `stage_id = NULL` (no stage). A training row
/// fills `iteration` (and leaves `scenario_id = NULL`); a simulation row fills
/// `scenario_id` (and leaves `iteration = NULL`). The nullable `rank` and
/// `worker_id` columns are `NULL` for rank-aggregated rows and otherwise carry
/// the producing rank and worker index.
pub(crate) fn solver_iterations_schema() -> Schema {
    Schema::new(vec![
        Field::new("iteration", DataType::Int32, true),
        Field::new("scenario_id", DataType::Int32, true),
        Field::new("phase", DataType::Utf8, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new("opening_index", DataType::Int32, true),
        Field::new("rank", DataType::Int32, true),
        Field::new("worker_id", DataType::Int32, true),
        Field::new("lp_solves", DataType::UInt32, false),
        Field::new("lp_successes", DataType::UInt32, false),
        Field::new("lp_retries", DataType::UInt32, false),
        Field::new("lp_failures", DataType::UInt32, false),
        Field::new("lp_row_violations", DataType::UInt32, false),
        Field::new("retry_attempts", DataType::UInt32, false),
        Field::new("basis_offered", DataType::UInt32, false),
        Field::new("basis_consistency_failures", DataType::UInt32, false),
        Field::new("simplex_iterations", DataType::UInt64, false),
        Field::new("solve_time_ms", DataType::Float64, false),
        Field::new("load_model_time_ms", DataType::Float64, false),
        Field::new("set_bounds_time_ms", DataType::Float64, false),
        Field::new("basis_set_time_ms", DataType::Float64, false),
    ])
}

/// Schema of the per-level retry success counts for training and simulation
/// rows, normalized from the solver iterations table.
///
/// Sparse: one row per (iteration, phase, `stage_id`, `retry_level`) tuple where
/// `count > 0`. `stage_id` is `NULL` for the forward, `lower_bound`, and
/// simulation rows that carry no per-stage attribution.
pub(crate) fn retry_histogram_schema() -> Schema {
    Schema::new(vec![
        Field::new("iteration", DataType::UInt32, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new("retry_level", DataType::UInt32, false),
        Field::new("count", DataType::UInt64, false),
    ])
}

/// Schema of the per-pool row-selection statistics.
///
/// One row per (`iteration`, `pool_id`) pair, in ascending `iteration` then
/// `pool_id`. A nullable column is null where the step it reports did not run
/// on the pool: `node_id` when several nodes share the pool,
/// `cuts_deactivated`, `cuts_reactivated` and `selection_time_ms` when no
/// selection pass ran, `budget_evicted` and `active_after_budget` when
/// `max_active_per_stage` was not applied, and `cuts_in_lp` under a lazy method.
pub(crate) fn row_selection_schema() -> Schema {
    Schema::new(vec![
        Field::new("iteration", DataType::Int32, false),
        Field::new("pool_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("node_id", DataType::Int32, true),
        Field::new("cuts_in_pool", DataType::Int32, false),
        Field::new("cuts_active_before", DataType::Int32, false),
        Field::new("cuts_deactivated", DataType::Int32, true),
        Field::new("cuts_reactivated", DataType::Int32, true),
        Field::new("cuts_active_after", DataType::Int32, false),
        Field::new("selection_time_ms", DataType::Float64, true),
        Field::new("budget_evicted", DataType::Int32, true),
        Field::new("active_after_budget", DataType::Int32, true),
        Field::new("cuts_in_lp", DataType::Int32, true),
    ])
}

fn generic_constraint_key_fields() -> Vec<Field> {
    vec![
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("constraint_id", DataType::Int32, false),
    ]
}

/// Schema of the generic-constraint LP rows — one row per `(constraint, stage, block)`.
///
/// `bound_lower`/`bound_upper` are the resolved interval endpoints (min before max), each
/// `None` where the row has no such side or the side is evaluated per solve
/// (`lower_per_solve`/`upper_per_solve` tell which); `derived_shape` labels the shape of the
/// sides the row carries. `slack_penalty`/`slack_penalty_basis` are `None` when slack is off.
pub(crate) fn generic_constraint_rows_schema() -> Schema {
    let mut fields = generic_constraint_key_fields();
    fields.extend([
        Field::new("constraint_name", DataType::Utf8, false),
        Field::new("bound_lower", DataType::Float64, true),
        Field::new("bound_upper", DataType::Float64, true),
        Field::new("derived_shape", DataType::Utf8, false),
        Field::new("slack_enabled", DataType::Boolean, false),
        Field::new("slack_penalty", DataType::Float64, true),
        Field::new("slack_penalty_basis", DataType::Utf8, true),
        Field::new("lower_per_solve", DataType::Boolean, false),
        Field::new("upper_per_solve", DataType::Boolean, false),
        Field::new("has_active_when", DataType::Boolean, false),
    ]);
    Schema::new(fields)
}

/// Schema of the generic-constraint terms — one row per term of an LP row.
///
/// `variable_block_id`/`variable_bus_id` are `None` when the variable names no block or bus.
pub(crate) fn generic_constraint_terms_schema() -> Schema {
    let mut fields = generic_constraint_key_fields();
    fields.extend([
        Field::new("term_index", DataType::Int32, false),
        Field::new("variable_kind", DataType::Utf8, false),
        Field::new("variable", DataType::Utf8, false),
        Field::new("variable_entity_id", DataType::Int32, false),
        Field::new("variable_block_id", DataType::Int32, true),
        Field::new("variable_bus_id", DataType::Int32, true),
        Field::new("coefficient", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

/// Schema of the generic-constraint data reads — one row per value an LP row reads as data.
///
/// `data_block_id` is `None` when the read names no block.
pub(crate) fn generic_constraint_data_reads_schema() -> Schema {
    let mut fields = generic_constraint_key_fields();
    fields.extend([
        Field::new("data_kind", DataType::Utf8, false),
        Field::new("data_entity_id", DataType::Int32, false),
        Field::new("data_block_id", DataType::Int32, true),
        Field::new("value", DataType::Float64, false),
    ]);
    Schema::new(fields)
}

/// Schema of the fitted FPHA hyperplane coefficients, mirroring the
/// `system/fpha_hyperplanes.parquet` input schema.
pub(crate) fn fpha_hyperplanes_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new("plane_id", DataType::Int32, false),
        Field::new("gamma_0", DataType::Float64, false),
        Field::new("gamma_v", DataType::Float64, false),
        Field::new("gamma_q", DataType::Float64, false),
        Field::new("gamma_s", DataType::Float64, false),
        Field::new("kappa", DataType::Float64, true),
        Field::new("valid_v_min_hm3", DataType::Float64, true),
        Field::new("valid_v_max_hm3", DataType::Float64, true),
        Field::new("valid_q_max_m3s", DataType::Float64, true),
    ])
}

/// Schema of the per-hydro evaporation model coefficients.
pub(crate) fn evaporation_models_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new("intercept_m3s", DataType::Float64, false),
        Field::new("volume_slope_m3s_per_hm3", DataType::Float64, false),
        Field::new("reference_volume_hm3", DataType::Float64, false),
        Field::new("source", DataType::Utf8, false),
    ])
}

/// Schema of the per-(hydro, stage) FPHA fit deviation diagnostics.
pub(crate) fn fpha_deviation_points_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, true),
        Field::new("v", DataType::Float64, false),
        Field::new("q", DataType::Float64, false),
        Field::new("fph_exact", DataType::Float64, false),
        Field::new("fpha_fitted", DataType::Float64, false),
        Field::new("deviation", DataType::Float64, false),
        Field::new("relative", DataType::Float64, false),
    ])
}

/// Schema of the per-(stage, opening, entity) noise realizations.
pub(crate) fn noise_openings_schema() -> Schema {
    Schema::new(vec![
        Field::new("stage_id", DataType::Int32, false),
        Field::new("opening_index", DataType::UInt32, false),
        Field::new("entity_index", DataType::UInt32, false),
        Field::new("value", DataType::Float64, false),
    ])
}

/// Schema of the fitted per-(hydro, stage) seasonal inflow statistics.
pub(crate) fn inflow_seasonal_stats_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("mean_m3s", DataType::Float64, false),
        Field::new("std_m3s", DataType::Float64, false),
    ])
}

/// Schema of the fitted per-(hydro, stage, lag) AR coefficients.
pub(crate) fn inflow_ar_coefficients_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("lag", DataType::Int32, false),
        Field::new("coefficient", DataType::Float64, false),
    ])
}

/// Schema of the fitted per-(hydro, stage) annual inflow component.
pub(crate) fn inflow_annual_component_schema() -> Schema {
    Schema::new(vec![
        Field::new("hydro_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("annual_coefficient", DataType::Float64, false),
        Field::new("annual_mean_m3s", DataType::Float64, false),
        Field::new("annual_std_m3s", DataType::Float64, false),
    ])
}

/// Schema of the fitted per-(bus, stage) seasonal load statistics.
pub(crate) fn load_seasonal_stats_schema() -> Schema {
    Schema::new(vec![
        Field::new("bus_id", DataType::Int32, false),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("mean_mw", DataType::Float64, false),
        Field::new("std_mw", DataType::Float64, false),
    ])
}

/// Schema of the per-entity, per-stage resolved bound values.
pub(crate) fn bounds_schema() -> Schema {
    Schema::new(vec![
        Field::new("entity_type_code", DataType::Int8, false),
        Field::new("entity_id", DataType::Int32, false),
        Field::new("hydro_id", DataType::Int32, true),
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
        Field::new("bound_type_code", DataType::Int8, false),
        Field::new("bound_value", DataType::Float64, false),
    ])
}

/// One row of the crate-internal registry of every output-schema function: a
/// schema's constructor paired with its registry name and its optional
/// `training/dictionaries/variables.csv` grouping label. Output paths live in
/// [`OUTPUT_FILES`](super::file_registry::OUTPUT_FILES), whose rows name their
/// backing schema by `name`.
pub(crate) struct SchemaRegistryEntry {
    /// Registry name, unique across rows; keys per-column metadata such as
    /// units.
    pub(crate) name: &'static str,
    /// `file` column label in `variables.csv`, or `None` when this schema is
    /// not enumerated there.
    pub(crate) csv_label: Option<&'static str>,
    /// Registry name of the schema whose column units and descriptions this
    /// row reuses, or `None` when it carries its own.
    pub(crate) metadata_from: Option<&'static str>,
    /// The schema constructor itself.
    pub(crate) schema_fn: fn() -> Schema,
}

/// The single owner of the output-schema family: every `*_schema()` function
/// in this module appears here exactly once, with its registry name and its
/// optional `variables.csv` label. The gate test
/// `one_spelling_per_axis_across_every_output_schema`,
/// `dictionary::variables_csv_schemas` and the output-path owner
/// [`OUTPUT_FILES`](super::file_registry::OUTPUT_FILES) all derive from this
/// table rather than keeping their own copies of the schema set.
pub(crate) const OUTPUT_SCHEMAS: &[SchemaRegistryEntry] = &[
    SchemaRegistryEntry {
        name: "costs",
        csv_label: Some("costs"),
        metadata_from: None,
        schema_fn: build_costs_schema,
    },
    SchemaRegistryEntry {
        name: "hydros",
        csv_label: Some("hydros"),
        metadata_from: None,
        schema_fn: build_hydros_schema,
    },
    SchemaRegistryEntry {
        name: "hydro_bus_generation",
        csv_label: Some("hydro_bus_generation"),
        metadata_from: None,
        schema_fn: build_hydro_bus_generation_schema,
    },
    SchemaRegistryEntry {
        name: "thermals",
        csv_label: Some("thermals"),
        metadata_from: None,
        schema_fn: build_thermals_schema,
    },
    SchemaRegistryEntry {
        name: "exchanges",
        csv_label: Some("exchanges"),
        metadata_from: None,
        schema_fn: build_exchanges_schema,
    },
    SchemaRegistryEntry {
        name: "buses",
        csv_label: Some("buses"),
        metadata_from: None,
        schema_fn: build_buses_schema,
    },
    SchemaRegistryEntry {
        name: "pumping_stations",
        csv_label: Some("pumping_stations"),
        metadata_from: None,
        schema_fn: build_pumping_stations_schema,
    },
    SchemaRegistryEntry {
        name: "contracts",
        csv_label: Some("contracts"),
        metadata_from: None,
        schema_fn: build_contracts_schema,
    },
    SchemaRegistryEntry {
        name: "non_controllables",
        csv_label: Some("non_controllables"),
        metadata_from: None,
        schema_fn: build_non_controllables_schema,
    },
    SchemaRegistryEntry {
        name: "inflow_lags",
        csv_label: Some("inflow_lags"),
        metadata_from: None,
        schema_fn: build_inflow_lags_schema,
    },
    SchemaRegistryEntry {
        name: "in_transit",
        csv_label: Some("in_transit"),
        metadata_from: None,
        schema_fn: build_in_transit_schema,
    },
    SchemaRegistryEntry {
        name: "transit_seed",
        csv_label: Some("transit_seed"),
        metadata_from: None,
        schema_fn: build_transit_seed_schema,
    },
    SchemaRegistryEntry {
        name: "generic_violations",
        csv_label: Some("generic_violations"),
        metadata_from: None,
        schema_fn: build_generic_violations_schema,
    },
    SchemaRegistryEntry {
        name: "generic_activation",
        csv_label: Some("generic_activation"),
        metadata_from: None,
        schema_fn: build_generic_activation_schema,
    },
    SchemaRegistryEntry {
        name: "fpha_active_planes",
        csv_label: Some("fpha_active_planes"),
        metadata_from: None,
        schema_fn: build_fpha_active_planes_schema,
    },
    SchemaRegistryEntry {
        name: "cut_weights",
        csv_label: Some("cut_weights"),
        metadata_from: None,
        schema_fn: build_row_weights_schema,
    },
    SchemaRegistryEntry {
        name: "paths",
        csv_label: Some("paths"),
        metadata_from: None,
        schema_fn: paths_schema,
    },
    SchemaRegistryEntry {
        name: "scenario_summary",
        csv_label: Some("scenario_summary"),
        metadata_from: None,
        schema_fn: scenario_summary_schema,
    },
    SchemaRegistryEntry {
        name: "convergence",
        csv_label: Some("convergence"),
        metadata_from: None,
        schema_fn: convergence_schema,
    },
    SchemaRegistryEntry {
        name: "iteration_timing",
        csv_label: Some("iteration_timing"),
        metadata_from: None,
        schema_fn: iteration_timing_schema,
    },
    SchemaRegistryEntry {
        name: "row_selection",
        csv_label: Some("cut_selection"),
        metadata_from: None,
        schema_fn: row_selection_schema,
    },
    SchemaRegistryEntry {
        name: "solver_iterations",
        csv_label: Some("solver_iterations"),
        metadata_from: None,
        schema_fn: solver_iterations_schema,
    },
    SchemaRegistryEntry {
        name: "retry_histogram",
        csv_label: Some("retry_histogram"),
        metadata_from: None,
        schema_fn: retry_histogram_schema,
    },
    SchemaRegistryEntry {
        name: "fixed_delivery",
        csv_label: Some("fixed_delivery"),
        metadata_from: None,
        schema_fn: fixed_delivery_schema,
    },
    SchemaRegistryEntry {
        name: "anticipated_lanes",
        csv_label: Some("anticipated_lanes"),
        metadata_from: None,
        schema_fn: build_anticipated_lanes_schema,
    },
    SchemaRegistryEntry {
        name: "anticipated_in_transit",
        csv_label: Some("anticipated_in_transit"),
        metadata_from: None,
        schema_fn: build_anticipated_in_transit_schema,
    },
    SchemaRegistryEntry {
        name: "generic_constraint_rows",
        csv_label: None,
        metadata_from: None,
        schema_fn: generic_constraint_rows_schema,
    },
    SchemaRegistryEntry {
        name: "generic_constraint_terms",
        csv_label: None,
        metadata_from: None,
        schema_fn: generic_constraint_terms_schema,
    },
    SchemaRegistryEntry {
        name: "generic_constraint_data_reads",
        csv_label: None,
        metadata_from: None,
        schema_fn: generic_constraint_data_reads_schema,
    },
    SchemaRegistryEntry {
        name: "bounds",
        csv_label: None,
        metadata_from: None,
        schema_fn: bounds_schema,
    },
    SchemaRegistryEntry {
        name: "fpha_hyperplanes",
        csv_label: None,
        metadata_from: None,
        schema_fn: fpha_hyperplanes_schema,
    },
    SchemaRegistryEntry {
        name: "evaporation_models",
        csv_label: None,
        metadata_from: None,
        schema_fn: evaporation_models_schema,
    },
    SchemaRegistryEntry {
        name: "fpha_deviation_points",
        csv_label: None,
        metadata_from: None,
        schema_fn: fpha_deviation_points_schema,
    },
    SchemaRegistryEntry {
        name: "noise_openings",
        csv_label: None,
        metadata_from: None,
        schema_fn: noise_openings_schema,
    },
    SchemaRegistryEntry {
        name: "inflow_seasonal_stats",
        csv_label: None,
        metadata_from: None,
        schema_fn: inflow_seasonal_stats_schema,
    },
    SchemaRegistryEntry {
        name: "inflow_ar_coefficients",
        csv_label: None,
        metadata_from: None,
        schema_fn: inflow_ar_coefficients_schema,
    },
    SchemaRegistryEntry {
        name: "inflow_annual_component",
        csv_label: None,
        metadata_from: None,
        schema_fn: inflow_annual_component_schema,
    },
    SchemaRegistryEntry {
        name: "load_seasonal_stats",
        csv_label: None,
        metadata_from: None,
        schema_fn: load_seasonal_stats_schema,
    },
    SchemaRegistryEntry {
        name: "forward_pass_costs",
        csv_label: None,
        metadata_from: Some("costs"),
        schema_fn: || with_forward_pass_identity(&build_costs_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_hydros",
        csv_label: None,
        metadata_from: Some("hydros"),
        schema_fn: || with_forward_pass_identity(&build_hydros_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_hydro_bus_generation",
        csv_label: None,
        metadata_from: Some("hydro_bus_generation"),
        schema_fn: || with_forward_pass_identity(&build_hydro_bus_generation_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_thermals",
        csv_label: None,
        metadata_from: Some("thermals"),
        schema_fn: || with_forward_pass_identity(&build_thermals_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_exchanges",
        csv_label: None,
        metadata_from: Some("exchanges"),
        schema_fn: || with_forward_pass_identity(&build_exchanges_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_buses",
        csv_label: None,
        metadata_from: Some("buses"),
        schema_fn: || with_forward_pass_identity(&build_buses_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_pumping_stations",
        csv_label: None,
        metadata_from: Some("pumping_stations"),
        schema_fn: || with_forward_pass_identity(&build_pumping_stations_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_contracts",
        csv_label: None,
        metadata_from: Some("contracts"),
        schema_fn: || with_forward_pass_identity(&build_contracts_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_non_controllables",
        csv_label: None,
        metadata_from: Some("non_controllables"),
        schema_fn: || with_forward_pass_identity(&build_non_controllables_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_inflow_lags",
        csv_label: None,
        metadata_from: Some("inflow_lags"),
        schema_fn: || with_forward_pass_identity(&build_inflow_lags_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_in_transit",
        csv_label: None,
        metadata_from: Some("in_transit"),
        schema_fn: || with_forward_pass_identity(&build_in_transit_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_transit_seed",
        csv_label: None,
        metadata_from: Some("transit_seed"),
        schema_fn: || with_forward_pass_identity(&build_transit_seed_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_generic_violations",
        csv_label: None,
        metadata_from: Some("generic_violations"),
        schema_fn: || with_forward_pass_identity(&build_generic_violations_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_generic_activation",
        csv_label: None,
        metadata_from: Some("generic_activation"),
        schema_fn: || with_forward_pass_identity(&build_generic_activation_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_fpha_active_planes",
        csv_label: None,
        metadata_from: Some("fpha_active_planes"),
        schema_fn: || with_forward_pass_identity(&build_fpha_active_planes_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_cut_weights",
        csv_label: None,
        metadata_from: Some("cut_weights"),
        schema_fn: || with_forward_pass_identity(&build_row_weights_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_anticipated_lanes",
        csv_label: None,
        metadata_from: Some("anticipated_lanes"),
        schema_fn: || with_forward_pass_identity(&build_anticipated_lanes_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_anticipated_in_transit",
        csv_label: None,
        metadata_from: Some("anticipated_in_transit"),
        schema_fn: || with_forward_pass_identity(&build_anticipated_in_transit_schema()),
    },
    SchemaRegistryEntry {
        name: "forward_pass_paths",
        csv_label: None,
        metadata_from: Some("paths"),
        schema_fn: forward_pass_paths_schema,
    },
    SchemaRegistryEntry {
        name: "forward_pass_summary",
        csv_label: None,
        metadata_from: Some("scenario_summary"),
        schema_fn: forward_pass_summary_schema,
    },
    SchemaRegistryEntry {
        name: "statistics_costs",
        csv_label: Some("statistics_costs"),
        metadata_from: Some("costs"),
        schema_fn: || {
            statistics_table_schema(
                &COSTS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_hydros",
        csv_label: Some("statistics_hydros"),
        metadata_from: Some("hydros"),
        schema_fn: || {
            statistics_table_schema(
                &HYDROS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_hydros",
        csv_label: Some("statistics_system_hydros"),
        metadata_from: Some("hydros"),
        schema_fn: || {
            statistics_table_schema(
                &HYDROS_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_hydro_bus_generation",
        csv_label: Some("statistics_hydro_bus_generation"),
        metadata_from: Some("hydro_bus_generation"),
        schema_fn: || {
            statistics_table_schema(
                &HYDRO_BUS_GENERATION_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_by_bus_hydro_bus_generation",
        csv_label: Some("statistics_by_bus_hydro_bus_generation"),
        metadata_from: Some("hydro_bus_generation"),
        schema_fn: || {
            statistics_table_schema(
                &HYDRO_BUS_GENERATION_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_thermals",
        csv_label: Some("statistics_thermals"),
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_by_bus_thermals",
        csv_label: Some("statistics_by_bus_thermals"),
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_thermals",
        csv_label: Some("statistics_system_thermals"),
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_exchanges",
        csv_label: Some("statistics_exchanges"),
        metadata_from: Some("exchanges"),
        schema_fn: || {
            statistics_table_schema(
                &EXCHANGES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_exchanges",
        csv_label: Some("statistics_system_exchanges"),
        metadata_from: Some("exchanges"),
        schema_fn: || {
            statistics_table_schema(
                &EXCHANGES_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_buses",
        csv_label: Some("statistics_buses"),
        metadata_from: Some("buses"),
        schema_fn: || {
            statistics_table_schema(
                &BUSES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_buses",
        csv_label: Some("statistics_system_buses"),
        metadata_from: Some("buses"),
        schema_fn: || {
            statistics_table_schema(
                &BUSES_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_pumping_stations",
        csv_label: Some("statistics_pumping_stations"),
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_by_bus_pumping_stations",
        csv_label: Some("statistics_by_bus_pumping_stations"),
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_pumping_stations",
        csv_label: Some("statistics_system_pumping_stations"),
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_contracts",
        csv_label: Some("statistics_contracts"),
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_by_bus_contracts",
        csv_label: Some("statistics_by_bus_contracts"),
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_contracts",
        csv_label: Some("statistics_system_contracts"),
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_non_controllables",
        csv_label: Some("statistics_non_controllables"),
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_by_bus_non_controllables",
        csv_label: Some("statistics_by_bus_non_controllables"),
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_system_non_controllables",
        csv_label: Some("statistics_system_non_controllables"),
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::System,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_in_transit",
        csv_label: Some("statistics_in_transit"),
        metadata_from: Some("in_transit"),
        schema_fn: || {
            statistics_table_schema(
                &IN_TRANSIT_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_generic_violations",
        csv_label: Some("statistics_generic_violations"),
        metadata_from: Some("generic_violations"),
        schema_fn: || {
            statistics_table_schema(
                &GENERIC_VIOLATIONS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_anticipated_lanes",
        csv_label: Some("statistics_anticipated_lanes"),
        metadata_from: Some("anticipated_lanes"),
        schema_fn: || {
            statistics_table_schema(
                &ANTICIPATED_LANES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_anticipated_in_transit",
        csv_label: Some("statistics_anticipated_in_transit"),
        metadata_from: Some("anticipated_in_transit"),
        schema_fn: || {
            statistics_table_schema(
                &ANTICIPATED_IN_TRANSIT_STATISTICS,
                TableKind::Entity,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "statistics_scenario_summary",
        csv_label: Some("statistics_scenario_summary"),
        metadata_from: Some("scenario_summary"),
        schema_fn: || {
            statistics_table_schema(
                &SCENARIO_SUMMARY_STATISTICS,
                TableKind::Summary,
                StatisticsTree::Simulation,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_costs",
        csv_label: None,
        metadata_from: Some("costs"),
        schema_fn: || {
            statistics_table_schema(
                &COSTS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_hydros",
        csv_label: None,
        metadata_from: Some("hydros"),
        schema_fn: || {
            statistics_table_schema(
                &HYDROS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_hydros",
        csv_label: None,
        metadata_from: Some("hydros"),
        schema_fn: || {
            statistics_table_schema(
                &HYDROS_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_hydro_bus_generation",
        csv_label: None,
        metadata_from: Some("hydro_bus_generation"),
        schema_fn: || {
            statistics_table_schema(
                &HYDRO_BUS_GENERATION_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_by_bus_hydro_bus_generation",
        csv_label: None,
        metadata_from: Some("hydro_bus_generation"),
        schema_fn: || {
            statistics_table_schema(
                &HYDRO_BUS_GENERATION_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_thermals",
        csv_label: None,
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_by_bus_thermals",
        csv_label: None,
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_thermals",
        csv_label: None,
        metadata_from: Some("thermals"),
        schema_fn: || {
            statistics_table_schema(
                &THERMALS_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_exchanges",
        csv_label: None,
        metadata_from: Some("exchanges"),
        schema_fn: || {
            statistics_table_schema(
                &EXCHANGES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_exchanges",
        csv_label: None,
        metadata_from: Some("exchanges"),
        schema_fn: || {
            statistics_table_schema(
                &EXCHANGES_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_buses",
        csv_label: None,
        metadata_from: Some("buses"),
        schema_fn: || {
            statistics_table_schema(
                &BUSES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_buses",
        csv_label: None,
        metadata_from: Some("buses"),
        schema_fn: || {
            statistics_table_schema(
                &BUSES_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_pumping_stations",
        csv_label: None,
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_by_bus_pumping_stations",
        csv_label: None,
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_pumping_stations",
        csv_label: None,
        metadata_from: Some("pumping_stations"),
        schema_fn: || {
            statistics_table_schema(
                &PUMPING_STATIONS_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_contracts",
        csv_label: None,
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_by_bus_contracts",
        csv_label: None,
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_contracts",
        csv_label: None,
        metadata_from: Some("contracts"),
        schema_fn: || {
            statistics_table_schema(
                &CONTRACTS_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_non_controllables",
        csv_label: None,
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_by_bus_non_controllables",
        csv_label: None,
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::ByBus,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_system_non_controllables",
        csv_label: None,
        metadata_from: Some("non_controllables"),
        schema_fn: || {
            statistics_table_schema(
                &NON_CONTROLLABLES_STATISTICS,
                TableKind::System,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_in_transit",
        csv_label: None,
        metadata_from: Some("in_transit"),
        schema_fn: || {
            statistics_table_schema(
                &IN_TRANSIT_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_generic_violations",
        csv_label: None,
        metadata_from: Some("generic_violations"),
        schema_fn: || {
            statistics_table_schema(
                &GENERIC_VIOLATIONS_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_anticipated_lanes",
        csv_label: None,
        metadata_from: Some("anticipated_lanes"),
        schema_fn: || {
            statistics_table_schema(
                &ANTICIPATED_LANES_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_anticipated_in_transit",
        csv_label: None,
        metadata_from: Some("anticipated_in_transit"),
        schema_fn: || {
            statistics_table_schema(
                &ANTICIPATED_IN_TRANSIT_STATISTICS,
                TableKind::Entity,
                StatisticsTree::ForwardPasses,
            )
        },
    },
    SchemaRegistryEntry {
        name: "forward_pass_statistics_summary",
        csv_label: None,
        metadata_from: Some("scenario_summary"),
        schema_fn: || {
            statistics_table_schema(
                &SCENARIO_SUMMARY_STATISTICS,
                TableKind::Summary,
                StatisticsTree::ForwardPasses,
            )
        },
    },
];

pub(crate) fn schema_entry(name: &str) -> Option<&'static SchemaRegistryEntry> {
    OUTPUT_SCHEMAS.iter().find(|entry| entry.name == name)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic, clippy::expect_used)]
mod tests {
    use super::*;
    use arrow::datatypes::DataType;

    fn field_names(schema: &Schema) -> Vec<&str> {
        schema.fields().iter().map(|f| f.name().as_str()).collect()
    }

    fn field_type(schema: &Schema, name: &str) -> DataType {
        schema
            .field_with_name(name)
            .unwrap_or_else(|_| panic!("field '{name}' not found in schema"))
            .data_type()
            .clone()
    }

    fn is_nullable(schema: &Schema, name: &str) -> bool {
        schema
            .field_with_name(name)
            .unwrap_or_else(|_| panic!("field '{name}' not found in schema"))
            .is_nullable()
    }

    type TableColumns = (
        &'static str,
        fn() -> Arc<Schema>,
        &'static [(&'static str, DataType, bool)],
    );

    const PRICE_TABLES: &[TableColumns] = &[
        (
            "exchanges",
            exchanges_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, true),
                ("line_id", DataType::Int32, false),
                ("direct_flow_mw", DataType::Float64, false),
                ("reverse_flow_mw", DataType::Float64, false),
                ("net_flow_mw", DataType::Float64, false),
                ("net_flow_mwh", DataType::Float64, false),
                ("losses_mw", DataType::Float64, false),
                ("losses_mwh", DataType::Float64, false),
                ("exchange_cost", DataType::Float64, false),
                ("operative_state_code", DataType::Int8, false),
                ("direct_capacity_mw", DataType::Float64, true),
                ("reverse_capacity_mw", DataType::Float64, true),
                ("loading_percent", DataType::Float64, true),
                ("direct_exchange_benefit_per_mwh", DataType::Float64, true),
                ("reverse_exchange_benefit_per_mwh", DataType::Float64, true),
            ],
        ),
        (
            "thermals",
            thermals_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, true),
                ("thermal_id", DataType::Int32, false),
                ("generation_mw", DataType::Float64, true),
                ("generation_mwh", DataType::Float64, true),
                ("generation_cost", DataType::Float64, true),
                ("is_anticipated", DataType::Boolean, false),
                ("anticipated_committed_mw", DataType::Float64, true),
                ("anticipated_decision_mw", DataType::Float64, true),
                ("operative_state_code", DataType::Int8, false),
                (
                    "min_generation_marginal_cost_per_mwh",
                    DataType::Float64,
                    true,
                ),
                ("max_generation_benefit_per_mwh", DataType::Float64, true),
                (
                    "anticipated_decision_benefit_per_mwh",
                    DataType::Float64,
                    true,
                ),
                (
                    "anticipated_committed_benefit_per_mwh",
                    DataType::Float64,
                    true,
                ),
            ],
        ),
        (
            "anticipated_lanes",
            anticipated_lanes_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("thermal_id", DataType::Int32, false),
                ("deposited_decision_mw", DataType::Float64, false),
                ("carried_committed_mw", DataType::Float64, false),
                ("delivery_start_date", DataType::Date32, false),
                ("delivery_end_date", DataType::Date32, false),
                (
                    "anticipated_decision_benefit_per_mwh",
                    DataType::Float64,
                    true,
                ),
            ],
        ),
        (
            "anticipated_in_transit",
            anticipated_in_transit_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("thermal_id", DataType::Int32, false),
                ("delivery_start_date", DataType::Date32, false),
                ("delivery_end_date", DataType::Date32, false),
                ("committed_mw", DataType::Float64, false),
                ("committed_benefit_per_mwh", DataType::Float64, false),
            ],
        ),
        (
            "fpha_active_planes",
            fpha_active_planes_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, false),
                ("hydro_id", DataType::Int32, false),
                ("bus_id", DataType::Int32, false),
                ("plane_id", DataType::Int32, false),
                ("plane_benefit_per_mwh", DataType::Float64, false),
            ],
        ),
        (
            "cut_weights",
            row_weights_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("slot_index", DataType::Int32, false),
                ("weight", DataType::Float64, false),
            ],
        ),
        (
            "hydros",
            hydros_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, true),
                ("hydro_id", DataType::Int32, false),
                ("turbined_m3s", DataType::Float64, true),
                ("spillage_m3s", DataType::Float64, true),
                ("outflow_m3s", DataType::Float64, true),
                ("evaporation_m3s", DataType::Float64, true),
                ("diverted_inflow_m3s", DataType::Float64, true),
                ("diverted_outflow_m3s", DataType::Float64, true),
                ("incremental_inflow_m3s", DataType::Float64, true),
                ("total_inflow_m3s", DataType::Float64, true),
                ("storage_initial_hm3", DataType::Float64, true),
                ("storage_final_hm3", DataType::Float64, true),
                ("generation_mw", DataType::Float64, true),
                ("generation_mwh", DataType::Float64, true),
                (
                    "equivalent_productivity_mw_per_m3s",
                    DataType::Float64,
                    true,
                ),
                (
                    "accumulated_productivity_mw_per_m3s",
                    DataType::Float64,
                    true,
                ),
                ("incremental_inflow_energy_mw", DataType::Float64, true),
                ("stored_energy_initial_mwh", DataType::Float64, true),
                ("stored_energy_final_mwh", DataType::Float64, true),
                ("spillage_cost", DataType::Float64, true),
                ("water_value_per_hm3", DataType::Float64, true),
                ("storage_binding_code", DataType::Int8, true),
                ("operative_state_code", DataType::Int8, true),
                ("turbined_slack_m3s", DataType::Float64, true),
                ("outflow_slack_below_m3s", DataType::Float64, true),
                ("outflow_slack_above_m3s", DataType::Float64, true),
                ("generation_slack_mw", DataType::Float64, true),
                ("fpha_violation_mw", DataType::Float64, true),
                ("storage_violation_below_hm3", DataType::Float64, true),
                ("filling_target_violation_hm3", DataType::Float64, true),
                ("evaporation_violation_pos_m3s", DataType::Float64, true),
                ("evaporation_violation_neg_m3s", DataType::Float64, true),
                ("inflow_nonnegativity_slack_m3s", DataType::Float64, true),
                (
                    "water_withdrawal_violation_pos_m3s",
                    DataType::Float64,
                    true,
                ),
                (
                    "water_withdrawal_violation_neg_m3s",
                    DataType::Float64,
                    true,
                ),
                (
                    "integrated_equivalent_productivity_mw_per_m3s",
                    DataType::Float64,
                    true,
                ),
                (
                    "integrated_accumulated_productivity_mw_per_m3s",
                    DataType::Float64,
                    true,
                ),
                ("stored_energy_initial_mw", DataType::Float64, true),
                ("stored_energy_final_mw", DataType::Float64, true),
                ("tailrace_flow_m3s", DataType::Float64, true),
                ("tailrace_level_m", DataType::Float64, true),
                ("net_head_m", DataType::Float64, true),
                ("min_outflow_marginal_cost_per_hm3", DataType::Float64, true),
                ("max_outflow_benefit_per_hm3", DataType::Float64, true),
                (
                    "min_turbined_marginal_cost_per_hm3",
                    DataType::Float64,
                    true,
                ),
                ("max_turbined_benefit_per_hm3", DataType::Float64, true),
                (
                    "min_generation_marginal_cost_per_mwh",
                    DataType::Float64,
                    true,
                ),
                ("max_generation_benefit_per_mwh", DataType::Float64, true),
                ("min_storage_marginal_cost_per_hm3", DataType::Float64, true),
                ("max_storage_benefit_per_hm3", DataType::Float64, true),
                (
                    "filling_target_marginal_cost_per_hm3",
                    DataType::Float64,
                    true,
                ),
                ("evaporation_marginal_cost_per_hm3", DataType::Float64, true),
                ("turbinable_spillage_m3s", DataType::Float64, true),
                ("non_turbinable_spillage_m3s", DataType::Float64, true),
                ("spillage_energy_mw", DataType::Float64, true),
                ("turbinable_spillage_energy_mw", DataType::Float64, true),
                ("non_turbinable_spillage_energy_mw", DataType::Float64, true),
            ],
        ),
        (
            "hydro_bus_generation",
            hydro_bus_generation_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, true),
                ("hydro_id", DataType::Int32, false),
                ("bus_id", DataType::Int32, false),
                ("turbined_m3s", DataType::Float64, false),
                ("generation_mw", DataType::Float64, false),
                ("generation_mwh", DataType::Float64, false),
                (
                    "min_turbined_marginal_cost_per_hm3",
                    DataType::Float64,
                    true,
                ),
                ("max_turbined_benefit_per_hm3", DataType::Float64, true),
                (
                    "min_generation_marginal_cost_per_mwh",
                    DataType::Float64,
                    true,
                ),
                ("max_generation_benefit_per_mwh", DataType::Float64, true),
            ],
        ),
        (
            "in_transit",
            in_transit_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("hydro_id", DataType::Int32, false),
                ("lag", DataType::Int32, false),
                ("in_transit_volume_hm3", DataType::Float64, false),
                ("delayed_arrival_hm3", DataType::Float64, false),
                ("arrival_start_date", DataType::Date32, true),
                ("arrival_end_date", DataType::Date32, true),
                ("in_transit_water_value_per_hm3", DataType::Float64, true),
            ],
        ),
        (
            "violations/generic",
            generic_violations_schema,
            &[
                ("scenario_id", DataType::Int32, false),
                ("stage_id", DataType::Int32, false),
                ("node_id", DataType::Int32, false),
                ("block_id", DataType::Int32, true),
                ("constraint_id", DataType::Int32, false),
                ("slack_value", DataType::Float64, false),
                ("slack_cost", DataType::Float64, false),
                ("bound_lower_marginal_cost", DataType::Float64, true),
                ("bound_upper_benefit", DataType::Float64, true),
            ],
        ),
    ];

    #[test]
    fn price_tables_have_exactly_these_columns() {
        for (table, schema, columns) in PRICE_TABLES {
            assert_fields_match(table, &schema(), columns);
        }
    }

    #[track_caller]
    fn assert_fields_match(table: &str, schema: &Schema, expected: &[(&str, DataType, bool)]) {
        assert_eq!(
            field_names(schema),
            expected.iter().map(|(name, ..)| *name).collect::<Vec<_>>(),
            "{table}"
        );
        for (name, dtype, nullable) in expected {
            assert_eq!(field_type(schema, name), *dtype, "{table} {name} type");
            assert_eq!(
                is_nullable(schema, name),
                *nullable,
                "{table} {name} nullability"
            );
        }
    }

    #[test]
    fn costs_schema_field_count_and_names() {
        let schema = costs_schema();
        assert_eq!(
            schema.fields().len(),
            30,
            "costs schema must have 30 fields"
        );
        let names = field_names(&schema);
        assert_eq!(
            names,
            vec![
                "scenario_id",
                "stage_id",
                "node_id",
                "block_id",
                "total_cost",
                "immediate_cost",
                "future_cost",
                "discount_factor",
                "thermal_cost",
                "anticipated_thermal_cost",
                "contract_cost",
                "deficit_cost",
                "excess_cost",
                "storage_violation_cost",
                "filling_target_cost",
                "hydro_violation_cost",
                "outflow_violation_below_cost",
                "outflow_violation_above_cost",
                "turbined_violation_cost",
                "generation_violation_cost",
                "evaporation_violation_cost",
                "withdrawal_violation_cost",
                "fpha_violation_cost",
                "inflow_penalty_cost",
                "generic_violation_cost",
                "spillage_cost",
                "turbined_cost",
                "curtailment_cost",
                "exchange_cost",
                "pumping_cost",
            ]
        );
    }

    #[test]
    fn costs_schema_types_and_nullability() {
        let schema = costs_schema();
        // scenario_id / stage_id / node_id: i32, not nullable (the axis prefix)
        for col in &["scenario_id", "stage_id", "node_id"] {
            assert_eq!(field_type(&schema, col), DataType::Int32);
            assert!(!is_nullable(&schema, col));
        }
        // block_id: i32, nullable
        assert_eq!(field_type(&schema, "block_id"), DataType::Int32);
        assert!(is_nullable(&schema, "block_id"));
        // all cost columns: f64, not nullable
        for col in &[
            "total_cost",
            "immediate_cost",
            "future_cost",
            "discount_factor",
            "thermal_cost",
            "anticipated_thermal_cost",
            "contract_cost",
            "deficit_cost",
            "excess_cost",
            "storage_violation_cost",
            "filling_target_cost",
            "hydro_violation_cost",
            "outflow_violation_below_cost",
            "outflow_violation_above_cost",
            "turbined_violation_cost",
            "generation_violation_cost",
            "evaporation_violation_cost",
            "withdrawal_violation_cost",
            "fpha_violation_cost",
            "inflow_penalty_cost",
            "generic_violation_cost",
            "spillage_cost",
            "turbined_cost",
            "curtailment_cost",
            "exchange_cost",
            "pumping_cost",
        ] {
            assert_eq!(
                field_type(&schema, col),
                DataType::Float64,
                "column {col} must be Float64"
            );
            assert!(
                !is_nullable(&schema, col),
                "column {col} must not be nullable"
            );
        }
    }

    #[test]
    fn hydros_schema_nullability_follows_the_column_classes() {
        use crate::test_support::column_classes::HYDRO_COLUMN_CLASSES;

        let schema = hydros_schema();
        for (name, class) in HYDRO_COLUMN_CLASSES {
            assert_eq!(
                is_nullable(&schema, name),
                class.nullable() || *name == "block_id",
                "column {name}"
            );
        }
        for key in ["scenario_id", "stage_id", "node_id", "hydro_id"] {
            assert!(!is_nullable(&schema, key), "key {key} must not be nullable");
        }
    }

    #[test]
    fn thermals_schema_nullability_follows_the_column_classes() {
        use crate::test_support::column_classes::THERMAL_COLUMN_CLASSES;

        let schema = thermals_schema();
        for (name, class) in THERMAL_COLUMN_CLASSES {
            assert_eq!(
                is_nullable(&schema, name),
                class.nullable() || *name == "block_id",
                "column {name}"
            );
        }
        for key in ["scenario_id", "stage_id", "node_id", "thermal_id"] {
            assert!(!is_nullable(&schema, key), "key {key} must not be nullable");
        }
        assert_eq!(field_type(&schema, "is_anticipated"), DataType::Boolean);
        assert_eq!(field_type(&schema, "operative_state_code"), DataType::Int8);
    }

    #[test]
    fn buses_schema_field_count() {
        let schema = buses_schema();
        assert_eq!(
            schema.fields().len(),
            12,
            "buses schema must have 12 fields"
        );
    }

    #[test]
    fn pumping_stations_schema_field_count() {
        let schema = pumping_stations_schema();
        assert_eq!(
            schema.fields().len(),
            11,
            "pumping_stations schema must have 11 fields"
        );
    }

    #[test]
    fn contracts_schema_field_count() {
        let schema = contracts_schema();
        assert_eq!(
            schema.fields().len(),
            10,
            "contracts schema must have 10 fields"
        );
    }

    #[test]
    fn non_controllables_schema_field_count() {
        let schema = non_controllables_schema();
        assert_eq!(
            schema.fields().len(),
            12,
            "non_controllables schema must have 12 fields"
        );
    }

    #[test]
    fn inflow_lags_schema_field_count() {
        let schema = inflow_lags_schema();
        assert_eq!(
            schema.fields().len(),
            6,
            "inflow_lags schema must have 6 fields"
        );
    }

    #[test]
    fn inflow_lags_schema_all_non_nullable() {
        let schema = inflow_lags_schema();
        for field in schema.fields() {
            assert!(
                !field.is_nullable(),
                "inflow_lags field '{}' must not be nullable",
                field.name()
            );
        }
    }

    #[test]
    fn transit_seed_schema_field_count() {
        let schema = transit_seed_schema();
        assert_eq!(
            schema.fields().len(),
            5,
            "transit_seed schema must have 5 fields"
        );
    }

    #[test]
    fn transit_seed_schema_all_non_nullable() {
        let schema = transit_seed_schema();
        for field in schema.fields() {
            assert!(
                !field.is_nullable(),
                "transit_seed field '{}' must not be nullable",
                field.name()
            );
        }
    }

    #[test]
    fn transit_seed_schema_carries_no_stage_or_node_axis() {
        let schema = transit_seed_schema();
        assert!(
            schema.field_with_name("stage_id").is_err()
                && schema.field_with_name("node_id").is_err(),
            "transit_seed is scenario-level; it must not carry the stage/node row prefix"
        );
    }

    #[test]
    fn fixed_delivery_schema_field_names_and_types() {
        let schema = fixed_delivery_schema();
        assert_eq!(
            field_names(&schema),
            vec!["thermal_id", "start_date", "end_date", "value_mw"]
        );
        assert_eq!(field_type(&schema, "thermal_id"), DataType::Int32);
        assert_eq!(field_type(&schema, "start_date"), DataType::Date32);
        assert_eq!(field_type(&schema, "end_date"), DataType::Date32);
        assert_eq!(field_type(&schema, "value_mw"), DataType::Float64);
    }

    #[test]
    fn fixed_delivery_schema_all_non_nullable() {
        let schema = fixed_delivery_schema();
        for field in schema.fields() {
            assert!(
                !field.is_nullable(),
                "fixed_delivery field '{}' must not be nullable",
                field.name()
            );
        }
    }

    #[test]
    fn fixed_delivery_schema_carries_no_scenario_or_stage_axis() {
        let schema = fixed_delivery_schema();
        assert!(
            schema.field_with_name("scenario_id").is_err()
                && schema.field_with_name("stage_id").is_err(),
            "fixed_delivery is run-level; it must not carry the scenario/stage row prefix"
        );
    }

    #[test]
    fn fixed_delivery_schema_carries_no_cost_or_energy_column() {
        let schema = fixed_delivery_schema();
        for field in schema.fields() {
            assert!(
                !field.name().contains("cost"),
                "fixed_delivery must book no cost (§7): field '{}'",
                field.name()
            );
            assert!(
                !field.name().contains("energy"),
                "fixed_delivery carries MW only: field '{}'",
                field.name()
            );
        }
    }

    #[test]
    fn generic_activation_schema_names_types_and_nullability() {
        let schema = generic_activation_schema();
        let expected: &[(&str, DataType, bool)] = &[
            ("scenario_id", DataType::Int32, false),
            ("stage_id", DataType::Int32, false),
            ("node_id", DataType::Int32, false),
            ("block_id", DataType::Int32, true),
            ("constraint_id", DataType::Int32, false),
            ("active", DataType::Boolean, false),
            ("bound_lower", DataType::Float64, true),
            ("bound_upper", DataType::Float64, true),
        ];
        assert_fields_match("generic_activation", &schema, expected);
    }

    #[test]
    fn paths_schema_is_three_non_null_int32_axis_columns() {
        let schema = paths_schema();
        let names = field_names(&schema);
        assert_eq!(
            names,
            vec!["scenario_id", "stage_id", "node_id"],
            "paths.parquet is exactly the (scenario_id, stage_id, node_id) axis prefix"
        );
        for col in &["scenario_id", "stage_id", "node_id"] {
            assert_eq!(field_type(&schema, col), DataType::Int32);
            assert!(!is_nullable(&schema, col), "{col} must be non-null");
        }
    }

    #[test]
    fn scenario_summary_schema_field_count_names_and_nullability() {
        let schema = scenario_summary_schema();
        assert_eq!(
            schema.fields().len(),
            3,
            "scenario_summary schema must have 3 fields"
        );
        let names = field_names(&schema);
        assert_eq!(
            names,
            vec!["scenario_id", "probability", "discounted_immediate_cost"]
        );
        assert!(
            schema.field_with_name("total_cost").is_err(),
            "no column may be named total_cost"
        );
        assert_eq!(field_type(&schema, "scenario_id"), DataType::Int32);
        assert!(!is_nullable(&schema, "scenario_id"));
        assert_eq!(field_type(&schema, "probability"), DataType::Float64);
        assert!(is_nullable(&schema, "probability"));
        assert_eq!(
            field_type(&schema, "discounted_immediate_cost"),
            DataType::Float64
        );
        assert!(!is_nullable(&schema, "discounted_immediate_cost"));
    }

    #[test]
    fn convergence_schema_field_count_and_types() {
        let schema = convergence_schema();
        assert_eq!(
            schema.fields().len(),
            16,
            "convergence schema must have 16 fields"
        );
        assert_eq!(field_type(&schema, "iteration"), DataType::Int32);
        assert_eq!(field_type(&schema, "lower_bound"), DataType::Float64);
        assert_eq!(field_type(&schema, "upper_bound"), DataType::Float64);
        assert_eq!(field_type(&schema, "upper_bound_kind"), DataType::Utf8);
        assert_eq!(field_type(&schema, "cuts_added"), DataType::Int32);
        assert_eq!(field_type(&schema, "cuts_active"), DataType::Int64);
        assert_eq!(field_type(&schema, "time_forward_ms"), DataType::Int64);
        assert_eq!(field_type(&schema, "lp_solves"), DataType::Int64);
        assert_eq!(field_type(&schema, "forward_passes"), DataType::Int32);
        let names = field_names(&schema);
        assert_eq!(
            &names[names.len() - 2..],
            ["mean_rows_in_lp", "lazy_round_cap_hits"]
        );
        assert_eq!(field_type(&schema, "lazy_round_cap_hits"), DataType::Int64);
    }

    #[test]
    fn convergence_schema_nullable_fields() {
        let schema = convergence_schema();
        // gap_percent is nullable (None when LB <= 0); upper_bound_std is nullable
        // (NULL under an exact bound).
        assert!(is_nullable(&schema, "gap_percent"));
        assert!(is_nullable(&schema, "upper_bound_std"));
        for name in &[
            "iteration",
            "lower_bound",
            "upper_bound",
            "upper_bound_kind",
            "cuts_added",
            "cuts_removed",
            "cuts_active",
            "time_forward_ms",
            "time_backward_ms",
            "time_total_ms",
            "forward_passes",
            "lp_solves",
            "mean_rows_in_lp",
            "lazy_round_cap_hits",
        ] {
            assert!(
                !is_nullable(&schema, name),
                "column {name} must not be nullable"
            );
        }
    }

    #[test]
    fn iteration_timing_schema_field_count() {
        let schema = iteration_timing_schema();
        assert_eq!(
            schema.fields().len(),
            19,
            "iteration_timing schema must have 19 fields"
        );
    }

    #[test]
    fn iteration_timing_schema_rank_worker_nullable() {
        let schema = iteration_timing_schema();
        let rank_field = schema
            .field_with_name("rank")
            .expect("rank field must exist");
        assert!(rank_field.is_nullable(), "rank must be nullable");
        let worker_id_field = schema
            .field_with_name("worker_id")
            .expect("worker_id field must exist");
        assert!(worker_id_field.is_nullable(), "worker_id must be nullable");
        for field in schema.fields() {
            if field.name() != "rank" && field.name() != "worker_id" {
                assert!(
                    !field.is_nullable(),
                    "iteration_timing field '{}' must not be nullable",
                    field.name()
                );
            }
        }
    }

    #[test]
    fn row_selection_schema_field_count_and_types() {
        let schema = row_selection_schema();
        assert_eq!(
            schema.fields().len(),
            13,
            "cut_selection schema must have 13 fields"
        );
        let expected: &[(&str, DataType, bool)] = &[
            ("iteration", DataType::Int32, false),
            ("pool_id", DataType::Int32, false),
            ("stage_id", DataType::Int32, false),
            ("node_id", DataType::Int32, true),
            ("cuts_in_pool", DataType::Int32, false),
            ("cuts_active_before", DataType::Int32, false),
            ("cuts_deactivated", DataType::Int32, true),
            ("cuts_reactivated", DataType::Int32, true),
            ("cuts_active_after", DataType::Int32, false),
            ("selection_time_ms", DataType::Float64, true),
            ("budget_evicted", DataType::Int32, true),
            ("active_after_budget", DataType::Int32, true),
            ("cuts_in_lp", DataType::Int32, true),
        ];
        for (i, (name, dtype, nullable)) in expected.iter().enumerate() {
            let field = &schema.fields()[i];
            assert_eq!(field.name(), name, "field {i} name mismatch");
            assert_eq!(field.data_type(), dtype, "field {i} ({name}) type mismatch");
            assert_eq!(
                field.is_nullable(),
                *nullable,
                "field {i} ({name}) nullability mismatch"
            );
        }
        assert!(
            schema.field_with_name("cuts_populated").is_err(),
            "cuts_populated must not be present in schema"
        );
    }

    #[test]
    fn solver_iterations_schema_field_count_and_types() {
        let schema = solver_iterations_schema();
        assert_eq!(
            schema.fields().len(),
            20,
            "solver_iterations schema must have 20 fields"
        );
        let expected: &[(&str, DataType, bool)] = &[
            ("iteration", DataType::Int32, true),
            ("scenario_id", DataType::Int32, true),
            ("phase", DataType::Utf8, false),
            ("stage_id", DataType::Int32, true),
            ("opening_index", DataType::Int32, true),
            ("rank", DataType::Int32, true),
            ("worker_id", DataType::Int32, true),
            ("lp_solves", DataType::UInt32, false),
            ("lp_successes", DataType::UInt32, false),
            ("lp_retries", DataType::UInt32, false),
            ("lp_failures", DataType::UInt32, false),
            ("lp_row_violations", DataType::UInt32, false),
            ("retry_attempts", DataType::UInt32, false),
            ("basis_offered", DataType::UInt32, false),
            ("basis_consistency_failures", DataType::UInt32, false),
            ("simplex_iterations", DataType::UInt64, false),
            ("solve_time_ms", DataType::Float64, false),
            ("load_model_time_ms", DataType::Float64, false),
            ("set_bounds_time_ms", DataType::Float64, false),
            ("basis_set_time_ms", DataType::Float64, false),
        ];
        for (i, (name, dtype, nullable)) in expected.iter().enumerate() {
            let field = &schema.fields()[i];
            assert_eq!(field.name(), name, "field {i} name mismatch");
            assert_eq!(field.data_type(), dtype, "field {i} ({name}) type mismatch");
            assert_eq!(
                field.is_nullable(),
                *nullable,
                "field {i} ({name}) nullability mismatch"
            );
        }
    }

    #[test]
    fn retry_histogram_schema_field_count_and_types() {
        let schema = retry_histogram_schema();
        assert_eq!(
            schema.fields().len(),
            5,
            "retry_histogram schema must have 5 fields"
        );
        let expected: &[(&str, DataType, bool)] = &[
            ("iteration", DataType::UInt32, false),
            ("phase", DataType::Utf8, false),
            ("stage_id", DataType::Int32, true),
            ("retry_level", DataType::UInt32, false),
            ("count", DataType::UInt64, false),
        ];
        for (i, (name, dtype, nullable)) in expected.iter().enumerate() {
            let field = &schema.fields()[i];
            assert_eq!(field.name(), name, "field {i} name mismatch");
            assert_eq!(field.data_type(), dtype, "field {i} ({name}) type mismatch");
            assert_eq!(
                field.is_nullable(),
                *nullable,
                "field {i} ({name}) nullability mismatch"
            );
        }
    }

    #[test]
    fn all_schema_functions_return_valid_schemas() {
        let schemas: Vec<(Arc<Schema>, &str)> = vec![
            (costs_schema(), "costs"),
            (hydros_schema(), "hydros"),
            (hydro_bus_generation_schema(), "hydro_bus_generation"),
            (thermals_schema(), "thermals"),
            (exchanges_schema(), "exchanges"),
            (buses_schema(), "buses"),
            (pumping_stations_schema(), "pumping_stations"),
            (contracts_schema(), "contracts"),
            (non_controllables_schema(), "non_controllables"),
            (inflow_lags_schema(), "inflow_lags"),
            (in_transit_schema(), "in_transit"),
            (generic_violations_schema(), "generic_violations"),
            (generic_activation_schema(), "generic_activation"),
            (fpha_active_planes_schema(), "fpha_active_planes"),
            (row_weights_schema(), "cut_weights"),
            (Arc::new(paths_schema()), "paths"),
            (Arc::new(convergence_schema()), "convergence"),
            (Arc::new(iteration_timing_schema()), "iteration_timing"),
            (Arc::new(row_selection_schema()), "cut_selection"),
            (Arc::new(solver_iterations_schema()), "solver_iterations"),
            (Arc::new(retry_histogram_schema()), "retry_histogram"),
            (
                Arc::new(generic_constraint_rows_schema()),
                "generic_constraint_rows",
            ),
            (
                Arc::new(generic_constraint_terms_schema()),
                "generic_constraint_terms",
            ),
            (
                Arc::new(generic_constraint_data_reads_schema()),
                "generic_constraint_data_reads",
            ),
        ];
        for (schema, name) in &schemas {
            assert!(
                !schema.fields().is_empty(),
                "schema '{name}' must have at least one field"
            );
        }
        let counts: Vec<(&str, usize)> = schemas
            .iter()
            .map(|(s, n)| (*n, s.fields().len()))
            .collect();
        let expected: &[(&str, usize)] = &[
            ("costs", 30),
            ("hydros", 60),
            ("hydro_bus_generation", 13),
            ("thermals", 16),
            ("exchanges", 18),
            ("buses", 12),
            ("pumping_stations", 11),
            ("contracts", 10),
            ("non_controllables", 12),
            ("inflow_lags", 6),
            ("in_transit", 10),
            ("generic_violations", 9),
            ("generic_activation", 8),
            ("fpha_active_planes", 8),
            ("cut_weights", 5),
            ("paths", 3),
            ("convergence", 16),
            ("iteration_timing", 19),
            ("cut_selection", 13),
            ("solver_iterations", 20),
            ("retry_histogram", 5),
            ("generic_constraint_rows", 13),
            ("generic_constraint_terms", 10),
            ("generic_constraint_data_reads", 7),
        ];
        for ((name, actual), (_, exp)) in counts.iter().zip(expected.iter()) {
            assert_eq!(
                actual, exp,
                "schema '{name}' field count: expected {exp}, got {actual}"
            );
        }
    }

    #[test]
    fn one_spelling_per_axis_across_every_output_schema() {
        // Every output parquet spells each axis with a single canonical name; a
        // variant spelling in any schema fails this test.
        let names: Vec<String> = OUTPUT_SCHEMAS
            .iter()
            .flat_map(|entry| {
                (entry.schema_fn)()
                    .fields()
                    .iter()
                    .map(|f| f.name().clone())
                    .collect::<Vec<_>>()
            })
            .collect();

        // Forbidden variant spellings, each paired with its canonical axis.
        let forbidden = [
            ("stage", "stage_id"),
            ("opening", "opening_index"),
            ("upper_bound_mean", "upper_bound"),
        ];
        for (variant, canonical) in forbidden {
            assert!(
                !names.iter().any(|n| n == variant),
                "forbidden axis spelling '{variant}' present; use '{canonical}'"
            );
        }

        // Each canonical axis must appear at least once so the gate has power.
        for canonical in [
            "iteration",
            "scenario_id",
            "stage_id",
            "node_id",
            "opening_index",
            "block_id",
        ] {
            assert!(
                names.iter().any(|n| n == canonical),
                "canonical axis '{canonical}' must be spelled somewhere in the family"
            );
        }
    }

    /// `OUTPUT_SCHEMAS` is the single owner of the output-schema family: every
    /// `*_schema()` function in this module must have exactly one row. This
    /// count is a manual pin, not a reflection-derived count (Rust has no
    /// runtime enumeration of a module's functions) — adding or removing a
    /// schema function must add or remove its row and update this count in
    /// the same change.
    #[test]
    fn output_schema_registry_has_no_duplicate_or_missing_rows() {
        const EXPECTED_SCHEMA_COUNT: usize = 110;
        assert_eq!(
            OUTPUT_SCHEMAS.len(),
            EXPECTED_SCHEMA_COUNT,
            "OUTPUT_SCHEMAS must list every *_schema() function in this module exactly once"
        );

        let mut seen_fns: Vec<usize> = Vec::with_capacity(OUTPUT_SCHEMAS.len());
        for entry in OUTPUT_SCHEMAS {
            let fn_ptr = entry.schema_fn as usize;
            assert!(
                !seen_fns.contains(&fn_ptr),
                "a schema fn appears more than once in OUTPUT_SCHEMAS"
            );
            seen_fns.push(fn_ptr);
        }

        let mut seen_names: Vec<&str> = Vec::with_capacity(OUTPUT_SCHEMAS.len());
        for entry in OUTPUT_SCHEMAS {
            assert!(
                !entry.name.is_empty(),
                "every OUTPUT_SCHEMAS row must carry a non-empty name"
            );
            assert!(
                !seen_names.contains(&entry.name),
                "schema name '{}' appears more than once in OUTPUT_SCHEMAS",
                entry.name
            );
            seen_names.push(entry.name);
        }
    }

    #[test]
    fn simulation_statistics_rows_take_the_engine_schema_and_their_raw_family_metadata() {
        use std::path::Path;

        use crate::output::file_registry::OUTPUT_FILES;
        use crate::output::statistics::{RawLayout, STATISTICS_FAMILIES, statistics_table_file};

        let file_row = |path: &str| {
            OUTPUT_FILES
                .iter()
                .find(|row| row.path == path)
                .unwrap_or_else(|| panic!("{path}: no OUTPUT_FILES row"))
        };
        for family in STATISTICS_FAMILIES {
            let raw = match family.layout {
                RawLayout::ScenarioPartitions => {
                    file_row(&format!("simulation/{}", family.subpath))
                }
                RawLayout::ScenarioRows => {
                    file_row(&format!("simulation/{}.parquet", family.subpath))
                }
            };
            for kind in family.table_kinds() {
                let path = statistics_table_file(
                    Path::new(""),
                    StatisticsTree::Simulation,
                    kind,
                    family.subpath,
                    None,
                )
                .iter()
                .map(|part| part.to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
                let name = file_row(&path).schema;
                let entry = schema_entry(name).unwrap_or_else(|| panic!("{name}: no row"));
                assert_eq!(entry.metadata_from, Some(raw.schema), "{name}");
                assert_eq!(entry.csv_label, Some(name), "{name}");
                assert_eq!(
                    (entry.schema_fn)().fields(),
                    statistics_table_schema(family, kind, StatisticsTree::Simulation).fields(),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn forward_statistics_rows_take_the_engine_schema_and_their_raw_family_metadata() {
        use std::path::Path;

        use crate::output::file_registry::OUTPUT_FILES;
        use crate::output::statistics::{RawLayout, STATISTICS_FAMILIES, statistics_table_file};

        let file_row = |path: &str| {
            OUTPUT_FILES
                .iter()
                .find(|row| row.path == path)
                .unwrap_or_else(|| panic!("{path}: no OUTPUT_FILES row"))
        };
        for family in STATISTICS_FAMILIES {
            let raw = match family.layout {
                RawLayout::ScenarioPartitions => {
                    file_row(&format!("simulation/{}", family.subpath))
                }
                RawLayout::ScenarioRows => {
                    file_row(&format!("simulation/{}.parquet", family.subpath))
                }
            };
            for kind in family.table_kinds() {
                let file = statistics_table_file(
                    Path::new(""),
                    StatisticsTree::ForwardPasses,
                    kind,
                    family.subpath,
                    Some(1),
                );
                let path = file
                    .parent()
                    .and_then(Path::parent)
                    .expect("a dataset directory")
                    .iter()
                    .map(|part| part.to_string_lossy())
                    .collect::<Vec<_>>()
                    .join("/");
                let name = file_row(&path).schema;
                let entry = schema_entry(name).unwrap_or_else(|| panic!("{name}: no row"));
                assert_eq!(entry.metadata_from, Some(raw.schema), "{name}");
                assert_eq!(entry.csv_label, None, "{name}");
                assert_eq!(
                    (entry.schema_fn)().fields(),
                    statistics_table_schema(family, kind, StatisticsTree::ForwardPasses).fields(),
                    "{name}"
                );
            }
        }
    }

    fn registry_schema(name: &str) -> Option<Schema> {
        schema_entry(name).map(|entry| (entry.schema_fn)())
    }

    #[test]
    fn every_simulation_family_schema_leads_with_scenario_id() {
        use crate::output::file_registry::OUTPUT_FILES;
        use crate::output::simulation_writer::simulation_family_subpaths;

        let mut problems: Vec<String> = Vec::new();
        let mut schemas: Vec<(String, Schema)> = Vec::new();
        for subpath in simulation_family_subpaths() {
            let path = format!("simulation/{subpath}");
            let rows: Vec<_> = OUTPUT_FILES.iter().filter(|row| row.path == path).collect();
            let [row] = rows.as_slice() else {
                problems.push(format!(
                    "{path}: {} OUTPUT_FILES rows, expected 1",
                    rows.len()
                ));
                continue;
            };
            match registry_schema(row.schema) {
                Some(schema) => schemas.push((path, schema)),
                None => problems.push(format!("{path}: no OUTPUT_SCHEMAS row '{}'", row.schema)),
            }
        }
        schemas.push(("paths".to_owned(), paths_schema()));
        schemas.push(("scenario_summary".to_owned(), scenario_summary_schema()));

        assert_eq!(
            schemas.len() + problems.len(),
            simulation_family_subpaths().count() + 2
        );
        for (label, schema) in &schemas {
            match schema.fields().first() {
                Some(first)
                    if first.name() == "scenario_id"
                        && *first.data_type() == DataType::Int32
                        && !first.is_nullable() => {}
                Some(first) => problems.push(format!(
                    "{label}: column 0 is '{}' {:?} nullable={}, expected non-null Int32 'scenario_id'",
                    first.name(),
                    first.data_type(),
                    first.is_nullable()
                )),
                None => problems.push(format!("{label}: schema has no columns")),
            }
        }
        assert!(
            problems.is_empty(),
            "{} simulation family schema problem(s):\n{}",
            problems.len(),
            problems.join("\n")
        );
    }

    #[test]
    fn forward_pass_identity_replaces_scenario_id() {
        let costs = registry_schema("costs").expect("costs registry row");
        for source in [costs, scenario_summary_schema()] {
            let derived = with_forward_pass_identity(&source);

            let mut expected_names = vec!["iteration", "forward_pass"];
            expected_names.extend(field_names(&source).into_iter().skip(1));
            assert_eq!(field_names(&derived), expected_names);

            for identity in &derived.fields()[..2] {
                assert_eq!(
                    *identity.data_type(),
                    DataType::Int32,
                    "{}",
                    identity.name()
                );
                assert!(!identity.is_nullable(), "{}", identity.name());
            }
            for (carried, original) in derived.fields()[2..].iter().zip(&source.fields()[1..]) {
                assert_eq!(carried, original);
            }
        }
    }

    fn statistics_family(subpath: &str) -> &'static FamilyStatistics {
        crate::output::statistics::STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered")
    }

    fn measure_names(family: &FamilyStatistics, entity_sum_only: bool) -> Vec<String> {
        (family.schema)()
            .fields()
            .iter()
            .filter(|field| {
                family.rules.iter().any(|rule| {
                    rule.column == field.name()
                        && (!entity_sum_only || rule.entity == EntityRule::Sum)
                })
            })
            .map(|field| field.name().clone())
            .collect()
    }

    const TREES: [StatisticsTree; 2] = [StatisticsTree::Simulation, StatisticsTree::ForwardPasses];

    #[test]
    fn statistic_identity_prepends_statistic_quantile_and_sample_count() {
        for family in crate::output::statistics::STATISTICS_FAMILIES {
            for tree in TREES {
                let schema = with_statistic_identity(family, tree);
                let leading: Vec<(&str, DataType, bool)> = schema.fields()[..3]
                    .iter()
                    .map(|f| (f.name().as_str(), f.data_type().clone(), f.is_nullable()))
                    .collect();
                assert_eq!(
                    leading,
                    [
                        ("statistic", DataType::Utf8, false),
                        ("quantile", DataType::Float64, true),
                        ("sample_count", DataType::Int32, false),
                    ],
                    "{} {tree:?}",
                    family.subpath
                );
            }
        }
    }

    #[test]
    fn statistic_identity_drops_the_scenario_axes_and_excluded_columns() {
        let thermals = statistics_family("thermals");
        let schema = with_statistic_identity(thermals, StatisticsTree::Simulation);
        let names = field_names(&schema);
        for dropped in [
            "scenario_id",
            "node_id",
            "is_anticipated",
            "operative_state_code",
            "iteration",
        ] {
            assert!(!names.contains(&dropped), "{dropped} kept");
        }
        assert_eq!(
            names[3..],
            [
                "stage_id",
                "block_id",
                "thermal_id",
                "generation_mw",
                "generation_mwh",
                "generation_cost",
                "anticipated_committed_mw",
                "anticipated_decision_mw",
                "min_generation_marginal_cost_per_mwh",
                "max_generation_benefit_per_mwh",
                "anticipated_decision_benefit_per_mwh",
                "anticipated_committed_benefit_per_mwh",
            ]
        );
        assert!(is_nullable(&schema, "block_id"));
        assert!(!is_nullable(&schema, "stage_id"));
        assert!(!is_nullable(&schema, "thermal_id"));
        for measure in measure_names(thermals, false) {
            assert_eq!(
                field_type(&schema, &measure),
                DataType::Float64,
                "{measure}"
            );
            assert!(is_nullable(&schema, &measure), "{measure}");
        }
        let hydros =
            with_statistic_identity(statistics_family("hydros"), StatisticsTree::Simulation);
        assert!(is_nullable(&hydros, "storage_final_hm3"));
        let in_transit = statistics_family("in_transit");
        let derived = with_statistic_identity(in_transit, StatisticsTree::Simulation);
        let raw = (in_transit.schema)();
        for column in in_transit.accompanying {
            assert_eq!(
                derived.field_with_name(column).unwrap(),
                raw.field_with_name(column).unwrap()
            );
        }
    }

    #[test]
    fn statistic_identity_puts_every_measure_after_the_keys_and_accompanying_columns() {
        for subpath in ["in_transit", "anticipated_lanes"] {
            let family = statistics_family(subpath);
            let measures = measure_names(family, false);
            for tree in TREES {
                let schema = with_statistic_identity(family, tree);
                let names = field_names(&schema);
                let first_measure = names
                    .iter()
                    .position(|name| measures.iter().any(|measure| measure == name))
                    .expect("the family has a measure");
                for name in &names[first_measure..] {
                    assert!(
                        measures.iter().any(|measure| measure == name),
                        "{subpath} {tree:?}: {name} follows a measure"
                    );
                }
            }
        }
    }

    #[test]
    fn statistic_identity_of_the_forward_tree_keeps_iteration() {
        for subpath in ["hydros", "scenario_summary"] {
            let schema =
                with_statistic_identity(statistics_family(subpath), StatisticsTree::ForwardPasses);
            let iteration = schema.field(3);
            assert_eq!(
                (
                    iteration.name().as_str(),
                    iteration.data_type(),
                    iteration.is_nullable()
                ),
                ("iteration", &DataType::Int32, false),
                "{subpath}"
            );
            assert!(!field_names(&schema).contains(&"forward_pass"), "{subpath}");
        }
        let summary = with_statistic_identity(
            statistics_family("scenario_summary"),
            StatisticsTree::ForwardPasses,
        );
        assert_eq!(
            field_names(&summary),
            [
                "statistic",
                "quantile",
                "sample_count",
                "iteration",
                "discounted_immediate_cost"
            ]
        );
        assert!(is_nullable(&summary, "discounted_immediate_cost"));
    }

    #[test]
    fn statistic_aggregated_schemas_carry_only_entity_summed_measures() {
        let thermals = statistics_family("thermals");
        let summed = measure_names(thermals, true);
        assert_eq!(
            summed,
            ["generation_mw", "generation_mwh", "generation_cost"]
        );
        for (table, keys) in [
            (TableKind::ByBus, &["stage_id", "block_id", "bus_id"][..]),
            (TableKind::System, &["stage_id", "block_id"][..]),
        ] {
            for tree in TREES {
                let schema = statistics_table_schema(thermals, table, tree);
                let mut expected = vec![
                    ("statistic", DataType::Utf8, false),
                    ("quantile", DataType::Float64, true),
                    ("sample_count", DataType::Int32, false),
                ];
                if tree == StatisticsTree::ForwardPasses {
                    expected.push(("iteration", DataType::Int32, false));
                }
                expected.extend(
                    keys.iter()
                        .map(|&key| (key, DataType::Int32, key == "block_id")),
                );
                expected.extend(
                    summed
                        .iter()
                        .map(|measure| (measure.as_str(), DataType::Float64, true)),
                );
                assert_fields_match(&format!("{table:?} {tree:?}"), &schema, &expected);
            }
        }
    }

    #[test]
    fn statistic_table_schemas_have_unique_field_names() {
        for family in crate::output::statistics::STATISTICS_FAMILIES {
            for tree in TREES {
                let mut schemas = vec![with_statistic_identity(family, tree)];
                if family.by_bus.is_some() {
                    schemas.push(statistics_table_schema(family, TableKind::ByBus, tree));
                }
                if family.system {
                    schemas.push(statistics_table_schema(family, TableKind::System, tree));
                }
                for schema in schemas {
                    let mut names = field_names(&schema);
                    let count = names.len();
                    names.sort_unstable();
                    names.dedup();
                    assert_eq!(
                        names.len(),
                        count,
                        "{} {tree:?}: {schema:?}",
                        family.subpath
                    );
                }
            }
        }
    }
}
