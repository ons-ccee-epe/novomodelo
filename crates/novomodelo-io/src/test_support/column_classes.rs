//! The class of each column of `simulation/hydros` and `simulation/thermals`:
//! which rows of an entity and stage hold a value. A stage row has a null
//! `block_id`; the block mode is the stage's own, never inferred from the
//! block count. The tables list the schema columns in schema order, and the
//! writer never reads them.

/// The rows on which a column holds a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnClass {
    /// An identity column, on every row; `block_id` alone is null on the stage row.
    Key,
    /// A non-null attribute on every row.
    EveryRow,
    /// On the block rows only.
    Block,
    /// On the stage row only.
    Stage,
    /// On the stage row, and also on the block rows of a chronological stage.
    Storage,
    /// On the stage row of a parallel stage and on the block rows of a chronological one.
    ModeDependent,
}

impl ColumnClass {
    /// Whether a column of this class holds a value on a row of this kind.
    #[must_use]
    pub fn held(self, stage_row: bool, chronological: bool) -> bool {
        match self {
            Self::Key | Self::EveryRow => true,
            Self::Block => !stage_row,
            Self::Stage => stage_row,
            Self::Storage => stage_row || chronological,
            Self::ModeDependent => stage_row != chronological,
        }
    }

    /// Whether the schema column accepts null; `block_id` is the exception by name.
    #[must_use]
    pub fn nullable(self) -> bool {
        !matches!(self, Self::Key | Self::EveryRow)
    }
}

use ColumnClass::{Block, EveryRow, Key, ModeDependent, Stage, Storage};

/// Classes of `simulation/hydros`, in schema order.
pub const HYDRO_COLUMN_CLASSES: &[(&str, ColumnClass)] = &[
    ("scenario_id", Key),
    ("stage_id", Key),
    ("node_id", Key),
    ("block_id", Key),
    ("hydro_id", Key),
    ("turbined_m3s", Block),
    ("spillage_m3s", Block),
    ("outflow_m3s", Block),
    ("evaporation_m3s", ModeDependent),
    ("diverted_inflow_m3s", Block),
    ("diverted_outflow_m3s", Block),
    ("incremental_inflow_m3s", Stage),
    ("total_inflow_m3s", Block),
    ("storage_initial_hm3", Storage),
    ("storage_final_hm3", Storage),
    ("generation_mw", Block),
    ("generation_mwh", Block),
    ("equivalent_productivity_mw_per_m3s", Stage),
    ("accumulated_productivity_mw_per_m3s", Stage),
    ("incremental_inflow_energy_mw", Stage),
    ("stored_energy_initial_mwh", Storage),
    ("stored_energy_final_mwh", Storage),
    ("spillage_cost", Block),
    ("water_value_per_hm3", ModeDependent),
    ("storage_binding_code", Stage),
    ("operative_state_code", Stage),
    ("turbined_slack_m3s", Block),
    ("outflow_slack_below_m3s", Block),
    ("outflow_slack_above_m3s", Block),
    ("generation_slack_mw", Block),
    ("fpha_violation_mw", Block),
    ("storage_violation_below_hm3", Stage),
    ("filling_target_violation_hm3", Stage),
    ("evaporation_violation_pos_m3s", ModeDependent),
    ("evaporation_violation_neg_m3s", ModeDependent),
    ("inflow_nonnegativity_slack_m3s", Stage),
    ("water_withdrawal_violation_pos_m3s", Stage),
    ("water_withdrawal_violation_neg_m3s", Stage),
    ("integrated_equivalent_productivity_mw_per_m3s", Stage),
    ("integrated_accumulated_productivity_mw_per_m3s", Stage),
    ("stored_energy_initial_mw", Storage),
    ("stored_energy_final_mw", Storage),
    ("tailrace_flow_m3s", Block),
    ("tailrace_level_m", Block),
    ("net_head_m", Block),
    ("min_outflow_marginal_cost_per_hm3", Block),
    ("max_outflow_benefit_per_hm3", Block),
    ("min_turbined_marginal_cost_per_hm3", Block),
    ("max_turbined_benefit_per_hm3", Block),
    ("min_generation_marginal_cost_per_mwh", Block),
    ("max_generation_benefit_per_mwh", Block),
    ("min_storage_marginal_cost_per_hm3", Storage),
    ("max_storage_benefit_per_hm3", Storage),
    ("filling_target_marginal_cost_per_hm3", Stage),
    ("evaporation_marginal_cost_per_hm3", ModeDependent),
    ("turbinable_spillage_m3s", Block),
    ("non_turbinable_spillage_m3s", Block),
    ("spillage_energy_mw", Block),
    ("turbinable_spillage_energy_mw", Block),
    ("non_turbinable_spillage_energy_mw", Block),
];

/// Classes of `simulation/thermals`, in schema order.
pub const THERMAL_COLUMN_CLASSES: &[(&str, ColumnClass)] = &[
    ("scenario_id", Key),
    ("stage_id", Key),
    ("node_id", Key),
    ("block_id", Key),
    ("thermal_id", Key),
    ("generation_mw", Block),
    ("generation_mwh", Block),
    ("generation_cost", Block),
    ("is_anticipated", EveryRow),
    ("anticipated_committed_mw", Stage),
    ("anticipated_decision_mw", Stage),
    ("operative_state_code", EveryRow),
    ("min_generation_marginal_cost_per_mwh", Block),
    ("max_generation_benefit_per_mwh", Block),
    ("anticipated_decision_benefit_per_mwh", Stage),
    ("anticipated_committed_benefit_per_mwh", Stage),
];

/// A cell that is null on a row of its own class because the value does not
/// exist there. A test names each one by hand; the valid kinds are the tailrace
/// trio of a plant without a computed production function, an `anticipated_*`
/// value the extraction leaves null at that stage, a dual of a family
/// `exports.duals` does not turn on, a limit with no row at the stage (no finite
/// outflow cap, no plant floor or cap row, no filling target, no evaporation row,
/// the generation maximum of a cell with constant productivity), a plant outside
/// its commissioning window or before its filling, a decision or maturity row
/// that does not exist at the stage, the minimum storage price of a plant past
/// its filling on the block rows of a chronological stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NullException {
    /// Column name.
    pub column: &'static str,
    /// Hydro or thermal id.
    pub entity_id: i32,
    /// Stage id.
    pub stage_id: i32,
}

/// Whether `exceptions` names the cell. A test expects a value exactly where
/// `class.held(stage_row, chronological) && !is_named_null(..)`, and a null elsewhere.
#[must_use]
pub fn is_named_null(
    exceptions: &[NullException],
    column: &str,
    entity_id: i32,
    stage_id: i32,
) -> bool {
    exceptions
        .iter()
        .any(|e| e.column == column && e.entity_id == entity_id && e.stage_id == stage_id)
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::Schema;

    use super::{
        ColumnClass, HYDRO_COLUMN_CLASSES, NullException, THERMAL_COLUMN_CLASSES, is_named_null,
    };
    use crate::output::schemas::{hydros_schema, thermals_schema};

    fn assert_table_matches_schema(table: &[(&str, ColumnClass)], schema: &Schema) {
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let len = table.len().max(names.len());
        let first_difference =
            (0..len).find(|&i| table.get(i).map(|&(name, _)| name) != names.get(i).copied());
        assert!(
            first_difference.is_none(),
            "first difference at position {first_difference:?}: table {:?}, schema {:?}",
            first_difference.and_then(|i| table.get(i)),
            first_difference.and_then(|i| names.get(i)),
        );
    }

    #[test]
    fn the_hydros_table_lists_the_schema_columns_in_order() {
        assert_table_matches_schema(HYDRO_COLUMN_CLASSES, &hydros_schema());
    }

    #[test]
    fn the_thermals_table_lists_the_schema_columns_in_order() {
        assert_table_matches_schema(THERMAL_COLUMN_CLASSES, &thermals_schema());
    }

    #[test]
    fn each_class_names_its_rows_in_both_block_modes() {
        // (stage row parallel, stage row chronological, block row parallel, block row chronological)
        let truth = [
            (ColumnClass::Key, [true, true, true, true]),
            (ColumnClass::EveryRow, [true, true, true, true]),
            (ColumnClass::Block, [false, false, true, true]),
            (ColumnClass::Stage, [true, true, false, false]),
            (ColumnClass::Storage, [true, true, false, true]),
            (ColumnClass::ModeDependent, [true, false, false, true]),
        ];
        for (class, expected) in truth {
            let got = [
                class.held(true, false),
                class.held(true, true),
                class.held(false, false),
                class.held(false, true),
            ];
            assert_eq!(got, expected, "{class:?}");
        }
    }

    #[test]
    fn a_named_null_is_expected_only_at_its_column_entity_and_stage() {
        let exceptions = [NullException {
            column: "net_head_m",
            entity_id: 1,
            stage_id: 0,
        }];
        let class = ColumnClass::Block;
        let expected = |stage_row, chronological, entity, stage| {
            class.held(stage_row, chronological)
                && !is_named_null(&exceptions, "net_head_m", entity, stage)
        };
        for chronological in [false, true] {
            assert!(!expected(false, chronological, 1, 0));
            assert!(expected(false, chronological, 1, 1));
            assert!(expected(false, chronological, 2, 0));
            for (entity, stage) in [(1, 0), (1, 1), (2, 0)] {
                assert!(!expected(true, chronological, entity, stage));
            }
        }
    }
}
