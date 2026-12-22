//! Selectors over simulation result rows that read a value by its row role, a block row or the
//! stage row.

#![expect(
    clippy::panic,
    reason = "a selector fails the calling test at the caller's line with the entity and the reason"
)]

use std::fmt::Display;

use crate::simulation::types::{SimulationHydroResult, SimulationThermalResult};

/// The value of a column that holds one.
///
/// # Panics
///
/// Panics on a null.
#[must_use]
#[track_caller]
#[expect(
    clippy::expect_used,
    reason = "a null here fails the calling test at the caller's line"
)]
pub fn held(value: Option<f64>) -> f64 {
    value.expect("the row holds no value")
}

/// [`held`] for an `i8` code column.
///
/// # Panics
///
/// Panics on a null.
#[must_use]
#[track_caller]
#[expect(
    clippy::expect_used,
    reason = "a null here fails the calling test at the caller's line"
)]
pub fn held_code(value: impl Into<Option<i8>>) -> i8 {
    value.into().expect("the row holds no value")
}

/// The rows of `hydro_id` with a block, in the order given.
pub fn hydro_block_rows(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
) -> impl Iterator<Item = &SimulationHydroResult> {
    rows.iter()
        .filter(move |row| row.hydro_id == hydro_id && row.block_id.is_some())
}

/// The rows of `thermal_id` with a block, in the order given.
pub fn thermal_block_rows(
    rows: &[SimulationThermalResult],
    thermal_id: i32,
) -> impl Iterator<Item = &SimulationThermalResult> {
    rows.iter()
        .filter(move |row| row.thermal_id == thermal_id && row.block_id.is_some())
}

/// The row of `hydro_id` at `block`.
///
/// # Panics
///
/// Panics when the hydro has no row at the block.
#[must_use]
#[track_caller]
pub fn hydro_block_row(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
    block: u32,
) -> &SimulationHydroResult {
    match hydro_block_rows(rows, hydro_id).find(|row| row.block_id == Some(block)) {
        Some(row) => row,
        None => panic!("hydro {hydro_id}: no row at block {block}"),
    }
}

/// The stage-level value of a hydro column, read from its stage row.
///
/// # Panics
///
/// Panics when the hydro has no rows, no stage row, or the stage row's value is null.
#[must_use]
#[track_caller]
pub fn hydro_stage_value(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
    column: impl Fn(&SimulationHydroResult) -> Option<f64>,
) -> f64 {
    assert!(
        rows.iter().any(|row| row.hydro_id == hydro_id),
        "no rows for hydro {hydro_id}"
    );
    match hydro_stage_row(rows, hydro_id) {
        Some(row) => present(column(row), format!("hydro {hydro_id} stage row")),
        None => panic!("hydro {hydro_id} has no stage row"),
    }
}

/// The stage-level value of a thermal column, read from its stage row. A null is a value here, and
/// so is the absence of a stage row: a plain thermal has none, and the anticipated columns are null
/// for a thermal that is not anticipated.
///
/// # Panics
///
/// Panics when the thermal has no rows.
#[must_use]
#[track_caller]
pub fn thermal_stage_value(
    rows: &[SimulationThermalResult],
    thermal_id: i32,
    column: impl Fn(&SimulationThermalResult) -> Option<f64>,
) -> Option<f64> {
    assert!(
        rows.iter().any(|row| row.thermal_id == thermal_id),
        "no rows for thermal {thermal_id}"
    );
    rows.iter()
        .find(|row| row.thermal_id == thermal_id && row.block_id.is_none())
        .and_then(column)
}

/// The value of a hydro column at `block`: the block row's when it holds one, otherwise the
/// stage row's.
///
/// # Panics
///
/// Panics when the hydro has no row at the block, or neither row holds a value.
#[must_use]
#[track_caller]
pub fn hydro_value_at_block(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
    block: u32,
    column: impl Fn(&SimulationHydroResult) -> Option<f64>,
) -> f64 {
    if let Some(value) = column(hydro_block_row(rows, hydro_id, block)) {
        return value;
    }
    match hydro_stage_row(rows, hydro_id) {
        Some(row) => present(
            column(row),
            format!("hydro {hydro_id} block {block} and its stage row"),
        ),
        None => {
            panic!("hydro {hydro_id} block {block}: the row holds no value and no stage row exists")
        }
    }
}

fn hydro_stage_row(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
) -> Option<&SimulationHydroResult> {
    rows.iter()
        .find(|row| row.hydro_id == hydro_id && row.block_id.is_none())
}

#[track_caller]
fn present(value: Option<f64>, entity: impl Display) -> f64 {
    match value {
        Some(value) => value,
        None => panic!("{entity}: the row holds no value"),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        held, hydro_block_rows, hydro_stage_value, hydro_value_at_block, thermal_stage_value,
    };
    use crate::simulation::types::{SimulationHydroResult, SimulationThermalResult};
    use novomodelo_io::output::simulation_writer::{HydroLimitPrices, HydroSpillageSplit};

    fn row(block_id: Option<u32>, evaporation_m3s: Option<f64>) -> SimulationHydroResult {
        SimulationHydroResult {
            stage_id: 0,
            block_id,
            hydro_id: 7,
            turbined_m3s: Some(0.0),
            spillage_m3s: Some(0.0),
            evaporation_m3s,
            diverted_inflow_m3s: None,
            diverted_outflow_m3s: None,
            incremental_inflow_m3s: Some(0.0),
            total_inflow_m3s: Some(0.0),
            storage_initial_hm3: Some(0.0),
            storage_final_hm3: Some(0.0),
            generation_mw: Some(0.0),
            equivalent_productivity_mw_per_m3s: Some(0.0),
            accumulated_productivity_mw_per_m3s: Some(0.0),
            incremental_inflow_energy_mw: Some(0.0),
            stored_energy_initial_mwh: Some(0.0),
            stored_energy_final_mwh: Some(0.0),
            spillage_cost: Some(0.0),
            water_value_per_hm3: Some(0.0),
            storage_binding_code: Some(0),
            operative_state_code: Some(0),
            turbined_slack_m3s: Some(0.0),
            outflow_slack_below_m3s: Some(0.0),
            outflow_slack_above_m3s: Some(0.0),
            generation_slack_mw: Some(0.0),
            fpha_violation_mw: Some(0.0),
            storage_violation_below_hm3: Some(0.0),
            filling_target_violation_hm3: Some(0.0),
            evaporation_violation_pos_m3s: Some(0.0),
            evaporation_violation_neg_m3s: Some(0.0),
            inflow_nonnegativity_slack_m3s: Some(0.0),
            water_withdrawal_violation_pos_m3s: Some(0.0),
            water_withdrawal_violation_neg_m3s: Some(0.0),
            integrated_equivalent_productivity_mw_per_m3s: Some(0.0),
            integrated_accumulated_productivity_mw_per_m3s: Some(0.0),
            stored_energy_initial_mw: Some(0.0),
            stored_energy_final_mw: Some(0.0),
            tailrace_flow_m3s: None,
            tailrace_level_m: None,
            net_head_m: None,
            limit_prices: HydroLimitPrices::default(),
            spillage_split: HydroSpillageSplit::default(),
        }
    }

    fn blocks(evaporation: [Option<f64>; 3]) -> Vec<SimulationHydroResult> {
        (0..3_u32)
            .zip(evaporation)
            .map(|(block, value)| row(Some(block), value))
            .collect()
    }

    fn plain_thermal_blocks() -> Vec<SimulationThermalResult> {
        (0..3_u32)
            .map(|block| SimulationThermalResult {
                stage_id: 0,
                block_id: Some(block),
                thermal_id: 4,
                generation_mw: Some(5.0),
                generation_cost: Some(0.0),
                is_anticipated: false,
                anticipated_committed_mw: None,
                anticipated_decision_mw: None,
                operative_state_code: 0,
                min_generation_marginal_cost_per_mwh: None,
                max_generation_benefit_per_mwh: None,
                anticipated_decision_benefit_per_mwh: None,
                anticipated_committed_benefit_per_mwh: None,
            })
            .collect()
    }

    #[test]
    fn held_reads_a_present_value() {
        assert_eq!(held(Some(-0.0_f64)).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(held(Some(2.5)).to_bits(), 2.5_f64.to_bits());
    }

    #[test]
    #[should_panic(expected = "has no stage row")]
    fn stage_value_panics_without_a_stage_row() {
        let rows = blocks([None, None, None]);

        let _ = hydro_stage_value(&rows, 7, |r| r.storage_final_hm3);
    }

    #[test]
    fn thermal_stage_value_is_absent_for_a_plain_thermal() {
        let rows = plain_thermal_blocks();

        assert_eq!(
            thermal_stage_value(&rows, 4, |r| r.anticipated_decision_mw),
            None
        );
    }

    #[test]
    #[should_panic(expected = "the row holds no value")]
    fn held_panics_on_a_null_value() {
        let _ = held(None);
    }

    #[test]
    fn stage_value_reads_the_stage_row_when_one_exists() {
        let mut rows = blocks([None, None, None]);
        rows.push(row(None, Some(7.0)));

        assert_eq!(
            hydro_stage_value(&rows, 7, |r| r.evaporation_m3s).to_bits(),
            7.0_f64.to_bits()
        );
        assert_eq!(
            hydro_value_at_block(&rows, 7, 1, |r| r.evaporation_m3s).to_bits(),
            7.0_f64.to_bits()
        );
    }

    #[test]
    fn block_rows_leave_the_stage_row_out() {
        let mut rows = blocks([Some(1.0), Some(2.0), Some(3.0)]);
        rows.push(row(None, Some(7.0)));

        let selected: Vec<_> = hydro_block_rows(&rows, 7).map(|r| r.block_id).collect();

        assert_eq!(selected, [Some(0), Some(1), Some(2)]);
    }
}
