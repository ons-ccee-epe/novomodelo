//! Selectors over simulation result rows that read a value by its row role, a block row or a
//! stage row, whichever layout the extraction writes.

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
pub fn held(value: impl Into<Option<f64>>) -> f64 {
    value.into().expect("the row holds no value")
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

/// The value as the `Option` a nullable column holds, for a comparison against it.
#[must_use]
pub fn optional(value: impl Into<Option<f64>>) -> Option<f64> {
    value.into()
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

/// The stage-level value of a hydro column: the stage row's when the hydro has a row with no
/// block, otherwise the value every block row holds, which must be equal bit for bit.
///
/// # Panics
///
/// Panics when the hydro has no rows, the value is null, or the block rows differ in bits.
#[must_use]
#[track_caller]
pub fn hydro_stage_value<V: Into<Option<f64>>>(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
    column: impl Fn(&SimulationHydroResult) -> V,
) -> f64 {
    assert!(
        rows.iter().any(|row| row.hydro_id == hydro_id),
        "no rows for hydro {hydro_id}"
    );
    if let Some(row) = hydro_stage_row(rows, hydro_id) {
        return present(column(row).into(), format!("hydro {hydro_id} stage row"));
    }
    let common = common_bits(
        format!("hydro {hydro_id}"),
        hydro_block_rows(rows, hydro_id).map(|row| (row.block_id, column(row).into())),
    );
    present(common, format!("hydro {hydro_id}"))
}

/// The stage-level value of a thermal column, with the two cases of [`hydro_stage_value`]. A
/// null is a value here: the anticipated columns are null for a thermal that is not anticipated.
///
/// # Panics
///
/// Panics when the thermal has no rows or its block rows differ in bits.
#[must_use]
#[track_caller]
pub fn thermal_stage_value<V: Into<Option<f64>>>(
    rows: &[SimulationThermalResult],
    thermal_id: i32,
    column: impl Fn(&SimulationThermalResult) -> V,
) -> Option<f64> {
    assert!(
        rows.iter().any(|row| row.thermal_id == thermal_id),
        "no rows for thermal {thermal_id}"
    );
    if let Some(row) = rows
        .iter()
        .find(|row| row.thermal_id == thermal_id && row.block_id.is_none())
    {
        return column(row).into();
    }
    common_bits(
        format!("thermal {thermal_id}"),
        thermal_block_rows(rows, thermal_id).map(|row| (row.block_id, column(row).into())),
    )
}

/// The value of a hydro column at `block`: the block row's when it holds one, otherwise the
/// stage row's.
///
/// # Panics
///
/// Panics when the hydro has no row at the block, or neither row holds a value.
#[must_use]
#[track_caller]
pub fn hydro_value_at_block<V: Into<Option<f64>>>(
    rows: &[SimulationHydroResult],
    hydro_id: i32,
    block: u32,
    column: impl Fn(&SimulationHydroResult) -> V,
) -> f64 {
    if let Some(value) = column(hydro_block_row(rows, hydro_id, block)).into() {
        return value;
    }
    match hydro_stage_row(rows, hydro_id) {
        Some(row) => present(
            column(row).into(),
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

#[track_caller]
fn common_bits(
    entity: impl Display,
    values: impl Iterator<Item = (Option<u32>, Option<f64>)>,
) -> Option<f64> {
    let mut common: Option<Option<f64>> = None;
    for (block, value) in values {
        match common {
            None => common = Some(value),
            Some(first) => assert_eq!(
                first.map(f64::to_bits),
                value.map(f64::to_bits),
                "{entity} block {block:?}: the block rows differ in bits"
            ),
        }
    }
    common.flatten()
}

#[cfg(test)]
mod tests {
    use super::{held, hydro_block_rows, hydro_stage_value, hydro_value_at_block};
    use crate::simulation::types::SimulationHydroResult;

    fn row(block_id: Option<u32>, evaporation_m3s: Option<f64>) -> SimulationHydroResult {
        SimulationHydroResult {
            stage_id: 0,
            block_id,
            hydro_id: 7,
            turbined_m3s: 0.0,
            spillage_m3s: 0.0,
            evaporation_m3s,
            diverted_inflow_m3s: None,
            diverted_outflow_m3s: None,
            incremental_inflow_m3s: 0.0,
            inflow_m3s: 0.0,
            storage_initial_hm3: 0.0,
            storage_final_hm3: 0.0,
            generation_mw: 0.0,
            equivalent_productivity_mw_per_m3s: 0.0,
            accumulated_productivity_mw_per_m3s: 0.0,
            incremental_inflow_energy_mw: 0.0,
            stored_energy_initial_mwh: 0.0,
            stored_energy_final_mwh: 0.0,
            spillage_cost: 0.0,
            water_value_per_hm3: 0.0,
            storage_binding_code: 0,
            operative_state_code: 0,
            turbined_slack_m3s: 0.0,
            outflow_slack_below_m3s: 0.0,
            outflow_slack_above_m3s: 0.0,
            generation_slack_mw: 0.0,
            fpha_violation_mw: 0.0,
            storage_violation_below_hm3: 0.0,
            filling_target_violation_hm3: 0.0,
            evaporation_violation_pos_m3s: 0.0,
            evaporation_violation_neg_m3s: 0.0,
            inflow_nonnegativity_slack_m3s: 0.0,
            water_withdrawal_violation_pos_m3s: 0.0,
            water_withdrawal_violation_neg_m3s: 0.0,
            integrated_equivalent_productivity_mw_per_m3s: 0.0,
            integrated_accumulated_productivity_mw_per_m3s: 0.0,
            stored_energy_initial_mw: 0.0,
            stored_energy_final_mw: 0.0,
            tailrace_flow_m3s: None,
            tailrace_level_m: None,
            net_head_m: None,
        }
    }

    fn blocks(evaporation: [Option<f64>; 3]) -> Vec<SimulationHydroResult> {
        (0..3_u32)
            .zip(evaporation)
            .map(|(block, value)| row(Some(block), value))
            .collect()
    }

    #[test]
    fn held_reads_a_plain_value_and_a_present_option() {
        assert_eq!(held(-0.0_f64).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(held(Some(2.5)).to_bits(), 2.5_f64.to_bits());
    }

    #[test]
    #[should_panic(expected = "the row holds no value")]
    fn held_panics_on_a_null_value() {
        let _ = held(None::<f64>);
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
    fn stage_value_of_block_rows_requires_equal_bits() {
        let equal = blocks([Some(3.0), Some(3.0), Some(3.0)]);
        assert_eq!(
            hydro_stage_value(&equal, 7, |r| r.evaporation_m3s).to_bits(),
            3.0_f64.to_bits()
        );

        let differing = blocks([Some(3.0), Some(3.0), Some(4.0)]);
        let outcome =
            std::panic::catch_unwind(|| hydro_stage_value(&differing, 7, |r| r.evaporation_m3s));
        assert!(
            outcome.is_err(),
            "block rows with two values have no stage value"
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
