//! The duals of the stage's cut rows, written as `duals` records.

use novomodelo_io::output::simulation_writer::DualRowFamily;

use crate::simulation::types::SimulationDualResult;

/// One record per `(slot, dual)` cut row of the solved LP, in LP row order:
/// `element` is the cut's pool slot, the `slot_index` of the exported policy. The
/// dual stays as the solver gives it: a cut row bounds the scaled cost-to-go by a
/// scaled intercept, so its dual is a pure number and takes no cost scale.
pub(crate) fn cut_duals(stage_id: u32, rows: &[(usize, f64)]) -> Vec<SimulationDualResult> {
    rows.iter()
        .map(|&(slot, dual)| SimulationDualResult {
            stage_id,
            block_id: None,
            family: DualRowFamily::Cuts,
            entity_id: None,
            cell: None,
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            element: Some(slot as i32),
            dual,
            unit: None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::cut_duals;
    use novomodelo_io::output::simulation_writer::DualRowFamily;

    #[test]
    fn one_record_per_cut_row_keyed_by_its_slot() {
        let records = cut_duals(4, &[(7, 0.25), (2, 0.0), (5, 0.75)]);

        let keys: Vec<_> = records.iter().map(|r| (r.element, r.dual)).collect();
        assert_eq!(keys, [(Some(7), 0.25), (Some(2), 0.0), (Some(5), 0.75)]);
        assert!(records.iter().all(|r| r.stage_id == 4
            && r.family == DualRowFamily::Cuts
            && r.block_id.is_none()
            && r.entity_id.is_none()
            && r.cell.is_none()
            && r.unit.is_none()));
    }
}
