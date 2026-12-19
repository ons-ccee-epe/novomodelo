//! The duals of the stage's cut rows, written as `cut_weights`.

use crate::simulation::types::SimulationCutWeightResult;

/// One record per `(policy slot, dual)` cut row of the solved LP, in LP row order,
/// zero weights included. The dual stays as the solver gives it: a cut row bounds
/// the scaled cost-to-go by a scaled intercept, so its dual is a pure number and
/// takes no cost scale.
pub(crate) fn cut_weights(stage_id: u32, rows: &[(usize, f64)]) -> Vec<SimulationCutWeightResult> {
    rows.iter()
        .map(|&(slot, dual)| SimulationCutWeightResult {
            stage_id,
            #[allow(clippy::cast_possible_truncation)]
            slot_index: slot as u32,
            // Adding +0.0 writes a solver's -0.0 as +0.0.
            weight: dual + 0.0,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::cut_weights;

    #[test]
    fn one_record_per_cut_row_keyed_by_its_slot_with_zeros_positive() {
        let records = cut_weights(4, &[(7, 0.25), (2, -0.0), (5, 0.75)]);

        let rows: Vec<_> = records
            .iter()
            .map(|r| (r.stage_id, r.slot_index, r.weight.to_bits()))
            .collect();
        assert_eq!(
            rows,
            [
                (4, 7, 0.25_f64.to_bits()),
                (4, 2, 0.0_f64.to_bits()),
                (4, 5, 0.75_f64.to_bits()),
            ]
        );
    }
}
