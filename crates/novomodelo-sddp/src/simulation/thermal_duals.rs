//! The price of each thermal plant's active generation bound, written into its
//! `thermals` rows.

use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, ThermalSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::types::SimulationThermalResult;

/// Write the reduced cost of each generation column into `thermals`, laid out as
/// `extract_thermals` builds them: one run of `geometry.n_blks` rows per thermal,
/// in system order. Left `None` when `duals` does not export the
/// `thermal_generation_bounds` family.
pub(crate) fn fill_thermal_generation_bounds_duals(
    thermals: &mut [SimulationThermalResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    duals: &DualsExportConfig,
) {
    let n_blks = spec.geometry.n_blks;
    if !duals.exports(DualFamily::ThermalGenerationBounds)
        || n_blks == 0
        || view.reduced_costs.is_empty()
    {
        return;
    }
    debug_assert_eq!(
        thermals.len(),
        spec.entity_counts.thermal_ids.len() * n_blks
    );
    for (t, rows) in thermals.chunks_exact_mut(n_blks).enumerate() {
        for (b, row) in rows.iter_mut().enumerate() {
            let col = spec
                .geometry
                .thermal_col(ThermalSys::new(t), BlockIdx::new(b));
            row.generation_bounds_dual = Some(per_hour(
                view.reduced_costs[col],
                spec.cost_scale_factor,
                spec.block_hours[b],
            ));
        }
    }
}

/// A rate column's reduced cost in currency per unit-hour, the `spot_price`
/// rule: `reduced_cost · cost_scale_factor / hours`.
pub(crate) fn per_hour(reduced_cost: f64, cost_scale_factor: f64, hours: f64) -> f64 {
    if hours > 0.0 {
        reduced_cost * cost_scale_factor / hours
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::per_hour;

    #[test]
    fn a_generation_reduced_cost_is_rescaled_by_the_cost_scale_and_divided_by_the_block_hours() {
        assert_eq!(per_hour(-6.0, 10.0, 3.0), -20.0);
    }

    #[test]
    fn a_block_without_hours_reads_zero() {
        assert_eq!(per_hour(6.0, 10.0, 0.0), 0.0);
    }
}
