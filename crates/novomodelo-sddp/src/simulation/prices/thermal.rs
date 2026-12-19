//! The price of each thermal plant's active generation bound, written into its
//! `thermals` rows.

use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, ThermalSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::per_hour;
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
    if !duals.exports(DualFamily::ThermalGenerationBounds) || n_blks == 0 {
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
