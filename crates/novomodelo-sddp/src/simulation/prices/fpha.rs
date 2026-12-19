//! The prices of the FPHA plane rows, written as `fpha_active_planes`.

use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::hydro_models::ProductionModelSet;
use crate::lp::builder::fpha_cursor::for_each_fpha_plane;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::per_hour;
use crate::simulation::types::SimulationFphaActivePlaneResult;

/// One record per FPHA plane row whose price differs from zero, in row order:
/// plant, then cell, then block, then plane. A cell is named by its bus id, as in
/// `hydro_bus_generation`; a plane by its declared id, or its position when the
/// planes were computed. Empty when `duals` does not export the family.
pub(crate) fn fpha_active_planes(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    production_models: &ProductionModelSet,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationFphaActivePlaneResult> {
    let geometry = spec.geometry;
    if !duals.exports(DualFamily::FphaActivePlanes) || geometry.fpha.is_empty() {
        return Vec::new();
    }
    let mut records = Vec::new();
    for_each_fpha_plane(
        geometry,
        spec.hydro_cell_index,
        production_models,
        spec.stage_index,
        |visit, _plane| {
            let hydro = visit.plant.get();
            let block = visit.blk.get();
            // A plane row bounds the generation from above, so its dual is not positive.
            let plane_benefit_per_mwh = -per_hour(
                view.dual[visit.row],
                spec.cost_scale_factor,
                spec.block_hours[block],
            );
            if plane_benefit_per_mwh == 0.0 {
                return;
            }
            records.push(SimulationFphaActivePlaneResult {
                stage_id,
                #[allow(clippy::cast_possible_truncation)]
                block_id: block as u32,
                hydro_id: spec.entity_counts.hydro_ids[hydro],
                bus_id: i32::from(spec.hydro_cell_index.bus_of(visit.cell)),
                plane_id: production_models.plane_id(hydro, spec.stage_index, visit.plane),
                plane_benefit_per_mwh,
            });
        },
    );
    records
}
