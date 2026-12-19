//! The duals of the FPHA plane rows, written as `duals` records.

use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::{DualRowFamily, DualUnit};

use crate::hydro_models::ProductionModelSet;
use crate::lp::builder::fpha_cursor::for_each_fpha_plane;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::per_hour;
use crate::simulation::types::SimulationDualResult;

/// One record per FPHA plane row of the stage, in row order: plant, then cell,
/// then block, then plane. A cell is named by its bus id, as in
/// `hydro_bus_generation`; a plane by its declared id, or its position when the
/// planes were computed. Empty when `duals` does not export the `fpha` family.
pub(crate) fn fpha_plane_duals(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    production_models: &ProductionModelSet,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationDualResult> {
    let geometry = spec.geometry;
    if !duals.exports(DualFamily::Fpha) || geometry.fpha.is_empty() {
        return Vec::new();
    }
    let mut records = Vec::with_capacity(geometry.fpha.len());
    for_each_fpha_plane(
        geometry,
        spec.hydro_cell_index,
        production_models,
        spec.stage_index,
        |visit, _plane| {
            let hydro = visit.plant.get();
            let block = visit.blk.get();
            records.push(SimulationDualResult {
                stage_id,
                #[allow(clippy::cast_possible_truncation)]
                block_id: Some(block as u32),
                family: DualRowFamily::Fpha,
                entity_id: Some(spec.entity_counts.hydro_ids[hydro]),
                cell: Some(i32::from(spec.hydro_cell_index.bus_of(visit.cell))),
                element: Some(production_models.plane_id(hydro, spec.stage_index, visit.plane)),
                dual: per_hour(
                    view.dual[visit.row],
                    spec.cost_scale_factor,
                    spec.block_hours[block],
                ),
                unit: Some(DualUnit::Mw),
            });
        },
    );
    records
}
