//! The duals of the FPHA plane rows, written as `duals` records.

use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::{DualRowFamily, DualUnit};

use crate::lp::indexer::HydroCell;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::thermal_duals::per_hour;
use crate::simulation::types::SimulationDualResult;

/// One record per FPHA plane row of the stage, in row order: plant, then cell,
/// then block, then plane. A cell is named by its bus id, as in
/// `hydro_bus_generation`. Empty when `duals` does not export the `fpha` family.
pub(crate) fn fpha_plane_duals(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationDualResult> {
    let geometry = spec.geometry;
    if !duals.exports(DualFamily::Fpha) || geometry.fpha.is_empty() {
        return Vec::new();
    }
    debug_assert_eq!(
        geometry.fpha_plane_counts.len(),
        geometry.fpha_hydro_indices.len()
    );
    let n_blks = geometry.n_blks;
    let mut records = Vec::with_capacity(geometry.fpha.len());
    let mut row = geometry.fpha.start;
    for (&h, &n_planes) in geometry
        .fpha_hydro_indices
        .iter()
        .zip(&geometry.fpha_plane_counts)
    {
        let hydro_id = spec.entity_counts.hydro_ids[h.get()];
        for c in spec.hydro_cell_index.cells_of(h) {
            let bus_id = i32::from(spec.hydro_cell_index.bus_of(HydroCell::new(c)));
            for b in 0..n_blks {
                for plane in 0..n_planes {
                    records.push(SimulationDualResult {
                        stage_id,
                        #[allow(clippy::cast_possible_truncation)]
                        block_id: Some(b as u32),
                        family: DualRowFamily::Fpha,
                        entity_id: Some(hydro_id),
                        cell: Some(bus_id),
                        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                        element: Some(plane as i32),
                        dual: per_hour(view.dual[row], spec.cost_scale_factor, spec.block_hours[b]),
                        unit: Some(DualUnit::Mw),
                    });
                    row += 1;
                }
            }
        }
    }
    debug_assert_eq!(
        row, geometry.fpha.end,
        "FPHA plane rows walked off their family"
    );
    records
}
