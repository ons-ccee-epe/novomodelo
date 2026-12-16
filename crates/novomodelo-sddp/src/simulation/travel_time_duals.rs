//! The duals of the water travel-time rows, written as `duals` records.

use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::{DualRowFamily, DualUnit};

use crate::lp::builder::RowFamily;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::types::SimulationDualResult;

/// One record per transit-bucket definition row of the stage, in row order,
/// naming the hydro and the bucket's lag. A volume row: the dual is not divided
/// by hours. Empty when `duals` does not export the `travel_time` family.
pub(crate) fn travel_time_duals(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationDualResult> {
    let geometry = spec.geometry;
    let entities = &geometry.sparse_row_entities.transit_bucket;
    if !duals.exports(DualFamily::TravelTime) || entities.is_empty() {
        return Vec::new();
    }
    let rows = geometry.row_family(RowFamily::TransitBucketDefinition);
    debug_assert_eq!(rows.len(), entities.len());
    rows.zip(entities)
        .map(|(row, &(hydro, lag))| SimulationDualResult {
            stage_id,
            block_id: None,
            family: DualRowFamily::TravelTime,
            entity_id: Some(spec.entity_counts.hydro_ids[hydro.get()]),
            cell: None,
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            element: Some(lag as i32),
            dual: view.dual[row] * spec.cost_scale_factor,
            unit: Some(DualUnit::Hm3),
        })
        .collect()
}
