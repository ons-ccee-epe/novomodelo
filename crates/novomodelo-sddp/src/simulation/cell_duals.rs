//! The duals of each hydro cell's own rows and turbine column, written into its
//! `hydro_bus_generation` rows.

use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, HydroCell, HydroSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::thermal_duals::per_hour;
use crate::simulation::types::SimulationHydroBusResult;

/// Write the cell duals each family `duals` exports into `cells`, laid out as
/// `extract_hydro_bus_generation` builds them: hydro-major, block-middle,
/// cell-minor. A family that is not exported stays `None`.
pub(crate) fn fill_hydro_cell_duals(
    cells: &mut [SimulationHydroBusResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    duals: &DualsExportConfig,
) {
    let min_turbine = duals.exports(DualFamily::MinTurbine);
    let min_generation = duals.exports(DualFamily::MinGeneration);
    let turbine_bounds =
        duals.exports(DualFamily::CellTurbineBounds) && !view.reduced_costs.is_empty();
    if !(min_turbine || min_generation || turbine_bounds) {
        return;
    }
    let geometry = spec.geometry;
    debug_assert_eq!(
        cells.len(),
        spec.hydro_cell_index.n_cells() * geometry.n_blks
    );
    let mut rows = cells.iter_mut();
    for h in 0..spec.entity_counts.hydro_ids.len() {
        let hydro_cells = spec.hydro_cell_index.cells_of(HydroSys::new(h));
        for b in 0..geometry.n_blks {
            let blk = BlockIdx::new(b);
            let rate = |value: f64| per_hour(value, spec.cost_scale_factor, spec.block_hours[b]);
            for c in hydro_cells.clone() {
                let Some(row) = rows.next() else {
                    return;
                };
                let cell = HydroCell::new(c);
                let d = &mut row.duals;
                if min_turbine {
                    d.min_turbine = Some(rate(view.dual[geometry.min_turbine_row(cell, blk)]));
                }
                if min_generation {
                    d.min_generation =
                        Some(rate(view.dual[geometry.min_generation_row(cell, blk)]));
                }
                if turbine_bounds {
                    d.turbine_bounds =
                        Some(rate(view.reduced_costs[geometry.turbine_col(cell, blk)]));
                }
            }
        }
    }
}
