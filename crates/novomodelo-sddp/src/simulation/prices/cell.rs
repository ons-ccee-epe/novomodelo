//! The prices of each hydro cell's turbined-flow and generation limits, written
//! into its `hydro_bus_generation` rows.

use novomodelo_core::commissioning::Phase;
use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, FphaCellLocal, HydroCell, HydroSys};
use crate::simulation::extraction::{HydroReverseLookup, SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::{per_hm3, per_hour, split_signed};
use crate::simulation::types::SimulationHydroBusResult;

/// Write the price of each limit into `cells`, laid out as
/// `extract_hydro_bus_generation` builds them: hydro-major, block-middle,
/// cell-minor. A family that `duals` does not export stays `None`, and so does
/// every price of a plant that is not operating at the stage.
pub(crate) fn fill_hydro_cell_limit_prices(
    cells: &mut [SimulationHydroBusResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
    duals: &DualsExportConfig,
) {
    let turbined = duals.exports(DualFamily::HydroTurbined);
    let generation = duals.exports(DualFamily::HydroGeneration);
    if !(turbined || generation) {
        return;
    }
    let geometry = spec.geometry;
    let n_blks = geometry.n_blks;
    debug_assert_eq!(cells.len(), spec.hydro_cell_index.n_cells() * n_blks);
    let csf = spec.cost_scale_factor;
    for h in 0..spec.entity_counts.hydro_ids.len() {
        let hydro = HydroSys::new(h);
        if spec.hydro_phase(hydro) != Phase::Operating {
            continue;
        }
        let hydro_cells = spec.hydro_cell_index.cells_of(hydro);
        let n_cells = hydro_cells.len();
        let first_row = hydro_cells.start * n_blks;
        let fpha_start = lookup.fpha[h].map(|local| lookup.fpha_cell_local_start[local.get()]);
        for b in 0..n_blks {
            let blk = BlockIdx::new(b);
            let hours = spec.block_hours[b];
            for (offset, c) in hydro_cells.clone().enumerate() {
                let cell = HydroCell::new(c);
                let prices = &mut cells[first_row + b * n_cells + offset].limit_prices;
                if turbined {
                    let floor = view.dual[geometry.min_turbine_row(cell, blk)];
                    let column = view.reduced_costs[geometry.turbine_col(cell, blk)];
                    prices.min_turbined_marginal_cost_per_hm3 =
                        Some(split_signed(per_hm3(floor, csf, hours)).0);
                    prices.max_turbined_benefit_per_hm3 =
                        Some(split_signed(per_hm3(column, csf, hours)).1);
                }
                if generation {
                    let floor = view.dual[geometry.min_generation_row(cell, blk)];
                    prices.min_generation_marginal_cost_per_mwh =
                        Some(split_signed(per_hour(floor, csf, hours)).0);
                    prices.max_generation_benefit_per_mwh = fpha_start.map(|start| {
                        let col = geometry.generation_col(FphaCellLocal::new(start + offset), blk);
                        split_signed(per_hour(view.reduced_costs[col], csf, hours)).1
                    });
                }
            }
        }
    }
}
