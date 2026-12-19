//! The prices of each hydro plant's limits, written into its `hydros` rows.

use novomodelo_core::BlockMode;
use novomodelo_core::commissioning::Phase;
use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::HydroProductionPrices;

use crate::lp::builder::{evaporation_slot, evaporation_slot_count};
use crate::lp::indexer::{BlockIdx, Boundary, HydroSys};
use crate::simulation::extraction::{HydroReverseLookup, SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::{per_hm3, per_hour, split_signed};
use crate::simulation::types::{SimulationHydroBusResult, SimulationHydroResult};

/// The hydro families `exports.duals` turns on.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct HydroFamilies {
    outflow: bool,
    turbined: bool,
    generation: bool,
    storage: bool,
    filling_target: bool,
    evaporation: bool,
}

impl HydroFamilies {
    fn new(duals: &DualsExportConfig) -> Self {
        Self {
            outflow: duals.exports(DualFamily::HydroOutflow),
            turbined: duals.exports(DualFamily::HydroTurbined),
            generation: duals.exports(DualFamily::HydroGeneration),
            storage: duals.exports(DualFamily::HydroStorage),
            filling_target: duals.exports(DualFamily::FillingTarget),
            evaporation: duals.exports(DualFamily::HydroEvaporation),
        }
    }

    fn any(self) -> bool {
        self.outflow
            || self.turbined
            || self.generation
            || self.storage
            || self.filling_target
            || self.evaporation
    }
}

/// Write the price of each limit into `hydros`, laid out as `extract_hydros`
/// builds them: per hydro in system order, the stage row and then one row per
/// block. `cells` are the stage's `hydro_bus_generation` rows with their prices
/// already written. A family that `duals` does not export, a limit without a row
/// at the stage, and every limit of a plant before its filling or outside its
/// operating window stay `None`.
pub(crate) fn fill_hydro_limit_prices(
    hydros: &mut [SimulationHydroResult],
    cells: &[SimulationHydroBusResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
    duals: &DualsExportConfig,
) {
    let families = HydroFamilies::new(duals);
    let geometry = spec.geometry;
    let n_blks = geometry.n_blks;
    if !families.any() || n_blks == 0 {
        return;
    }
    debug_assert_eq!(hydros.len(), lookup.evap.len() * (n_blks + 1));
    let csf = spec.cost_scale_factor;
    let chronological = geometry.block_mode == BlockMode::Chronological;
    let n_evap_slots = evaporation_slot_count(geometry.block_mode, n_blks);
    let stage_hours: f64 = spec.block_hours.iter().sum();

    for (h, rows) in hydros.chunks_exact_mut(n_blks + 1).enumerate() {
        let hydro = HydroSys::new(h);
        let phase = spec.hydro_phase(hydro);
        if phase == Phase::PreFilling {
            continue;
        }
        let hydro_cells = spec.hydro_cell_index.cells_of(hydro);
        let filled_floor = lookup.filled_min_storage_floor[h];
        for (position, row) in rows.iter_mut().enumerate() {
            let prices = &mut row.limit_prices;
            let Some(b) = position.checked_sub(1) else {
                if families.storage {
                    let col = geometry.block_storage_col(spec.state, hydro, Boundary::Outgoing);
                    let (at_minimum, at_maximum) = split_signed(view.reduced_costs[col] * csf);
                    prices.max_storage_benefit_per_hm3 = Some(at_maximum);
                    // While filling, the column's lower bound is the physical zero.
                    prices.min_storage_marginal_cost_per_hm3 =
                        (phase == Phase::Operating).then(|| {
                            filled_floor.map_or(at_minimum, |local| {
                                let floor = view.dual[geometry.filled_min_storage_floor_row(local)];
                                split_signed(floor * csf).0
                            })
                        });
                }
                if families.filling_target {
                    prices.filling_target_marginal_cost_per_hm3 =
                        lookup.filling_target[h].map(|local| {
                            split_signed(view.dual[geometry.filling_target_row(local)] * csf).0
                        });
                }
                if families.evaporation && !chronological {
                    prices.evaporation_marginal_cost_per_hm3 = lookup.evap[h].map(|local| {
                        let slot = evaporation_slot(n_evap_slots, BlockIdx::new(0));
                        let dual = view.dual[geometry.evaporation_row(local, slot)];
                        // Adding 0.0 turns a negative zero into +0.0.
                        per_hm3(dual, csf, stage_hours) + 0.0
                    });
                }
                continue;
            };
            let blk = BlockIdx::new(b);
            let hours = spec.block_hours[b];
            if families.outflow {
                let floor = view.dual[geometry.min_outflow_row(hydro, blk)];
                prices.min_outflow_marginal_cost_per_hm3 =
                    Some(split_signed(per_hm3(floor, csf, hours)).0);
                let cap_row = geometry.max_outflow_row(hydro, blk);
                prices.max_outflow_benefit_per_hm3 = spec.template_row_upper[cap_row]
                    .is_finite()
                    .then(|| split_signed(per_hm3(view.dual[cap_row], csf, hours)).1);
            }
            if phase == Phase::Operating {
                prices.production = if hydro_cells.len() == 1 {
                    cells[hydro_cells.start * n_blks + b].limit_prices
                } else {
                    plant_row_prices(hydro, blk, families, view, spec, lookup)
                };
            }
            if !chronological {
                continue;
            }
            if families.storage {
                let end = Boundary::from_index(b + 1, n_blks);
                let col = geometry.block_storage_col(spec.state, hydro, end);
                let (at_minimum, at_maximum) = split_signed(view.reduced_costs[col] * csf);
                prices.max_storage_benefit_per_hm3 = Some(at_maximum);
                prices.min_storage_marginal_cost_per_hm3 =
                    (phase == Phase::Operating && filled_floor.is_none()).then_some(at_minimum);
            }
            if families.evaporation {
                prices.evaporation_marginal_cost_per_hm3 = lookup.evap[h].map(|local| {
                    let slot = evaporation_slot(n_evap_slots, blk);
                    let slot_hours = if n_evap_slots == 1 {
                        stage_hours
                    } else {
                        hours
                    };
                    let dual = view.dual[geometry.evaporation_row(local, slot)];
                    per_hm3(dual, csf, slot_hours) + 0.0
                });
            }
        }
    }
}

/// The turbined-flow and generation prices of a plant with several cells, from its
/// own floor and cap rows.
fn plant_row_prices(
    hydro: HydroSys,
    blk: BlockIdx,
    families: HydroFamilies,
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
) -> HydroProductionPrices {
    let geometry = spec.geometry;
    let csf = spec.cost_scale_factor;
    let hours = spec.block_hours[blk.get()];
    let floor = lookup.plant_floor[hydro.get()];
    let cap = lookup.plant_cap[hydro.get()];
    let mut prices = HydroProductionPrices::default();
    if families.turbined {
        prices.min_turbined_marginal_cost_per_hm3 = floor.map(|local| {
            let dual = view.dual[geometry.plant_min_turbine_row(local, blk)];
            split_signed(per_hm3(dual, csf, hours)).0
        });
        prices.max_turbined_benefit_per_hm3 = cap.map(|local| {
            let dual = view.dual[geometry.plant_max_turbine_row(local, blk)];
            split_signed(per_hm3(dual, csf, hours)).1
        });
    }
    if families.generation {
        prices.min_generation_marginal_cost_per_mwh = floor.map(|local| {
            let dual = view.dual[geometry.plant_min_generation_row(local, blk)];
            split_signed(per_hour(dual, csf, hours)).0
        });
        prices.max_generation_benefit_per_mwh = cap.map(|local| {
            let dual = view.dual[geometry.plant_max_generation_row(local, blk)];
            split_signed(per_hour(dual, csf, hours)).1
        });
    }
    prices
}
