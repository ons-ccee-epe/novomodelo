//! The duals of each hydro plant's own rows, written into its `hydros` rows.

use novomodelo_core::BlockMode;
use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::builder::{evaporation_slot, evaporation_slot_count};
use crate::lp::indexer::{BlockIdx, Boundary, HydroSys};
use crate::simulation::extraction::{HydroReverseLookup, SolutionView, StageExtractionSpec};
use crate::simulation::types::SimulationHydroResult;

/// The hydro row families `exports.duals` turns on.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct HydroDualFamilies {
    evaporation: bool,
    min_outflow: bool,
    max_outflow: bool,
    plant_min_turbine: bool,
    plant_min_generation: bool,
    plant_max_turbine: bool,
    plant_max_generation: bool,
    filling_target: bool,
    filled_min_storage_floor: bool,
    storage_bounds: bool,
}

impl HydroDualFamilies {
    fn new(duals: &DualsExportConfig) -> Self {
        Self {
            evaporation: duals.exports(DualFamily::Evaporation),
            min_outflow: duals.exports(DualFamily::MinOutflow),
            max_outflow: duals.exports(DualFamily::MaxOutflow),
            plant_min_turbine: duals.exports(DualFamily::PlantMinTurbine),
            plant_min_generation: duals.exports(DualFamily::PlantMinGeneration),
            plant_max_turbine: duals.exports(DualFamily::PlantMaxTurbine),
            plant_max_generation: duals.exports(DualFamily::PlantMaxGeneration),
            filling_target: duals.exports(DualFamily::FillingTarget),
            filled_min_storage_floor: duals.exports(DualFamily::FilledMinStorageFloor),
            storage_bounds: duals.exports(DualFamily::StorageBounds),
        }
    }

    fn any(self) -> bool {
        self.evaporation
            || self.min_outflow
            || self.max_outflow
            || self.plant_min_turbine
            || self.plant_min_generation
            || self.plant_max_turbine
            || self.plant_max_generation
            || self.filling_target
            || self.filled_min_storage_floor
            || self.storage_bounds
    }
}

/// A row dual in currency per unit of the row: `dual · cost_scale_factor`,
/// divided by `hours` for a rate row (the `spot_price` rule) and undivided for a
/// volume row (the `water_value_per_hm3` rule).
struct RowDualReader<'a> {
    dual: &'a [f64],
    cost_scale_factor: f64,
}

impl RowDualReader<'_> {
    fn volume(&self, row: usize) -> f64 {
        self.dual[row] * self.cost_scale_factor
    }

    fn rate(&self, row: usize, hours: f64) -> f64 {
        if hours > 0.0 {
            self.dual[row] * self.cost_scale_factor / hours
        } else {
            0.0
        }
    }
}

/// Write the duals of each family `duals` exports into `hydros`, laid out as
/// `extract_hydros` builds them: one run of `geometry.n_blks` rows per hydro, in
/// system order. A family that is not exported, or a row the plant does not have
/// at the stage, stays `None`.
pub(crate) fn fill_hydro_row_duals(
    hydros: &mut [SimulationHydroResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    lookup: &HydroReverseLookup,
    duals: &DualsExportConfig,
) {
    let families = HydroDualFamilies::new(duals);
    let geometry = spec.geometry;
    let n_blks = geometry.n_blks;
    if !families.any() || n_blks == 0 {
        return;
    }
    debug_assert_eq!(hydros.len(), lookup.evap.len() * n_blks);
    let reader = RowDualReader {
        dual: view.dual,
        cost_scale_factor: spec.cost_scale_factor,
    };
    let n_evap_slots = evaporation_slot_count(geometry.block_mode, n_blks);
    let stage_hours: f64 = spec.block_hours.iter().sum();

    for (h, rows) in hydros.chunks_exact_mut(n_blks).enumerate() {
        let hydro = HydroSys::new(h);
        for (b, row) in rows.iter_mut().enumerate() {
            let blk = BlockIdx::new(b);
            let block_hours = spec.block_hours[b];
            let d = &mut row.duals;
            if families.evaporation {
                d.evaporation = lookup.evap[h].map(|local| {
                    let slot = evaporation_slot(n_evap_slots, blk);
                    let hours = if n_evap_slots == 1 {
                        stage_hours
                    } else {
                        block_hours
                    };
                    reader.rate(geometry.evaporation_row(local, slot), hours)
                });
            }
            if families.min_outflow {
                d.min_outflow =
                    Some(reader.rate(geometry.min_outflow_row(hydro, blk), block_hours));
            }
            if families.max_outflow {
                d.max_outflow =
                    Some(reader.rate(geometry.max_outflow_row(hydro, blk), block_hours));
            }
            if families.plant_min_turbine {
                d.plant_min_turbine = lookup.plant_floor[h].map(|local| {
                    reader.rate(geometry.plant_min_turbine_row(local, blk), block_hours)
                });
            }
            if families.plant_min_generation {
                d.plant_min_generation = lookup.plant_floor[h].map(|local| {
                    reader.rate(geometry.plant_min_generation_row(local, blk), block_hours)
                });
            }
            if families.plant_max_turbine {
                d.plant_max_turbine = lookup.plant_cap[h].map(|local| {
                    reader.rate(geometry.plant_max_turbine_row(local, blk), block_hours)
                });
            }
            if families.plant_max_generation {
                d.plant_max_generation = lookup.plant_cap[h].map(|local| {
                    reader.rate(geometry.plant_max_generation_row(local, blk), block_hours)
                });
            }
            if families.filling_target {
                d.filling_target = lookup.filling_target[h]
                    .map(|local| reader.volume(geometry.filling_target_row(local)));
            }
            if families.filled_min_storage_floor {
                d.filled_min_storage_floor = lookup.filled_min_storage_floor[h]
                    .map(|local| reader.volume(geometry.filled_min_storage_floor_row(local)));
            }
            if families.storage_bounds && !view.reduced_costs.is_empty() {
                let end = match geometry.block_mode {
                    BlockMode::Chronological => Boundary::from_index(b + 1, n_blks),
                    BlockMode::Parallel => Boundary::Outgoing,
                };
                let col = geometry.block_storage_col(spec.state, hydro, end);
                d.storage_bounds = Some(view.reduced_costs[col] * spec.cost_scale_factor);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RowDualReader;

    #[test]
    fn a_rate_row_dual_is_divided_by_its_hours_and_a_volume_row_dual_is_not() {
        let reader = RowDualReader {
            dual: &[6.0, -4.0],
            cost_scale_factor: 10.0,
        };
        assert_eq!(reader.rate(0, 3.0), 20.0);
        assert_eq!(reader.volume(1), -40.0);
    }

    #[test]
    fn a_rate_row_without_hours_reads_zero() {
        let reader = RowDualReader {
            dual: &[6.0],
            cost_scale_factor: 10.0,
        };
        assert_eq!(reader.rate(0, 0.0), 0.0);
    }
}
