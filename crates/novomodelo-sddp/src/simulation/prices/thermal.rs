//! The prices of each thermal plant's generation limits, written into its
//! `thermals` rows.

use novomodelo_core::commissioning::commissioning_active;
use novomodelo_io::config::{DualFamily, DualsExportConfig};

use crate::lp::indexer::{BlockIdx, ThermalSys};
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::{per_hour, split_signed};
use crate::simulation::types::SimulationThermalResult;

/// Write the price of each generation limit into the block rows of `thermals`,
/// laid out as `extract_thermals` builds them: per thermal in system order, a stage
/// row first for an anticipated one, then one row per block. Left `None` when
/// `duals` does not export the `thermal_generation` family, and outside the plant's
/// commissioning window, which the `[0, 0]` column bounds do not tell from a plant
/// without capacity.
pub(crate) fn fill_thermal_generation_limit_prices(
    thermals: &mut [SimulationThermalResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    duals: &DualsExportConfig,
) {
    let n_blks = spec.geometry.n_blks;
    if !duals.exports(DualFamily::ThermalGeneration) || n_blks == 0 {
        return;
    }
    let windows = &spec.entity_counts.thermal_windows;
    debug_assert_eq!(
        thermals.len(),
        windows.len() * n_blks + spec.study_dims.anticipated_plants.len()
    );
    let commissioning_stage_id = spec.study_stage_ids[spec.stage_index];
    let mut offset = 0;
    for (t, &(entry, exit)) in windows.iter().enumerate() {
        let thermal = ThermalSys::new(t);
        if spec
            .study_dims
            .anticipated_plants
            .local_of(thermal)
            .is_some()
        {
            offset += 1;
        }
        let rows = &mut thermals[offset..offset + n_blks];
        offset += n_blks;
        if !commissioning_active(entry, exit, commissioning_stage_id) {
            continue;
        }
        for (b, row) in rows.iter_mut().enumerate() {
            let col = spec.geometry.thermal_col(thermal, BlockIdx::new(b));
            let (marginal_cost, benefit) = split_signed(per_hour(
                view.reduced_costs[col],
                spec.cost_scale_factor,
                spec.block_hours[b],
            ));
            row.min_generation_marginal_cost_per_mwh = Some(marginal_cost);
            row.max_generation_benefit_per_mwh = Some(benefit);
        }
    }
}
