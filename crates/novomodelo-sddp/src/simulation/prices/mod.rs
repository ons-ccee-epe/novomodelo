//! The prices of a solved stage: every dual and reduced cost the simulation
//! reports, read through one entry point.

mod anticipated;
mod cell;
pub(crate) mod conversion;
mod cut;
mod fpha;
mod generic;
mod hydro;
mod line;
mod thermal;
mod travel_time;

use crate::simulation::extraction::{
    HydroReverseLookup, SolutionView, StageExtractionSpec, StudyExtractionInputs,
};
use crate::simulation::types::SimulationStageResult;

use anticipated::{extract_anticipated_in_transit, fill_anticipated_benefits};
use cell::fill_hydro_cell_limit_prices;
use cut::cut_weights;
use fpha::fpha_active_planes;
use generic::fill_generic_bound_prices;
use hydro::fill_hydro_limit_prices;
use line::fill_exchange_benefits;
use thermal::fill_thermal_generation_limit_prices;
use travel_time::fill_transit_water_values;

/// Fills the always-written prices of `result` and those `extraction.duals_export` requests.
/// `cut_row_duals` are the `(policy slot, dual)` pairs of the stage's cut rows in LP row
/// order. `view.reduced_costs` must hold the stage's columns.
pub(crate) fn fill_stage_prices(
    result: &mut SimulationStageResult,
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    extraction: &StudyExtractionInputs<'_>,
    lookup: &HydroReverseLookup,
    stage_id: u32,
    cut_row_duals: &[(usize, f64)],
) {
    let duals = extraction.duals_export;
    fill_hydro_cell_limit_prices(&mut result.hydro_bus_generation, view, spec, lookup, duals);
    fill_hydro_limit_prices(
        &mut result.hydros,
        &result.hydro_bus_generation,
        view,
        spec,
        lookup,
        duals,
    );
    fill_thermal_generation_limit_prices(&mut result.thermals, view, spec, duals);
    fill_exchange_benefits(&mut result.exchanges, view, spec);
    fill_anticipated_benefits(result, view, spec, extraction);
    result.anticipated_in_transit =
        extract_anticipated_in_transit(view, spec, extraction, stage_id);
    fill_transit_water_values(&mut result.transit_buckets, view, spec);
    fill_generic_bound_prices(
        &mut result.generic_violations,
        &result.generic_activation,
        view,
        spec,
    );
    result.fpha_active_planes =
        fpha_active_planes(view, spec, extraction.production_models, stage_id, duals);
    result.cut_weights = cut_weights(stage_id, cut_row_duals);
}
