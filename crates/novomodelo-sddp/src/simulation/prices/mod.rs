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

use anticipated::anticipated_dispatch_duals;
use cell::fill_hydro_cell_duals;
use cut::cut_duals;
use fpha::fpha_plane_duals;
use generic::generic_constraint_duals;
use hydro::fill_hydro_row_duals;
use line::fill_exchange_benefit_duals;
use thermal::fill_thermal_generation_bounds_duals;
use travel_time::travel_time_duals;

/// Fills every price of `result` that `extraction.duals_export` requests.
/// `cut_row_duals` are the `(slot, dual)` pairs of the stage's cut rows in LP row
/// order. `view.reduced_costs` must hold the stage's columns whenever a family
/// that reads them is requested.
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
    fill_hydro_row_duals(&mut result.hydros, view, spec, lookup, duals);
    fill_thermal_generation_bounds_duals(&mut result.thermals, view, spec, duals);
    fill_hydro_cell_duals(&mut result.hydro_bus_generation, view, spec, duals);
    fill_exchange_benefit_duals(&mut result.exchanges, view, spec, duals);
    result.duals = generic_constraint_duals(view, spec, stage_id, duals);
    result
        .duals
        .extend(travel_time_duals(view, spec, stage_id, duals));
    result.duals.extend(fpha_plane_duals(
        view,
        spec,
        extraction.production_models,
        stage_id,
        duals,
    ));
    result
        .duals
        .extend(anticipated_dispatch_duals(view, spec, stage_id, duals));
    result.duals.extend(cut_duals(stage_id, cut_row_duals));
}
