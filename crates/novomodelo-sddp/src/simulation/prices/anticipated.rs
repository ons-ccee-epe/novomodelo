//! The duals of the anticipated-dispatch rows, written as `duals` records.

use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::{DualRowFamily, DualUnit};

use crate::indexer::ThermalSys;
use crate::lp::builder::RowFamily;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::types::SimulationDualResult;

/// One record per anticipated-dispatch row of the stage, naming the thermal:
/// the maturity row of a commitment due this stage (`MWh`), the decision row
/// of a commitment taken this stage (MW), and the carry row of each commitment
/// still in transit (MW, `element` its delivery stage on the extended
/// calendar). Stage-level rows: the dual is not divided by hours. Empty when
/// `duals` does not export the `anticipated_dispatch` family.
pub(crate) fn anticipated_dispatch_duals(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationDualResult> {
    let geometry = spec.geometry;
    let entities = &geometry.sparse_row_entities;
    if !duals.exports(DualFamily::AnticipatedDispatch)
        || (entities.anticipated_fishing.is_empty()
            && entities.anticipated_state_out_def.is_empty()
            && entities.anticipated_slot_definition.is_empty())
    {
        return Vec::new();
    }
    let thermal_id = |thermal: ThermalSys| Some(spec.entity_counts.thermal_ids[thermal.get()]);
    let record = |row: usize, family, entity_id, element, unit| SimulationDualResult {
        stage_id,
        block_id: None,
        family,
        entity_id,
        cell: None,
        element,
        dual: view.dual[row] * spec.cost_scale_factor,
        unit: Some(unit),
    };

    let maturity = geometry.row_family(RowFamily::AnticipatedFishing);
    debug_assert_eq!(maturity.len(), entities.anticipated_fishing.len());
    let decision = geometry.row_family(RowFamily::AnticipatedStateOutDef);
    debug_assert_eq!(decision.len(), entities.anticipated_state_out_def.len());
    let carry = geometry.row_family(RowFamily::AnticipatedSlotDefinition);
    debug_assert_eq!(carry.len(), entities.anticipated_slot_definition.len());

    maturity
        .zip(&entities.anticipated_fishing)
        .map(|(row, &thermal)| {
            record(
                row,
                DualRowFamily::AnticipatedMaturity,
                thermal_id(thermal),
                None,
                DualUnit::Mwh,
            )
        })
        .chain(
            decision
                .zip(&entities.anticipated_state_out_def)
                .map(|(row, &thermal)| {
                    record(
                        row,
                        DualRowFamily::AnticipatedDecision,
                        thermal_id(thermal),
                        None,
                        DualUnit::Mw,
                    )
                }),
        )
        .chain(carry.zip(&entities.anticipated_slot_definition).map(
            |(row, &(thermal, delivery))| {
                record(
                    row,
                    DualRowFamily::AnticipatedCarry,
                    thermal_id(thermal),
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    Some(delivery as i32),
                    DualUnit::Mw,
                )
            },
        ))
        .collect()
}
