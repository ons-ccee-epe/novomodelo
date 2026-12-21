//! The prices of the anticipated-dispatch rows: the decision and maturity rows as
//! columns of `thermals` and `anticipated_lanes`, the carry rows as the rows of
//! `anticipated_in_transit`.

use novomodelo_core::commissioning::commissioning_active;

use crate::indexer::{AnticipatedLocal, BlockIdx, ThermalSys, anticipated_resolution_for};
use crate::lp::builder::RowFamily;
use crate::simulation::extraction::{SolutionView, StageExtractionSpec, StudyExtractionInputs};
use crate::simulation::prices::conversion::per_hour;
use crate::simulation::types::{SimulationAnticipatedInTransitResult, SimulationStageResult};

/// The signed benefit of relaxing an equality row. Subtracted from 0.0, not negated:
/// a negated +0.0 is written as -0.0.
fn signed_benefit_per_hour(dual: f64, cost_scale_factor: f64, hours: f64) -> f64 {
    0.0 - per_hour(dual, cost_scale_factor, hours)
}

/// The part of signed per-block benefits that every block has: the one nearest zero
/// when all share a sign, 0.0 otherwise.
fn shared_part(block_benefits: impl Iterator<Item = f64>) -> f64 {
    block_benefits
        .map(|benefit| (benefit.max(0.0), benefit.min(0.0)))
        .reduce(|(gain, loss), (g, l)| (gain.min(g), loss.max(l)))
        .map_or(0.0, |(gain, loss)| gain + loss)
}

/// The part of the generation limit prices of `thermal` that every block shares, per
/// `MWh`. 0.0 outside the commissioning window, where the `[0, 0]` column bounds are
/// not a limit of the plant.
fn shared_generation_limit_benefit(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    thermal: ThermalSys,
) -> f64 {
    let (entry, exit) = spec.entity_counts.thermal_windows[thermal.get()];
    if !commissioning_active(entry, exit, spec.study_stage_ids[spec.stage_index]) {
        return 0.0;
    }
    shared_part((0..spec.geometry.n_blks).map(|b| {
        let col = spec.geometry.thermal_col(thermal, BlockIdx::new(b));
        signed_benefit_per_hour(
            view.reduced_costs[col],
            spec.cost_scale_factor,
            spec.block_hours[b],
        )
    }))
}

/// Write the price of each commitment decided and each commitment maturing at the
/// stage. A decision goes to the plant's `thermals` rows when its delivery is a
/// study stage and to its lane when the delivery is post-study. `result.thermals`
/// and `result.anticipated_lanes` must already hold the stage's rows.
pub(crate) fn fill_anticipated_benefits(
    result: &mut SimulationStageResult,
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    extraction: &StudyExtractionInputs<'_>,
) {
    let geometry = spec.geometry;
    let entities = &geometry.sparse_row_entities;
    let n_blks = geometry.n_blks;
    let stage_row =
        |thermal: ThermalSys, local: AnticipatedLocal| thermal.get() * n_blks + local.get();

    let maturity = geometry.row_family(RowFamily::AnticipatedFishing);
    debug_assert_eq!(maturity.len(), entities.anticipated_fishing.len());
    for (row, &thermal) in maturity.zip(&entities.anticipated_fishing) {
        // The row is in MWh, so its dual is already per MWh. A commitment at a generation
        // limit in every block leaves the solver free to move its price to the limits.
        let benefit = signed_benefit_per_hour(view.dual[row], spec.cost_scale_factor, 1.0)
            + shared_generation_limit_benefit(view, spec, thermal);
        let Some(local) = spec.study_dims.anticipated_plants.local_of(thermal) else {
            debug_assert!(false, "a maturity row belongs to an anticipated thermal");
            continue;
        };
        let row = &mut result.thermals[stage_row(thermal, local)];
        debug_assert!(row.block_id.is_none());
        row.anticipated_committed_benefit_per_mwh = Some(benefit);
    }

    let decision = geometry.row_family(RowFamily::AnticipatedStateOutDef);
    debug_assert_eq!(decision.len(), entities.anticipated_state_out_def.len());
    for (row, &thermal) in decision.zip(&entities.anticipated_state_out_def) {
        let Some((local, delivery)) = spec
            .study_dims
            .anticipated_plants
            .local_of(thermal)
            .and_then(|local| {
                anticipated_resolution_for(spec.state, local)
                    .genuine_decisions_at(spec.stage_index)
                    .next()
                    .map(|delivery| (local, delivery))
            })
        else {
            debug_assert!(false, "a decision row exists only for a genuine decision");
            continue;
        };
        let benefit = signed_benefit_per_hour(
            view.dual[row],
            spec.cost_scale_factor,
            extraction.delivery_total_hours[delivery],
        );
        if delivery < spec.horizon.num_stages() {
            let row = &mut result.thermals[stage_row(thermal, local)];
            debug_assert!(row.block_id.is_none());
            row.anticipated_decision_benefit_per_mwh = Some(benefit);
        } else {
            let thermal_id = spec.entity_counts.thermal_ids[thermal.get()];
            let start = extraction.extended_stage_dates.delivery()[delivery].start;
            for lane in &mut result.anticipated_lanes {
                if lane.thermal_id == thermal_id && lane.delivery_start_date == start {
                    lane.anticipated_decision_benefit_per_mwh = Some(benefit);
                }
            }
        }
    }
}

/// One row per commitment in transit, ordered by thermal, then by delivery. The carry
/// rows follow the ring slots, not the deliveries, hence the sort.
pub(crate) fn extract_anticipated_in_transit(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    extraction: &StudyExtractionInputs<'_>,
    stage_id: u32,
) -> Vec<SimulationAnticipatedInTransitResult> {
    let entities = &spec
        .geometry
        .sparse_row_entities
        .anticipated_slot_definition;
    let carry = spec
        .geometry
        .row_family(RowFamily::AnticipatedSlotDefinition);
    debug_assert_eq!(carry.len(), entities.len());
    let mut commitments: Vec<_> = carry.zip(entities).collect();
    commitments.sort_unstable_by_key(|&(row, &(thermal, delivery))| (thermal.get(), delivery, row));

    let mut results = Vec::with_capacity(commitments.len());
    for (row, &(thermal, delivery)) in commitments {
        let Some(local) = spec.study_dims.anticipated_plants.local_of(thermal) else {
            debug_assert!(false, "a carry row belongs to an anticipated thermal");
            continue;
        };
        let held = spec
            .state
            .commitment_hold_outgoing_col(local.get(), delivery);
        let dates = extraction.extended_stage_dates.delivery()[delivery];
        results.push(SimulationAnticipatedInTransitResult {
            stage_id,
            thermal_id: spec.entity_counts.thermal_ids[thermal.get()],
            delivery_start_date: dates.start,
            delivery_end_date: dates.end,
            committed_mw: view.primal[held.get()],
            committed_benefit_per_mwh: signed_benefit_per_hour(
                view.dual[row],
                spec.cost_scale_factor,
                extraction.delivery_total_hours[delivery],
            ),
        });
    }
    results
}

#[cfg(test)]
mod tests {
    use super::{shared_part, signed_benefit_per_hour};

    #[test]
    fn a_signed_benefit_negates_the_dual_and_writes_zero_as_positive_zero() {
        assert_eq!(signed_benefit_per_hour(-6.0, 10.0, 3.0), 20.0);
        assert_eq!(signed_benefit_per_hour(6.0, 10.0, 3.0), -20.0);
        assert!(signed_benefit_per_hour(0.0, 10.0, 3.0).is_sign_positive());
    }

    #[test]
    fn the_shared_part_is_what_every_block_has() {
        let cases: [(&[f64], f64); 5] = [
            (&[1000.0, 100.0, 100.0], 100.0),
            (&[-5.0, -20.0], -5.0),
            (&[900.0, 0.0], 0.0),
            (&[30.0, -2.0], 0.0),
            (&[], 0.0),
        ];
        for (benefits, expected) in cases {
            let shared = shared_part(benefits.iter().copied());
            assert_eq!(shared.to_bits(), expected.to_bits(), "{benefits:?}");
        }
    }
}
