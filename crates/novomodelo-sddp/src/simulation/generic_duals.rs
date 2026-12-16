//! The duals of the generic-constraint rows, written as `duals` records.

use novomodelo_core::{PenaltyBasis, SlackConfig};
use novomodelo_io::config::{DualFamily, DualsExportConfig};
use novomodelo_io::output::simulation_writer::DualRowFamily;

use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::thermal_duals::per_hour;
use crate::simulation::types::SimulationDualResult;

/// One record per generic-constraint row of the stage, in row order; empty when
/// `duals` does not export the `generic_constraint` family.
pub(crate) fn generic_constraint_duals(
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
    stage_id: u32,
    duals: &DualsExportConfig,
) -> Vec<SimulationDualResult> {
    let entries = spec.generic_constraint_entries;
    if !duals.exports(DualFamily::GenericConstraint) || entries.is_empty() {
        return Vec::new();
    }
    let stage_hours: f64 = spec.block_hours.iter().sum();
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let hours = if entry.is_stage_level {
                stage_hours
            } else {
                spec.block_hours
                    .get(entry.block_idx)
                    .copied()
                    .unwrap_or(0.0)
            };
            let row = spec.geometry.generic_constraint_row(i);
            SimulationDualResult {
                stage_id,
                #[allow(clippy::cast_possible_truncation)]
                block_id: (!entry.is_stage_level).then_some(entry.block_idx as u32),
                family: DualRowFamily::GenericConstraint,
                entity_id: Some(entry.entity_id),
                cell: None,
                element: None,
                dual: generic_row_dual(
                    view.dual[row],
                    entry.slack.as_ref(),
                    spec.cost_scale_factor,
                    hours,
                ),
                unit: None,
            }
        })
        .collect()
}

/// A generic row's dual on its slack's basis, so it compares with the slack
/// penalty: divided by `hours` under `per_hour`, undivided under `per_unit` and
/// on a hard row.
fn generic_row_dual(
    dual: f64,
    slack: Option<&SlackConfig>,
    cost_scale_factor: f64,
    hours: f64,
) -> f64 {
    match slack.map(|s| s.penalty_basis) {
        Some(PenaltyBasis::PerHour) => per_hour(dual, cost_scale_factor, hours),
        Some(PenaltyBasis::PerUnit) | None => dual * cost_scale_factor,
    }
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{PenaltyBasis, SlackConfig};

    use super::generic_row_dual;

    fn slack(penalty_basis: PenaltyBasis) -> SlackConfig {
        SlackConfig {
            penalty: 1_000.0,
            penalty_basis,
        }
    }

    #[test]
    fn a_per_hour_row_dual_is_divided_by_the_row_hours() {
        let per_hour = slack(PenaltyBasis::PerHour);
        assert_eq!(generic_row_dual(-6.0, Some(&per_hour), 10.0, 3.0), -20.0);
    }

    #[test]
    fn a_per_unit_row_dual_is_not_divided() {
        let per_unit = slack(PenaltyBasis::PerUnit);
        assert_eq!(generic_row_dual(-6.0, Some(&per_unit), 10.0, 3.0), -60.0);
    }

    #[test]
    fn a_hard_row_dual_is_not_divided() {
        assert_eq!(generic_row_dual(-6.0, None, 10.0, 3.0), -60.0);
    }

    #[test]
    fn a_per_hour_row_without_hours_reads_zero() {
        let per_hour = slack(PenaltyBasis::PerHour);
        assert_eq!(generic_row_dual(-6.0, Some(&per_hour), 10.0, 0.0), 0.0);
    }
}
