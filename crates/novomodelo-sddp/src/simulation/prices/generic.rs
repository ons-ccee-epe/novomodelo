//! The bound prices of the generic-constraint rows.

use novomodelo_core::{PenaltyBasis, SlackConfig};

use crate::simulation::extraction::{SolutionView, StageExtractionSpec};
use crate::simulation::prices::conversion::{per_hour, split_signed};
use crate::simulation::types::{
    SimulationGenericActivationResult, SimulationGenericViolationResult,
};

/// Sets each row's lower and upper bound price from its dual. A side is `None`
/// where the row has no such bound or is inactive at the stage; `generic_activation`
/// decides both for a row whose bounds the solves write.
pub(crate) fn fill_generic_bound_prices(
    violations: &mut [SimulationGenericViolationResult],
    activation: &[SimulationGenericActivationResult],
    view: &SolutionView<'_>,
    spec: &StageExtractionSpec<'_>,
) {
    let entries = spec.generic_constraint_entries;
    debug_assert_eq!(violations.len(), entries.len());
    let stage_hours: f64 = spec.block_hours.iter().sum();
    let mut gated = spec
        .geometry
        .per_solve_rows
        .iter()
        .zip(activation)
        .peekable();
    for (i, (violation, entry)) in violations.iter_mut().zip(entries).enumerate() {
        let hours = if entry.is_stage_level {
            stage_hours
        } else {
            spec.block_hours[entry.block_idx]
        };
        let price = generic_row_dual(
            view.dual[spec.geometry.generic_constraint_row(i)],
            entry.slack.as_ref(),
            spec.cost_scale_factor,
            hours,
        );
        let (lower, upper) = split_signed(price);
        let (has_lower, has_upper) = match gated.next_if(|(row, _)| row.entry == i) {
            Some((_, record)) => (
                record.active && record.bound_lower.is_some(),
                record.active && record.bound_upper.is_some(),
            ),
            None => (entry.bound_lower.is_some(), entry.bound_upper.is_some()),
        };
        violation.bound_lower_marginal_cost = has_lower.then_some(lower);
        violation.bound_upper_benefit = has_upper.then_some(upper);
    }
    debug_assert!(gated.next().is_none());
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
}
