//! The conversions from a solved dual or reduced cost to a reported price.

use crate::block_clock::M3S_TO_HM3;

/// `dual · cost_scale_factor / hours`, in that order; 0.0 for a period without
/// hours. `dual · (cost_scale_factor / hours)` rounds differently.
pub(crate) fn per_hour(dual: f64, cost_scale_factor: f64, hours: f64) -> f64 {
    if hours > 0.0 {
        dual * cost_scale_factor / hours
    } else {
        0.0
    }
}

/// The price of a flow limit per hm3: [`per_hour`] divided by `M3S_TO_HM3`.
// Reserved for the flow-limit price columns; no caller reads it yet.
#[allow(dead_code)]
pub(crate) fn per_hm3(dual: f64, cost_scale_factor: f64, hours: f64) -> f64 {
    per_hour(dual, cost_scale_factor, hours) / M3S_TO_HM3
}

/// A signed price as `((p)+, (-p)+)`. Every zero is +0.0: `f64::max` may return
/// either zero for `-0.0`.
// Reserved for the benefit columns; no caller reads it yet.
#[allow(dead_code)]
pub(crate) fn split_signed(price: f64) -> (f64, f64) {
    if price > 0.0 {
        (price, 0.0)
    } else if price < 0.0 {
        (0.0, -price)
    } else {
        (0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{per_hm3, per_hour, split_signed};

    #[test]
    fn a_generation_reduced_cost_is_rescaled_by_the_cost_scale_and_divided_by_the_block_hours() {
        assert_eq!(per_hour(-6.0, 10.0, 3.0), -20.0);
    }

    #[test]
    fn a_period_without_hours_has_price_zero() {
        assert_eq!(per_hour(108_000.0, 1_000_000.0, 0.0), 0.0);
        assert_eq!(per_hm3(108_000.0, 1_000_000.0, 0.0), 0.0);
    }

    #[test]
    fn the_split_never_returns_a_negative_zero() {
        let pairs: Vec<_> = [5.0, -5.0, 0.0, -0.0]
            .into_iter()
            .map(split_signed)
            .collect();
        assert_eq!(pairs, [(5.0, 0.0), (0.0, 5.0), (0.0, 0.0), (0.0, 0.0)]);
        assert!(
            pairs
                .iter()
                .flat_map(|&(cost, benefit)| [cost, benefit])
                .filter(|&v| v == 0.0)
                .all(f64::is_sign_positive)
        );
    }
}
