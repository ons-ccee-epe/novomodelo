//! The cross-scenario estimators of one series.

use crate::compensated_sum::NeumaierSum;

/// One published statistic: its label and, for a quantile, its level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Statistic {
    pub(crate) label: &'static str,
    pub(crate) level: Option<f64>,
}

const QUANTILES: usize = 21;
const FIRST_QUANTILE: usize = 2;
const LAST_QUANTILE: usize = FIRST_QUANTILE + QUANTILES - 1;
const MEAN: usize = 0;
const STD: usize = 1;
const COUNT: usize = 23;

/// The exact quotient k/20, never `0.05 * k`.
#[allow(clippy::cast_precision_loss)]
const fn quantile_level(k: usize) -> f64 {
    (k as f64) / 20.0
}

const fn quantile(label: &'static str, k: usize) -> Statistic {
    Statistic {
        label,
        level: Some(quantile_level(k)),
    }
}

pub(crate) const STATISTICS: [Statistic; 24] = [
    Statistic {
        label: "mean",
        level: None,
    },
    Statistic {
        label: "std",
        level: None,
    },
    quantile("min", 0),
    quantile("p5", 1),
    quantile("p10", 2),
    quantile("p15", 3),
    quantile("p20", 4),
    quantile("p25", 5),
    quantile("p30", 6),
    quantile("p35", 7),
    quantile("p40", 8),
    quantile("p45", 9),
    quantile("median", 10),
    quantile("p55", 11),
    quantile("p60", 12),
    quantile("p65", 13),
    quantile("p70", 14),
    quantile("p75", 15),
    quantile("p80", 16),
    quantile("p85", 17),
    quantile("p90", 18),
    quantile("p95", 19),
    quantile("max", 20),
    Statistic {
        label: "count",
        level: None,
    },
];

/// A cumulative weight this far below k/20 of the total still reaches level k.
pub(crate) const CENSUS_LEVEL_TOLERANCE: f64 = 1e-12;
/// How far the census weights may sum from 1.
#[cfg_attr(
    test,
    expect(
        dead_code,
        reason = "read by the scenario set and the metadata, not by the kernel"
    )
)]
pub(crate) const CENSUS_WEIGHT_SUM_TOLERANCE: f64 = 1e-9;

#[cfg_attr(
    test,
    expect(
        dead_code,
        reason = "read by the scenario set and the metadata, not by the kernel"
    )
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightRegime {
    Uniform,
    Census,
}

#[cfg_attr(
    test,
    expect(
        dead_code,
        reason = "read by the scenario set and the metadata, not by the kernel"
    )
)]
impl WeightRegime {
    pub(crate) const fn std_estimator(self) -> &'static str {
        match self {
            Self::Uniform => "bessel_sample",
            Self::Census => "population",
        }
    }

    pub(crate) const fn quantile_estimator(self) -> &'static str {
        match self {
            Self::Uniform => "type7_linear",
            Self::Census => "weighted_inverted_cdf",
        }
    }
}

/// The reusable buffer of [`compute_series`].
#[derive(Debug)]
pub(crate) struct EstimatorScratch {
    pairs: Vec<(f64, f64)>,
}

impl EstimatorScratch {
    pub(crate) fn with_capacity(scenarios: usize) -> Self {
        Self {
            pairs: Vec::with_capacity(scenarios),
        }
    }
}

/// Fills `out` with the statistics of one series in [`STATISTICS`] order.
/// A NaN value is null; `weights` is `Some` exactly under a census.
pub(crate) fn compute_series(
    values: &[f64],
    weights: Option<&[f64]>,
    scratch: &mut EstimatorScratch,
    out: &mut [Option<f64>; 24],
) {
    // -0.0 becomes +0.0 so a permutation cannot reorder the two zeros.
    let canonical = |x: f64| if x == 0.0 { 0.0 } else { x };
    let pairs = &mut scratch.pairs;
    pairs.clear();
    match weights {
        Some(weights) => {
            debug_assert_eq!(values.len(), weights.len());
            pairs.extend(
                values
                    .iter()
                    .zip(weights)
                    .filter(|(x, _)| !x.is_nan())
                    .map(|(&x, &w)| (canonical(x), w)),
            );
        }
        None => pairs.extend(
            values
                .iter()
                .filter(|x| !x.is_nan())
                .map(|&x| (canonical(x), 1.0)),
        ),
    }
    // Unstable sort allocates nothing, and pairs equal under the key have equal bits.
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

    *out = [None; 24];
    #[allow(clippy::cast_precision_loss)]
    let n = pairs.len() as f64;
    out[COUNT] = Some(n);
    if pairs.is_empty() {
        return;
    }
    let mut total = NeumaierSum::new();
    for &(_, w) in pairs.iter() {
        total.add(w);
    }
    let total = total.total();

    let pairs = &pairs[..];
    if weights.is_some() {
        if !census_quantiles(pairs, total, out) {
            return;
        }
    } else {
        for (slot, statistic) in out[FIRST_QUANTILE..=LAST_QUANTILE]
            .iter_mut()
            .zip(&STATISTICS[FIRST_QUANTILE..=LAST_QUANTILE])
        {
            *slot = statistic.level.map(|level| uniform_quantile(pairs, level));
        }
    }
    let (Some(min), Some(max)) = (out[FIRST_QUANTILE], out[LAST_QUANTILE]) else {
        return;
    };

    let mut weighted = NeumaierSum::new();
    for &(x, w) in pairs {
        weighted.add(w * x);
    }
    let mean = (weighted.total() / total).clamp(min, max);
    out[MEAN] = Some(mean);

    let mut squares = NeumaierSum::new();
    if weights.is_some() {
        for &(x, w) in pairs {
            let d = x - mean;
            squares.add(w * (d * d));
        }
        out[STD] = Some((squares.total() / total).sqrt());
    } else if pairs.len() > 1 {
        for &(x, _) in pairs {
            let d = x - mean;
            squares.add(d * d);
        }
        out[STD] = Some((squares.total() / (n - 1.0)).sqrt());
    }
}

/// numpy's linear quantile: the virtual index is the rounded product
/// `(n - 1) * q`, never the integer quotient `(n - 1) * k / 20`, and the
/// two-sided lerp takes no fused multiply-add, or the bits leave numpy's.
fn uniform_quantile(sorted: &[(f64, f64)], level: f64) -> f64 {
    let last = sorted.len() - 1;
    #[allow(clippy::cast_precision_loss)]
    let virtual_index = last as f64 * level;
    let floor = virtual_index.floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let below = floor as usize;
    let fraction = virtual_index - floor;
    let lower = sorted[below].0;
    let upper = sorted[(below + 1).min(last)].0;
    let diff = upper - lower;
    if fraction < 0.5 {
        lower + diff * fraction
    } else {
        upper - diff * (1.0 - fraction)
    }
}

/// Writes the census quantiles; false when no value has positive weight.
/// The running sum adds the raw weights, never weights divided by `total`.
fn census_quantiles(sorted: &[(f64, f64)], total: f64, out: &mut [Option<f64>; 24]) -> bool {
    let (Some(first), Some(last)) = (
        sorted.iter().position(|&(_, w)| w > 0.0),
        sorted.iter().rposition(|&(_, w)| w > 0.0),
    ) else {
        return false;
    };
    out[FIRST_QUANTILE] = Some(sorted[first].0);
    out[LAST_QUANTILE] = Some(sorted[last].0);
    let mut running = NeumaierSum::new();
    let mut k = 1;
    for &(x, w) in sorted {
        running.add(w);
        let cumulative = running.total();
        while k < QUANTILES - 1
            && STATISTICS[FIRST_QUANTILE + k]
                .level
                .is_some_and(|level| cumulative >= (level - CENSUS_LEVEL_TOLERANCE) * total)
        {
            out[FIRST_QUANTILE + k] = Some(x);
            k += 1;
        }
        if k == QUANTILES - 1 {
            break;
        }
    }
    true
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::float_cmp, clippy::panic)]
mod tests {
    use proptest::prelude::{
        Just, ProptestConfig, Strategy, prop_assert, prop_assert_eq, prop_oneof, proptest,
    };
    use serde::Deserialize;

    use super::{
        COUNT, EstimatorScratch, FIRST_QUANTILE, LAST_QUANTILE, MEAN, STATISTICS, STD,
        compute_series,
    };

    #[derive(Deserialize)]
    struct Oracle {
        cases: Vec<OracleCase>,
    }

    #[derive(Deserialize)]
    struct OracleCase {
        regime: String,
        values: Vec<Option<u64>>,
        weights: Option<Vec<u64>>,
        mean: Option<u64>,
        std: Option<u64>,
        quantiles: Vec<Option<u64>>,
        count: u64,
    }

    #[test]
    fn statistics_table_publishes_mean_std_21_quantiles_and_count_in_order() {
        let labels: Vec<&str> = STATISTICS.iter().map(|s| s.label).collect();
        assert_eq!(
            labels,
            [
                "mean", "std", "min", "p5", "p10", "p15", "p20", "p25", "p30", "p35", "p40", "p45",
                "median", "p55", "p60", "p65", "p70", "p75", "p80", "p85", "p90", "p95", "max",
                "count",
            ]
        );
        for (k, statistic) in (0u8..=20).zip(&STATISTICS[FIRST_QUANTILE..=LAST_QUANTILE]) {
            assert_eq!(
                statistic.level,
                Some(f64::from(k) / 20.0),
                "{}",
                statistic.label
            );
        }
        for (index, label) in [(MEAN, "mean"), (STD, "std"), (COUNT, "count")] {
            assert_eq!(STATISTICS[index].label, label);
            assert_eq!(STATISTICS[index].level, None);
        }
    }

    fn run(values: &[f64], weights: Option<&[f64]>) -> [Option<f64>; 24] {
        let mut scratch = EstimatorScratch::with_capacity(values.len());
        let mut out = [Some(f64::NAN); 24];
        compute_series(values, weights, &mut scratch, &mut out);
        out
    }

    fn bits(stats: &[Option<f64>]) -> Vec<Option<u64>> {
        stats.iter().map(|s| s.map(f64::to_bits)).collect()
    }

    fn assert_relative(got: Option<f64>, expected: Option<u64>, what: &str, case: usize) {
        match (got, expected.map(f64::from_bits)) {
            (None, None) => {}
            (Some(g), Some(e)) => assert!(
                (g - e).abs() <= 1e-13 * e.abs(),
                "case {case} {what}: {g} against {e}"
            ),
            other => panic!("case {case} {what}: {other:?}"),
        }
    }

    fn check_oracle(regime: &str) {
        let oracle: Oracle = serde_json::from_str(include_str!("testdata/estimator_oracle.json"))
            .expect("the fixture parses");
        let mut checked = 0;
        for (i, case) in oracle
            .cases
            .iter()
            .enumerate()
            .filter(|(_, c)| c.regime == regime)
        {
            let values: Vec<f64> = case
                .values
                .iter()
                .map(|v| v.map_or(f64::NAN, f64::from_bits))
                .collect();
            let weights: Option<Vec<f64>> = case
                .weights
                .as_ref()
                .map(|w| w.iter().copied().map(f64::from_bits).collect());
            let out = run(&values, weights.as_deref());
            assert_eq!(
                bits(&out[FIRST_QUANTILE..=LAST_QUANTILE]),
                case.quantiles,
                "case {i}"
            );
            #[allow(clippy::cast_precision_loss)]
            let count = case.count as f64;
            assert_eq!(out[COUNT], Some(count), "case {i}");
            assert_relative(out[MEAN], case.mean, "mean", i);
            assert_relative(out[STD], case.std, "std", i);
            checked += 1;
        }
        assert!(checked > 10, "{checked} {regime} cases");
    }

    #[test]
    fn uniform_cases_match_the_numpy_oracle_bit_for_bit_on_quantiles() {
        check_oracle("uniform");
    }

    #[test]
    fn census_cases_match_the_numpy_oracle_bit_for_bit_on_quantiles() {
        check_oracle("census");
    }

    #[test]
    fn a_census_level_reached_within_rounding_takes_the_lower_value() {
        let out = run(&[1.0, 2.0, 3.0], Some(&[0.58, 0.22, 0.20]));
        assert_eq!(
            out[FIRST_QUANTILE + 16].map(f64::to_bits),
            Some(2.0_f64.to_bits())
        );
    }

    #[test]
    fn single_values_and_nulls_give_the_specified_statistics() {
        let uniform = run(&[f64::NAN, 4.0], None);
        assert_eq!(uniform[STD], None);
        assert_eq!(uniform[MEAN], Some(4.0));
        let census = run(&[4.0, f64::NAN], Some(&[0.5, 0.5]));
        assert_eq!(census[STD], Some(0.0));
        assert_eq!(census[MEAN], Some(4.0));
        for weights in [None, Some(&[0.5, 0.5][..])] {
            let empty = run(&[f64::NAN, f64::NAN], weights);
            assert!(empty[..COUNT].iter().all(Option::is_none));
            assert_eq!(empty[COUNT], Some(0.0));
        }
        let unweighted = run(&[1.0, 2.0, f64::NAN], Some(&[0.0, 0.0, 1.0]));
        assert!(unweighted[..COUNT].iter().all(Option::is_none));
        assert_eq!(unweighted[COUNT], Some(2.0));
    }

    fn value() -> impl Strategy<Value = f64> {
        prop_oneof![
            Just(f64::NAN),
            Just(0.0),
            Just(-0.0),
            Just(1.5),
            -1e6..1e6_f64,
        ]
    }

    fn series() -> impl Strategy<Value = (Vec<f64>, Option<Vec<f64>>)> {
        (1..40_usize).prop_flat_map(|n| {
            (
                proptest::collection::vec(value(), n),
                proptest::option::of(proptest::collection::vec(
                    prop_oneof![Just(0.0), Just(0.25), 0.0..1.0_f64],
                    n,
                )),
            )
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn quantiles_are_monotone_and_the_mean_lies_between_min_and_max((values, weights) in series()) {
            let out = run(&values, weights.as_deref());
            let quantiles: Vec<f64> = out[FIRST_QUANTILE..=LAST_QUANTILE].iter().flatten().copied().collect();
            prop_assert!(quantiles.is_empty() || quantiles.len() == 21);
            prop_assert!(quantiles.windows(2).all(|w| w[0] <= w[1]));
            if let (Some(mean), Some(min), Some(max)) = (out[MEAN], out[FIRST_QUANTILE], out[LAST_QUANTILE]) {
                prop_assert!(min <= mean && mean <= max);
            } else {
                prop_assert!(out[MEAN].is_none() && quantiles.is_empty());
            }
        }

        #[test]
        fn permuting_the_scenarios_leaves_every_bit_unchanged(
            ((values, weights), order) in series().prop_flat_map(|s| {
                let n = s.0.len();
                (Just(s), Just((0..n).collect::<Vec<_>>()).prop_shuffle())
            })
        ) {
            let permuted: Vec<f64> = order.iter().map(|&i| values[i]).collect();
            let permuted_weights: Option<Vec<f64>> =
                weights.as_ref().map(|w| order.iter().map(|&i| w[i]).collect());
            prop_assert_eq!(
                bits(&run(&values, weights.as_deref())),
                bits(&run(&permuted, permuted_weights.as_deref()))
            );
        }

        #[test]
        fn an_integer_weight_census_equals_its_replicated_sample(
            pairs in proptest::collection::vec((1..=50_u32, 1..=8_u32), 1..=6)
        ) {
            let denominator: u32 = pairs.iter().map(|&(_, w)| w).sum();
            let d = f64::from(denominator);
            let values: Vec<f64> = pairs.iter().map(|&(x, _)| f64::from(x)).collect();
            let weights: Vec<f64> = pairs.iter().map(|&(_, w)| f64::from(w) / d).collect();
            let replicated: Vec<f64> = pairs
                .iter()
                .flat_map(|&(x, w)| std::iter::repeat_n(f64::from(x), w as usize))
                .collect();
            let replicated_weights = vec![1.0 / d; replicated.len()];
            let census = run(&values, Some(&weights));
            let sample = run(&replicated, Some(&replicated_weights));
            prop_assert_eq!(
                bits(&census[FIRST_QUANTILE..=LAST_QUANTILE]),
                bits(&sample[FIRST_QUANTILE..=LAST_QUANTILE])
            );
            let bound = d * f64::EPSILON;
            for index in [MEAN, STD] {
                let (a, b) = (census[index].expect("a value"), sample[index].expect("a value"));
                prop_assert!((a - b).abs() <= bound * b.abs(), "{} against {}", a, b);
            }
        }
    }
}
