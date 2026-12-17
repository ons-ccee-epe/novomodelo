//! Single owner of the rules a deficit-segment curve must satisfy.

use std::fmt;

use crate::penalty_range::PenaltyRange;
use crate::schema_reason::penalties::PenaltyDefect;

/// A rule a deficit-segment curve breaks; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum DeficitCurveDefect {
    /// The curve has no segments.
    EmptyCurve,
    /// A segment cost outside the range every penalty cost lies in.
    SegmentCost {
        /// How the cost misses its range.
        defect: PenaltyDefect,
    },
    /// The last segment has a finite depth instead of `null`.
    LastSegmentCapped,
    /// A segment cost that does not exceed the previous segment's.
    CostsNotIncreasing {
        /// Index of the segment whose cost is too low.
        index: usize,
        /// That segment's cost.
        cost: f64,
        /// Index of the preceding segment.
        previous_index: usize,
        /// The preceding segment's cost.
        previous_cost: f64,
    },
    /// A segment other than the last with a `null` depth.
    UncappedBeforeLast,
    /// A segment depth that is NaN or infinite.
    DepthNotFinite {
        /// The offending depth.
        depth: f64,
    },
    /// A segment depth below zero.
    DepthNegative {
        /// The offending depth.
        depth: f64,
    },
}

impl fmt::Display for DeficitCurveDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyCurve => f.write_str("deficit_segments must not be empty"),
            Self::SegmentCost { defect } => fmt::Display::fmt(defect, f),
            Self::LastSegmentCapped => f.write_str(
                "the last deficit segment must have depth_mw: null (uncapped final segment)",
            ),
            Self::CostsNotIncreasing {
                index,
                cost,
                previous_index,
                previous_cost,
            } => write!(
                f,
                "deficit segment costs must be monotonically increasing: \
                 segment[{index}].cost ({cost}) must be > segment[{previous_index}].cost ({previous_cost})"
            ),
            Self::UncappedBeforeLast => {
                f.write_str("only the last deficit segment may have depth_mw: null")
            }
            Self::DepthNotFinite { depth } => write!(f, "depth_mw must be finite, got {depth}"),
            Self::DepthNegative { depth } => write!(f, "depth_mw must be >= 0.0, got {depth}"),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl DeficitCurveDefect {
    /// One defect per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("EmptyCurve", Self::EmptyCurve),
            (
                "SegmentCost",
                Self::SegmentCost {
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
            ),
            ("LastSegmentCapped", Self::LastSegmentCapped),
            (
                "CostsNotIncreasing",
                Self::CostsNotIncreasing {
                    index: 1,
                    cost: 500.0,
                    previous_index: 0,
                    previous_cost: 5000.0,
                },
            ),
            ("UncappedBeforeLast", Self::UncappedBeforeLast),
            ("DepthNotFinite", Self::DepthNotFinite { depth: f64::NAN }),
            ("DepthNegative", Self::DepthNegative { depth: -5.0 }),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SegmentField {
    DepthMw,
    Cost,
}

impl SegmentField {
    fn as_str(self) -> &'static str {
        match self {
            Self::DepthMw => "depth_mw",
            Self::Cost => "cost",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CurveLocation {
    Curve,
    Segment(usize, SegmentField),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CurveDefect {
    pub(crate) location: CurveLocation,
    pub(crate) defect: DeficitCurveDefect,
}

impl CurveDefect {
    fn segment(index: usize, field: SegmentField, defect: DeficitCurveDefect) -> Self {
        Self {
            location: CurveLocation::Segment(index, field),
            defect,
        }
    }

    /// `prefix` for `Curve`; `{prefix}[{j}].{field}` for `Segment(j, field)`.
    pub(crate) fn field_path(&self, prefix: &str) -> String {
        match self.location {
            CurveLocation::Curve => prefix.to_string(),
            CurveLocation::Segment(index, field) => {
                format!("{prefix}[{index}].{}", field.as_str())
            }
        }
    }
}

/// Returns the first defect of a `(depth_mw, cost)` curve in segment order.
///
/// The cost, last-segment and monotonicity checks run before the depth checks,
/// so a curve with both defects reports the cost defect.
pub(crate) fn check_deficit_curve<I>(segments: I) -> Result<(), CurveDefect>
where
    I: IntoIterator<Item = (Option<f64>, f64)>,
    I::IntoIter: ExactSizeIterator + Clone,
{
    let segments = segments.into_iter();
    let len = segments.len();
    if len == 0 {
        return Err(CurveDefect {
            location: CurveLocation::Curve,
            defect: DeficitCurveDefect::EmptyCurve,
        });
    }
    let last = len - 1;
    let costs = || segments.clone().map(|(_, cost)| cost);

    if let Some((j, defect)) = costs()
        .enumerate()
        .find_map(|(j, cost)| PenaltyRange::Positive.check(cost).err().map(|d| (j, d)))
    {
        return Err(CurveDefect::segment(
            j,
            SegmentField::Cost,
            DeficitCurveDefect::SegmentCost { defect },
        ));
    }

    if segments
        .clone()
        .last()
        .is_some_and(|(depth, _)| depth.is_some())
    {
        return Err(CurveDefect::segment(
            last,
            SegmentField::DepthMw,
            DeficitCurveDefect::LastSegmentCapped,
        ));
    }

    let steps = costs().zip(costs().skip(1)).enumerate();
    for (i, (prev_cost, curr_cost)) in steps {
        if curr_cost <= prev_cost {
            let j = i + 1;
            return Err(CurveDefect::segment(
                j,
                SegmentField::Cost,
                DeficitCurveDefect::CostsNotIncreasing {
                    index: j,
                    cost: curr_cost,
                    previous_index: i,
                    previous_cost: prev_cost,
                },
            ));
        }
    }

    for (j, (depth, _)) in segments.take(last).enumerate() {
        let defect = match depth {
            None => DeficitCurveDefect::UncappedBeforeLast,
            Some(d) if !d.is_finite() => DeficitCurveDefect::DepthNotFinite { depth: d },
            Some(d) if d < 0.0 => DeficitCurveDefect::DepthNegative { depth: d },
            Some(_) => continue,
        };
        return Err(CurveDefect::segment(j, SegmentField::DepthMw, defect));
    }

    Ok(())
}

/// `true` iff `distinct_sorted_indices` is exactly `0, 1, ..., n_segments - 1`.
pub(crate) fn indices_cover_curve(distinct_sorted_indices: &[i32], n_segments: usize) -> bool {
    distinct_sorted_indices.len() == n_segments
        && distinct_sorted_indices
            .iter()
            .enumerate()
            .all(|(position, &index)| usize::try_from(index) == Ok(position))
}

#[cfg(test)]
mod tests {
    use super::DeficitCurveDefect::{
        CostsNotIncreasing, DepthNegative, DepthNotFinite, EmptyCurve, LastSegmentCapped,
        SegmentCost, UncappedBeforeLast,
    };
    use super::{
        CurveDefect, CurveLocation, DeficitCurveDefect, SegmentField, check_deficit_curve,
        indices_cover_curve,
    };
    use novomodelo_core::test_support::sample_coverage::assert_samples_cover;

    use crate::schema_reason::penalties::PenaltyDefect;

    fn refused(location: CurveLocation, message: &str) -> Result<(), (CurveLocation, String)> {
        Err((location, message.to_string()))
    }

    fn check<I>(segments: I) -> Result<(), (CurveLocation, String)>
    where
        I: IntoIterator<Item = (Option<f64>, f64)>,
        I::IntoIter: ExactSizeIterator + Clone,
    {
        check_deficit_curve(segments).map_err(|found| (found.location, found.defect.to_string()))
    }

    #[test]
    fn every_deficit_curve_defect_variant_has_a_sample() {
        assert_samples_cover(
            include_str!("deficit_curve.rs"),
            "DeficitCurveDefect",
            &DeficitCurveDefect::samples(),
        );
    }

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(DeficitCurveDefect, &str); 7] = [
            (EmptyCurve, "deficit_segments must not be empty"),
            (
                SegmentCost {
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
                "penalty value must be > 0.0, got 0",
            ),
            (
                LastSegmentCapped,
                "the last deficit segment must have depth_mw: null (uncapped final segment)",
            ),
            (
                CostsNotIncreasing {
                    index: 1,
                    cost: 500.0,
                    previous_index: 0,
                    previous_cost: 5000.0,
                },
                "deficit segment costs must be monotonically increasing: \
                 segment[1].cost (500) must be > segment[0].cost (5000)",
            ),
            (
                UncappedBeforeLast,
                "only the last deficit segment may have depth_mw: null",
            ),
            (
                DepthNotFinite { depth: f64::NAN },
                "depth_mw must be finite, got NaN",
            ),
            (
                DepthNegative { depth: -5.0 },
                "depth_mw must be >= 0.0, got -5",
            ),
        ];
        assert_eq!(table.len(), DeficitCurveDefect::samples().len());
        for (defect, expected) in table {
            assert_eq!(defect.to_string(), expected);
        }
    }

    #[test]
    fn empty_curve_is_refused() {
        assert_eq!(
            check(Vec::<(Option<f64>, f64)>::new()),
            refused(CurveLocation::Curve, "deficit_segments must not be empty"),
        );
    }

    #[test]
    fn cost_defects_take_precedence_over_depth_defects() {
        assert_eq!(
            check([(Some(-5.0), 0.0), (None, 5000.0)]),
            refused(
                CurveLocation::Segment(0, SegmentField::Cost),
                "penalty value must be > 0.0, got 0",
            ),
        );
        assert_eq!(
            check([(Some(-5.0), 500.0), (Some(1.0), 5000.0)]),
            refused(
                CurveLocation::Segment(1, SegmentField::DepthMw),
                "the last deficit segment must have depth_mw: null (uncapped final segment)",
            ),
        );
        assert_eq!(
            check([(Some(-5.0), 5000.0), (None, 500.0)]),
            refused(
                CurveLocation::Segment(1, SegmentField::Cost),
                "deficit segment costs must be monotonically increasing: \
                 segment[1].cost (500) must be > segment[0].cost (5000)",
            ),
        );
    }

    #[test]
    fn non_last_null_depth_is_refused() {
        assert_eq!(
            check([(Some(10.0), 100.0), (None, 200.0), (None, 300.0)]),
            refused(
                CurveLocation::Segment(1, SegmentField::DepthMw),
                "only the last deficit segment may have depth_mw: null",
            ),
        );
    }

    #[test]
    fn non_finite_depth_is_refused() {
        for (depth, shown) in [(f64::NAN, "NaN"), (f64::INFINITY, "inf")] {
            assert_eq!(
                check([(Some(depth), 500.0), (None, 5000.0)]),
                refused(
                    CurveLocation::Segment(0, SegmentField::DepthMw),
                    &format!("depth_mw must be finite, got {shown}"),
                ),
            );
        }
    }

    #[test]
    fn non_finite_cost_is_refused() {
        for (cost, shown) in [(f64::NAN, "NaN"), (f64::INFINITY, "inf")] {
            assert_eq!(
                check([(None, cost)]),
                refused(
                    CurveLocation::Segment(0, SegmentField::Cost),
                    &format!("penalty value must be finite, got {shown}"),
                ),
            );
        }
    }

    #[test]
    fn negative_depth_is_refused() {
        assert_eq!(
            check([(Some(-5.0), 500.0), (None, 5000.0)]),
            refused(
                CurveLocation::Segment(0, SegmentField::DepthMw),
                "depth_mw must be >= 0.0, got -5",
            ),
        );
    }

    #[test]
    fn zero_depth_is_accepted() {
        assert_eq!(check([(Some(0.0), 500.0), (None, 5000.0)]), Ok(()),);
    }

    #[test]
    fn indices_cover_curve_accepts_only_zero_to_n() {
        assert!(indices_cover_curve(&[0, 1], 2));
        for (indices, n) in [
            (&[0][..], 2),
            (&[0, 1, 2], 2),
            (&[0, 2], 2),
            (&[1, 2], 2),
            (&[-1, 0], 2),
            (&[], 1),
        ] {
            assert!(!indices_cover_curve(indices, n), "{indices:?} vs {n}");
        }
    }

    #[test]
    fn field_path_renders_curve_and_segment_locations() {
        let curve = CurveDefect {
            location: CurveLocation::Curve,
            defect: EmptyCurve,
        };
        let segment = CurveDefect {
            location: CurveLocation::Segment(2, SegmentField::Cost),
            defect: EmptyCurve,
        };
        assert_eq!(
            curve.field_path("bus.deficit_segments"),
            "bus.deficit_segments"
        );
        assert_eq!(
            segment.field_path("bus.deficit_segments"),
            "bus.deficit_segments[2].cost",
        );
    }
}
