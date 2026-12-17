//! Reasons a `stages.json` fails the schema check.

use std::fmt;

use chrono::NaiveDate;

/// Why a weight vector cannot be scaled to a unit sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightSumDefect {
    /// The sum is exactly zero (or `-0.0`).
    Zero,
    /// The sum is `NaN` or infinite.
    NonFinite,
}

impl fmt::Display for WeightSumDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Zero => "sums to zero",
            Self::NonFinite => "has a non-finite sum",
        })
    }
}

/// A schema failure of `stages.json`; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum StagesReason {
    /// The retired `scenario_source` key is still present.
    ScenarioSourceMoved,
    /// A `pre_study_stages` id equals a study stage id.
    PreStudyIdCollides {
        /// The colliding id.
        id: i32,
    },
    /// A post-study stage id equals another stage id.
    StageIdCollides {
        /// The post-study list that holds the stage.
        key: &'static str,
        /// The colliding id.
        id: i32,
    },
    /// A post-study water stage id does not exceed every study stage id.
    StageIdNotAboveStudy {
        /// The post-study list that holds the stage.
        key: &'static str,
        /// The stage id.
        id: i32,
        /// The largest study stage id.
        max_study_id: i32,
    },
    /// A stage declares `num_openings` as zero.
    NumOpeningsZero,
    /// A chain-dialect stage omits `num_openings`.
    NumOpeningsMissing,
    /// A block whose duration is not positive.
    BlockHoursNotPositive {
        /// The declared hours.
        hours: f64,
    },
    /// The block ids of a stage are not `0..count`.
    BlockIdsNotContiguous {
        /// The number of blocks.
        count: usize,
        /// The declared ids, in file order.
        ids: Vec<usize>,
    },
    /// A risk-measure string other than `expectation`.
    UnknownRiskMeasure {
        /// The string as written.
        value: String,
    },
    /// A `CVaR` `alpha` outside `(0, 1]`.
    CvarAlphaOutOfRange {
        /// The declared `alpha`.
        alpha: f64,
    },
    /// A `CVaR` `lambda` outside `[0, 1]`.
    CvarLambdaOutOfRange {
        /// The declared `lambda`.
        lambda: f64,
    },
    /// A post-study thermal stage whose id is not the continuation of the study ids.
    PostStudyIdOutOfOrder {
        /// The stage's `start_date`.
        start_date: NaiveDate,
        /// The declared id.
        id: i32,
        /// The id the start-date order requires; `None` when it exceeds `i32`.
        expected: Option<i32>,
    },
    /// The out-edge probabilities of a source node cannot be normalized.
    TransitionWeightsInvalid {
        /// The source node's stage id.
        source_id: i32,
        /// Why the sum is unusable.
        defect: WeightSumDefect,
    },
    /// `policy_graph.type` is `cyclic`.
    CyclicGraphReserved,
    /// A `season_definitions.cycle_type` outside `monthly`, `weekly` and `custom`.
    UnknownCycleType {
        /// The string as written.
        value: String,
    },
    /// A date that is not `YYYY-MM-DD`.
    InvalidDate {
        /// The string as written.
        raw: String,
    },
    /// A stage whose `end_date` does not follow its `start_date`.
    EndNotAfterStart {
        /// The stage's `start_date`.
        start_date: NaiveDate,
        /// The stage's `end_date`.
        end_date: NaiveDate,
    },
    /// Two seasons of one resolution level share a calendar day.
    SeasonsOverlap {
        /// The first season id.
        a: usize,
        /// The second season id.
        b: usize,
        /// The span difference, in days, within which seasons form one level.
        tolerance_days: i64,
    },
    /// A stage under a multi-resolution season map omits `season_id`.
    SeasonIdRequired {
        /// The stage id.
        stage_id: i32,
    },
    /// A stage's declared `season_id` disagrees with the one its `start_date` resolves to.
    SeasonIdMismatch {
        /// The stage id.
        stage_id: i32,
        /// The declared `season_id`.
        declared: usize,
        /// The stage's `start_date`.
        start_date: NaiveDate,
        /// The `season_id` the `start_date` resolves to.
        derived_id: usize,
    },
}

impl fmt::Display for StagesReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScenarioSourceMoved => f.write_str(
                "the 'scenario_source' field has moved from stages.json to config.json \
                 (training.scenario_source / simulation.scenario_source). \
                 Remove it from stages.json.",
            ),
            Self::PreStudyIdCollides { id } => {
                write!(f, "pre_study_stages id {id} collides with a study stage id")
            }
            Self::StageIdCollides { key, id } => {
                write!(f, "{key} id {id} collides with another stage id")
            }
            Self::StageIdNotAboveStudy {
                key,
                id,
                max_study_id,
            } => write!(
                f,
                "{key} id {id} must exceed the largest study stage id {max_study_id}"
            ),
            Self::NumOpeningsZero => f.write_str("num_openings must be > 0"),
            Self::NumOpeningsMissing => f.write_str("num_openings is required"),
            Self::BlockHoursNotPositive { hours } => {
                write!(f, "block hours must be > 0.0, got {hours}")
            }
            Self::BlockIdsNotContiguous { count, ids } => {
                write!(f, "block ids must be contiguous (0..{count}), got {ids:?}")
            }
            Self::UnknownRiskMeasure { value } => write!(
                f,
                "unrecognized risk measure string '{value}'; expected \"expectation\" or a CVaR \
                 object"
            ),
            Self::CvarAlphaOutOfRange { alpha } => {
                write!(f, "cvar alpha must be in (0.0, 1.0], got {alpha}")
            }
            Self::CvarLambdaOutOfRange { lambda } => {
                write!(f, "cvar lambda must be in [0.0, 1.0], got {lambda}")
            }
            Self::PostStudyIdOutOfOrder {
                start_date,
                id,
                expected,
            } => {
                write!(f, "stage starting {start_date} has id {id}, expected ")?;
                match expected {
                    Some(expected) => write!(f, "{expected}")?,
                    None => f.write_str("an id beyond i32")?,
                }
                f.write_str(" (the largest study stage id + 1 + its position in start_date order)")
            }
            Self::TransitionWeightsInvalid { source_id, defect } => write!(
                f,
                "outgoing transition probabilities from source {source_id} {defect}; a weight \
                 vector must have a positive, finite sum to normalize to 1.0"
            ),
            Self::CyclicGraphReserved => f.write_str(
                "policy_graph type 'cyclic' is reserved and not yet supported; \
                 expected 'finite_horizon'",
            ),
            Self::UnknownCycleType { value } => write!(
                f,
                "unknown cycle_type '{value}', expected 'monthly', 'weekly', or 'custom'"
            ),
            Self::InvalidDate { raw } => {
                write!(f, "invalid date '{raw}', expected format YYYY-MM-DD")
            }
            Self::EndNotAfterStart {
                start_date,
                end_date,
            } => write!(
                f,
                "end_date ({end_date}) must be after start_date ({start_date})"
            ),
            Self::SeasonsOverlap {
                a,
                b,
                tolerance_days,
            } => write!(
                f,
                "seasons {a} and {b} overlap within one resolution level; \
                 seasons whose spans differ by at most {tolerance_days} days \
                 form one level and must not share a calendar day"
            ),
            Self::SeasonIdRequired { stage_id } => write!(
                f,
                "stage {stage_id}: declare an explicit season_id: a multi-resolution \
                 season_map cannot be auto-resolved"
            ),
            Self::SeasonIdMismatch {
                stage_id,
                declared,
                start_date,
                derived_id,
            } => write!(
                f,
                "stage {stage_id} declares season_id {declared} but start_date {start_date} \
                 resolves to season_id {derived_id}; declare {derived_id}, or omit season_id to \
                 derive it automatically"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl StagesReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        vec![
            ("ScenarioSourceMoved", Self::ScenarioSourceMoved),
            ("PreStudyIdCollides", Self::PreStudyIdCollides { id: -1 }),
            (
                "StageIdCollides",
                Self::StageIdCollides {
                    key: "post_study_water_stages",
                    id: 5,
                },
            ),
            (
                "StageIdNotAboveStudy",
                Self::StageIdNotAboveStudy {
                    key: "post_study_water_stages",
                    id: 3,
                    max_study_id: 11,
                },
            ),
            ("NumOpeningsZero", Self::NumOpeningsZero),
            ("NumOpeningsMissing", Self::NumOpeningsMissing),
            (
                "BlockHoursNotPositive",
                Self::BlockHoursNotPositive { hours: 0.0 },
            ),
            (
                "BlockIdsNotContiguous",
                Self::BlockIdsNotContiguous {
                    count: 2,
                    ids: vec![0, 2],
                },
            ),
            (
                "UnknownRiskMeasure",
                Self::UnknownRiskMeasure {
                    value: "cvar".to_owned(),
                },
            ),
            (
                "CvarAlphaOutOfRange",
                Self::CvarAlphaOutOfRange { alpha: 0.0 },
            ),
            (
                "CvarLambdaOutOfRange",
                Self::CvarLambdaOutOfRange { lambda: 1.5 },
            ),
            (
                "PostStudyIdOutOfOrder",
                Self::PostStudyIdOutOfOrder {
                    start_date: date(2025, 1, 1),
                    id: 13,
                    expected: Some(12),
                },
            ),
            (
                "TransitionWeightsInvalid",
                Self::TransitionWeightsInvalid {
                    source_id: 0,
                    defect: WeightSumDefect::Zero,
                },
            ),
            ("CyclicGraphReserved", Self::CyclicGraphReserved),
            (
                "UnknownCycleType",
                Self::UnknownCycleType {
                    value: "daily".to_owned(),
                },
            ),
            (
                "InvalidDate",
                Self::InvalidDate {
                    raw: "2024/01/01".to_owned(),
                },
            ),
            (
                "EndNotAfterStart",
                Self::EndNotAfterStart {
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 1, 1),
                },
            ),
            (
                "SeasonsOverlap",
                Self::SeasonsOverlap {
                    a: 0,
                    b: 16,
                    tolerance_days: 7,
                },
            ),
            ("SeasonIdRequired", Self::SeasonIdRequired { stage_id: 6 }),
            (
                "SeasonIdMismatch",
                Self::SeasonIdMismatch {
                    stage_id: 7,
                    declared: 5,
                    start_date: date(2024, 3, 1),
                    derived_id: 2,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::StagesReason::{
        BlockHoursNotPositive, BlockIdsNotContiguous, CvarAlphaOutOfRange, CvarLambdaOutOfRange,
        CyclicGraphReserved, EndNotAfterStart, InvalidDate, NumOpeningsMissing, NumOpeningsZero,
        PostStudyIdOutOfOrder, PreStudyIdCollides, ScenarioSourceMoved, SeasonIdMismatch,
        SeasonIdRequired, SeasonsOverlap, StageIdCollides, StageIdNotAboveStudy,
        TransitionWeightsInvalid, UnknownCycleType, UnknownRiskMeasure,
    };
    use super::{StagesReason, WeightSumDefect};
    use crate::test_support::date;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(StagesReason, &str); 20] = [
            (
                ScenarioSourceMoved,
                "the 'scenario_source' field has moved from stages.json to config.json \
                 (training.scenario_source / simulation.scenario_source). \
                 Remove it from stages.json.",
            ),
            (
                PreStudyIdCollides { id: -1 },
                "pre_study_stages id -1 collides with a study stage id",
            ),
            (
                StageIdCollides {
                    key: "post_study_water_stages",
                    id: 5,
                },
                "post_study_water_stages id 5 collides with another stage id",
            ),
            (
                StageIdNotAboveStudy {
                    key: "post_study_water_stages",
                    id: 3,
                    max_study_id: 11,
                },
                "post_study_water_stages id 3 must exceed the largest study stage id 11",
            ),
            (NumOpeningsZero, "num_openings must be > 0"),
            (NumOpeningsMissing, "num_openings is required"),
            (
                BlockHoursNotPositive { hours: 0.0 },
                "block hours must be > 0.0, got 0",
            ),
            (
                BlockIdsNotContiguous {
                    count: 2,
                    ids: vec![0, 2],
                },
                "block ids must be contiguous (0..2), got [0, 2]",
            ),
            (
                UnknownRiskMeasure {
                    value: "cvar".to_owned(),
                },
                "unrecognized risk measure string 'cvar'; expected \"expectation\" or a CVaR \
                 object",
            ),
            (
                CvarAlphaOutOfRange { alpha: 0.0 },
                "cvar alpha must be in (0.0, 1.0], got 0",
            ),
            (
                CvarLambdaOutOfRange { lambda: 1.5 },
                "cvar lambda must be in [0.0, 1.0], got 1.5",
            ),
            (
                PostStudyIdOutOfOrder {
                    start_date: date(2025, 1, 1),
                    id: 13,
                    expected: Some(12),
                },
                "stage starting 2025-01-01 has id 13, expected 12 \
                 (the largest study stage id + 1 + its position in start_date order)",
            ),
            (
                TransitionWeightsInvalid {
                    source_id: 0,
                    defect: WeightSumDefect::Zero,
                },
                "outgoing transition probabilities from source 0 sums to zero; a weight \
                 vector must have a positive, finite sum to normalize to 1.0",
            ),
            (
                CyclicGraphReserved,
                "policy_graph type 'cyclic' is reserved and not yet supported; \
                 expected 'finite_horizon'",
            ),
            (
                UnknownCycleType {
                    value: "daily".to_owned(),
                },
                "unknown cycle_type 'daily', expected 'monthly', 'weekly', or 'custom'",
            ),
            (
                InvalidDate {
                    raw: "2024/01/01".to_owned(),
                },
                "invalid date '2024/01/01', expected format YYYY-MM-DD",
            ),
            (
                EndNotAfterStart {
                    start_date: date(2024, 2, 1),
                    end_date: date(2024, 1, 1),
                },
                "end_date (2024-01-01) must be after start_date (2024-02-01)",
            ),
            (
                SeasonsOverlap {
                    a: 0,
                    b: 16,
                    tolerance_days: 7,
                },
                "seasons 0 and 16 overlap within one resolution level; \
                 seasons whose spans differ by at most 7 days \
                 form one level and must not share a calendar day",
            ),
            (
                SeasonIdRequired { stage_id: 6 },
                "stage 6: declare an explicit season_id: a multi-resolution \
                 season_map cannot be auto-resolved",
            ),
            (
                SeasonIdMismatch {
                    stage_id: 7,
                    declared: 5,
                    start_date: date(2024, 3, 1),
                    derived_id: 2,
                },
                "stage 7 declares season_id 5 but start_date 2024-03-01 \
                 resolves to season_id 2; declare 2, or omit season_id to \
                 derive it automatically",
            ),
        ];
        assert_eq!(table.len(), StagesReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            PostStudyIdOutOfOrder {
                start_date: date(2025, 1, 1),
                id: 13,
                expected: None,
            }
            .to_string(),
            "stage starting 2025-01-01 has id 13, expected an id beyond i32 \
             (the largest study stage id + 1 + its position in start_date order)"
        );
        assert_eq!(
            TransitionWeightsInvalid {
                source_id: 1,
                defect: WeightSumDefect::NonFinite,
            }
            .to_string(),
            "outgoing transition probabilities from source 1 has a non-finite sum; a weight \
             vector must have a positive, finite sum to normalize to 1.0"
        );
    }
}
