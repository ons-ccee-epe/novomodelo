//! Reasons the hydro production-model files fail the schema check.

use std::fmt;

/// A schema failure of the hydro production-model files; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ProductionReason {
    /// A hydro that appears in more than one production-model entry.
    DuplicateHydro {
        /// The repeated hydro id.
        hydro_id: i32,
    },
    /// A stage range whose `start_stage_id` is after its `end_stage_id`.
    StageRangeInverted {
        /// The declared `start_stage_id`.
        start: i32,
        /// The declared `end_stage_id`.
        end: i32,
    },
    /// `productivity_mw_per_m3s` set on an entry whose model is `fpha`.
    ProductivityWithFpha,
    /// A `productivity_mw_per_m3s` that is negative, `NaN` or infinite.
    ProductivityInvalid {
        /// The declared value.
        value: f64,
    },
    /// An FPHA discretization count below zero.
    FphaCountNegative {
        /// JSON key.
        name: &'static str,
        /// The declared count.
        count: i32,
        /// The hydro the entry belongs to.
        hydro_id: i32,
    },
    /// An FPHA fit maximum that is not finite and strictly positive.
    FphaValueNotPositive {
        /// JSON key.
        name: &'static str,
        /// The declared value.
        value: f64,
        /// The hydro the entry belongs to.
        hydro_id: i32,
    },
    /// A fitting-window bound set both as an absolute volume and as a percentile.
    VolumeBoundAndPercentile {
        /// The absolute-volume key.
        absolute: &'static str,
        /// The percentile key.
        percentile: &'static str,
    },
    /// A reference volume that sets both `volume_hm3` and `percentile`.
    ReferenceVolumeBoth,
    /// A reference volume that sets neither `volume_hm3` nor `percentile`.
    ReferenceVolumeNeither,
    /// A reference-volume `percentile` outside `[0.0, 1.0]` or not finite.
    PercentileOutOfRange {
        /// The declared percentile.
        value: f64,
    },
    /// An angle plane-reduction `tolerance_deg` outside `[0, 90]` or not finite.
    AngleToleranceOutOfRange {
        /// The declared tolerance.
        value: f64,
    },
    /// A distance plane-reduction `tolerance_pct` that is negative or not finite.
    DistanceToleranceInvalid {
        /// The declared tolerance.
        value: f64,
    },
    /// A distance plane-reduction `n_samples` below one.
    DistanceSamplesZero {
        /// The declared sample count.
        n_samples: u32,
    },
    /// A productivity override value that is negative, `NaN` or infinite.
    ProductivityValueInvalid {
        /// The declared value.
        value: f64,
    },
    /// A `(hydro_id, stage_id)` key that appears twice in the productivity override table.
    DuplicateProductivityKey {
        /// The repeated hydro id.
        hydro_id: i32,
        /// The repeated stage id; `None` for the per-hydro default row.
        stage_id: Option<i32>,
    },
}

impl fmt::Display for ProductionReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateHydro { hydro_id } => write!(
                f,
                "duplicate hydro_id {hydro_id} — each hydro may appear at most once"
            ),
            Self::StageRangeInverted { start, end } => write!(
                f,
                "stage_ranges entry has start_stage_id ({start}) > end_stage_id ({end}); \
                 start_stage_id must be <= end_stage_id"
            ),
            Self::ProductivityWithFpha => {
                f.write_str("productivity_mw_per_m3s must not be set when model is 'fpha'")
            }
            Self::ProductivityInvalid { value } => write!(
                f,
                "productivity_mw_per_m3s must be finite and non-negative, got {value}"
            ),
            Self::FphaCountNegative {
                name,
                count,
                hydro_id,
            } => write!(
                f,
                "{name} must be non-negative, got {count} for hydro_id {hydro_id}"
            ),
            Self::FphaValueNotPositive {
                name,
                value,
                hydro_id,
            } => write!(
                f,
                "{name} must be finite and > 0.0, got {value} for hydro_id {hydro_id}"
            ),
            Self::VolumeBoundAndPercentile {
                absolute,
                percentile,
            } => write!(
                f,
                "mutually exclusive bounds: {absolute} and {percentile} cannot both be set; use \
                 absolute bounds OR percentiles, not both"
            ),
            Self::ReferenceVolumeBoth => f.write_str(
                "mutually exclusive fields: volume_hm3 and percentile cannot both be set; use an \
                 absolute volume OR a percentile, not both",
            ),
            Self::ReferenceVolumeNeither => {
                f.write_str("reference_volume must set exactly one of volume_hm3 or percentile")
            }
            Self::PercentileOutOfRange { value } => {
                write!(
                    f,
                    "percentile must be finite and in [0.0, 1.0], got {value}"
                )
            }
            Self::AngleToleranceOutOfRange { value } => write!(
                f,
                "angle tolerance_deg must be finite and in [0, 90], got {value}"
            ),
            Self::DistanceToleranceInvalid { value } => write!(
                f,
                "distance tolerance_pct must be finite and >= 0, got {value}"
            ),
            Self::DistanceSamplesZero { n_samples } => {
                write!(f, "distance n_samples must be >= 1, got {n_samples}")
            }
            Self::ProductivityValueInvalid { value } => write!(
                f,
                "value must be finite and non-negative (>= 0.0), got {value}"
            ),
            Self::DuplicateProductivityKey { hydro_id, stage_id } => {
                write!(f, "duplicate (hydro_id={hydro_id}, stage_id=")?;
                match stage_id {
                    Some(stage_id) => write!(f, "{stage_id}")?,
                    None => f.write_str("NULL")?,
                }
                f.write_str(") key")
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ProductionReason {
    /// One reason per variant, named by the variant; `DuplicateProductivityKey` takes its `None`
    /// stage.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("DuplicateHydro", Self::DuplicateHydro { hydro_id: 7 }),
            (
                "StageRangeInverted",
                Self::StageRangeInverted { start: 10, end: 5 },
            ),
            ("ProductivityWithFpha", Self::ProductivityWithFpha),
            (
                "ProductivityInvalid",
                Self::ProductivityInvalid { value: -1.5 },
            ),
            (
                "FphaCountNegative",
                Self::FphaCountNegative {
                    name: "volume_discretization_points",
                    count: -3,
                    hydro_id: 7,
                },
            ),
            (
                "FphaValueNotPositive",
                Self::FphaValueNotPositive {
                    name: "spillage_fit_max_m3s",
                    value: 0.0,
                    hydro_id: 7,
                },
            ),
            (
                "VolumeBoundAndPercentile",
                Self::VolumeBoundAndPercentile {
                    absolute: "volume_min_hm3",
                    percentile: "volume_min_percentile",
                },
            ),
            ("ReferenceVolumeBoth", Self::ReferenceVolumeBoth),
            ("ReferenceVolumeNeither", Self::ReferenceVolumeNeither),
            (
                "PercentileOutOfRange",
                Self::PercentileOutOfRange { value: 1.5 },
            ),
            (
                "AngleToleranceOutOfRange",
                Self::AngleToleranceOutOfRange { value: 95.0 },
            ),
            (
                "DistanceToleranceInvalid",
                Self::DistanceToleranceInvalid { value: -1.0 },
            ),
            (
                "DistanceSamplesZero",
                Self::DistanceSamplesZero { n_samples: 0 },
            ),
            (
                "ProductivityValueInvalid",
                Self::ProductivityValueInvalid { value: -2.0 },
            ),
            (
                "DuplicateProductivityKey",
                Self::DuplicateProductivityKey {
                    hydro_id: 3,
                    stage_id: None,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ProductionReason;
    use super::ProductionReason::{
        AngleToleranceOutOfRange, DistanceSamplesZero, DistanceToleranceInvalid, DuplicateHydro,
        DuplicateProductivityKey, FphaCountNegative, FphaValueNotPositive, PercentileOutOfRange,
        ProductivityInvalid, ProductivityValueInvalid, ProductivityWithFpha, ReferenceVolumeBoth,
        ReferenceVolumeNeither, StageRangeInverted, VolumeBoundAndPercentile,
    };

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ProductionReason, &str); 15] = [
            (
                DuplicateHydro { hydro_id: 7 },
                "duplicate hydro_id 7 — each hydro may appear at most once",
            ),
            (
                StageRangeInverted { start: 10, end: 5 },
                "stage_ranges entry has start_stage_id (10) > end_stage_id (5); start_stage_id \
                 must be <= end_stage_id",
            ),
            (
                ProductivityWithFpha,
                "productivity_mw_per_m3s must not be set when model is 'fpha'",
            ),
            (
                ProductivityInvalid { value: -1.5 },
                "productivity_mw_per_m3s must be finite and non-negative, got -1.5",
            ),
            (
                FphaCountNegative {
                    name: "volume_discretization_points",
                    count: -3,
                    hydro_id: 7,
                },
                "volume_discretization_points must be non-negative, got -3 for hydro_id 7",
            ),
            (
                FphaValueNotPositive {
                    name: "spillage_fit_max_m3s",
                    value: 0.0,
                    hydro_id: 7,
                },
                "spillage_fit_max_m3s must be finite and > 0.0, got 0 for hydro_id 7",
            ),
            (
                VolumeBoundAndPercentile {
                    absolute: "volume_min_hm3",
                    percentile: "volume_min_percentile",
                },
                "mutually exclusive bounds: volume_min_hm3 and volume_min_percentile cannot both \
                 be set; use absolute bounds OR percentiles, not both",
            ),
            (
                ReferenceVolumeBoth,
                "mutually exclusive fields: volume_hm3 and percentile cannot both be set; use an \
                 absolute volume OR a percentile, not both",
            ),
            (
                ReferenceVolumeNeither,
                "reference_volume must set exactly one of volume_hm3 or percentile",
            ),
            (
                PercentileOutOfRange { value: 1.5 },
                "percentile must be finite and in [0.0, 1.0], got 1.5",
            ),
            (
                AngleToleranceOutOfRange { value: 95.0 },
                "angle tolerance_deg must be finite and in [0, 90], got 95",
            ),
            (
                DistanceToleranceInvalid { value: -1.0 },
                "distance tolerance_pct must be finite and >= 0, got -1",
            ),
            (
                DistanceSamplesZero { n_samples: 0 },
                "distance n_samples must be >= 1, got 0",
            ),
            (
                ProductivityValueInvalid { value: -2.0 },
                "value must be finite and non-negative (>= 0.0), got -2",
            ),
            (
                DuplicateProductivityKey {
                    hydro_id: 3,
                    stage_id: Some(5),
                },
                "duplicate (hydro_id=3, stage_id=5) key",
            ),
        ];
        assert_eq!(table.len(), ProductionReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            VolumeBoundAndPercentile {
                absolute: "volume_max_hm3",
                percentile: "volume_max_percentile",
            }
            .to_string(),
            "mutually exclusive bounds: volume_max_hm3 and volume_max_percentile cannot both be \
             set; use absolute bounds OR percentiles, not both"
        );
        assert_eq!(
            DuplicateProductivityKey {
                hydro_id: 3,
                stage_id: None,
            }
            .to_string(),
            "duplicate (hydro_id=3, stage_id=NULL) key"
        );
    }
}
