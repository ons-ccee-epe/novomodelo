//! Reasons the windowed-history, post-study-stage and initial-condition files fail the schema check.

use std::fmt;

/// A schema failure of a legacy-format file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum LegacyReason {
    /// A window date that is not an ISO 8601 calendar date.
    InvalidWindowDate {
        /// Path of the date field, such as `recent_observations[0].start_date`.
        field: String,
        /// The text as written in the file.
        raw: String,
    },
    /// A post-study stage duration that is not a finite number above zero.
    DurationNotPositive {
        /// The declared duration in hours.
        value: f64,
    },
    /// A thermal bound that points past the declared post-study stages.
    StageIndexOutOfRange {
        /// The declared `post_study_stage_index`.
        index: usize,
        /// Number of declared post-study stages.
        num_stages: usize,
    },
    /// Two thermal bounds for the same thermal and post-study stage.
    DuplicateThermalBound {
        /// Id of the thermal.
        thermal_id: i32,
        /// The repeated `post_study_stage_index`.
        index: usize,
    },
    /// A hydro id that appears twice in one initial-condition array.
    DuplicateHydroId {
        /// The repeated hydro id.
        hydro_id: i32,
        /// Name of the array that holds it.
        array: &'static str,
    },
    /// A hydro id that appears in both initial-condition storage arrays.
    HydroInBothArrays {
        /// The hydro id.
        hydro_id: i32,
    },
}

impl fmt::Display for LegacyReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWindowDate { field, raw } => write!(
                f,
                "{field} '{raw}' is not a valid ISO 8601 date (expected YYYY-MM-DD)"
            ),
            Self::DurationNotPositive { value } => {
                write!(
                    f,
                    "duration_hours must be a finite number > 0.0, got {value}"
                )
            }
            Self::StageIndexOutOfRange { index, num_stages } => write!(
                f,
                "post_study_stage_index {index} is out of range for {num_stages} post-study \
                 stage(s)"
            ),
            Self::DuplicateThermalBound { thermal_id, index } => write!(
                f,
                "duplicate (thermal_id {thermal_id}, post_study_stage_index {index}) in \
                 thermal_bounds"
            ),
            Self::DuplicateHydroId { hydro_id, array } => {
                write!(f, "duplicate hydro_id {hydro_id} in {array}")
            }
            Self::HydroInBothArrays { hydro_id } => write!(
                f,
                "hydro_id {hydro_id} appears in both storage and filling_storage; \
                 a hydro must appear in exactly one of the two arrays"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl LegacyReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "InvalidWindowDate",
                Self::InvalidWindowDate {
                    field: "recent_observations[0].start_date".to_owned(),
                    raw: "2024-13-01".to_owned(),
                },
            ),
            (
                "DurationNotPositive",
                Self::DurationNotPositive { value: 0.0 },
            ),
            (
                "StageIndexOutOfRange",
                Self::StageIndexOutOfRange {
                    index: 3,
                    num_stages: 2,
                },
            ),
            (
                "DuplicateThermalBound",
                Self::DuplicateThermalBound {
                    thermal_id: 4,
                    index: 1,
                },
            ),
            (
                "DuplicateHydroId",
                Self::DuplicateHydroId {
                    hydro_id: 7,
                    array: "storage",
                },
            ),
            ("HydroInBothArrays", Self::HydroInBothArrays { hydro_id: 7 }),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::LegacyReason;
    use super::LegacyReason::{
        DuplicateHydroId, DuplicateThermalBound, DurationNotPositive, HydroInBothArrays,
        InvalidWindowDate, StageIndexOutOfRange,
    };

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(LegacyReason, &str); 6] = [
            (
                InvalidWindowDate {
                    field: "recent_observations[0].start_date".to_owned(),
                    raw: "2024-13-01".to_owned(),
                },
                "recent_observations[0].start_date '2024-13-01' is not a valid ISO 8601 date \
                 (expected YYYY-MM-DD)",
            ),
            (
                DurationNotPositive { value: 0.0 },
                "duration_hours must be a finite number > 0.0, got 0",
            ),
            (
                StageIndexOutOfRange {
                    index: 3,
                    num_stages: 2,
                },
                "post_study_stage_index 3 is out of range for 2 post-study stage(s)",
            ),
            (
                DuplicateThermalBound {
                    thermal_id: 4,
                    index: 1,
                },
                "duplicate (thermal_id 4, post_study_stage_index 1) in thermal_bounds",
            ),
            (
                DuplicateHydroId {
                    hydro_id: 7,
                    array: "storage",
                },
                "duplicate hydro_id 7 in storage",
            ),
            (
                HydroInBothArrays { hydro_id: 7 },
                "hydro_id 7 appears in both storage and filling_storage; a hydro must appear in \
                 exactly one of the two arrays",
            ),
        ];
        assert_eq!(table.len(), LegacyReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
