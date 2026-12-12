//! Reasons a boundary-conditions file fails the schema check.

use std::fmt;

use chrono::NaiveDate;

/// A schema failure of a boundary-conditions file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundaryReason {
    /// Two windows of one entity that start on the same date.
    DuplicateWindowStart {
        /// Label of the entity id column.
        entity_label: &'static str,
        /// Id of the entity the windows belong to.
        entity_id: i32,
        /// The repeated start date.
        start_date: NaiveDate,
        /// Label of the windowed array.
        surface: String,
    },
    /// A bound-row value that is NaN or infinite.
    BoundValueNotFinite {
        /// JSON key.
        name: &'static str,
        /// The offending value.
        value: f64,
    },
    /// A bound row whose `max_mw` is below its `min_mw`.
    MaxBelowMinForCell {
        /// The declared `max_mw`.
        max_mw: f64,
        /// The declared `min_mw`.
        min_mw: f64,
        /// Identifiers of the row.
        cell: String,
    },
    /// An id that appears twice in one list.
    DuplicateListId {
        /// Label of the id column.
        id_label: &'static str,
        /// The repeated id.
        id: i32,
        /// Name of the list that holds it.
        list: String,
    },
    /// A post-study bound whose `stage_id` is absent from the thermal calendar.
    UnknownPostStudyStage {
        /// The undeclared `stage_id`.
        stage_id: i32,
        /// Id of the thermal that declares the bound.
        thermal_id: i32,
        /// The `stage_id`s the thermal calendar declares.
        declared: Vec<i32>,
    },
}

impl fmt::Display for BoundaryReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateWindowStart {
                entity_label,
                entity_id,
                start_date,
                surface,
            } => write!(
                f,
                "duplicate ({entity_label} {entity_id}, start_date {start_date}) in {surface}"
            ),
            Self::BoundValueNotFinite { name, value } => {
                write!(f, "{name} must be a finite number, got {value}")
            }
            Self::MaxBelowMinForCell {
                max_mw,
                min_mw,
                cell,
            } => write!(
                f,
                "max_mw ({max_mw}) must be >= min_mw ({min_mw}) for {cell}"
            ),
            Self::DuplicateListId { id_label, id, list } => {
                write!(f, "duplicate {id_label} {id} in {list}")
            }
            Self::UnknownPostStudyStage {
                stage_id,
                thermal_id,
                declared,
            } => write!(
                f,
                "stage_id {stage_id} of thermal_id {thermal_id} is not a post_study_thermal_stages \
                 id in stages.json (declared: {declared:?})"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl BoundaryReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::test_support::date;

        vec![
            (
                "DuplicateWindowStart",
                Self::DuplicateWindowStart {
                    entity_label: "thermal_id",
                    entity_id: 7,
                    start_date: date(2026, 1, 1),
                    surface: "thermals[0].commitments".to_owned(),
                },
            ),
            (
                "BoundValueNotFinite",
                Self::BoundValueNotFinite {
                    name: "min_mw",
                    value: f64::NAN,
                },
            ),
            (
                "MaxBelowMinForCell",
                Self::MaxBelowMinForCell {
                    max_mw: 5.0,
                    min_mw: 10.0,
                    cell: "thermal_id 1, stage_id 3".to_owned(),
                },
            ),
            (
                "DuplicateListId",
                Self::DuplicateListId {
                    id_label: "hydro_id",
                    id: 5,
                    list: "hydros".to_owned(),
                },
            ),
            (
                "UnknownPostStudyStage",
                Self::UnknownPostStudyStage {
                    stage_id: 99,
                    thermal_id: 86,
                    declared: vec![121, 122],
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::BoundaryReason;
    use super::BoundaryReason::{
        BoundValueNotFinite, DuplicateListId, DuplicateWindowStart, MaxBelowMinForCell,
        UnknownPostStudyStage,
    };
    use crate::test_support::date;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(BoundaryReason, &str); 5] = [
            (
                DuplicateWindowStart {
                    entity_label: "thermal_id",
                    entity_id: 7,
                    start_date: date(2026, 1, 1),
                    surface: "thermals[0].commitments".to_owned(),
                },
                "duplicate (thermal_id 7, start_date 2026-01-01) in thermals[0].commitments",
            ),
            (
                BoundValueNotFinite {
                    name: "min_mw",
                    value: f64::NAN,
                },
                "min_mw must be a finite number, got NaN",
            ),
            (
                MaxBelowMinForCell {
                    max_mw: 5.0,
                    min_mw: 10.0,
                    cell: "thermal_id 1, stage_id 3".to_owned(),
                },
                "max_mw (5) must be >= min_mw (10) for thermal_id 1, stage_id 3",
            ),
            (
                DuplicateListId {
                    id_label: "hydro_id",
                    id: 5,
                    list: "hydros".to_owned(),
                },
                "duplicate hydro_id 5 in hydros",
            ),
            (
                UnknownPostStudyStage {
                    stage_id: 99,
                    thermal_id: 86,
                    declared: vec![121, 122],
                },
                "stage_id 99 of thermal_id 86 is not a post_study_thermal_stages id in \
                 stages.json (declared: [121, 122])",
            ),
        ];
        assert_eq!(table.len(), BoundaryReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
