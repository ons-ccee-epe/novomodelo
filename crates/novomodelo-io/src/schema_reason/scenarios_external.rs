//! Reasons an external-scenario file or the correlation file fails the schema check.

use std::fmt;

/// A schema failure of an external-scenario Parquet file or of `correlation.json`; `Display` is
/// the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ScenariosExternalReason {
    /// A negative `stage_id`.
    NegativeStageId {
        /// The declared `stage_id`.
        stage_id: i32,
    },
    /// A negative `scenario_id`.
    NegativeScenarioId {
        /// The declared `scenario_id`.
        scenario_id: i32,
    },
    /// A value column that is `NaN` or infinite.
    FieldNotFinite {
        /// The column name.
        name: &'static str,
        /// The declared value.
        value: f64,
    },
    /// Two rows with the same `(stage_id, scenario_id, entity)` key.
    DuplicateRow {
        /// The repeated `stage_id`.
        stage_id: i32,
        /// The repeated `scenario_id`.
        scenario_id: i32,
        /// The entity id column: `hydro_id`, `bus_id` or `ncs_id`.
        entity_key: &'static str,
        /// The repeated entity id.
        entity_id: i32,
    },
    /// A correlation file without any profile.
    NoProfiles,
    /// A schedule entry naming a profile that is not declared.
    UnknownProfile {
        /// The unknown `profile_name`.
        name: String,
    },
    /// A matrix whose row count differs from its entity count.
    RowCountMismatch {
        /// The number of matrix rows.
        rows: usize,
        /// The number of declared entities.
        entities: usize,
    },
    /// A matrix row whose length differs from the entity count.
    MatrixNotSquare {
        /// The zero-based row index.
        row: usize,
        /// The length of that row.
        columns: usize,
        /// The entity count.
        expected: usize,
    },
    /// A matrix element outside `[-1.0, 1.0]`.
    CorrelationOutOfRange {
        /// The declared element.
        value: f64,
    },
    /// A diagonal element that is not `1.0`.
    DiagonalNotOne {
        /// The zero-based diagonal index.
        index: usize,
        /// The declared element.
        value: f64,
    },
    /// A matrix whose element differs from its mirror.
    MatrixNotSymmetric {
        /// The zero-based row of the element.
        row: usize,
        /// The zero-based column of the element.
        col: usize,
        /// The element at `[row][col]`.
        value: f64,
        /// The element at `[col][row]`.
        mirror: f64,
    },
}

impl fmt::Display for ScenariosExternalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NegativeStageId { stage_id } => {
                write!(f, "stage_id must be >= 0, got {stage_id}")
            }
            Self::NegativeScenarioId { scenario_id } => {
                write!(f, "scenario_id must be >= 0 (0-based), got {scenario_id}")
            }
            Self::FieldNotFinite { name, value } => {
                write!(f, "{name} must be finite, got {value}")
            }
            Self::DuplicateRow {
                stage_id,
                scenario_id,
                entity_key,
                entity_id,
            } => write!(
                f,
                "duplicate row: stage_id={stage_id}, scenario_id={scenario_id}, \
                 {entity_key}={entity_id}"
            ),
            Self::NoProfiles => f.write_str("at least one correlation profile must be defined"),
            Self::UnknownProfile { name } => {
                write!(f, "profile_name \"{name}\" not found in profiles")
            }
            Self::RowCountMismatch { rows, entities } => write!(
                f,
                "matrix row count ({rows}) must equal entity count ({entities})"
            ),
            Self::MatrixNotSquare {
                row,
                columns,
                expected,
            } => write!(
                f,
                "matrix is not square: row {row} has {columns} columns but expected {expected}"
            ),
            Self::CorrelationOutOfRange { value } => {
                write!(f, "correlation value {value} is outside [-1.0, 1.0]")
            }
            Self::DiagonalNotOne { index, value } => {
                write!(
                    f,
                    "diagonal entry at [{index}][{index}] must be 1.0, got {value}"
                )
            }
            Self::MatrixNotSymmetric {
                row,
                col,
                value,
                mirror,
            } => write!(
                f,
                "matrix is not symmetric: m[{row}][{col}]={value} vs m[{col}][{row}]={mirror}"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ScenariosExternalReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("NegativeStageId", Self::NegativeStageId { stage_id: -2 }),
            (
                "NegativeScenarioId",
                Self::NegativeScenarioId { scenario_id: -1 },
            ),
            (
                "FieldNotFinite",
                Self::FieldNotFinite {
                    name: "value_m3s",
                    value: f64::NAN,
                },
            ),
            (
                "DuplicateRow",
                Self::DuplicateRow {
                    stage_id: 3,
                    scenario_id: 1,
                    entity_key: "hydro_id",
                    entity_id: 7,
                },
            ),
            ("NoProfiles", Self::NoProfiles),
            (
                "UnknownProfile",
                Self::UnknownProfile {
                    name: "nonexistent".to_owned(),
                },
            ),
            (
                "RowCountMismatch",
                Self::RowCountMismatch {
                    rows: 2,
                    entities: 3,
                },
            ),
            (
                "MatrixNotSquare",
                Self::MatrixNotSquare {
                    row: 1,
                    columns: 1,
                    expected: 2,
                },
            ),
            (
                "CorrelationOutOfRange",
                Self::CorrelationOutOfRange { value: -1.5 },
            ),
            (
                "DiagonalNotOne",
                Self::DiagonalNotOne {
                    index: 0,
                    value: 0.9,
                },
            ),
            (
                "MatrixNotSymmetric",
                Self::MatrixNotSymmetric {
                    row: 0,
                    col: 1,
                    value: 0.8,
                    mirror: 0.7,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ScenariosExternalReason;
    use super::ScenariosExternalReason::{
        CorrelationOutOfRange, DiagonalNotOne, DuplicateRow, FieldNotFinite, MatrixNotSquare,
        MatrixNotSymmetric, NegativeScenarioId, NegativeStageId, NoProfiles, RowCountMismatch,
        UnknownProfile,
    };

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ScenariosExternalReason, &str); 14] = [
            (
                NegativeStageId { stage_id: -2 },
                "stage_id must be >= 0, got -2",
            ),
            (
                NegativeScenarioId { scenario_id: -1 },
                "scenario_id must be >= 0 (0-based), got -1",
            ),
            (
                FieldNotFinite {
                    name: "value_m3s",
                    value: f64::NAN,
                },
                "value_m3s must be finite, got NaN",
            ),
            (
                FieldNotFinite {
                    name: "value_mw",
                    value: f64::INFINITY,
                },
                "value_mw must be finite, got inf",
            ),
            (
                DuplicateRow {
                    stage_id: 3,
                    scenario_id: 1,
                    entity_key: "hydro_id",
                    entity_id: 7,
                },
                "duplicate row: stage_id=3, scenario_id=1, hydro_id=7",
            ),
            (
                DuplicateRow {
                    stage_id: 3,
                    scenario_id: 1,
                    entity_key: "bus_id",
                    entity_id: 7,
                },
                "duplicate row: stage_id=3, scenario_id=1, bus_id=7",
            ),
            (
                DuplicateRow {
                    stage_id: 3,
                    scenario_id: 1,
                    entity_key: "ncs_id",
                    entity_id: 7,
                },
                "duplicate row: stage_id=3, scenario_id=1, ncs_id=7",
            ),
            (
                NoProfiles,
                "at least one correlation profile must be defined",
            ),
            (
                UnknownProfile {
                    name: "nonexistent".to_owned(),
                },
                "profile_name \"nonexistent\" not found in profiles",
            ),
            (
                RowCountMismatch {
                    rows: 2,
                    entities: 3,
                },
                "matrix row count (2) must equal entity count (3)",
            ),
            (
                MatrixNotSquare {
                    row: 1,
                    columns: 1,
                    expected: 2,
                },
                "matrix is not square: row 1 has 1 columns but expected 2",
            ),
            (
                CorrelationOutOfRange { value: -1.5 },
                "correlation value -1.5 is outside [-1.0, 1.0]",
            ),
            (
                DiagonalNotOne {
                    index: 0,
                    value: 0.9,
                },
                "diagonal entry at [0][0] must be 1.0, got 0.9",
            ),
            (
                MatrixNotSymmetric {
                    row: 0,
                    col: 1,
                    value: 0.8,
                    mirror: 0.7,
                },
                "matrix is not symmetric: m[0][1]=0.8 vs m[1][0]=0.7",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
