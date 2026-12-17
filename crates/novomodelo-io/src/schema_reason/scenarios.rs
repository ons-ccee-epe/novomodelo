//! Reasons a stochastic-scenario file fails the schema check.

use std::fmt;

use super::column::RetiredColumnInstruction;

/// The kind of rows a [`ScenariosReason::OrphanedRows`] reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrphanKind {
    /// Rows of `inflow_ar_coefficients.parquet`.
    ArCoefficients,
    /// Rows of `inflow_annual_component.parquet`.
    AnnualComponentRows,
}

impl fmt::Display for OrphanKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ArCoefficients => "AR coefficients",
            Self::AnnualComponentRows => "annual_component rows",
        })
    }
}

/// A schema failure of a stochastic-scenario file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ScenariosReason {
    /// An NCS availability mean that is not finite or lies outside `[0, 1]`.
    MeanOutOfUnitRange {
        /// The declared mean.
        value: f64,
    },
    /// An inflow-history file without windowed `start_date`/`end_date` columns.
    WindowedColumnsRequired,
    /// A Date32 value outside the representable calendar.
    InvalidDate32 {
        /// The raw day count since the Unix epoch.
        raw: i32,
    },
    /// A second factor entry for the same entity and stage.
    DuplicateFactorEntry {
        /// JSON key of the entity id, `bus_id` or `ncs_id`.
        entity_key: &'static str,
        /// The entity id.
        entity_id: i32,
        /// The stage id.
        stage_id: i32,
        /// The array the entry sits in.
        array: &'static str,
    },
    /// A block factor that is NaN, infinite, negative or `-0.0`.
    BlockFactorInvalid {
        /// The declared factor.
        value: f64,
    },
    /// A second annual-component row for the same hydro and stage.
    DuplicateAnnualRow {
        /// The hydro id.
        hydro_id: i32,
        /// The stage id.
        stage_id: i32,
    },
    /// Rows keyed by `(hydro_id, stage_id)` pairs that no seasonal-stats row carries.
    OrphanedRows {
        /// The kind of rows.
        kind: OrphanKind,
        /// The unmatched `(hydro_id, stage_id)` pairs, ascending.
        keys: Vec<(i32, i32)>,
    },
    /// A null in a column that does not accept nulls.
    NullInNonNullColumn {
        /// The column name.
        column: &'static str,
    },
    /// An annual-component value that is NaN or infinite.
    ValueNotFiniteStrict {
        /// The declared value.
        value: f64,
    },
    /// An annual-component standard deviation that is not finite and positive.
    AnnualStdNotPositive {
        /// The declared standard deviation.
        value: f64,
    },
    /// An AR coefficient lag below 1.
    LagBelowOne {
        /// The declared lag.
        lag: i32,
    },
    /// A noise-opening entity count that differs from the expected dimension.
    EntityCountMismatch {
        /// The expected entity count.
        expected: usize,
        /// The entity count found.
        actual: usize,
    },
    /// A noise-opening stage count that differs from the declared stage count.
    StageCountMismatch {
        /// The declared stage count.
        expected: usize,
        /// The stage count found.
        actual: usize,
    },
    /// A stage whose loaded opening count differs from the declared count.
    OpeningCountMismatch {
        /// The stage id.
        stage_id: i32,
        /// The declared opening count.
        declared: usize,
        /// The opening count found.
        found: usize,
    },
    /// An opening count that does not fit in a `u32`.
    OpeningCountOverflow {
        /// The opening count.
        count: usize,
    },
    /// A stage whose opening indices are not `0..count`.
    MissingOpeningIndices {
        /// The stage id.
        stage_id: i32,
    },
}

impl fmt::Display for ScenariosReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MeanOutOfUnitRange { value } => {
                write!(f, "value must be finite and in [0, 1], got {value}")
            }
            Self::WindowedColumnsRequired => {
                fmt::Display::fmt(&RetiredColumnInstruction::InflowHistoryWindowed, f)
            }
            Self::InvalidDate32 { raw } => {
                write!(
                    f,
                    "cannot convert date32 value {raw} to a valid calendar date"
                )
            }
            Self::DuplicateFactorEntry {
                entity_key,
                entity_id,
                stage_id,
                array,
            } => write!(
                f,
                "duplicate ({entity_key}={entity_id}, stage_id={stage_id}) in {array}"
            ),
            Self::BlockFactorInvalid { value } => {
                write!(f, "factor must be finite, >= 0.0 and not -0.0, got {value}")
            }
            Self::DuplicateAnnualRow { hydro_id, stage_id } => {
                write!(
                    f,
                    "duplicate row for (hydro_id={hydro_id}, stage_id={stage_id})"
                )
            }
            Self::OrphanedRows { kind, keys } => {
                write!(f, "orphaned {kind} for ")?;
                for (i, (hydro_id, stage_id)) in keys.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "(hydro_id={hydro_id}, stage_id={stage_id})")?;
                }
                f.write_str(" have no matching inflow_seasonal_stats row")
            }
            Self::NullInNonNullColumn { column } => {
                write!(f, "null value in non-null column {column}")
            }
            Self::ValueNotFiniteStrict { value } => write!(
                f,
                "value must be finite (NaN and ±infinity are rejected), got {value}"
            ),
            Self::AnnualStdNotPositive { value } => write!(
                f,
                "value must be finite and > 0.0 (sample std must be positive), got {value}"
            ),
            Self::LagBelowOne { lag } => write!(f, "lag must be >= 1 (1-based), got {lag}"),
            Self::EntityCountMismatch { expected, actual } => write!(
                f,
                "dimension mismatch: expected {expected} entities, found {actual}"
            ),
            Self::StageCountMismatch { expected, actual } => write!(
                f,
                "stage count mismatch: expected {expected} stages, found {actual}"
            ),
            Self::OpeningCountMismatch {
                stage_id,
                declared,
                found,
            } => write!(
                f,
                "opening count mismatch for stage {stage_id}: declared {declared} openings, \
                 found {found}"
            ),
            Self::OpeningCountOverflow { count } => {
                write!(f, "opening count {count} exceeds u32::MAX")
            }
            Self::MissingOpeningIndices { stage_id } => {
                write!(f, "missing opening indices for stage {stage_id}")
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ScenariosReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "MeanOutOfUnitRange",
                Self::MeanOutOfUnitRange { value: 1.5 },
            ),
            ("WindowedColumnsRequired", Self::WindowedColumnsRequired),
            ("InvalidDate32", Self::InvalidDate32 { raw: i32::MAX }),
            (
                "DuplicateFactorEntry",
                Self::DuplicateFactorEntry {
                    entity_key: "bus_id",
                    entity_id: 3,
                    stage_id: 12,
                    array: "load_factors",
                },
            ),
            (
                "BlockFactorInvalid",
                Self::BlockFactorInvalid { value: -0.0 },
            ),
            (
                "DuplicateAnnualRow",
                Self::DuplicateAnnualRow {
                    hydro_id: 1,
                    stage_id: 0,
                },
            ),
            (
                "OrphanedRows",
                Self::OrphanedRows {
                    kind: OrphanKind::ArCoefficients,
                    keys: vec![(5, 0), (7, 3)],
                },
            ),
            (
                "NullInNonNullColumn",
                Self::NullInNonNullColumn {
                    column: "annual_mean_m3s",
                },
            ),
            (
                "ValueNotFiniteStrict",
                Self::ValueNotFiniteStrict { value: f64::NAN },
            ),
            (
                "AnnualStdNotPositive",
                Self::AnnualStdNotPositive { value: 0.0 },
            ),
            ("LagBelowOne", Self::LagBelowOne { lag: 0 }),
            (
                "EntityCountMismatch",
                Self::EntityCountMismatch {
                    expected: 2,
                    actual: 3,
                },
            ),
            (
                "StageCountMismatch",
                Self::StageCountMismatch {
                    expected: 3,
                    actual: 2,
                },
            ),
            (
                "OpeningCountMismatch",
                Self::OpeningCountMismatch {
                    stage_id: 1,
                    declared: 2,
                    found: 3,
                },
            ),
            (
                "OpeningCountOverflow",
                Self::OpeningCountOverflow {
                    count: 4_294_967_296,
                },
            ),
            (
                "MissingOpeningIndices",
                Self::MissingOpeningIndices { stage_id: 1 },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ScenariosReason::{
        AnnualStdNotPositive, BlockFactorInvalid, DuplicateAnnualRow, DuplicateFactorEntry,
        EntityCountMismatch, InvalidDate32, LagBelowOne, MeanOutOfUnitRange, MissingOpeningIndices,
        NullInNonNullColumn, OpeningCountMismatch, OpeningCountOverflow, OrphanedRows,
        StageCountMismatch, ValueNotFiniteStrict, WindowedColumnsRequired,
    };
    use super::{OrphanKind, ScenariosReason};

    #[test]
    fn stats_display_matches_the_pre_migration_text() {
        let table: [(ScenariosReason, &str); 2] = [
            (
                MeanOutOfUnitRange { value: 1.5 },
                "value must be finite and in [0, 1], got 1.5",
            ),
            (
                MeanOutOfUnitRange { value: f64::NAN },
                "value must be finite and in [0, 1], got NaN",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn series_display_matches_the_pre_migration_text() {
        let table: [(ScenariosReason, &str); 5] = [
            (
                WindowedColumnsRequired,
                "scenarios/inflow_history.parquet must carry windowed \"start_date\"/\"end_date\" \
                 columns; a point-dated \"date\" column is not read",
            ),
            (
                InvalidDate32 { raw: i32::MAX },
                "cannot convert date32 value 2147483647 to a valid calendar date",
            ),
            (
                DuplicateFactorEntry {
                    entity_key: "bus_id",
                    entity_id: 3,
                    stage_id: 12,
                    array: "load_factors",
                },
                "duplicate (bus_id=3, stage_id=12) in load_factors",
            ),
            (
                DuplicateFactorEntry {
                    entity_key: "ncs_id",
                    entity_id: 0,
                    stage_id: 0,
                    array: "non_controllable_factors",
                },
                "duplicate (ncs_id=0, stage_id=0) in non_controllable_factors",
            ),
            (
                BlockFactorInvalid { value: -0.0 },
                "factor must be finite, >= 0.0 and not -0.0, got -0",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn model_display_matches_the_pre_migration_text() {
        let table: [(ScenariosReason, &str); 16] = [
            (
                DuplicateAnnualRow {
                    hydro_id: 1,
                    stage_id: 0,
                },
                "duplicate row for (hydro_id=1, stage_id=0)",
            ),
            (
                OrphanedRows {
                    kind: OrphanKind::ArCoefficients,
                    keys: vec![(5, 0), (7, 3)],
                },
                "orphaned AR coefficients for (hydro_id=5, stage_id=0), (hydro_id=7, stage_id=3) \
                 have no matching inflow_seasonal_stats row",
            ),
            (
                OrphanedRows {
                    kind: OrphanKind::AnnualComponentRows,
                    keys: vec![(2, 0)],
                },
                "orphaned annual_component rows for (hydro_id=2, stage_id=0) have no matching \
                 inflow_seasonal_stats row",
            ),
            (
                NullInNonNullColumn {
                    column: "annual_mean_m3s",
                },
                "null value in non-null column annual_mean_m3s",
            ),
            (
                ValueNotFiniteStrict { value: f64::NAN },
                "value must be finite (NaN and ±infinity are rejected), got NaN",
            ),
            (
                ValueNotFiniteStrict {
                    value: f64::INFINITY,
                },
                "value must be finite (NaN and ±infinity are rejected), got inf",
            ),
            (
                AnnualStdNotPositive { value: 0.0 },
                "value must be finite and > 0.0 (sample std must be positive), got 0",
            ),
            (
                AnnualStdNotPositive { value: -1.5 },
                "value must be finite and > 0.0 (sample std must be positive), got -1.5",
            ),
            (LagBelowOne { lag: 0 }, "lag must be >= 1 (1-based), got 0"),
            (
                LagBelowOne { lag: -2 },
                "lag must be >= 1 (1-based), got -2",
            ),
            (
                EntityCountMismatch {
                    expected: 2,
                    actual: 3,
                },
                "dimension mismatch: expected 2 entities, found 3",
            ),
            (
                StageCountMismatch {
                    expected: 3,
                    actual: 2,
                },
                "stage count mismatch: expected 3 stages, found 2",
            ),
            (
                OpeningCountMismatch {
                    stage_id: 1,
                    declared: 2,
                    found: 3,
                },
                "opening count mismatch for stage 1: declared 2 openings, found 3",
            ),
            (
                OpeningCountOverflow {
                    count: 4_294_967_296,
                },
                "opening count 4294967296 exceeds u32::MAX",
            ),
            (
                MissingOpeningIndices { stage_id: 1 },
                "missing opening indices for stage 1",
            ),
            (
                MissingOpeningIndices { stage_id: -4 },
                "missing opening indices for stage -4",
            ),
        ];
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }

    #[test]
    fn orphan_kind_display_is_the_pre_migration_label() {
        assert_eq!(OrphanKind::ArCoefficients.to_string(), "AR coefficients");
        assert_eq!(
            OrphanKind::AnnualComponentRows.to_string(),
            "annual_component rows"
        );
    }
}
