//! Failures of the cross-scenario statistics.

use std::io;
use std::path::PathBuf;

use crate::output::OutputError;

/// Why a statistics run failed. Every variant but `Io`, `Parquet` and `Write`
/// reports an inconsistency in the raw outputs and names the file it was found in.
#[derive(Debug, thiserror::Error)]
pub enum StatisticsError {
    /// A raw file could not be opened or read.
    #[error("I/O error accessing {}: {source}", path.display())]
    Io {
        /// File that could not be accessed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: io::Error,
    },

    /// A raw Parquet file could not be decoded.
    #[error("cannot decode {}: {message}", path.display())]
    Parquet {
        /// File that failed to decode.
        path: PathBuf,
        /// Decoder message.
        message: String,
    },

    /// Writing the statistics output failed.
    #[error("{0}")]
    Write(#[from] OutputError),

    /// A value is NaN or infinite.
    #[error("non-finite value in column {column} of scenario {scenario_id} in {}", path.display())]
    NonFiniteValue {
        /// File holding the value.
        path: PathBuf,
        /// Column holding the value.
        column: String,
        /// Scenario the value belongs to.
        scenario_id: i32,
    },

    /// Scenario weights are present in some scenarios and absent in others.
    #[error("scenario weights are present in some scenarios and absent in others in {}", path.display())]
    MixedWeights {
        /// File with the mixed weights.
        path: PathBuf,
    },

    /// Census weights do not sum to one.
    #[error("census weights sum to {sum}, not 1, in {}", path.display())]
    CensusWeightSum {
        /// File with the weights.
        path: PathBuf,
        /// Sum found.
        sum: f64,
    },

    /// A census scenario has no raw output for a family.
    #[error("scenario {scenario_id} of the census has no {family} output")]
    MissingCensusScenario {
        /// Output family missing the scenario.
        family: String,
        /// Scenario that is missing.
        scenario_id: i32,
    },

    /// Every scenario was excluded.
    #[error("no scenario left to aggregate in {}", path.display())]
    NoScenarioLeft {
        /// File that had no scenario left.
        path: PathBuf,
    },

    /// Two scenarios share an id.
    #[error("duplicate scenario id {scenario_id} in {}", path.display())]
    DuplicateScenarioId {
        /// File holding the duplicate.
        path: PathBuf,
        /// Repeated scenario id.
        scenario_id: i32,
    },

    /// A scenario id is negative.
    #[error("negative scenario id {scenario_id} in {}", path.display())]
    NegativeScenarioId {
        /// File holding the id.
        path: PathBuf,
        /// Offending scenario id.
        scenario_id: i32,
    },

    /// A file's columns or types differ from the expected schema.
    #[error("unexpected schema in {}: {message}", path.display())]
    UnexpectedSchema {
        /// File with the unexpected schema.
        path: PathBuf,
        /// What differs.
        message: String,
    },

    /// A scenario has a different number of rows than the first scenario.
    #[error("{} has {found} rows, expected {expected}", path.display())]
    RowCountMismatch {
        /// File with the wrong row count.
        path: PathBuf,
        /// Rows in the first scenario.
        expected: usize,
        /// Rows found.
        found: usize,
    },

    /// A key, an accompanying value or its null pattern differs from the first scenario.
    #[error("column {column} differs from the first scenario at row {row} in {}", path.display())]
    ColumnMismatch {
        /// File holding the column.
        path: PathBuf,
        /// Column that differs.
        column: String,
        /// Row of the first difference.
        row: usize,
    },

    /// A row names a stage and block the study does not declare.
    #[error("block {block_id} of stage {stage_id} is not declared by the study")]
    UnknownBlock {
        /// Stage of the row.
        stage_id: i32,
        /// Block of the row.
        block_id: i32,
    },

    /// An entity's owning bus is not in the study.
    #[error("{family} entity {entity_id} has an owning bus the study does not declare")]
    UnknownOwningBus {
        /// Entity family.
        family: String,
        /// Entity whose bus is unknown.
        entity_id: i32,
    },
}

/// The failure class the CLI maps to an exit code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatisticsErrorClass {
    /// A file-system failure.
    Io,
    /// A defect of the run's own files or of the code.
    Internal,
}

impl StatisticsError {
    /// Class of this error; an `OutputError` inside `Write` is classed by its own variant.
    #[must_use]
    pub fn class(&self) -> StatisticsErrorClass {
        match self {
            Self::Io { .. } | Self::Write(OutputError::IoError { .. }) => StatisticsErrorClass::Io,
            Self::Write(
                OutputError::SerializationError { .. }
                | OutputError::SchemaError { .. }
                | OutputError::ManifestError { .. }
                | OutputError::ForeignEntry { .. },
            )
            | Self::Parquet { .. }
            | Self::NonFiniteValue { .. }
            | Self::MixedWeights { .. }
            | Self::CensusWeightSum { .. }
            | Self::MissingCensusScenario { .. }
            | Self::NoScenarioLeft { .. }
            | Self::DuplicateScenarioId { .. }
            | Self::NegativeScenarioId { .. }
            | Self::UnexpectedSchema { .. }
            | Self::RowCountMismatch { .. }
            | Self::ColumnMismatch { .. }
            | Self::UnknownBlock { .. }
            | Self::UnknownOwningBus { .. } => StatisticsErrorClass::Internal,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;

    fn path() -> PathBuf {
        PathBuf::from("simulation/hydros/scenario_id=0003/data.parquet")
    }

    fn output_errors() -> Vec<(OutputError, StatisticsErrorClass)> {
        vec![
            (
                OutputError::io(path(), io::Error::other("disk")),
                StatisticsErrorClass::Io,
            ),
            (
                OutputError::serialization("hydros", "bad batch"),
                StatisticsErrorClass::Internal,
            ),
            (
                OutputError::SchemaError {
                    file: "a.parquet".into(),
                    column: "c".into(),
                    message: "m".into(),
                },
                StatisticsErrorClass::Internal,
            ),
            (
                OutputError::ManifestError {
                    manifest_type: "statistics".into(),
                    message: "m".into(),
                },
                StatisticsErrorClass::Internal,
            ),
            (
                OutputError::ForeignEntry {
                    dir: "out".into(),
                    entry: "out/x".into(),
                },
                StatisticsErrorClass::Internal,
            ),
        ]
    }

    #[test]
    fn every_variant_maps_to_its_exit_class() {
        let internal = vec![
            StatisticsError::Parquet {
                path: path(),
                message: "m".into(),
            },
            StatisticsError::NonFiniteValue {
                path: path(),
                column: "c".into(),
                scenario_id: 3,
            },
            StatisticsError::MixedWeights { path: path() },
            StatisticsError::CensusWeightSum {
                path: path(),
                sum: 0.9,
            },
            StatisticsError::MissingCensusScenario {
                family: "hydros".into(),
                scenario_id: 3,
            },
            StatisticsError::NoScenarioLeft { path: path() },
            StatisticsError::DuplicateScenarioId {
                path: path(),
                scenario_id: 3,
            },
            StatisticsError::NegativeScenarioId {
                path: path(),
                scenario_id: -1,
            },
            StatisticsError::UnexpectedSchema {
                path: path(),
                message: "m".into(),
            },
            StatisticsError::RowCountMismatch {
                path: path(),
                expected: 2,
                found: 3,
            },
            StatisticsError::ColumnMismatch {
                path: path(),
                column: "c".into(),
                row: 1,
            },
            StatisticsError::UnknownBlock {
                stage_id: 1,
                block_id: 2,
            },
            StatisticsError::UnknownOwningBus {
                family: "thermals".into(),
                entity_id: 4,
            },
        ];
        for err in &internal {
            assert_eq!(err.class(), StatisticsErrorClass::Internal, "{err}");
        }
        let io = StatisticsError::Io {
            path: path(),
            source: io::Error::other("disk"),
        };
        assert_eq!(io.class(), StatisticsErrorClass::Io);
        for (inner, class) in output_errors() {
            let err = StatisticsError::from(inner);
            assert_eq!(err.class(), class, "{err}");
        }
    }

    #[test]
    fn the_non_finite_message_names_file_column_and_scenario() {
        let err = StatisticsError::NonFiniteValue {
            path: path(),
            column: "turbined_m3s".into(),
            scenario_id: 3,
        };
        assert_eq!(
            err.to_string(),
            "non-finite value in column turbined_m3s of scenario 3 in \
             simulation/hydros/scenario_id=0003/data.parquet"
        );
    }

    #[test]
    fn io_failures_keep_their_source() {
        let err = StatisticsError::Io {
            path: path(),
            source: io::Error::other("disk full"),
        };
        assert_eq!(
            err.source().map(ToString::to_string).as_deref(),
            Some("disk full")
        );

        let err = StatisticsError::from(OutputError::serialization("hydros", "bad batch"));
        assert!(matches!(
            err.source().and_then(|s| s.downcast_ref::<OutputError>()),
            Some(OutputError::SerializationError { .. })
        ));
        assert_eq!(
            err.to_string(),
            "serialization error for entity hydros: bad batch"
        );
    }
}
