//! Failures of the cross-scenario statistics.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use crate::output::OutputError;

/// Counts of non-finite raw values by (measure position, scenario position).
pub(crate) type NonFiniteTally = BTreeMap<(usize, usize), u64>;

/// A raw column holding NaN or infinite values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonFiniteColumn {
    /// Subpath of the family holding the column.
    pub family: String,
    /// The column.
    pub column: String,
    /// Scenarios holding a non-finite value in the column, ascending.
    pub scenario_ids: Vec<i32>,
    /// Non-finite values in the column over all scenarios.
    pub count: u64,
}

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

    /// Raw values are NaN or infinite.
    #[error("{}", non_finite_message(tree, *iteration, columns))]
    NonFiniteValues {
        /// Directory of the raw tree.
        tree: PathBuf,
        /// Forward iteration, or `None` for the simulation.
        iteration: Option<u64>,
        /// Every offending column, in family order and then raw column order.
        columns: Vec<NonFiniteColumn>,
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

    /// Scenarios of the summary lack a file of a family that other scenarios have.
    #[error("{}", missing_scenario_file_message(*iteration, family, scenario_ids))]
    MissingScenarioFile {
        /// Forward iteration, or `None` for the simulation.
        iteration: Option<u64>,
        /// Subpath of the family.
        family: String,
        /// Scenario ids without the file, ascending.
        scenario_ids: Vec<i32>,
    },

    /// The summary lists no scenario.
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

fn non_finite_message(tree: &Path, iteration: Option<u64>, columns: &[NonFiniteColumn]) -> String {
    let columns = columns
        .iter()
        .map(|c| {
            let ids = c
                .scenario_ids
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let value = if c.count == 1 { "value" } else { "values" };
            let scenario = match (iteration.is_some(), c.scenario_ids.len() == 1) {
                (false, true) => "scenario",
                (false, false) => "scenarios",
                (true, true) => "forward pass",
                (true, false) => "forward passes",
            };
            format!(
                "{}/{}: {} {value} in {scenario} {ids}",
                c.family, c.column, c.count
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let at = iteration.map_or_else(String::new, |i| format!(", iteration {i}"));
    format!(
        "non-finite raw values under {}{at}: {columns}",
        tree.display()
    )
}

fn missing_scenario_file_message(
    iteration: Option<u64>,
    family: &str,
    scenario_ids: &[i32],
) -> String {
    let ids = scenario_ids
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let one = scenario_ids.len() == 1;
    match iteration {
        None if one => {
            format!("scenario {ids} lacks a {family} output file that other scenarios have")
        }
        None => format!("scenarios {ids} lack a {family} output file that other scenarios have"),
        Some(i) if one => format!(
            "forward pass {ids} of iteration {i} lacks a {family} output file that other forward passes have"
        ),
        Some(i) => format!(
            "forward passes {ids} of iteration {i} lack a {family} output file that other forward passes have"
        ),
    }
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
            | Self::NonFiniteValues { .. }
            | Self::MixedWeights { .. }
            | Self::CensusWeightSum { .. }
            | Self::MissingScenarioFile { .. }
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
            StatisticsError::NonFiniteValues {
                tree: path(),
                iteration: None,
                columns: Vec::new(),
            },
            StatisticsError::MixedWeights { path: path() },
            StatisticsError::CensusWeightSum {
                path: path(),
                sum: 0.9,
            },
            StatisticsError::MissingScenarioFile {
                iteration: None,
                family: "hydros".into(),
                scenario_ids: vec![3],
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
    fn the_non_finite_message_names_every_column_with_its_scenarios_and_count() {
        let column = |family: &str, name: &str, scenario_ids: Vec<i32>, count| NonFiniteColumn {
            family: family.into(),
            column: name.into(),
            scenario_ids,
            count,
        };
        let message = |iteration, columns| {
            StatisticsError::NonFiniteValues {
                tree: PathBuf::from("out/simulation"),
                iteration,
                columns,
            }
            .to_string()
        };
        assert_eq!(
            message(
                None,
                vec![
                    column("buses", "load_mw", vec![2], 1),
                    column("hydros", "turbined_m3s", vec![1, 4, 7], 3),
                ]
            ),
            "non-finite raw values under out/simulation: buses/load_mw: 1 value in scenario 2; \
             hydros/turbined_m3s: 3 values in scenarios 1, 4, 7"
        );
        assert_eq!(
            message(None, vec![column("buses", "load_mw", vec![2], 3)]),
            "non-finite raw values under out/simulation: buses/load_mw: 3 values in scenario 2"
        );
        assert_eq!(
            message(
                Some(5),
                vec![
                    column("buses", "load_mw", vec![2], 1),
                    column("hydros", "turbined_m3s", vec![1, 4, 7], 3),
                ]
            ),
            "non-finite raw values under out/simulation, iteration 5: buses/load_mw: 1 value in forward pass 2; \
             hydros/turbined_m3s: 3 values in forward passes 1, 4, 7"
        );
    }

    #[test]
    fn the_missing_file_message_names_every_scenario() {
        let message = |iteration, scenario_ids: Vec<i32>| {
            StatisticsError::MissingScenarioFile {
                iteration,
                family: "costs".into(),
                scenario_ids,
            }
            .to_string()
        };
        assert_eq!(
            message(None, vec![3]),
            "scenario 3 lacks a costs output file that other scenarios have"
        );
        assert_eq!(
            message(None, vec![1, 3]),
            "scenarios 1, 3 lack a costs output file that other scenarios have"
        );
        assert_eq!(
            message(Some(2), vec![1]),
            "forward pass 1 of iteration 2 lacks a costs output file that other forward passes have"
        );
        assert_eq!(
            message(Some(2), vec![1, 3]),
            "forward passes 1, 3 of iteration 2 lack a costs output file that other forward passes have"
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
