//! Reasons an input Parquet file's columns fail the schema check.

use std::fmt;

/// What a retired column's refusal tells the author to do instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetiredColumnInstruction {
    /// The inflow history is windowed; a point-dated `date` column is not read.
    InflowHistoryWindowed,
    /// The residual standard-deviation ratio is derived from the AR coefficients at load.
    DerivedResidualStdRatio,
    /// The reference volume moved to the hydro production models file.
    ReferenceVolumeMoved,
}

impl fmt::Display for RetiredColumnInstruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InflowHistoryWindowed => {
                "scenarios/inflow_history.parquet must carry windowed \"start_date\"/\"end_date\" \
                 columns; a point-dated \"date\" column is not read"
            }
            Self::DerivedResidualStdRatio => {
                "it is derived from the AR coefficients at load; remove the column"
            }
            Self::ReferenceVolumeMoved => {
                "declare reference_volume in system/hydro_production_models.json instead"
            }
        })
    }
}

/// A column-set or column-type failure of an input Parquet file; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnReason {
    /// A column an earlier layout carried and the file still has.
    RetiredColumn {
        /// The column name.
        name: String,
        /// What to do instead.
        instruction: RetiredColumnInstruction,
    },
    /// A column the parser does not know, with a known column close to its name.
    UnknownColumnSuggestion {
        /// The column name.
        name: String,
        /// The known column nearest to `name`.
        closest: &'static str,
    },
    /// A column the parser does not know and no known column resembles.
    UnknownColumn {
        /// The column name.
        name: String,
        /// Every column the file may carry.
        known: &'static [&'static str],
    },
    /// A required column the file does not carry.
    MissingColumn {
        /// The column name.
        name: String,
    },
    /// A column of a type other than the one the parser reads.
    WrongColumnType {
        /// The column name.
        name: String,
        /// The arrow type the file declares, as the reader prints it.
        actual: String,
        /// The arrow type the parser requires.
        expected: &'static str,
    },
}

impl fmt::Display for ColumnReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RetiredColumn { name, instruction } => {
                write!(f, "column \"{name}\" is no longer read; {instruction}")
            }
            Self::UnknownColumnSuggestion { name, closest } => {
                write!(f, "unknown column \"{name}\"; did you mean \"{closest}\"?")
            }
            Self::UnknownColumn { name, known } => write!(
                f,
                "unknown column \"{name}\"; the columns this file may carry are {}",
                known.join(", ")
            ),
            Self::MissingColumn { name } => write!(f, "missing required column \"{name}\""),
            Self::WrongColumnType {
                name,
                actual,
                expected,
            } => write!(
                f,
                "column \"{name}\" has type {actual} but {expected} is required"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ColumnReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "RetiredColumn",
                Self::RetiredColumn {
                    name: "residual_std_ratio".to_owned(),
                    instruction: RetiredColumnInstruction::DerivedResidualStdRatio,
                },
            ),
            (
                "UnknownColumnSuggestion",
                Self::UnknownColumnSuggestion {
                    name: "max_turbined_m3".to_owned(),
                    closest: "max_turbined_m3s",
                },
            ),
            (
                "UnknownColumn",
                Self::UnknownColumn {
                    name: "spill".to_owned(),
                    known: &["hydro_id", "stage_id", "mean_m3s"],
                },
            ),
            (
                "MissingColumn",
                Self::MissingColumn {
                    name: "hydro_id".to_owned(),
                },
            ),
            (
                "WrongColumnType",
                Self::WrongColumnType {
                    name: "hydro_id".to_owned(),
                    actual: "Utf8".to_owned(),
                    expected: "Int32",
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ColumnReason::{
        MissingColumn, RetiredColumn, UnknownColumn, UnknownColumnSuggestion, WrongColumnType,
    };
    use super::{ColumnReason, RetiredColumnInstruction};

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(ColumnReason, &str); 5] = [
            (
                RetiredColumn {
                    name: "residual_std_ratio".to_owned(),
                    instruction: RetiredColumnInstruction::DerivedResidualStdRatio,
                },
                "column \"residual_std_ratio\" is no longer read; it is derived from the AR \
                 coefficients at load; remove the column",
            ),
            (
                UnknownColumnSuggestion {
                    name: "max_turbined_m3".to_owned(),
                    closest: "max_turbined_m3s",
                },
                "unknown column \"max_turbined_m3\"; did you mean \"max_turbined_m3s\"?",
            ),
            (
                UnknownColumn {
                    name: "spill".to_owned(),
                    known: &["hydro_id", "stage_id", "mean_m3s"],
                },
                "unknown column \"spill\"; the columns this file may carry are hydro_id, \
                 stage_id, mean_m3s",
            ),
            (
                MissingColumn {
                    name: "hydro_id".to_owned(),
                },
                "missing required column \"hydro_id\"",
            ),
            (
                WrongColumnType {
                    name: "hydro_id".to_owned(),
                    actual: "Utf8".to_owned(),
                    expected: "Int32",
                },
                "column \"hydro_id\" has type Utf8 but Int32 is required",
            ),
        ];
        assert_eq!(table.len(), ColumnReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        let instructions = [
            (
                RetiredColumnInstruction::InflowHistoryWindowed,
                "scenarios/inflow_history.parquet must carry windowed \"start_date\"/\"end_date\" \
                 columns; a point-dated \"date\" column is not read",
            ),
            (
                RetiredColumnInstruction::DerivedResidualStdRatio,
                "it is derived from the AR coefficients at load; remove the column",
            ),
            (
                RetiredColumnInstruction::ReferenceVolumeMoved,
                "declare reference_volume in system/hydro_production_models.json instead",
            ),
        ];
        for (instruction, expected) in instructions {
            assert_eq!(instruction.to_string(), expected);
        }
    }
}
