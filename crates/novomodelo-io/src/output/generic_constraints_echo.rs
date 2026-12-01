//! Parquet writer for the resolved generic-constraint echo.
//!
//! [`write_generic_constraint_echo`] writes a [`GenericConstraintEcho`] as one file per grain:
//! [`GENERIC_CONSTRAINT_ROWS_FILE`], one row per LP row of a constraint at a stage and block;
//! [`GENERIC_CONSTRAINT_TERMS_FILE`], one row per term of an LP row; and
//! [`GENERIC_CONSTRAINT_DATA_READS_FILE`], one row per value an LP row reads as data. Each file
//! starts with the [`GenericConstraintEchoKey`] of its LP row. The on-disk shapes are owned by the
//! `generic_constraint_*_schema` functions in [`crate::output::schemas`].
//!
//! All writes are atomic: data is first written to a `.tmp` suffix, then renamed
//! to the final path.

use std::path::Path;
use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanBuilder, Float64Builder, Int32Builder, RecordBatch, StringBuilder,
};
use novomodelo_core::{PenaltyBasis, SlackConfig};

use crate::output::atomic::write_batch_atomic;
use crate::output::error::OutputError;
use crate::output::schemas::{
    generic_constraint_data_reads_schema, generic_constraint_rows_schema,
    generic_constraint_terms_schema,
};

/// The generic-constraint LP rows file's path relative to the output directory.
pub const GENERIC_CONSTRAINT_ROWS_FILE: &str = "generic_constraints/rows.parquet";

/// The generic-constraint terms file's path relative to the output directory.
pub const GENERIC_CONSTRAINT_TERMS_FILE: &str = "generic_constraints/terms.parquet";

/// The generic-constraint data reads file's path relative to the output directory.
pub const GENERIC_CONSTRAINT_DATA_READS_FILE: &str = "generic_constraints/data_reads.parquet";

/// The LP row of one generic constraint at one stage and block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenericConstraintEchoKey {
    /// Study stage id.
    pub stage_id: i32,
    /// Block id; `None` on a collapsed stage-level row.
    pub block_id: Option<i32>,
    /// Generic constraint id.
    pub constraint_id: i32,
}

/// One LP row of a generic constraint.
///
/// Following the sense-free interval model, the bound is the nullable pair
/// `bound_lower`/`bound_upper` (min before max) plus a derived shape label — there is no
/// authored sense.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericConstraintRowEcho {
    /// The LP row.
    pub key: GenericConstraintEchoKey,
    /// Generic constraint name.
    pub constraint_name: String,
    /// Lower interval endpoint; `None` when unbounded below or evaluated per solve.
    pub bound_lower: Option<f64>,
    /// Upper interval endpoint; `None` when unbounded above or evaluated per solve.
    pub bound_upper: Option<f64>,
    /// Shape label derived from which sides the row carries, fixed or evaluated per solve.
    pub derived_shape: String,
    /// The constraint's slack; `None` when it has none.
    pub slack: Option<SlackConfig>,
    /// Whether the lower bound is evaluated per solve; `false` on a row without one.
    pub lower_per_solve: bool,
    /// Whether the upper bound is evaluated per solve; `false` on a row without one.
    pub upper_per_solve: bool,
    /// Whether the constraint has an `active_when` condition.
    pub has_active_when: bool,
}

/// One term of the left-hand side of an LP row.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericConstraintTermEcho {
    /// The LP row the term belongs to.
    pub key: GenericConstraintEchoKey,
    /// Position in the merged left-hand side; see the output dictionary for the row contract.
    pub term_index: i32,
    /// `VariableRef` discriminant (e.g. `"thermal_generation"`).
    pub variable_kind: String,
    /// Rendered variable label.
    pub variable: String,
    /// Id of the entity whose variable it is, of the kind `variable_kind` names.
    pub variable_entity_id: i32,
    /// Block index the variable names; `None` when it names none.
    pub variable_block_id: Option<i32>,
    /// Bus id the variable names; `None` when it names none.
    pub variable_bus_id: Option<i32>,
    /// Resolved coefficient, before any per-column LP factor.
    pub coefficient: f64,
}

/// One value an LP row reads as data, fixed at setup.
#[derive(Debug, Clone, PartialEq)]
pub struct GenericConstraintDataReadEcho {
    /// The LP row that reads the value.
    pub key: GenericConstraintEchoKey,
    /// What is read: `"hydro_availability"`.
    pub data_kind: String,
    /// Id of the entity read: the plant of a `hydro_availability` read.
    pub data_entity_id: i32,
    /// Block index the read names; `None` when it names none.
    pub data_block_id: Option<i32>,
    /// The value at the row's stage and block, in MW for `hydro_availability`.
    pub value: f64,
}

/// The resolved generic-constraint echo, one row set per file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenericConstraintEcho {
    /// One entry per LP row.
    pub rows: Vec<GenericConstraintRowEcho>,
    /// One entry per term of an LP row.
    pub terms: Vec<GenericConstraintTermEcho>,
    /// One entry per value an LP row reads as data.
    pub data_reads: Vec<GenericConstraintDataReadEcho>,
}

/// Write `echo` under `output_dir` as [`GENERIC_CONSTRAINT_ROWS_FILE`],
/// [`GENERIC_CONSTRAINT_TERMS_FILE`] and [`GENERIC_CONSTRAINT_DATA_READS_FILE`].
///
/// Each row set is written in the order given; the caller emits them in canonical
/// `(constraint, stage, block)` order, terms by `term_index`. An empty set produces a valid
/// 0-row file. The parent directory is created if absent; each write is atomic.
///
/// # Errors
///
/// - [`OutputError::IoError`] — directory creation, file open, or rename fails.
/// - [`OutputError::SerializationError`] — Arrow/Parquet construction fails.
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::{
///     GenericConstraintEcho, GenericConstraintEchoKey, GenericConstraintTermEcho,
///     write_generic_constraint_echo,
/// };
/// use std::path::Path;
///
/// # fn main() -> Result<(), novomodelo_io::OutputError> {
/// let key = GenericConstraintEchoKey {
///     stage_id: 1,
///     block_id: Some(0),
///     constraint_id: 7,
/// };
/// let echo = GenericConstraintEcho {
///     terms: vec![GenericConstraintTermEcho {
///         key,
///         term_index: 0,
///         variable_kind: "thermal_generation".to_string(),
///         variable: "thermal_generation(id=3, block=all)".to_string(),
///         variable_entity_id: 3,
///         variable_block_id: None,
///         variable_bus_id: None,
///         coefficient: 1.5,
///     }],
///     ..GenericConstraintEcho::default()
/// };
/// write_generic_constraint_echo(Path::new("/tmp/out"), &echo)?;
/// # Ok(())
/// # }
/// ```
pub fn write_generic_constraint_echo(
    output_dir: &Path,
    echo: &GenericConstraintEcho,
) -> Result<(), OutputError> {
    write_batch_atomic(
        &output_dir.join(GENERIC_CONSTRAINT_ROWS_FILE),
        &rows_batch(&echo.rows)?,
    )?;
    write_batch_atomic(
        &output_dir.join(GENERIC_CONSTRAINT_TERMS_FILE),
        &terms_batch(&echo.terms)?,
    )?;
    write_batch_atomic(
        &output_dir.join(GENERIC_CONSTRAINT_DATA_READS_FILE),
        &data_reads_batch(&echo.data_reads)?,
    )
}

struct KeyColumns {
    stage: Int32Builder,
    block: Int32Builder,
    constraint: Int32Builder,
}

impl KeyColumns {
    fn with_capacity(n: usize) -> Self {
        Self {
            stage: Int32Builder::with_capacity(n),
            block: Int32Builder::with_capacity(n),
            constraint: Int32Builder::with_capacity(n),
        }
    }

    fn append(&mut self, key: &GenericConstraintEchoKey) {
        self.stage.append_value(key.stage_id);
        self.block.append_option(key.block_id);
        self.constraint.append_value(key.constraint_id);
    }

    fn finish(mut self) -> Vec<ArrayRef> {
        vec![
            Arc::new(self.stage.finish()),
            Arc::new(self.block.finish()),
            Arc::new(self.constraint.finish()),
        ]
    }
}

/// The `penalty_basis` spelling of `generic_constraints.json`.
fn penalty_basis_label(basis: PenaltyBasis) -> &'static str {
    match basis {
        PenaltyBasis::PerHour => "per_hour",
        PenaltyBasis::PerUnit => "per_unit",
    }
}

fn rows_batch(rows: &[GenericConstraintRowEcho]) -> Result<RecordBatch, OutputError> {
    let n = rows.len();
    let mut keys = KeyColumns::with_capacity(n);
    let mut constraint_name = StringBuilder::with_capacity(n, n * 16);
    let mut bound_lower = Float64Builder::with_capacity(n);
    let mut bound_upper = Float64Builder::with_capacity(n);
    let mut derived_shape = StringBuilder::with_capacity(n, n * 8);
    let mut slack_enabled = BooleanBuilder::with_capacity(n);
    let mut slack_penalty = Float64Builder::with_capacity(n);
    let mut slack_penalty_basis = StringBuilder::with_capacity(n, n * 8);
    let mut lower_per_solve = BooleanBuilder::with_capacity(n);
    let mut upper_per_solve = BooleanBuilder::with_capacity(n);
    let mut has_active_when = BooleanBuilder::with_capacity(n);

    for row in rows {
        keys.append(&row.key);
        constraint_name.append_value(&row.constraint_name);
        bound_lower.append_option(row.bound_lower);
        bound_upper.append_option(row.bound_upper);
        derived_shape.append_value(&row.derived_shape);
        slack_enabled.append_value(row.slack.is_some());
        slack_penalty.append_option(row.slack.map(|slack| slack.penalty));
        slack_penalty_basis.append_option(
            row.slack
                .map(|slack| penalty_basis_label(slack.penalty_basis)),
        );
        lower_per_solve.append_value(row.lower_per_solve);
        upper_per_solve.append_value(row.upper_per_solve);
        has_active_when.append_value(row.has_active_when);
    }

    let mut columns = keys.finish();
    columns.extend([
        Arc::new(constraint_name.finish()) as ArrayRef,
        Arc::new(bound_lower.finish()),
        Arc::new(bound_upper.finish()),
        Arc::new(derived_shape.finish()),
        Arc::new(slack_enabled.finish()),
        Arc::new(slack_penalty.finish()),
        Arc::new(slack_penalty_basis.finish()),
        Arc::new(lower_per_solve.finish()),
        Arc::new(upper_per_solve.finish()),
        Arc::new(has_active_when.finish()),
    ]);
    RecordBatch::try_new(Arc::new(generic_constraint_rows_schema()), columns)
        .map_err(|e| OutputError::serialization("generic_constraint_rows", e.to_string()))
}

fn terms_batch(terms: &[GenericConstraintTermEcho]) -> Result<RecordBatch, OutputError> {
    let n = terms.len();
    let mut keys = KeyColumns::with_capacity(n);
    let mut term_index = Int32Builder::with_capacity(n);
    let mut variable_kind = StringBuilder::with_capacity(n, n * 16);
    let mut variable = StringBuilder::with_capacity(n, n * 32);
    let mut variable_entity_id = Int32Builder::with_capacity(n);
    let mut variable_block_id = Int32Builder::with_capacity(n);
    let mut variable_bus_id = Int32Builder::with_capacity(n);
    let mut coefficient = Float64Builder::with_capacity(n);

    for term in terms {
        keys.append(&term.key);
        term_index.append_value(term.term_index);
        variable_kind.append_value(&term.variable_kind);
        variable.append_value(&term.variable);
        variable_entity_id.append_value(term.variable_entity_id);
        variable_block_id.append_option(term.variable_block_id);
        variable_bus_id.append_option(term.variable_bus_id);
        coefficient.append_value(term.coefficient);
    }

    let mut columns = keys.finish();
    columns.extend([
        Arc::new(term_index.finish()) as ArrayRef,
        Arc::new(variable_kind.finish()),
        Arc::new(variable.finish()),
        Arc::new(variable_entity_id.finish()),
        Arc::new(variable_block_id.finish()),
        Arc::new(variable_bus_id.finish()),
        Arc::new(coefficient.finish()),
    ]);
    RecordBatch::try_new(Arc::new(generic_constraint_terms_schema()), columns)
        .map_err(|e| OutputError::serialization("generic_constraint_terms", e.to_string()))
}

fn data_reads_batch(reads: &[GenericConstraintDataReadEcho]) -> Result<RecordBatch, OutputError> {
    let n = reads.len();
    let mut keys = KeyColumns::with_capacity(n);
    let mut data_kind = StringBuilder::with_capacity(n, n * 24);
    let mut data_entity_id = Int32Builder::with_capacity(n);
    let mut data_block_id = Int32Builder::with_capacity(n);
    let mut value = Float64Builder::with_capacity(n);

    for read in reads {
        keys.append(&read.key);
        data_kind.append_value(&read.data_kind);
        data_entity_id.append_value(read.data_entity_id);
        data_block_id.append_option(read.data_block_id);
        value.append_value(read.value);
    }

    let mut columns = keys.finish();
    columns.extend([
        Arc::new(data_kind.finish()) as ArrayRef,
        Arc::new(data_entity_id.finish()),
        Arc::new(data_block_id.finish()),
        Arc::new(value.finish()),
    ]);
    RecordBatch::try_new(Arc::new(generic_constraint_data_reads_schema()), columns)
        .map_err(|e| OutputError::serialization("generic_constraint_data_reads", e.to_string()))
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::float_cmp, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::test_support::output::read_first_batch;
    use arrow::array::{BooleanArray, Float64Array, Int32Array, StringArray};
    use arrow::datatypes::{DataType, Schema};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    const K0: GenericConstraintEchoKey = GenericConstraintEchoKey {
        stage_id: 1,
        block_id: Some(0),
        constraint_id: 7,
    };
    const K1: GenericConstraintEchoKey = GenericConstraintEchoKey {
        stage_id: 2,
        block_id: None,
        constraint_id: 8,
    };
    const K2: GenericConstraintEchoKey = GenericConstraintEchoKey {
        stage_id: 2,
        block_id: Some(1),
        constraint_id: 9,
    };

    /// Each boolean column of the rows file holds its own pattern, so a swapped column reads
    /// another column's pattern.
    fn sample_echo() -> GenericConstraintEcho {
        GenericConstraintEcho {
            rows: vec![
                GenericConstraintRowEcho {
                    key: K0,
                    constraint_name: "reservoir_link".to_string(),
                    bound_lower: Some(10.0),
                    bound_upper: Some(50.0),
                    derived_shape: "band".to_string(),
                    slack: Some(SlackConfig {
                        penalty: 1000.0,
                        penalty_basis: PenaltyBasis::PerHour,
                    }),
                    lower_per_solve: false,
                    upper_per_solve: false,
                    has_active_when: true,
                },
                GenericConstraintRowEcho {
                    key: K1,
                    constraint_name: "import_cap".to_string(),
                    bound_lower: None,
                    bound_upper: Some(200.0),
                    derived_shape: "band".to_string(),
                    slack: None,
                    lower_per_solve: true,
                    upper_per_solve: false,
                    has_active_when: true,
                },
                GenericConstraintRowEcho {
                    key: K2,
                    constraint_name: "const_floor".to_string(),
                    bound_lower: Some(5.0),
                    bound_upper: None,
                    derived_shape: "band".to_string(),
                    slack: Some(SlackConfig {
                        penalty: 250.0,
                        penalty_basis: PenaltyBasis::PerUnit,
                    }),
                    lower_per_solve: false,
                    upper_per_solve: true,
                    has_active_when: false,
                },
            ],
            terms: vec![
                GenericConstraintTermEcho {
                    key: K0,
                    term_index: 0,
                    variable_kind: "hydro_turbined".to_string(),
                    variable: "hydro_turbined(id=3, bus=4, block=0)".to_string(),
                    variable_entity_id: 3,
                    variable_block_id: Some(0),
                    variable_bus_id: Some(4),
                    coefficient: 1.5,
                },
                GenericConstraintTermEcho {
                    key: K1,
                    term_index: 1,
                    variable_kind: "hydro_storage".to_string(),
                    variable: "hydro_storage(id=5)".to_string(),
                    variable_entity_id: 5,
                    variable_block_id: None,
                    variable_bus_id: None,
                    coefficient: -1.0,
                },
            ],
            data_reads: vec![
                GenericConstraintDataReadEcho {
                    key: K0,
                    data_kind: "hydro_availability".to_string(),
                    data_entity_id: 14,
                    data_block_id: Some(0),
                    value: 300.0,
                },
                GenericConstraintDataReadEcho {
                    key: K1,
                    data_kind: "hydro_availability".to_string(),
                    data_entity_id: 15,
                    data_block_id: None,
                    value: 120.0,
                },
            ],
        }
    }

    fn column<'a, T: 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
        batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<T>()
            .unwrap()
    }

    fn ints(batch: &RecordBatch, name: &str) -> Vec<Option<i32>> {
        column::<Int32Array>(batch, name).iter().collect()
    }

    fn floats(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
        column::<Float64Array>(batch, name).iter().collect()
    }

    fn strings<'a>(batch: &'a RecordBatch, name: &str) -> Vec<Option<&'a str>> {
        column::<StringArray>(batch, name).iter().collect()
    }

    fn flags(batch: &RecordBatch, name: &str) -> Vec<Option<bool>> {
        column::<BooleanArray>(batch, name).iter().collect()
    }

    fn assert_keys(batch: &RecordBatch, keys: &[GenericConstraintEchoKey]) {
        let expected = |field: fn(&GenericConstraintEchoKey) -> Option<i32>| {
            keys.iter().map(field).collect::<Vec<_>>()
        };
        assert_eq!(ints(batch, "stage_id"), expected(|key| Some(key.stage_id)));
        assert_eq!(ints(batch, "block_id"), expected(|key| key.block_id));
        assert_eq!(
            ints(batch, "constraint_id"),
            expected(|key| Some(key.constraint_id))
        );
    }

    #[test]
    fn each_file_round_trips_its_row_set() {
        let tmp = tempdir().expect("tempdir");
        write_generic_constraint_echo(tmp.path(), &sample_echo()).expect("write must succeed");

        let rows = read_first_batch(&tmp.path().join(GENERIC_CONSTRAINT_ROWS_FILE));
        assert_keys(&rows, &[K0, K1, K2]);
        assert_eq!(
            strings(&rows, "constraint_name"),
            [
                Some("reservoir_link"),
                Some("import_cap"),
                Some("const_floor")
            ]
        );
        assert_eq!(floats(&rows, "bound_lower"), [Some(10.0), None, Some(5.0)]);
        assert_eq!(
            floats(&rows, "bound_upper"),
            [Some(50.0), Some(200.0), None]
        );
        assert_eq!(strings(&rows, "derived_shape"), [Some("band"); 3]);
        assert_eq!(
            flags(&rows, "slack_enabled"),
            [Some(true), Some(false), Some(true)]
        );
        assert_eq!(
            floats(&rows, "slack_penalty"),
            [Some(1000.0), None, Some(250.0)]
        );
        assert_eq!(
            strings(&rows, "slack_penalty_basis"),
            [Some("per_hour"), None, Some("per_unit")]
        );
        assert_eq!(
            flags(&rows, "lower_per_solve"),
            [Some(false), Some(true), Some(false)]
        );
        assert_eq!(
            flags(&rows, "upper_per_solve"),
            [Some(false), Some(false), Some(true)]
        );
        assert_eq!(
            flags(&rows, "has_active_when"),
            [Some(true), Some(true), Some(false)]
        );

        let terms = read_first_batch(&tmp.path().join(GENERIC_CONSTRAINT_TERMS_FILE));
        assert_keys(&terms, &[K0, K1]);
        assert_eq!(ints(&terms, "term_index"), [Some(0), Some(1)]);
        assert_eq!(
            strings(&terms, "variable_kind"),
            [Some("hydro_turbined"), Some("hydro_storage")]
        );
        assert_eq!(
            strings(&terms, "variable"),
            [
                Some("hydro_turbined(id=3, bus=4, block=0)"),
                Some("hydro_storage(id=5)")
            ]
        );
        assert_eq!(ints(&terms, "variable_entity_id"), [Some(3), Some(5)]);
        assert_eq!(ints(&terms, "variable_block_id"), [Some(0), None]);
        assert_eq!(ints(&terms, "variable_bus_id"), [Some(4), None]);
        assert_eq!(floats(&terms, "coefficient"), [Some(1.5), Some(-1.0)]);

        let reads = read_first_batch(&tmp.path().join(GENERIC_CONSTRAINT_DATA_READS_FILE));
        assert_keys(&reads, &[K0, K1]);
        assert_eq!(
            strings(&reads, "data_kind"),
            [Some("hydro_availability"); 2]
        );
        assert_eq!(ints(&reads, "data_entity_id"), [Some(14), Some(15)]);
        assert_eq!(ints(&reads, "data_block_id"), [Some(0), None]);
        assert_eq!(floats(&reads, "value"), [Some(300.0), Some(120.0)]);
    }

    fn shape(schema: &Schema) -> Vec<(&str, DataType, bool)> {
        schema
            .fields()
            .iter()
            .map(|field| {
                (
                    field.name().as_str(),
                    field.data_type().clone(),
                    field.is_nullable(),
                )
            })
            .collect()
    }

    #[test]
    fn each_schema_leads_with_the_row_key_and_nulls_only_optional_columns() {
        let key = [
            ("stage_id", DataType::Int32, false),
            ("block_id", DataType::Int32, true),
            ("constraint_id", DataType::Int32, false),
        ];
        let rows = [
            ("constraint_name", DataType::Utf8, false),
            ("bound_lower", DataType::Float64, true),
            ("bound_upper", DataType::Float64, true),
            ("derived_shape", DataType::Utf8, false),
            ("slack_enabled", DataType::Boolean, false),
            ("slack_penalty", DataType::Float64, true),
            ("slack_penalty_basis", DataType::Utf8, true),
            ("lower_per_solve", DataType::Boolean, false),
            ("upper_per_solve", DataType::Boolean, false),
            ("has_active_when", DataType::Boolean, false),
        ];
        let terms = [
            ("term_index", DataType::Int32, false),
            ("variable_kind", DataType::Utf8, false),
            ("variable", DataType::Utf8, false),
            ("variable_entity_id", DataType::Int32, false),
            ("variable_block_id", DataType::Int32, true),
            ("variable_bus_id", DataType::Int32, true),
            ("coefficient", DataType::Float64, false),
        ];
        let reads = [
            ("data_kind", DataType::Utf8, false),
            ("data_entity_id", DataType::Int32, false),
            ("data_block_id", DataType::Int32, true),
            ("value", DataType::Float64, false),
        ];
        for (schema, tail) in [
            (generic_constraint_rows_schema(), &rows[..]),
            (generic_constraint_terms_schema(), &terms[..]),
            (generic_constraint_data_reads_schema(), &reads[..]),
        ] {
            let expected: Vec<_> = key.iter().chain(tail).cloned().collect();
            assert_eq!(shape(&schema), expected);
        }
    }

    #[test]
    fn an_empty_echo_writes_three_zero_row_files() {
        let tmp = tempdir().expect("tempdir");
        write_generic_constraint_echo(tmp.path(), &GenericConstraintEcho::default())
            .expect("write must succeed for an empty echo");

        for (file, schema) in [
            (
                GENERIC_CONSTRAINT_ROWS_FILE,
                generic_constraint_rows_schema(),
            ),
            (
                GENERIC_CONSTRAINT_TERMS_FILE,
                generic_constraint_terms_schema(),
            ),
            (
                GENERIC_CONSTRAINT_DATA_READS_FILE,
                generic_constraint_data_reads_schema(),
            ),
        ] {
            let file = std::fs::File::open(tmp.path().join(file)).expect("open parquet");
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader");
            assert_eq!(
                shape(builder.schema()),
                shape(&schema),
                "an empty file carries its schema"
            );
            let rows: usize = builder
                .build()
                .unwrap()
                .flatten()
                .map(|batch| batch.num_rows())
                .sum();
            assert_eq!(rows, 0);
        }
    }
}
