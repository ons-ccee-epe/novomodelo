//! The statistics table files: their paths, and one row group per statistic.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Float64Builder, Int32Array, StringArray};
use arrow::compute::take;
use arrow::datatypes::{FieldRef, SchemaRef};
use parquet::arrow::arrow_writer::{ArrowColumnWriter, compute_leaves};
use parquet::errors::ParquetError;

use super::StatisticsError;
use super::StatisticsTree;
use super::TableKind;
use super::engine::TableResult;
use super::estimators::STATISTICS;
use super::families::FamilyStatistics;
use super::spill::SLOT_BYTES;
use crate::output::OutputError;
use crate::output::atomic::write_parquet_row_groups_atomic;
use crate::output::parquet_config::STATISTICS_WRITER_PROPERTIES;
use crate::output::results_writer::remove_success_marker;

/// The directory that holds every table of a statistics tree.
pub(crate) fn statistics_root(output_dir: &Path, tree: StatisticsTree) -> PathBuf {
    match tree {
        StatisticsTree::Simulation => output_dir.join("simulation").join("statistics"),
        StatisticsTree::ForwardPasses => output_dir
            .join("training")
            .join("forward_passes")
            .join("statistics"),
    }
}

/// Removes a statistics tree, its `_SUCCESS` first so that a crash between the two
/// steps never leaves a marker over a half-removed tree.
pub(crate) fn remove_statistics_tree(
    output_dir: &Path,
    tree: StatisticsTree,
) -> Result<(), OutputError> {
    let root = statistics_root(output_dir, tree);
    remove_success_marker(&root)?;
    match fs::remove_dir_all(&root) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(OutputError::io(&root, e)),
    }
}

/// The file of one statistics table under `output_dir`; `iteration` names the
/// partition of a forward table and is ignored for a simulation one.
pub(crate) fn statistics_table_file(
    output_dir: &Path,
    tree: StatisticsTree,
    kind: TableKind,
    subpath: &str,
    iteration: Option<u64>,
) -> PathBuf {
    debug_assert_eq!(iteration.is_some(), tree == StatisticsTree::ForwardPasses);
    let table = match kind {
        TableKind::Entity => subpath.to_owned(),
        TableKind::ByBus => format!("by_bus/{subpath}"),
        TableKind::System => format!("system/{subpath}"),
        TableKind::Summary => match tree {
            StatisticsTree::Simulation => "scenario_summary".to_owned(),
            StatisticsTree::ForwardPasses => "summary".to_owned(),
        },
    };
    let root = statistics_root(output_dir, tree);
    match tree {
        StatisticsTree::Simulation => root.join(format!("{table}.parquet")),
        StatisticsTree::ForwardPasses => root
            .join(table)
            .join(format!("iteration={:04}", iteration.unwrap_or_default()))
            .join("data.parquet"),
    }
}

fn mismatch(family: &FamilyStatistics, message: impl Into<String>) -> OutputError {
    OutputError::serialization(family.subpath, message)
}

const READ_CHUNK_ROWS: usize = 16 * 1024;

#[allow(clippy::needless_pass_by_value)]
fn parquet_error(e: ParquetError) -> OutputError {
    OutputError::serialization("parquet_writer", e.to_string())
}

fn write_array(
    family: &FamilyStatistics,
    field: &FieldRef,
    array: &ArrayRef,
    writer: &mut ArrowColumnWriter,
) -> Result<(), OutputError> {
    if array.data_type() != field.data_type() {
        return Err(mismatch(
            family,
            format!(
                "column {} is {}, the schema {}",
                field.name(),
                array.data_type(),
                field.data_type()
            ),
        ));
    }
    for leaf in compute_leaves(field, array).map_err(parquet_error)? {
        writer.write(&leaf).map_err(parquet_error)?;
    }
    Ok(())
}

enum Column {
    Statistic,
    Quantile,
    Fixed(ArrayRef),
    Measure(usize),
}

/// Writes `result` to `path` under `schema`, one row group per statistic in
/// [`STATISTICS`] order (none when `result` has no rows), each sorted by the
/// declared keys with stage rows first, then removes the result spill and returns
/// the rows written. A measure column of one statistic is read from the spill
/// [`READ_CHUNK_ROWS`] rows at a time and written in one call, since the column
/// writer splits pages by where each call starts and whether it holds a null.
///
/// # Errors
///
/// [`StatisticsError::Write`] when `schema` does not match `result`, `iteration`
/// exceeds `i32::MAX`, or the file cannot be written, and [`StatisticsError::Io`]
/// when the spill cannot be read or removed.
pub(crate) fn write_table(
    path: &Path,
    schema: SchemaRef,
    mut result: TableResult,
    iteration: Option<u64>,
) -> Result<usize, StatisticsError> {
    let rows = result.keys.num_rows();
    let family = result.family;
    let order = &result.order;
    let sample_count: ArrayRef = Arc::new(Int32Array::from_iter_values(
        order
            .values()
            .iter()
            .map(|&r| result.sample_count[r as usize]),
    ));
    let iteration = iteration
        .map(|it| {
            i32::try_from(it).map_err(|_| {
                mismatch(
                    family,
                    format!("iteration {it} exceeds the Int32 column maximum"),
                )
            })
        })
        .transpose()?;
    let expected =
        3 + usize::from(iteration.is_some()) + result.keys.num_columns() + result.measures.len();
    if schema.fields().len() != expected {
        return Err(mismatch(
            family,
            format!(
                "schema has {} columns, the table {expected}",
                schema.fields().len()
            ),
        )
        .into());
    }
    let columns = schema
        .fields()
        .iter()
        .map(|field| {
            let name = field.name().as_str();
            Ok(match (name, iteration) {
                ("statistic", _) => Column::Statistic,
                ("quantile", _) => Column::Quantile,
                ("sample_count", _) => Column::Fixed(Arc::clone(&sample_count)),
                ("iteration", Some(it)) => {
                    Column::Fixed(Arc::new(Int32Array::from_value(it, rows)))
                }
                _ => {
                    if let Some(keys) = result.keys.column_by_name(name) {
                        Column::Fixed(
                            take(keys.as_ref(), order, None)
                                .map_err(|e| mismatch(family, e.to_string()))?,
                        )
                    } else if let Some(m) = result.measures.iter().position(|&m| m == name) {
                        Column::Measure(m)
                    } else {
                        return Err(mismatch(family, format!("no column for {name}")));
                    }
                }
            })
        })
        .collect::<Result<Vec<_>, OutputError>>()?;

    let fields = schema.fields().clone();
    let spill = &mut result.spill;
    let mut failed_read = None;
    let written = write_parquet_row_groups_atomic(
        path,
        schema,
        &STATISTICS_WRITER_PROPERTIES,
        |file, factory| {
            if rows == 0 {
                return Ok(());
            }
            let mut buffer = Vec::with_capacity(READ_CHUNK_ROWS.min(rows) * SLOT_BYTES);
            let mut builder = Float64Builder::with_capacity(rows);
            for (g, statistic) in STATISTICS.iter().enumerate() {
                let writers = factory.create_column_writers(g).map_err(parquet_error)?;
                if writers.len() != columns.len() {
                    return Err(mismatch(
                        family,
                        format!(
                            "schema has {} leaf columns for {} fields",
                            writers.len(),
                            columns.len()
                        ),
                    ));
                }
                let mut row_group = file.next_row_group().map_err(parquet_error)?;
                for ((field, column), mut writer) in fields.iter().zip(&columns).zip(writers) {
                    match column {
                        Column::Statistic => {
                            let array: ArrayRef = Arc::new(StringArray::from_iter_values(
                                std::iter::repeat_n(statistic.label, rows),
                            ));
                            write_array(family, field, &array, &mut writer)?;
                        }
                        Column::Quantile => {
                            let array: ArrayRef =
                                Arc::new(Float64Array::from(vec![statistic.level; rows]));
                            write_array(family, field, &array, &mut writer)?;
                        }
                        Column::Fixed(array) => write_array(family, field, array, &mut writer)?,
                        Column::Measure(m) => {
                            for start in (0..rows).step_by(READ_CHUNK_ROWS) {
                                let ranks = start..rows.min(start + READ_CHUNK_ROWS);
                                if let Err(error) =
                                    spill.read_statistic(*m, g, ranks, &mut buffer, &mut builder)
                                {
                                    failed_read = Some(error);
                                    return Err(mismatch(family, "the result spill is unreadable"));
                                }
                            }
                            let array: ArrayRef = Arc::new(builder.finish());
                            write_array(family, field, &array, &mut writer)?;
                        }
                    }
                    writer
                        .close()
                        .and_then(|chunk| chunk.append_to_row_group(&mut row_group))
                        .map_err(parquet_error)?;
                }
                row_group.close().map_err(parquet_error)?;
            }
            Ok(())
        },
    );
    if let Some(error) = failed_read {
        return Err(error);
    }
    written?;
    result.spill.remove()?;
    Ok(rows * STATISTICS.len())
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]
mod tests {
    use std::fs::{self, File};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{
        Array, ArrayRef, AsArray, Float64Array, Int32Array, RecordBatch, StringArray, UInt32Array,
    };
    use arrow::compute::take;
    use arrow::datatypes::{Float64Type, Int32Type, SchemaRef};
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::TempDir;

    use super::{statistics_root, statistics_table_file, write_table};
    use crate::output::parquet_config::{STATISTICS_WRITER_PROPERTIES, WRITER_PROPERTIES};
    use crate::output::schemas::with_statistic_identity;
    use crate::output::statistics::TableKind;
    use crate::output::statistics::engine::{TableResult, sorted_rows};
    use crate::output::statistics::estimators::STATISTICS;
    use crate::output::statistics::spill::ResultSpill;
    use crate::output::statistics::{FamilyStatistics, STATISTICS_FAMILIES, StatisticsTree};

    type Key = (i32, Option<i32>, i32);
    type Slots = Vec<[Option<f64>; 24]>;

    fn hydros() -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == "hydros")
            .expect("hydros is registered")
    }

    /// The hydros simulation schema cut to its keys and its first two measures.
    fn schema_with_two_measures() -> (SchemaRef, Vec<&'static str>) {
        schema_with_two_measures_of(StatisticsTree::Simulation)
    }

    fn schema_with_two_measures_of(tree: StatisticsTree) -> (SchemaRef, Vec<&'static str>) {
        let family = hydros();
        let full = with_statistic_identity(family, tree);
        let measures: Vec<&'static str> = family.rules[..2].iter().map(|r| r.column).collect();
        let is_measure = |name: &str| family.rules.iter().any(|r| r.column == name);
        let indices: Vec<usize> = full
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, f)| !is_measure(f.name()) || measures.contains(&f.name().as_str()))
            .map(|(i, _)| i)
            .collect();
        (
            Arc::new(full.project(&indices).expect("projection")),
            measures,
        )
    }

    /// Measure m of row r is 100 m + r + statistic / 100, at `values[m * rows + r]`.
    fn values(measures: usize, rows: usize) -> Slots {
        (0..measures * rows)
            .map(|i| std::array::from_fn(|g| Some(i as f64 + g as f64 / 100.0)))
            .collect()
    }

    /// Key columns in the order `hydro_id`, `stage_id`, `block_id`, the results of
    /// `values` in a spill at `spill`.
    fn table(
        spill: PathBuf,
        keys: &[Key],
        measures: Vec<&'static str>,
        values: &[[Option<f64>; 24]],
    ) -> TableResult {
        let batch = RecordBatch::try_from_iter([
            (
                "hydro_id",
                Arc::new(Int32Array::from_iter_values(keys.iter().map(|k| k.2))) as _,
            ),
            (
                "stage_id",
                Arc::new(Int32Array::from_iter_values(keys.iter().map(|k| k.0))) as _,
            ),
            (
                "block_id",
                Arc::new(keys.iter().map(|k| k.1).collect::<Int32Array>()) as _,
            ),
        ])
        .expect("keys");
        let rows = keys.len();
        let (order, ranks) = sorted_rows(hydros(), TableKind::Entity, &batch).expect("sorts");
        let mut spill = ResultSpill::create(spill, measures.len(), rows).expect("a spill");
        let mut buffer = Vec::new();
        for m in 0..measures.len() {
            spill
                .write_measure(m, &ranks, &values[m * rows..(m + 1) * rows], &mut buffer)
                .expect("writes");
        }
        TableResult {
            family: hydros(),
            kind: TableKind::Entity,
            keys: batch,
            measures,
            order,
            spill,
            sample_count: (0..rows as i32).collect(),
        }
    }

    fn table_of(dir: &TempDir, keys: &[Key], measures: Vec<&'static str>) -> TableResult {
        let values = values(measures.len(), keys.len());
        table(dir.path().join("t.parquet.spill"), keys, measures, &values)
    }

    fn row_groups(path: &Path) -> Vec<RecordBatch> {
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path).expect("open"))
            .expect("parquet");
        let groups = builder.metadata().num_row_groups();
        (0..groups)
            .map(|g| {
                let reader =
                    ParquetRecordBatchReaderBuilder::try_new(File::open(path).expect("open"))
                        .expect("parquet")
                        .with_row_groups(vec![g])
                        .with_batch_size(usize::MAX)
                        .build()
                        .expect("reader");
                let batches: Vec<_> = reader.map(|b| b.expect("batch")).collect();
                arrow::compute::concat_batches(&batches[0].schema(), &batches).expect("concat")
            })
            .collect()
    }

    fn write(dir: &TempDir, result: TableResult, schema: SchemaRef) -> PathBuf {
        let path = dir.path().join("t.parquet");
        write_table(&path, schema, result, None).expect("write");
        path
    }

    /// The file of one `ArrowWriter` batch per statistic, flushed after each, rows in `order`.
    fn reference_file(
        path: &Path,
        schema: &SchemaRef,
        result: &TableResult,
        values: &[[Option<f64>; 24]],
        iteration: i32,
    ) {
        let order = result.order.values();
        let rows = order.len();
        let indices = UInt32Array::from(order.to_vec());
        let mut writer = ArrowWriter::try_new(
            File::create(path).expect("create"),
            Arc::clone(schema),
            Some(STATISTICS_WRITER_PROPERTIES.clone()),
        )
        .expect("writer");
        for (g, statistic) in STATISTICS.iter().enumerate() {
            let columns: Vec<ArrayRef> = schema
                .fields()
                .iter()
                .map(|field| -> ArrayRef {
                    match field.name().as_str() {
                        "statistic" => Arc::new(StringArray::from_iter_values(
                            std::iter::repeat_n(statistic.label, rows),
                        )),
                        "quantile" => Arc::new(Float64Array::from(vec![statistic.level; rows])),
                        "sample_count" => Arc::new(Int32Array::from_iter_values(
                            order.iter().map(|&r| result.sample_count[r as usize]),
                        )),
                        "iteration" => Arc::new(Int32Array::from_value(iteration, rows)),
                        name => {
                            if let Some(keys) = result.keys.column_by_name(name) {
                                take(keys.as_ref(), &indices, None).expect("take")
                            } else {
                                let m = result
                                    .measures
                                    .iter()
                                    .position(|&m| m == name)
                                    .expect("a measure");
                                Arc::new(
                                    order
                                        .iter()
                                        .map(|&r| values[m * rows + r as usize][g])
                                        .collect::<Float64Array>(),
                                )
                            }
                        }
                    }
                })
                .collect();
            let batch = RecordBatch::try_new(Arc::clone(schema), columns).expect("batch");
            writer.write(&batch).expect("write");
            writer.flush().expect("flush");
        }
        writer.close().expect("close");
    }

    /// Writes the table of `keys` and `values` and asserts the bytes of
    /// [`reference_file`].
    fn assert_reference_bytes(
        dir: &TempDir,
        name: &str,
        keys: &[Key],
        values: &[[Option<f64>; 24]],
    ) {
        let (schema, measures) = schema_with_two_measures_of(StatisticsTree::ForwardPasses);
        let path = dir.path().join(format!("{name}.parquet"));
        let spill = dir.path().join(format!("{name}.parquet.spill"));
        let result = table(spill.clone(), keys, measures.clone(), values);
        let reference = dir.path().join(format!("{name}.reference.parquet"));
        reference_file(&reference, &schema, &result, values, 3);
        write_table(&path, Arc::clone(&schema), result, Some(3)).expect("write");
        assert!(!spill.exists(), "{name}");
        assert_eq!(
            fs::read(&path).expect("read"),
            fs::read(&reference).expect("read"),
            "{name}"
        );
    }

    #[test]
    fn a_statistics_table_has_the_bytes_of_one_record_batch_per_statistic() {
        let dir = TempDir::new().expect("dir");
        let keys = [(1, Some(2), 4), (1, None, 4), (1, Some(1), 4)];
        let mut blocks = values(2, keys.len());
        blocks[1][5] = None;
        assert_reference_bytes(&dir, "blocks", &keys, &blocks);
        assert_reference_bytes(&dir, "empty", &[], &[]);
    }

    #[test]
    fn a_table_longer_than_a_read_chunk_has_the_bytes_of_one_record_batch_per_statistic() {
        let dir = TempDir::new().expect("dir");
        let keys: Vec<Key> = (0..40_000).map(|r| (r % 7, Some(r / 7), 1)).collect();
        let mut long = values(2, keys.len());
        for row in [16_383, 16_384, 32_768, 39_999] {
            long[row][0] = None;
            long[keys.len() + row][7] = None;
        }
        assert_reference_bytes(&dir, "long", &keys, &long);
    }

    #[test]
    fn a_statistics_table_has_one_row_group_per_statistic() {
        let dir = TempDir::new().expect("dir");
        let (schema, measures) = schema_with_two_measures();
        let result = table_of(
            &dir,
            &[(1, None, 1), (1, Some(1), 1), (1, Some(2), 1)],
            measures,
        );
        let path = write(&dir, result, schema);
        let groups = row_groups(&path);
        assert_eq!(groups.len(), 24);
        for (group, statistic) in groups.iter().zip(STATISTICS) {
            assert_eq!(group.num_rows(), 3);
            let labels = group
                .column_by_name("statistic")
                .expect("statistic")
                .as_string::<i32>();
            assert!(labels.iter().all(|l| l == Some(statistic.label)));
            let levels = group
                .column_by_name("quantile")
                .expect("quantile")
                .as_primitive::<Float64Type>();
            for row in 0..3 {
                let level = levels.is_valid(row).then(|| levels.value(row));
                assert_eq!(level, statistic.level, "{}", statistic.label);
            }
        }
    }

    #[test]
    fn rows_are_sorted_by_key_with_the_stage_row_first() {
        let dir = TempDir::new().expect("dir");
        let (schema, measures) = schema_with_two_measures();
        let keys = [
            (2, Some(1), 5),
            (1, Some(2), 3),
            (1, None, 5),
            (1, Some(1), 3),
            (1, None, 3),
        ];
        let result = table_of(&dir, &keys, measures.clone());
        let path = write(&dir, result, schema);
        let expected: Vec<Key> = vec![
            (1, None, 3),
            (1, None, 5),
            (1, Some(1), 3),
            (1, Some(2), 3),
            (2, Some(1), 5),
        ];
        let source: Vec<usize> = expected
            .iter()
            .map(|k| keys.iter().position(|x| x == k).expect("key"))
            .collect();
        for (g, group) in row_groups(&path).iter().enumerate() {
            let int = |name| {
                group
                    .column_by_name(name)
                    .expect(name)
                    .as_primitive::<Int32Type>()
                    .clone()
            };
            let (stage, block, hydro) = (int("stage_id"), int("block_id"), int("hydro_id"));
            let found: Vec<Key> = (0..5)
                .map(|r| {
                    (
                        stage.value(r),
                        block.is_valid(r).then(|| block.value(r)),
                        hydro.value(r),
                    )
                })
                .collect();
            assert_eq!(found, expected);
            let counts = int("sample_count");
            let second = group
                .column_by_name(measures[1])
                .expect("measure")
                .as_primitive::<Float64Type>();
            for (r, &s) in source.iter().enumerate() {
                assert_eq!(counts.value(r), s as i32);
                assert_eq!(second.value(r), (5 + s) as f64 + g as f64 / 100.0);
            }
        }
    }

    #[test]
    fn statistics_root_is_the_parent_tree_of_every_table_file() {
        let out = Path::new("/out");
        assert_eq!(
            statistics_root(out, StatisticsTree::Simulation),
            Path::new("/out/simulation/statistics")
        );
        assert_eq!(
            statistics_root(out, StatisticsTree::ForwardPasses),
            Path::new("/out/training/forward_passes/statistics")
        );
        for (tree, iteration) in [
            (StatisticsTree::Simulation, None),
            (StatisticsTree::ForwardPasses, Some(3)),
        ] {
            for kind in [
                TableKind::Entity,
                TableKind::ByBus,
                TableKind::System,
                TableKind::Summary,
            ] {
                for subpath in ["hydros", "violations/generic"] {
                    let file = statistics_table_file(out, tree, kind, subpath, iteration);
                    assert!(
                        file.starts_with(statistics_root(out, tree)),
                        "{} must lie under the {tree:?} root",
                        file.display()
                    );
                }
            }
        }
    }

    #[test]
    fn the_table_paths_follow_the_output_layout() {
        let out = Path::new("/out");
        let sim = StatisticsTree::Simulation;
        let fwd = StatisticsTree::ForwardPasses;
        let cases = [
            (
                sim,
                TableKind::Entity,
                "hydros",
                None,
                "simulation/statistics/hydros.parquet",
            ),
            (
                sim,
                TableKind::ByBus,
                "thermals",
                None,
                "simulation/statistics/by_bus/thermals.parquet",
            ),
            (
                sim,
                TableKind::Entity,
                "violations/generic",
                None,
                "simulation/statistics/violations/generic.parquet",
            ),
            (
                sim,
                TableKind::Summary,
                "scenario_summary",
                None,
                "simulation/statistics/scenario_summary.parquet",
            ),
            (
                fwd,
                TableKind::System,
                "hydros",
                Some(3),
                "training/forward_passes/statistics/system/hydros/iteration=0003/data.parquet",
            ),
            (
                fwd,
                TableKind::Summary,
                "scenario_summary",
                Some(3),
                "training/forward_passes/statistics/summary/iteration=0003/data.parquet",
            ),
        ];
        for (tree, kind, subpath, iteration, expected) in cases {
            assert_eq!(
                statistics_table_file(out, tree, kind, subpath, iteration),
                out.join(expected)
            );
        }
    }

    #[test]
    #[cfg_attr(
        not(feature = "slow-tests"),
        ignore = "writes 24 row groups past the row group size"
    )]
    fn a_statistic_past_the_row_group_size_stays_one_row_group() {
        let dir = TempDir::new().expect("dir");
        let (schema, measures) = schema_with_two_measures();
        let rows = WRITER_PROPERTIES
            .max_row_group_row_count()
            .expect("a limit")
            + 1;
        let keys: Vec<Key> = (0..rows as i32)
            .map(|r| (r / 1000, Some(r % 1000), 1))
            .collect();
        let path = write(&dir, table_of(&dir, &keys, measures), schema);
        let metadata = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).expect("open"))
            .expect("parquet")
            .metadata()
            .clone();
        assert_eq!(metadata.num_row_groups(), 24);
        assert!(
            metadata
                .row_groups()
                .iter()
                .all(|g| g.num_rows() as usize == rows)
        );
    }
}
