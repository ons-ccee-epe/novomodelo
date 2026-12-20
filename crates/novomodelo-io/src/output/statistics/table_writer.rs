//! The statistics table files: their paths, and one row group per statistic.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, Int32Array, StringArray, UInt32Array};
use arrow::compute::{SortColumn, SortOptions, lexsort_to_indices, take};
use arrow::datatypes::SchemaRef;
use arrow::record_batch::RecordBatch;

use super::StatisticsError;
use super::StatisticsTree;
use super::TableKind;
use super::engine::TableResult;
use super::estimators::STATISTICS;
use crate::output::OutputError;
use crate::output::atomic::write_parquet_batches_atomic;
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

fn mismatch(result: &TableResult, message: impl Into<String>) -> OutputError {
    OutputError::serialization(result.family.subpath, message)
}

#[allow(clippy::cast_possible_truncation)]
fn sorted_rows(result: &TableResult) -> Result<UInt32Array, OutputError> {
    let rows = result.keys.num_rows();
    let columns = result
        .kind
        .key_columns(result.family)
        .iter()
        .map(|&name| {
            let values = result
                .keys
                .column_by_name(name)
                .ok_or_else(|| mismatch(result, format!("no key column {name}")))?;
            Ok(SortColumn {
                values: Arc::clone(values),
                options: Some(SortOptions {
                    descending: false,
                    nulls_first: true,
                }),
            })
        })
        .collect::<Result<Vec<_>, OutputError>>()?;
    if columns.is_empty() {
        return Ok(UInt32Array::from_iter_values(0..rows as u32));
    }
    lexsort_to_indices(&columns, None).map_err(|e| mismatch(result, e.to_string()))
}

enum Column {
    Statistic,
    Quantile,
    Fixed(ArrayRef),
    Measure(usize),
}

/// Writes `result` to `path` under `schema`, one row group per statistic in
/// [`STATISTICS`] order, each sorted by the declared keys with stage rows first,
/// and returns the rows written.
///
/// # Errors
///
/// [`StatisticsError::Write`] when `schema` does not match `result`, `iteration`
/// exceeds `i32::MAX`, or the file cannot be written.
pub(crate) fn write_table(
    path: &Path,
    schema: SchemaRef,
    result: &TableResult,
    iteration: Option<u64>,
) -> Result<usize, StatisticsError> {
    let rows = result.keys.num_rows();
    let order = sorted_rows(result)?;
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
                    result,
                    format!("iteration {it} exceeds the Int32 column maximum"),
                )
            })
        })
        .transpose()?;
    let expected =
        3 + usize::from(iteration.is_some()) + result.keys.num_columns() + result.measures.len();
    if schema.fields().len() != expected {
        return Err(mismatch(
            result,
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
                            take(keys.as_ref(), &order, None)
                                .map_err(|e| mismatch(result, e.to_string()))?,
                        )
                    } else if let Some(m) = result.measures.iter().position(|&m| m == name) {
                        Column::Measure(m)
                    } else {
                        return Err(mismatch(result, format!("no column for {name}")));
                    }
                }
            })
        })
        .collect::<Result<Vec<_>, OutputError>>()?;

    let batches = STATISTICS
        .iter()
        .enumerate()
        .map(|(g, statistic)| {
            let arrays = columns
                .iter()
                .map(|column| -> ArrayRef {
                    match column {
                        Column::Statistic => Arc::new(StringArray::from_iter_values(
                            std::iter::repeat_n(statistic.label, rows),
                        )),
                        Column::Quantile => {
                            Arc::new(Float64Array::from(vec![statistic.level; rows]))
                        }
                        Column::Fixed(array) => Arc::clone(array),
                        Column::Measure(m) => Arc::new(
                            order
                                .values()
                                .iter()
                                .map(|&r| result.values[m * rows + r as usize][g])
                                .collect::<Float64Array>(),
                        ),
                    }
                })
                .collect();
            RecordBatch::try_new(Arc::clone(&schema), arrays)
                .map_err(|e| mismatch(result, e.to_string()))
        })
        .collect::<Result<Vec<_>, OutputError>>()?;
    write_parquet_batches_atomic(path, schema, &batches, &STATISTICS_WRITER_PROPERTIES)?;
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
    use std::fs::File;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{Array, AsArray, Int32Array, RecordBatch};
    use arrow::datatypes::{Float64Type, Int32Type, SchemaRef};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::TempDir;

    use super::{statistics_root, statistics_table_file, write_table};
    use crate::output::parquet_config::WRITER_PROPERTIES;
    use crate::output::schemas::with_statistic_identity;
    use crate::output::statistics::TableKind;
    use crate::output::statistics::engine::TableResult;
    use crate::output::statistics::estimators::STATISTICS;
    use crate::output::statistics::{FamilyStatistics, STATISTICS_FAMILIES, StatisticsTree};

    type Key = (i32, Option<i32>, i32);

    fn hydros() -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == "hydros")
            .expect("hydros is registered")
    }

    /// The hydros simulation schema cut to its keys and its first two measures.
    fn schema_with_two_measures() -> (SchemaRef, Vec<&'static str>) {
        let family = hydros();
        let full = with_statistic_identity(family, StatisticsTree::Simulation);
        let measures: Vec<&'static str> = family.rules[..2].iter().map(|r| r.column).collect();
        let indices: Vec<usize> = full
            .fields()
            .iter()
            .enumerate()
            .filter(|(i, f)| *i < 6 || measures.contains(&f.name().as_str()))
            .map(|(i, _)| i)
            .collect();
        (
            Arc::new(full.project(&indices).expect("projection")),
            measures,
        )
    }

    /// Key columns in the order `hydro_id`, `stage_id`, `block_id`; measure m of row r is
    /// 100 m + r + statistic / 100.
    fn table(keys: &[Key], measures: Vec<&'static str>) -> TableResult {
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
        let values = (0..measures.len() * rows)
            .map(|i| std::array::from_fn(|g| Some(i as f64 + g as f64 / 100.0)))
            .collect();
        TableResult {
            family: hydros(),
            kind: TableKind::Entity,
            keys: batch,
            measures,
            values,
            sample_count: (0..rows as i32).collect(),
        }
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

    fn write(dir: &TempDir, result: &TableResult, schema: SchemaRef) -> PathBuf {
        let path = dir.path().join("t.parquet");
        write_table(&path, schema, result, None).expect("write");
        path
    }

    #[test]
    fn a_statistics_table_has_one_row_group_per_statistic() {
        let dir = TempDir::new().expect("dir");
        let (schema, measures) = schema_with_two_measures();
        let result = table(&[(1, None, 1), (1, Some(1), 1), (1, Some(2), 1)], measures);
        let path = write(&dir, &result, schema);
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
        let result = table(&keys, measures.clone());
        let path = write(&dir, &result, schema);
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
        let path = write(&dir, &table(&keys, measures), schema);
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
