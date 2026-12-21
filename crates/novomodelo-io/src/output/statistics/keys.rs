//! The key pass: each scenario file's footer, read once, and the check that every
//! used scenario of a family has the rows of the first.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::Array;
use arrow::compute::concat_batches;
use arrow::datatypes::{FieldRef, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
    ParquetRecordBatchReaderBuilder, RowSelection,
};

use super::scenarios::{RawTree, ScenarioSet, parquet_error};
use super::{FamilyStatistics, StatisticsError};
use crate::output::schemas::with_forward_pass_identity;

/// A family whose used scenarios agree on their rows. `keys` holds the key and
/// accompanying columns of the first used scenario in raw row order, `measures`
/// the raw column indices (not rule indices) of the rule columns in raw order, and
/// `scenario_ids` is the scenario set's ids, with `files` and `footers` aligned to it.
pub(crate) struct FamilyLayout {
    pub(crate) family: &'static FamilyStatistics,
    pub(crate) rows: usize,
    pub(crate) keys: RecordBatch,
    pub(crate) measures: Vec<usize>,
    pub(crate) scenario_ids: Vec<i32>,
    pub(crate) files: Vec<PathBuf>,
    pub(crate) footers: Vec<ArrowReaderMetadata>,
}

fn registry_schema(tree: RawTree, family: &FamilyStatistics) -> Schema {
    let simulation = (family.schema)();
    match tree {
        RawTree::Simulation => simulation,
        RawTree::ForwardIteration(_) => with_forward_pass_identity(&simulation),
    }
}

fn indices_of(schema: &Schema, is_selected: impl Fn(&str) -> bool) -> Vec<usize> {
    schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, field)| is_selected(field.name()))
        .map(|(index, _)| index)
        .collect()
}

fn schema_difference(expected: &Schema, found: &Schema) -> Option<String> {
    let (expected, found) = (expected.fields(), found.fields());
    if expected == found {
        return None;
    }
    let column = expected
        .iter()
        .zip(found.iter())
        .position(|(e, f)| e != f)
        .unwrap_or_else(|| expected.len().min(found.len()));
    let describe = |field: Option<&FieldRef>| {
        field.map_or_else(
            || "absent".to_owned(),
            |field| {
                let nullable = if field.is_nullable() {
                    "nullable"
                } else {
                    "non-null"
                };
                format!("{} ({}, {nullable})", field.name(), field.data_type())
            },
        )
    };
    Some(format!(
        "column {column} is {}, expected {}",
        describe(found.get(column)),
        describe(expected.get(column))
    ))
}

fn open_footer(path: &Path) -> Result<(File, ArrowReaderMetadata), StatisticsError> {
    let file = File::open(path).map_err(|source| StatisticsError::Io {
        path: path.to_owned(),
        source,
    })?;
    let footer = ArrowReaderMetadata::load(&file, ArrowReaderOptions::default())
        .map_err(|e| parquet_error(path, &e))?;
    Ok((file, footer))
}

pub(super) fn projected_reader(
    file: File,
    footer: &ArrowReaderMetadata,
    indices: &[usize],
    selection: Option<RowSelection>,
    path: &Path,
) -> Result<ParquetRecordBatchReader, StatisticsError> {
    let mask = ProjectionMask::roots(footer.parquet_schema(), indices.iter().copied());
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(file, footer.clone())
        .with_projection(mask);
    match selection {
        Some(selection) => builder.with_row_selection(selection),
        None => builder,
    }
    .build()
    .map_err(|e| parquet_error(path, &e))
}

fn read_keys(
    reader: ParquetRecordBatchReader,
    key_schema: &SchemaRef,
    path: &Path,
) -> Result<RecordBatch, StatisticsError> {
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| parquet_error(path, &e))?;
    concat_batches(key_schema, &batches).map_err(|e| parquet_error(path, &e))
}

fn first_differing_row(expected: &dyn Array, found: &dyn Array) -> Option<usize> {
    if expected == found {
        return None;
    }
    (0..found.len()).find(|&row| expected.slice(row, 1).as_ref() != found.slice(row, 1).as_ref())
}

fn compare_keys(
    first: &RecordBatch,
    footer: &ArrowReaderMetadata,
    reader: ParquetRecordBatchReader,
    path: &Path,
) -> Result<(), StatisticsError> {
    let rows = first.num_rows();
    let row_count_mismatch = |found| StatisticsError::RowCountMismatch {
        path: path.to_owned(),
        expected: rows,
        found,
    };
    let declared = usize::try_from(footer.metadata().file_metadata().num_rows())
        .map_err(|e| parquet_error(path, &e))?;
    if declared != rows {
        return Err(row_count_mismatch(declared));
    }
    let mut offset = 0;
    for batch in reader {
        let batch = batch.map_err(|e| parquet_error(path, &e))?;
        let end = offset + batch.num_rows();
        // A corrupt file can decode more rows than its footer declares; slicing past
        // `first` would panic.
        if end > rows {
            return Err(row_count_mismatch(end));
        }
        for (index, found) in batch.columns().iter().enumerate() {
            let expected = first.column(index).slice(offset, batch.num_rows());
            if let Some(row) = first_differing_row(expected.as_ref(), found.as_ref()) {
                return Err(StatisticsError::ColumnMismatch {
                    path: path.to_owned(),
                    column: first.schema_ref().field(index).name().clone(),
                    row: offset + row,
                });
            }
        }
        offset = end;
    }
    if offset == rows {
        Ok(())
    } else {
        Err(row_count_mismatch(offset))
    }
}

/// Checks that every used scenario of `family` has the rows of the first: the same
/// count, keys, accompanying values and null pattern, reading only those columns.
///
/// # Errors
///
/// `Io` or `Parquet` when a file cannot be opened or decoded, `UnexpectedSchema`
/// when its columns differ from the registry schema of `tree`, and
/// `RowCountMismatch` or `ColumnMismatch` when its rows differ from the first
/// scenario's, each naming the file.
pub(crate) fn verify_family(
    output_dir: &Path,
    tree: RawTree,
    set: &ScenarioSet,
    family: &'static FamilyStatistics,
) -> Result<FamilyLayout, StatisticsError> {
    let expected = registry_schema(tree, family);
    let is_key = |name: &str| family.keys.contains(&name) || family.accompanying.contains(&name);
    let key_indices = indices_of(&expected, is_key);
    let measures = indices_of(&expected, |name| {
        family.rules.iter().any(|rule| rule.column == name)
    });
    let key_schema: SchemaRef = Arc::new(Schema::new(
        key_indices
            .iter()
            .map(|&index| Arc::clone(&expected.fields()[index]))
            .collect::<Vec<_>>(),
    ));

    let mut files = Vec::with_capacity(set.ids.len());
    let mut footers = Vec::with_capacity(set.ids.len());
    let mut keys = RecordBatch::new_empty(Arc::clone(&key_schema));
    for (position, &id) in set.ids.iter().enumerate() {
        let path = tree.family_file(output_dir, family.subpath, id.unsigned_abs());
        let (file, footer) = open_footer(&path)?;
        if let Some(message) = schema_difference(&expected, footer.schema()) {
            return Err(StatisticsError::UnexpectedSchema { path, message });
        }
        let reader = projected_reader(file, &footer, &key_indices, None, &path)?;
        if position == 0 {
            keys = read_keys(reader, &key_schema, &path)?;
        } else {
            compare_keys(&keys, &footer, reader, &path)?;
        }
        files.push(path);
        footers.push(footer);
    }
    Ok(FamilyLayout {
        family,
        rows: keys.num_rows(),
        keys,
        measures,
        scenario_ids: set.ids.clone(),
        files,
        footers,
    })
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use arrow::array::{Array, ArrayRef, Date32Array, Float64Array, Int32Array, new_null_array};
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use tempfile::TempDir;

    use super::{FamilyLayout, verify_family};
    use crate::output::forward_pass_writer::forward_pass_family_file;
    use crate::output::simulation_writer::simulation_family_file;
    use crate::output::statistics::scenarios::{RawTree, resolve_scenario_set};
    use crate::output::statistics::{FamilyStatistics, STATISTICS_FAMILIES, StatisticsError};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree};

    const TREES: [RawTree; 2] = [RawTree::Simulation, RawTree::ForwardIteration(7)];
    const STAGES: i32 = 200;
    const HYDROS: [i32; 2] = [1, 2];
    const BLOCKS: i32 = 2;

    type HydroRow = (i32, Option<i32>, i32);

    fn family(subpath: &str) -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered")
    }

    fn raw_file(dir: &TempDir, tree: RawTree, subpath: &str, id: u32) -> PathBuf {
        match tree {
            RawTree::Simulation => simulation_family_file(dir.path(), subpath, id),
            RawTree::ForwardIteration(iteration) => {
                forward_pass_family_file(dir.path(), subpath, iteration, id)
            }
        }
    }

    fn write_tree(dir: &TempDir, tree: RawTree, subpath: &str, batches: &[RecordBatch]) {
        let synthetic = match tree {
            RawTree::Simulation => SyntheticTree::Simulation,
            RawTree::ForwardIteration(iteration) => SyntheticTree::ForwardIteration(iteration),
        };
        let builder = RawTreeBuilder::new(dir.path(), synthetic);
        let ids: Vec<i32> = (0..).take(batches.len()).collect();
        let summary: Vec<_> = ids.iter().map(|&id| (id, None, 1.0)).collect();
        builder.write_summary(&summary);
        for (&id, batch) in ids.iter().zip(batches) {
            builder.write_family(subpath, id, batch);
        }
    }

    fn verify(
        dir: &TempDir,
        tree: RawTree,
        subpath: &str,
    ) -> Result<FamilyLayout, StatisticsError> {
        let set = resolve_scenario_set(dir.path(), tree).expect("the summary resolves");
        verify_family(dir.path(), tree, &set, family(subpath))
    }

    /// Measures carry the scenario id, so they differ across scenarios.
    fn family_batch(subpath: &str, scenario_id: i32, given: &[(&str, ArrayRef)]) -> RecordBatch {
        let schema = Arc::new((family(subpath).schema)());
        let rows = given.first().map_or(0, |(_, column)| column.len());
        let columns = schema
            .fields()
            .iter()
            .map(|field| {
                if let Some((_, column)) = given.iter().find(|(name, _)| name == field.name()) {
                    return Arc::clone(column);
                }
                match field.data_type() {
                    DataType::Int32 => {
                        Arc::new(Int32Array::from_value(scenario_id, rows)) as ArrayRef
                    }
                    DataType::Float64 => {
                        Arc::new(Float64Array::from_value(f64::from(scenario_id), rows))
                    }
                    other => new_null_array(other, rows),
                }
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("the columns match the registry schema")
    }

    fn hydros_rows() -> Vec<HydroRow> {
        (0..STAGES)
            .flat_map(|stage| {
                HYDROS.into_iter().flat_map(move |hydro| {
                    std::iter::once(None)
                        .chain((0..BLOCKS).map(Some))
                        .map(move |block| (stage, block, hydro))
                })
            })
            .collect()
    }

    fn hydros_batch(scenario_id: i32, rows: &[HydroRow]) -> RecordBatch {
        family_batch(
            "hydros",
            scenario_id,
            &[
                (
                    "stage_id",
                    Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
                ),
                (
                    "block_id",
                    Arc::new(rows.iter().map(|r| r.1).collect::<Int32Array>()),
                ),
                (
                    "hydro_id",
                    Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
                ),
            ],
        )
    }

    fn in_transit_batch(scenario_id: i32, arrival_start: [i32; 3]) -> RecordBatch {
        family_batch(
            "in_transit",
            scenario_id,
            &[
                ("stage_id", Arc::new(Int32Array::from(vec![0; 3]))),
                ("hydro_id", Arc::new(Int32Array::from(vec![1; 3]))),
                ("lag", Arc::new(Int32Array::from(vec![1, 2, 3]))),
                (
                    "arrival_start_date",
                    Arc::new(Date32Array::from(arrival_start.to_vec())),
                ),
                (
                    "arrival_end_date",
                    Arc::new(Date32Array::from(
                        arrival_start.map(|day| day + 30).to_vec(),
                    )),
                ),
            ],
        )
    }

    fn assert_column_mismatch(
        result: Result<FamilyLayout, StatisticsError>,
        file: &Path,
        column: &str,
        row: usize,
    ) {
        let err = result.err();
        assert!(
            matches!(&err, Some(StatisticsError::ColumnMismatch { path, column: c, row: r })
                if path == file && c == column && *r == row),
            "{err:?}"
        );
    }

    #[test]
    fn agreeing_scenarios_yield_the_family_layout() {
        for tree in TREES {
            let dir = TempDir::new().expect("temp dir");
            let rows = hydros_rows();
            let batches: Vec<RecordBatch> = (0..3).map(|id| hydros_batch(id, &rows)).collect();
            write_tree(&dir, tree, "hydros", &batches);

            let layout = verify(&dir, tree, "hydros").expect("agreeing scenarios verify");

            assert_eq!(layout.family.subpath, "hydros");
            assert_eq!(layout.rows, rows.len());
            let schema = layout.keys.schema();
            let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
            assert_eq!(names, ["stage_id", "block_id", "hydro_id"]);
            for name in names {
                assert_eq!(
                    layout.keys.column_by_name(name),
                    batches[0].column_by_name(name),
                    "{name}"
                );
            }
            let block_id = layout
                .keys
                .column_by_name("block_id")
                .expect("block_id key");
            let nulls: Vec<usize> = (0..rows.len()).filter(|&r| block_id.is_null(r)).collect();
            let stage_rows: Vec<usize> = (0..rows.len()).filter(|&r| rows[r].1.is_none()).collect();
            assert_eq!(nulls, stage_rows);
            let raw = layout.footers[0].schema();
            let float64: Vec<usize> = raw
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| *f.data_type() == DataType::Float64)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(layout.measures, float64);
            assert_eq!(layout.footers.len(), 3);
            let files: Vec<PathBuf> = (0..3)
                .map(|id| raw_file(&dir, tree, "hydros", id))
                .collect();
            assert_eq!(layout.files, files);
        }
    }

    #[test]
    fn a_row_count_difference_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let rows = hydros_rows();
        // Dropping the first row shifts every later one, so only a count check that
        // runs before the value comparison reports it as a count difference.
        write_tree(
            &dir,
            RawTree::Simulation,
            "hydros",
            &[
                hydros_batch(0, &rows),
                hydros_batch(1, &rows[1..]),
                hydros_batch(2, &rows),
            ],
        );

        let err = verify(&dir, RawTree::Simulation, "hydros").err();

        let file = raw_file(&dir, RawTree::Simulation, "hydros", 1);
        assert!(
            matches!(&err, Some(StatisticsError::RowCountMismatch { path, expected, found })
                if *path == file && *expected == rows.len() && *found == rows.len() - 1),
            "{err:?}"
        );
    }

    #[test]
    fn a_key_or_accompanying_difference_names_its_column_and_row() {
        let dir = TempDir::new().expect("temp dir");
        let rows = hydros_rows();
        let mut moved = rows.clone();
        moved[4].2 = 99;
        write_tree(
            &dir,
            RawTree::Simulation,
            "hydros",
            &[
                hydros_batch(0, &rows),
                hydros_batch(1, &rows),
                hydros_batch(2, &moved),
            ],
        );
        assert_column_mismatch(
            verify(&dir, RawTree::Simulation, "hydros"),
            &raw_file(&dir, RawTree::Simulation, "hydros", 2),
            "hydro_id",
            4,
        );

        let dir = TempDir::new().expect("temp dir");
        write_tree(
            &dir,
            RawTree::Simulation,
            "in_transit",
            &[
                in_transit_batch(0, [20_000, 20_031, 20_059]),
                in_transit_batch(1, [20_001, 20_031, 20_059]),
            ],
        );
        assert_column_mismatch(
            verify(&dir, RawTree::Simulation, "in_transit"),
            &raw_file(&dir, RawTree::Simulation, "in_transit", 1),
            "arrival_start_date",
            0,
        );
    }

    #[test]
    fn a_null_pattern_difference_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let rows = hydros_rows();
        // The last stage row lies past the reader's first batch of 1024 rows, so the
        // reported row must include the batch offset.
        let row = rows
            .iter()
            .rposition(|r| r.1.is_none())
            .expect("a stage row");
        let mut filled = rows.clone();
        filled[row].1 = Some(0);
        write_tree(
            &dir,
            RawTree::Simulation,
            "hydros",
            &[hydros_batch(0, &rows), hydros_batch(1, &filled)],
        );

        assert_column_mismatch(
            verify(&dir, RawTree::Simulation, "hydros"),
            &raw_file(&dir, RawTree::Simulation, "hydros", 1),
            "block_id",
            row,
        );
    }

    #[test]
    fn a_raw_schema_unlike_the_registry_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let rows = hydros_rows();
        let mut short = hydros_batch(1, &rows);
        let index = short
            .schema()
            .index_of("spillage_m3s")
            .expect("a measure column");
        short.remove_column(index);
        write_tree(
            &dir,
            RawTree::Simulation,
            "hydros",
            &[hydros_batch(0, &rows), short],
        );

        let err = verify(&dir, RawTree::Simulation, "hydros").err();

        let file = raw_file(&dir, RawTree::Simulation, "hydros", 1);
        assert!(
            matches!(&err, Some(StatisticsError::UnexpectedSchema { path, .. }) if *path == file),
            "{err:?}"
        );
    }
}
