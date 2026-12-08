use std::collections::BTreeSet;
use std::fmt::Display;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use arrow::array::{Array, AsArray, PrimitiveArray};
use arrow::compute::concat_batches;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float64Type};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;

const TREE_ROOT: &str = "training/forward_passes";
const DICTIONARY: &str = "training/dictionaries/forward_passes.csv";

/// Decodes every batch of one Parquet file into a single batch, panicking with the path on a read error.
pub fn read_table(path: &Path) -> RecordBatch {
    try_read_table(path).unwrap_or_else(|e| panic!("{e}"))
}

/// The export tree under output directory `out`; an empty `out` gives the tree's relative path.
pub fn export_root(out: &Path) -> PathBuf {
    out.join(TREE_ROOT)
}

/// The partition directory name of `iteration`.
pub fn iteration_partition(iteration: u32) -> String {
    format!("iteration={iteration:04}")
}

/// The per-iteration file of a `paths` or `summary` table.
pub fn iteration_file(out: &Path, table: &str, iteration: u32) -> PathBuf {
    export_root(out)
        .join(table)
        .join(iteration_partition(iteration))
        .join("data.parquet")
}

/// The file of one forward pass of an entity family.
pub fn pass_file(out: &Path, family: &str, iteration: u32, forward_pass: u32) -> PathBuf {
    export_root(out)
        .join(family)
        .join(iteration_partition(iteration))
        .join(format!("forward_pass={forward_pass:04}"))
        .join("data.parquet")
}

/// The export's `metadata.json`.
pub fn metadata_file(out: &Path) -> PathBuf {
    export_root(out).join("metadata.json")
}

/// The export's column dictionary.
pub fn dictionary_file(out: &Path) -> PathBuf {
    out.join(DICTIONARY)
}

/// The rows of a Parquet file.
pub fn row_count(path: &Path) -> usize {
    read_table(path).num_rows()
}

/// Column `name` of `table` as an array of `T`, panicking when the table has no such column.
pub fn primitive_column<'a, T: ArrowPrimitiveType>(
    table: &'a RecordBatch,
    name: &str,
) -> &'a PrimitiveArray<T> {
    table
        .column_by_name(name)
        .unwrap_or_else(|| panic!("no column {name}"))
        .as_primitive::<T>()
}

/// Compares two output directories' export trees by decoded content, returning the number of files
/// compared and one line per difference in sorted path order.
pub fn export_tree_mismatches(expected: &Path, actual: &Path) -> (usize, Vec<String>) {
    let (expected_files, actual_files) = (tree_files(expected), tree_files(actual));
    let mut compared = 0;
    let mut mismatches = Vec::new();
    for rel in expected_files.union(&actual_files) {
        match (expected_files.contains(rel), actual_files.contains(rel)) {
            (true, true) => {
                compared += 1;
                mismatches.extend(file_mismatches(rel, &expected.join(rel), &actual.join(rel)));
            }
            (true, false) => mismatches.push(format!("{rel} only in expected")),
            _ => mismatches.push(format!("{rel} only in actual")),
        }
    }
    (compared, mismatches)
}

/// Panics with `label` and every mismatch line unless the two export trees hold identical decoded
/// content and at least one file was compared.
pub fn assert_export_trees_equal(expected: &Path, actual: &Path, label: &str) {
    let (compared, mismatches) = export_tree_mismatches(expected, actual);
    assert!(
        mismatches.is_empty(),
        "{label}: export trees differ:\n{}",
        mismatches.join("\n")
    );
    assert!(compared > 0, "{label}: no export file compared");
}

fn tree_files(out: &Path) -> BTreeSet<String> {
    let mut files = BTreeSet::new();
    if out.join(TREE_ROOT).is_dir() {
        collect_files(out, TREE_ROOT, &mut files)
            .unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    }
    if out.join(DICTIONARY).is_file() {
        files.insert(DICTIONARY.to_owned());
    }
    files
}

fn collect_files(out: &Path, rel: &str, files: &mut BTreeSet<String>) -> io::Result<()> {
    for entry in fs::read_dir(out.join(rel))? {
        let entry = entry?;
        let child = format!("{rel}/{}", entry.file_name().to_string_lossy());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_files(out, &child, files)?;
        } else if kind.is_file() {
            files.insert(child);
        }
    }
    Ok(())
}

fn file_mismatches(rel: &str, expected: &Path, actual: &Path) -> Vec<String> {
    match expected.extension().and_then(|e| e.to_str()) {
        Some("parquet") => compare_loaded(
            rel,
            try_read_table(expected),
            try_read_table(actual),
            table_mismatches,
        ),
        Some("json") => compare_loaded(
            rel,
            try_read_json(expected),
            try_read_json(actual),
            |rel, e, a| differs_unless(e == a, rel),
        ),
        _ => compare_loaded(
            rel,
            try_read_bytes(expected),
            try_read_bytes(actual),
            |rel, e, a| differs_unless(e == a, rel),
        ),
    }
}

fn compare_loaded<T>(
    rel: &str,
    expected: Result<T, String>,
    actual: Result<T, String>,
    diff: impl FnOnce(&str, &T, &T) -> Vec<String>,
) -> Vec<String> {
    match (expected, actual) {
        (Ok(e), Ok(a)) => diff(rel, &e, &a),
        (Err(e), Ok(_)) => vec![format!("{rel} unreadable in expected: {e}")],
        (Ok(_), Err(a)) => vec![format!("{rel} unreadable in actual: {a}")],
        (Err(e), Err(a)) => panic!("{e}; {a}"),
    }
}

fn differs_unless(equal: bool, rel: &str) -> Vec<String> {
    if equal {
        Vec::new()
    } else {
        vec![format!("{rel} differs")]
    }
}

fn try_read_table(path: &Path) -> Result<RecordBatch, String> {
    let fail = |e: &dyn Display| format!("{}: {e}", path.display());
    let file = fs::File::open(path).map_err(|e| fail(&e))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| fail(&e))?;
    let schema = builder.schema().clone();
    let batches = builder
        .build()
        .map_err(|e| fail(&e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| fail(&e))?;
    concat_batches(&schema, &batches).map_err(|e| fail(&e))
}

fn try_read_json(path: &Path) -> Result<Value, String> {
    let bytes = try_read_bytes(path)?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn try_read_bytes(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn table_mismatches(rel: &str, expected: &RecordBatch, actual: &RecordBatch) -> Vec<String> {
    let (expected_layout, actual_layout) = (layout(expected), layout(actual));
    if expected_layout != actual_layout {
        return vec![format!(
            "{rel} schema differs: expected {expected_layout:?}, actual {actual_layout:?}"
        )];
    }
    if expected.num_rows() != actual.num_rows() {
        return vec![format!(
            "{rel} row count differs: expected {}, actual {}",
            expected.num_rows(),
            actual.num_rows()
        )];
    }
    expected
        .schema_ref()
        .fields()
        .iter()
        .zip(expected.columns().iter().zip(actual.columns()))
        .filter(|(_, (e, a))| !columns_equal(e.as_ref(), a.as_ref()))
        .map(|(field, _)| format!("{rel} column {}", field.name()))
        .collect()
}

fn layout(batch: &RecordBatch) -> Vec<(&str, &DataType, bool)> {
    batch
        .schema_ref()
        .fields()
        .iter()
        .map(|f| (f.name().as_str(), f.data_type(), f.is_nullable()))
        .collect()
}

fn columns_equal(expected: &dyn Array, actual: &dyn Array) -> bool {
    if *expected.data_type() != DataType::Float64 {
        return expected == actual;
    }
    let (expected, actual) = (
        expected.as_primitive::<Float64Type>(),
        actual.as_primitive::<Float64Type>(),
    );
    expected
        .iter()
        .zip(actual.iter())
        .all(|(e, a)| e.map(f64::to_bits) == a.map(f64::to_bits))
}
