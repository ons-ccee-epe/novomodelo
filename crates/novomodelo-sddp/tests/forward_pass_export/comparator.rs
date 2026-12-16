use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use serde_json::json;
use tempfile::TempDir;

use crate::common::export_tree::{
    assert_export_trees_equal, dictionary_file, export_tree_mismatches, iteration_file,
    metadata_file, pass_file, read_table,
};

const FIRST_PASS: u32 = 1;
const PASS: u32 = 2;
const EXTRA_PASS: u32 = 7;

/// A `hydro_generation` pass file of iteration 1, relative to the output directory.
fn family_file(forward_pass: u32) -> PathBuf {
    pass_file(Path::new(""), "hydro_generation", 1, forward_pass)
}

fn write_table(out: &Path, rel: &Path, values: &[Option<f64>], metadata: &[(&str, &str)]) {
    let path = out.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("value", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from_iter_values((1..).take(values.len()))),
            Arc::new(Float64Array::from(values.to_vec())),
        ],
    )
    .unwrap();
    let properties = WriterProperties::builder()
        .set_key_value_metadata(Some(
            metadata
                .iter()
                .map(|(k, v)| KeyValue::new((*k).to_owned(), (*v).to_owned()))
                .collect(),
        ))
        .build();
    let mut writer =
        ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_tree(out: &Path, metadata: &[(&str, &str)], cell: f64, committed: &[u32]) {
    let tables = [
        (family_file(FIRST_PASS), 1.0),
        (family_file(PASS), cell),
        (iteration_file(Path::new(""), "paths", 1), 1.0),
        (iteration_file(Path::new(""), "summary", 1), 1.0),
    ];
    for (rel, cell) in tables {
        write_table(out, &rel, &[Some(f64::NAN), Some(cell), None], metadata);
    }
    let sidecar = json!({"iterations": {"method": "listed", "values": committed}, "committed_iterations": committed});
    fs::write(metadata_file(out), sidecar.to_string()).unwrap();
    let dictionary = dictionary_file(out);
    fs::create_dir_all(dictionary.parent().unwrap()).unwrap();
    fs::write(dictionary, "name,table\nvalue,hydro_generation\n").unwrap();
}

#[test]
fn identical_content_with_different_metadata_matches() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    write_tree(expected.path(), &[], 0.0, &[1]);
    write_tree(actual.path(), &[("writer", "other-build")], 0.0, &[1]);

    let schema_metadata = |out: &TempDir| {
        read_table(&out.path().join(family_file(PASS)))
            .schema_ref()
            .metadata()
            .clone()
    };
    assert_ne!(schema_metadata(&expected), schema_metadata(&actual));
    assert_eq!(
        export_tree_mismatches(expected.path(), actual.path()),
        (6, vec![])
    );
    assert_export_trees_equal(expected.path(), actual.path(), "metadata only");
}

#[test]
fn signed_zero_is_a_mismatch() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    write_tree(expected.path(), &[], 0.0, &[1]);
    write_tree(actual.path(), &[], -0.0, &[1]);

    let (compared, mismatches) = export_tree_mismatches(expected.path(), actual.path());
    assert_eq!(compared, 6);
    assert_eq!(
        mismatches,
        [format!("{} column value", family_file(PASS).display())]
    );
}

#[test]
fn one_sided_file_and_json_difference_are_reported() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    write_tree(expected.path(), &[], 0.0, &[1]);
    write_tree(actual.path(), &[], 0.0, &[1, 2]);
    write_table(actual.path(), &family_file(EXTRA_PASS), &[Some(1.0)], &[]);

    let (compared, mismatches) = export_tree_mismatches(expected.path(), actual.path());
    assert_eq!(compared, 6);
    assert_eq!(
        mismatches,
        [
            format!("{} only in actual", family_file(EXTRA_PASS).display()),
            format!("{} differs", metadata_file(Path::new("")).display()),
        ]
    );
}

#[test]
#[should_panic(expected = "no export file compared")]
fn empty_trees_do_not_pass() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    assert_export_trees_equal(expected.path(), actual.path(), "empty");
}
