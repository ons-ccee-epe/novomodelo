use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Float64Array, Int32Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use serde_json::json;
use tempfile::TempDir;

use crate::common::export_tree::{assert_export_trees_equal, export_tree_mismatches, read_table};

const FIRST_FAMILY_FILE: &str =
    "training/forward_passes/hydro_generation/iteration=0001/forward_pass=0001/data.parquet";
const FAMILY_FILE: &str =
    "training/forward_passes/hydro_generation/iteration=0001/forward_pass=0002/data.parquet";
const EXTRA_FAMILY_FILE: &str =
    "training/forward_passes/hydro_generation/iteration=0001/forward_pass=0007/data.parquet";
const PATHS_FILE: &str = "training/forward_passes/paths/iteration=0001/data.parquet";
const SUMMARY_FILE: &str = "training/forward_passes/summary/iteration=0001/data.parquet";
const METADATA_FILE: &str = "training/forward_passes/metadata.json";
const DICTIONARY_FILE: &str = "training/dictionaries/forward_passes.csv";

fn write_table(out: &Path, rel: &str, values: &[Option<f64>], metadata: &[(&str, &str)]) {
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
        (FIRST_FAMILY_FILE, 1.0),
        (FAMILY_FILE, cell),
        (PATHS_FILE, 1.0),
        (SUMMARY_FILE, 1.0),
    ];
    for (rel, cell) in tables {
        write_table(out, rel, &[Some(f64::NAN), Some(cell), None], metadata);
    }
    let sidecar = json!({"iterations": {"method": "all"}, "committed_iterations": committed});
    fs::write(out.join(METADATA_FILE), sidecar.to_string()).unwrap();
    fs::create_dir_all(out.join(DICTIONARY_FILE).parent().unwrap()).unwrap();
    fs::write(
        out.join(DICTIONARY_FILE),
        "name,table\nvalue,hydro_generation\n",
    )
    .unwrap();
}

#[test]
fn identical_content_with_different_metadata_matches() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    write_tree(expected.path(), &[], 0.0, &[1]);
    write_tree(actual.path(), &[("writer", "other-build")], 0.0, &[1]);

    let schema_metadata = |out: &TempDir| {
        read_table(&out.path().join(FAMILY_FILE))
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
    assert_eq!(mismatches, [format!("{FAMILY_FILE} column value")]);
}

#[test]
fn one_sided_file_and_json_difference_are_reported() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    write_tree(expected.path(), &[], 0.0, &[1]);
    write_tree(actual.path(), &[], 0.0, &[1, 2]);
    write_table(actual.path(), EXTRA_FAMILY_FILE, &[Some(1.0)], &[]);

    let (compared, mismatches) = export_tree_mismatches(expected.path(), actual.path());
    assert_eq!(compared, 6);
    assert_eq!(
        mismatches,
        [
            format!("{EXTRA_FAMILY_FILE} only in actual"),
            format!("{METADATA_FILE} differs"),
        ]
    );
}

#[test]
#[should_panic(expected = "no export file compared")]
fn empty_trees_do_not_pass() {
    let (expected, actual) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    assert_export_trees_equal(expected.path(), actual.path(), "empty");
}
