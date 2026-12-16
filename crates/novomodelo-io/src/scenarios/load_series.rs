//! Parsing for `system/load_series.parquet` — the deterministic demand of each
//! declared load at each stage.
//!
//! ## Parquet schema
//!
//! | Column     | Type   | Required | Description         |
//! | ---------- | ------ | -------- | ------------------- |
//! | `load_id`  | INT32  | Yes      | Load ID             |
//! | `stage_id` | INT32  | Yes      | Stage ID            |
//! | `value_mw` | DOUBLE | Yes      | Load demand (MW)    |
//!
//! Load-ID existence is deferred to Layer 3 referential validation; duplicate
//! keys, value range and stage coverage are checked by the load validator.

use novomodelo_core::{EntityId, LoadSeriesRow};
use std::path::Path;

use crate::LoadError;
use crate::parquet_helpers::{ParquetColumns, open_parquet_input};

static LOAD_SERIES_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["load_id", "stage_id", "value_mw"],
    retired: &[],
};

/// Parse `system/load_series.parquet` and return rows sorted by
/// `(load_id, stage_id)` ascending.
///
/// # Errors
///
/// | Condition                                     | Error variant              |
/// |---------------------------------------------- |--------------------------- |
/// | File not found or permission denied           | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)      | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type         | [`LoadError::SchemaError`] |
/// | Unknown column                                | [`LoadError::SchemaError`] |
/// | `value_mw` is NaN or infinite                 | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::scenarios::parse_load_series;
/// use std::path::Path;
///
/// let rows = parse_load_series(Path::new("system/load_series.parquet"))
///     .expect("valid load series file");
/// println!("loaded {} load series rows", rows.len());
/// ```
pub fn parse_load_series(path: &Path) -> Result<Vec<LoadSeriesRow>, LoadError> {
    let mut rows: Vec<LoadSeriesRow> = Vec::new();

    for batch in open_parquet_input(path, &LOAD_SERIES_COLUMNS)? {
        let batch = batch?;

        let load_id_col = batch.required_int32("load_id")?;
        let stage_id_col = batch.required_int32("stage_id")?;
        let value_mw_col = batch.required_float64("value_mw")?;

        let n = batch.num_rows();
        let base_idx = rows.len();
        rows.reserve(n);

        for i in 0..n {
            let row_idx = base_idx + i;
            let value_mw = value_mw_col.value(i);

            if !value_mw.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("load_series[{row_idx}].value_mw"),
                    message: format!("value must be finite, got {value_mw}"),
                });
            }

            rows.push(LoadSeriesRow {
                load_id: EntityId::from(load_id_col.value(i)),
                stage_id: stage_id_col.value(i),
                value_mw,
            });
        }
    }

    rows.sort_by(|a, b| {
        a.load_id
            .0
            .cmp(&b.load_id.0)
            .then_with(|| a.stage_id.cmp(&b.stage_id))
    });

    Ok(rows)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::doc_markdown, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::test_support::{make_load_series_batch, write_parquet_at};
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;
    use tempfile::TempDir;

    const RELATIVE: &str = "system/load_series.parquet";

    /// Write `batch` to `system/load_series.parquet` in a fresh deck and parse it.
    fn parse_in_deck(batch: &RecordBatch) -> Result<Vec<LoadSeriesRow>, LoadError> {
        let dir = TempDir::new().expect("tempdir");
        write_parquet_at(dir.path(), RELATIVE, batch);
        parse_load_series(&dir.path().join(RELATIVE))
    }

    /// The error is a `SchemaError` naming the series file and `field_substr`.
    fn assert_schema_error(err: &LoadError, field_substr: &str) {
        let LoadError::SchemaError { path, field, .. } = err else {
            panic!("expected SchemaError, got: {err:?}");
        };
        assert!(path.ends_with(RELATIVE), "path: {}", path.display());
        assert!(
            field.contains(field_substr),
            "field should contain '{field_substr}', got: {field}"
        );
    }

    #[test]
    fn valid_unordered_rows_come_out_sorted_by_load_and_stage() {
        let batch = make_load_series_batch(&[3, 1, 3, 1], &[1, 0, 0, 1], &[30.5, 10.0, 30.0, 10.5]);
        let rows = parse_in_deck(&batch).expect("valid series parses");

        let keys: Vec<(i32, i32, f64)> = rows
            .iter()
            .map(|r| (r.load_id.0, r.stage_id, r.value_mw))
            .collect();
        assert_eq!(
            keys,
            vec![(1, 0, 10.0), (1, 1, 10.5), (3, 0, 30.0), (3, 1, 30.5)]
        );
    }

    #[test]
    fn empty_file_returns_no_rows() {
        let batch = make_load_series_batch(&[], &[], &[]);
        assert!(
            parse_in_deck(&batch)
                .expect("empty series parses")
                .is_empty()
        );
    }

    #[test]
    fn nan_value_is_rejected() {
        let batch = make_load_series_batch(&[1, 1], &[0, 1], &[10.0, f64::NAN]);
        let err = parse_in_deck(&batch).expect_err("NaN value_mw must be rejected");
        assert_schema_error(&err, "load_series[1].value_mw");
    }

    #[test]
    fn infinite_value_is_rejected() {
        let batch = make_load_series_batch(&[1], &[0], &[f64::INFINITY]);
        let err = parse_in_deck(&batch).expect_err("infinite value_mw must be rejected");
        assert_schema_error(&err, "load_series[0].value_mw");
    }

    #[test]
    fn missing_load_id_column_is_rejected() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("value_mw", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Float64Array::from(vec![10.0])),
            ],
        )
        .expect("single-row arrays share one length");
        let err = parse_in_deck(&batch).expect_err("missing load_id must be rejected");
        assert_schema_error(&err, "load_id");
    }

    #[test]
    fn unknown_column_is_rejected() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("load_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("value_mw", DataType::Float64, false),
            Field::new("block_id", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Float64Array::from(vec![10.0])),
                Arc::new(Int32Array::from(vec![0_i32])),
            ],
        )
        .expect("single-row arrays share one length");
        let err = parse_in_deck(&batch).expect_err("unknown column must be rejected");
        assert_schema_error(&err, "block_id");
    }
}
