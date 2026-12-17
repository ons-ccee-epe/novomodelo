//! Parsing for `system/hydro_geometry.parquet` — Volume-Height-Area (VHA) curves.
//!
//! [`parse_hydro_geometry`] reads `system/hydro_geometry.parquet` from the case
//! directory and returns a flat, sorted `Vec<HydroGeometryRow>`.
//!
//! ## Parquet schema
//!
//! | Column       | Parquet type | Description                        |
//! |------------- |------------- |------------------------------------|
//! | `hydro_id`   | INT32        | Hydro plant identifier             |
//! | `volume_hm3` | DOUBLE       | Total reservoir volume (hm³)       |
//! | `height_m`   | DOUBLE       | Reservoir surface elevation (m)    |
//! | `area_km2`   | DOUBLE       | Water surface area (km²)           |
//!
//! ## Output ordering
//!
//! Rows are sorted by `(hydro_id, volume_hm3)` ascending. Multiple rows per
//! hydro constitute the VHA curve for that plant.
//!
//! ## Validation
//!
//! Per-row constraints enforced by this parser:
//!
//! - All four columns must be present with the correct types.
//! - `volume_hm3`, `height_m`, and `area_km2` must all be non-negative and finite
//!   (NaN and `+inf` / `-inf` are rejected).
//!
//! Deferred validations (not performed here):
//!
//! - Monotonicity (`volume_hm3` increasing within each hydro) — Layer 5.
//! - `hydro_id` existence in the hydro registry — Layer 3.

use novomodelo_core::EntityId;
use std::path::Path;

use crate::LoadError;
use crate::parquet_helpers::{ParquetColumns, open_parquet_input};
use crate::schema_reason::SchemaReason;
use crate::schema_reason::common::CommonReason;

/// One point on the Volume-Height-Area (VHA) curve for a hydro plant; a complete
/// curve is multiple same-`hydro_id` rows sorted by ascending `volume_hm3`. All
/// non-id values are non-negative and finite.
///
/// # Examples
///
/// ```
/// use novomodelo_io::extensions::HydroGeometryRow;
/// use novomodelo_core::EntityId;
///
/// let row = HydroGeometryRow {
///     hydro_id: EntityId::from(42),
///     volume_hm3: 100.0,
///     height_m: 380.0,
///     area_km2: 4.2,
/// };
/// assert_eq!(row.hydro_id, EntityId::from(42));
/// assert_eq!(row.volume_hm3, 100.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct HydroGeometryRow {
    /// Hydro plant this curve point belongs to.
    pub hydro_id: EntityId,
    /// Total reservoir volume at this point (hm³).
    pub volume_hm3: f64,
    /// Reservoir surface elevation at this volume (m).
    pub height_m: f64,
    /// Water surface area at this volume (km²).
    pub area_km2: f64,
}

static HYDRO_GEOMETRY_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["hydro_id", "volume_hm3", "height_m", "area_km2"],
    retired: &[],
};

/// Parse `system/hydro_geometry.parquet` into a VHA curve table sorted by
/// `(hydro_id, volume_hm3)` ascending.
///
/// # Errors
///
/// | Condition                                       | Error variant              |
/// |------------------------------------------------ |--------------------------- |
/// | File not found or permission denied             | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)        | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type           | [`LoadError::SchemaError`] |
/// | Unknown or retired column                       | [`LoadError::SchemaError`] |
/// | Negative or non-finite `volume_hm3` / `height_m` / `area_km2` | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::extensions::parse_hydro_geometry;
/// use std::path::Path;
///
/// let rows = parse_hydro_geometry(Path::new("system/hydro_geometry.parquet"))
///     .expect("valid geometry file");
/// println!("loaded {} VHA curve points", rows.len());
/// ```
pub fn parse_hydro_geometry(path: &Path) -> Result<Vec<HydroGeometryRow>, LoadError> {
    let mut rows = Vec::new();

    for batch in open_parquet_input(path, &HYDRO_GEOMETRY_COLUMNS)? {
        let batch = batch?;

        let hydro_id_col = batch.required_int32("hydro_id")?;
        let volume_col = batch.required_float64("volume_hm3")?;
        let height_col = batch.required_float64("height_m")?;
        let area_col = batch.required_float64("area_km2")?;

        let n = batch.num_rows();
        let base_idx = rows.len();
        rows.reserve(n);

        for i in 0..n {
            let row_idx = base_idx + i;

            let hydro_id = EntityId::from(hydro_id_col.value(i));

            let volume_hm3 =
                validate_non_negative(volume_col.value(i), row_idx, "volume_hm3", path)?;
            let height_m = validate_non_negative(height_col.value(i), row_idx, "height_m", path)?;
            let area_km2 = validate_non_negative(area_col.value(i), row_idx, "area_km2", path)?;

            rows.push(HydroGeometryRow {
                hydro_id,
                volume_hm3,
                height_m,
                area_km2,
            });
        }
    }

    rows.sort_by(|a, b| {
        a.hydro_id
            .0
            .cmp(&b.hydro_id.0)
            .then_with(|| a.volume_hm3.total_cmp(&b.volume_hm3))
    });

    Ok(rows)
}

fn validate_non_negative(
    value: f64,
    row_idx: usize,
    column: &str,
    path: &Path,
) -> Result<f64, LoadError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: format!("hydro_geometry[{row_idx}].{column}"),
            reason: SchemaReason::Common(Box::new(CommonReason::ValueNotNonNegativeFinite {
                value,
            })),
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::float_cmp,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]
mod tests {
    use super::*;
    use crate::test_support::write_parquet;
    use crate::test_support::write_parquet_batches;
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    // ── Helpers ───────────────────────────────────────────────────────────────

    fn make_batch(
        hydro_ids: &[i32],
        volumes: &[f64],
        heights: &[f64],
        areas: &[f64],
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("volume_hm3", DataType::Float64, false),
            Field::new("height_m", DataType::Float64, false),
            Field::new("area_km2", DataType::Float64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(hydro_ids.to_vec())),
                Arc::new(Float64Array::from(volumes.to_vec())),
                Arc::new(Float64Array::from(heights.to_vec())),
                Arc::new(Float64Array::from(areas.to_vec())),
            ],
        )
        .expect("valid batch construction")
    }

    // ── valid single-hydro file ───────────────────────────────────────────────

    /// A Sobradinho-style 5-point VHA curve for one hydro, returned sorted by volume.
    #[test]
    fn test_valid_single_hydro_five_rows() {
        let batch = make_batch(
            &[42, 42, 42, 42, 42],
            &[0.0, 2_000.0, 10_000.0, 24_500.0, 34_116.0],
            &[386.5, 390.0, 396.0, 400.5, 401.3],
            &[2.5, 3.1, 5.2, 6.8, 7.0],
        );
        let tmp = write_parquet(&batch);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();

        assert_eq!(rows.len(), 5, "expected 5 rows");
        for row in &rows {
            assert_eq!(row.hydro_id, EntityId::from(42));
        }
        let volumes: Vec<f64> = rows.iter().map(|r| r.volume_hm3).collect();
        assert_eq!(volumes, vec![0.0, 2_000.0, 10_000.0, 24_500.0, 34_116.0]);
    }

    // ── sorted output for multiple hydros ─────────────────────────────────────

    /// Rows for 2 hydros in arbitrary order -> result sorted by (hydro_id, volume_hm3).
    #[test]
    fn test_multiple_hydros_sorted() {
        // Intentionally interleaved and out-of-order
        let batch = make_batch(
            &[99, 10, 10, 99, 10],
            &[500.0, 200.0, 100.0, 100.0, 300.0],
            &[350.0, 310.0, 305.0, 345.0, 320.0],
            &[1.0, 0.5, 0.4, 0.9, 0.6],
        );
        let tmp = write_parquet(&batch);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();

        assert_eq!(rows.len(), 5);

        assert_eq!(rows[0].hydro_id, EntityId::from(10));
        assert_eq!(rows[0].volume_hm3, 100.0);
        assert_eq!(rows[1].hydro_id, EntityId::from(10));
        assert_eq!(rows[1].volume_hm3, 200.0);
        assert_eq!(rows[2].hydro_id, EntityId::from(10));
        assert_eq!(rows[2].volume_hm3, 300.0);

        assert_eq!(rows[3].hydro_id, EntityId::from(99));
        assert_eq!(rows[3].volume_hm3, 100.0);
        assert_eq!(rows[4].hydro_id, EntityId::from(99));
        assert_eq!(rows[4].volume_hm3, 500.0);
    }

    // ── missing required column ────────────────────────────────────────────────────────

    /// Parquet file missing `area_km2` column -> SchemaError with field "area_km2"
    /// and message containing "missing required column".
    #[test]
    fn test_missing_area_km2_column() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("volume_hm3", DataType::Float64, false),
            Field::new("height_m", DataType::Float64, false),
            // area_km2 is deliberately omitted
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![42])),
                Arc::new(Float64Array::from(vec![100.0])),
                Arc::new(Float64Array::from(vec![380.0])),
            ],
        )
        .unwrap();
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, .. } => {
                let message = err.schema_message().unwrap();
                assert_eq!(
                    field, "area_km2",
                    "field should be 'area_km2', got: {field}"
                );
                assert!(
                    message.contains("missing required column"),
                    "message should contain 'missing required column', got: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Parquet file missing `hydro_id` column -> SchemaError with field "hydro_id".
    #[test]
    fn test_missing_hydro_id_column() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("volume_hm3", DataType::Float64, false),
            Field::new("height_m", DataType::Float64, false),
            Field::new("area_km2", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![100.0])),
                Arc::new(Float64Array::from(vec![380.0])),
                Arc::new(Float64Array::from(vec![4.0])),
            ],
        )
        .unwrap();
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, .. } => {
                assert_eq!(field, "hydro_id");
                assert!(
                    err.schema_message()
                        .unwrap()
                        .contains("missing required column")
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── wrong column type ─────────────────────────────────────────────────────

    /// `hydro_id` provided as Float64 instead of Int32 -> SchemaError.
    #[test]
    fn test_wrong_type_hydro_id_as_float64() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("hydro_id", DataType::Float64, false), // wrong type
            Field::new("volume_hm3", DataType::Float64, false),
            Field::new("height_m", DataType::Float64, false),
            Field::new("area_km2", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Float64Array::from(vec![42.0_f64])),
                Arc::new(Float64Array::from(vec![100.0])),
                Arc::new(Float64Array::from(vec![380.0])),
                Arc::new(Float64Array::from(vec![4.0])),
            ],
        )
        .unwrap();
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert_eq!(field, "hydro_id");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── negative value ────────────────────────────────────────────────────────

    /// Negative `volume_hm3` value -> SchemaError with field containing "volume_hm3".
    #[test]
    fn test_negative_volume_hm3() {
        let batch = make_batch(
            &[42, 42],
            &[100.0, -50.0], // second row is negative
            &[380.0, 375.0],
            &[4.0, 3.5],
        );
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, .. } => {
                assert!(
                    field.contains("volume_hm3"),
                    "field should contain 'volume_hm3', got: {field}"
                );
                assert_eq!(
                    err.schema_message().unwrap(),
                    "value must be non-negative and finite, got -50"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Negative `height_m` value -> SchemaError with field containing "height_m".
    #[test]
    fn test_negative_height_m() {
        let batch = make_batch(&[42], &[100.0], &[-5.0], &[4.0]);
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(field.contains("height_m"));
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Negative `area_km2` value -> SchemaError with field containing "area_km2".
    #[test]
    fn test_negative_area_km2() {
        let batch = make_batch(&[42], &[100.0], &[380.0], &[-1.0]);
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(field.contains("area_km2"));
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── file not found ────────────────────────────────────────────────────────

    /// Non-existent path -> IoError with the matching path.
    #[test]
    fn test_file_not_found() {
        let path = Path::new("/nonexistent/path/hydro_geometry.parquet");
        let err = parse_hydro_geometry(path).unwrap_err();

        match err {
            LoadError::IoError { path: err_path, .. } => {
                assert_eq!(err_path, path);
            }
            other => panic!("expected IoError, got: {other:?}"),
        }
    }

    // ── empty file ────────────────────────────────────────────────────────────

    /// Empty Parquet (zero rows) -> Ok(Vec::new()).
    #[test]
    fn test_empty_parquet_returns_empty_vec() {
        let batch = make_batch(&[], &[], &[], &[]);
        let tmp = write_parquet(&batch);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();
        assert!(rows.is_empty(), "expected empty vec for empty Parquet");
    }

    // ── Additional: NaN value rejected ───────────────────────────────────────

    /// NaN `volume_hm3` -> SchemaError (non-finite values are not allowed).
    #[test]
    fn test_nan_volume_rejected() {
        let batch = make_batch(&[42], &[f64::NAN], &[380.0], &[4.0]);
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(field.contains("volume_hm3"));
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    /// Positive infinity `area_km2` -> SchemaError (non-finite values not allowed).
    #[test]
    fn test_infinite_area_rejected() {
        let batch = make_batch(&[42], &[100.0], &[380.0], &[f64::INFINITY]);
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(field.contains("area_km2"));
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    // ── Additional: field values are preserved correctly ──────────────────────

    /// Verify that all four field values are correctly round-tripped through
    /// the Parquet read path.
    #[test]
    fn test_field_values_preserved() {
        let batch = make_batch(&[7], &[1234.5], &[399.8], &[6.123]);
        let tmp = write_parquet(&batch);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();

        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.hydro_id, EntityId::from(7));
        assert!((row.volume_hm3 - 1234.5).abs() < f64::EPSILON);
        assert!((row.height_m - 399.8).abs() < f64::EPSILON);
        assert!((row.area_km2 - 6.123).abs() < f64::EPSILON);
    }

    // ── Additional: multi-batch file ──────────────────────────────────────────

    /// A Parquet file with multiple record batches is fully read and sorted.
    #[test]
    fn test_multiple_record_batches() {
        let batch1 = make_batch(&[5, 5], &[200.0, 100.0], &[310.0, 305.0], &[0.5, 0.4]);
        let batch2 = make_batch(&[5], &[300.0], &[320.0], &[0.6]);
        let tmp = write_parquet_batches(&[batch1, batch2]);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();

        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].volume_hm3, 100.0);
        assert_eq!(rows[1].volume_hm3, 200.0);
        assert_eq!(rows[2].volume_hm3, 300.0);
    }

    // ── Additional: zero volume is valid ─────────────────────────────────────

    /// A row with volume_hm3 = 0.0 is valid (dead storage at minimum).
    #[test]
    fn test_zero_volume_is_valid() {
        let batch = make_batch(&[42], &[0.0], &[380.0], &[2.5]);
        let tmp = write_parquet(&batch);
        let rows = parse_hydro_geometry(tmp.path()).unwrap();

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].volume_hm3, 0.0);
    }

    /// The `field` in `SchemaError` for a negative value uses the format
    /// `"hydro_geometry[N].column_name"` with the correct row index.
    #[test]
    fn test_schema_error_field_format_includes_row_index() {
        // Row 0 is valid; row 1 has a negative volume
        let batch = make_batch(&[42, 42], &[100.0, -10.0], &[380.0, 375.0], &[4.0, 3.5]);
        let tmp = write_parquet(&batch);
        let err = parse_hydro_geometry(tmp.path()).unwrap_err();

        match err {
            LoadError::SchemaError { field, .. } => {
                assert!(
                    field.contains('['),
                    "field should include row index, got: {field}"
                );
                assert!(
                    field.contains("volume_hm3"),
                    "field should name the column, got: {field}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }
}
