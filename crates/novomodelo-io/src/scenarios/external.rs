//! Parsing for external scenario Parquet files — pre-computed scenario values.
//!
//! Three parsers are provided, one per entity class:
//!
//! - [`parse_external_inflow_scenarios`] — `scenarios/external_inflow_scenarios.parquet`
//! - [`parse_external_load_scenarios`] — `scenarios/external_load_scenarios.parquet`
//! - [`parse_external_ncs_scenarios`] — `scenarios/external_ncs_scenarios.parquet`
//!
//! ## Parquet schemas (spec E2)
//!
//! ### `external_inflow_scenarios.parquet`
//!
//! | Column        | Type   | Required | Description                      |
//! | ------------- | ------ | -------- | -------------------------------- |
//! | `stage_id`    | INT32  | Yes      | Stage ID                         |
//! | `scenario_id` | INT32  | Yes      | Scenario index (0-based)         |
//! | `hydro_id`    | INT32  | Yes      | Hydro plant ID                   |
//! | `value_m3s`   | DOUBLE | Yes      | Inflow value in m³/s             |
//!
//! ### `external_load_scenarios.parquet`
//!
//! | Column        | Type   | Required | Description                      |
//! | ------------- | ------ | -------- | -------------------------------- |
//! | `stage_id`    | INT32  | Yes      | Stage ID                         |
//! | `scenario_id` | INT32  | Yes      | Scenario index (0-based)         |
//! | `load_id`     | INT32  | Yes      | Load ID                          |
//! | `value_mw`    | DOUBLE | Yes      | Load value in MW                 |
//!
//! ### `external_ncs_scenarios.parquet`
//!
//! | Column                | Type   | Required | Description                      |
//! | --------------------- | ------ | -------- | -------------------------------- |
//! | `stage_id`            | INT32  | Yes      | Stage ID                         |
//! | `scenario_id`         | INT32  | Yes      | Scenario index (0-based)         |
//! | `ncs_id`              | INT32  | Yes      | NCS source ID                    |
//! | `availability_factor` | DOUBLE | Yes      | Dimensionless availability factor |
//!
//! ## Output ordering
//!
//! All parsers sort by `(stage_id, scenario_id, entity_id)` ascending.
//!
//! ## Validation
//!
//! Per-row constraints enforced by all parsers:
//!
//! - All four columns must be present with the correct types.
//! - Value columns must be finite (NaN and infinity are rejected).
//! - `scenario_id` must be >= 0 (0-based indexing).
//!
//! Deferred validations (not performed here):
//!
//! - Entity ID existence in registries — Layer 3.
//! - `stage_id` existence in the stages registry — Layer 3.
//! - Scenario count matching `stage.num_scenarios` — Layer 3/5.

use novomodelo_core::EntityId;
use std::path::Path;

use crate::LoadError;
use crate::parquet_helpers::{ParquetColumns, open_parquet_input};

pub use novomodelo_core::scenario::{ExternalLoadRow, ExternalNcsRow, ExternalScenarioRow};

static EXTERNAL_INFLOW_SCENARIOS_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["stage_id", "scenario_id", "hydro_id", "value_m3s"],
    retired: &[],
};

/// Parse `scenarios/external_inflow_scenarios.parquet` and return a sorted row table.
///
/// # Errors
///
/// | Condition                                            | Error variant              |
/// | ---------------------------------------------------- | -------------------------- |
/// | File not found or permission denied                  | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)             | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type                | [`LoadError::SchemaError`] |
/// | Unknown or retired column                            | [`LoadError::SchemaError`] |
/// | `value_m3s` not finite (NaN or infinity)             | [`LoadError::SchemaError`] |
/// | `scenario_id` < 0                                    | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::scenarios::parse_external_inflow_scenarios;
/// use std::path::Path;
///
/// let rows = parse_external_inflow_scenarios(
///     Path::new("scenarios/external_inflow_scenarios.parquet")
/// )
/// .expect("valid external inflow scenarios file");
/// println!("loaded {} external inflow scenario rows", rows.len());
/// ```
pub fn parse_external_inflow_scenarios(path: &Path) -> Result<Vec<ExternalScenarioRow>, LoadError> {
    let mut rows: Vec<ExternalScenarioRow> = Vec::new();

    for batch in open_parquet_input(path, &EXTERNAL_INFLOW_SCENARIOS_COLUMNS)? {
        let batch = batch?;

        let stage_id_col = batch.required_int32("stage_id")?;
        let scenario_id_col = batch.required_int32("scenario_id")?;
        let hydro_id_col = batch.required_int32("hydro_id")?;
        let value_m3s_col = batch.required_float64("value_m3s")?;

        let n = batch.num_rows();
        let base_idx = rows.len();
        rows.reserve(n);

        for i in 0..n {
            let row_idx = base_idx + i;

            let stage_id = stage_id_col.value(i);
            let scenario_id = scenario_id_col.value(i);
            let hydro_id = EntityId::from(hydro_id_col.value(i));
            let value_m3s = value_m3s_col.value(i);

            if stage_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_inflow_scenarios[{row_idx}].stage_id"),
                    message: format!("stage_id must be >= 0, got {stage_id}"),
                });
            }

            if scenario_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_inflow_scenarios[{row_idx}].scenario_id"),
                    message: format!("scenario_id must be >= 0 (0-based), got {scenario_id}"),
                });
            }

            if !value_m3s.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_inflow_scenarios[{row_idx}].value_m3s"),
                    message: format!("value_m3s must be finite, got {value_m3s}"),
                });
            }

            rows.push(ExternalScenarioRow {
                stage_id,
                scenario_id,
                hydro_id,
                value_m3s,
            });
        }
    }

    rows.sort_by(|a, b| {
        a.stage_id
            .cmp(&b.stage_id)
            .then_with(|| a.scenario_id.cmp(&b.scenario_id))
            .then_with(|| a.hydro_id.0.cmp(&b.hydro_id.0))
    });

    if let Some(window) = rows.windows(2).find(|w| {
        w[0].stage_id == w[1].stage_id
            && w[0].scenario_id == w[1].scenario_id
            && w[0].hydro_id == w[1].hydro_id
    }) {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: "external_inflow_scenarios".to_string(),
            message: format!(
                "duplicate row: stage_id={}, scenario_id={}, hydro_id={}",
                window[0].stage_id, window[0].scenario_id, window[0].hydro_id.0,
            ),
        });
    }

    Ok(rows)
}

static EXTERNAL_LOAD_SCENARIOS_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["stage_id", "scenario_id", "load_id", "value_mw"],
    retired: &[(
        "bus_id",
        "the load is now keyed by load_id. Reconvert the case with novomodelo-bridge 0.24.0.",
    )],
};

/// Parse `scenarios/external_load_scenarios.parquet` and return a sorted row table.
///
/// # Errors
///
/// | Condition                                            | Error variant              |
/// | ---------------------------------------------------- | -------------------------- |
/// | File not found or permission denied                  | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)             | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type                | [`LoadError::SchemaError`] |
/// | Unknown or retired column                            | [`LoadError::SchemaError`] |
/// | `value_mw` not finite (NaN or infinity)              | [`LoadError::SchemaError`] |
/// | `scenario_id` < 0                                    | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::scenarios::parse_external_load_scenarios;
/// use std::path::Path;
///
/// let rows = parse_external_load_scenarios(
///     Path::new("scenarios/external_load_scenarios.parquet")
/// )
/// .expect("valid external load scenarios file");
/// println!("loaded {} external load scenario rows", rows.len());
/// ```
pub fn parse_external_load_scenarios(path: &Path) -> Result<Vec<ExternalLoadRow>, LoadError> {
    let mut rows: Vec<ExternalLoadRow> = Vec::new();

    for batch in open_parquet_input(path, &EXTERNAL_LOAD_SCENARIOS_COLUMNS)? {
        let batch = batch?;

        let stage_id_col = batch.required_int32("stage_id")?;
        let scenario_id_col = batch.required_int32("scenario_id")?;
        let load_id_col = batch.required_int32("load_id")?;
        let value_mw_col = batch.required_float64("value_mw")?;

        let n = batch.num_rows();
        let base_idx = rows.len();
        rows.reserve(n);

        for i in 0..n {
            let row_idx = base_idx + i;

            let stage_id = stage_id_col.value(i);
            let scenario_id = scenario_id_col.value(i);
            let load_id = EntityId::from(load_id_col.value(i));
            let value_mw = value_mw_col.value(i);

            if stage_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_load_scenarios[{row_idx}].stage_id"),
                    message: format!("stage_id must be >= 0, got {stage_id}"),
                });
            }

            if scenario_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_load_scenarios[{row_idx}].scenario_id"),
                    message: format!("scenario_id must be >= 0 (0-based), got {scenario_id}"),
                });
            }

            if !value_mw.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_load_scenarios[{row_idx}].value_mw"),
                    message: format!("value_mw must be finite, got {value_mw}"),
                });
            }

            rows.push(ExternalLoadRow {
                stage_id,
                scenario_id,
                load_id,
                value_mw,
            });
        }
    }

    rows.sort_by(|a, b| {
        a.stage_id
            .cmp(&b.stage_id)
            .then_with(|| a.scenario_id.cmp(&b.scenario_id))
            .then_with(|| a.load_id.0.cmp(&b.load_id.0))
    });

    if let Some(window) = rows.windows(2).find(|w| {
        w[0].stage_id == w[1].stage_id
            && w[0].scenario_id == w[1].scenario_id
            && w[0].load_id == w[1].load_id
    }) {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: "external_load_scenarios".to_string(),
            message: format!(
                "duplicate row: stage_id={}, scenario_id={}, load_id={}",
                window[0].stage_id, window[0].scenario_id, window[0].load_id.0,
            ),
        });
    }

    Ok(rows)
}

static EXTERNAL_NCS_SCENARIOS_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["stage_id", "scenario_id", "ncs_id", "availability_factor"],
    retired: &[],
};

/// Parse `scenarios/external_ncs_scenarios.parquet` and return a sorted row table.
///
/// # Errors
///
/// | Condition                                            | Error variant              |
/// | ---------------------------------------------------- | -------------------------- |
/// | File not found or permission denied                  | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)             | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type                | [`LoadError::SchemaError`] |
/// | Unknown or retired column                            | [`LoadError::SchemaError`] |
/// | `value` not finite (NaN or infinity)                 | [`LoadError::SchemaError`] |
/// | `scenario_id` < 0                                    | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::scenarios::parse_external_ncs_scenarios;
/// use std::path::Path;
///
/// let rows = parse_external_ncs_scenarios(
///     Path::new("scenarios/external_ncs_scenarios.parquet")
/// )
/// .expect("valid external NCS scenarios file");
/// println!("loaded {} external NCS scenario rows", rows.len());
/// ```
pub fn parse_external_ncs_scenarios(path: &Path) -> Result<Vec<ExternalNcsRow>, LoadError> {
    let mut rows: Vec<ExternalNcsRow> = Vec::new();

    for batch in open_parquet_input(path, &EXTERNAL_NCS_SCENARIOS_COLUMNS)? {
        let batch = batch?;

        let stage_id_col = batch.required_int32("stage_id")?;
        let scenario_id_col = batch.required_int32("scenario_id")?;
        let ncs_id_col = batch.required_int32("ncs_id")?;
        let value_col = batch.required_float64("availability_factor")?;

        let n = batch.num_rows();
        let base_idx = rows.len();
        rows.reserve(n);

        for i in 0..n {
            let row_idx = base_idx + i;

            let stage_id = stage_id_col.value(i);
            let scenario_id = scenario_id_col.value(i);
            let ncs_id = EntityId::from(ncs_id_col.value(i));
            let value = value_col.value(i);

            if stage_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_ncs_scenarios[{row_idx}].stage_id"),
                    message: format!("stage_id must be >= 0, got {stage_id}"),
                });
            }

            if scenario_id < 0 {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_ncs_scenarios[{row_idx}].scenario_id"),
                    message: format!("scenario_id must be >= 0 (0-based), got {scenario_id}"),
                });
            }

            if !value.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("external_ncs_scenarios[{row_idx}].value"),
                    message: format!("value must be finite, got {value}"),
                });
            }

            rows.push(ExternalNcsRow {
                stage_id,
                scenario_id,
                ncs_id,
                value,
            });
        }
    }

    rows.sort_by(|a, b| {
        a.stage_id
            .cmp(&b.stage_id)
            .then_with(|| a.scenario_id.cmp(&b.scenario_id))
            .then_with(|| a.ncs_id.0.cmp(&b.ncs_id.0))
    });

    if let Some(window) = rows.windows(2).find(|w| {
        w[0].stage_id == w[1].stage_id
            && w[0].scenario_id == w[1].scenario_id
            && w[0].ncs_id == w[1].ncs_id
    }) {
        return Err(LoadError::SchemaError {
            path: path.to_path_buf(),
            field: "external_ncs_scenarios".to_string(),
            message: format!(
                "duplicate row: stage_id={}, scenario_id={}, ncs_id={}",
                window[0].stage_id, window[0].scenario_id, window[0].ncs_id.0,
            ),
        });
    }

    Ok(rows)
}

#[cfg(test)]
#[allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]
mod tests {
    use super::*;
    use crate::test_support::write_parquet;
    use arrow::array::{ArrayRef, Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    fn inflow_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("hydro_id", DataType::Int32, false),
            Field::new("value_m3s", DataType::Float64, false),
        ]))
    }

    fn make_inflow_batch(
        stage_ids: &[i32],
        scenario_ids: &[i32],
        hydro_ids: &[i32],
        values: &[f64],
    ) -> RecordBatch {
        RecordBatch::try_new(
            inflow_schema(),
            vec![
                Arc::new(Int32Array::from(stage_ids.to_vec())),
                Arc::new(Int32Array::from(scenario_ids.to_vec())),
                Arc::new(Int32Array::from(hydro_ids.to_vec())),
                Arc::new(Float64Array::from(values.to_vec())),
            ],
        )
        .expect("valid batch")
    }

    fn load_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("load_id", DataType::Int32, false),
            Field::new("value_mw", DataType::Float64, false),
        ]))
    }

    fn make_load_batch(
        stage_ids: &[i32],
        scenario_ids: &[i32],
        load_ids: &[i32],
        values: &[f64],
    ) -> RecordBatch {
        RecordBatch::try_new(
            load_schema(),
            vec![
                Arc::new(Int32Array::from(stage_ids.to_vec())),
                Arc::new(Int32Array::from(scenario_ids.to_vec())),
                Arc::new(Int32Array::from(load_ids.to_vec())),
                Arc::new(Float64Array::from(values.to_vec())),
            ],
        )
        .expect("valid batch")
    }

    fn parse_load_with_id_columns(id_columns: &[&str]) -> Result<Vec<ExternalLoadRow>, LoadError> {
        let mut fields = vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![0, 0])),
            Arc::new(Int32Array::from(vec![0, 0])),
        ];
        for name in id_columns {
            fields.push(Field::new(*name, DataType::Int32, false));
            columns.push(Arc::new(Int32Array::from(vec![3, 1])));
        }
        fields.push(Field::new("value_mw", DataType::Float64, false));
        columns.push(Arc::new(Float64Array::from(vec![500.0, 300.0])));
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let tmp = write_parquet(&batch);
        parse_external_load_scenarios(tmp.path())
    }

    fn ncs_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("ncs_id", DataType::Int32, false),
            Field::new("availability_factor", DataType::Float64, false),
        ]))
    }

    fn make_ncs_batch(
        stage_ids: &[i32],
        scenario_ids: &[i32],
        ncs_ids: &[i32],
        values: &[f64],
    ) -> RecordBatch {
        RecordBatch::try_new(
            ncs_schema(),
            vec![
                Arc::new(Int32Array::from(stage_ids.to_vec())),
                Arc::new(Int32Array::from(scenario_ids.to_vec())),
                Arc::new(Int32Array::from(ncs_ids.to_vec())),
                Arc::new(Float64Array::from(values.to_vec())),
            ],
        )
        .expect("valid batch")
    }

    #[test]
    fn test_parse_external_inflow_valid() {
        let batch = make_inflow_batch(
            &[1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0], // stage_id
            &[2, 0, 2, 0, 1, 1, 0, 0, 2, 2, 1, 1], // scenario_id
            &[2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1], // hydro_id
            &[
                120.0, 100.0, 110.0, 200.0, 105.0, 201.0, 205.0, 195.0, 115.0, 125.0, 210.0, 208.0,
            ],
        );
        let tmp = write_parquet(&batch);
        let rows = parse_external_inflow_scenarios(tmp.path()).unwrap();

        assert_eq!(rows.len(), 12);

        for w in rows.windows(2) {
            let a = &w[0];
            let b = &w[1];
            let cmp = a
                .stage_id
                .cmp(&b.stage_id)
                .then_with(|| a.scenario_id.cmp(&b.scenario_id))
                .then_with(|| a.hydro_id.0.cmp(&b.hydro_id.0));
            assert!(cmp != std::cmp::Ordering::Greater);
        }

        assert_eq!(rows[0].stage_id, 0);
        assert_eq!(rows[0].scenario_id, 0);
        assert_eq!(rows[0].hydro_id, EntityId::from(1));
        assert!((rows[0].value_m3s - 100.0).abs() < 1e-10);
    }

    #[test]
    fn test_parse_external_inflow_nan_rejected() {
        let batch = make_inflow_batch(&[0], &[0], &[1], &[f64::NAN]);
        let tmp = write_parquet(&batch);
        let err = parse_external_inflow_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("value_m3s"), "field: {field}");
                assert!(message.contains("finite"), "message: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_inflow_missing_hydro_id_column() {
        let schema_no_hydro = Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("value_m3s", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema_no_hydro,
            vec![
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Float64Array::from(vec![100.0_f64])),
            ],
        )
        .unwrap();
        let tmp = write_parquet(&batch);
        let err = parse_external_inflow_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("hydro_id"), "field: {field}");
                assert!(
                    message.contains("missing required column"),
                    "message: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_inflow_negative_scenario_id_rejected() {
        let batch = make_inflow_batch(&[0], &[-1], &[1], &[100.0]);
        let tmp = write_parquet(&batch);
        let err = parse_external_inflow_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("scenario_id"), "field: {field}");
                assert!(message.contains('0'), "message: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_inflow_empty_parquet_returns_empty_vec() {
        let batch = make_inflow_batch(&[], &[], &[], &[]);
        let tmp = write_parquet(&batch);
        let rows = parse_external_inflow_scenarios(tmp.path()).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn test_load_external_inflow_scenarios_none_returns_empty() {
        let result = super::super::load_external_inflow_scenarios(None).unwrap();
        assert!(result.is_empty(), "expected empty vec for None path");
    }

    #[test]
    fn test_parse_external_load_valid() {
        let batch = make_load_batch(
            &[0, 1, 0, 1], // stage_id
            &[1, 0, 0, 1], // scenario_id
            &[3, 2, 1, 2], // load_id
            &[500.0, 400.0, 300.0, 450.0],
        );
        let tmp = write_parquet(&batch);
        let rows = parse_external_load_scenarios(tmp.path()).unwrap();

        assert_eq!(rows.len(), 4);

        for w in rows.windows(2) {
            let a = &w[0];
            let b = &w[1];
            let cmp = a
                .stage_id
                .cmp(&b.stage_id)
                .then_with(|| a.scenario_id.cmp(&b.scenario_id))
                .then_with(|| a.load_id.0.cmp(&b.load_id.0));
            assert!(cmp != std::cmp::Ordering::Greater, "rows not sorted");
        }

        assert_eq!(rows[0].stage_id, 0);
        assert_eq!(rows[0].scenario_id, 0);
        assert_eq!(rows[0].load_id, EntityId::from(1));
        assert!((rows[0].value_mw - 300.0).abs() < 1e-10);
    }

    fn assert_bus_id_refused(result: Result<Vec<ExternalLoadRow>, LoadError>) {
        match result.unwrap_err() {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "bus_id");
                assert!(
                    message.contains("column \"bus_id\" is no longer read"),
                    "message: {message}"
                );
                assert!(
                    message.contains("novomodelo-bridge 0.24.0"),
                    "message: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_load_bus_id_column_refused_with_reconversion_instruction() {
        assert_bus_id_refused(parse_load_with_id_columns(&["bus_id"]));
    }

    #[test]
    fn test_parse_external_load_bus_id_beside_load_id_refused() {
        assert_bus_id_refused(parse_load_with_id_columns(&["load_id", "bus_id"]));
    }

    #[test]
    fn test_parse_external_load_missing_load_id_column() {
        match parse_load_with_id_columns(&[]).unwrap_err() {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "load_id");
                assert!(
                    message.contains("missing required column"),
                    "message: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_load_nonfinite_value_rejected() {
        let batch = make_load_batch(&[0], &[0], &[1], &[f64::NAN]);
        let tmp = write_parquet(&batch);
        let err = parse_external_load_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("value_mw"), "field: {field}");
                assert!(message.contains("finite"), "message: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_load_external_load_scenarios_none_returns_empty() {
        let result = super::super::load_external_load_scenarios(None).unwrap();
        assert!(result.is_empty(), "expected empty vec for None path");
    }

    #[test]
    fn test_parse_external_ncs_valid() {
        let batch = make_ncs_batch(
            &[0, 1, 0, 1], // stage_id
            &[1, 0, 0, 1], // scenario_id
            &[2, 1, 3, 1], // ncs_id
            &[0.9, 0.8, 0.7, 0.85],
        );
        let tmp = write_parquet(&batch);
        let rows = parse_external_ncs_scenarios(tmp.path()).unwrap();

        assert_eq!(rows.len(), 4);

        for w in rows.windows(2) {
            let a = &w[0];
            let b = &w[1];
            let cmp = a
                .stage_id
                .cmp(&b.stage_id)
                .then_with(|| a.scenario_id.cmp(&b.scenario_id))
                .then_with(|| a.ncs_id.0.cmp(&b.ncs_id.0));
            assert!(cmp != std::cmp::Ordering::Greater, "rows not sorted");
        }

        assert_eq!(rows[0].stage_id, 0);
        assert_eq!(rows[0].scenario_id, 0);
        assert_eq!(rows[0].ncs_id, EntityId::from(3));
        assert!((rows[0].value - 0.7).abs() < 1e-10);
    }

    #[test]
    fn test_parse_external_ncs_negative_scenario_id_rejected() {
        let batch = make_ncs_batch(&[0], &[-1], &[1], &[0.5]);
        let tmp = write_parquet(&batch);
        let err = parse_external_ncs_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("scenario_id"), "field: {field}");
                assert!(message.contains('0'), "message: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_parse_external_ncs_infinity_value_rejected() {
        let batch = make_ncs_batch(&[0], &[0], &[1], &[f64::INFINITY]);
        let tmp = write_parquet(&batch);
        let err = parse_external_ncs_scenarios(tmp.path()).unwrap_err();

        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert!(field.contains("value"), "field: {field}");
                assert!(message.contains("finite"), "message: {message}");
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }

    #[test]
    fn test_load_external_ncs_scenarios_none_returns_empty() {
        let result = super::super::load_external_ncs_scenarios(None).unwrap();
        assert!(result.is_empty(), "expected empty vec for None path");
    }

    /// Missing value column -> error names the `availability_factor` spelling.
    #[test]
    fn test_parse_external_ncs_missing_value_column_errors_naming_availability_factor() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("ncs_id", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Int32Array::from(vec![1_i32])),
            ],
        )
        .unwrap();
        let tmp = write_parquet(&batch);
        let err = parse_external_ncs_scenarios(tmp.path()).unwrap_err();
        match &err {
            LoadError::SchemaError { field, message, .. } => {
                assert_eq!(field, "availability_factor", "field: {field}");
                assert!(
                    message.contains("availability_factor"),
                    "message: {message}"
                );
            }
            other => panic!("expected SchemaError, got: {other:?}"),
        }
    }
}
