//! Parsing for `system/load_block_factors.parquet` — the per-block scaling
//! profile of each declared load at each stage.
//!
//! ## Parquet schema
//!
//! | Column     | Type   | Required | Description             |
//! | ---------- | ------ | -------- | ----------------------- |
//! | `load_id`  | INT32  | Yes      | Load ID                 |
//! | `stage_id` | INT32  | Yes      | Stage ID                |
//! | `block_id` | INT32  | Yes      | Block ID (0-based)      |
//! | `factor`   | DOUBLE | Yes      | Block scaling factor    |
//!
//! Rows are grouped into one [`LoadFactorEntry`] per `(load_id, stage_id)`
//! pair. Load-ID existence is deferred to Layer 3 referential validation;
//! block-id membership to Layer 5.

use novomodelo_core::EntityId;
use std::collections::BTreeMap;
use std::path::Path;

use crate::LoadError;
use crate::parquet_helpers::{ParquetColumns, open_parquet_input};

/// A single block factor entry from `system/load_block_factors.parquet`.
///
/// # Examples
///
/// ```
/// use novomodelo_io::scenarios::BlockFactor;
///
/// let bf = BlockFactor { block_id: 0, factor: 0.85 };
/// assert_eq!(bf.block_id, 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct BlockFactor {
    /// Block identifier (0-based).
    pub block_id: i32,
    /// Scaling factor applied to the stochastic load realization. Must be > 0.0.
    pub factor: f64,
}

/// One per-block load scaling entry, read from
/// `system/load_block_factors.parquet`.
///
/// One entry per `(load_id, stage_id)` pair.
///
/// # Examples
///
/// ```
/// use novomodelo_io::scenarios::{BlockFactor, LoadFactorEntry};
/// use novomodelo_core::EntityId;
///
/// let entry = LoadFactorEntry {
///     load_id: EntityId::from(0),
///     stage_id: 0,
///     block_factors: vec![
///         BlockFactor { block_id: 0, factor: 0.85 },
///         BlockFactor { block_id: 1, factor: 1.0 },
///         BlockFactor { block_id: 2, factor: 1.15 },
///     ],
/// };
/// assert_eq!(entry.load_id, EntityId::from(0));
/// assert_eq!(entry.block_factors.len(), 3);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LoadFactorEntry {
    /// Load this entry applies to.
    pub load_id: EntityId,
    /// Stage this entry applies to.
    pub stage_id: i32,
    /// Per-block scaling factors sorted by `block_id` ascending.
    pub block_factors: Vec<BlockFactor>,
}

static LOAD_BLOCK_FACTORS_COLUMNS: ParquetColumns = ParquetColumns {
    known: &["load_id", "stage_id", "block_id", "factor"],
    retired: &[],
};

/// Parse `system/load_block_factors.parquet` into one entry per
/// `(load_id, stage_id)`, sorted by that key, each entry's `block_factors`
/// sorted by `block_id`.
///
/// # Errors
///
/// | Condition                                     | Error variant              |
/// |---------------------------------------------- |--------------------------- |
/// | File not found or permission denied           | [`LoadError::IoError`]     |
/// | Malformed Parquet (corrupt header, etc.)      | [`LoadError::ParseError`]  |
/// | Required column missing or wrong type         | [`LoadError::SchemaError`] |
/// | Unknown column                                | [`LoadError::SchemaError`] |
/// | `factor` is NaN or infinite                   | [`LoadError::SchemaError`] |
///
/// # Examples
///
/// ```no_run
/// use novomodelo_io::scenarios::parse_load_block_factors;
/// use std::path::Path;
///
/// let entries = parse_load_block_factors(Path::new("system/load_block_factors.parquet"))
///     .expect("valid load block factors file");
/// println!("loaded {} load factor entries", entries.len());
/// ```
pub fn parse_load_block_factors(path: &Path) -> Result<Vec<LoadFactorEntry>, LoadError> {
    let mut groups: BTreeMap<(i32, i32), Vec<BlockFactor>> = BTreeMap::new();
    let mut row_idx = 0_usize;

    for batch in open_parquet_input(path, &LOAD_BLOCK_FACTORS_COLUMNS)? {
        let batch = batch?;

        let load_id_col = batch.required_int32("load_id")?;
        let stage_id_col = batch.required_int32("stage_id")?;
        let block_id_col = batch.required_int32("block_id")?;
        let factor_col = batch.required_float64("factor")?;

        for i in 0..batch.num_rows() {
            let factor = factor_col.value(i);

            if !factor.is_finite() {
                return Err(LoadError::SchemaError {
                    path: path.to_path_buf(),
                    field: format!("load_block_factors[{row_idx}].factor"),
                    message: format!("factor must be finite, got {factor}"),
                });
            }

            groups
                .entry((load_id_col.value(i), stage_id_col.value(i)))
                .or_default()
                .push(BlockFactor {
                    block_id: block_id_col.value(i),
                    factor,
                });
            row_idx += 1;
        }
    }

    Ok(groups
        .into_iter()
        .map(|((load_id, stage_id), mut block_factors)| {
            block_factors.sort_by_key(|bf| bf.block_id);
            LoadFactorEntry {
                load_id: EntityId::from(load_id),
                stage_id,
                block_factors,
            }
        })
        .collect())
}

// ── Test fixtures ─────────────────────────────────────────────────────────────

#[cfg(test)]
pub(crate) mod fixtures {
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;

    /// A `system/load_block_factors.parquet` record batch: `load_id`,
    /// `stage_id`, `block_id`, `factor`.
    ///
    /// # Panics
    ///
    /// If the four slices do not share one length — a defect in the calling
    /// test.
    #[allow(clippy::expect_used)]
    // Rationale: the arrays come from the caller's own slices, so a `try_new`
    // failure means they have mismatched lengths — a defect in the calling test.
    pub(crate) fn make_load_block_factors_batch(
        load_ids: &[i32],
        stage_ids: &[i32],
        block_ids: &[i32],
        factors: &[f64],
    ) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("load_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, false),
            Field::new("factor", DataType::Float64, false),
        ]));
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(load_ids.to_vec())),
                Arc::new(Int32Array::from(stage_ids.to_vec())),
                Arc::new(Int32Array::from(block_ids.to_vec())),
                Arc::new(Float64Array::from(factors.to_vec())),
            ],
        )
        .expect("caller's slices share one length")
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::doc_markdown, clippy::expect_used, clippy::panic)]
mod tests {
    use super::fixtures::make_load_block_factors_batch;
    use super::*;
    use crate::test_support::write_parquet_at;
    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use std::sync::Arc;
    use tempfile::TempDir;

    const RELATIVE: &str = "system/load_block_factors.parquet";

    /// Write `batch` to `system/load_block_factors.parquet` in a fresh deck and parse it.
    fn parse_in_deck(batch: &RecordBatch) -> Result<Vec<LoadFactorEntry>, LoadError> {
        let dir = TempDir::new().expect("tempdir");
        write_parquet_at(dir.path(), RELATIVE, batch);
        parse_load_block_factors(&dir.path().join(RELATIVE))
    }

    /// The error is a `SchemaError` naming the profile file and `field_substr`.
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
    fn shuffled_parquet_rows_group_into_sorted_entries() {
        let entry = |load_id: i32, stage_id: i32, factors: [(i32, f64); 2]| LoadFactorEntry {
            load_id: EntityId::from(load_id),
            stage_id,
            block_factors: factors
                .iter()
                .map(|&(block_id, factor)| BlockFactor { block_id, factor })
                .collect(),
        };
        let expected = vec![
            entry(1, 0, [(0, 0.85), (1, 1.15)]),
            entry(1, 1, [(0, 0.8), (1, 1.2)]),
            entry(2, 0, [(0, 0.9), (1, 1.1)]),
        ];

        let batch = make_load_block_factors_batch(
            &[1, 2, 1, 2, 1, 1],
            &[1, 0, 0, 0, 1, 0],
            &[1, 0, 1, 1, 0, 0],
            &[1.2, 0.9, 1.15, 1.1, 0.8, 0.85],
        );
        let from_parquet = parse_in_deck(&batch).expect("valid Parquet profile");

        assert_eq!(from_parquet, expected);
    }

    #[test]
    fn entries_come_out_sorted_by_load_then_stage_with_blocks_sorted() {
        let batch = make_load_block_factors_batch(
            &[3, 1, 1, 1],
            &[0, 1, 0, 0],
            &[0, 0, 1, 0],
            &[1.0, 0.9, 1.1, 0.8],
        );
        let entries = parse_in_deck(&batch).expect("valid profile parses");

        let shape: Vec<(i32, i32, Vec<i32>)> = entries
            .iter()
            .map(|e| {
                (
                    e.load_id.0,
                    e.stage_id,
                    e.block_factors.iter().map(|bf| bf.block_id).collect(),
                )
            })
            .collect();
        assert_eq!(
            shape,
            vec![(1, 0, vec![0, 1]), (1, 1, vec![0]), (3, 0, vec![0]),]
        );
    }

    #[test]
    fn empty_file_returns_no_entries() {
        let batch = make_load_block_factors_batch(&[], &[], &[], &[]);
        assert!(
            parse_in_deck(&batch)
                .expect("empty profile parses")
                .is_empty()
        );
    }

    #[test]
    fn nan_factor_is_rejected_naming_the_file() {
        let batch = make_load_block_factors_batch(&[1, 1], &[0, 0], &[0, 1], &[1.0, f64::NAN]);
        let err = parse_in_deck(&batch).expect_err("NaN factor must be rejected");
        assert_schema_error(&err, "load_block_factors[1].factor");
    }

    #[test]
    fn infinite_factor_is_rejected() {
        let batch = make_load_block_factors_batch(&[1], &[0], &[0], &[f64::INFINITY]);
        let err = parse_in_deck(&batch).expect_err("infinite factor must be rejected");
        assert_schema_error(&err, "load_block_factors[0].factor");
    }

    #[test]
    fn missing_block_id_column_is_rejected() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("load_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("factor", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Float64Array::from(vec![1.0])),
            ],
        )
        .expect("single-row arrays share one length");
        let err = parse_in_deck(&batch).expect_err("missing block_id must be rejected");
        assert_schema_error(&err, "block_id");
    }

    #[test]
    fn legacy_bus_id_column_is_rejected_as_unknown() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("load_id", DataType::Int32, false),
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, false),
            Field::new("factor", DataType::Float64, false),
            Field::new("bus_id", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![1_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Int32Array::from(vec![0_i32])),
                Arc::new(Float64Array::from(vec![1.0])),
                Arc::new(Int32Array::from(vec![1_i32])),
            ],
        )
        .expect("single-row arrays share one length");
        let err = parse_in_deck(&batch).expect_err("unknown column must be rejected");
        assert_schema_error(&err, "bus_id");
    }
}
