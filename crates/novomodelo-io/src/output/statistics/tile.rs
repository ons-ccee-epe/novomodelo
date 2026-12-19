//! Column tiles: the measures of a family read K columns at a time over every row
//! and every used scenario, under a fixed working-set bound.

use std::fs::File;
use std::ops::Range;

use arrow::array::AsArray;
use arrow::datatypes::Float64Type;

use super::StatisticsError;
use super::keys::{FamilyLayout, projected_reader};
use super::scenarios::parquet_error;

/// Bytes the whole working set of a family's statistics step may hold.
pub(crate) const WORKING_SET_BOUND_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Columns per tile: what the bound leaves after the fixed bytes, at least one,
/// and unbounded when a column costs nothing.
pub(crate) fn tile_width(bound: usize, fixed_bytes: usize, per_column_bytes: usize) -> usize {
    bound
        .saturating_sub(fixed_bytes)
        .checked_div(per_column_bytes)
        .unwrap_or(usize::MAX)
        .max(1)
}

/// How the engine picks the tile width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TileWidth {
    FromBound,
    #[cfg(test)]
    Fixed(usize),
}

/// Contiguous ranges over the measure positions of a [`FamilyLayout`], in raw
/// order, each `width` long except the last.
pub(crate) fn plan_tiles(measure_count: usize, width: usize) -> Vec<Range<usize>> {
    let width = width.max(1);
    (0..measure_count)
        .step_by(width)
        .map(|start| start..start.saturating_add(width).min(measure_count))
        .collect()
}

/// The values of a tile, laid out `values[(c * rows + r) * scenarios + s]` for
/// tile column `c`, raw row `r` and scenario position `s`, with NaN for null.
#[derive(Debug, Default)]
pub(crate) struct Tile {
    pub(crate) columns: Range<usize>,
    pub(crate) rows: usize,
    pub(crate) scenarios: usize,
    pub(crate) values: Vec<f64>,
}

/// Reads the measures at positions `columns` of every used scenario into `tile`,
/// opening and closing each scenario's file and reusing its cached footer.
///
/// # Errors
///
/// `Io` or `Parquet` when a file cannot be opened or decoded, `NonFiniteValue`
/// for a NaN or infinite raw value, `UnexpectedSchema` for a measure column that
/// is not Float64, and `RowCountMismatch` when a file decodes another row count
/// than the layout's.
pub(crate) fn read_tile(
    layout: &FamilyLayout,
    columns: Range<usize>,
    tile: &mut Tile,
) -> Result<(), StatisticsError> {
    let rows = layout.rows;
    let scenarios = layout.files.len();
    let indices = &layout.measures[columns.clone()];
    tile.values
        .resize(columns.len() * rows * scenarios, f64::NAN);
    tile.columns = columns;
    tile.rows = rows;
    tile.scenarios = scenarios;

    let sources = layout
        .files
        .iter()
        .zip(&layout.footers)
        .zip(&layout.scenario_ids);
    for (s, ((path, footer), &scenario_id)) in sources.enumerate() {
        let file = File::open(path).map_err(|source| StatisticsError::Io {
            path: path.clone(),
            source,
        })?;
        let reader = projected_reader(file, footer, indices, path)?;
        let row_count_mismatch = |found| StatisticsError::RowCountMismatch {
            path: path.clone(),
            expected: rows,
            found,
        };
        let mut offset = 0;
        for batch in reader {
            let batch = batch.map_err(|e| parquet_error(path, &e))?;
            let end = offset + batch.num_rows();
            if end > rows {
                return Err(row_count_mismatch(end));
            }
            // The projection keeps file order, which is the raw order of `measures`.
            for (c, (field, array)) in batch
                .schema_ref()
                .fields()
                .iter()
                .zip(batch.columns())
                .enumerate()
            {
                let array = array.as_primitive_opt::<Float64Type>().ok_or_else(|| {
                    StatisticsError::UnexpectedSchema {
                        path: path.clone(),
                        message: format!("column {} is not Float64", field.name()),
                    }
                })?;
                let first = c * rows + offset;
                for (r, value) in array.iter().enumerate() {
                    tile.values[(first + r) * scenarios + s] = match value {
                        None => f64::NAN,
                        Some(value) if value.is_finite() => value,
                        Some(_) => {
                            return Err(StatisticsError::NonFiniteValue {
                                path: path.clone(),
                                column: field.name().clone(),
                                scenario_id,
                            });
                        }
                    };
                }
            }
            offset = end;
        }
        if offset != rows {
            return Err(row_count_mismatch(offset));
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use tempfile::TempDir;

    use super::{Tile, plan_tiles, read_tile, tile_width};
    use crate::output::simulation_writer::simulation_family_file;
    use crate::output::statistics::keys::{FamilyLayout, verify_family};
    use crate::output::statistics::scenarios::{RawTree, resolve_scenario_set};
    use crate::output::statistics::{FamilyStatistics, STATISTICS_FAMILIES, StatisticsError};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree};

    /// Past the reader's 1024-row batches, so a tile spans several batches.
    const STAGES: i32 = 200;

    fn family(subpath: &str) -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered")
    }

    /// A batch with the given key columns, `measure(column, row)` in every Float64
    /// column, and a null or a zero in every other column.
    fn family_batch(
        subpath: &str,
        keys: &[(&str, ArrayRef)],
        measure: impl Fn(&str, usize) -> Option<f64>,
    ) -> RecordBatch {
        let schema = Arc::new((family(subpath).schema)());
        let rows = keys.first().map_or(0, |(_, column)| column.len());
        let columns = schema
            .fields()
            .iter()
            .map(|field| {
                if let Some((_, column)) = keys.iter().find(|(name, _)| name == field.name()) {
                    return Arc::clone(column);
                }
                match (field.data_type(), field.is_nullable()) {
                    (DataType::Float64, _) => Arc::new(
                        (0..rows)
                            .map(|row| measure(field.name(), row))
                            .collect::<Float64Array>(),
                    ) as ArrayRef,
                    (other, false) => cast(&Int32Array::from(vec![0; rows]), other)
                        .expect("a zero casts to every non-nullable column type"),
                    (other, true) => new_null_array(other, rows),
                }
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("the columns match the registry schema")
    }

    fn hydros_batch(measure: impl Fn(&str, usize) -> Option<f64>) -> RecordBatch {
        let rows: Vec<(i32, Option<i32>, i32)> = (0..STAGES)
            .flat_map(|stage| {
                [1, 2].into_iter().flat_map(move |hydro| {
                    [None, Some(0), Some(1)]
                        .into_iter()
                        .map(move |block| (stage, block, hydro))
                })
            })
            .collect();
        family_batch(
            "hydros",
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
            measure,
        )
    }

    fn thermals_batch() -> RecordBatch {
        family_batch(
            "thermals",
            &[
                ("stage_id", Arc::new(Int32Array::from(vec![0]))),
                ("block_id", Arc::new(Int32Array::from(vec![None]))),
                ("thermal_id", Arc::new(Int32Array::from(vec![1]))),
            ],
            |_, _| Some(1.0),
        )
    }

    fn hydros_layout(dir: &TempDir) -> FamilyLayout {
        let (set, _) =
            resolve_scenario_set(dir.path(), RawTree::Simulation).expect("the summary resolves");
        verify_family(dir.path(), RawTree::Simulation, &set, family("hydros"))
            .expect("the scenarios agree")
    }

    #[test]
    fn the_tile_width_follows_the_working_set_bound() {
        assert_eq!(tile_width(1000, 200, 100), 8);
        assert_eq!(tile_width(1000, 1200, 100), 1);
        assert_eq!(tile_width(1000, 200, 0), usize::MAX);
    }

    #[test]
    fn every_measure_is_in_exactly_one_tile() {
        for width in [1, 2, 5, usize::MAX] {
            let tiles = plan_tiles(5, width);
            let covered: Vec<usize> = tiles.iter().flat_map(Clone::clone).collect();
            assert_eq!(covered, [0, 1, 2, 3, 4], "width {width}");
            let (last, full) = tiles.split_last().expect("at least one tile");
            assert!(full.iter().all(|tile| tile.len() == width), "width {width}");
            assert!(!last.is_empty() && last.len() <= width, "width {width}");
        }
        assert_eq!(plan_tiles(5, 2), [0..2, 2..4, 4..5]);
    }

    #[test]
    fn a_tile_holds_every_row_of_every_scenario_in_column_row_scenario_order() {
        let dir = TempDir::new().expect("temp dir");
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        builder.write_summary(&[(0, None, 1.0), (1, None, 1.0), (2, None, 1.0)]);
        let measure_names = hydros_measures();
        let null_at = (2, 1100, 1);
        let raw = |m: usize, r: usize, s: usize| {
            ((m, r, s) != null_at).then(|| {
                f64::from(u32::try_from(m * 1_000_000 + r * 10 + s).expect("a small value"))
            })
        };
        for s in 0..3 {
            let batch = hydros_batch(|name, r| {
                let m = measure_names.iter().position(|n| n == name).unwrap_or(9);
                raw(m, r, s)
            });
            builder.write_family("hydros", i32::try_from(s).expect("small id"), &batch);
        }
        let mut layout = hydros_layout(&dir);
        layout.measures.truncate(3);

        let mut tile = Tile::default();
        read_tile(&layout, 1..3, &mut tile).expect("the tile reads");

        let rows = layout.rows;
        assert!(rows > 1024);
        assert_eq!(
            (tile.columns.clone(), tile.rows, tile.scenarios),
            (1..3, rows, 3)
        );
        let expected: Vec<Option<f64>> = (0..2)
            .flat_map(|c| (0..rows).flat_map(move |r| (0..3).map(move |s| raw(1 + c, r, s))))
            .collect();
        let found: Vec<Option<f64>> = tile
            .values
            .iter()
            .map(|&v| (!v.is_nan()).then_some(v))
            .collect();
        assert_eq!(found, expected);
        assert!(tile.values[(rows + 1100) * 3 + 1].is_nan());
    }

    /// The first three rule columns of `hydros`, in raw order.
    fn hydros_measures() -> Vec<String> {
        let rules = family("hydros").rules;
        (family("hydros").schema)()
            .fields()
            .iter()
            .filter(|f| rules.iter().any(|rule| rule.column == f.name()))
            .map(|f| f.name().clone())
            .take(3)
            .collect()
    }

    #[test]
    fn a_non_finite_raw_value_names_its_file_column_and_scenario() {
        let dir = TempDir::new().expect("temp dir");
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        builder.write_summary(&[
            (0, None, 1.0),
            (1, None, 1.0),
            (2, None, 1.0),
            (3, None, 1.0),
        ]);
        for id in 0..4 {
            let batch = hydros_batch(|name, r| {
                Some(if id == 3 && name == "spillage_m3s" && r == 7 {
                    f64::INFINITY
                } else {
                    1.0
                })
            });
            builder.write_family("hydros", id, &batch);
        }
        for id in [0, 1, 3] {
            builder.write_family("thermals", id, &thermals_batch());
        }
        let layout = hydros_layout(&dir);
        assert_eq!(layout.scenario_ids, [0, 1, 3]);

        let mut tile = Tile::default();
        let err = read_tile(&layout, 0..layout.measures.len(), &mut tile).err();

        let file = simulation_family_file(dir.path(), "hydros", 3);
        assert!(
            matches!(&err, Some(StatisticsError::NonFiniteValue { path, column, scenario_id: 3 })
                if *path == file && column == "spillage_m3s"),
            "{err:?}"
        );
    }
}
