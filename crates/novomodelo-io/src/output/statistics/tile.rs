//! Tiles: the measures of a family read K columns at a time over a run of raw rows
//! of every used scenario, under a fixed working-set bound.

use std::fs::File;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::{panic, thread};

use arrow::array::AsArray;
use arrow::datatypes::Float64Type;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, RowSelection, RowSelector};

use super::StatisticsError;
use super::error::NonFiniteTally;
use super::keys::{FamilyLayout, projected_reader};
use super::scenarios::parquet_error;

/// Bytes the whole working set of a family's statistics step may hold.
pub(crate) const WORKING_SET_BOUND_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// The inputs of [`tile_shape`] for one pass over a family: the bytes held whatever
/// the tile, the bytes of one tile column over every raw row, and the raw rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkingSet {
    pub(crate) fixed_bytes: usize,
    pub(crate) per_column_bytes: usize,
    pub(crate) raw_rows: usize,
}

impl WorkingSet {
    pub(crate) fn per_row_column_bytes(&self) -> usize {
        self.per_column_bytes.div_ceil(self.raw_rows.max(1))
    }
}

/// (raw rows, columns) per tile: every raw row and the columns the bound leaves
/// after the fixed bytes while one column of every row fits, unbounded columns when
/// a column costs nothing; otherwise one column and the raw rows that fit, at least one.
pub(crate) fn tile_shape(bound: usize, set: WorkingSet) -> (usize, usize) {
    let free = bound.saturating_sub(set.fixed_bytes);
    if set.per_column_bytes <= free {
        let columns = free
            .checked_div(set.per_column_bytes)
            .unwrap_or(usize::MAX)
            .max(1);
        (set.raw_rows, columns)
    } else {
        ((free / set.per_row_column_bytes()).max(1), 1)
    }
}

/// How the engine picks the tile shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TileShape {
    FromBound,
    #[cfg(test)]
    Fixed {
        rows: usize,
        columns: usize,
    },
}

/// Consecutive pieces of `positions`, measure positions of a [`FamilyLayout`], each
/// `width` long except the last, in list order.
pub(crate) fn plan_tiles(positions: &[usize], width: usize) -> Vec<Vec<usize>> {
    positions
        .chunks(width.max(1))
        .map(<[usize]>::to_vec)
        .collect()
}

/// The values of a tile, laid out `values[(s * columns + c) * rows + r]` for
/// scenario position `s`, tile column `c` and tile row `r`, with NaN for null.
/// `slot[raw]` is the tile row of raw row `raw`, valid for the rows of the last read.
#[derive(Debug, Default)]
pub(crate) struct Tile {
    pub(crate) columns: Vec<usize>,
    pub(crate) rows: usize,
    pub(crate) scenarios: usize,
    pub(crate) values: Vec<f64>,
    pub(crate) slot: Vec<u32>,
}

impl Tile {
    /// The value of raw row `raw` in tile column `c` for scenario position `s`.
    pub(crate) fn value(&self, c: usize, raw: usize, s: usize) -> f64 {
        self.values[(s * self.columns.len() + c) * self.rows + self.slot[raw] as usize]
    }
}

/// Selects `rows`, ascending, of a file of `total` rows, one selector per run.
fn row_selection(rows: &[usize], total: usize) -> RowSelection {
    let mut next = 0;
    let mut selectors = Vec::new();
    for run in rows.chunk_by(|a, b| a + 1 == *b) {
        selectors.push(RowSelector::skip(run[0] - next));
        selectors.push(RowSelector::select(run.len()));
        next = run[0] + run.len();
    }
    selectors.push(RowSelector::skip(total - next));
    selectors.into_iter().collect()
}

/// The tally of one worker's scenarios, or the error of the first of them to fail.
type WorkerRead = Result<NonFiniteTally, StatisticsError>;

/// Reads the measures at positions `columns`, ascending, of the raw rows `rows`,
/// strictly ascending, of every used scenario into `tile`, the `i`-th row of `rows`
/// at tile row `i`, opening and closing each scenario's file and reusing its cached
/// footer. Up to `threads` scoped workers each decode a contiguous run of scenario
/// positions into those scenarios' slices of the tile.
///
/// # Errors
///
/// `Io` or `Parquet` when a file cannot be opened or decoded, `UnexpectedSchema` for a measure column that
/// is not Float64, and `RowCountMismatch` when a file decodes another row count
/// than `rows` holds; the error of the lowest failing scenario position, whatever
/// `threads` is.
///
/// A NaN or infinite raw value is stored as NaN and, when `tally` is given, counted in
/// it at (measure position, scenario position).
pub(crate) fn read_tile(
    layout: &FamilyLayout,
    rows: &[usize],
    columns: &[usize],
    threads: NonZeroUsize,
    tile: &mut Tile,
    tally: Option<&mut NonFiniteTally>,
) -> Result<(), StatisticsError> {
    debug_assert!(rows.is_sorted_by(|a, b| a < b) && rows.last().is_none_or(|&r| r < layout.rows));
    let scenarios = layout.files.len();
    let indices: Vec<usize> = columns.iter().map(|&m| layout.measures[m]).collect();
    tile.values
        .resize(columns.len() * rows.len() * scenarios, f64::NAN);
    tile.columns.clear();
    tile.columns.extend_from_slice(columns);
    tile.rows = rows.len();
    tile.scenarios = scenarios;
    tile.slot.resize(layout.rows, u32::MAX);
    for (i, &raw) in (0..).zip(rows) {
        tile.slot[raw] = i;
    }
    let selection = (rows.len() < layout.rows).then(|| row_selection(rows, layout.rows));
    let part = columns.len() * rows.len();
    let workers = threads.get().min(scenarios);
    let per = scenarios.div_ceil(workers.max(1));
    let counting = tally.is_some();
    let decode = Decode {
        indices: &indices,
        selection: selection.as_ref(),
        columns,
        rows: rows.len(),
    };

    let joined: Vec<thread::Result<WorkerRead>> = thread::scope(|scope| {
        let mut rest = tile.values.as_mut_slice();
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let positions = w * per..((w + 1) * per).min(scenarios);
                let (values, tail) = std::mem::take(&mut rest).split_at_mut(positions.len() * part);
                rest = tail;
                let decode = &decode;
                scope.spawn(move || {
                    let mut tally = NonFiniteTally::new();
                    for (i, s) in positions.enumerate() {
                        decode.scenario(
                            &layout.files[s],
                            &layout.footers[s],
                            s,
                            &mut values[i * part..(i + 1) * part],
                            counting.then_some(&mut tally),
                        )?;
                    }
                    Ok(tally)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(thread::ScopedJoinHandle::join)
            .collect()
    });
    let reads: Vec<WorkerRead> = joined
        .into_iter()
        .map(|joined| joined.unwrap_or_else(|payload| panic::resume_unwind(payload)))
        .collect();
    let tallies = reads.into_iter().collect::<Result<Vec<_>, _>>()?;
    if let Some(tally) = tally {
        for (key, count) in tallies.into_iter().flatten() {
            *tally.entry(key).or_default() += count;
        }
    }
    Ok(())
}

/// What every scenario of one tile read shares.
struct Decode<'a> {
    indices: &'a [usize],
    selection: Option<&'a RowSelection>,
    columns: &'a [usize],
    rows: usize,
}

impl Decode<'_> {
    /// Decodes scenario position `s` into `values`, its slice of the tile, laid out
    /// `values[c * rows + r]`.
    fn scenario(
        &self,
        path: &PathBuf,
        footer: &ArrowReaderMetadata,
        s: usize,
        values: &mut [f64],
        mut tally: Option<&mut NonFiniteTally>,
    ) -> Result<(), StatisticsError> {
        let tile_rows = self.rows;
        let file = File::open(path).map_err(|source| StatisticsError::Io {
            path: path.clone(),
            source,
        })?;
        let reader = projected_reader(file, footer, self.indices, self.selection.cloned(), path)?;
        let row_count_mismatch = |found| StatisticsError::RowCountMismatch {
            path: path.clone(),
            expected: tile_rows,
            found,
        };
        let mut offset = 0;
        for batch in reader {
            let batch = batch.map_err(|e| parquet_error(path, &e))?;
            let end = offset + batch.num_rows();
            if end > tile_rows {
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
                let first = c * tile_rows + offset;
                for (slot, value) in values[first..first + array.len()].iter_mut().zip(array) {
                    *slot = match value {
                        None => f64::NAN,
                        Some(value) if value.is_finite() => value,
                        Some(_) => {
                            if let Some(tally) = tally.as_deref_mut() {
                                *tally.entry((self.columns[c], s)).or_default() += 1;
                            }
                            f64::NAN
                        }
                    };
                }
            }
            offset = end;
        }
        if offset != tile_rows {
            return Err(row_count_mismatch(offset));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float64Array, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::DataType;
    use arrow::record_batch::RecordBatch;
    use tempfile::TempDir;

    use super::{Tile, WorkingSet, plan_tiles, read_tile, tile_shape};
    use crate::output::statistics::error::NonFiniteTally;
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

    fn hydros_layout(dir: &TempDir) -> FamilyLayout {
        let set =
            resolve_scenario_set(dir.path(), RawTree::Simulation).expect("the summary resolves");
        verify_family(dir.path(), RawTree::Simulation, &set, family("hydros"))
            .expect("the scenarios agree")
    }

    #[test]
    fn a_tile_shape_splits_rows_only_when_one_column_of_every_row_does_not_fit() {
        let set = |fixed_bytes, per_column_bytes| WorkingSet {
            fixed_bytes,
            per_column_bytes,
            raw_rows: 10,
        };
        assert_eq!(tile_shape(1000, set(200, 100)), (10, 8));
        assert_eq!(tile_shape(1000, set(200, 800)), (10, 1));
        assert_eq!(tile_shape(1000, set(200, 0)), (10, usize::MAX));
        assert_eq!(tile_shape(1000, set(200, 1000)), (8, 1));
        assert_eq!(tile_shape(1000, set(200, 1001)), (7, 1));
        assert_eq!(tile_shape(1000, set(1200, 100)), (1, 1));
    }

    #[test]
    fn a_row_tile_reads_only_its_selected_rows() {
        let dir = TempDir::new().expect("temp dir");
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        builder.write_summary(&[(0, None, 1.0), (1, None, 1.0), (2, None, 1.0)]);
        let measure_names = hydros_measures();
        let raw = |m: usize, r: usize, s: usize| {
            f64::from(u32::try_from(m * 1000 + r * 10 + s).expect("a small value"))
        };
        let keys: [(&str, ArrayRef); 3] = [
            ("stage_id", Arc::new(Int32Array::from_iter_values(0..7))),
            ("block_id", Arc::new(Int32Array::from(vec![None; 7]))),
            ("hydro_id", Arc::new(Int32Array::from(vec![1; 7]))),
        ];
        for s in 0..3 {
            let batch = family_batch("hydros", &keys, |name, r| {
                let m = measure_names.iter().position(|n| n == name).unwrap_or(9);
                Some(raw(m, r, s))
            });
            builder.write_family("hydros", i32::try_from(s).expect("small id"), &batch);
        }
        let layout = hydros_layout(&dir);
        assert_eq!(layout.rows, 7);

        let mut tile = Tile::default();
        read_tile(&layout, &[1, 2, 5], &[0, 2], threads(1), &mut tile, None)
            .expect("the tile reads");

        assert_eq!((tile.rows, tile.scenarios), (3, 3));
        assert_eq!(tile.slot[5], 2);
        for (c, m) in [0, 2].into_iter().enumerate() {
            for r in [1, 2, 5] {
                for s in 0..3 {
                    assert_eq!(
                        tile.value(c, r, s).to_bits(),
                        raw(m, r, s).to_bits(),
                        "({m}, {r}, {s})"
                    );
                }
            }
        }
    }

    #[test]
    fn every_measure_is_in_exactly_one_tile() {
        for width in [1, 2, 5, usize::MAX] {
            let tiles = plan_tiles(&[0, 1, 2, 3, 4], width);
            let covered: Vec<usize> = tiles.iter().flat_map(Clone::clone).collect();
            assert_eq!(covered, [0, 1, 2, 3, 4], "width {width}");
            let (last, full) = tiles.split_last().expect("at least one tile");
            assert!(full.iter().all(|tile| tile.len() == width), "width {width}");
            assert!(!last.is_empty() && last.len() <= width, "width {width}");
        }
        assert_eq!(
            plan_tiles(&[0, 1, 2, 3, 4], 2),
            [vec![0, 1], vec![2, 3], vec![4]]
        );
        assert_eq!(plan_tiles(&[1, 4, 6], 2), [vec![1, 4], vec![6]]);
    }

    /// Writes `scenarios` hydros files whose measure `m` holds `raw(m, r, s)` at raw
    /// row `r` of scenario position `s`, and returns their layout.
    fn written_hydros(
        dir: &TempDir,
        scenarios: i32,
        raw: impl Fn(usize, usize, usize) -> Option<f64>,
    ) -> FamilyLayout {
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        let summary: Vec<_> = (0..scenarios).map(|s| (s, None, 1.0)).collect();
        builder.write_summary(&summary);
        let measure_names = hydros_measures();
        for s in 0..scenarios {
            let position = usize::try_from(s).expect("a small id");
            let batch = hydros_batch(|name, r| {
                let m = measure_names.iter().position(|n| n == name).unwrap_or(9);
                raw(m, r, position)
            });
            builder.write_family("hydros", s, &batch);
        }
        hydros_layout(dir)
    }

    fn threads(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("a positive thread count")
    }

    #[test]
    fn a_tile_holds_every_selected_row_of_every_scenario_in_scenario_column_row_order() {
        let dir = TempDir::new().expect("temp dir");
        let null_at = (2, 2, 1);
        let raw = |m: usize, r: usize, s: usize| {
            ((m, r, s) != null_at).then(|| {
                f64::from(u32::try_from(m * 1_000_000 + r * 10 + s).expect("a small value"))
            })
        };
        let layout = written_hydros(&dir, 3, raw);

        let mut tile = Tile::default();
        read_tile(&layout, &[0, 2], &[0, 2], threads(2), &mut tile, None).expect("the tile reads");

        assert_eq!(
            (tile.columns.clone(), tile.rows, tile.scenarios),
            (vec![0, 2], 2, 3)
        );
        let expected: Vec<Option<f64>> = (0..3)
            .flat_map(|s| {
                [0, 2]
                    .into_iter()
                    .flat_map(move |m| [0, 2].into_iter().map(move |r| raw(m, r, s)))
            })
            .collect();
        let found: Vec<Option<f64>> = tile
            .values
            .iter()
            .map(|&v| (!v.is_nan()).then_some(v))
            .collect();
        assert_eq!(found, expected);
        for (c, m) in [0, 2].into_iter().enumerate() {
            for r in [0, 2] {
                for s in 0..3 {
                    let value = tile.value(c, r, s);
                    assert_eq!((!value.is_nan()).then_some(value), raw(m, r, s));
                }
            }
        }
    }

    #[test]
    fn a_tile_decoded_on_n_threads_equals_one_thread() {
        let dir = TempDir::new().expect("temp dir");
        let layout = written_hydros(&dir, 5, |m, r, s| match (m, r % 97, s) {
            (1, 3, 2) => Some(f64::INFINITY),
            (0, 5, 4) => Some(f64::NAN),
            (2, 7, _) => None,
            _ => Some(f64::from(u32::try_from(m * 7919 + r * 31 + s).expect("small")) / 7.0),
        });
        let all: Vec<usize> = (0..layout.rows).collect();
        let read = |n| {
            let mut tile = Tile::default();
            let mut tally = NonFiniteTally::new();
            read_tile(
                &layout,
                &all,
                &[0, 1, 2],
                threads(n),
                &mut tile,
                Some(&mut tally),
            )
            .expect("the tile reads");
            let bits: Vec<u64> = tile.values.iter().map(|v| v.to_bits()).collect();
            (bits, tally)
        };

        let one = read(1);
        assert!(!one.1.is_empty());
        assert_eq!(read(3), one);
        assert_eq!(read(16), one);
    }

    #[test]
    fn the_first_failing_scenario_names_the_error_whatever_the_thread_count() {
        let dir = TempDir::new().expect("temp dir");
        let layout = written_hydros(&dir, 5, |_, _, _| Some(1.0));
        for s in [1, 3] {
            std::fs::remove_file(&layout.files[s]).expect("the file is removed");
        }
        for n in [1, 4] {
            let mut tile = Tile::default();
            let err = read_tile(&layout, &[0], &[0], threads(n), &mut tile, None).err();
            assert!(
                matches!(&err, Some(StatisticsError::Io { path, .. }) if *path == layout.files[1]),
                "{n} threads: {err:?}"
            );
        }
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
    fn a_tile_counts_every_non_finite_value_per_column_and_scenario() {
        let dir = TempDir::new().expect("temp dir");
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        builder.write_summary(&[(0, None, 1.0), (1, None, 1.0), (2, None, 1.0)]);
        let names = hydros_measures();
        for id in 0..3 {
            let batch = hydros_batch(|name, r| {
                Some(match (id, r) {
                    (0, 3 | 7) if name == names[1] => f64::INFINITY,
                    (2, 5) if name == names[0] => f64::NAN,
                    _ => 1.0,
                })
            });
            builder.write_family("hydros", id, &batch);
        }
        let layout = hydros_layout(&dir);
        let all: Vec<usize> = (0..layout.rows).collect();

        let mut tile = Tile::default();
        let mut tally = NonFiniteTally::new();
        read_tile(
            &layout,
            &all,
            &[0, 1],
            threads(1),
            &mut tile,
            Some(&mut tally),
        )
        .expect("the tile reads");

        assert_eq!(tally, NonFiniteTally::from([((1, 0), 2), ((0, 2), 1)]));
        let at = |c: usize, r: usize, s: usize| tile.value(c, r, s);
        assert!(at(1, 3, 0).is_nan() && at(1, 7, 0).is_nan() && at(0, 5, 2).is_nan());
        assert_eq!(at(0, 5, 0).to_bits(), 1.0_f64.to_bits());

        let mut uncounted = Tile::default();
        read_tile(&layout, &all, &[0, 1], threads(1), &mut uncounted, None)
            .expect("the tile reads");
        assert!(uncounted.value(1, 3, 0).is_nan());
    }
}
