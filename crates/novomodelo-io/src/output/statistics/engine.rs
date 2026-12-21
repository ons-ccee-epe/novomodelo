//! The statistics of a raw tree: per family a key pass, a tile plan, then per tile
//! a decode and the estimators on scoped workers.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use arrow::array::{StructArray, UInt32Array};
use arrow::compute::{SortColumn, SortOptions, lexsort_to_indices};
use arrow::record_batch::RecordBatch;

use super::aggregate::{
    AggregationPlan, CarriedSum, EntityPlan, GroupCarry, GroupedPlan, TableSeries,
    aggregate_entity_tile, aggregate_grouped_tile,
};
use super::error::NonFiniteTally;
use super::estimators::{COUNT, EstimatorScratch, compute_series};
use super::keys::{FamilyLayout, verify_family};
use super::scenarios::{RawTree, ScenarioSet};
use super::spill::{ResultSpill, SLOT_BYTES};
use super::tile::{
    Tile, TileShape, WORKING_SET_BOUND_BYTES, WorkingSet, plan_tiles, read_tile, tile_shape,
};
use super::{
    EntityRule, FamilyStatistics, NonFiniteColumn, RawLayout, STATISTICS_FAMILIES,
    StatisticsContext, StatisticsError, StatisticsOutcome, TableKind,
};
use crate::output::OutputError;
use crate::output::schemas::SCENARIO_SUMMARY_RULES;

/// The statistics of one output table, in `spill` by measure in `measures` order and
/// rank, `order[rank]` being the row of that rank; one `keys` row and one
/// `sample_count` per output row.
pub(crate) struct TableResult {
    pub(crate) family: &'static FamilyStatistics,
    pub(crate) kind: TableKind,
    pub(crate) keys: RecordBatch,
    pub(crate) measures: Vec<&'static str>,
    pub(crate) order: UInt32Array,
    pub(crate) spill: ResultSpill,
    pub(crate) sample_count: Vec<i32>,
}

/// The rows of `keys` sorted by the key columns of `kind`, stage rows first, and
/// the rank of each row in that order.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn sorted_rows(
    family: &FamilyStatistics,
    kind: TableKind,
    keys: &RecordBatch,
) -> Result<(UInt32Array, Vec<u32>), OutputError> {
    let rows = keys.num_rows();
    let mismatch = |message: String| OutputError::serialization(family.subpath, message);
    let columns = kind
        .key_columns(family)
        .iter()
        .map(|&name| {
            let values = keys
                .column_by_name(name)
                .ok_or_else(|| mismatch(format!("no key column {name}")))?;
            Ok(SortColumn {
                values: Arc::clone(values),
                options: Some(SortOptions {
                    descending: false,
                    nulls_first: true,
                }),
            })
        })
        .collect::<Result<Vec<_>, OutputError>>()?;
    let order = if columns.is_empty() {
        UInt32Array::from_iter_values(0..rows as u32)
    } else {
        lexsort_to_indices(&columns, None).map_err(|e| mismatch(e.to_string()))?
    };
    let mut ranks = vec![0; rows];
    for (rank, &row) in (0..).zip(order.values()) {
        ranks[row as usize] = rank;
    }
    Ok((order, ranks))
}

fn spill_path(
    table_path: &impl Fn(&'static FamilyStatistics, TableKind) -> PathBuf,
    family: &'static FamilyStatistics,
    kind: TableKind,
) -> PathBuf {
    let mut path = table_path(family, kind).into_os_string();
    path.push(".spill");
    path.into()
}

struct TableValues {
    rows: usize,
    order: UInt32Array,
    ranks: Vec<u32>,
    spill: ResultSpill,
    sample_count: Vec<i32>,
    slots: Vec<[Option<f64>; 24]>,
}

impl TableValues {
    fn new(
        family: &'static FamilyStatistics,
        kind: TableKind,
        keys: &RecordBatch,
        measures: usize,
        spill: PathBuf,
    ) -> Result<Self, StatisticsError> {
        let rows = keys.num_rows();
        let (order, ranks) = sorted_rows(family, kind, keys)?;
        Ok(Self {
            rows,
            order,
            ranks,
            spill: ResultSpill::create(spill, measures, rows)?,
            sample_count: vec![0; rows],
            slots: Vec::new(),
        })
    }

    /// Computes the slots of `measures` from `series`, whose first column is
    /// `measures.start`, and writes them to the spill at the ranks of its output rows,
    /// gathered in `ranks`.
    #[allow(clippy::cast_possible_truncation)]
    fn compute(
        &mut self,
        measures: Range<usize>,
        series: &TableSeries,
        weights: Option<&[f64]>,
        scratches: &mut [EstimatorScratch],
        encode: &mut Vec<u8>,
        ranks: &mut Vec<u32>,
    ) -> Result<(), StatisticsError> {
        let rows = series.rows();
        ranks.clear();
        ranks.extend(series.outputs.iter().map(|&o| self.ranks[o]));
        self.slots.clear();
        self.slots.resize(measures.len() * rows, [None; 24]);
        compute_on_workers(
            &series.values,
            series.scenarios,
            &mut self.slots,
            weights,
            scratches,
        );
        for (k, measure) in measures.enumerate() {
            let slots = &self.slots[k * rows..(k + 1) * rows];
            for (&o, slot) in series.outputs.iter().zip(slots) {
                let count = &mut self.sample_count[o];
                *count = (*count).max(slot[COUNT].unwrap_or(0.0) as i32);
            }
            self.spill.write_measure(measure, ranks, slots, encode)?;
        }
        Ok(())
    }

    fn finish(
        self,
        family: &'static FamilyStatistics,
        kind: TableKind,
        keys: RecordBatch,
        measures: Vec<&'static str>,
    ) -> TableResult {
        debug_assert_eq!(keys.num_rows(), self.rows);
        TableResult {
            family,
            kind,
            keys,
            measures,
            order: self.order,
            spill: self.spill,
            sample_count: self.sample_count,
        }
    }
}

/// Each series is reduced whole by one worker, never split across workers, so the
/// chunking leaves every bit unchanged.
fn compute_on_workers(
    values: &[f64],
    scenarios: usize,
    slots: &mut [[Option<f64>; 24]],
    weights: Option<&[f64]>,
    scratches: &mut [EstimatorScratch],
) {
    let per_worker = slots.len().div_ceil(scratches.len()).max(1);
    thread::scope(|scope| {
        for ((index, chunk), scratch) in slots
            .chunks_mut(per_worker)
            .enumerate()
            .zip(scratches.iter_mut())
        {
            let first = index * per_worker;
            scope.spawn(move || {
                for (i, out) in chunk.iter_mut().enumerate() {
                    let start = (first + i) * scenarios;
                    compute_series(&values[start..start + scenarios], weights, scratch, out);
                }
            });
        }
    });
}

/// (measures, rows) of the entity, by-bus and system tables, 0 rows for an absent table.
fn table_shapes(plan: &AggregationPlan) -> [(usize, usize); 3] {
    let measures = plan.rules().len();
    let summed = plan.summed_positions().len();
    let rows = |grouped: &Option<GroupedPlan>| grouped.as_ref().map_or(0, GroupedPlan::rows);
    [
        (measures, plan.entity.rows()),
        (summed, rows(&plan.by_bus)),
        (summed, rows(&plan.system)),
    ]
}

/// The working sets of the entity pass and of the grouped pass. Fixed bytes: the
/// keys, scenario ids, scratch, footers, sample counts, the spill encode buffer, the
/// writer's measure column, the raw-row-to-tile-row map and the tile's raw rows, the
/// gathered ranks and the series output rows, and in the grouped pass the sums
/// carried across row tiles for every summed column. Per column: each series row's
/// values and result slots, and the decoded column over the raw rows that each of the
/// `min(threads, scenarios)` tile-read workers holds.
pub(crate) fn family_working_set(
    layout: &FamilyLayout,
    plan: &AggregationPlan,
    scenarios: usize,
    threads: NonZeroUsize,
) -> (WorkingSet, WorkingSet) {
    let shapes = table_shapes(plan);
    let sample_counts = shapes
        .iter()
        .map(|&(_, rows)| rows.saturating_mul(size_of::<i32>()));
    let max_table_rows = shapes.iter().map(|&(_, rows)| rows).max().unwrap_or(0);
    let footers = layout
        .footers
        .iter()
        .map(|footer| footer.metadata().memory_size());
    let f64_column = |rows: usize| {
        rows.saturating_mul(size_of::<f64>())
            .saturating_add(rows.div_ceil(8))
    };
    let writer_column = f64_column(max_table_rows);
    let decode_buffers = threads
        .get()
        .min(scenarios)
        .saturating_mul(f64_column(layout.rows));
    let fixed_bytes = [
        layout.keys.get_array_memory_size(),
        layout.scenario_ids.len().saturating_mul(size_of::<i32>()),
        threads
            .get()
            .saturating_mul(EstimatorScratch::bytes(scenarios)),
        max_table_rows.saturating_mul(SLOT_BYTES),
        writer_column,
        layout
            .rows
            .saturating_mul(size_of::<u32>() + size_of::<usize>()),
        max_table_rows.saturating_mul(size_of::<u32>()),
    ]
    .into_iter()
    .chain(footers)
    .chain(sample_counts)
    .fold(0, usize::saturating_add);
    let carried = plan
        .carried_groups()
        .saturating_mul(scenarios)
        .saturating_mul(plan.summed_positions().len())
        .saturating_mul(size_of::<CarriedSum>());
    let pass = |tables: &[(usize, usize)], carried: usize| {
        let table_rows = tables
            .iter()
            .filter(|&&(measures, _)| measures > 0)
            .map(|&(_, rows)| rows)
            .fold(0, usize::saturating_add);
        let series_rows = layout.rows.saturating_add(table_rows);
        WorkingSet {
            fixed_bytes: fixed_bytes
                .saturating_add(table_rows.saturating_mul(size_of::<usize>()))
                .saturating_add(carried),
            per_column_bytes: series_rows
                .saturating_mul(scenarios)
                .saturating_mul(size_of::<f64>())
                .saturating_add(series_rows.saturating_mul(size_of::<[Option<f64>; 24]>()))
                .saturating_add(decode_buffers),
            raw_rows: layout.rows,
        }
    };
    (pass(&shapes[..1], 0), pass(&shapes[1..], carried))
}

/// Runs of consecutive units of `plan`, each taking whole units while its raw rows
/// stay within `budget`; a unit larger than `budget` is a run of its own.
fn row_tiles(plan: &EntityPlan, budget: usize) -> impl Iterator<Item = Range<usize>> + '_ {
    let mut start = 0;
    std::iter::from_fn(move || {
        (start < plan.units()).then(|| {
            let mut end = start;
            let mut rows = 0;
            while end < plan.units() {
                let unit = plan.unit_rows(end);
                if end > start && rows + unit > budget {
                    break;
                }
                rows += unit;
                end += 1;
            }
            let tile = start..end;
            start = end;
            tile
        })
    })
}

/// The columns of `tally`, whose keys are (position in `names`, position in `ids`),
/// in key order.
fn non_finite_columns(
    tally: &NonFiniteTally,
    family: &str,
    names: &[&str],
    ids: &[i32],
) -> Vec<NonFiniteColumn> {
    let entries: Vec<_> = tally.iter().collect();
    entries
        .chunk_by(|a, b| a.0.0 == b.0.0)
        .map(|group| NonFiniteColumn {
            family: family.to_owned(),
            column: names[group[0].0.0].to_owned(),
            scenario_ids: group.iter().map(|&(key, _)| ids[key.1]).collect(),
            count: group.iter().map(|&(_, &count)| count).sum(),
        })
        .collect()
}

type FamilyResult = (Vec<TableResult>, Vec<NonFiniteColumn>);

/// The tables of the family, and its non-finite columns, which are not empty when the
/// tables must not be written.
fn family_tables(
    layout: &FamilyLayout,
    context: &StatisticsContext,
    set: &ScenarioSet,
    threads: NonZeroUsize,
    shape: TileShape,
    stop: &impl Fn() -> bool,
    table_path: &impl Fn(&'static FamilyStatistics, TableKind) -> PathBuf,
    scratches: &mut [EstimatorScratch],
) -> Result<Option<FamilyResult>, StatisticsError> {
    let plan = AggregationPlan::new(layout, context)?;
    let weights = set.weights.as_deref();
    let [(measures, entity_rows), (summed, _), _] = table_shapes(&plan);
    let [
        (entity_rows_budget, entity_width),
        (grouped_rows_budget, grouped_width),
    ] = match shape {
        TileShape::FromBound => {
            let (entity, grouped) =
                family_working_set(layout, &plan, layout.scenario_ids.len(), threads);
            [entity, grouped].map(|set| tile_shape(WORKING_SET_BOUND_BYTES, set))
        }
        #[cfg(test)]
        TileShape::Fixed { rows, columns } => [(rows, columns); 2],
    };

    let family = layout.family;
    let values = |kind, keys: &RecordBatch, measures| {
        TableValues::new(
            family,
            kind,
            keys,
            measures,
            spill_path(table_path, family, kind),
        )
    };
    debug_assert_eq!(plan.entity.keys.num_rows(), entity_rows);
    let mut entity = values(TableKind::Entity, &plan.entity.keys, measures)?;
    let mut by_bus = plan
        .by_bus
        .as_ref()
        .map(|g| values(TableKind::ByBus, &g.keys, summed))
        .transpose()?;
    let mut system = plan
        .system
        .as_ref()
        .map(|g| values(TableKind::System, &g.keys, summed))
        .transpose()?;
    let mut encode = Vec::new();
    let mut ranks = Vec::new();
    let mut raw_rows = Vec::new();
    let mut done = 0;
    let mut tally = NonFiniteTally::new();
    {
        let mut tile = Tile::default();
        let mut series = TableSeries::default();
        let positions: Vec<usize> = (0..measures).collect();
        for columns in plan_tiles(&positions, entity_width) {
            let slots = done..done + columns.len();
            done = slots.end;
            for units in row_tiles(&plan.entity, entity_rows_budget) {
                if stop() {
                    return Ok(None);
                }
                plan.entity.raw_rows(units.clone(), &mut raw_rows);
                let counts = Some(&mut tally);
                read_tile(layout, &raw_rows, &columns, threads, &mut tile, counts)?;
                aggregate_entity_tile(&plan, units, &tile, &mut series);
                entity.compute(
                    slots.clone(),
                    &series,
                    weights,
                    scratches,
                    &mut encode,
                    &mut ranks,
                )?;
            }
        }
    }
    // The grouped width assumes the entity pass's result slots are gone.
    entity.slots = Vec::new();

    if by_bus.is_some() || system.is_some() {
        let mut tile = Tile::default();
        let mut by_bus_series = TableSeries::default();
        let mut system_series = TableSeries::default();
        let mut done = 0;
        for columns in plan_tiles(&plan.summed_positions(), grouped_width) {
            let slots = done..done + columns.len();
            done = slots.end;
            let mut carry = <[GroupCarry; 2]>::default();
            for units in row_tiles(&plan.entity, grouped_rows_budget) {
                if stop() {
                    return Ok(None);
                }
                plan.entity.raw_rows(units.clone(), &mut raw_rows);
                read_tile(layout, &raw_rows, &columns, threads, &mut tile, None)?;
                aggregate_grouped_tile(
                    &plan,
                    units,
                    &tile,
                    &mut carry,
                    &mut by_bus_series,
                    &mut system_series,
                );
                for (values, series) in
                    [(&mut by_bus, &by_bus_series), (&mut system, &system_series)]
                {
                    if let Some(values) = values {
                        values.compute(
                            slots.clone(),
                            series,
                            weights,
                            scratches,
                            &mut encode,
                            &mut ranks,
                        )?;
                    }
                }
            }
        }
    }

    let names = |summed_only: bool| -> Vec<&'static str> {
        plan.rules()
            .iter()
            .filter(|rule| !summed_only || rule.entity == EntityRule::Sum)
            .map(|rule| rule.column)
            .collect()
    };
    let (entity_names, summed_names) = (names(false), names(true));
    let non_finite =
        non_finite_columns(&tally, family.subpath, &entity_names, &layout.scenario_ids);
    let AggregationPlan {
        entity: entity_plan,
        by_bus: by_bus_plan,
        system: system_plan,
        ..
    } = plan;
    let mut entity = Some((entity, entity_plan.keys, entity_names));
    let mut by_bus = by_bus
        .zip(by_bus_plan)
        .map(|(values, plan)| (values, plan.keys, summed_names.clone()));
    let mut system = system
        .zip(system_plan)
        .map(|(values, plan)| (values, plan.keys, summed_names));
    let mut tables = Vec::new();
    for kind in family.table_kinds() {
        let table = match kind {
            TableKind::Entity => entity.take(),
            TableKind::ByBus => by_bus.take(),
            TableKind::System => system.take(),
            TableKind::Summary => None,
        };
        if let Some((values, keys, names)) = table {
            tables.push(values.finish(family, kind, keys, names));
        }
    }
    Ok(Some((tables, non_finite)))
}

fn summary_table(
    family: &'static FamilyStatistics,
    set: &ScenarioSet,
    table_path: &impl Fn(&'static FamilyStatistics, TableKind) -> PathBuf,
    scratches: &mut [EstimatorScratch],
) -> Result<TableResult, StatisticsError> {
    let measures = set.summary_columns.len();
    let series = TableSeries {
        outputs: vec![0],
        scenarios: set.ids.len(),
        values: set.summary_columns.concat(),
    };
    let no_keys = RecordBatch::from(StructArray::new_empty_fields(1, None));
    let spill = spill_path(table_path, family, TableKind::Summary);
    let mut values = TableValues::new(family, TableKind::Summary, &no_keys, measures, spill)?;
    values.compute(
        0..measures,
        &series,
        set.weights.as_deref(),
        scratches,
        &mut Vec::new(),
        &mut Vec::new(),
    )?;
    let names = SCENARIO_SUMMARY_RULES
        .iter()
        .map(|rule| rule.column)
        .collect();
    Ok(values.finish(family, TableKind::Summary, no_keys, names))
}

/// Computes the statistics tables of `tree` and passes each to `sink`, walking
/// `STATISTICS_FAMILIES` in order and each family's tables in
/// [`FamilyStatistics::table_kinds`] order. A family's tables are passed right
/// after its last tile and before the next family is read. Each table's results go
/// to the file `table_path` names with `.spill` appended, removed by
/// [`ResultSpill::remove`] or when the table is dropped. `stop` is called on the calling
/// thread before each family and each tile; once it returns true the walk ends with
/// [`StatisticsOutcome::Stopped`] and passes no table of the family it was computing.
///
/// A family holding a NaN or infinite raw value passes no table and the walk goes on.
///
/// # Errors
///
/// The first error of a key pass, a plan, a tile read, a spill or `sink`. Tables already
/// passed stay with the sink. After the last family, `NonFiniteValues` names every
/// column of the tree holding a NaN or infinite raw value.
pub(crate) fn compute_tree<F>(
    output_dir: &Path,
    tree: RawTree,
    context: &StatisticsContext,
    set: &ScenarioSet,
    threads: NonZeroUsize,
    shape: TileShape,
    stop: &impl Fn() -> bool,
    table_path: &impl Fn(&'static FamilyStatistics, TableKind) -> PathBuf,
    sink: &mut F,
) -> Result<StatisticsOutcome, StatisticsError>
where
    F: FnMut(TableResult) -> Result<(), StatisticsError>,
{
    let mut scratches: Vec<EstimatorScratch> = (0..threads.get())
        .map(|_| EstimatorScratch::with_capacity(set.ids.len()))
        .collect();
    let mut non_finite = Vec::new();
    for family in STATISTICS_FAMILIES {
        match family.layout {
            RawLayout::ScenarioRows => {
                if stop() {
                    return Ok(StatisticsOutcome::Stopped);
                }
                if set.non_finite.is_empty() {
                    sink(summary_table(family, set, table_path, &mut scratches)?)?;
                } else {
                    let names: Vec<&str> = SCENARIO_SUMMARY_RULES
                        .iter()
                        .map(|rule| rule.column)
                        .collect();
                    non_finite.extend(non_finite_columns(
                        &set.non_finite,
                        family.subpath,
                        &names,
                        &set.ids,
                    ));
                }
            }
            RawLayout::ScenarioPartitions => {
                if set
                    .families
                    .iter()
                    .any(|read| read.subpath == family.subpath)
                {
                    if stop() {
                        return Ok(StatisticsOutcome::Stopped);
                    }
                    let layout = verify_family(output_dir, tree, set, family)?;
                    let Some((tables, columns)) = family_tables(
                        &layout,
                        context,
                        set,
                        threads,
                        shape,
                        stop,
                        table_path,
                        &mut scratches,
                    )?
                    else {
                        return Ok(StatisticsOutcome::Stopped);
                    };
                    if columns.is_empty() {
                        for table in tables {
                            sink(table)?;
                        }
                    } else {
                        for table in tables {
                            table.spill.remove()?;
                        }
                        non_finite.extend(columns);
                    }
                }
            }
        }
    }
    if non_finite.is_empty() {
        Ok(StatisticsOutcome::Complete)
    } else {
        Err(StatisticsError::NonFiniteValues {
            tree: tree.dir(output_dir),
            iteration: tree.iteration(),
            columns: non_finite,
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::cell::Cell;
    use std::io;
    use std::num::NonZeroUsize;
    use std::path::PathBuf;
    use std::sync::Arc;

    use arrow::array::{Array, ArrayRef, Float64Array, Int32Array, new_null_array};
    use arrow::compute::cast;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use novomodelo_core::{Block, EntityId, Stage, SystemBuilder};
    use tempfile::TempDir;

    use super::{TableKind, TableResult, compute_tree, family_working_set, row_tiles};
    use crate::output::statistics::aggregate::{AggregationPlan, GroupedPlan};
    use crate::output::statistics::estimators::{
        COUNT, EstimatorScratch, STATISTICS, compute_series,
    };
    use crate::output::statistics::families::{BusSource, EntityKind};
    use crate::output::statistics::keys::FamilyLayout;
    use crate::output::statistics::scenarios::{RawTree, ScenarioSet, resolve_scenario_set};
    use crate::output::statistics::spill::SLOT_BYTES;
    use crate::output::statistics::tile::{TileShape, plan_tiles};
    use crate::output::statistics::{
        BlockRule, ColumnRule, EntityRule, FamilyStatistics, NonFiniteColumn, RawLayout,
        STATISTICS_FAMILIES, StatisticsContext, StatisticsError, StatisticsOutcome, StatisticsTree,
        statistics_table_file,
    };
    use crate::test_support::output::simulation::{make_hydro, make_stage};
    use crate::test_support::raw_tree::{RawTreeBuilder, SyntheticTree};
    use crate::test_support::{make_bus_with_deficit, make_thermal};

    type Row = (i32, Option<i32>, i32);
    type Fingerprint = (
        &'static str,
        TableKind,
        RecordBatch,
        Vec<&'static str>,
        Vec<[Option<u64>; 24]>,
        Vec<i32>,
    );

    /// A table read back from its spill, `slots[measure * rows + row]`.
    struct Computed {
        family: &'static FamilyStatistics,
        kind: TableKind,
        keys: RecordBatch,
        measures: Vec<&'static str>,
        slots: Vec<[Option<f64>; 24]>,
        sample_count: Vec<i32>,
    }

    fn read_back(mut table: TableResult) -> Computed {
        let rows = table.keys.num_rows();
        let mut slots = vec![[None; 24]; table.measures.len() * rows];
        for m in 0..table.measures.len() {
            let ranked = table.spill.read_measure(m).expect("the spill reads");
            for (slot, &row) in ranked.into_iter().zip(table.order.values()) {
                slots[m * rows + row as usize] = slot;
            }
        }
        table.spill.remove().expect("the spill is removed");
        Computed {
            family: table.family,
            kind: table.kind,
            keys: table.keys,
            measures: table.measures,
            slots,
            sample_count: table.sample_count,
        }
    }

    fn table_path(dir: &TempDir) -> impl Fn(&'static FamilyStatistics, TableKind) -> PathBuf + '_ {
        |family, kind| {
            statistics_table_file(
                dir.path(),
                StatisticsTree::Simulation,
                kind,
                family.subpath,
                None,
            )
        }
    }

    /// A raw value of family `subpath`, or a null.
    type RawValue<'a> = &'a dyn Fn(&str, &str, usize, u64) -> Option<f64>;

    struct Scenario {
        id: i32,
        data: u64,
        probability: Option<f64>,
        cost: f64,
    }

    const FAMILIES: [(&str, &str, &[i32]); 3] = [
        ("hydros", "hydro_id", &[1, 2]),
        ("thermals", "thermal_id", &[7, 2, 5]),
        ("buses", "bus_id", &[10, 20]),
    ];

    fn threads(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).expect("a positive thread count")
    }

    fn family(subpath: &str) -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered")
    }

    fn stage_over(id: i32) -> Stage {
        let mut stage = make_stage(id, 1.0);
        for (i, hours) in [(1, 2.0), (2, 3.0)] {
            stage.blocks.push(Block {
                index: i,
                name: format!("B{i}"),
                duration_hours: hours,
            });
        }
        stage
    }

    /// Two study stages of blocks of 1, 2 and 3 hours.
    fn context(thermal_buses: &[(i32, i32)]) -> StatisticsContext {
        let mut pre_study = make_stage(-1, 0.0);
        pre_study.blocks.clear();
        let thermals = thermal_buses
            .iter()
            .map(|&(id, bus)| {
                let mut thermal = make_thermal(id, 0.0, 10.0);
                thermal.bus_id = EntityId::from(bus);
                thermal
            })
            .collect();
        let system = SystemBuilder::new()
            .buses(vec![
                make_bus_with_deficit(10, 1000.0),
                make_bus_with_deficit(20, 1000.0),
            ])
            .hydros(vec![make_hydro(1), make_hydro(2)])
            .thermals(thermals)
            .stages(vec![pre_study, stage_over(0), stage_over(1)])
            .build()
            .expect("test system must be valid");
        StatisticsContext::new(&system)
    }

    fn study_context() -> StatisticsContext {
        context(&[(7, 10), (2, 10), (5, 20)])
    }

    /// A stage row and three block rows per entity and stage.
    fn rows(entities: &[i32], stages: i32) -> Vec<Row> {
        (0..stages)
            .flat_map(|stage| {
                entities.iter().flat_map(move |&entity| {
                    [None, Some(0), Some(1), Some(2)]
                        .into_iter()
                        .map(move |block| (stage, block, entity))
                })
            })
            .collect()
    }

    fn family_batch(
        subpath: &str,
        entity_key: &str,
        rows: &[Row],
        measure: impl Fn(&str, usize) -> Option<f64>,
    ) -> RecordBatch {
        let schema = Arc::new((family(subpath).schema)());
        let keys: [(&str, ArrayRef); 3] = [
            (
                "stage_id",
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
            ),
            (
                "block_id",
                Arc::new(rows.iter().map(|r| r.1).collect::<Int32Array>()),
            ),
            (
                entity_key,
                Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
            ),
        ];
        let columns = schema
            .fields()
            .iter()
            .map(|field| {
                if let Some((_, column)) = keys.iter().find(|(name, _)| name == field.name()) {
                    return Arc::clone(column);
                }
                match (field.data_type(), field.is_nullable()) {
                    (DataType::Float64, nullable) => Arc::new(
                        (0..rows.len())
                            .map(|row| {
                                let value = measure(field.name(), row);
                                if nullable { value } else { value.or(Some(0.0)) }
                            })
                            .collect::<Float64Array>(),
                    ) as ArrayRef,
                    (other, false) => cast(&Int32Array::from(vec![0; rows.len()]), other)
                        .expect("a zero casts to every non-nullable column type"),
                    (other, true) => new_null_array(other, rows.len()),
                }
            })
            .collect();
        RecordBatch::try_new(schema, columns).expect("the columns match the registry schema")
    }

    /// Varied values with an occasional null, the same for a given scenario data.
    fn varied(subpath: &str, column: &str, row: usize, data: u64) -> Option<f64> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let row = u64::try_from(row).expect("a small row");
        for byte in subpath.bytes().chain(column.bytes()) {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        for part in [row, data] {
            h = (h ^ part).wrapping_mul(0x0100_0000_01b3);
            h ^= h >> 29;
        }
        let top = u32::try_from(h >> 40).expect("24 bits");
        (!h.is_multiple_of(23)).then(|| f64::from(top) / 8192.0 - 700.0)
    }

    fn uniform(ids: &[i32]) -> Vec<Scenario> {
        (0..)
            .zip(ids)
            .map(|(data, &id)| Scenario {
                id,
                data,
                probability: None,
                cost: 100.0 + f64::from(id),
            })
            .collect()
    }

    fn write_tree(
        dir: &TempDir,
        scenarios: &[Scenario],
        families: &[(&str, &str, &[i32])],
        value: RawValue,
    ) -> ScenarioSet {
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        let summary: Vec<_> = scenarios
            .iter()
            .map(|s| (s.id, s.probability, s.cost))
            .collect();
        builder.write_summary(&summary);
        for &(subpath, entity_key, entities) in families {
            let rows = rows(entities, 2);
            for scenario in scenarios {
                let batch = family_batch(subpath, entity_key, &rows, |column, row| {
                    value(subpath, column, row, scenario.data)
                });
                builder.write_family(subpath, scenario.id, &batch);
            }
        }
        resolve_scenario_set(dir.path(), RawTree::Simulation).expect("the summary resolves")
    }

    fn run(
        dir: &TempDir,
        set: &ScenarioSet,
        context: &StatisticsContext,
        workers: usize,
        shape: TileShape,
    ) -> Result<Vec<Computed>, StatisticsError> {
        let mut tables = Vec::new();
        let outcome = compute_tree(
            dir.path(),
            RawTree::Simulation,
            context,
            set,
            threads(workers),
            shape,
            &|| false,
            &table_path(dir),
            &mut |table| {
                tables.push(read_back(table));
                Ok(())
            },
        )?;
        assert_eq!(outcome, StatisticsOutcome::Complete);
        Ok(tables)
    }

    fn fingerprint(tables: &[Computed]) -> Vec<Fingerprint> {
        tables
            .iter()
            .map(|t| {
                (
                    t.family.subpath,
                    t.kind,
                    t.keys.clone(),
                    t.measures.clone(),
                    t.slots
                        .iter()
                        .map(|slot| slot.map(|v| v.map(f64::to_bits)))
                        .collect(),
                    t.sample_count.clone(),
                )
            })
            .collect()
    }

    fn table<'a>(tables: &'a [Computed], subpath: &str, kind: TableKind) -> &'a Computed {
        tables
            .iter()
            .find(|t| t.family.subpath == subpath && t.kind == kind)
            .expect("the table was computed")
    }

    fn row_of(keys: &RecordBatch, wanted: &[(&str, Option<i32>)]) -> usize {
        let matching: Vec<usize> = (0..keys.num_rows())
            .filter(|&row| {
                wanted.iter().all(|&(name, value)| {
                    let column = keys
                        .column_by_name(name)
                        .expect("a key column")
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .expect("an Int32 key");
                    (column.is_valid(row).then(|| column.value(row))) == value
                })
            })
            .collect();
        assert_eq!(matching.len(), 1, "{wanted:?}");
        matching[0]
    }

    fn statistic(label: &str) -> usize {
        STATISTICS
            .iter()
            .position(|s| s.label == label)
            .expect("a published statistic")
    }

    fn direct(values: &[f64], weights: Option<&[f64]>) -> [Option<f64>; 24] {
        let mut scratch = EstimatorScratch::with_capacity(values.len());
        let mut out = [None; 24];
        compute_series(values, weights, &mut scratch, &mut out);
        out
    }

    #[test]
    fn results_are_bit_identical_across_thread_counts() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2, 3, 4]), &FAMILIES, &varied);
        let context = study_context();

        let runs: Vec<Vec<Fingerprint>> = [1, 4, 16]
            .into_iter()
            .map(|workers| {
                let tables = run(&dir, &set, &context, workers, TileShape::FromBound)
                    .expect("the tree computes");
                fingerprint(&tables)
            })
            .collect();

        let hydros = &runs[0][0];
        assert_eq!((hydros.0, hydros.1), ("hydros", TableKind::Entity));
        let mut means: Vec<Option<u64>> = hydros.4.iter().map(|s| s[statistic("mean")]).collect();
        means.sort_unstable();
        means.dedup();
        assert!(means.len() > 16 * 4, "{} distinct series", means.len());
        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
    }

    #[test]
    fn results_are_bit_identical_across_tile_shapes() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2, 3, 4]), &FAMILIES, &varied);
        let context = study_context();
        assert!(FAMILIES.iter().all(|f| family(f.0).rules.len() > 2));
        let compute =
            |shape| fingerprint(&run(&dir, &set, &context, 3, shape).expect("the tree computes"));
        let one_tile = compute(TileShape::Fixed {
            rows: usize::MAX,
            columns: usize::MAX,
        });
        let thermals = one_tile
            .iter()
            .find(|t| (t.0, t.1) == ("thermals", TableKind::System))
            .expect("a thermals system table");
        assert!(thermals.5.iter().any(|&count| count < 5), "a NaN member");

        // Units hold 4 raw rows, so 9 rows take two units and split a stage of three.
        for rows in [1, 2, 3, 5, 9, usize::MAX] {
            for columns in [1, 2, usize::MAX] {
                let shape = TileShape::Fixed { rows, columns };
                assert!(compute(shape) == one_tile, "{shape:?}");
            }
        }
        assert!(compute(TileShape::FromBound) == one_tile);
    }

    #[test]
    fn results_do_not_depend_on_which_id_holds_which_scenario() {
        let context = study_context();
        let weights = [0.1, 0.15, 0.2, 0.25, 0.3];
        let tree = |ids: [i32; 5], census: bool, follow: bool| {
            let scenarios: Vec<Scenario> = (0..5)
                .map(|k| Scenario {
                    id: ids[k],
                    data: u64::try_from(k).expect("a small index"),
                    probability: census.then(|| {
                        if follow {
                            weights[k]
                        } else {
                            weights[usize::try_from(ids[k]).expect("an id below 5")]
                        }
                    }),
                    cost: 10.0 * f64::from(u8::try_from(k).expect("a small index")),
                })
                .collect();
            let dir = TempDir::new().expect("temp dir");
            let set = write_tree(&dir, &scenarios, &FAMILIES[1..2], &varied);
            fingerprint(&run(&dir, &set, &context, 2, TileShape::FromBound).expect("computes"))
        };
        let (ordered, permuted) = ([0, 1, 2, 3, 4], [3, 0, 4, 1, 2]);

        let uniform = tree(ordered, false, true);
        assert_eq!(uniform, tree(permuted, false, true));
        let census = tree(ordered, true, true);
        assert_eq!(census, tree(permuted, true, true));

        assert_ne!(census, uniform);
        assert_ne!(census, tree(permuted, true, false));
    }

    #[test]
    fn aggregated_statistics_match_a_per_scenario_oracle() {
        let thermal_values = |thermal: i32| -> [f64; 5] {
            match thermal {
                7 => [10.0, 20.0, 30.0, 40.0, 50.0],
                2 => [50.0, 40.0, 30.0, 20.0, 10.0],
                _ => [3.0, 1.0, 4.0, 1.0, 5.0],
            }
        };
        let entities = [7, 2, 5];
        let rows = rows(&entities, 2);
        let value = |_: &str, column: &str, row: usize, data: u64| {
            let (stage, block, thermal) = rows[row];
            let s = usize::try_from(data).expect("a small index");
            Some(
                if column == "generation_mwh" && (stage, block) == (0, Some(0)) {
                    thermal_values(thermal)[s]
                } else {
                    1.0
                },
            )
        };
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2, 3, 4]), &FAMILIES[1..2], &value);

        let tables = run(&dir, &set, &study_context(), 4, TileShape::FromBound).expect("computes");

        let column = |t: &Computed| {
            t.measures
                .iter()
                .position(|&m| m == "generation_mwh")
                .expect("a measure")
        };
        let at = |t: &Computed, row: usize| t.slots[column(t) * t.keys.num_rows() + row];
        let p95 = statistic("p95");
        let system = table(&tables, "thermals", TableKind::System);
        let block0 = row_of(
            &system.keys,
            &[("stage_id", Some(0)), ("block_id", Some(0))],
        );
        let sums: Vec<f64> = (0..5)
            .map(|s| entities.iter().map(|&t| thermal_values(t)[s]).sum())
            .collect();
        let oracle = direct(&sums, None)[p95].expect("a p95");
        let found = at(system, block0)[p95].expect("a p95");
        assert_eq!(found.to_bits(), oracle.to_bits());
        assert_eq!(system.sample_count[block0], 5);

        let entity = table(&tables, "thermals", TableKind::Entity);
        let entity_p95 = |thermal| {
            let row = row_of(
                &entity.keys,
                &[
                    ("stage_id", Some(0)),
                    ("block_id", Some(0)),
                    ("thermal_id", Some(thermal)),
                ],
            );
            at(entity, row)[p95].expect("a p95")
        };
        let summed: f64 = entities.iter().map(|&t| entity_p95(t)).sum();
        assert_ne!(
            found.to_bits(),
            summed.to_bits(),
            "{found} against {summed}"
        );
    }

    #[test]
    fn summary_statistics_come_from_the_scenario_summary_rows() {
        let dir = TempDir::new().expect("temp dir");
        let scenarios: Vec<Scenario> = [10.0, 12.0, 17.0]
            .into_iter()
            .zip(0..)
            .map(|(cost, id)| Scenario {
                id,
                data: 0,
                probability: None,
                cost,
            })
            .collect();
        let set = write_tree(&dir, &scenarios, &FAMILIES[..1], &varied);

        let tables = run(&dir, &set, &study_context(), 2, TileShape::FromBound).expect("computes");

        let summary = tables.last().expect("a table");
        assert_eq!(summary.kind, TableKind::Summary);
        assert_eq!(summary.family.subpath, "scenario_summary");
        assert_eq!(summary.keys.num_columns(), 0);
        assert_eq!(summary.measures, ["discounted_immediate_cost"]);
        let expected = direct(&[10.0, 12.0, 17.0], None);
        let bits = |slot: &[Option<f64>; 24]| slot.map(|v| v.map(f64::to_bits));
        assert_eq!(bits(&summary.slots[0]), bits(&expected));
        assert_eq!(summary.slots[0][statistic("mean")], Some(13.0));
        assert_eq!(summary.slots[0][COUNT], Some(3.0));
        assert_eq!(summary.sample_count, [3]);
    }

    #[test]
    fn the_sink_receives_each_family_before_the_next_family_is_read() {
        let dir = TempDir::new().expect("temp dir");
        let families = [FAMILIES[0], FAMILIES[1]];
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &families, &varied);
        let builder = RawTreeBuilder::new(dir.path(), SyntheticTree::Simulation);
        let mut moved = rows(FAMILIES[1].2, 2);
        moved[0].2 = 99;
        builder.write_family(
            "thermals",
            1,
            &family_batch("thermals", "thermal_id", &moved, |_, _| Some(1.0)),
        );

        let mut received = Vec::new();
        let result = compute_tree(
            dir.path(),
            RawTree::Simulation,
            &study_context(),
            &set,
            threads(2),
            TileShape::FromBound,
            &|| false,
            &table_path(&dir),
            &mut |table: TableResult| {
                received.push((table.family.subpath, table.kind));
                Ok(())
            },
        );

        assert!(
            matches!(&result, Err(StatisticsError::ColumnMismatch { column, row: 0, .. })
                if column == "thermal_id"),
            "{:?}",
            result.err()
        );
        assert_eq!(
            received,
            [("hydros", TableKind::Entity), ("hydros", TableKind::System)]
        );
    }

    #[test]
    fn the_sink_receives_the_tables_in_family_and_table_kind_order() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &FAMILIES, &varied);

        let tables = run(&dir, &set, &study_context(), 2, TileShape::FromBound).expect("computes");

        let received: Vec<_> = tables.iter().map(|t| (t.family.subpath, t.kind)).collect();
        assert_eq!(
            received,
            [
                ("hydros", TableKind::Entity),
                ("hydros", TableKind::System),
                ("thermals", TableKind::Entity),
                ("thermals", TableKind::ByBus),
                ("thermals", TableKind::System),
                ("buses", TableKind::Entity),
                ("buses", TableKind::System),
                ("scenario_summary", TableKind::Summary),
            ]
        );
        let registry: Vec<_> = STATISTICS_FAMILIES
            .iter()
            .filter(|family| {
                family.layout == RawLayout::ScenarioRows
                    || set
                        .families
                        .iter()
                        .any(|read| read.subpath == family.subpath)
            })
            .flat_map(|family| {
                family
                    .table_kinds()
                    .into_iter()
                    .map(|kind| (family.subpath, kind))
            })
            .collect();
        assert_eq!(received, registry);
    }

    #[test]
    fn a_stop_before_the_walk_passes_no_table() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &FAMILIES, &varied);

        let mut received = Vec::new();
        let result = compute_tree(
            dir.path(),
            RawTree::Simulation,
            &study_context(),
            &set,
            threads(2),
            TileShape::FromBound,
            &|| true,
            &table_path(&dir),
            &mut |table: TableResult| {
                received.push((table.family.subpath, table.kind));
                Ok(())
            },
        );

        assert!(
            matches!(result, Ok(StatisticsOutcome::Stopped)),
            "{:?}",
            result.err()
        );
        assert!(received.is_empty(), "{received:?}");
    }

    #[test]
    fn a_stop_between_two_tiles_passes_no_table_of_that_family() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &FAMILIES, &varied);
        let calls_after_hydros: Cell<Option<usize>> = Cell::new(None);

        let mut received = Vec::new();
        let result = compute_tree(
            dir.path(),
            RawTree::Simulation,
            &study_context(),
            &set,
            threads(2),
            TileShape::Fixed {
                rows: usize::MAX,
                columns: 1,
            },
            &|| {
                calls_after_hydros.get().is_some_and(|calls| {
                    calls_after_hydros.set(Some(calls + 1));
                    calls + 1 == 3
                })
            },
            &table_path(&dir),
            &mut |table: TableResult| {
                if (table.family.subpath, table.kind) == ("hydros", TableKind::System) {
                    calls_after_hydros.set(Some(0));
                }
                received.push((table.family.subpath, table.kind));
                Ok(())
            },
        );

        assert!(
            matches!(result, Ok(StatisticsOutcome::Stopped)),
            "{:?}",
            result.err()
        );
        assert_eq!(calls_after_hydros.get(), Some(3));
        assert_eq!(
            received,
            [("hydros", TableKind::Entity), ("hydros", TableKind::System)]
        );
    }

    #[test]
    fn a_sink_error_stops_the_walk() {
        let dir = TempDir::new().expect("temp dir");
        let value = |subpath: &str, column: &str, row: usize, data: u64| {
            if subpath == "buses" && column == "load_mw" && row == 3 && data == 1 {
                Some(f64::INFINITY)
            } else {
                varied(subpath, column, row, data)
            }
        };
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &FAMILIES, &value);
        let context = study_context();
        let unread = run(&dir, &set, &context, 2, TileShape::FromBound).err();
        assert!(
            matches!(&unread, Some(StatisticsError::NonFiniteValues { tree, iteration: None, columns })
            if *tree == dir.path().join("simulation")
                && *columns == [NonFiniteColumn {
                    family: "buses".into(),
                    column: "load_mw".into(),
                    scenario_ids: vec![1],
                    count: 1,
                }]),
            "{unread:?}"
        );

        let failed = PathBuf::from("statistics/hydros.parquet");
        let mut calls = 0;
        let result = compute_tree(
            dir.path(),
            RawTree::Simulation,
            &context,
            &set,
            threads(2),
            TileShape::FromBound,
            &|| false,
            &table_path(&dir),
            &mut |_: TableResult| {
                calls += 1;
                Err(StatisticsError::Io {
                    path: failed.clone(),
                    source: io::Error::other("disk full"),
                })
            },
        );

        assert!(
            matches!(&result, Err(StatisticsError::Io { path, .. }) if *path == failed),
            "{:?}",
            result.err()
        );
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_family_with_a_non_finite_value_writes_no_table_and_the_walk_goes_on() {
        let dir = TempDir::new().expect("temp dir");
        let value = |subpath: &str, column: &str, row: usize, data: u64| match (subpath, column) {
            ("hydros", "turbined_m3s") if matches!((row, data), (1 | 2, 0) | (0, 2)) => {
                Some(if row == 0 { f64::NAN } else { f64::INFINITY })
            }
            ("buses", "load_mw") if (row, data) == (3, 1) => Some(f64::NEG_INFINITY),
            _ => varied(subpath, column, row, data),
        };
        let set = write_tree(&dir, &uniform(&[0, 1, 2]), &FAMILIES, &value);

        let mut received = Vec::new();
        let result = compute_tree(
            dir.path(),
            RawTree::Simulation,
            &study_context(),
            &set,
            threads(2),
            TileShape::FromBound,
            &|| false,
            &table_path(&dir),
            &mut |table: TableResult| {
                received.push((table.family.subpath, table.kind));
                Ok(())
            },
        );

        let column = |family: &str, column: &str, scenario_ids: Vec<i32>, count| NonFiniteColumn {
            family: family.into(),
            column: column.into(),
            scenario_ids,
            count,
        };
        assert!(
            matches!(&result, Err(StatisticsError::NonFiniteValues { columns, .. })
            if *columns == [
                column("hydros", "turbined_m3s", vec![0, 2], 3),
                column("buses", "load_mw", vec![1], 1),
            ]),
            "{:?}",
            result.err()
        );
        assert_eq!(
            received,
            [
                ("thermals", TableKind::Entity),
                ("thermals", TableKind::ByBus),
                ("thermals", TableKind::System),
                ("scenario_summary", TableKind::Summary),
            ]
        );
        let mut left = vec![dir.path().to_owned()];
        while let Some(path) = left.pop() {
            for entry in std::fs::read_dir(path).expect("a readable directory") {
                let path = entry.expect("an entry").path();
                assert!(path.extension().is_none_or(|e| e != "spill"), "{path:?}");
                if path.is_dir() {
                    left.push(path);
                }
            }
        }
    }

    fn summed_schema() -> Schema {
        let mut fields = vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, true),
            Field::new("thermal_id", DataType::Int32, false),
        ];
        fields.extend(["a", "b", "c"].map(|name| Field::new(name, DataType::Float64, true)));
        Schema::new(fields)
    }

    const fn summed(column: &'static str) -> ColumnRule {
        ColumnRule {
            column,
            block: BlockRule::Sum,
            entity: EntityRule::Sum,
        }
    }

    static SUMMED: FamilyStatistics = FamilyStatistics {
        subpath: "summed",
        schema: summed_schema,
        layout: RawLayout::ScenarioPartitions,
        keys: &["stage_id", "block_id", "thermal_id"],
        accompanying: &[],
        excluded: &[],
        rules: &[summed("a"), summed("b"), summed("c")],
        by_bus: Some(BusSource::OwningBus(EntityKind::Thermal)),
        system: true,
    };

    static MIXED: FamilyStatistics = FamilyStatistics {
        subpath: "mixed",
        rules: &[
            summed("a"),
            ColumnRule {
                column: "b",
                block: BlockRule::Sum,
                entity: EntityRule::NotAggregated,
            },
            summed("c"),
        ],
        ..SUMMED
    };

    fn summed_fixture(family: &'static FamilyStatistics) -> (FamilyLayout, AggregationPlan) {
        let mut raw: Vec<Row> = vec![(0, Some(0), 1), (0, Some(0), 2)];
        raw.extend((1..=4).flat_map(|stage| [(stage, None, 1), (stage, None, 2)]));
        let (layout, plan) = fixture(family, &raw);
        let grouped_rows = |g: Option<&GroupedPlan>| g.expect("a grouped table").rows();
        assert_eq!(
            (
                plan.entity.rows(),
                grouped_rows(plan.by_bus.as_ref()),
                grouped_rows(plan.system.as_ref())
            ),
            (12, 2, 2)
        );
        (layout, plan)
    }

    fn fixture(family: &'static FamilyStatistics, raw: &[Row]) -> (FamilyLayout, AggregationPlan) {
        let schema = Arc::new(Schema::new(summed_schema().fields()[..3].to_vec()));
        let keys = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from_iter_values(raw.iter().map(|r| r.0))),
                Arc::new(raw.iter().map(|r| r.1).collect::<Int32Array>()),
                Arc::new(Int32Array::from_iter_values(raw.iter().map(|r| r.2))),
            ],
        )
        .expect("the key columns match");
        let layout = FamilyLayout {
            family,
            rows: raw.len(),
            keys,
            measures: vec![3, 4, 5],
            scenario_ids: vec![0, 1, 2, 3],
            files: Vec::new(),
            footers: Vec::new(),
        };
        let plan = AggregationPlan::new(&layout, &context(&[(1, 10), (2, 10)])).expect("a plan");
        (layout, plan)
    }

    #[test]
    fn the_working_set_counts_the_tile_result_slots_and_not_the_table_results() {
        let (layout, plan) = summed_fixture(&SUMMED);

        let key_bytes = layout.keys.get_array_memory_size() + 4 * size_of::<i32>();
        // Sample counts of 16 rows, the encode buffer and the writer column of the
        // 12-row entity table, the map and raw rows of 10 raw rows, the gathered ranks,
        // and the 12 entity output rows of the series.
        let expected = 16 * 4 + 12 * SLOT_BYTES + (12 * 8 + 2) + 10 * (4 + 8) + 12 * 4 + 12 * 8;
        for workers in [1, 3] {
            let scratch = workers * EstimatorScratch::bytes(4);
            let (entity, _) = family_working_set(&layout, &plan, 4, threads(workers));
            assert_eq!(
                entity.fixed_bytes - key_bytes - scratch,
                expected,
                "{workers} workers"
            );
        }
    }

    #[test]
    fn each_pass_takes_its_width_from_its_own_working_set() {
        let (layout, plan) = summed_fixture(&SUMMED);

        let (entity, grouped) = family_working_set(&layout, &plan, 4, threads(1));

        let decode_buffer = 10 * 8 + 2;
        let per_column = |series_rows: usize| series_rows * (4 * 8 + 384) + decode_buffer;
        assert_eq!(entity.per_column_bytes, per_column(10 + 12));
        assert_eq!(grouped.per_column_bytes, per_column(10 + 2 + 2));
        assert_eq!((entity.raw_rows, grouped.raw_rows), (10, 10));
    }

    #[test]
    fn the_working_set_counts_each_workers_decode_buffer() {
        let (layout, plan) = summed_fixture(&SUMMED);
        let scenarios = layout.scenario_ids.len();
        let buffer = layout.rows * size_of::<f64>() + layout.rows.div_ceil(8);
        let widths = |workers| {
            let (entity, grouped) = family_working_set(&layout, &plan, scenarios, threads(workers));
            [entity.per_column_bytes, grouped.per_column_bytes]
        };

        for workers in 2..=scenarios + 2 {
            let step = if workers <= scenarios { buffer } else { 0 };
            assert_eq!(
                widths(workers),
                widths(workers - 1).map(|bytes| bytes + step),
                "{workers} workers"
            );
        }
    }

    #[test]
    fn the_working_set_counts_the_carried_group_sums() {
        // Stage 0 has two blocks under bus 10, so 3 groups in each grouped table;
        // stage 1 has one block, so 2 in each.
        let raw: Vec<Row> = vec![
            (0, Some(0), 1),
            (0, Some(1), 1),
            (0, Some(0), 2),
            (0, Some(1), 2),
            (1, Some(0), 1),
        ];
        let (layout, plan) = fixture(&MIXED, &raw);
        assert_eq!(plan.summed_positions().len(), 2);
        let rows = |g: Option<&GroupedPlan>| g.expect("a grouped table").rows();
        let grouped_rows = rows(plan.by_bus.as_ref()) + rows(plan.system.as_ref());

        for scenarios in [4, 7] {
            let (entity, grouped) = family_working_set(&layout, &plan, scenarios, threads(1));
            let outputs = |rows: usize| rows * size_of::<usize>();
            assert_eq!(
                grouped.fixed_bytes - outputs(grouped_rows),
                entity.fixed_bytes - outputs(plan.entity.rows()) + (3 + 3) * scenarios * 2 * 24,
                "{scenarios} scenarios"
            );
        }
    }

    #[test]
    fn an_entity_stage_larger_than_the_row_budget_is_a_tile_of_its_own() {
        // Plan order: (0, 1) with its stage row and two blocks, then (0, 2), (1, 1), (1, 2).
        let raw: Vec<Row> = vec![
            (0, Some(0), 2),
            (0, None, 1),
            (0, Some(0), 1),
            (0, Some(1), 1),
            (1, None, 1),
            (1, None, 2),
        ];
        let (_, plan) = fixture(&SUMMED, &raw);

        let tiles: Vec<_> = row_tiles(&plan.entity, 1).collect();
        assert_eq!(tiles, [0..1, 1..2, 2..3, 3..4]);
        let mut rows = Vec::new();
        plan.entity.raw_rows(tiles[0].clone(), &mut rows);
        assert_eq!(rows, [1, 2, 3]);
        assert_eq!(
            row_tiles(&plan.entity, 2).collect::<Vec<_>>(),
            [0..1, 1..3, 3..4]
        );
        assert_eq!(
            row_tiles(&plan.entity, usize::MAX).collect::<Vec<_>>(),
            vec![0..4]
        );
    }

    #[test]
    fn the_grouped_pass_reads_each_summed_column_once() {
        let (_, plan) = summed_fixture(&MIXED);

        let summed = plan.summed_positions();

        assert_eq!(summed, [0, 2]);
        for width in [1, 2, summed.len()] {
            let tiles = plan_tiles(&summed, width);
            assert!(tiles.iter().all(|tile| tile.len() <= width));
            assert_eq!(tiles.concat(), summed, "width {width}");
        }
    }
}
