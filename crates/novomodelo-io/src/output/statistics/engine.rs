//! The statistics of a raw tree: per family a key pass, a tile plan, then per tile
//! a serial decode and the estimators on scoped workers.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::Path;
use std::thread;

use arrow::array::StructArray;
use arrow::record_batch::RecordBatch;

use super::aggregate::{AggregationPlan, GroupedPlan, TableSeries, TileSeries, aggregate_tile};
use super::estimators::{COUNT, EstimatorScratch, compute_series};
use super::keys::{FamilyLayout, verify_family};
use super::scenarios::{RawTree, ScenarioSet};
use super::tile::{Tile, TileWidth, WORKING_SET_BOUND_BYTES, plan_tiles, read_tile, tile_width};
use super::{
    EntityRule, FamilyStatistics, RawLayout, STATISTICS_FAMILIES, StatisticsContext,
    StatisticsError, TableKind,
};
use crate::output::schemas::SCENARIO_SUMMARY_RULES;

/// The statistics of one output table: `values[measure * rows + row]` in `measures`
/// order, with one `keys` row and one `sample_count` per output row.
pub(crate) struct TableResult {
    pub(crate) family: &'static FamilyStatistics,
    pub(crate) kind: TableKind,
    pub(crate) keys: RecordBatch,
    pub(crate) measures: Vec<&'static str>,
    pub(crate) values: Vec<[Option<f64>; 24]>,
    pub(crate) sample_count: Vec<i32>,
}

/// The two inputs of [`tile_width`] for one family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkingSet {
    pub(crate) fixed_bytes: usize,
    pub(crate) per_column_bytes: usize,
}

struct TableValues {
    rows: usize,
    values: Vec<[Option<f64>; 24]>,
}

impl TableValues {
    fn new(measures: usize, rows: usize) -> Self {
        Self {
            rows,
            values: vec![[None; 24]; measures * rows],
        }
    }

    /// Fills the slots of `measures` from `series`, whose first column is `measures.start`.
    fn compute(
        &mut self,
        measures: Range<usize>,
        series: &TableSeries,
        weights: Option<&[f64]>,
        scratches: &mut [EstimatorScratch],
    ) {
        debug_assert_eq!(series.rows, self.rows);
        let slots = &mut self.values[measures.start * self.rows..measures.end * self.rows];
        compute_on_workers(&series.values, series.scenarios, slots, weights, scratches);
    }

    #[allow(clippy::cast_possible_truncation)]
    fn finish(
        self,
        family: &'static FamilyStatistics,
        kind: TableKind,
        keys: RecordBatch,
        measures: Vec<&'static str>,
    ) -> TableResult {
        debug_assert_eq!(keys.num_rows(), self.rows);
        let mut largest = vec![0.0_f64; self.rows];
        for (i, slot) in self.values.iter().enumerate() {
            let row = i % self.rows;
            largest[row] = largest[row].max(slot[COUNT].unwrap_or(0.0));
        }
        TableResult {
            family,
            kind,
            keys,
            measures,
            values: self.values,
            sample_count: largest.into_iter().map(|count| count as i32).collect(),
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
    let summed = plan.summed_range(0..measures).len();
    let rows = |grouped: &Option<GroupedPlan>| grouped.as_ref().map_or(0, GroupedPlan::rows);
    [
        (measures, plan.entity.rows()),
        (summed, rows(&plan.by_bus)),
        (summed, rows(&plan.system)),
    ]
}

/// The result vectors count as fixed bytes because they live from the first tile
/// to the last, whatever the tile width.
pub(crate) fn family_working_set(
    layout: &FamilyLayout,
    plan: &AggregationPlan,
    scenarios: usize,
    threads: NonZeroUsize,
) -> WorkingSet {
    let shapes = table_shapes(plan);
    let results = shapes.iter().map(|&(measures, rows)| {
        measures
            .saturating_mul(rows)
            .saturating_mul(size_of::<[Option<f64>; 24]>())
            .saturating_add(rows.saturating_mul(size_of::<i32>()))
    });
    let footers = layout
        .footers
        .iter()
        .map(|footer| footer.metadata().memory_size());
    let fixed_bytes = [
        layout.keys.get_array_memory_size(),
        layout.scenario_ids.len().saturating_mul(size_of::<i32>()),
        threads
            .get()
            .saturating_mul(EstimatorScratch::bytes(scenarios)),
    ]
    .into_iter()
    .chain(footers)
    .chain(results)
    .fold(0, usize::saturating_add);
    let series_rows = shapes
        .iter()
        .filter(|&&(measures, _)| measures > 0)
        .map(|&(_, rows)| rows)
        .fold(layout.rows, usize::saturating_add);
    WorkingSet {
        fixed_bytes,
        per_column_bytes: series_rows
            .saturating_mul(scenarios)
            .saturating_mul(size_of::<f64>()),
    }
}

fn family_tables(
    layout: &FamilyLayout,
    context: &StatisticsContext,
    set: &ScenarioSet,
    threads: NonZeroUsize,
    width: TileWidth,
    scratches: &mut [EstimatorScratch],
) -> Result<Vec<TableResult>, StatisticsError> {
    let plan = AggregationPlan::new(layout, context)?;
    let weights = set.weights.as_deref();
    let [(measures, entity_rows), (summed, _), _] = table_shapes(&plan);
    let width = match width {
        TileWidth::FromBound => {
            let working_set = family_working_set(layout, &plan, layout.scenario_ids.len(), threads);
            tile_width(
                WORKING_SET_BOUND_BYTES,
                working_set.fixed_bytes,
                working_set.per_column_bytes,
            )
        }
        #[cfg(test)]
        TileWidth::Fixed(width) => width,
    };

    let mut entity = TableValues::new(measures, entity_rows);
    let mut by_bus = plan
        .by_bus
        .as_ref()
        .map(|g| TableValues::new(summed, g.rows()));
    let mut system = plan
        .system
        .as_ref()
        .map(|g| TableValues::new(summed, g.rows()));
    let mut tile = Tile::default();
    let mut series = TileSeries::default();
    for columns in plan_tiles(measures, width) {
        read_tile(layout, columns.clone(), &mut tile)?;
        aggregate_tile(&plan, &tile, &mut series);
        let tile_summed = plan.summed_range(columns.clone());
        entity.compute(columns, &series.entity, weights, scratches);
        if let Some(values) = &mut by_bus {
            values.compute(tile_summed.clone(), &series.by_bus, weights, scratches);
        }
        if let Some(values) = &mut system {
            values.compute(tile_summed, &series.system, weights, scratches);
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
    let family = layout.family;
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
    Ok(tables)
}

fn summary_table(
    family: &'static FamilyStatistics,
    set: &ScenarioSet,
    scratches: &mut [EstimatorScratch],
) -> TableResult {
    let measures = set.summary_columns.len();
    let series = TableSeries {
        rows: 1,
        scenarios: set.ids.len(),
        values: set.summary_columns.concat(),
    };
    let mut values = TableValues::new(measures, 1);
    values.compute(0..measures, &series, set.weights.as_deref(), scratches);
    let names = SCENARIO_SUMMARY_RULES
        .iter()
        .map(|rule| rule.column)
        .collect();
    let no_keys = RecordBatch::from(StructArray::new_empty_fields(1, None));
    values.finish(family, TableKind::Summary, no_keys, names)
}

/// Computes the statistics tables of `tree` and passes each to `sink`, walking
/// `STATISTICS_FAMILIES` in order and each family's tables in
/// [`FamilyStatistics::table_kinds`] order. A family's tables are passed right
/// after its last tile and before the next family is read, so no family's results
/// stay in memory while a later one is tiled.
///
/// # Errors
///
/// The first error of a key pass, a plan, a tile read or `sink`. Tables already
/// passed stay with the sink.
pub(crate) fn compute_tree<F>(
    output_dir: &Path,
    tree: RawTree,
    context: &StatisticsContext,
    set: &ScenarioSet,
    threads: NonZeroUsize,
    width: TileWidth,
    sink: &mut F,
) -> Result<(), StatisticsError>
where
    F: FnMut(TableResult) -> Result<(), StatisticsError>,
{
    let mut scratches: Vec<EstimatorScratch> = (0..threads.get())
        .map(|_| EstimatorScratch::with_capacity(set.ids.len()))
        .collect();
    for family in STATISTICS_FAMILIES {
        match family.layout {
            RawLayout::ScenarioRows => sink(summary_table(family, set, &mut scratches))?,
            RawLayout::ScenarioPartitions => {
                if set
                    .families
                    .iter()
                    .any(|read| read.subpath == family.subpath)
                {
                    let layout = verify_family(output_dir, tree, set, family)?;
                    for table in
                        family_tables(&layout, context, set, threads, width, &mut scratches)?
                    {
                        sink(table)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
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

    use super::{TableKind, TableResult, compute_tree, family_working_set};
    use crate::output::statistics::aggregate::AggregationPlan;
    use crate::output::statistics::estimators::{
        COUNT, EstimatorScratch, STATISTICS, compute_series,
    };
    use crate::output::statistics::families::{BusSource, EntityKind};
    use crate::output::statistics::keys::FamilyLayout;
    use crate::output::statistics::scenarios::{RawTree, ScenarioSet, resolve_scenario_set};
    use crate::output::statistics::tile::TileWidth;
    use crate::output::statistics::{
        BlockRule, ColumnRule, EntityRule, FamilyStatistics, RawLayout, STATISTICS_FAMILIES,
        StatisticsContext, StatisticsError,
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
        let (set, _) =
            resolve_scenario_set(dir.path(), RawTree::Simulation).expect("the summary resolves");
        set
    }

    fn run(
        dir: &TempDir,
        set: &ScenarioSet,
        context: &StatisticsContext,
        workers: usize,
        width: TileWidth,
    ) -> Result<Vec<TableResult>, StatisticsError> {
        let mut tables = Vec::new();
        compute_tree(
            dir.path(),
            RawTree::Simulation,
            context,
            set,
            threads(workers),
            width,
            &mut |table| {
                tables.push(table);
                Ok(())
            },
        )?;
        Ok(tables)
    }

    fn fingerprint(tables: &[TableResult]) -> Vec<Fingerprint> {
        tables
            .iter()
            .map(|t| {
                (
                    t.family.subpath,
                    t.kind,
                    t.keys.clone(),
                    t.measures.clone(),
                    t.values
                        .iter()
                        .map(|slot| slot.map(|v| v.map(f64::to_bits)))
                        .collect(),
                    t.sample_count.clone(),
                )
            })
            .collect()
    }

    fn table<'a>(tables: &'a [TableResult], subpath: &str, kind: TableKind) -> &'a TableResult {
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
                let tables = run(&dir, &set, &context, workers, TileWidth::FromBound)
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
    fn results_are_bit_identical_across_tile_widths() {
        let dir = TempDir::new().expect("temp dir");
        let set = write_tree(&dir, &uniform(&[0, 1, 2, 3, 4]), &FAMILIES, &varied);
        let context = study_context();
        assert!(FAMILIES.iter().all(|f| family(f.0).rules.len() > 2));

        let runs: Vec<Vec<Fingerprint>> = [
            TileWidth::Fixed(1),
            TileWidth::Fixed(2),
            TileWidth::FromBound,
        ]
        .into_iter()
        .map(|width| fingerprint(&run(&dir, &set, &context, 3, width).expect("the tree computes")))
        .collect();

        assert_eq!(runs[0], runs[1]);
        assert_eq!(runs[0], runs[2]);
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
            fingerprint(&run(&dir, &set, &context, 2, TileWidth::FromBound).expect("computes"))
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

        let tables = run(&dir, &set, &study_context(), 4, TileWidth::FromBound).expect("computes");

        let column = |t: &TableResult| {
            t.measures
                .iter()
                .position(|&m| m == "generation_mwh")
                .expect("a measure")
        };
        let at = |t: &TableResult, row: usize| t.values[column(t) * t.keys.num_rows() + row];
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

        let tables = run(&dir, &set, &study_context(), 2, TileWidth::FromBound).expect("computes");

        let summary = tables.last().expect("a table");
        assert_eq!(summary.kind, TableKind::Summary);
        assert_eq!(summary.family.subpath, "scenario_summary");
        assert_eq!(summary.keys.num_columns(), 0);
        assert_eq!(summary.measures, ["discounted_immediate_cost"]);
        let expected = direct(&[10.0, 12.0, 17.0], None);
        let bits = |slot: &[Option<f64>; 24]| slot.map(|v| v.map(f64::to_bits));
        assert_eq!(bits(&summary.values[0]), bits(&expected));
        assert_eq!(summary.values[0][statistic("mean")], Some(13.0));
        assert_eq!(summary.values[0][COUNT], Some(3.0));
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
            TileWidth::FromBound,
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

        let tables = run(&dir, &set, &study_context(), 2, TileWidth::FromBound).expect("computes");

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
        let unread = run(&dir, &set, &context, 2, TileWidth::FromBound).err();
        assert!(
            matches!(unread, Some(StatisticsError::NonFiniteValue { .. })),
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
            TileWidth::FromBound,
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

    #[test]
    fn the_fixed_bytes_cover_the_family_result_vectors() {
        let mut raw: Vec<Row> = vec![(0, Some(0), 1), (0, Some(0), 2)];
        raw.extend((1..=4).flat_map(|stage| [(stage, None, 1), (stage, None, 2)]));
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
            family: &SUMMED,
            rows: raw.len(),
            keys,
            measures: vec![3, 4, 5],
            scenario_ids: vec![0, 1, 2, 3],
            files: Vec::new(),
            footers: Vec::new(),
        };
        let plan = AggregationPlan::new(&layout, &context(&[(1, 10), (2, 10)])).expect("a plan");
        let grouped_rows = |g: Option<&crate::output::statistics::aggregate::GroupedPlan>| {
            g.expect("a grouped table").rows()
        };
        assert_eq!(
            (
                plan.entity.rows(),
                grouped_rows(plan.by_bus.as_ref()),
                grouped_rows(plan.system.as_ref())
            ),
            (12, 2, 2)
        );

        let key_bytes = layout.keys.get_array_memory_size() + 4 * size_of::<i32>();
        for workers in [1, 3] {
            let set = family_working_set(&layout, &plan, 4, threads(workers));
            let scratch = workers * EstimatorScratch::bytes(4);
            assert_eq!(
                set.fixed_bytes - key_bytes - scratch,
                16 * 3 * 384 + 16 * 4,
                "{workers} workers"
            );
            assert_eq!(set.per_column_bytes, (10 + 16) * 4 * 8);
        }
    }
}
