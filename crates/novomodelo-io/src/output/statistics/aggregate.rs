//! Per-scenario series of a tile: each entity's stage row from its block rows, and
//! the entity sums of the by-bus and system tables.

use std::cmp::Ordering;
use std::fmt::Display;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Int32Array, UInt64Array};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Int32Type, Schema};
use arrow::record_batch::RecordBatch;

use super::families::{BusSource, EntityKind};
use super::keys::FamilyLayout;
use super::tile::Tile;
use super::{BlockRule, ColumnRule, EntityRule, StatisticsContext, StatisticsError};
use crate::compensated_sum::NeumaierSum;

/// How the output rows of a family's tables come from its raw rows, built once per
/// family. Entity rows are the raw rows passed through, then one derived stage
/// row per (stage, entity) that has block rows. Grouped rows are the block groups,
/// then one stage row per group of stage and bus.
pub(crate) struct AggregationPlan {
    rules: Vec<ColumnRule>,
    /// Entity-summed measures before each measure position, one more entry than measures.
    sums_before: Vec<usize>,
    pub(crate) entity: EntityPlan,
    pub(crate) by_bus: Option<GroupedPlan>,
    pub(crate) system: Option<GroupedPlan>,
}

pub(crate) struct EntityPlan {
    pub(crate) keys: RecordBatch,
    passed: Vec<usize>,
    derived: Vec<DerivedStageRow>,
    block_rows: Vec<usize>,
    block_hours: Vec<f64>,
}

struct DerivedStageRow {
    stage_row: Option<usize>,
    blocks: Range<usize>,
    hours: f64,
}

pub(crate) struct GroupedPlan {
    pub(crate) keys: RecordBatch,
    members: Vec<usize>,
    block_members: Vec<Range<usize>>,
    block_hours: Vec<f64>,
    stage_rows: Vec<GroupedStageRow>,
    stage_members: Vec<Option<usize>>,
}

struct GroupedStageRow {
    blocks: Range<usize>,
    hours: f64,
    members: Range<usize>,
}

impl EntityPlan {
    pub(crate) fn rows(&self) -> usize {
        self.passed.len() + self.derived.len()
    }

    fn fill(&self, rule: BlockRule, src: &[f64], scenarios: usize, dst: &mut [f64]) {
        for (o, &r) in self.passed.iter().enumerate() {
            dst[o * scenarios..(o + 1) * scenarios]
                .copy_from_slice(&src[r * scenarios..(r + 1) * scenarios]);
        }
        let first = self.passed.len();
        for (j, row) in self.derived.iter().enumerate() {
            for s in 0..scenarios {
                let stage = row.stage_row.map(|r| src[r * scenarios + s]);
                let terms = row
                    .blocks
                    .clone()
                    .map(|i| (src[self.block_rows[i] * scenarios + s], self.block_hours[i]));
                dst[(first + j) * scenarios + s] = derive(rule, stage, terms, row.hours);
            }
        }
    }
}

impl GroupedPlan {
    pub(crate) fn rows(&self) -> usize {
        self.block_members.len() + self.stage_rows.len()
    }

    fn fill(&self, rule: BlockRule, src: &[f64], scenarios: usize, dst: &mut [f64]) {
        for (b, members) in self.block_members.iter().enumerate() {
            for s in 0..scenarios {
                dst[b * scenarios + s] = sum(self.members[members.clone()]
                    .iter()
                    .map(|&r| src[r * scenarios + s]));
            }
        }
        let first = self.block_members.len();
        for (j, row) in self.stage_rows.iter().enumerate() {
            for s in 0..scenarios {
                dst[(first + j) * scenarios + s] = match rule {
                    BlockRule::Stage => sum(self.stage_members[row.members.clone()]
                        .iter()
                        .map(|r| r.map_or(f64::NAN, |r| src[r * scenarios + s]))),
                    BlockRule::Sum | BlockRule::HoursWeightedMean => {
                        let terms = row
                            .blocks
                            .clone()
                            .map(|b| (dst[b * scenarios + s], self.block_hours[b]));
                        derive(rule, None, terms, row.hours)
                    }
                    // No registered column combines "stage, else hwm" with an entity sum
                    // (families.rs registry test).
                    BlockRule::StageElseHoursWeightedMean | BlockRule::NotAggregated => f64::NAN,
                };
            }
        }
    }
}

/// Neumaier sum, NaN when any term is NaN.
fn sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut total = NeumaierSum::new();
    for x in terms {
        if x.is_nan() {
            return f64::NAN;
        }
        total.add(x);
    }
    total.total()
}

/// Hours-weighted mean over (value, hours) terms, NaN when any value is NaN or the
/// hours total zero.
#[allow(clippy::float_cmp)]
fn hours_weighted_mean(terms: impl Iterator<Item = (f64, f64)>, hours: f64) -> f64 {
    let mut weighted = NeumaierSum::new();
    for (x, h) in terms {
        if x.is_nan() {
            return f64::NAN;
        }
        weighted.add(h * x);
    }
    if hours == 0.0 {
        f64::NAN
    } else {
        weighted.total() / hours
    }
}

fn derive(
    rule: BlockRule,
    stage: Option<f64>,
    terms: impl Iterator<Item = (f64, f64)>,
    hours: f64,
) -> f64 {
    match rule {
        BlockRule::Sum => sum(terms.map(|(x, _)| x)),
        BlockRule::HoursWeightedMean => hours_weighted_mean(terms, hours),
        BlockRule::Stage => stage.unwrap_or(f64::NAN),
        BlockRule::StageElseHoursWeightedMean => match stage {
            Some(x) if !x.is_nan() => x,
            _ => hours_weighted_mean(terms, hours),
        },
        BlockRule::NotAggregated => f64::NAN,
    }
}

struct RawKeys<'a> {
    stage: &'a [i32],
    block: &'a Int32Array,
    entity: Vec<&'a [i32]>,
}

impl RawKeys<'_> {
    fn block(&self, row: usize) -> Option<i32> {
        self.block.is_valid(row).then(|| self.block.value(row))
    }

    fn cmp_entity(&self, a: usize, b: usize) -> Ordering {
        self.entity.iter().fold(Ordering::Equal, |ord, column| {
            ord.then(column[a].cmp(&column[b]))
        })
    }

    fn same_entity(&self, a: usize, b: usize) -> bool {
        self.stage[a] == self.stage[b] && self.cmp_entity(a, b) == Ordering::Equal
    }
}

struct EntityRows {
    stage: i32,
    representative: usize,
    stage_row: Option<usize>,
    blocks: Range<usize>,
}

struct BlockCell {
    stage: i32,
    bus: i32,
    block: i32,
    entity: usize,
    row: usize,
    hours: f64,
}

fn key_error(layout: &FamilyLayout, message: impl Display) -> StatisticsError {
    StatisticsError::UnexpectedSchema {
        path: layout.files.first().cloned().unwrap_or_default(),
        message: message.to_string(),
    }
}

fn int32_column<'a>(
    layout: &'a FamilyLayout,
    name: &str,
) -> Result<&'a Int32Array, StatisticsError> {
    layout
        .keys
        .column_by_name(name)
        .and_then(|column| column.as_primitive_opt::<Int32Type>())
        .ok_or_else(|| key_error(layout, format!("key column {name} is not Int32")))
}

fn entity_key_column(kind: EntityKind) -> &'static str {
    match kind {
        EntityKind::Thermal => "thermal_id",
        EntityKind::PumpingStation => "pumping_station_id",
        EntityKind::Contract => "contract_id",
        EntityKind::NonControllable => "non_controllable_id",
    }
}

fn entity_keys(
    layout: &FamilyLayout,
    keys: &RawKeys,
    rows: &[usize],
    passed: usize,
) -> Result<RecordBatch, StatisticsError> {
    let indices = UInt64Array::from_iter_values(rows.iter().map(|&r| r as u64));
    let schema = layout.keys.schema();
    let mut columns = layout
        .keys
        .columns()
        .iter()
        .map(|column| take(column.as_ref(), &indices, None))
        .collect::<Result<Vec<ArrayRef>, _>>()
        .map_err(|e| key_error(layout, e))?;
    let block_index = schema
        .index_of("block_id")
        .map_err(|e| key_error(layout, e))?;
    columns[block_index] = Arc::new(
        rows.iter()
            .enumerate()
            .map(|(o, &r)| if o < passed { keys.block(r) } else { None })
            .collect::<Int32Array>(),
    );
    RecordBatch::try_new(schema, columns).map_err(|e| key_error(layout, e))
}

fn grouped_keys(
    layout: &FamilyLayout,
    cells: &[(i32, i32, Option<i32>)],
    with_bus: bool,
) -> Result<RecordBatch, StatisticsError> {
    let mut fields = vec![
        Field::new("stage_id", DataType::Int32, false),
        Field::new("block_id", DataType::Int32, true),
    ];
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values(cells.iter().map(|c| c.0))),
        Arc::new(cells.iter().map(|c| c.2).collect::<Int32Array>()),
    ];
    if with_bus {
        fields.push(Field::new("bus_id", DataType::Int32, false));
        columns.push(Arc::new(Int32Array::from_iter_values(
            cells.iter().map(|c| c.1),
        )));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).map_err(|e| key_error(layout, e))
}

impl AggregationPlan {
    /// Plans the output rows of `layout`'s family.
    ///
    /// # Errors
    ///
    /// `UnknownBlock` when a family with an hours-weighted rule has a block row whose
    /// hours the context lacks, `UnknownOwningBus` when an entity of a bus-sourced
    /// family has no owning bus, and `UnexpectedSchema` for a key column that is not
    /// Int32.
    pub(crate) fn new(
        layout: &FamilyLayout,
        context: &StatisticsContext,
    ) -> Result<Self, StatisticsError> {
        let family = layout.family;
        let schema = (family.schema)();
        let rules: Vec<ColumnRule> = schema
            .fields()
            .iter()
            .filter_map(|f| family.rules.iter().find(|r| r.column == f.name()).copied())
            .collect();
        debug_assert_eq!(rules.len(), layout.measures.len());
        let mut sums_before = vec![0];
        for rule in &rules {
            let last = sums_before.last().copied().unwrap_or_default();
            sums_before.push(last + usize::from(rule.entity == EntityRule::Sum));
        }

        if !family.keys.contains(&"block_id") {
            return Ok(Self {
                rules,
                sums_before,
                entity: EntityPlan {
                    keys: layout.keys.clone(),
                    passed: (0..layout.rows).collect(),
                    derived: Vec::new(),
                    block_rows: Vec::new(),
                    block_hours: Vec::new(),
                },
                by_bus: None,
                system: None,
            });
        }

        let needs_hours = rules.iter().any(|r| {
            matches!(
                r.block,
                BlockRule::HoursWeightedMean | BlockRule::StageElseHoursWeightedMean
            )
        });
        let keys = RawKeys {
            stage: &int32_column(layout, "stage_id")?.values()[..],
            block: int32_column(layout, "block_id")?,
            entity: family
                .keys
                .iter()
                .filter(|&&name| name != "stage_id" && name != "block_id")
                .map(|&name| int32_column(layout, name).map(|column| &column.values()[..]))
                .collect::<Result<_, _>>()?,
        };

        let mut order: Vec<usize> = (0..layout.rows).collect();
        order.sort_unstable_by(|&a, &b| {
            keys.stage[a]
                .cmp(&keys.stage[b])
                .then_with(|| keys.cmp_entity(a, b))
                .then_with(|| keys.block(a).cmp(&keys.block(b)))
        });
        let mut entities = Vec::new();
        let mut block_rows = Vec::new();
        let mut block_hours = Vec::new();
        for run in order.chunk_by(|&a, &b| keys.same_entity(a, b)) {
            let (stage_row, blocks) = match keys.block(run[0]) {
                None => (Some(run[0]), &run[1..]),
                Some(_) => (None, run),
            };
            let start = block_rows.len();
            for &row in blocks {
                let stage_id = keys.stage[row];
                let block_id = keys.block(row).unwrap_or_default();
                block_hours.push(match context.block_hours(stage_id, block_id) {
                    Some(hours) => hours,
                    None if needs_hours => {
                        return Err(StatisticsError::UnknownBlock { stage_id, block_id });
                    }
                    None => 0.0,
                });
                block_rows.push(row);
            }
            entities.push(EntityRows {
                stage: keys.stage[run[0]],
                representative: blocks.first().copied().unwrap_or(run[0]),
                stage_row,
                blocks: start..block_rows.len(),
            });
        }

        let mut replaced = vec![false; layout.rows];
        let mut derived = Vec::new();
        let mut derived_rows = Vec::new();
        for entity in entities.iter().filter(|e| !e.blocks.is_empty()) {
            if let Some(row) = entity.stage_row {
                replaced[row] = true;
            }
            let mut hours = NeumaierSum::new();
            for &h in &block_hours[entity.blocks.clone()] {
                hours.add(h);
            }
            derived.push(DerivedStageRow {
                stage_row: entity.stage_row,
                blocks: entity.blocks.clone(),
                hours: hours.total(),
            });
            derived_rows.push(entity.representative);
        }
        let mut rows: Vec<usize> = (0..layout.rows).filter(|&r| !replaced[r]).collect();
        let passed = rows.len();
        rows.extend(derived_rows);
        let entity_plan = EntityPlan {
            keys: entity_keys(layout, &keys, &rows, passed)?,
            passed: rows[..passed].to_vec(),
            derived,
            block_rows,
            block_hours,
        };

        let by_bus = family
            .by_bus
            .map(|source| {
                let bus_of = |entity: &EntityRows| -> Result<i32, StatisticsError> {
                    let row = entity.representative;
                    match source {
                        BusSource::RowColumn(name) => Ok(int32_column(layout, name)?.value(row)),
                        BusSource::OwningBus(kind) => {
                            let entity_id =
                                int32_column(layout, entity_key_column(kind))?.value(row);
                            context.owning_bus(kind, entity_id).ok_or_else(|| {
                                StatisticsError::UnknownOwningBus {
                                    family: family.subpath.to_owned(),
                                    entity_id,
                                }
                            })
                        }
                    }
                };
                grouped_plan(layout, &keys, &entities, &entity_plan, &bus_of, true)
            })
            .transpose()?;
        let system = family
            .system
            .then(|| grouped_plan(layout, &keys, &entities, &entity_plan, &|_| Ok(0), false))
            .transpose()?;
        Ok(Self {
            rules,
            sums_before,
            entity: entity_plan,
            by_bus,
            system,
        })
    }

    pub(crate) fn rules(&self) -> &[ColumnRule] {
        &self.rules
    }

    /// Positions in the by-bus and system tables of the entity-summed measures among `columns`.
    pub(crate) fn summed_range(&self, columns: Range<usize>) -> Range<usize> {
        self.sums_before[columns.start]..self.sums_before[columns.end]
    }
}

fn grouped_plan(
    layout: &FamilyLayout,
    keys: &RawKeys,
    entities: &[EntityRows],
    entity_plan: &EntityPlan,
    bus_of: &dyn Fn(&EntityRows) -> Result<i32, StatisticsError>,
    with_bus: bool,
) -> Result<GroupedPlan, StatisticsError> {
    let mut cells = Vec::new();
    let mut stages = Vec::new();
    for (index, entity) in entities.iter().enumerate() {
        if entity.blocks.is_empty() {
            continue;
        }
        let bus = bus_of(entity)?;
        stages.push((entity.stage, bus, index));
        for i in entity.blocks.clone() {
            let row = entity_plan.block_rows[i];
            cells.push(BlockCell {
                stage: entity.stage,
                bus,
                block: keys.block(row).unwrap_or_default(),
                entity: index,
                row,
                hours: entity_plan.block_hours[i],
            });
        }
    }
    cells.sort_unstable_by_key(|c| (c.stage, c.bus, c.block, c.entity));
    stages.sort_unstable();

    let mut members = Vec::new();
    let mut block_members = Vec::new();
    let mut block_hours = Vec::new();
    let mut block_keys = Vec::new();
    for run in cells.chunk_by(|a, b| (a.stage, a.bus, a.block) == (b.stage, b.bus, b.block)) {
        let start = members.len();
        members.extend(run.iter().map(|c| c.row));
        block_members.push(start..members.len());
        block_hours.push(run[0].hours);
        block_keys.push((run[0].stage, run[0].bus, Some(run[0].block)));
    }

    let mut stage_rows = Vec::new();
    let mut stage_members = Vec::new();
    let mut stage_keys = Vec::new();
    for run in stages.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let (stage, bus, _) = run[0];
        let first = block_keys.partition_point(|k| (k.0, k.1) < (stage, bus));
        let last = block_keys.partition_point(|k| (k.0, k.1) <= (stage, bus));
        let mut hours = NeumaierSum::new();
        for &h in &block_hours[first..last] {
            hours.add(h);
        }
        let start = stage_members.len();
        stage_members.extend(run.iter().map(|&(_, _, e)| entities[e].stage_row));
        stage_rows.push(GroupedStageRow {
            blocks: first..last,
            hours: hours.total(),
            members: start..stage_members.len(),
        });
        stage_keys.push((stage, bus, None));
    }
    block_keys.extend(stage_keys);
    Ok(GroupedPlan {
        keys: grouped_keys(layout, &block_keys, with_bus)?,
        members,
        block_members,
        block_hours,
        stage_rows,
        stage_members,
    })
}

/// The values of one table over the target columns of a tile, laid out
/// `values[(k * rows + r) * scenarios + s]` for target column `k`, output row `r`
/// and scenario position `s`, with NaN for null. Target columns are the tile's
/// measures for the entity table and its entity-summed measures for the others.
#[derive(Debug, Default)]
pub(crate) struct TableSeries {
    pub(crate) rows: usize,
    pub(crate) scenarios: usize,
    pub(crate) values: Vec<f64>,
}

impl TableSeries {
    fn reset(&mut self, columns: usize, rows: usize, scenarios: usize) {
        self.rows = rows;
        self.scenarios = scenarios;
        self.values.resize(columns * rows * scenarios, f64::NAN);
    }

    fn column_mut(&mut self, k: usize) -> &mut [f64] {
        let width = self.rows * self.scenarios;
        &mut self.values[k * width..(k + 1) * width]
    }
}

#[derive(Debug, Default)]
pub(crate) struct TileSeries {
    pub(crate) entity: TableSeries,
    pub(crate) by_bus: TableSeries,
    pub(crate) system: TableSeries,
}

/// Fills `out` with the per-scenario series of every table for the columns of
/// `tile`, allocating only while a buffer grows.
pub(crate) fn aggregate_tile(plan: &AggregationPlan, tile: &Tile, out: &mut TileSeries) {
    let scenarios = tile.scenarios;
    let summed = plan.summed_range(tile.columns.clone());
    out.entity
        .reset(tile.columns.len(), plan.entity.rows(), scenarios);
    out.by_bus.reset(
        summed.len(),
        plan.by_bus.as_ref().map_or(0, GroupedPlan::rows),
        scenarios,
    );
    out.system.reset(
        summed.len(),
        plan.system.as_ref().map_or(0, GroupedPlan::rows),
        scenarios,
    );
    let width = tile.rows * scenarios;
    for (c, m) in tile.columns.clone().enumerate() {
        let rule = plan.rules[m];
        let src = &tile.values[c * width..(c + 1) * width];
        plan.entity
            .fill(rule.block, src, scenarios, out.entity.column_mut(c));
        if rule.entity == EntityRule::Sum {
            let k = plan.sums_before[m] - summed.start;
            if let Some(grouped) = &plan.by_bus {
                grouped.fill(rule.block, src, scenarios, out.by_bus.column_mut(k));
            }
            if let Some(grouped) = &plan.system {
                grouped.fill(rule.block, src, scenarios, out.system.column_mut(k));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::ops::Range;
    use std::sync::Arc;

    use arrow::array::{Array, ArrayRef, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use novomodelo_core::{Block, EntityId, Stage, SystemBuilder};

    use super::{AggregationPlan, TableSeries, TileSeries, aggregate_tile};
    use crate::output::statistics::keys::FamilyLayout;
    use crate::output::statistics::tile::Tile;
    use crate::output::statistics::{
        FamilyStatistics, STATISTICS_FAMILIES, StatisticsContext, StatisticsError,
    };
    use crate::test_support::output::simulation::{make_hydro, make_stage};
    use crate::test_support::{make_bus_with_deficit, make_thermal};

    const NAN: f64 = f64::NAN;

    fn family(subpath: &str) -> &'static FamilyStatistics {
        STATISTICS_FAMILIES
            .iter()
            .find(|family| family.subpath == subpath)
            .expect("the subpath is registered")
    }

    fn rule_columns(subpath: &str) -> Vec<String> {
        let rules = family(subpath).rules;
        (family(subpath).schema)()
            .fields()
            .iter()
            .filter(|f| rules.iter().any(|rule| rule.column == f.name()))
            .map(|f| f.name().clone())
            .collect()
    }

    fn position(subpath: &str, column: &str) -> usize {
        rule_columns(subpath)
            .iter()
            .position(|name| name == column)
            .expect("a rule column")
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

    /// Raw rows as (stage, block, entity); the entity column is absent for `None`.
    fn layout(
        subpath: &str,
        entity: Option<&str>,
        rows: &[(i32, Option<i32>, i32)],
    ) -> FamilyLayout {
        let mut fields = vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("block_id", DataType::Int32, true),
        ];
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.0))),
            Arc::new(rows.iter().map(|r| r.1).collect::<Int32Array>()),
        ];
        if let Some(name) = entity {
            fields.push(Field::new(name, DataType::Int32, false));
            columns.push(Arc::new(Int32Array::from_iter_values(
                rows.iter().map(|r| r.2),
            )));
        }
        FamilyLayout {
            family: family(subpath),
            rows: rows.len(),
            keys: RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
                .expect("the columns match the schema"),
            measures: vec![0; rule_columns(subpath).len()],
            scenario_ids: Vec::new(),
            files: Vec::new(),
            footers: Vec::new(),
        }
    }

    fn tile(
        columns: Range<usize>,
        rows: usize,
        scenarios: usize,
        value: impl Fn(usize, usize, usize) -> f64,
    ) -> Tile {
        let values = columns
            .clone()
            .flat_map(|m| {
                let value = &value;
                (0..rows).flat_map(move |r| (0..scenarios).map(move |s| value(m, r, s)))
            })
            .collect();
        Tile {
            columns,
            rows,
            scenarios,
            values,
        }
    }

    fn aggregate(
        layout: &FamilyLayout,
        context: &StatisticsContext,
        tile: &Tile,
    ) -> (AggregationPlan, TileSeries) {
        let plan = AggregationPlan::new(layout, context).expect("the plan builds");
        let mut out = TileSeries::default();
        aggregate_tile(&plan, tile, &mut out);
        (plan, out)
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

    fn at(series: &TableSeries, k: usize, row: usize) -> &[f64] {
        let start = (k * series.rows + row) * series.scenarios;
        &series.values[start..start + series.scenarios]
    }

    fn nulls(values: &[f64]) -> Vec<bool> {
        values.iter().map(|v| v.is_nan()).collect()
    }

    #[test]
    fn stage_rows_apply_each_block_rule_scenario_by_scenario() {
        let thermals = [(7, 10), (2, 10)];
        let context = context(&thermals);
        let rows: Vec<(i32, Option<i32>, i32)> = (0..2)
            .flat_map(|stage| {
                [7, 2]
                    .into_iter()
                    .flat_map(move |t| (0..3).map(move |b| (stage, Some(b), t)))
            })
            .collect();
        let layout = layout("thermals", Some("thermal_id"), &rows);
        let data = |r: usize, s: usize| match (r, s) {
            (0..=2, 0) => [10.0, 20.0, 30.0][r],
            (0..=2, _) => [1.0, 2.0, 3.0][r],
            (9..=11, 0) => 4.0,
            (9..=11, _) => [0.0, 3.0, 0.0][r - 9],
            _ => 1.0,
        };
        let key = |stage, block, thermal| {
            [
                ("stage_id", Some(stage)),
                ("block_id", block),
                ("thermal_id", Some(thermal)),
            ]
        };

        let mean = position("thermals", "generation_mw");
        let (plan, out) = aggregate(
            &layout,
            &context,
            &tile(mean..mean + 1, 12, 2, |_, r, s| data(r, s)),
        );
        let keys = &plan.entity.keys;
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(0, None, 7))),
            [140.0 / 6.0, 14.0 / 6.0]
        );
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(1, None, 2))),
            [24.0 / 6.0, 1.0]
        );
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(0, Some(1), 7))),
            [20.0, 2.0]
        );

        let energy = position("thermals", "generation_mwh");
        let (plan, out) = aggregate(
            &layout,
            &context,
            &tile(energy..energy + 1, 12, 2, |_, r, s| data(r, s)),
        );
        let keys = &plan.entity.keys;
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(0, None, 7))),
            [60.0, 6.0]
        );
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(1, None, 2))),
            [12.0, 3.0]
        );

        let generic = layout_generic();
        let slack = position("violations/generic", "slack_value");
        let (plan, out) = aggregate(
            &generic,
            &context,
            &tile(slack..slack + 1, 2, 2, |_, _, _| 5.0),
        );
        let stage_row = row_of(
            &plan.entity.keys,
            &[
                ("stage_id", Some(0)),
                ("block_id", None),
                ("constraint_id", Some(1)),
            ],
        );
        assert_eq!(nulls(at(&out.entity, 0, stage_row)), [true, true]);
        let pass = row_of(
            &plan.entity.keys,
            &[
                ("stage_id", Some(0)),
                ("block_id", Some(1)),
                ("constraint_id", Some(1)),
            ],
        );
        assert_eq!(at(&out.entity, 0, pass), [5.0, 5.0]);
    }

    fn layout_generic() -> FamilyLayout {
        layout(
            "violations/generic",
            Some("constraint_id"),
            &[(0, Some(0), 1), (0, Some(1), 1)],
        )
    }

    #[test]
    fn stage_rules_read_the_raw_stage_row() {
        let context = context(&[]);
        let mut rows = Vec::new();
        for stage in 0..2 {
            rows.push((stage, None, 1));
            rows.extend((0..3).map(|b| (stage, Some(b), 1)));
            rows.extend((0..3).map(|b| (stage, Some(b), 2)));
        }
        // Rows of one stage: entity 1 stage row, its three blocks, entity 2's three blocks.
        let layout = layout("hydros", Some("hydro_id"), &rows);
        let key = |stage, block, hydro| {
            [
                ("stage_id", Some(stage)),
                ("block_id", block),
                ("hydro_id", Some(hydro)),
            ]
        };

        let stage_column = position("hydros", "storage_final_hm3");
        let raw = |r: usize, s: usize| match r {
            0 => [5.0, 6.0][s],
            7 => [8.0, 9.0][s],
            _ => 100.0,
        };
        let (plan, out) = aggregate(
            &layout,
            &context,
            &tile(stage_column..stage_column + 1, 14, 2, |_, r, s| raw(r, s)),
        );
        let keys = &plan.entity.keys;
        let null_block_rows = (0..keys.num_rows())
            .filter(|&r| {
                keys.column_by_name("block_id")
                    .is_some_and(|b| b.is_null(r))
            })
            .count();
        assert_eq!(null_block_rows, 4);
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(0, None, 1))),
            [5.0, 6.0]
        );
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(1, None, 1))),
            [8.0, 9.0]
        );
        assert_eq!(
            nulls(at(&out.entity, 0, row_of(keys, &key(0, None, 2)))),
            [true, true]
        );

        let else_column = position("hydros", "water_value_per_hm3");
        let raw = |r: usize, s: usize| match r {
            0 => [7.0, 7.5][s],
            8..=10 => [2.0, 4.0, 6.0][r - 8],
            _ => NAN,
        };
        let (plan, out) = aggregate(
            &layout,
            &context,
            &tile(else_column..else_column + 1, 14, 2, |_, r, s| raw(r, s)),
        );
        let keys = &plan.entity.keys;
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(0, None, 1))),
            [7.0, 7.5]
        );
        assert_eq!(
            at(&out.entity, 0, row_of(keys, &key(1, None, 1))),
            [28.0 / 6.0, 28.0 / 6.0]
        );
    }

    #[test]
    fn a_null_term_makes_its_aggregate_null() {
        let context = context(&[(7, 10), (2, 10)]);
        let rows: Vec<(i32, Option<i32>, i32)> = [7, 2]
            .into_iter()
            .flat_map(|t| (0..3).map(move |b| (0, Some(b), t)))
            .collect();
        let layout = layout("thermals", Some("thermal_id"), &rows);
        let column = position("thermals", "generation_mw");
        let raw = |r: usize, s: usize| {
            if (r, s) == (1, 1) || (r, s) == (3, 2) {
                NAN
            } else {
                1.0
            }
        };
        let (plan, out) = aggregate(
            &layout,
            &context,
            &tile(column..column + 1, 6, 3, |_, r, s| raw(r, s)),
        );

        let keys = &plan.entity.keys;
        let entity_stage = |t| row_of(keys, &[("block_id", None), ("thermal_id", Some(t))]);
        assert_eq!(
            nulls(at(&out.entity, 0, entity_stage(7))),
            [false, true, false]
        );
        assert_eq!(
            nulls(at(&out.entity, 0, entity_stage(2))),
            [false, false, true]
        );

        for (table, series) in [
            (plan.by_bus.as_ref().expect("a by_bus table"), &out.by_bus),
            (plan.system.as_ref().expect("a system table"), &out.system),
        ] {
            let block0 = row_of(&table.keys, &[("block_id", Some(0))]);
            let block1 = row_of(&table.keys, &[("block_id", Some(1))]);
            let stage = row_of(&table.keys, &[("block_id", None)]);
            assert_eq!(nulls(at(series, 0, block0)), [false, false, true]);
            assert_eq!(nulls(at(series, 0, block1)), [false, true, false]);
            assert_eq!(nulls(at(series, 0, stage)), [false, true, true]);
            assert_eq!(at(series, 0, stage)[..1], [2.0]);
        }
    }

    #[test]
    fn bus_and_system_rows_sum_entities_before_the_block_rule() {
        let context = context(&[(7, 10), (2, 10), (5, 20)]);
        let rows: Vec<(i32, Option<i32>, i32)> = [7, 2, 5]
            .into_iter()
            .flat_map(|t| (0..3).map(move |b| (0, Some(b), t)))
            .collect();
        let thermals = layout("thermals", Some("thermal_id"), &rows);
        let column = position("thermals", "generation_mw");
        let raw = |r: usize| f64::from(u32::try_from(r + 1).expect("a small row"));
        let (plan, out) = aggregate(
            &thermals,
            &context,
            &tile(column..column + 1, 9, 1, |_, r, _| raw(r)),
        );

        let by_bus = plan.by_bus.as_ref().expect("a by_bus table");
        let bus_stage = |bus| row_of(&by_bus.keys, &[("block_id", None), ("bus_id", Some(bus))]);
        assert_eq!(at(&out.by_bus, 0, bus_stage(10)), [46.0 / 6.0]);
        assert_eq!(at(&out.by_bus, 0, bus_stage(20)), [50.0 / 6.0]);
        let system = plan.system.as_ref().expect("a system table");
        assert_eq!(
            at(&out.system, 0, row_of(&system.keys, &[("block_id", None)])),
            [96.0 / 6.0]
        );

        let unowned = layout("thermals", Some("thermal_id"), &[(0, Some(0), 3)]);
        let err = AggregationPlan::new(&unowned, &context).err();
        assert!(
            matches!(
                &err,
                Some(StatisticsError::UnknownOwningBus { entity_id: 3, .. })
            ),
            "{err:?}"
        );

        let hydro_rows: Vec<(i32, Option<i32>, i32)> = [3, 1]
            .into_iter()
            .flat_map(|h| std::iter::once((0, None, h)).chain((0..3).map(move |b| (0, Some(b), h))))
            .collect();
        let hydros = layout("hydros", Some("hydro_id"), &hydro_rows);
        let stored = position("hydros", "stored_energy_final_mwh");
        let raw = |r: usize, s: usize| match r {
            0 => [10.0, 20.0][s],
            4 => [1.0, 2.0][s],
            _ => NAN,
        };
        let (plan, out) = aggregate(
            &hydros,
            &context,
            &tile(stored..stored + 1, 8, 2, |_, r, s| raw(r, s)),
        );
        let system = plan.system.as_ref().expect("a system table");
        assert_eq!(
            at(&out.system, 0, row_of(&system.keys, &[("block_id", None)])),
            [11.0, 22.0]
        );
    }

    #[test]
    fn an_entity_with_only_a_raw_stage_row_keeps_it() {
        let context = context(&[]);
        let generic = layout(
            "violations/generic",
            Some("constraint_id"),
            &[(0, Some(0), 1), (0, Some(1), 1), (0, None, 2)],
        );
        let plan = AggregationPlan::new(&generic, &context).expect("the plan builds");
        let keys = &plan.entity.keys;
        assert_eq!(keys.num_rows(), 4);
        row_of(keys, &[("block_id", None), ("constraint_id", Some(1))]);
        row_of(keys, &[("block_id", None), ("constraint_id", Some(2))]);

        let costs = layout("costs", None, &[(0, None, 0), (1, None, 0)]);
        let plan = AggregationPlan::new(&costs, &context).expect("the plan builds");
        assert_eq!(plan.entity.keys.num_rows(), 2);
        assert_eq!(plan.entity.rows(), 2);
    }
}
