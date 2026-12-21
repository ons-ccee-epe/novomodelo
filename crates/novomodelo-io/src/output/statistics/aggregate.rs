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
    pub(crate) entity: EntityPlan,
    pub(crate) by_bus: Option<GroupedPlan>,
    pub(crate) system: Option<GroupedPlan>,
}

/// Entity output row `o` below `passed.len()` is raw row `passed[o]`, ascending;
/// the others are the derived stage rows of the units.
pub(crate) struct EntityPlan {
    pub(crate) keys: RecordBatch,
    passed: Vec<usize>,
    units: Vec<Unit>,
    derived: usize,
    block_rows: Vec<usize>,
    block_hours: Vec<f64>,
}

/// One entity-stage in plan order, (stage, entity), or one raw row of a family
/// without `block_id`. A row tile never splits a unit.
enum Unit {
    /// A raw row passed through: the stage row of an entity-stage without blocks, or a
    /// row of a family without `block_id`.
    Passed(usize),
    /// An entity-stage with block rows, which pass through, and a derived stage row.
    Derived(DerivedStageRow),
}

struct DerivedStageRow {
    row: usize,
    stage_row: Option<usize>,
    blocks: Range<usize>,
    hours: f64,
}

/// `members` are positions in the entity plan's `block_rows`, each block group's in
/// entity order; `stage_members` are entity-plan units.
pub(crate) struct GroupedPlan {
    pub(crate) keys: RecordBatch,
    members: Vec<usize>,
    block_members: Vec<Range<usize>>,
    block_hours: Vec<f64>,
    stage_rows: Vec<GroupedStageRow>,
    stage_members: Vec<usize>,
    stages: Vec<GroupStage>,
}

struct GroupedStageRow {
    blocks: Range<usize>,
    hours: f64,
    members: Range<usize>,
}

/// The block groups and stage rows of one stage, and the units its members span.
struct GroupStage {
    units: Range<usize>,
    blocks: Range<usize>,
    stage_rows: Range<usize>,
}

impl GroupStage {
    fn groups(&self) -> usize {
        self.blocks.len() + self.stage_rows.len()
    }
}

/// A Neumaier sum that remembers a NaN term, NaN then being its value.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CarriedSum {
    total: NeumaierSum,
    nan: bool,
}

impl CarriedSum {
    pub(crate) const fn new() -> Self {
        Self {
            total: NeumaierSum::new(),
            nan: false,
        }
    }

    fn add(&mut self, x: f64) {
        if x.is_nan() {
            self.nan = true;
        } else if !self.nan {
            self.total.add(x);
        }
    }

    fn value(&self) -> f64 {
        if self.nan {
            f64::NAN
        } else {
            self.total.total()
        }
    }
}

/// The sums of a grouped table carried across the row tiles of one column tile:
/// `next` is its first unfinished stage, open when `sums` holds its members so far,
/// laid out `sums[(c * groups + g) * scenarios + s]`.
#[derive(Debug, Default)]
pub(crate) struct GroupCarry {
    next: usize,
    open: bool,
    sums: Vec<CarriedSum>,
}

impl EntityPlan {
    pub(crate) fn rows(&self) -> usize {
        self.passed.len() + self.derived
    }

    pub(crate) fn units(&self) -> usize {
        self.units.len()
    }

    /// The raw rows of unit `u`.
    pub(crate) fn unit_rows(&self, u: usize) -> usize {
        match &self.units[u] {
            Unit::Passed(_) => 1,
            Unit::Derived(d) => usize::from(d.stage_row.is_some()) + d.blocks.len(),
        }
    }

    /// Replaces `rows` by the raw rows of `units`, ascending.
    pub(crate) fn raw_rows(&self, units: Range<usize>, rows: &mut Vec<usize>) {
        rows.clear();
        for unit in &self.units[units] {
            match unit {
                Unit::Passed(r) => rows.push(*r),
                Unit::Derived(d) => {
                    rows.extend(d.stage_row);
                    rows.extend_from_slice(&self.block_rows[d.blocks.clone()]);
                }
            }
        }
        rows.sort_unstable();
    }

    fn passed_row(&self, raw: usize) -> usize {
        let o = self.passed.partition_point(|&p| p < raw);
        debug_assert_eq!(self.passed.get(o), Some(&raw));
        o
    }

    fn stage_row(&self, u: usize) -> Option<usize> {
        match &self.units[u] {
            Unit::Passed(r) => Some(*r),
            Unit::Derived(d) => d.stage_row,
        }
    }

    /// The positions in `block_rows` of the block rows of `units`.
    fn block_span(&self, units: Range<usize>) -> Range<usize> {
        let blocks = |unit: &Unit| match unit {
            Unit::Passed(_) => None,
            Unit::Derived(d) => Some(d.blocks.clone()),
        };
        let units = &self.units[units];
        match (
            units.iter().find_map(blocks),
            units.iter().rev().find_map(blocks),
        ) {
            (Some(first), Some(last)) => first.start..last.end,
            _ => 0..0,
        }
    }

    /// Appends the output rows of `units` in the order [`Self::fill`] writes them.
    fn outputs(&self, units: Range<usize>, out: &mut Vec<usize>) {
        for unit in &self.units[units] {
            match unit {
                Unit::Passed(r) => out.push(self.passed_row(*r)),
                Unit::Derived(d) => {
                    out.extend(
                        self.block_rows[d.blocks.clone()]
                            .iter()
                            .map(|&r| self.passed_row(r)),
                    );
                    out.push(d.row);
                }
            }
        }
    }

    fn fill(&self, units: Range<usize>, rule: BlockRule, tile: &Tile, c: usize, dst: &mut [f64]) {
        let scenarios = tile.scenarios;
        let mut o = 0;
        let pass = |dst: &mut [f64], o: usize, raw: usize| {
            for (s, x) in dst[o * scenarios..(o + 1) * scenarios]
                .iter_mut()
                .enumerate()
            {
                *x = tile.value(c, raw, s);
            }
        };
        for unit in &self.units[units] {
            match unit {
                Unit::Passed(r) => {
                    pass(dst, o, *r);
                    o += 1;
                }
                Unit::Derived(d) => {
                    for &r in &self.block_rows[d.blocks.clone()] {
                        pass(dst, o, r);
                        o += 1;
                    }
                    let row = o * scenarios;
                    for s in 0..scenarios {
                        let stage = d.stage_row.map(|r| tile.value(c, r, s));
                        let terms = d
                            .blocks
                            .clone()
                            .map(|i| (tile.value(c, self.block_rows[i], s), self.block_hours[i]));
                        dst[row + s] = derive(rule, stage, terms, d.hours);
                    }
                    o += 1;
                }
            }
        }
    }
}

impl GroupedPlan {
    pub(crate) fn rows(&self) -> usize {
        self.block_members.len() + self.stage_rows.len()
    }

    fn largest_stage_groups(&self) -> usize {
        self.stages
            .iter()
            .map(GroupStage::groups)
            .max()
            .unwrap_or(0)
    }

    /// Adds the members of `units` to the sums of `carry` for the tile columns of
    /// `rules`, and fills `out` with the rows of the stages the tile finishes.
    #[allow(clippy::too_many_lines)]
    fn accumulate(
        &self,
        entity: &EntityPlan,
        rules: &[BlockRule],
        units: Range<usize>,
        tile: &Tile,
        carry: &mut GroupCarry,
        out: &mut TableSeries,
    ) {
        let scenarios = tile.scenarios;
        let blocks = entity.block_span(units.clone());
        let first = carry.next;
        let mut last = first;
        while self
            .stages
            .get(last)
            .is_some_and(|stage| stage.units.end <= units.end)
        {
            last += 1;
        }
        let open = self
            .stages
            .get(last)
            .is_some_and(|stage| stage.units.start < units.end);
        out.outputs.clear();
        for stage in &self.stages[first..last] {
            out.outputs.extend(stage.blocks.clone());
            out.outputs.extend(
                stage
                    .stage_rows
                    .clone()
                    .map(|j| self.block_members.len() + j),
            );
        }
        out.reset(rules.len(), scenarios);

        let mut row = 0;
        for k in first..last + usize::from(open) {
            let stage = &self.stages[k];
            let groups = stage.groups();
            let width = groups * scenarios;
            if !(carry.open && k == first) {
                carry.sums.clear();
                carry.sums.resize(rules.len() * width, CarriedSum::new());
            }
            for (c, &rule) in rules.iter().enumerate() {
                let sums = &mut carry.sums[c * width..(c + 1) * width];
                for g in stage.blocks.clone() {
                    let members = &self.members[self.block_members[g].clone()];
                    let from = members.partition_point(|&i| i < blocks.start);
                    let to = members.partition_point(|&i| i < blocks.end);
                    let at = (g - stage.blocks.start) * scenarios;
                    for &i in &members[from..to] {
                        let raw = entity.block_rows[i];
                        for (s, sum) in sums[at..at + scenarios].iter_mut().enumerate() {
                            sum.add(tile.value(c, raw, s));
                        }
                    }
                }
                if rule == BlockRule::Stage {
                    for (n, j) in stage.stage_rows.clone().enumerate() {
                        let members = &self.stage_members[self.stage_rows[j].members.clone()];
                        let from = members.partition_point(|&u| u < units.start);
                        let to = members.partition_point(|&u| u < units.end);
                        let at = (stage.blocks.len() + n) * scenarios;
                        for &u in &members[from..to] {
                            let sums = &mut sums[at..at + scenarios];
                            match entity.stage_row(u) {
                                Some(r) => {
                                    for (s, sum) in sums.iter_mut().enumerate() {
                                        sum.add(tile.value(c, r, s));
                                    }
                                }
                                None => sums.iter_mut().for_each(|sum| sum.add(f64::NAN)),
                            }
                        }
                    }
                }
                if k < last {
                    self.finish(stage, rule, sums, row, scenarios, out.column_mut(c));
                }
            }
            if k < last {
                row += groups;
            }
        }
        carry.next = last;
        carry.open = open;
    }

    /// Writes the rows of a finished `stage` from its sums at series row `row`.
    fn finish(
        &self,
        stage: &GroupStage,
        rule: BlockRule,
        sums: &[CarriedSum],
        row: usize,
        scenarios: usize,
        dst: &mut [f64],
    ) {
        let blocks = stage.blocks.len();
        for (g, sum) in sums[..blocks * scenarios].iter().enumerate() {
            dst[row * scenarios + g] = sum.value();
        }
        for (n, j) in stage.stage_rows.clone().enumerate() {
            let stage_row = &self.stage_rows[j];
            for s in 0..scenarios {
                let value = match rule {
                    BlockRule::Stage => sums[(blocks + n) * scenarios + s].value(),
                    BlockRule::Sum | BlockRule::HoursWeightedMean => {
                        let terms = stage_row.blocks.clone().map(|b| {
                            let r = row + b - stage.blocks.start;
                            (dst[r * scenarios + s], self.block_hours[b])
                        });
                        derive(rule, None, terms, stage_row.hours)
                    }
                    // No registered column combines "stage, else hwm" with an entity sum
                    // (families.rs registry test).
                    BlockRule::StageElseHoursWeightedMean | BlockRule::NotAggregated => f64::NAN,
                };
                dst[(row + blocks + n) * scenarios + s] = value;
            }
        }
    }
}

/// Neumaier sum, NaN when any term is NaN.
fn sum(terms: impl Iterator<Item = f64>) -> f64 {
    let mut total = CarriedSum::new();
    for x in terms {
        total.add(x);
    }
    total.value()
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
    index: usize,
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

        if !family.keys.contains(&"block_id") {
            return Ok(Self {
                rules,
                entity: EntityPlan {
                    keys: layout.keys.clone(),
                    passed: (0..layout.rows).collect(),
                    units: (0..layout.rows).map(Unit::Passed).collect(),
                    derived: 0,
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
        for entity in entities.iter().filter(|e| !e.blocks.is_empty()) {
            if let Some(row) = entity.stage_row {
                replaced[row] = true;
            }
        }
        let mut rows: Vec<usize> = (0..layout.rows).filter(|&r| !replaced[r]).collect();
        let passed = rows.len();
        let mut units = Vec::with_capacity(entities.len());
        for entity in &entities {
            if entity.blocks.is_empty() {
                units.push(Unit::Passed(entity.representative));
                continue;
            }
            let mut hours = NeumaierSum::new();
            for &h in &block_hours[entity.blocks.clone()] {
                hours.add(h);
            }
            units.push(Unit::Derived(DerivedStageRow {
                row: rows.len(),
                stage_row: entity.stage_row,
                blocks: entity.blocks.clone(),
                hours: hours.total(),
            }));
            rows.push(entity.representative);
        }
        let entity_plan = EntityPlan {
            keys: entity_keys(layout, &keys, &rows, passed)?,
            passed: rows[..passed].to_vec(),
            units,
            derived: rows.len() - passed,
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
            entity: entity_plan,
            by_bus,
            system,
        })
    }

    pub(crate) fn rules(&self) -> &[ColumnRule] {
        &self.rules
    }

    /// Over the grouped tables, the sum of each one's largest stage group count: the
    /// block groups and stage rows of one stage it carries across row tiles.
    pub(crate) fn carried_groups(&self) -> usize {
        [&self.by_bus, &self.system]
            .into_iter()
            .flatten()
            .map(GroupedPlan::largest_stage_groups)
            .sum()
    }

    /// The measure positions of the entity-summed measures, ascending.
    pub(crate) fn summed_positions(&self) -> Vec<usize> {
        (0..self.rules.len())
            .filter(|&m| self.rules[m].entity == EntityRule::Sum)
            .collect()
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
            cells.push(BlockCell {
                stage: entity.stage,
                bus,
                block: keys.block(entity_plan.block_rows[i]).unwrap_or_default(),
                entity: index,
                index: i,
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
        members.extend(run.iter().map(|c| c.index));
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
        stage_members.extend(run.iter().map(|&(_, _, e)| e));
        stage_rows.push(GroupedStageRow {
            blocks: first..last,
            hours: hours.total(),
            members: start..stage_members.len(),
        });
        stage_keys.push((stage, bus, None));
    }
    let mut group_stages = Vec::new();
    for run in stages.chunk_by(|a, b| a.0 == b.0) {
        let stage = run[0].0;
        let units = run.iter().map(|&(_, _, e)| e);
        let (first, last) = (units.clone().min(), units.max());
        group_stages.push(GroupStage {
            units: first.unwrap_or_default()..last.map_or(0, |e| e + 1),
            blocks: block_keys.partition_point(|k| k.0 < stage)
                ..block_keys.partition_point(|k| k.0 <= stage),
            stage_rows: stage_keys.partition_point(|k| k.0 < stage)
                ..stage_keys.partition_point(|k| k.0 <= stage),
        });
    }
    block_keys.extend(stage_keys);
    Ok(GroupedPlan {
        keys: grouped_keys(layout, &block_keys, with_bus)?,
        members,
        block_members,
        block_hours,
        stage_rows,
        stage_members,
        stages: group_stages,
    })
}

/// The values of one table over the columns of a tile, laid out
/// `values[(k * rows + i) * scenarios + s]` for tile column `k`, series row `i`,
/// which is output row `outputs[i]` of the table, and scenario position `s`, with
/// NaN for null.
#[derive(Debug, Default)]
pub(crate) struct TableSeries {
    pub(crate) outputs: Vec<usize>,
    pub(crate) scenarios: usize,
    pub(crate) values: Vec<f64>,
}

impl TableSeries {
    pub(crate) fn rows(&self) -> usize {
        self.outputs.len()
    }

    fn reset(&mut self, columns: usize, scenarios: usize) {
        self.scenarios = scenarios;
        self.values
            .resize(columns * self.rows() * scenarios, f64::NAN);
    }

    fn column_mut(&mut self, k: usize) -> &mut [f64] {
        let width = self.rows() * self.scenarios;
        &mut self.values[k * width..(k + 1) * width]
    }
}

/// Fills `out` with the entity table's series of the output rows of `units`, for
/// every column of `tile`, which holds their raw rows; allocates only while the
/// buffers grow.
pub(crate) fn aggregate_entity_tile(
    plan: &AggregationPlan,
    units: Range<usize>,
    tile: &Tile,
    out: &mut TableSeries,
) {
    out.outputs.clear();
    plan.entity.outputs(units.clone(), &mut out.outputs);
    out.reset(tile.columns.len(), tile.scenarios);
    for (c, &m) in tile.columns.iter().enumerate() {
        plan.entity.fill(
            units.clone(),
            plan.rules[m].block,
            tile,
            c,
            out.column_mut(c),
        );
    }
}

/// Adds the members of `units`, the row tile after the one `carry` last saw, to the
/// sums of the grouped tables for the columns of `tile`, which are all
/// entity-summed measures, and fills `by_bus` and `system` with the rows of the
/// stages this tile finishes. `carry` is `[by-bus, system]`, fresh for each column tile.
pub(crate) fn aggregate_grouped_tile(
    plan: &AggregationPlan,
    units: Range<usize>,
    tile: &Tile,
    carry: &mut [GroupCarry; 2],
    by_bus: &mut TableSeries,
    system: &mut TableSeries,
) {
    let rules: Vec<BlockRule> = tile
        .columns
        .iter()
        .map(|&m| {
            debug_assert_eq!(plan.rules[m].entity, EntityRule::Sum);
            plan.rules[m].block
        })
        .collect();
    let [by_bus_carry, system_carry] = carry;
    for (grouped, carry, out) in [
        (&plan.by_bus, by_bus_carry, by_bus),
        (&plan.system, system_carry, system),
    ] {
        if let Some(grouped) = grouped {
            grouped.accumulate(&plan.entity, &rules, units.clone(), tile, carry, out);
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

    use super::{
        AggregationPlan, GroupCarry, TableSeries, aggregate_entity_tile, aggregate_grouped_tile,
    };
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

    #[derive(Default)]
    struct Series {
        entity: TableSeries,
        by_bus: TableSeries,
        system: TableSeries,
    }

    fn tile(
        columns: Range<usize>,
        rows: usize,
        scenarios: usize,
        value: impl Fn(usize, usize, usize) -> f64,
    ) -> Tile {
        let values = (0..scenarios)
            .flat_map(|s| {
                let value = &value;
                columns
                    .clone()
                    .flat_map(move |m| (0..rows).map(move |r| value(m, r, s)))
            })
            .collect();
        Tile {
            columns: columns.collect(),
            rows,
            scenarios,
            values,
            slot: (0..).take(rows).collect(),
        }
    }

    fn aggregate(
        layout: &FamilyLayout,
        context: &StatisticsContext,
        tile: &Tile,
    ) -> (AggregationPlan, Series) {
        let plan = AggregationPlan::new(layout, context).expect("the plan builds");
        let mut out = Series::default();
        let units = 0..plan.entity.units();
        aggregate_entity_tile(&plan, units.clone(), tile, &mut out.entity);
        if tile
            .columns
            .iter()
            .all(|&m| plan.summed_positions().contains(&m))
        {
            aggregate_grouped_tile(
                &plan,
                units,
                tile,
                &mut <[GroupCarry; 2]>::default(),
                &mut out.by_bus,
                &mut out.system,
            );
        }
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
        let i = series
            .outputs
            .iter()
            .position(|&o| o == row)
            .expect("the output row is in the series");
        let start = (k * series.rows() + i) * series.scenarios;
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
