//! The bounds every solve writes on the rows of its stage whose bounds read scenario data.

use novomodelo_core::{EntityId, ScalarExpr};
use novomodelo_io::constraints::scenario::{ConditionalScalar, ResolvedCondition};

use crate::SddpError;

/// Where a solve finds the load of a bus or of a noise member.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LoadSource {
    /// The summed load of the bus at position `slot` of
    /// [`LoadBuses::patched_buses`](super::LoadBuses::patched_buses).
    Patched { slot: usize },
    /// The deterministic load of the bus at `bus_pos` of the stage's buses.
    Balance { bus_pos: usize },
    /// The realized load of the member at `member` of
    /// [`LoadBuses::load_members`](super::LoadBuses::load_members).
    Member { member: usize },
}

/// A load value a per-solve bound reads: the load at `slot` of the load buses followed by the
/// member loads, at `block` or the block of the row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoadRead {
    pub(crate) slot: usize,
    pub(crate) block: Option<usize>,
}

/// What a solve reads besides its rows.
#[derive(Debug)]
pub(crate) struct PerSolveTables {
    /// The value of every cell, per plant-capacity or per-solve-read parameter, ascending by id.
    pub(crate) setup_values: Vec<(EntityId, Vec<f64>)>,
    /// `block_offsets[s]..block_offsets[s + 1]` is study stage `s`'s range in a series.
    pub(crate) block_offsets: Vec<usize>,
    /// The buses whose load a program a solve evaluates reads, ascending, with where a solve
    /// finds it.
    pub(crate) load_buses: Vec<(EntityId, LoadSource)>,
    /// The noise members whose load a program a solve evaluates reads, ascending by load id.
    pub(crate) member_loads: Vec<(EntityId, LoadSource)>,
    /// The load values the programs a solve evaluates read, ascending by parameter id.
    pub(crate) load_atoms: Vec<(EntityId, LoadRead)>,
    /// The activation conditions gating some row; a row's gate is a position here.
    pub(crate) conditions: Vec<ResolvedCondition>,
    /// The selectors of the rows' relations, ascending by id.
    pub(crate) selectors: Vec<(EntityId, ConditionalScalar)>,
    /// The largest [`ScalarExpr::op_count`] of the programs a solve evaluates.
    pub(crate) max_op_count: usize,
}

/// The bounds and activation of each row a solve bounds, in the order of its
/// [`RowBoundScratch::push_row_bounds`] calls, with the loads, values and condition states they
/// read.
#[derive(Debug, Default)]
pub(crate) struct RowBoundScratch {
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// Whether each row's gate holds at its block; a row without a gate is always active. An
    /// active row may still be open on both sides, so this is not derivable from the bounds.
    row_active: Vec<bool>,
    /// The load of each load bus and then of each member load, load-major and block-minor.
    loads: Vec<f64>,
    /// The value of each load atom and then of each selector, value-major and block-minor.
    values: Vec<f64>,
    /// Whether each condition holds, or the first non-finite side value it read,
    /// condition-major and block-minor.
    active: Vec<Result<bool, f64>>,
    stack: Vec<f64>,
    /// The block count of the stage [`PerSolveTables::begin_stage`] last began: the stride of
    /// `loads`, `values` and `active`.
    n_blks: usize,
}

/// The scenario load of one solve's stage.
pub(crate) struct StageLoads<'a> {
    /// The summed load of each bus of [`LoadBuses::patched_buses`](super::LoadBuses::patched_buses),
    /// bus-major and block-minor; empty without load noise.
    pub(crate) patched: &'a [f64],
    /// The realized load of each noise member, member-major and block-minor; empty without load
    /// noise.
    pub(crate) members: &'a [f64],
    /// The stage's [`StageTemplates::deterministic_loads_per_stage`](crate::lp::builder::StageTemplates::deterministic_loads_per_stage).
    pub(crate) deterministic: &'a [f64],
    pub(crate) n_blks: usize,
}

/// A row a solve bounds whose `active_when` condition or present side it evaluated to a
/// non-finite value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NonFiniteRowBound {
    pub(crate) constraint_id: i32,
    pub(crate) block: usize,
    pub(crate) location: &'static str,
    pub(crate) value: f64,
}

impl NonFiniteRowBound {
    /// The error of the solve of study stage `stage` at `iteration` and `scenario`.
    pub(crate) fn at_solve(self, stage: usize, iteration: u64, scenario: usize) -> SddpError {
        SddpError::NonFiniteGenericConstraint {
            constraint_id: self.constraint_id,
            location: self.location,
            value: self.value,
            stage,
            block: self.block,
            iteration,
            scenario,
        }
    }
}

impl RowBoundScratch {
    /// Room for `max_rows` rows, the loads, values and condition states of `tables` at the most
    /// blocks of a stage, and the longest program a solve evaluates, so evaluating any stage of
    /// at most `max_rows` rows allocates nothing.
    #[must_use]
    pub(crate) fn new(tables: &PerSolveTables, max_rows: usize) -> Self {
        let max_blocks = tables
            .block_offsets
            .windows(2)
            .map(|stage| stage[1] - stage[0])
            .max()
            .unwrap_or(0);
        Self {
            lower: Vec::with_capacity(max_rows),
            upper: Vec::with_capacity(max_rows),
            row_active: Vec::with_capacity(max_rows),
            loads: Vec::with_capacity(
                (tables.load_buses.len() + tables.member_loads.len()) * max_blocks,
            ),
            values: Vec::with_capacity(
                (tables.load_atoms.len() + tables.selectors.len()) * max_blocks,
            ),
            active: Vec::with_capacity(tables.conditions.len() * max_blocks),
            stack: Vec::with_capacity(tables.max_op_count),
            n_blks: 0,
        }
    }

    #[must_use]
    pub(crate) fn lower(&self) -> &[f64] {
        &self.lower
    }

    #[must_use]
    pub(crate) fn upper(&self) -> &[f64] {
        &self.upper
    }

    #[must_use]
    pub(crate) fn row_active(&self) -> &[bool] {
        &self.row_active
    }

    /// Whether the condition at position `gate` of [`PerSolveTables::conditions`] holds at block
    /// `block_idx` of the stage [`PerSolveTables::begin_stage`] last began, or the first
    /// non-finite side value it read; always without a gate.
    pub(crate) fn gate(&self, gate: Option<usize>, block_idx: usize) -> Result<bool, f64> {
        gate.map_or(Ok(true), |gate| self.active[gate * self.n_blks + block_idx])
    }

    /// Push the bounds and activation of the next row.
    pub(crate) fn push_row_bounds(&mut self, lower: f64, upper: f64, active: bool) {
        debug_assert!(
            self.lower.len() < self.lower.capacity(),
            "the stage has more rows than the scratch holds without allocating ({})",
            self.lower.capacity(),
        );
        self.lower.push(lower);
        self.upper.push(upper);
        self.row_active.push(active);
    }
}

#[cfg(test)]
impl RowBoundScratch {
    /// A scratch holding only the row bounds and activation of one stage's rows.
    pub(crate) fn with_row_bounds(lower: Vec<f64>, upper: Vec<f64>, row_active: Vec<bool>) -> Self {
        Self {
            lower,
            upper,
            row_active,
            ..Self::default()
        }
    }

    /// The address and capacity of every buffer.
    pub(crate) fn footprint(&self) -> [(*const (), usize); 7] {
        fn of<T>(buffer: &Vec<T>) -> (*const (), usize) {
            (buffer.as_ptr().cast(), buffer.capacity())
        }
        [
            of(&self.lower),
            of(&self.upper),
            of(&self.row_active),
            of(&self.loads),
            of(&self.values),
            of(&self.active),
            of(&self.stack),
        ]
    }
}

impl StageLoads<'_> {
    fn load(&self, source: LoadSource, blk: usize) -> f64 {
        match source {
            LoadSource::Patched { slot } => self.patched[slot * self.n_blks + blk],
            LoadSource::Balance { bus_pos } => self.deterministic[bus_pos * self.n_blks + blk],
            LoadSource::Member { member } => self.members[member * self.n_blks + blk],
        }
    }
}

impl PerSolveTables {
    pub(crate) const fn empty() -> Self {
        Self {
            setup_values: Vec::new(),
            block_offsets: Vec::new(),
            load_buses: Vec::new(),
            member_loads: Vec::new(),
            load_atoms: Vec::new(),
            conditions: Vec::new(),
            selectors: Vec::new(),
            max_op_count: 0,
        }
    }

    /// The value setup parameter `id` holds at `(stage_idx, block_idx)`; `None` when `id` is not
    /// one.
    #[must_use]
    pub(crate) fn setup_value(
        &self,
        id: EntityId,
        stage_idx: usize,
        block_idx: usize,
    ) -> Option<f64> {
        let idx = self.setup_idx(id)?;
        let stage = self.block_offsets[stage_idx]..self.block_offsets[stage_idx + 1];
        Some(self.setup_values[idx].1[stage][block_idx])
    }

    pub(crate) fn setup_idx(&self, id: EntityId) -> Option<usize> {
        self.setup_values
            .binary_search_by_key(&id, |&(setup_id, _)| setup_id)
            .ok()
    }

    /// Clear the rows of `scratch` and set, per block of study stage `stage_idx` under the
    /// scenario load `loads`, the load of each load bus and then of each member load, the value
    /// of each load atom, the value its condition picks for each selector, in ascending id order
    /// so a selector another reads is already set, and whether each condition holds. A selector
    /// whose condition reads a non-finite side is `NaN`, which the side or condition reading it
    /// then reports.
    pub(crate) fn begin_stage(
        &self,
        stage_idx: usize,
        loads: &StageLoads<'_>,
        scratch: &mut RowBoundScratch,
    ) {
        let n_blks = loads.n_blks;
        scratch.n_blks = n_blks;
        scratch.loads.clear();
        for &(_, source) in self.load_buses.iter().chain(&self.member_loads) {
            for blk in 0..n_blks {
                scratch.loads.push(loads.load(source, blk));
            }
        }
        scratch.values.clear();
        for &(_, LoadRead { slot, block }) in &self.load_atoms {
            for blk in 0..n_blks {
                let value = scratch.loads[slot * n_blks + block.unwrap_or(blk)];
                scratch.values.push(value);
            }
        }
        for (_, selector) in &self.selectors {
            for blk in 0..n_blks {
                let leaf = |id| self.per_solve_value(id, stage_idx, blk, n_blks, &scratch.values);
                let stack = &mut scratch.stack;
                let holds = finite_holds(&selector.cond, |side| side.evaluate_in(stack, leaf));
                let value = match holds {
                    Ok(true) => selector.then.evaluate_in(stack, leaf),
                    Ok(false) => selector.else_.evaluate_in(stack, leaf),
                    Err(_) => f64::NAN,
                };
                scratch.values.push(value);
            }
        }
        scratch.active.clear();
        for condition in &self.conditions {
            for blk in 0..n_blks {
                let leaf = |id| self.per_solve_value(id, stage_idx, blk, n_blks, &scratch.values);
                let stack = &mut scratch.stack;
                let holds = finite_holds(condition, |side| side.evaluate_in(stack, leaf));
                scratch.active.push(holds);
            }
        }
        scratch.lower.clear();
        scratch.upper.clear();
        scratch.row_active.clear();
    }

    /// The value of `program` over the setup values, the load values and the selector values at
    /// block `block_idx` of study stage `stage_idx`, the stage
    /// [`begin_stage`](Self::begin_stage) last began.
    pub(crate) fn evaluate(
        &self,
        program: &ScalarExpr,
        stage_idx: usize,
        block_idx: usize,
        scratch: &mut RowBoundScratch,
    ) -> f64 {
        let RowBoundScratch {
            stack,
            values,
            n_blks,
            ..
        } = scratch;
        program.evaluate_in(stack, |id| {
            self.per_solve_value(id, stage_idx, block_idx, *n_blks, values)
        })
    }

    fn per_solve_value(
        &self,
        id: EntityId,
        stage_idx: usize,
        block_idx: usize,
        n_blks: usize,
        values: &[f64],
    ) -> f64 {
        if let Some(value) = self.setup_value(id, stage_idx, block_idx) {
            return value;
        }
        let slot = self
            .load_atoms
            .binary_search_by_key(&id, |&(atom_id, _)| atom_id)
            .or_else(|_| {
                self.selectors
                    .binary_search_by_key(&id, |&(selector_id, _)| selector_id)
                    .map(|selector| self.load_atoms.len() + selector)
            });
        debug_assert!(
            slot.is_ok(),
            "{id:?} is read per solve but is neither a setup value, a load value nor a selector"
        );
        slot.map_or(f64::NAN, |slot| values[slot * n_blks + block_idx])
    }
}

/// Whether `condition` holds, `side` giving the value of each side of a comparison it reads, or
/// the first such value that is not finite.
fn finite_holds(
    condition: &ResolvedCondition,
    mut side: impl FnMut(&ScalarExpr) -> f64,
) -> Result<bool, f64> {
    let mut non_finite = None;
    let holds = condition.holds(&mut |expr| {
        let value = side(expr);
        if !value.is_finite() {
            non_finite.get_or_insert(value);
        }
        value
    });
    non_finite.map_or(Ok(holds), Err)
}
