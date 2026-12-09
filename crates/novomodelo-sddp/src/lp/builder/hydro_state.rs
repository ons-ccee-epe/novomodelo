//! The per-hydro stage state that the builder's fills share.

use std::ops::Range;

use novomodelo_core::commissioning::{
    IncomingStorageFloor, Phase, filling_phase, hard_storage_floor, incoming_storage_floor,
};
use novomodelo_core::{
    CascadeTopology, Hydro, HydroBlockBounds, HydroPenalties, HydroStageBounds, HydroUnitGroup,
    ResolvedBounds, ResolvedHydroUnitGroupBounds, Stage, has_turbine_capacity,
};
use novomodelo_io::validation::semantic::envelope_tolerance;

use crate::hydro_models::{
    DroppedFloor, DroppedFloorKind, DroppedFloorLevel, DroppedFloorReason, FrozenTurbiningHydro,
    LinearizedEvaporation, ResolvedProductionModel,
};
use crate::indexer::{Boundary, EntityPositions, HydroCell, HydroCellIndex, HydroSys};

pub(super) fn hydro_phase(hydro: &Hydro, stage_id: i32) -> Phase {
    filling_phase(
        hydro.filling.as_ref(),
        hydro.entry_stage_id,
        hydro.exit_stage_id,
        stage_id,
    )
}

/// `hydro`'s storage ceiling at `stage_id`, given that stage's resolved
/// `max_storage_hm3`.
///
/// CONTRACT: a `PreFilling` hydro's ceiling is never below its own
/// `max_storage_hm3`: its frozen-identity row pins `v_h` to the inert IC
/// storage, which setup keeps within that range, so a lower per-stage ceiling
/// would reject the pin.
pub(super) fn storage_ceiling(hydro: &Hydro, stage_id: i32, resolved_max_hm3: f64) -> f64 {
    if matches!(hydro_phase(hydro, stage_id), Phase::PreFilling) {
        resolved_max_hm3.max(hydro.max_storage_hm3)
    } else {
        resolved_max_hm3
    }
}

/// Whether `hydro`'s resolved `min_storage_hm3` is a soft floor at `stage_id`: a
/// filling plant that is `Operating`.
pub(super) fn has_soft_storage_floor(hydro: &Hydro, stage_id: i32) -> bool {
    hydro.filling.is_some() && matches!(hydro_phase(hydro, stage_id), Phase::Operating)
}

/// Whether `hydro` carries a filling-target row at `stage_id`. The row membership
/// and setup's `build_filling_v_target` both select by it, so every filling-target
/// row has a target.
pub(crate) fn has_filling_target(hydro: &Hydro, stage_id: i32) -> bool {
    matches!(hydro_phase(hydro, stage_id), Phase::Filling)
}

#[must_use]
pub(super) fn evaporation_target(coefficient: &LinearizedEvaporation, storage_hm3: f64) -> f64 {
    coefficient.intercept_m3s + coefficient.volume_slope_m3s_per_hm3 * storage_hm3
}

/// `(min, max)` of [`evaporation_target`] over `[low_hm3, high_hm3]`. The slope's
/// sign orders the two endpoints, and the area can fall within the tolerance the
/// `GEOMETRY_*` monotonicity rules admit, so the extreme sits at either one.
#[must_use]
pub(super) fn evaporation_target_range(
    coefficient: &LinearizedEvaporation,
    low_hm3: f64,
    high_hm3: f64,
) -> (f64, f64) {
    let at_low = evaporation_target(coefficient, low_hm3);
    let at_high = evaporation_target(coefficient, high_hm3);
    (at_low.min(at_high), at_low.max(at_high))
}

/// The average storage (hm³) an evaporation slot's two storage columns can reach.
///
/// `hard_floor_hm3` sizes the under-evaporation cap, not `tight_floor_hm3`: a
/// filling plant at its hard floor is otherwise infeasible.
#[derive(Debug, Clone, Copy, PartialEq)]
#[expect(
    clippy::struct_field_names,
    reason = "the unit suffix names each field"
)]
pub(super) struct ReachableStorage {
    pub(super) tight_floor_hm3: f64,
    pub(super) hard_floor_hm3: f64,
    pub(super) ceiling_hm3: f64,
}

/// The componentwise average of [`ReachableStorage`] over the slot's two storage
/// columns. `tight_floor_hm3` is the resolved `min_storage_hm3` where it is a soft
/// floor ([`has_soft_storage_floor`]), `hard_floor_hm3` the column's lower bound.
///
/// A seed reads the clamp interval, never the stage-0 box, which `semantic.5a.55`
/// lets the seed undercut.
#[must_use]
pub(super) fn evaporation_slot_reachable_storage(
    hydro: &Hydro,
    first_stage_id: i32,
    stage: (i32, &HydroStageBounds),
    predecessor: Option<(i32, &HydroStageBounds)>,
    slot: (Boundary, Boundary),
) -> ReachableStorage {
    let (stage_id, bounds) = stage;
    let own_floor = hard_storage_floor(hydro, stage_id, bounds.min_storage_hm3);
    let own_ceiling = storage_ceiling(hydro, stage_id, bounds.max_storage_hm3);
    let seed_floor = hard_storage_floor(hydro, first_stage_id, hydro.min_storage_hm3);
    let column = |boundary: Boundary| match boundary {
        Boundary::Outgoing => ReachableStorage {
            tight_floor_hm3: if has_soft_storage_floor(hydro, stage_id) {
                bounds.min_storage_hm3
            } else {
                own_floor
            },
            hard_floor_hm3: own_floor,
            ceiling_hm3: own_ceiling,
        },
        Boundary::Interior(_) => ReachableStorage {
            tight_floor_hm3: own_floor,
            hard_floor_hm3: own_floor,
            ceiling_hm3: own_ceiling,
        },
        Boundary::Incoming => {
            let floor = incoming_storage_floor(
                hydro,
                predecessor.map(|(id, previous)| (id, previous.min_storage_hm3)),
            );
            match (floor, predecessor) {
                (IncomingStorageFloor::PredecessorFloor(hard), Some((id, previous))) => {
                    ReachableStorage {
                        tight_floor_hm3: if has_soft_storage_floor(hydro, id) {
                            previous.min_storage_hm3
                        } else {
                            hard
                        },
                        hard_floor_hm3: hard,
                        ceiling_hm3: storage_ceiling(hydro, id, previous.max_storage_hm3),
                    }
                }
                (IncomingStorageFloor::InitialStorage | IncomingStorageFloor::PinnedSeed, _)
                | (IncomingStorageFloor::PredecessorFloor(_), None) => ReachableStorage {
                    tight_floor_hm3: seed_floor,
                    hard_floor_hm3: seed_floor,
                    ceiling_hm3: hydro.max_storage_hm3,
                },
            }
        }
    };
    let (first, second) = (column(slot.0), column(slot.1));
    ReachableStorage {
        tight_floor_hm3: 0.5 * (first.tight_floor_hm3 + second.tight_floor_hm3),
        hard_floor_hm3: 0.5 * (first.hard_floor_hm3 + second.hard_floor_hm3),
        ceiling_hm3: 0.5 * (first.ceiling_hm3 + second.ceiling_hm3),
    }
}

/// Whether `hydro` is commissioning (`PreFilling`/`Filling`) at `stage_id`, its
/// turbine columns pinned at zero.
pub(super) fn is_suspended(hydro: &Hydro, stage_id: i32) -> bool {
    matches!(
        hydro_phase(hydro, stage_id),
        Phase::PreFilling | Phase::Filling
    )
}

/// Whether `hydro`'s outflow rows bind at `stage_id`; `Filling` keeps them, since
/// the plant still spills there.
pub(super) fn outflow_bounds_apply(hydro: &Hydro, stage_id: i32) -> bool {
    !matches!(hydro_phase(hydro, stage_id), Phase::PreFilling)
}

/// Resolve the cascade target an absent `PreFilling` hydro `h_idx` routes its water
/// onto: the FIRST downstream hydro NOT `PreFilling` at this stage. `None` (SINK) when
/// the chain reaches a terminal, an unresolved id, or stays `PreFilling` all the way
/// down — then `h`'s water exits the system.
///
/// The target MUST be non-`PreFilling`: a `PreFilling` row is the frozen identity
/// `v_d − v_d_in = 0`, and routing any term onto it corrupts that constraint. Routing
/// to the immediate `downstream(h)` unconditionally is the wrong-but-compiling
/// alternative — it corrupts that frozen row when the immediate downstream is itself
/// `PreFilling` (see `fill_prefilling_shortcircuit`).
///
/// The `hydros.len()`-bounded loop is defense-in-depth: `check_cascade_acyclic` already
/// proves the walk terminates. `None` also when `h` is not `PreFilling`, because its
/// water stays on its own row.
pub(super) fn resolve_shortcircuit_target(
    hydros: &[Hydro],
    cascade: &CascadeTopology,
    positions: &EntityPositions,
    stage_id: i32,
    h_idx: usize,
) -> Option<usize> {
    if !matches!(hydro_phase(&hydros[h_idx], stage_id), Phase::PreFilling) {
        return None;
    }
    let mut current_id = hydros[h_idx].id;
    for _ in 0..hydros.len() {
        let down_id = cascade.downstream(current_id)?;
        let d_idx = positions.hydro(down_id)?;
        if !matches!(hydro_phase(&hydros[d_idx], stage_id), Phase::PreFilling) {
            return Some(d_idx);
        }
        current_id = down_id;
    }
    None
}

/// Per-hydro effective withdrawal `T_eff[d] = T[d] + Σ T[h]` (m³/s, signed), over the
/// `PreFilling` hydros `h` that [`resolve_shortcircuit_target`] routes onto `d`, summed
/// in ascending system index; `0.0` for a `PreFilling` hydro, whose demand moves to its
/// target. The sole owner of where a `PreFilling` hydro's withdrawal demand lands: the
/// water-row RHS and the matrix routing agree because both resolve the same target.
///
/// A hydro with no feeder keeps its own `T` bit for bit: the sum starts from `T`, never
/// from `0.0`, which would turn `T = -0.0` into `+0.0`. Summing feeders through the
/// cascade's upstream lists instead of ascending system index makes the bits depend on
/// declaration order.
pub(super) fn effective_withdrawals(
    hydros: &[Hydro],
    cascade: &CascadeTopology,
    positions: &EntityPositions,
    stage_id: i32,
    own_withdrawal_m3s: impl Fn(usize) -> f64,
) -> Vec<f64> {
    let mut effective: Vec<f64> = hydros
        .iter()
        .enumerate()
        .map(|(h_idx, hydro)| {
            if matches!(hydro_phase(hydro, stage_id), Phase::PreFilling) {
                0.0
            } else {
                own_withdrawal_m3s(h_idx)
            }
        })
        .collect();
    for h_idx in 0..hydros.len() {
        if let Some(d_idx) =
            resolve_shortcircuit_target(hydros, cascade, positions, stage_id, h_idx)
        {
            effective[d_idx] += own_withdrawal_m3s(h_idx);
        }
    }
    effective
}

/// The resolved group-bounds table with the three indices that are constant
/// across a cell's member groups. `pub(super)` with its `new` constructor, so
/// `columns` and `rows` build the same per-block lookup.
#[derive(Clone, Copy)]
pub(super) struct GroupBoundLookup<'a> {
    table: &'a ResolvedHydroUnitGroupBounds,
    hydro_idx: usize,
    stage_idx: usize,
    block_idx: usize,
}

impl<'a> GroupBoundLookup<'a> {
    pub(super) fn new(
        table: &'a ResolvedHydroUnitGroupBounds,
        hydro_idx: usize,
        stage_idx: usize,
        block_idx: usize,
    ) -> Self {
        Self {
            table,
            hydro_idx,
            stage_idx,
            block_idx,
        }
    }
}

/// Methods return the resolved per-block value: the override when the study
/// supplies one, the declaration otherwise.
impl GroupBoundLookup<'_> {
    /// Whether group `group_pos` has turbine capacity at this block: the one
    /// owner of a group's capacity.
    pub(super) fn has_capacity(&self, group_pos: usize, group: &HydroUnitGroup) -> bool {
        has_turbine_capacity(
            self.max_turbined(group_pos, group),
            self.max_generation(group_pos, group),
        )
    }

    /// Group `group_pos`'s resolved turbined-flow maximum.
    fn max_turbined(&self, group_pos: usize, group: &HydroUnitGroup) -> f64 {
        self.table
            .override_at_block(self.hydro_idx, group_pos, self.stage_idx, self.block_idx)
            .max_turbined_m3s
            .unwrap_or(group.max_turbined_m3s)
    }

    /// Group `group_pos`'s resolved generation maximum.
    fn max_generation(&self, group_pos: usize, group: &HydroUnitGroup) -> f64 {
        self.table
            .override_at_block(self.hydro_idx, group_pos, self.stage_idx, self.block_idx)
            .max_generation_mw
            .unwrap_or(group.max_generation_mw)
    }

    /// Group `group_pos`'s resolved turbined-flow minimum.
    fn min_turbined(&self, group_pos: usize, group: &HydroUnitGroup) -> f64 {
        self.table
            .override_at_block(self.hydro_idx, group_pos, self.stage_idx, self.block_idx)
            .min_turbined_m3s
            .unwrap_or(group.min_turbined_m3s)
    }

    /// Group `group_pos`'s resolved generation minimum.
    fn min_generation(&self, group_pos: usize, group: &HydroUnitGroup) -> f64 {
        self.table
            .override_at_block(self.hydro_idx, group_pos, self.stage_idx, self.block_idx)
            .min_generation_mw
            .unwrap_or(group.min_generation_mw)
    }
}

/// Cell `c`'s turbined-flow upper bound. A term without turbine capacity —
/// either resolved limit at or below [`has_turbine_capacity`]'s threshold —
/// contributes 0 under every model, per group before the sum and at the closing
/// plant term. A `ConstantProductivity` model folds EACH member group's own MW
/// cap into its own flow cap first, then sums — summing the raw group boxes and
/// folding the total instead overstates the cell, since `min` does not
/// distribute over a sum whose terms bind on different sides
/// (`test_same_bus_groups_sum_into_one_cell_box`). Under any other model (FPHA;
/// a non-positive productivity) a group with capacity adds its flow cap
/// unfolded, exact because FPHA's turbine and generation columns are
/// independent.
///
/// Both terms of the closing `sum.min(fold(hb...))` are load-bearing, not a
/// group term guarded by an inert plant-side cap. Drop the plant term and a
/// lowering `hydro_bounds` override — the no-raising rule's own prescribed
/// remedy for a mid-horizon capacity cut — is silently discarded on a
/// single-cell plant, which has no cap row ([`plant_cap_rhs`]). Drop the group
/// term and a cell can turbine past its own groups' capacity: the cap row bounds
/// only the cells' total. The plant term is a no-op only for a plant
/// with no declared groups (never a same-bus plant with several) — inert on
/// the shipped fixtures, not provably inert, since both admission rules allow an
/// envelope tolerance no shipped fixture exercises.
///
/// Each member group's own cap fed into the fold is its RESOLVED per-block
/// value — the override when the study supplies one, the declaration
/// otherwise (`test_cell_bound_takes_the_resolved_group_override`).
pub(super) fn cell_max_turbined(
    groups: &[HydroUnitGroup],
    positions: &[usize],
    model: &ResolvedProductionModel,
    hb: HydroBlockBounds,
    lookup: GroupBoundLookup<'_>,
) -> f64 {
    let fold = |turbined: f64, generation: f64| match model {
        ResolvedProductionModel::ConstantProductivity { productivity } if *productivity > 0.0 => {
            turbined.min(generation / productivity)
        }
        _ => turbined,
    };
    let sum: f64 = positions
        .iter()
        .map(|&pos| {
            if lookup.has_capacity(pos, &groups[pos]) {
                fold(
                    lookup.max_turbined(pos, &groups[pos]),
                    lookup.max_generation(pos, &groups[pos]),
                )
            } else {
                0.0
            }
        })
        .sum();
    let plant = if has_turbine_capacity(hb.max_turbined_m3s, hb.max_generation_mw) {
        fold(hb.max_turbined_m3s, hb.max_generation_mw)
    } else {
        0.0
    };
    sum.min(plant)
}

/// Whether cell `c` has turbine capacity at the block `lookup` resolves: the
/// plant term and at least one member group each pass [`has_turbine_capacity`],
/// the same two terms [`cell_max_turbined`] and [`cell_max_generation`] close
/// with. The one owner of a cell's capacity.
pub(super) fn cell_has_capacity(
    groups: &[HydroUnitGroup],
    positions: &[usize],
    hb: HydroBlockBounds,
    lookup: GroupBoundLookup<'_>,
) -> bool {
    has_turbine_capacity(hb.max_turbined_m3s, hb.max_generation_mw)
        && positions
            .iter()
            .any(|&pos| lookup.has_capacity(pos, &groups[pos]))
}

/// Whether plant `h` has turbine capacity at the block `lookup` resolves: some
/// cell passes [`cell_has_capacity`]. The one owner of a plant's capacity.
pub(super) fn plant_has_capacity(
    hydro: &Hydro,
    cells: &HydroCellIndex,
    h: HydroSys,
    lookup: GroupBoundLookup<'_>,
    hb: HydroBlockBounds,
) -> bool {
    cells.cells_of(h).any(|c| {
        cell_has_capacity(
            &hydro.unit_groups,
            cells.groups_of(HydroCell::new(c)),
            hb,
            lookup,
        )
    })
}

/// Cell `c`'s own min-turbine floor: the plain sum of the resolved
/// `min_turbined_m3s` of its member groups that have capacity; never a fold and
/// never a `.min(plant)` clamp — a floor on a sum of variables adds, unlike the
/// closing `MAX` bound. [`PlantFloor`] decides where the plant minimum binds on
/// top of it.
pub(super) fn cell_min_turbined(
    groups: &[HydroUnitGroup],
    positions: &[usize],
    lookup: GroupBoundLookup<'_>,
) -> f64 {
    positions
        .iter()
        .filter(|&&pos| lookup.has_capacity(pos, &groups[pos]))
        .map(|&pos| MinFloor::Turbined.of_group(lookup, pos, &groups[pos]))
        .sum()
}

/// Cell `c`'s FPHA generation-column upper bound. FPHA's turbine and generation
/// columns are independent (no productivity fold couples them), so summing
/// `max_generation_mw` over the cell's member groups directly is exact. A group
/// or plant term without turbine capacity (see [`has_turbine_capacity`])
/// contributes 0.
///
/// Both terms of `sum.min(hb.max_generation_mw)` are load-bearing — the same
/// two-term contract `cell_max_turbined` states in full.
///
/// Each member group's own cap fed into the sum is its RESOLVED per-block
/// value — the override when the study supplies one, the declaration
/// otherwise (`test_generation_cell_bound_takes_the_resolved_group_override`).
pub(super) fn cell_max_generation(
    groups: &[HydroUnitGroup],
    positions: &[usize],
    hb: HydroBlockBounds,
    lookup: GroupBoundLookup<'_>,
) -> f64 {
    let sum: f64 = positions
        .iter()
        .map(|&pos| {
            if lookup.has_capacity(pos, &groups[pos]) {
                lookup.max_generation(pos, &groups[pos])
            } else {
                0.0
            }
        })
        .sum();
    if has_turbine_capacity(hb.max_turbined_m3s, hb.max_generation_mw) {
        sum.min(hb.max_generation_mw)
    } else {
        0.0
    }
}

/// Cell `c`'s own min-generation floor: the plain sum of the resolved
/// `min_generation_mw` of its member groups that have capacity, never folded
/// through a productivity. See [`cell_min_turbined`].
pub(super) fn cell_min_generation(
    groups: &[HydroUnitGroup],
    positions: &[usize],
    lookup: GroupBoundLookup<'_>,
) -> f64 {
    positions
        .iter()
        .filter(|&&pos| lookup.has_capacity(pos, &groups[pos]))
        .map(|&pos| MinFloor::Generation.of_group(lookup, pos, &groups[pos]))
        .sum()
}

/// The two soft minima declared both on a plant and on its unit groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MinFloor {
    /// `min_turbined_m3s`.
    Turbined,
    /// `min_generation_mw`.
    Generation,
}

impl MinFloor {
    pub(super) const ALL: [Self; 2] = [Self::Turbined, Self::Generation];

    fn of_group(
        self,
        lookup: GroupBoundLookup<'_>,
        group_pos: usize,
        group: &HydroUnitGroup,
    ) -> f64 {
        match self {
            Self::Turbined => lookup.min_turbined(group_pos, group),
            Self::Generation => lookup.min_generation(group_pos, group),
        }
    }

    fn of_cell(
        self,
        groups: &[HydroUnitGroup],
        positions: &[usize],
        lookup: GroupBoundLookup<'_>,
    ) -> f64 {
        match self {
            Self::Turbined => cell_min_turbined(groups, positions, lookup),
            Self::Generation => cell_min_generation(groups, positions, lookup),
        }
    }

    fn of_plant(self, hb: HydroBlockBounds) -> f64 {
        match self {
            Self::Turbined => hb.min_turbined_m3s,
            Self::Generation => hb.min_generation_mw,
        }
    }

    /// Penalty per unit of shortfall, shared by the cell and plant slacks.
    pub(super) fn below_cost(self, hp: HydroPenalties) -> f64 {
        match self {
            Self::Turbined => hp.turbined_violation_below_cost,
            Self::Generation => hp.generation_violation_below_cost,
        }
    }

    fn declared(self, hydro: &Hydro) -> f64 {
        match self {
            Self::Turbined => hydro.min_turbined_m3s,
            Self::Generation => hydro.min_generation_mw,
        }
    }

    fn field(self) -> &'static str {
        match self {
            Self::Turbined => "min_turbined_m3s",
            Self::Generation => "min_generation_mw",
        }
    }

    const fn dropped_kind(self) -> DroppedFloorKind {
        match self {
            Self::Turbined => DroppedFloorKind::MinTurbinedM3s,
            Self::Generation => DroppedFloorKind::MinGenerationMw,
        }
    }
}

/// One plant's `MinFloor` at one block, split into what its cell rows and its
/// residual row enforce. The plant's resolved minimum binds only where it
/// exceeds the full declared sum of its groups' floors, those without capacity
/// included, by more than [`envelope_tolerance`] — the tolerance
/// `UNIT_GROUP_MINIMA_BELOW_PLANT` admits a declared minimum with, so a
/// declared minimum never changes the LP — and
/// then enforces the minimum less the floors of the groups without capacity: a
/// group without capacity contributes no cell floor. A single-cell plant folds
/// the binding minimum into its one cell row; a multi-cell plant gets a
/// residual row on top of its cell rows. Either way the shortfall is charged
/// once, as `max(plant shortfall, Σ cell shortfalls)`. Where the plant has no
/// capacity in the block ([`plant_has_capacity`]) or is suspended at the stage
/// ([`is_suspended`]), every floor of the plant is dropped: its cell rows read
/// 0, no residual binds, and [`warn_on_inert_plant_floor_overrides`] ignores it.
pub(super) struct PlantFloor<'a> {
    kind: MinFloor,
    groups: &'a [HydroUnitGroup],
    cells: &'a HydroCellIndex,
    plant_cells: Range<usize>,
    lookup: GroupBoundLookup<'a>,
    plant_min: f64,
    full_sum: f64,
    dead_sum: f64,
    producing: bool,
}

impl<'a> PlantFloor<'a> {
    pub(super) fn resolve(
        kind: MinFloor,
        hydro: &'a Hydro,
        cells: &'a HydroCellIndex,
        h: HydroSys,
        lookup: GroupBoundLookup<'a>,
        hb: HydroBlockBounds,
        suspended: bool,
    ) -> Self {
        let plant_cells = cells.cells_of(h);
        let (mut full_sum, mut dead_sum) = (0.0, 0.0);
        for c in plant_cells.clone() {
            let (mut cell_full, mut cell_dead) = (0.0, 0.0);
            for &pos in cells.groups_of(HydroCell::new(c)) {
                let group = &hydro.unit_groups[pos];
                let floor = kind.of_group(lookup, pos, group);
                cell_full += floor;
                if !lookup.has_capacity(pos, group) {
                    cell_dead += floor;
                }
            }
            full_sum += cell_full;
            dead_sum += cell_dead;
        }
        Self {
            kind,
            groups: &hydro.unit_groups,
            cells,
            plant_cells,
            lookup,
            plant_min: kind.of_plant(hb),
            full_sum,
            dead_sum,
            producing: !suspended && plant_has_capacity(hydro, cells, h, lookup, hb),
        }
    }

    fn uncovered(&self) -> Option<f64> {
        (self.producing && self.plant_min > self.full_sum + envelope_tolerance(self.plant_min))
            .then_some(self.plant_min - self.dead_sum)
    }

    /// RHS of cell `c`'s floor row.
    pub(super) fn cell_rhs(&self, c: HydroCell) -> f64 {
        if !self.producing {
            return 0.0;
        }
        match self.uncovered() {
            Some(floor) if self.plant_cells.len() == 1 => floor,
            _ => self
                .kind
                .of_cell(self.groups, self.cells.groups_of(c), self.lookup),
        }
    }

    /// RHS of the plant's residual row; `None` when no residual binds.
    pub(super) fn residual_rhs(&self) -> Option<f64> {
        self.uncovered().filter(|_| self.plant_cells.len() > 1)
    }

    fn is_below_cells(&self) -> bool {
        self.producing && self.plant_min + envelope_tolerance(self.plant_min) < self.full_sum
    }
}

/// The two hard maxima declared both on a plant and on its unit groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MaxCap {
    /// `max_turbined_m3s`, on the turbine columns.
    Turbined,
    /// `max_generation_mw`, on the generation terms.
    Generation,
}

impl MaxCap {
    pub(super) const ALL: [Self; 2] = [Self::Turbined, Self::Generation];

    fn of_plant(self, hb: HydroBlockBounds) -> f64 {
        match self {
            Self::Turbined => hb.max_turbined_m3s,
            Self::Generation => hb.max_generation_mw,
        }
    }

    /// The largest value the cell's term on this kind's row can take under the
    /// column bounds `cell_max_turbined`/`cell_max_generation` set.
    fn of_cell(
        self,
        groups: &[HydroUnitGroup],
        positions: &[usize],
        model: &ResolvedProductionModel,
        hb: HydroBlockBounds,
        lookup: GroupBoundLookup<'_>,
    ) -> f64 {
        match (self, model) {
            (Self::Turbined, _) => cell_max_turbined(groups, positions, model, hb, lookup),
            (Self::Generation, ResolvedProductionModel::ConstantProductivity { productivity }) => {
                productivity * cell_max_turbined(groups, positions, model, hb, lookup)
            }
            (Self::Generation, ResolvedProductionModel::Fpha { .. }) => {
                cell_max_generation(groups, positions, hb, lookup)
            }
        }
    }
}

/// RHS of plant `h`'s `kind` cap row: the plant's resolved maximum where it is
/// below its cells' summed caps by more than [`envelope_tolerance`] — the
/// tolerance `UNIT_GROUP_MAXIMA_EXCEED_PLANT` admits declared maxima with, so a
/// declared maximum never changes the LP. `None` for a single-cell plant, whose
/// column bound already clamps to the plant maximum.
pub(super) fn plant_cap_rhs(
    kind: MaxCap,
    hydro: &Hydro,
    cells: &HydroCellIndex,
    h: HydroSys,
    model: &ResolvedProductionModel,
    lookup: GroupBoundLookup<'_>,
    hb: HydroBlockBounds,
) -> Option<f64> {
    let plant_cells = cells.cells_of(h);
    if plant_cells.len() < 2 {
        return None;
    }
    let plant_max = kind.of_plant(hb);
    let cell_sum: f64 = plant_cells
        .map(|c| {
            kind.of_cell(
                &hydro.unit_groups,
                cells.groups_of(HydroCell::new(c)),
                model,
                hb,
                lookup,
            )
        })
        .sum();
    (plant_max + envelope_tolerance(plant_max) < cell_sum).then_some(plant_max)
}

/// Emit one setup-time advisory per plant and `MinFloor` whose `hydro_bounds`
/// override lowers the plant minimum below its unit groups' summed minimum:
/// the groups' floors still bind (see [`PlantFloor`]), so the override has no
/// effect and the group minima are what must be lowered.
pub(crate) fn warn_on_inert_plant_floor_overrides(
    hydros: &[Hydro],
    stages: &[Stage],
    bounds: &ResolvedBounds,
    cells: &HydroCellIndex,
) {
    let study_stages: Vec<_> = stages.iter().filter(|s| s.id >= 0).collect();
    for (h_idx, hydro) in hydros.iter().enumerate() {
        for kind in MinFloor::ALL {
            let declared = kind.declared(hydro).to_bits();
            let mut inert_stage_ids = study_stages
                .iter()
                .enumerate()
                .filter(|(stage_idx, stage)| {
                    (0..stage.blocks.len()).any(|blk| {
                        let floor = PlantFloor::resolve(
                            kind,
                            hydro,
                            cells,
                            HydroSys::new(h_idx),
                            GroupBoundLookup::new(bounds.group_overlay(), h_idx, *stage_idx, blk),
                            bounds.hydro_bounds_at_block(h_idx, *stage_idx, blk),
                            is_suspended(hydro, stage.id),
                        );
                        floor.plant_min.to_bits() != declared && floor.is_below_cells()
                    })
                })
                .map(|(_, stage)| stage.id);
            if let Some(first_stage_id) = inert_stage_ids.next() {
                let n_stages = 1 + inert_stage_ids.count();
                tracing::warn!(
                    code = "sddp.lp.inert_plant_floor_override",
                    arg.hydro_id = hydro.id.0,
                    arg.hydro_name = %hydro.name,
                    arg.field = %kind.field(),
                    arg.n_stages = n_stages,
                    arg.first_stage_id = first_stage_id,
                    "hydro {} ({}): hydro_bounds lowers {field} below the sum of its unit \
                     groups' {field} at {n_stages} stage(s), first at stage {first_stage_id}; \
                     the unit groups' minima still bind, so the override has no effect — lower \
                     them in hydro_unit_group_bounds instead",
                    hydro.id,
                    hydro.name,
                    field = kind.field(),
                );
            }
        }
    }
}

/// The hydros with a study stage without turbine capacity, or a minimum the stage
/// LP does not charge, ascending by id. Capacity and floors are read through
/// [`cell_has_capacity`], [`GroupBoundLookup::has_capacity`], [`PlantFloor`] and
/// [`is_suspended`], never re-derived from a limit, so the rows agree with the LP.
pub(crate) fn frozen_turbining_hydros(
    hydros: &[Hydro],
    stages: &[Stage],
    bounds: &ResolvedBounds,
    cells: &HydroCellIndex,
) -> Vec<FrozenTurbiningHydro> {
    let study_stages: Vec<_> = stages.iter().filter(|s| s.id >= 0).collect();
    let mut rows: Vec<_> = hydros
        .iter()
        .enumerate()
        .map(|(h_idx, hydro)| frozen_turbining_of(hydro, h_idx, &study_stages, bounds, cells))
        .filter(|row| {
            !(row.no_capacity_stage_ids.is_empty()
                && row.partial_capacity_stage_ids.is_empty()
                && row.dropped_floors.is_empty())
        })
        .collect();
    rows.sort_by_key(|row| row.hydro_id);
    rows
}

fn frozen_turbining_of(
    hydro: &Hydro,
    h_idx: usize,
    study_stages: &[&Stage],
    bounds: &ResolvedBounds,
    cells: &HydroCellIndex,
) -> FrozenTurbiningHydro {
    let h = HydroSys::new(h_idx);
    let mut row = FrozenTurbiningHydro {
        hydro_id: hydro.id,
        name: hydro.name.clone(),
        no_capacity_stage_ids: Vec::new(),
        partial_capacity_stage_ids: Vec::new(),
        dropped_floors: Vec::new(),
    };
    for (stage_idx, stage) in study_stages.iter().enumerate() {
        let suspended = is_suspended(hydro, stage.id);
        let reason = if suspended {
            DroppedFloorReason::Commissioning
        } else {
            DroppedFloorReason::NoCapacity
        };
        let (mut n_cells, mut n_dead) = (0_usize, 0_usize);
        for (blk, block) in stage.blocks.iter().enumerate() {
            let lookup = GroupBoundLookup::new(bounds.group_overlay(), h_idx, stage_idx, blk);
            let hb = bounds.hydro_bounds_at_block(h_idx, stage_idx, blk);
            for c in cells.cells_of(h).map(HydroCell::new) {
                n_cells += 1;
                n_dead += usize::from(!cell_has_capacity(
                    &hydro.unit_groups,
                    cells.groups_of(c),
                    hb,
                    lookup,
                ));
            }
            for kind in MinFloor::ALL {
                let floor = PlantFloor::resolve(kind, hydro, cells, h, lookup, hb, suspended);
                let dropped = |level, hydro_unit_group_id, bus_id, value| DroppedFloor {
                    stage_id: stage.id,
                    block_id: block.index,
                    floor: kind.dropped_kind(),
                    level,
                    hydro_unit_group_id,
                    bus_id,
                    value,
                    reason,
                };
                if !floor.producing && floor.plant_min > 0.0 {
                    row.dropped_floors.push(dropped(
                        DroppedFloorLevel::Plant,
                        None,
                        None,
                        floor.plant_min,
                    ));
                }
                for c in cells.cells_of(h).map(HydroCell::new) {
                    for &pos in cells.groups_of(c) {
                        let group = &hydro.unit_groups[pos];
                        let value = kind.of_group(lookup, pos, group);
                        if value > 0.0 && (!floor.producing || !lookup.has_capacity(pos, group)) {
                            row.dropped_floors.push(dropped(
                                DroppedFloorLevel::UnitGroup,
                                Some(group.id),
                                Some(cells.bus_of(c)),
                                value,
                            ));
                        }
                    }
                }
            }
        }
        if n_dead == n_cells && n_cells > 0 {
            row.no_capacity_stage_ids.push(stage.id);
        } else if n_dead > 0 {
            row.partial_capacity_stage_ids.push(stage.id);
        }
    }
    row.dropped_floors.sort_by_key(|d| {
        (
            d.stage_id,
            d.block_id,
            d.level,
            d.hydro_unit_group_id,
            d.floor,
        )
    });
    row
}

#[cfg(test)]
mod tests {
    use novomodelo_core::{
        CascadeTopology, EntityId, FillingConfig, Hydro, HydroPenalties, HydroStageBounds,
    };

    use crate::hydro_models::{EvaporationCoefficientSign, LinearizedEvaporation};
    use crate::indexer::{Boundary, EntityPositions};
    use crate::test_support::builders::{HydroSpec, make_hydro};

    use super::{
        ReachableStorage, effective_withdrawals, evaporation_slot_reachable_storage,
        evaporation_target_range, has_soft_storage_floor, resolve_shortcircuit_target,
    };

    const STAGE_ID: i32 = 0;
    const FUTURE_ENTRY: i32 = 1;

    /// A cascade hydro with a caller-chosen `downstream_id` and `entry_stage_id`,
    /// no `FillingConfig` (a `PreFilling`/`Operating` chain needs none).
    fn chain_hydro(id: i32, downstream: Option<i32>, entry_stage_id: Option<i32>) -> Hydro {
        let mut hydro = make_hydro(
            EntityId(id),
            HydroSpec {
                name: format!("H{id}"),
                downstream_id: downstream.map(EntityId),
                entry_stage_id,
                max_storage_hm3: 100.0,
                max_turbined_m3s: 50.0,
                max_generation_mw: 45.0,
                penalties: HydroPenalties::uniform(0.0),
                ..HydroSpec::default()
            },
        );
        hydro.unit_groups = Vec::new();
        hydro
    }

    fn filling_hydro(start_stage_id: i32, entry_stage_id: Option<i32>) -> Hydro {
        let mut hydro = chain_hydro(1, None, entry_stage_id);
        hydro.min_storage_hm3 = 100.0;
        hydro.max_storage_hm3 = 200.0;
        hydro.filling = Some(FillingConfig {
            start_stage_id,
            filling_min_rate_m3s: 0.0,
        });
        hydro
    }

    fn stage_bounds(min_storage_hm3: f64, max_storage_hm3: f64) -> HydroStageBounds {
        HydroStageBounds {
            min_storage_hm3,
            max_storage_hm3,
            filling_min_rate_m3s: 0.0,
            water_withdrawal_m3s: 0.0,
        }
    }

    fn reachable(tight: f64, hard: f64, ceiling: f64) -> ReachableStorage {
        ReachableStorage {
            tight_floor_hm3: tight,
            hard_floor_hm3: hard,
            ceiling_hm3: ceiling,
        }
    }

    fn positions_of(hydros: &[Hydro]) -> EntityPositions {
        EntityPositions::from_slices(hydros.iter().map(|h| h.id), [], [], [], [], [], [])
    }

    #[test]
    fn resolve_shortcircuit_target_walks_prefilling_chains_and_skips_other_phases() {
        // A(0) -> B(1) -> C(2): A and B PreFilling (entry lies past STAGE_ID), C
        // Operating (no entry window at all).
        let hydros = vec![
            chain_hydro(1, Some(2), Some(FUTURE_ENTRY)),
            chain_hydro(2, Some(3), Some(FUTURE_ENTRY)),
            chain_hydro(3, None, None),
        ];
        let cascade = CascadeTopology::build(&hydros);
        let positions = positions_of(&hydros);

        assert_eq!(
            resolve_shortcircuit_target(&hydros, &cascade, &positions, STAGE_ID, 0),
            Some(2),
            "A's chain walk skips PreFilling B and lands on Operating C"
        );
        assert_eq!(
            resolve_shortcircuit_target(&hydros, &cascade, &positions, STAGE_ID, 1),
            Some(2),
            "B routes directly onto Operating C"
        );
        assert_eq!(
            resolve_shortcircuit_target(&hydros, &cascade, &positions, STAGE_ID, 2),
            None,
            "C is not PreFilling: the entry guard returns None before any walk"
        );

        // Same chain, but C is PreFilling too and has no downstream: the walk
        // reaches the terminal without ever finding a non-PreFilling target.
        let sink_hydros = vec![
            chain_hydro(1, Some(2), Some(FUTURE_ENTRY)),
            chain_hydro(2, Some(3), Some(FUTURE_ENTRY)),
            chain_hydro(3, None, Some(FUTURE_ENTRY)),
        ];
        let sink_cascade = CascadeTopology::build(&sink_hydros);
        let sink_positions = positions_of(&sink_hydros);

        assert_eq!(
            resolve_shortcircuit_target(&sink_hydros, &sink_cascade, &sink_positions, STAGE_ID, 0),
            None,
            "C is a PreFilling sink: the chain never reaches a non-PreFilling target"
        );
    }

    /// Derived: each feeder's `T` is added to the target's own `T` in ascending index,
    /// `(0.07 + 0.2) + 0.5`; both `PreFilling` plants end at `0.0`.
    #[test]
    fn effective_withdrawals_sum_a_prefilling_chain_into_its_target() {
        let hydros = vec![
            chain_hydro(1, Some(2), Some(FUTURE_ENTRY)),
            chain_hydro(2, Some(3), Some(FUTURE_ENTRY)),
            chain_hydro(3, None, None),
        ];
        let cascade = CascadeTopology::build(&hydros);
        let positions = positions_of(&hydros);
        let own = [0.2, 0.5, 0.07];

        let effective = effective_withdrawals(&hydros, &cascade, &positions, STAGE_ID, |h| own[h]);

        let bits: Vec<u64> = effective.iter().map(|t| t.to_bits()).collect();
        assert_eq!(
            bits,
            [0.0_f64, 0.0, (0.07 + 0.2) + 0.5].map(f64::to_bits),
            "feeders add to C in ascending index; A and B end at 0.0"
        );
    }

    /// Derived: a `PreFilling` chain with no non-`PreFilling` target sums into nothing;
    /// its plants read `0.0` and the unrelated plant D keeps its own `T`.
    #[test]
    fn effective_withdrawals_drop_a_sink_chain_and_touch_no_other_entry() {
        let hydros = vec![
            chain_hydro(1, Some(2), Some(FUTURE_ENTRY)),
            chain_hydro(2, None, Some(FUTURE_ENTRY)),
            chain_hydro(3, None, None),
        ];
        let cascade = CascadeTopology::build(&hydros);
        let positions = positions_of(&hydros);
        let own = [0.2, 0.5, 0.3];

        let effective = effective_withdrawals(&hydros, &cascade, &positions, STAGE_ID, |h| own[h]);

        let bits: Vec<u64> = effective.iter().map(|t| t.to_bits()).collect();
        assert_eq!(bits, [0.0_f64, 0.0, 0.3].map(f64::to_bits));
    }

    /// Derived: with no feeder the entry is the plant's own `T` bit for bit, `-0.0` and
    /// a negative return included; a sum started from `0.0` turns `-0.0` into `+0.0`.
    #[test]
    fn effective_withdrawals_keep_the_own_bits_of_a_plant_with_no_feeder() {
        let hydros = vec![chain_hydro(1, Some(2), None), chain_hydro(2, None, None)];
        let cascade = CascadeTopology::build(&hydros);
        let positions = positions_of(&hydros);
        let own = [-0.0, -3.5];

        let effective = effective_withdrawals(&hydros, &cascade, &positions, STAGE_ID, |h| own[h]);

        let bits: Vec<u64> = effective.iter().map(|t| t.to_bits()).collect();
        assert_eq!(bits, own.map(f64::to_bits));
    }

    /// Derived: two `PreFilling` feeders at indices 1 and 2 into target 0 add in index
    /// order, `(0.1 + 0.2) + 0.3`, which differs from `0.1 + (0.2 + 0.3)` in the last bit.
    #[test]
    fn effective_withdrawals_add_feeders_in_ascending_index() {
        let hydros = vec![
            chain_hydro(1, None, None),
            chain_hydro(2, Some(1), Some(FUTURE_ENTRY)),
            chain_hydro(3, Some(1), Some(FUTURE_ENTRY)),
        ];
        let cascade = CascadeTopology::build(&hydros);
        let positions = positions_of(&hydros);
        let own = [0.1, 0.2, 0.3];

        let effective = effective_withdrawals(&hydros, &cascade, &positions, STAGE_ID, |h| own[h]);

        let bits: Vec<u64> = effective.iter().map(|t| t.to_bits()).collect();
        assert_eq!(bits, [(0.1 + 0.2) + 0.3, 0.0, 0.0].map(f64::to_bits));
        assert_ne!(
            effective[0].to_bits(),
            (0.1 + (0.2 + 0.3_f64)).to_bits(),
            "the oracle must tell ascending-index order from a feeders-first sum"
        );
    }

    #[test]
    fn has_soft_storage_floor_holds_only_for_an_operating_filling_plant() {
        let plain = chain_hydro(1, None, None);
        assert!(!has_soft_storage_floor(&plain, 0));

        let entering_at_two = filling_hydro(0, Some(2));
        assert!(!has_soft_storage_floor(&entering_at_two, 1));
        assert!(has_soft_storage_floor(&entering_at_two, 2));

        let starting_at_three = filling_hydro(3, Some(4));
        assert!(!has_soft_storage_floor(&starting_at_three, 1));
        assert!(!has_soft_storage_floor(&starting_at_three, 3));
        assert!(has_soft_storage_floor(&starting_at_three, 4));
    }

    #[test]
    fn evaporation_target_range_orders_the_two_endpoints() {
        let rising = LinearizedEvaporation {
            intercept_m3s: 1.0,
            volume_slope_m3s_per_hm3: 0.5,
            coefficient_sign: EvaporationCoefficientSign::Positive,
        };
        let falling = LinearizedEvaporation {
            volume_slope_m3s_per_hm3: -0.5,
            ..rising
        };

        assert_eq!(evaporation_target_range(&rising, 2.0, 10.0), (2.0, 6.0));
        assert_eq!(evaporation_target_range(&falling, 2.0, 10.0), (-4.0, 0.0));
    }

    #[test]
    fn reachable_storage_reads_the_seed_clamp_never_the_stage_box() {
        let mut hydro = chain_hydro(1, None, None);
        hydro.min_storage_hm3 = 5.0;
        hydro.max_storage_hm3 = 200.0;
        let bounds = stage_bounds(40.0, 200.0);

        let slot = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (0, &bounds),
            None,
            (Boundary::Incoming, Boundary::Outgoing),
        );

        assert_eq!(slot, reachable(22.5, 22.5, 200.0));
    }

    #[test]
    fn reachable_storage_reads_the_predecessor_floor_and_ceiling() {
        let hydro = chain_hydro(1, None, None);
        let previous = stage_bounds(10.0, 150.0);
        let bounds = stage_bounds(30.0, 180.0);

        let slot = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (1, &bounds),
            Some((0, &previous)),
            (Boundary::Incoming, Boundary::Outgoing),
        );

        assert_eq!(slot, reachable(20.0, 20.0, 165.0));
    }

    #[test]
    fn reachable_storage_keeps_a_filling_plants_soft_floor_tight_and_its_hard_floor_zero() {
        let hydro = filling_hydro(0, Some(1));
        let bounds = stage_bounds(100.0, 200.0);

        let first_half = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (1, &bounds),
            Some((0, &bounds)),
            (Boundary::Incoming, Boundary::Interior(1)),
        );
        let second_half = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (1, &bounds),
            Some((0, &bounds)),
            (Boundary::Interior(1), Boundary::Outgoing),
        );
        assert_eq!(first_half, reachable(0.0, 0.0, 200.0));
        assert_eq!(second_half, reachable(50.0, 0.0, 200.0));

        let previous = stage_bounds(80.0, 190.0);
        let later = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (2, &bounds),
            Some((1, &previous)),
            (Boundary::Incoming, Boundary::Interior(1)),
        );
        assert_eq!(later, reachable(40.0, 0.0, 195.0));
    }

    #[test]
    fn reachable_storage_reads_the_seed_clamp_after_a_prefilling_predecessor() {
        let mut hydro = chain_hydro(1, None, Some(2));
        hydro.min_storage_hm3 = 5.0;
        hydro.max_storage_hm3 = 200.0;
        let previous = stage_bounds(40.0, 300.0);
        let bounds = stage_bounds(30.0, 180.0);

        let slot = evaporation_slot_reachable_storage(
            &hydro,
            0,
            (2, &bounds),
            Some((1, &previous)),
            (Boundary::Incoming, Boundary::Outgoing),
        );

        assert_eq!(slot, reachable(15.0, 15.0, 190.0));
    }
}
