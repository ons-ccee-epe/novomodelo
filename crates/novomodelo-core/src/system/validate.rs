//! Construction-time validation helpers for [`SystemBuilder::build()`](crate::SystemBuilder::build).

use std::collections::HashMap;

use chrono::NaiveDateTime;

use crate::{
    Bus, EnergyContract, EntityId, Hydro, HydroUnit, HydroUnitGroup, HydroUnitGroupViolation,
    HydroUnitInitialState, HydroUnitStateViolation, HydroUnitStatus, HydroUnitViolation, Line,
    NonControllableSource, PumpingStation, ResolvedBounds, Stage, Thermal, ThermalUnit,
    ThermalUnitInitialState, ThermalUnitPastGeneration, ThermalUnitPastGenerationViolation,
    ThermalUnitPhase, ThermalUnitStateViolation, ThermalUnitTrajectoryKind, ThermalUnitViolation,
    ValidationError, thermal_unit_phase_at,
};

pub(crate) trait HasId {
    fn entity_id(&self) -> EntityId;
}

impl HasId for Bus {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for Line {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for Hydro {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for Thermal {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for PumpingStation {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for EnergyContract {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}
impl HasId for NonControllableSource {
    fn entity_id(&self) -> EntityId {
        self.id
    }
}

pub(crate) fn build_index<T: HasId>(entities: &[T]) -> HashMap<EntityId, usize> {
    let mut index = HashMap::with_capacity(entities.len());
    for (i, entity) in entities.iter().enumerate() {
        index.insert(entity.entity_id(), i);
    }
    index
}

/// Keys are `i32` stage IDs, negative for pre-study stages.
pub(crate) fn build_stage_index(stages: &[Stage]) -> HashMap<i32, usize> {
    let mut index = HashMap::with_capacity(stages.len());
    for (i, stage) in stages.iter().enumerate() {
        index.insert(stage.id, i);
    }
    index
}

/// Pushes one `DuplicateId` per repeated id (a triplicate yields two), in ascending id
/// order, whatever the order of `items`.
pub(crate) fn check_duplicate_ids<T>(
    items: &[T],
    entity_type: &'static str,
    id_of: impl Fn(&T) -> EntityId,
    errors: &mut Vec<ValidationError>,
) {
    let mut ids: Vec<EntityId> = items.iter().map(id_of).collect();
    ids.sort_unstable_by_key(|id| id.0);
    for pair in ids.windows(2) {
        if pair[0] == pair[1] {
            errors.push(ValidationError::DuplicateId {
                entity_type,
                id: pair[0],
            });
        }
    }
}

/// Duplicate unit ids within each plant; units must be id-sorted
/// ([`Thermal::sort_units`]), and output is in `(thermal_id, unit_id)` order whatever the
/// order of same-id plants.
pub(crate) fn check_duplicate_thermal_unit_ids(
    thermals: &[Thermal],
    errors: &mut Vec<ValidationError>,
) {
    let mut duplicates: Vec<(EntityId, EntityId)> = thermals
        .iter()
        .flat_map(|thermal| {
            thermal
                .units
                .windows(2)
                .filter(|pair| pair[0].id == pair[1].id)
                .map(|pair| (thermal.id, pair[0].id))
        })
        .collect();
    duplicates.sort_by_key(|(thermal_id, unit_id)| (thermal_id.0, unit_id.0));
    errors.extend(duplicates.into_iter().map(|(thermal_id, unit_id)| {
        ValidationError::InvalidThermalUnit {
            thermal_id,
            unit_id,
            violation: ThermalUnitViolation::DuplicateId,
        }
    }));
}

/// Duplicate `(thermal_id, unit_id)` records, one error per equal-key adjacent pair.
///
/// Contract: `states` must be sorted by `(thermal_id, unit_id)` before calling, as `build`
/// sorts them; on unsorted input the adjacent-pair scan misses non-adjacent duplicates.
pub(crate) fn check_duplicate_thermal_unit_states(
    states: &[ThermalUnitInitialState],
    errors: &mut Vec<ValidationError>,
) {
    for pair in states.windows(2) {
        if pair[0].thermal_id == pair[1].thermal_id && pair[0].unit_id == pair[1].unit_id {
            errors.push(ValidationError::InvalidThermalUnitInitialState {
                thermal_id: pair[0].thermal_id,
                unit_id: pair[0].unit_id,
                violation: ThermalUnitStateViolation::DuplicateRecord,
            });
        }
    }
}

/// Duplicate group ids within each plant; groups must be id-sorted
/// ([`Hydro::sort_unit_groups`]), and output is in `(hydro_id, group_id)` order whatever the
/// order of same-id plants.
pub(crate) fn check_duplicate_hydro_unit_group_ids(
    hydros: &[Hydro],
    errors: &mut Vec<ValidationError>,
) {
    let mut duplicates: Vec<(EntityId, EntityId)> = hydros
        .iter()
        .flat_map(|hydro| {
            hydro
                .unit_groups
                .windows(2)
                .filter(|pair| pair[0].id == pair[1].id)
                .map(|pair| (hydro.id, pair[0].id))
        })
        .collect();
    duplicates.sort_by_key(|(hydro_id, group_id)| (hydro_id.0, group_id.0));
    errors.extend(duplicates.into_iter().map(|(hydro_id, group_id)| {
        ValidationError::InvalidHydroUnitGroup {
            hydro_id,
            group_id,
            violation: HydroUnitGroupViolation::DuplicateId,
        }
    }));
}

/// Duplicate unit ids within each group; units must be id-sorted
/// ([`HydroUnitGroup::sort_units`](crate::HydroUnitGroup::sort_units)), and output is in
/// `(hydro_id, group_id, unit_id)` order whatever the order of same-id plants and groups.
pub(crate) fn check_duplicate_hydro_unit_ids(hydros: &[Hydro], errors: &mut Vec<ValidationError>) {
    let mut duplicates: Vec<(EntityId, EntityId, EntityId)> = hydros
        .iter()
        .flat_map(|hydro| {
            hydro.unit_groups.iter().flat_map(move |group| {
                group
                    .units
                    .windows(2)
                    .filter(|pair| pair[0].id == pair[1].id)
                    .map(move |pair| (hydro.id, group.id, pair[0].id))
            })
        })
        .collect();
    duplicates.sort_by_key(|(hydro_id, group_id, unit_id)| (hydro_id.0, group_id.0, unit_id.0));
    errors.extend(duplicates.into_iter().map(|(hydro_id, group_id, unit_id)| {
        ValidationError::InvalidHydroUnit {
            hydro_id,
            group_id,
            unit_id,
            violation: HydroUnitViolation::DuplicateId,
        }
    }));
}

/// Duplicate `(hydro_id, group_id, unit_id)` records, one error per equal-key adjacent pair.
///
/// Contract: `states` must be sorted by `(hydro_id, group_id, unit_id)` before calling, as
/// `build` sorts them; on unsorted input the adjacent-pair scan misses non-adjacent duplicates.
pub(crate) fn check_duplicate_hydro_unit_states(
    states: &[HydroUnitInitialState],
    errors: &mut Vec<ValidationError>,
) {
    for pair in states.windows(2) {
        if pair[0].hydro_id == pair[1].hydro_id
            && pair[0].group_id == pair[1].group_id
            && pair[0].unit_id == pair[1].unit_id
        {
            errors.push(ValidationError::InvalidHydroUnitInitialState {
                hydro_id: pair[0].hydro_id,
                group_id: pair[0].group_id,
                unit_id: pair[0].unit_id,
                violation: HydroUnitStateViolation::DuplicateRecord,
            });
        }
    }
}

/// Bundles entity slices needed for cross-reference validation.
pub(crate) struct CrossRefEntities<'a> {
    pub(crate) lines: &'a [Line],
    pub(crate) hydros: &'a [Hydro],
    pub(crate) thermals: &'a [Thermal],
    pub(crate) pumping_stations: &'a [PumpingStation],
    pub(crate) contracts: &'a [EnergyContract],
    pub(crate) non_controllable_sources: &'a [NonControllableSource],
}

/// Validate every [`EntityId`] cross-reference field against the appropriate index,
/// appending all violations to `errors` — no short-circuiting on the first error.
pub(crate) fn validate_cross_references(
    entities: &CrossRefEntities<'_>,
    bus_index: &HashMap<EntityId, usize>,
    hydro_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    validate_line_refs(entities.lines, bus_index, errors);
    validate_hydro_refs(entities.hydros, hydro_index, errors);
    validate_thermal_refs(entities.thermals, bus_index, errors);
    validate_pumping_station_refs(entities.pumping_stations, bus_index, hydro_index, errors);
    validate_contract_refs(entities.contracts, bus_index, errors);
    validate_ncs_refs(entities.non_controllable_sources, bus_index, errors);
}

fn validate_line_refs(
    lines: &[Line],
    bus_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for line in lines {
        if !bus_index.contains_key(&line.source_bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "Line",
                source_id: line.id,
                field_name: "source_bus_id",
                referenced_id: line.source_bus_id,
                expected_type: "Bus",
            });
        }
        if !bus_index.contains_key(&line.target_bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "Line",
                source_id: line.id,
                field_name: "target_bus_id",
                referenced_id: line.target_bus_id,
                expected_type: "Bus",
            });
        }
    }
}

fn validate_hydro_refs(
    hydros: &[Hydro],
    hydro_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for hydro in hydros {
        if let Some(downstream_id) = hydro.downstream_id
            && !hydro_index.contains_key(&downstream_id)
        {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "Hydro",
                source_id: hydro.id,
                field_name: "downstream_id",
                referenced_id: downstream_id,
                expected_type: "Hydro",
            });
        }
        if let Some(ref diversion) = hydro.diversion
            && !hydro_index.contains_key(&diversion.downstream_id)
        {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "Hydro",
                source_id: hydro.id,
                field_name: "diversion.downstream_id",
                referenced_id: diversion.downstream_id,
                expected_type: "Hydro",
            });
        }
    }
}

fn validate_thermal_refs(
    thermals: &[Thermal],
    bus_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for thermal in thermals {
        if !bus_index.contains_key(&thermal.bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "Thermal",
                source_id: thermal.id,
                field_name: "bus_id",
                referenced_id: thermal.bus_id,
                expected_type: "Bus",
            });
        }
    }
}

fn validate_pumping_station_refs(
    pumping_stations: &[PumpingStation],
    bus_index: &HashMap<EntityId, usize>,
    hydro_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for ps in pumping_stations {
        if !bus_index.contains_key(&ps.bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "PumpingStation",
                source_id: ps.id,
                field_name: "bus_id",
                referenced_id: ps.bus_id,
                expected_type: "Bus",
            });
        }
        if !hydro_index.contains_key(&ps.source_hydro_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "PumpingStation",
                source_id: ps.id,
                field_name: "source_hydro_id",
                referenced_id: ps.source_hydro_id,
                expected_type: "Hydro",
            });
        }
        if !hydro_index.contains_key(&ps.destination_hydro_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "PumpingStation",
                source_id: ps.id,
                field_name: "destination_hydro_id",
                referenced_id: ps.destination_hydro_id,
                expected_type: "Hydro",
            });
        }
    }
}

fn validate_contract_refs(
    contracts: &[EnergyContract],
    bus_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for contract in contracts {
        if !bus_index.contains_key(&contract.bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "EnergyContract",
                source_id: contract.id,
                field_name: "bus_id",
                referenced_id: contract.bus_id,
                expected_type: "Bus",
            });
        }
    }
}

fn validate_ncs_refs(
    non_controllable_sources: &[NonControllableSource],
    bus_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for ncs in non_controllable_sources {
        if !bus_index.contains_key(&ncs.bus_id) {
            errors.push(ValidationError::InvalidReference {
                source_entity_type: "NonControllableSource",
                source_id: ncs.id,
                field_name: "bus_id",
                referenced_id: ncs.bus_id,
                expected_type: "Bus",
            });
        }
    }
}

/// Validate the filling config of every hydro that has one, appending all
/// violations to `errors` (no short-circuiting on the first).
///
/// For each `filling: Some(config)`:
/// - `filling_min_rate_m3s` must be non-negative: zero is valid (no minimum
///   accumulation required); only a negative or NaN rate is rejected.
/// - `entry_stage_id` must be `Some`.
/// - `start_stage_id < entry_stage_id`. Mirrors the novomodelo-io ordering guard here so
///   a `System` built directly via the public [`SystemBuilder`](super::SystemBuilder)
///   still rejects an inverted config, which otherwise mis-phases the reservoir in
///   the solver with no error. Validating `start_stage_id` against the study stage
///   set stays in novomodelo-io, which alone holds the horizon.
pub(crate) fn validate_filling_configs(hydros: &[Hydro], errors: &mut Vec<ValidationError>) {
    for hydro in hydros {
        if let Some(filling) = &hydro.filling {
            if filling.filling_min_rate_m3s.is_nan() || filling.filling_min_rate_m3s < 0.0 {
                errors.push(ValidationError::InvalidFillingConfig {
                    hydro_id: hydro.id,
                    reason: "filling_min_rate_m3s must be non-negative".to_string(),
                });
            }
            if hydro.entry_stage_id.is_none() {
                errors.push(ValidationError::InvalidFillingConfig {
                    hydro_id: hydro.id,
                    reason: "filling requires entry_stage_id to be set".to_string(),
                });
            }
            if let Some(entry) = hydro.entry_stage_id
                && filling.start_stage_id >= entry
            {
                errors.push(ValidationError::InvalidFillingConfig {
                    hydro_id: hydro.id,
                    reason: "filling start_stage_id must be less than entry_stage_id".to_string(),
                });
            }
        }
    }
}

fn is_finite_non_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

pub(crate) fn bounds_are_valid(min: f64, max: f64) -> bool {
    min.is_finite() && max.is_finite() && 0.0 <= min && min <= max
}

fn generation_bounds_are_valid(unit: &ThermalUnit) -> bool {
    bounds_are_valid(unit.min_generation_mw, unit.max_generation_mw)
}

fn validate_trajectory(
    levels: &[f64],
    kind: ThermalUnitTrajectoryKind,
    min_generation_mw: f64,
    reject: &mut impl FnMut(ThermalUnitViolation),
) {
    for (index, &level_mw) in levels.iter().enumerate() {
        let in_range = 0.0 <= level_mw && level_mw <= min_generation_mw;
        if !in_range {
            reject(ThermalUnitViolation::TrajectoryLevelOutOfRange {
                kind,
                index,
                level_mw,
            });
        }
    }
    for (previous_index, pair) in levels.windows(2).enumerate() {
        let ordered = match kind {
            ThermalUnitTrajectoryKind::Startup => pair[0] <= pair[1],
            ThermalUnitTrajectoryKind::Shutdown => pair[0] >= pair[1],
        };
        if !ordered {
            reject(ThermalUnitViolation::TrajectoryNotMonotone {
                kind,
                index: previous_index + 1,
            });
        }
    }
}

/// The tolerance is scaled by `max(1, envelope max)`, so summation rounding never rejects an
/// envelope its units cover.
const UNIT_CAPACITY_RELATIVE_TOLERANCE: f64 = 1e-9;

/// Sum of `unit_maxima` when it falls short of `envelope_max`, else `None`.
pub(crate) fn capacity_shortfall(
    envelope_max: f64,
    unit_maxima: impl Iterator<Item = f64>,
) -> Option<f64> {
    let units_max = unit_maxima.sum::<f64>();
    let tolerance = UNIT_CAPACITY_RELATIVE_TOLERANCE * envelope_max.max(1.0);
    // An infinite envelope maximum makes the tolerance infinite, which would accept any sum.
    let covered = envelope_max.is_finite() && envelope_max - units_max <= tolerance;
    (!covered).then_some(units_max)
}

fn largest_effective_max_mw(
    thermal: &Thermal,
    thermal_index: usize,
    study: &[Stage],
    bounds: &ResolvedBounds,
) -> f64 {
    let mut largest = thermal.max_generation_mw;
    for (stage, stage_index) in study.iter().zip(0..bounds.n_stages()) {
        for block_index in 0..stage.blocks.len() {
            let max_mw = bounds
                .thermal_bounds_at_block(thermal_index, stage_index, block_index)
                .max_generation_mw;
            // f64::max would drop a NaN maximum, which must stay refused.
            if max_mw.is_nan() || max_mw > largest {
                largest = max_mw;
            }
        }
    }
    largest
}

fn validate_unit_capacity(thermal: &Thermal, plant_max_mw: f64, errors: &mut Vec<ValidationError>) {
    if !thermal.units.iter().all(generation_bounds_are_valid) {
        return;
    }
    if let Some(units_max_mw) = capacity_shortfall(
        plant_max_mw,
        thermal.units.iter().map(|unit| unit.max_generation_mw),
    ) {
        errors.push(ValidationError::InsufficientThermalUnitCapacity {
            thermal_id: thermal.id,
            units_max_mw,
            plant_max_mw,
        });
    }
}

/// Appends every unit violation and plant capacity shortfall to `errors`. A unit with invalid
/// generation bounds skips the trajectory level and plant-maximum rules and exempts its plant
/// from the capacity rule, so one bad bound reports once; a plant without units has no capacity
/// rule.
///
/// Contract: `study` is the id-sorted stages with `id >= 0`, and `bounds` indexes thermals by
/// their position in `thermals`, so its thermal axis must hold a row for every plant; a shorter
/// axis panics in `ResolvedBounds::thermal_bounds_at_block` rather than being refused.
pub(crate) fn validate_thermal_units(
    thermals: &[Thermal],
    study: &[Stage],
    bounds: &ResolvedBounds,
    errors: &mut Vec<ValidationError>,
) {
    for (thermal_index, thermal) in thermals.iter().enumerate() {
        if thermal.units.is_empty() {
            continue;
        }
        let plant_max_mw = largest_effective_max_mw(thermal, thermal_index, study, bounds);
        for unit in &thermal.units {
            let mut reject = |violation| {
                errors.push(ValidationError::InvalidThermalUnit {
                    thermal_id: thermal.id,
                    unit_id: unit.id,
                    violation,
                });
            };
            if !generation_bounds_are_valid(unit) {
                reject(ThermalUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: unit.min_generation_mw,
                    max_generation_mw: unit.max_generation_mw,
                });
            }
            if !is_finite_non_negative(unit.min_up_time_hours) {
                reject(ThermalUnitViolation::InvalidMinUpTime {
                    min_up_time_hours: unit.min_up_time_hours,
                });
            }
            if !is_finite_non_negative(unit.min_down_time_hours) {
                reject(ThermalUnitViolation::InvalidMinDownTime {
                    min_down_time_hours: unit.min_down_time_hours,
                });
            }
            if unit.startup_trajectory.duration_seconds().is_none() {
                reject(ThermalUnitViolation::InvalidTrajectoryStep {
                    kind: ThermalUnitTrajectoryKind::Startup,
                    step_hours: unit.startup_trajectory.step_hours,
                });
            }
            if unit.shutdown_trajectory.duration_seconds().is_none() {
                reject(ThermalUnitViolation::InvalidTrajectoryStep {
                    kind: ThermalUnitTrajectoryKind::Shutdown,
                    step_hours: unit.shutdown_trajectory.step_hours,
                });
            }
            if generation_bounds_are_valid(unit) {
                validate_trajectory(
                    &unit.startup_trajectory.levels_mw,
                    ThermalUnitTrajectoryKind::Startup,
                    unit.min_generation_mw,
                    &mut reject,
                );
                validate_trajectory(
                    &unit.shutdown_trajectory.levels_mw,
                    ThermalUnitTrajectoryKind::Shutdown,
                    unit.min_generation_mw,
                    &mut reject,
                );
                if plant_max_mw.is_finite() && unit.min_generation_mw > plant_max_mw {
                    reject(ThermalUnitViolation::MinGenerationAbovePlantMax {
                        min_generation_mw: unit.min_generation_mw,
                        plant_max_mw,
                    });
                }
            }
        }
        validate_unit_capacity(thermal, plant_max_mw, errors);
    }
}

/// Appends an error for each record whose plant or unit does not resolve, then one for each
/// record switched after `t0`, then one for each record of a unit dispatchable at `t0` whose key
/// no window carries, then one for each declared unit without a record. A `t0` of `None` (no
/// study stage) skips the switch and window rules; an undefined phase skips the window rule.
///
/// Contract: `states` must be sorted by `(thermal_id, unit_id)` and `windows` by
/// `(thermal_id, unit_id, ..)`, as `build` leaves them; each plant's units must be id-sorted
/// ([`Thermal::sort_units`]) and free of duplicate ids; and `thermal_index` must be
/// [`build_index`] of `thermals`.
pub(crate) fn validate_thermal_unit_states(
    states: &[ThermalUnitInitialState],
    windows: &[ThermalUnitPastGeneration],
    thermals: &[Thermal],
    thermal_index: &HashMap<EntityId, usize>,
    t0: Option<NaiveDateTime>,
    errors: &mut Vec<ValidationError>,
) {
    for state in states {
        let (unit, reference_violation) = match thermal_index.get(&state.thermal_id) {
            None => (None, Some(ThermalUnitStateViolation::UnknownThermal)),
            Some(&position) => {
                let units = &thermals[position].units;
                match units.binary_search_by_key(&state.unit_id.0, |unit| unit.id.0) {
                    Ok(index) => (Some(&units[index]), None),
                    Err(_) => (None, Some(ThermalUnitStateViolation::UnknownUnit)),
                }
            }
        };
        let late_switch = t0.filter(|&t0| state.switched_at > t0).map(|t0| {
            ThermalUnitStateViolation::SwitchedAfterStudyStart {
                switched_at: state.switched_at,
                t0,
            }
        });
        let missing_window = t0
            .zip(unit)
            .filter(|&(t0, unit)| {
                matches!(
                    thermal_unit_phase_at(unit, state, t0),
                    Some(ThermalUnitPhase::Dispatchable { .. })
                ) && windows
                    .binary_search_by_key(&(state.thermal_id.0, state.unit_id.0), |window| {
                        (window.thermal_id.0, window.unit_id.0)
                    })
                    .is_err()
            })
            .map(|_| ThermalUnitStateViolation::MissingPastGeneration);
        for violation in reference_violation
            .into_iter()
            .chain(late_switch)
            .chain(missing_window)
        {
            errors.push(ValidationError::InvalidThermalUnitInitialState {
                thermal_id: state.thermal_id,
                unit_id: state.unit_id,
                violation,
            });
        }
    }
    for thermal in thermals {
        for unit in &thermal.units {
            let key = (thermal.id.0, unit.id.0);
            if states
                .binary_search_by_key(&key, |state| (state.thermal_id.0, state.unit_id.0))
                .is_err()
            {
                errors.push(ValidationError::InvalidThermalUnitInitialState {
                    thermal_id: thermal.id,
                    unit_id: unit.id,
                    violation: ThermalUnitStateViolation::MissingRecord,
                });
            }
        }
    }
}

/// Appends, per window, an error when its plant or unit does not resolve, one when its end is
/// not after its start, one when it starts before the immediately preceding window of the
/// same unit ends, one when its value lies outside `[0, max_generation_mw]` of a unit with valid
/// generation bounds, for the last window of each unit, one when it does not end at `t0`, and one
/// when the unit has a record and a defined phase at `t0` that is not dispatchable.
///
/// Contract: `windows` must be sorted by `(thermal_id, unit_id, start, end)` and `states` by
/// `(thermal_id, unit_id)`, as `build` leaves them; each plant's units must be id-sorted
/// ([`Thermal::sort_units`]); and `thermal_index` must be [`build_index`] of `thermals`. `t0` is
/// `None` without a study stage, which skips the newest-window and dispatchability rules.
pub(crate) fn validate_thermal_unit_past_generation(
    windows: &[ThermalUnitPastGeneration],
    states: &[ThermalUnitInitialState],
    thermals: &[Thermal],
    thermal_index: &HashMap<EntityId, usize>,
    t0: Option<NaiveDateTime>,
    errors: &mut Vec<ValidationError>,
) {
    for (i, window) in windows.iter().enumerate() {
        let mut reject = |violation| {
            errors.push(ValidationError::InvalidThermalUnitPastGeneration {
                thermal_id: window.thermal_id,
                unit_id: window.unit_id,
                start: window.start,
                violation,
            });
        };
        let mut unit = None;
        match thermal_index.get(&window.thermal_id) {
            None => reject(ThermalUnitPastGenerationViolation::UnknownThermal),
            Some(&position) => {
                let units = &thermals[position].units;
                match units.binary_search_by_key(&window.unit_id.0, |unit| unit.id.0) {
                    Ok(index) => unit = Some(&units[index]),
                    Err(_) => reject(ThermalUnitPastGenerationViolation::UnknownUnit),
                }
            }
        }
        if window.end <= window.start {
            reject(ThermalUnitPastGenerationViolation::EmptyOrInverted { end: window.end });
        }
        if let Some(previous) = windows[..i].last()
            && (previous.thermal_id, previous.unit_id) == (window.thermal_id, window.unit_id)
            && window.start < previous.end
        {
            reject(ThermalUnitPastGenerationViolation::Overlap {
                previous_end: previous.end,
            });
        }
        if let Some(unit) = unit
            && generation_bounds_are_valid(unit)
            && !(0.0..=unit.max_generation_mw).contains(&window.value_mw)
        {
            reject(ThermalUnitPastGenerationViolation::ValueOutOfRange {
                value_mw: window.value_mw,
                max_generation_mw: unit.max_generation_mw,
            });
        }
        if let Some(t0) = t0
            && unit.is_some()
            && windows.get(i + 1).is_none_or(|next| {
                (next.thermal_id, next.unit_id) != (window.thermal_id, window.unit_id)
            })
            && window.end != t0
        {
            reject(
                ThermalUnitPastGenerationViolation::NewestNotEndingAtStudyStart {
                    end: window.end,
                    t0,
                },
            );
        }
        if let Some(t0) = t0
            && let Some(unit) = unit
            && let Ok(index) = states
                .binary_search_by_key(&(window.thermal_id.0, window.unit_id.0), |state| {
                    (state.thermal_id.0, state.unit_id.0)
                })
            && let Some(phase) = thermal_unit_phase_at(unit, &states[index], t0)
            && !matches!(phase, ThermalUnitPhase::Dispatchable { .. })
        {
            reject(ThermalUnitPastGenerationViolation::UnitNotDispatchable);
        }
    }
}

/// Appends every unit violation and group capacity shortfall to `errors`. A unit with invalid
/// generation or turbined bounds exempts its group from both capacity rules, so one bad bound
/// reports once; a group without units has no capacity rule.
pub(crate) fn validate_hydro_units(hydros: &[Hydro], errors: &mut Vec<ValidationError>) {
    for hydro in hydros {
        for group in &hydro.unit_groups {
            for unit in &group.units {
                let mut reject = |violation| {
                    errors.push(ValidationError::InvalidHydroUnit {
                        hydro_id: hydro.id,
                        group_id: group.id,
                        unit_id: unit.id,
                        violation,
                    });
                };
                if !bounds_are_valid(unit.min_generation_mw, unit.max_generation_mw) {
                    reject(HydroUnitViolation::InvalidGenerationBounds {
                        min_generation_mw: unit.min_generation_mw,
                        max_generation_mw: unit.max_generation_mw,
                    });
                }
                if !bounds_are_valid(unit.min_turbined_m3s, unit.max_turbined_m3s) {
                    reject(HydroUnitViolation::InvalidTurbinedBounds {
                        min_turbined_m3s: unit.min_turbined_m3s,
                        max_turbined_m3s: unit.max_turbined_m3s,
                    });
                }
                if !is_finite_non_negative(unit.min_up_time_hours) {
                    reject(HydroUnitViolation::InvalidMinUpTime {
                        min_up_time_hours: unit.min_up_time_hours,
                    });
                }
                if !is_finite_non_negative(unit.min_down_time_hours) {
                    reject(HydroUnitViolation::InvalidMinDownTime {
                        min_down_time_hours: unit.min_down_time_hours,
                    });
                }
            }
            validate_hydro_unit_capacity(hydro.id, group, errors);
        }
    }
}

fn validate_hydro_unit_capacity(
    hydro_id: EntityId,
    group: &HydroUnitGroup,
    errors: &mut Vec<ValidationError>,
) {
    let unit_bounds_hold = group.units.iter().all(|unit| {
        bounds_are_valid(unit.min_generation_mw, unit.max_generation_mw)
            && bounds_are_valid(unit.min_turbined_m3s, unit.max_turbined_m3s)
    });
    if group.units.is_empty() || !unit_bounds_hold {
        return;
    }
    let mut reject = |violation| {
        errors.push(ValidationError::InvalidHydroUnitGroup {
            hydro_id,
            group_id: group.id,
            violation,
        });
    };
    if let Some(units_max_mw) = capacity_shortfall(
        group.max_generation_mw,
        group.units.iter().map(|unit| unit.max_generation_mw),
    ) {
        reject(HydroUnitGroupViolation::InsufficientGenerationCapacity {
            units_max_mw,
            group_max_mw: group.max_generation_mw,
        });
    }
    if let Some(units_max_m3s) = capacity_shortfall(
        group.max_turbined_m3s,
        group.units.iter().map(|unit| unit.max_turbined_m3s),
    ) {
        reject(HydroUnitGroupViolation::InsufficientTurbinedCapacity {
            units_max_m3s,
            group_max_m3s: group.max_turbined_m3s,
        });
    }
}

fn hydro_generation_status_violation(
    state: &HydroUnitInitialState,
    unit: &HydroUnit,
) -> Option<HydroUnitStateViolation> {
    let g = state.previous_generation_mw;
    let (min, max) = (unit.min_generation_mw, unit.max_generation_mw);
    match state.status {
        HydroUnitStatus::Off => (g != 0.0).then_some(HydroUnitStateViolation::OffWithGeneration {
            previous_generation_mw: g,
        }),
        HydroUnitStatus::On => {
            let within = min <= g && g <= max;
            (!within).then_some(HydroUnitStateViolation::OnGenerationOutsideBounds {
                previous_generation_mw: g,
                min_generation_mw: min,
                max_generation_mw: max,
            })
        }
    }
}

fn hydro_turbined_status_violation(
    state: &HydroUnitInitialState,
    unit: &HydroUnit,
) -> Option<HydroUnitStateViolation> {
    let q = state.previous_turbined_m3s;
    let (min, max) = (unit.min_turbined_m3s, unit.max_turbined_m3s);
    match state.status {
        HydroUnitStatus::Off => {
            (q != 0.0).then_some(HydroUnitStateViolation::OffWithTurbinedFlow {
                previous_turbined_m3s: q,
            })
        }
        HydroUnitStatus::On => {
            let within = min <= q && q <= max;
            (!within).then_some(HydroUnitStateViolation::OnTurbinedOutsideBounds {
                previous_turbined_m3s: q,
                min_turbined_m3s: min,
                max_turbined_m3s: max,
            })
        }
    }
}

/// Appends every initial-state violation to `errors`. Each quantity's status rule runs only when
/// the unit resolves and both that quantity's previous value and the unit's bounds for it are
/// valid, so each bad input reports once.
///
/// Contract: each plant's groups and each group's units must be id-sorted and free of duplicate
/// ids, and `hydro_index` must be [`build_index`] of `hydros`.
pub(crate) fn validate_hydro_unit_states(
    states: &[HydroUnitInitialState],
    hydros: &[Hydro],
    hydro_index: &HashMap<EntityId, usize>,
    errors: &mut Vec<ValidationError>,
) {
    for state in states {
        let mut reject = |violation| {
            errors.push(ValidationError::InvalidHydroUnitInitialState {
                hydro_id: state.hydro_id,
                group_id: state.group_id,
                unit_id: state.unit_id,
                violation,
            });
        };
        let plant = hydro_index
            .get(&state.hydro_id)
            .map(|&position| &hydros[position]);
        let group = plant.and_then(|plant| {
            plant
                .unit_groups
                .binary_search_by_key(&state.group_id.0, |group| group.id.0)
                .ok()
                .map(|position| &plant.unit_groups[position])
        });
        let unit = group.and_then(|group| {
            group
                .units
                .binary_search_by_key(&state.unit_id.0, |unit| unit.id.0)
                .ok()
                .map(|position| &group.units[position])
        });
        if plant.is_none() {
            reject(HydroUnitStateViolation::UnknownHydro);
        } else if group.is_none() {
            reject(HydroUnitStateViolation::UnknownGroup);
        } else if unit.is_none() {
            reject(HydroUnitStateViolation::UnknownUnit);
        }
        if !is_finite_non_negative(state.time_in_state_hours) {
            reject(HydroUnitStateViolation::InvalidTimeInState {
                time_in_state_hours: state.time_in_state_hours,
            });
        }
        let generation_is_valid = is_finite_non_negative(state.previous_generation_mw);
        if !generation_is_valid {
            reject(HydroUnitStateViolation::InvalidPreviousGeneration {
                previous_generation_mw: state.previous_generation_mw,
            });
        }
        let turbined_is_valid = is_finite_non_negative(state.previous_turbined_m3s);
        if !turbined_is_valid {
            reject(HydroUnitStateViolation::InvalidPreviousTurbined {
                previous_turbined_m3s: state.previous_turbined_m3s,
            });
        }
        if let Some(unit) = unit
            && generation_is_valid
            && bounds_are_valid(unit.min_generation_mw, unit.max_generation_mw)
            && let Some(violation) = hydro_generation_status_violation(state, unit)
        {
            reject(violation);
        }
        if let Some(unit) = unit
            && turbined_is_valid
            && bounds_are_valid(unit.min_turbined_m3s, unit.max_turbined_m3s)
            && let Some(violation) = hydro_turbined_status_violation(state, unit)
        {
            reject(violation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_index, check_duplicate_hydro_unit_group_ids, check_duplicate_hydro_unit_ids,
        check_duplicate_hydro_unit_states, check_duplicate_thermal_unit_ids,
        check_duplicate_thermal_unit_states, generation_bounds_are_valid,
        validate_hydro_unit_states, validate_hydro_units, validate_thermal_unit_past_generation,
        validate_thermal_unit_states, validate_thermal_units,
    };
    use chrono::NaiveDateTime;

    use crate::test_support::{
        HydroSpec, HydroUnitSpec, HydroUnitStateSpec, MirrorUnitGroup, StageSpec, ThermalSpec,
        UnitGroupSpec, date_time, f64_bits_eq, make_hydro, make_hydro_unit, make_hydro_unit_state,
        make_stage, make_thermal, make_thermal_unit, make_thermal_unit_past_generation,
        make_thermal_unit_state, make_unit_group,
    };
    use crate::{
        BlockBoundsCountsSpec, BoundsCountsSpec, BoundsDefaults, ContractBlockBounds, EntityId,
        Hydro, HydroBlockBounds, HydroStageBounds, HydroUnit, HydroUnitGroup,
        HydroUnitGroupViolation, HydroUnitInitialState, HydroUnitStateViolation, HydroUnitStatus,
        HydroUnitViolation, LineBlockBounds, PowerTrajectory, PumpingBlockBounds,
        ResolvedBlockBounds, ResolvedBounds, Stage, Thermal, ThermalBlockBounds, ThermalUnit,
        ThermalUnitInitialState, ThermalUnitPastGeneration, ThermalUnitPastGenerationViolation,
        ThermalUnitStateViolation, ThermalUnitSwitch, ThermalUnitTrajectoryKind,
        ThermalUnitViolation, ValidationError,
    };

    fn plant_without_capacity_floor(units: Vec<ThermalUnit>) -> Thermal {
        let max_generation_mw = units
            .iter()
            .filter(|unit| generation_bounds_are_valid(unit))
            .map(|unit| unit.min_generation_mw)
            .fold(0.0, f64::max);
        make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            max_generation_mw,
            units,
            ..Default::default()
        })
    }

    fn validated(units: Vec<ThermalUnit>) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_thermal_units(
            &[plant_without_capacity_floor(units)],
            &[],
            &ResolvedBounds::empty(),
            &mut errors,
        );
        errors
    }

    fn plant_errors_in_study(
        max_generation_mw: f64,
        units: Vec<ThermalUnit>,
        study: &[Stage],
        bounds: &ResolvedBounds,
    ) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_thermal_units(
            &[make_thermal(ThermalSpec {
                id: 1,
                bus_id: 1,
                max_generation_mw,
                units,
                ..Default::default()
            })],
            study,
            bounds,
            &mut errors,
        );
        errors
    }

    fn plant_errors(max_generation_mw: f64, units: Vec<ThermalUnit>) -> Vec<ValidationError> {
        plant_errors_in_study(max_generation_mw, units, &[], &ResolvedBounds::empty())
    }

    fn single_plant_bounds() -> ResolvedBounds {
        ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 0,
                n_thermals: 1,
                n_lines: 0,
                n_pumping: 0,
                n_contracts: 0,
                n_stages: 1,
            },
            &BoundsDefaults {
                hydro: HydroStageBounds {
                    min_storage_hm3: 0.0,
                    max_storage_hm3: 0.0,
                    filling_min_rate_m3s: 0.0,
                    water_withdrawal_m3s: 0.0,
                },
                hydro_block: HydroBlockBounds::default(),
                thermal_block: ThermalBlockBounds {
                    min_generation_mw: 0.0,
                    max_generation_mw: 100.0,
                    cost_per_mwh: 0.0,
                },
                line_block: LineBlockBounds {
                    direct_mw: 0.0,
                    reverse_mw: 0.0,
                },
                pumping_block: PumpingBlockBounds {
                    min_flow_m3s: 0.0,
                    max_flow_m3s: 0.0,
                },
                contract_block: ContractBlockBounds {
                    min_mw: 0.0,
                    max_mw: 0.0,
                    price_per_mwh: 0.0,
                },
            },
        )
    }

    fn single_plant_bounds_with_block_max(max_generation_mw: f64) -> ResolvedBounds {
        let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
            n_hydros: 0,
            n_thermals: 1,
            n_lines: 0,
            n_pumping: 0,
            n_contracts: 0,
            n_stages: 1,
            max_blocks: 1,
        });
        overlay
            .thermal_override_mut(0, 0, 0)
            .expect("cell is in range")
            .max_generation_mw = Some(max_generation_mw);
        let mut bounds = single_plant_bounds();
        bounds.set_block_overlay(overlay);
        bounds
    }

    fn units_with_maxima(min_generation_mw: f64, maxima: &[f64]) -> Vec<ThermalUnit> {
        maxima
            .iter()
            .zip(1..)
            .map(|(&max_generation_mw, id)| ThermalUnit {
                min_generation_mw,
                max_generation_mw,
                ..make_thermal_unit(id)
            })
            .collect()
    }

    #[test]
    fn thermal_unit_scalar_rules_accept_zero_maximum_and_zero_durations() {
        let errors = validated(vec![
            make_thermal_unit(1),
            ThermalUnit {
                min_generation_mw: 0.0,
                max_generation_mw: 0.0,
                ..make_thermal_unit(2)
            },
            ThermalUnit {
                min_generation_mw: -0.0,
                max_generation_mw: 0.0,
                ..make_thermal_unit(3)
            },
        ]);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn thermal_unit_generation_bounds_reject_negative_inverted_and_non_finite() {
        let bounds = [
            (-1.0, 10.0),
            (50.0, 40.0),
            (0.0, f64::INFINITY),
            (f64::NAN, 10.0),
            (0.0, f64::NAN),
        ];
        let errors = validated(
            bounds
                .into_iter()
                .zip(1..)
                .map(|((min_generation_mw, max_generation_mw), id)| ThermalUnit {
                    min_generation_mw,
                    max_generation_mw,
                    ..make_thermal_unit(id)
                })
                .collect(),
        );

        assert!(
            matches!(
                errors.as_slice(),
                [
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(1),
                        violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(2),
                        violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(3),
                        violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(4),
                        violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(5),
                        violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                        ..
                    },
                ]
            ),
            "unexpected errors: {errors:?}"
        );
    }

    #[test]
    fn thermal_unit_durations_reject_negative_and_non_finite() {
        let errors = validated(vec![
            ThermalUnit {
                min_up_time_hours: -1.0,
                ..make_thermal_unit(1)
            },
            ThermalUnit {
                min_down_time_hours: f64::INFINITY,
                ..make_thermal_unit(2)
            },
            ThermalUnit {
                min_up_time_hours: f64::NAN,
                min_down_time_hours: -0.5,
                ..make_thermal_unit(3)
            },
        ]);

        assert!(
            matches!(
                errors.as_slice(),
                [
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(1),
                        violation: ThermalUnitViolation::InvalidMinUpTime { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(2),
                        violation: ThermalUnitViolation::InvalidMinDownTime { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(3),
                        violation: ThermalUnitViolation::InvalidMinUpTime { .. },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        unit_id: EntityId(3),
                        violation: ThermalUnitViolation::InvalidMinDownTime { .. },
                        ..
                    },
                ]
            ),
            "unexpected errors: {errors:?}"
        );
    }

    fn unit_with_trajectories(
        id: i32,
        startup_levels_mw: &[f64],
        shutdown_levels_mw: &[f64],
    ) -> ThermalUnit {
        ThermalUnit {
            min_generation_mw: 20.0,
            max_generation_mw: 60.0,
            startup_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: startup_levels_mw.to_vec(),
            },
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: shutdown_levels_mw.to_vec(),
            },
            ..make_thermal_unit(id)
        }
    }

    fn invalid_unit_1(violation: ThermalUnitViolation) -> ValidationError {
        ValidationError::InvalidThermalUnit {
            thermal_id: EntityId(1),
            unit_id: EntityId(1),
            violation,
        }
    }

    #[test]
    fn thermal_unit_trajectories_accept_empty_flat_and_monotone_levels() {
        let errors = validated(vec![
            unit_with_trajectories(1, &[], &[]),
            unit_with_trajectories(2, &[0.0, 20.0], &[20.0, 0.0]),
            unit_with_trajectories(3, &[20.0, 20.0], &[20.0]),
            unit_with_trajectories(4, &[5.0, 10.0, 15.0, 20.0], &[20.0, 5.0]),
            unit_with_trajectories(5, &[5.0, 10.0], &[15.0, 5.0]),
        ]);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn thermal_unit_trajectories_accept_the_reviewed_repeated_levels() {
        let errors = validated(vec![
            unit_with_trajectories(1, &[10.0, 10.0, 20.0], &[20.0, 10.0, 0.0, 0.0]),
            unit_with_trajectories(2, &[0.0, 0.0, 10.0, 20.0], &[]),
        ]);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn thermal_unit_startup_trajectory_violations_are_reported_in_rule_order() {
        let errors = validated(vec![unit_with_trajectories(1, &[10.0, 25.0, 5.0], &[])]);

        assert_eq!(
            errors,
            vec![
                invalid_unit_1(ThermalUnitViolation::TrajectoryLevelOutOfRange {
                    kind: ThermalUnitTrajectoryKind::Startup,
                    index: 1,
                    level_mw: 25.0,
                }),
                invalid_unit_1(ThermalUnitViolation::TrajectoryNotMonotone {
                    kind: ThermalUnitTrajectoryKind::Startup,
                    index: 2,
                }),
            ]
        );
    }

    #[test]
    fn thermal_unit_shutdown_trajectory_violations_are_reported_in_rule_order() {
        let errors = validated(vec![unit_with_trajectories(1, &[], &[15.0, 18.0, -1.0])]);

        assert_eq!(
            errors,
            vec![
                invalid_unit_1(ThermalUnitViolation::TrajectoryLevelOutOfRange {
                    kind: ThermalUnitTrajectoryKind::Shutdown,
                    index: 2,
                    level_mw: -1.0,
                }),
                invalid_unit_1(ThermalUnitViolation::TrajectoryNotMonotone {
                    kind: ThermalUnitTrajectoryKind::Shutdown,
                    index: 1,
                }),
            ]
        );
    }

    #[test]
    fn thermal_unit_trajectory_with_nan_level_is_rejected() {
        let errors = validated(vec![unit_with_trajectories(1, &[f64::NAN, 20.0], &[])]);

        assert!(
            matches!(
                errors.as_slice(),
                [
                    ValidationError::InvalidThermalUnit {
                        violation: ThermalUnitViolation::TrajectoryLevelOutOfRange {
                            kind: ThermalUnitTrajectoryKind::Startup,
                            index: 0,
                            level_mw,
                        },
                        ..
                    },
                    ValidationError::InvalidThermalUnit {
                        violation: ThermalUnitViolation::TrajectoryNotMonotone {
                            kind: ThermalUnitTrajectoryKind::Startup,
                            index: 1,
                        },
                        ..
                    },
                ] if level_mw.is_nan()
            ),
            "unexpected errors: {errors:?}"
        );
    }

    #[test]
    fn thermal_unit_trajectory_rules_are_skipped_when_generation_bounds_fail() {
        let errors = validated(vec![ThermalUnit {
            min_generation_mw: 50.0,
            max_generation_mw: 40.0,
            startup_trajectory: PowerTrajectory {
                step_hours: 0.5,
                levels_mw: vec![60.0],
            },
            ..make_thermal_unit(1)
        }]);

        assert_eq!(
            errors,
            vec![invalid_unit_1(
                ThermalUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                }
            )]
        );
    }

    fn startup_trajectory_unit(step_hours: f64, levels_mw: Vec<f64>) -> ThermalUnit {
        ThermalUnit {
            startup_trajectory: PowerTrajectory {
                step_hours,
                levels_mw,
            },
            ..make_thermal_unit(1)
        }
    }

    #[test]
    fn thermal_unit_trajectory_step_must_be_a_positive_whole_number_of_seconds() {
        for step_hours in [0.5, 1.0] {
            let errors = validated(vec![startup_trajectory_unit(step_hours, Vec::new())]);
            assert!(errors.is_empty(), "step {step_hours}: {errors:?}");
        }

        for step_hours in [0.0, -0.5, f64::NAN, f64::INFINITY, 1.0 / 7.0] {
            let errors = validated(vec![startup_trajectory_unit(step_hours, Vec::new())]);
            let is_declared_step = |declared: f64| {
                if step_hours.is_nan() {
                    declared.is_nan()
                } else {
                    declared == step_hours
                }
            };
            assert!(
                matches!(
                    errors.as_slice(),
                    [ValidationError::InvalidThermalUnit {
                        violation: ThermalUnitViolation::InvalidTrajectoryStep {
                            kind: ThermalUnitTrajectoryKind::Startup,
                            step_hours: declared,
                        },
                        ..
                    }] if is_declared_step(*declared)
                ),
                "step {step_hours}: {errors:?}"
            );
        }
    }

    #[test]
    fn thermal_unit_trajectory_step_is_checked_with_empty_levels_and_invalid_bounds() {
        let errors = validated(vec![ThermalUnit {
            min_generation_mw: 50.0,
            max_generation_mw: 40.0,
            shutdown_trajectory: PowerTrajectory {
                step_hours: 0.0,
                levels_mw: Vec::new(),
            },
            ..make_thermal_unit(1)
        }]);

        assert_eq!(
            errors,
            vec![
                invalid_unit_1(ThermalUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                }),
                invalid_unit_1(ThermalUnitViolation::InvalidTrajectoryStep {
                    kind: ThermalUnitTrajectoryKind::Shutdown,
                    step_hours: 0.0,
                }),
            ]
        );
    }

    #[test]
    fn thermal_unit_trajectory_duration_must_fit_in_64_bit_seconds() {
        let errors = validated(vec![startup_trajectory_unit(1e12, vec![0.0; 2562])]);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");

        let errors = validated(vec![startup_trajectory_unit(1e12, vec![0.0; 2563])]);
        assert_eq!(
            errors,
            vec![invalid_unit_1(
                ThermalUnitViolation::InvalidTrajectoryStep {
                    kind: ThermalUnitTrajectoryKind::Startup,
                    step_hours: 1e12,
                }
            )]
        );
    }

    #[test]
    fn duplicate_thermal_unit_ids_are_reported_in_key_order() {
        let plant = |id, unit_ids: &[i32]| {
            make_thermal(ThermalSpec {
                id,
                bus_id: 1,
                units: unit_ids
                    .iter()
                    .map(|&unit_id| make_thermal_unit(unit_id))
                    .collect(),
                ..Default::default()
            })
        };
        let duplicate = |thermal_id, unit_id| ValidationError::InvalidThermalUnit {
            thermal_id: EntityId(thermal_id),
            unit_id: EntityId(unit_id),
            violation: ThermalUnitViolation::DuplicateId,
        };

        let mut errors = Vec::new();
        check_duplicate_thermal_unit_ids(
            &[plant(2, &[4, 4]), plant(2, &[3, 3]), plant(1, &[5, 5, 5])],
            &mut errors,
        );

        assert_eq!(
            errors,
            vec![
                duplicate(1, 5),
                duplicate(1, 5),
                duplicate(2, 3),
                duplicate(2, 4),
            ]
        );
    }

    #[test]
    fn unit_capacity_accepts_a_sum_within_tolerance_of_the_plant_maximum() {
        let cases: [(f64, [f64; 2]); 2] = [(300.3, [100.1, 200.2]), (300.0, [150.0, 150.0])];
        for (plant_max_mw, maxima) in cases {
            let errors = plant_errors(plant_max_mw, units_with_maxima(30.0, &maxima));
            assert!(errors.is_empty(), "plant max {plant_max_mw}: {errors:?}");
        }
    }

    #[test]
    fn unit_capacity_rejects_a_shortfall_beyond_tolerance() {
        let errors = plant_errors(100.0, units_with_maxima(30.0, &[40.0, 59.0]));

        assert_eq!(
            errors,
            vec![ValidationError::InsufficientThermalUnitCapacity {
                thermal_id: EntityId(1),
                units_max_mw: 99.0,
                plant_max_mw: 100.0,
            }]
        );
    }

    #[test]
    fn unit_capacity_tolerance_scales_with_the_plant_maximum() {
        let cases: [(f64, &[f64], bool); 5] = [
            (1e6, &[5e5, 5e5 - 1e-4], true),
            (1e6, &[5e5, 5e5 - 1e-2], false),
            (0.5, &[0.5 - 1e-10], true),
            (0.5, &[0.5 - 1e-8], false),
            // 2e-9 is exactly twice 1e-9 in f64, so the shortfall equals the floored tolerance.
            (2e-9, &[1e-9], true),
        ];
        for (plant_max_mw, maxima, accepted) in cases {
            let errors = plant_errors(plant_max_mw, units_with_maxima(0.0, maxima));
            assert_eq!(
                errors.is_empty(),
                accepted,
                "plant max {plant_max_mw}, unit maxima {maxima:?}: {errors:?}"
            );
        }
    }

    #[test]
    fn unit_capacity_rejects_a_nan_plant_maximum() {
        let errors = plant_errors(f64::NAN, units_with_maxima(30.0, &[100.0]));

        assert!(
            matches!(
                errors.as_slice(),
                [ValidationError::InsufficientThermalUnitCapacity {
                    thermal_id: EntityId(1),
                    ..
                }]
            ),
            "{errors:?}"
        );
    }

    #[test]
    fn unit_capacity_rejects_an_infinite_plant_maximum() {
        for plant_max_mw in [f64::INFINITY, f64::NEG_INFINITY] {
            let errors = plant_errors(plant_max_mw, units_with_maxima(30.0, &[100.0]));

            assert!(
                matches!(
                    errors.as_slice(),
                    [ValidationError::InsufficientThermalUnitCapacity {
                        thermal_id: EntityId(1),
                        ..
                    }]
                ),
                "plant max {plant_max_mw}: {errors:?}"
            );
        }
    }

    #[test]
    fn unit_capacity_covers_the_largest_effective_maximum_over_study_blocks() {
        let study = [make_stage(StageSpec::default())];
        let units = || units_with_maxima(30.0, &[60.0, 60.0]);
        let insufficient = |plant_max_mw| {
            vec![ValidationError::InsufficientThermalUnitCapacity {
                thermal_id: EntityId(1),
                units_max_mw: 120.0,
                plant_max_mw,
            }]
        };

        assert!(plant_errors(100.0, units()).is_empty());

        let mut stage_base_150 = single_plant_bounds();
        stage_base_150
            .thermal_block_base_mut(0, 0)
            .max_generation_mw = 150.0;
        assert_eq!(
            plant_errors_in_study(100.0, units(), &study, &stage_base_150),
            insufficient(150.0)
        );

        assert_eq!(
            plant_errors_in_study(
                100.0,
                units(),
                &study,
                &single_plant_bounds_with_block_max(200.0)
            ),
            insufficient(200.0)
        );
    }

    #[test]
    fn unit_capacity_rejects_a_nan_effective_maximum() {
        let study = [make_stage(StageSpec::default())];
        let errors = plant_errors_in_study(
            100.0,
            units_with_maxima(30.0, &[60.0, 60.0]),
            &study,
            &single_plant_bounds_with_block_max(f64::NAN),
        );

        assert!(
            matches!(
                errors.as_slice(),
                [ValidationError::InsufficientThermalUnitCapacity {
                    thermal_id: EntityId(1),
                    plant_max_mw,
                    ..
                }] if plant_max_mw.is_nan()
            ),
            "{errors:?}"
        );
    }

    #[test]
    fn unit_capacity_skips_plants_without_units_or_with_invalid_unit_bounds() {
        assert!(plant_errors(100.0, Vec::new()).is_empty());

        let errors = plant_errors(
            100.0,
            vec![ThermalUnit {
                min_generation_mw: 0.0,
                max_generation_mw: f64::NAN,
                ..make_thermal_unit(1)
            }],
        );

        assert!(
            matches!(
                errors.as_slice(),
                [ValidationError::InvalidThermalUnit {
                    violation: ThermalUnitViolation::InvalidGenerationBounds { .. },
                    ..
                }]
            ),
            "{errors:?}"
        );
    }

    #[test]
    fn unit_minimum_above_the_plant_maximum_is_refused() {
        let errors = plant_errors(100.0, units_with_maxima(120.0, &[150.0]));

        assert_eq!(
            errors,
            vec![invalid_unit_1(
                ThermalUnitViolation::MinGenerationAbovePlantMax {
                    min_generation_mw: 120.0,
                    plant_max_mw: 100.0,
                }
            )]
        );
    }

    #[test]
    fn unit_minimum_is_measured_against_the_largest_effective_maximum() {
        let study = [make_stage(StageSpec::default())];
        let mut stage_base_130 = single_plant_bounds();
        stage_base_130
            .thermal_block_base_mut(0, 0)
            .max_generation_mw = 130.0;

        let errors = plant_errors_in_study(
            100.0,
            units_with_maxima(120.0, &[150.0]),
            &study,
            &stage_base_130,
        );

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn unit_minimum_rule_is_skipped_for_invalid_bounds_and_non_finite_plant_maximum() {
        let errors = plant_errors(
            100.0,
            vec![ThermalUnit {
                min_generation_mw: 120.0,
                max_generation_mw: 110.0,
                ..make_thermal_unit(1)
            }],
        );
        assert_eq!(
            errors,
            vec![invalid_unit_1(
                ThermalUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 120.0,
                    max_generation_mw: 110.0,
                }
            )]
        );

        for plant_max_mw in [f64::NAN, f64::NEG_INFINITY] {
            let errors = plant_errors(plant_max_mw, units_with_maxima(120.0, &[150.0]));
            assert!(
                matches!(
                    errors.as_slice(),
                    [ValidationError::InsufficientThermalUnitCapacity {
                        thermal_id: EntityId(1),
                        ..
                    }]
                ),
                "plant max {plant_max_mw}: {errors:?}"
            );
        }
    }

    fn state(thermal_id: i32, unit_id: i32) -> ThermalUnitInitialState {
        make_thermal_unit_state(thermal_id, unit_id)
    }

    fn invalid_state(
        thermal_id: i32,
        unit_id: i32,
        violation: ThermalUnitStateViolation,
    ) -> ValidationError {
        ValidationError::InvalidThermalUnitInitialState {
            thermal_id: EntityId(thermal_id),
            unit_id: EntityId(unit_id),
            violation,
        }
    }

    fn state_errors_with_windows(
        states: &[ThermalUnitInitialState],
        windows: &[ThermalUnitPastGeneration],
        thermals: &[Thermal],
        t0: Option<NaiveDateTime>,
    ) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_thermal_unit_states(
            states,
            windows,
            thermals,
            &build_index(thermals),
            t0,
            &mut errors,
        );
        errors
    }

    fn state_errors_at(
        states: &[ThermalUnitInitialState],
        thermals: &[Thermal],
        t0: Option<NaiveDateTime>,
    ) -> Vec<ValidationError> {
        state_errors_with_windows(states, &[], thermals, t0)
    }

    fn state_errors(
        states: &[ThermalUnitInitialState],
        thermals: &[Thermal],
    ) -> Vec<ValidationError> {
        state_errors_at(states, thermals, None)
    }

    #[test]
    fn duplicate_thermal_unit_states_are_reported_once_per_adjacent_pair() {
        let mut errors = Vec::new();
        check_duplicate_thermal_unit_states(
            &[
                state(1, 1),
                state(1, 1),
                state(1, 1),
                state(2, 3),
                state(2, 3),
            ],
            &mut errors,
        );

        assert_eq!(
            errors,
            vec![
                invalid_state(1, 1, ThermalUnitStateViolation::DuplicateRecord),
                invalid_state(1, 1, ThermalUnitStateViolation::DuplicateRecord),
                invalid_state(2, 3, ThermalUnitStateViolation::DuplicateRecord),
            ]
        );
    }

    #[test]
    fn thermal_unit_state_references_resolve_against_plant_units() {
        let thermals = [
            make_thermal(ThermalSpec {
                id: 1,
                bus_id: 1,
                units: units_with_maxima(30.0, &[100.0, 100.0]),
                ..Default::default()
            }),
            make_thermal(ThermalSpec {
                id: 2,
                bus_id: 1,
                ..Default::default()
            }),
        ];

        let errors = state_errors(
            &[
                state(1, 1),
                state(1, 2),
                state(1, 3),
                state(2, 1),
                state(9, 1),
            ],
            &thermals,
        );

        assert_eq!(
            errors,
            vec![
                invalid_state(1, 3, ThermalUnitStateViolation::UnknownUnit),
                invalid_state(2, 1, ThermalUnitStateViolation::UnknownUnit),
                invalid_state(9, 1, ThermalUnitStateViolation::UnknownThermal),
            ]
        );
    }

    fn plant_with_two_units() -> [Thermal; 1] {
        [make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            units: units_with_maxima(30.0, &[100.0, 100.0]),
            ..Default::default()
        })]
    }

    #[test]
    fn every_declared_unit_needs_one_initial_state_record() {
        let errors = state_errors(&[state(1, 1)], &plant_with_two_units());

        assert_eq!(
            errors,
            vec![invalid_state(
                1,
                2,
                ThermalUnitStateViolation::MissingRecord
            )]
        );
    }

    #[test]
    fn a_record_for_another_unit_does_not_satisfy_a_declared_unit() {
        let errors = state_errors(&[state(1, 1), state(1, 3)], &plant_with_two_units());

        assert_eq!(
            errors,
            vec![
                invalid_state(1, 3, ThermalUnitStateViolation::UnknownUnit),
                invalid_state(1, 2, ThermalUnitStateViolation::MissingRecord),
            ]
        );
    }

    fn state_switched_at(
        thermal_id: i32,
        unit_id: i32,
        switched_at: &str,
    ) -> ThermalUnitInitialState {
        ThermalUnitInitialState {
            switched_at: date_time(switched_at),
            ..state(thermal_id, unit_id)
        }
    }

    #[test]
    fn switch_after_the_study_start_is_refused() {
        let errors = state_errors_at(
            &[
                state_switched_at(1, 1, "2026-04-02T00:00:01"),
                state_switched_at(1, 2, "2026-04-02T00:00:00"),
            ],
            &plant_with_two_units(),
            Some(date_time("2026-04-02T00:00:00")),
        );

        assert_eq!(
            errors,
            vec![invalid_state(
                1,
                1,
                ThermalUnitStateViolation::SwitchedAfterStudyStart {
                    switched_at: date_time("2026-04-02T00:00:01"),
                    t0: date_time("2026-04-02T00:00:00"),
                }
            )]
        );
    }

    #[test]
    fn switch_rule_is_skipped_without_a_study_stage() {
        let errors = state_errors_at(
            &[
                state_switched_at(1, 1, "2099-01-01T00:00:00"),
                state_switched_at(1, 2, "2099-01-01T00:00:00"),
            ],
            &plant_with_two_units(),
            None,
        );

        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn switch_rule_follows_the_reference_rules_and_precedes_the_missing_record_walk() {
        let late = ThermalUnitStateViolation::SwitchedAfterStudyStart {
            switched_at: date_time("2026-04-03T00:00:00"),
            t0: date_time("2026-04-02T00:00:00"),
        };

        let errors = state_errors_at(
            &[
                state_switched_at(1, 3, "2026-04-03T00:00:00"),
                state_switched_at(9, 1, "2026-04-03T00:00:00"),
            ],
            &plant_with_two_units(),
            Some(date_time("2026-04-02T00:00:00")),
        );

        assert_eq!(
            errors,
            vec![
                invalid_state(1, 3, ThermalUnitStateViolation::UnknownUnit),
                invalid_state(1, 3, late),
                invalid_state(9, 1, ThermalUnitStateViolation::UnknownThermal),
                invalid_state(9, 1, late),
                invalid_state(1, 1, ThermalUnitStateViolation::MissingRecord),
                invalid_state(1, 2, ThermalUnitStateViolation::MissingRecord),
            ]
        );
    }

    fn past_window(
        thermal_id: i32,
        unit_id: i32,
        start: &str,
        end: &str,
    ) -> ThermalUnitPastGeneration {
        make_thermal_unit_past_generation(thermal_id, unit_id, start, end, 40.0)
    }

    fn invalid_window(
        thermal_id: i32,
        unit_id: i32,
        start: &str,
        violation: ThermalUnitPastGenerationViolation,
    ) -> ValidationError {
        ValidationError::InvalidThermalUnitPastGeneration {
            thermal_id: EntityId(thermal_id),
            unit_id: EntityId(unit_id),
            start: date_time(start),
            violation,
        }
    }

    fn past_generation_errors_with_states(
        windows: &[ThermalUnitPastGeneration],
        states: &[ThermalUnitInitialState],
        thermals: &[Thermal],
        t0: Option<NaiveDateTime>,
    ) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_thermal_unit_past_generation(
            windows,
            states,
            thermals,
            &build_index(thermals),
            t0,
            &mut errors,
        );
        errors
    }

    fn past_generation_errors_at(
        windows: &[ThermalUnitPastGeneration],
        thermals: &[Thermal],
        t0: Option<NaiveDateTime>,
    ) -> Vec<ValidationError> {
        past_generation_errors_with_states(windows, &[], thermals, t0)
    }

    fn past_generation_errors(
        windows: &[ThermalUnitPastGeneration],
        thermals: &[Thermal],
    ) -> Vec<ValidationError> {
        past_generation_errors_at(windows, thermals, None)
    }

    #[test]
    fn past_generation_windows_must_reference_a_declared_unit() {
        let errors = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
                past_window(1, 7, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
                past_window(9, 1, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
            ],
            &plant_with_two_units(),
        );

        assert_eq!(
            errors,
            vec![
                invalid_window(
                    1,
                    7,
                    "2023-12-31T23:00:00",
                    ThermalUnitPastGenerationViolation::UnknownUnit
                ),
                invalid_window(
                    9,
                    1,
                    "2023-12-31T23:00:00",
                    ThermalUnitPastGenerationViolation::UnknownThermal
                ),
            ]
        );
    }

    #[test]
    fn past_generation_window_end_must_follow_its_start() {
        let errors = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T23:00:00", "2023-12-31T23:00:00"),
                past_window(1, 2, "2023-12-31T23:30:00", "2023-12-31T23:00:00"),
            ],
            &plant_with_two_units(),
        );

        let end = date_time("2023-12-31T23:00:00");
        assert_eq!(
            errors,
            vec![
                invalid_window(
                    1,
                    1,
                    "2023-12-31T23:00:00",
                    ThermalUnitPastGenerationViolation::EmptyOrInverted { end }
                ),
                invalid_window(
                    1,
                    2,
                    "2023-12-31T23:30:00",
                    ThermalUnitPastGenerationViolation::EmptyOrInverted { end }
                ),
            ]
        );
    }

    #[test]
    fn past_generation_windows_of_one_unit_must_not_overlap() {
        let thermals = plant_with_two_units();
        let overlap = |unit_id, start, previous_end| {
            invalid_window(
                1,
                unit_id,
                start,
                ThermalUnitPastGenerationViolation::Overlap {
                    previous_end: date_time(previous_end),
                },
            )
        };

        let overlapping = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                past_window(1, 1, "2023-12-31T22:30:00", "2023-12-31T23:30:00"),
            ],
            &thermals,
        );
        assert_eq!(
            overlapping,
            vec![overlap(1, "2023-12-31T22:30:00", "2023-12-31T23:00:00")]
        );

        let adjacent = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                past_window(1, 1, "2023-12-31T23:00:00", "2024-01-01T00:00:00"),
            ],
            &thermals,
        );
        assert!(adjacent.is_empty(), "{adjacent:?}");

        let other_units = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                past_window(1, 2, "2023-12-31T22:30:00", "2023-12-31T23:30:00"),
            ],
            &thermals,
        );
        assert!(other_units.is_empty(), "{other_units:?}");

        let chained = past_generation_errors(
            &[
                past_window(1, 1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                past_window(1, 1, "2023-12-31T22:10:00", "2023-12-31T23:10:00"),
                past_window(1, 1, "2023-12-31T22:20:00", "2023-12-31T23:20:00"),
            ],
            &thermals,
        );
        assert_eq!(
            chained,
            vec![
                overlap(1, "2023-12-31T22:10:00", "2023-12-31T23:00:00"),
                overlap(1, "2023-12-31T22:20:00", "2023-12-31T23:10:00"),
            ]
        );
    }

    fn newest_not_ending_at_t0(unit_id: i32, start: &str, end: &str) -> ValidationError {
        invalid_window(
            1,
            unit_id,
            start,
            ThermalUnitPastGenerationViolation::NewestNotEndingAtStudyStart {
                end: date_time(end),
                t0: date_time("2024-01-01T00:00:00"),
            },
        )
    }

    fn windows_with_newest_ending_before_t0() -> [ThermalUnitPastGeneration; 2] {
        [
            past_window(1, 1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
            past_window(1, 1, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
        ]
    }

    #[test]
    fn newest_past_generation_window_must_end_at_the_study_start() {
        let t0 = Some(date_time("2024-01-01T00:00:00"));

        let errors = past_generation_errors_at(
            &windows_with_newest_ending_before_t0(),
            &plant_with_two_units(),
            t0,
        );
        assert_eq!(
            errors,
            vec![newest_not_ending_at_t0(
                1,
                "2023-12-31T23:00:00",
                "2023-12-31T23:30:00"
            )]
        );

        let per_unit = past_generation_errors_at(
            &[
                past_window(1, 1, "2023-12-31T23:00:00", "2024-01-01T00:00:00"),
                past_window(1, 2, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                past_window(1, 2, "2023-12-31T23:00:00", "2024-01-01T00:00:00"),
                past_window(1, 7, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
            ],
            &plant_with_two_units(),
            t0,
        );
        assert_eq!(
            per_unit,
            vec![invalid_window(
                1,
                7,
                "2023-12-31T23:00:00",
                ThermalUnitPastGenerationViolation::UnknownUnit
            )]
        );
    }

    #[test]
    fn newest_window_rule_is_skipped_without_a_study_stage() {
        let errors = past_generation_errors_at(
            &windows_with_newest_ending_before_t0(),
            &plant_with_two_units(),
            None,
        );

        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn past_generation_value_must_lie_within_the_unit_bounds() {
        let thermals = [make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            units: units_with_maxima(30.0, &[60.0]),
            ..Default::default()
        })];
        let errors_for = |value_mw| {
            past_generation_errors(
                &[make_thermal_unit_past_generation(
                    1,
                    1,
                    "2023-12-31T23:00:00",
                    "2023-12-31T23:30:00",
                    value_mw,
                )],
                &thermals,
            )
        };
        let out_of_range = |value_mw| {
            invalid_window(
                1,
                1,
                "2023-12-31T23:00:00",
                ThermalUnitPastGenerationViolation::ValueOutOfRange {
                    value_mw,
                    max_generation_mw: 60.0,
                },
            )
        };

        assert_eq!(errors_for(61.0), vec![out_of_range(61.0)]);
        assert_eq!(errors_for(-1.0), vec![out_of_range(-1.0)]);
        assert!(errors_for(0.0).is_empty());
        assert!(errors_for(60.0).is_empty());

        let nan = errors_for(f64::NAN);
        assert!(
            matches!(
                nan.as_slice(),
                [ValidationError::InvalidThermalUnitPastGeneration {
                    violation: ThermalUnitPastGenerationViolation::ValueOutOfRange {
                        value_mw,
                        ..
                    },
                    ..
                }] if value_mw.is_nan()
            ),
            "{nan:?}"
        );
    }

    #[test]
    fn past_generation_value_rule_is_skipped_for_a_unit_with_invalid_bounds() {
        let thermals = [make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            units: vec![ThermalUnit {
                min_generation_mw: 50.0,
                max_generation_mw: 40.0,
                ..make_thermal_unit(1)
            }],
            ..Default::default()
        })];

        let errors = past_generation_errors(
            &[make_thermal_unit_past_generation(
                1,
                1,
                "2023-12-31T23:00:00",
                "2023-12-31T23:30:00",
                99.0,
            )],
            &thermals,
        );

        assert!(errors.is_empty(), "{errors:?}");
    }

    const STUDY_START: &str = "2026-04-02T00:00:00";

    fn plant_with_startup(step_hours: f64, level_count: usize) -> [Thermal; 1] {
        [make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            units: vec![ThermalUnit {
                min_generation_mw: 40.0,
                min_up_time_hours: 4.0,
                startup_trajectory: PowerTrajectory {
                    step_hours,
                    levels_mw: vec![20.0; level_count],
                },
                ..make_thermal_unit(1)
            }],
            ..Default::default()
        })]
    }

    fn switch_record(last_switch: ThermalUnitSwitch, switched_at: &str) -> ThermalUnitInitialState {
        ThermalUnitInitialState {
            last_switch,
            ..state_switched_at(1, 1, switched_at)
        }
    }

    fn newest_window() -> ThermalUnitPastGeneration {
        past_window(1, 1, "2026-04-01T23:30:00", STUDY_START)
    }

    #[test]
    fn dispatchable_unit_without_past_generation_is_refused() {
        let thermals = plant_with_startup(1.0, 2);
        let dispatchable = switch_record(ThermalUnitSwitch::On, "2026-04-01T21:00:00");
        let t0 = Some(date_time(STUDY_START));

        let errors =
            state_errors_with_windows(std::slice::from_ref(&dispatchable), &[], &thermals, t0);
        assert_eq!(
            errors,
            vec![invalid_state(
                1,
                1,
                ThermalUnitStateViolation::MissingPastGeneration
            )]
        );

        let with_window = state_errors_with_windows(
            std::slice::from_ref(&dispatchable),
            &[newest_window()],
            &thermals,
            t0,
        );
        assert!(with_window.is_empty(), "{with_window:?}");

        let other_unit_window = state_errors_with_windows(
            std::slice::from_ref(&dispatchable),
            &[past_window(1, 2, "2026-04-01T23:30:00", STUDY_START)],
            &thermals,
            t0,
        );
        assert_eq!(other_unit_window, errors);

        for not_dispatchable in [
            switch_record(ThermalUnitSwitch::On, "2026-04-01T23:00:00"),
            switch_record(ThermalUnitSwitch::Off, "2026-03-20T00:00:00"),
        ] {
            let errors = state_errors_at(&[not_dispatchable], &thermals, t0);
            assert!(errors.is_empty(), "{errors:?}");
        }
    }

    #[test]
    fn past_generation_of_a_unit_not_dispatchable_is_refused() {
        let thermals = plant_with_startup(1.0, 2);
        let t0 = Some(date_time(STUDY_START));
        let refused = vec![invalid_window(
            1,
            1,
            "2026-04-01T23:30:00",
            ThermalUnitPastGenerationViolation::UnitNotDispatchable,
        )];
        let errors_for = |record: ThermalUnitInitialState| {
            past_generation_errors_with_states(&[newest_window()], &[record], &thermals, t0)
        };

        assert_eq!(
            errors_for(switch_record(ThermalUnitSwitch::On, "2026-04-01T23:00:00")),
            refused
        );
        assert_eq!(
            errors_for(switch_record(ThermalUnitSwitch::Off, "2026-03-20T00:00:00")),
            refused
        );
        let dispatchable = errors_for(switch_record(ThermalUnitSwitch::On, "2026-04-01T21:00:00"));
        assert!(dispatchable.is_empty(), "{dispatchable:?}");

        let without_record = past_generation_errors_with_states(
            &[newest_window()],
            &[state_switched_at(1, 2, "2026-04-01T23:00:00")],
            &thermals,
            t0,
        );
        assert!(without_record.is_empty(), "{without_record:?}");
    }

    #[test]
    fn phase_rules_are_skipped_when_the_phase_is_undefined() {
        let t0 = Some(date_time(STUDY_START));
        let thermals = plant_with_startup(1.0, 2);

        let switched_after_t0 = switch_record(ThermalUnitSwitch::On, "2026-04-02T06:00:00");
        let errors =
            state_errors_with_windows(std::slice::from_ref(&switched_after_t0), &[], &thermals, t0);
        assert_eq!(
            errors,
            vec![invalid_state(
                1,
                1,
                ThermalUnitStateViolation::SwitchedAfterStudyStart {
                    switched_at: date_time("2026-04-02T06:00:00"),
                    t0: date_time(STUDY_START),
                }
            )]
        );
        let window_errors = past_generation_errors_with_states(
            &[newest_window()],
            &[switched_after_t0],
            &thermals,
            t0,
        );
        assert!(window_errors.is_empty(), "{window_errors:?}");

        let starting_up = switch_record(ThermalUnitSwitch::On, "2026-04-01T23:00:00");
        let dispatchable = switch_record(ThermalUnitSwitch::On, "2026-04-01T21:00:00");
        let without_study_stage =
            state_errors_with_windows(std::slice::from_ref(&dispatchable), &[], &thermals, None);
        assert!(without_study_stage.is_empty(), "{without_study_stage:?}");
        let window_without_study_stage =
            past_generation_errors_with_states(&[newest_window()], &[starting_up], &thermals, None);
        assert!(
            window_without_study_stage.is_empty(),
            "{window_without_study_stage:?}"
        );

        let overflowing = plant_with_startup(1e12, 2563);
        let errors =
            state_errors_with_windows(std::slice::from_ref(&dispatchable), &[], &overflowing, t0);
        assert!(errors.is_empty(), "{errors:?}");
        let window_errors = past_generation_errors_with_states(
            &[newest_window()],
            &[switch_record(ThermalUnitSwitch::Off, "2026-03-20T00:00:00")],
            &overflowing,
            t0,
        );
        assert!(window_errors.is_empty(), "{window_errors:?}");
    }

    fn hydro_with_groups(id: i32, unit_groups: Vec<HydroUnitGroup>) -> Hydro {
        let mut hydro = make_hydro(HydroSpec {
            id,
            bus_id: 1,
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        hydro.unit_groups = unit_groups;
        hydro
    }

    fn default_group(id: i32, unit_ids: &[i32]) -> HydroUnitGroup {
        make_unit_group(UnitGroupSpec {
            id,
            bus_id: 1,
            units: unit_ids
                .iter()
                .map(|&unit_id| {
                    make_hydro_unit(HydroUnitSpec {
                        id: unit_id,
                        ..Default::default()
                    })
                })
                .collect(),
            ..Default::default()
        })
    }

    fn hydro_state(hydro_id: i32, group_id: i32, unit_id: i32) -> HydroUnitInitialState {
        make_hydro_unit_state(HydroUnitStateSpec {
            hydro_id,
            group_id,
            unit_id,
            ..Default::default()
        })
    }

    fn invalid_hydro_state(
        hydro_id: i32,
        group_id: i32,
        unit_id: i32,
        violation: HydroUnitStateViolation,
    ) -> ValidationError {
        ValidationError::InvalidHydroUnitInitialState {
            hydro_id: EntityId(hydro_id),
            group_id: EntityId(group_id),
            unit_id: EntityId(unit_id),
            violation,
        }
    }

    #[test]
    fn duplicate_hydro_unit_group_ids_are_reported_in_key_order() {
        let hydros = [
            hydro_with_groups(2, vec![default_group(4, &[1]), default_group(4, &[1])]),
            hydro_with_groups(2, vec![default_group(3, &[1]), default_group(3, &[1])]),
            hydro_with_groups(
                1,
                vec![
                    default_group(5, &[1]),
                    default_group(5, &[1]),
                    default_group(5, &[1]),
                ],
            ),
        ];
        let duplicate_group = |hydro_id, group_id| ValidationError::InvalidHydroUnitGroup {
            hydro_id: EntityId(hydro_id),
            group_id: EntityId(group_id),
            violation: HydroUnitGroupViolation::DuplicateId,
        };
        let mut errors = Vec::new();

        check_duplicate_hydro_unit_group_ids(&hydros, &mut errors);

        assert_eq!(
            errors,
            vec![
                duplicate_group(1, 5),
                duplicate_group(1, 5),
                duplicate_group(2, 3),
                duplicate_group(2, 4),
            ]
        );
    }

    #[test]
    fn hydro_unit_group_ids_may_repeat_across_plants() {
        let hydros = [
            hydro_with_groups(1, vec![default_group(0, &[1]), default_group(1, &[1])]),
            hydro_with_groups(2, vec![default_group(0, &[1]), default_group(1, &[1])]),
        ];
        let mut errors = Vec::new();

        check_duplicate_hydro_unit_group_ids(&hydros, &mut errors);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn duplicate_hydro_unit_ids_are_reported_in_key_order() {
        let hydros = [
            hydro_with_groups(2, vec![default_group(0, &[4, 4])]),
            hydro_with_groups(2, vec![default_group(0, &[3, 3])]),
            hydro_with_groups(
                1,
                vec![default_group(0, &[6]), default_group(1, &[5, 5, 5])],
            ),
        ];
        let duplicate_unit = |hydro_id, group_id, unit_id| ValidationError::InvalidHydroUnit {
            hydro_id: EntityId(hydro_id),
            group_id: EntityId(group_id),
            unit_id: EntityId(unit_id),
            violation: HydroUnitViolation::DuplicateId,
        };
        let mut errors = Vec::new();

        check_duplicate_hydro_unit_ids(&hydros, &mut errors);

        assert_eq!(
            errors,
            vec![
                duplicate_unit(1, 1, 5),
                duplicate_unit(1, 1, 5),
                duplicate_unit(2, 0, 3),
                duplicate_unit(2, 0, 4),
            ]
        );
    }

    #[test]
    fn hydro_unit_ids_may_repeat_across_groups() {
        let hydros = [
            hydro_with_groups(
                1,
                vec![default_group(0, &[1, 2]), default_group(1, &[1, 2])],
            ),
            hydro_with_groups(2, vec![default_group(0, &[1, 2])]),
        ];
        let mut errors = Vec::new();

        check_duplicate_hydro_unit_ids(&hydros, &mut errors);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn duplicate_hydro_unit_states_are_reported_once_per_adjacent_pair() {
        let states = [
            hydro_state(1, 0, 1),
            hydro_state(1, 0, 1),
            hydro_state(1, 0, 1),
            hydro_state(1, 0, 2),
            hydro_state(1, 1, 2),
            hydro_state(2, 1, 2),
            hydro_state(2, 1, 2),
        ];
        let mut errors = Vec::new();

        check_duplicate_hydro_unit_states(&states, &mut errors);

        assert_eq!(
            errors,
            vec![
                invalid_hydro_state(1, 0, 1, HydroUnitStateViolation::DuplicateRecord),
                invalid_hydro_state(1, 0, 1, HydroUnitStateViolation::DuplicateRecord),
                invalid_hydro_state(2, 1, 2, HydroUnitStateViolation::DuplicateRecord),
            ]
        );
    }

    fn group_without_capacity_floor(id: i32, units: Vec<HydroUnit>) -> HydroUnitGroup {
        make_unit_group(UnitGroupSpec {
            id,
            bus_id: 1,
            max_generation_mw: 0.0,
            max_turbined_m3s: 0.0,
            units,
            ..Default::default()
        })
    }

    fn hydro_unit_errors(units: Vec<HydroUnit>) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_hydro_units(
            &[hydro_with_groups(
                1,
                vec![group_without_capacity_floor(0, units)],
            )],
            &mut errors,
        );
        errors
    }

    fn single_unit_violation(errors: &[ValidationError]) -> HydroUnitViolation {
        match errors {
            [
                ValidationError::InvalidHydroUnit {
                    hydro_id: EntityId(1),
                    group_id: EntityId(0),
                    unit_id: EntityId(1),
                    violation,
                },
            ] => *violation,
            other => panic!("expected one InvalidHydroUnit on (1, 0, 1), got {other:?}"),
        }
    }

    const REJECTED_BOUNDS: [(f64, f64); 9] = [
        (f64::NAN, 10.0),
        (f64::INFINITY, 10.0),
        (f64::NEG_INFINITY, 10.0),
        (-1.0, 10.0),
        (0.0, f64::NAN),
        (0.0, f64::INFINITY),
        (0.0, f64::NEG_INFINITY),
        (0.0, -1.0),
        (50.0, 40.0),
    ];

    #[test]
    fn hydro_unit_generation_bounds_reject_negative_inverted_and_non_finite() {
        for (min, max) in REJECTED_BOUNDS {
            let violation =
                single_unit_violation(&hydro_unit_errors(vec![make_hydro_unit(HydroUnitSpec {
                    id: 1,
                    min_generation_mw: min,
                    max_generation_mw: max,
                    ..Default::default()
                })]));

            assert!(
                matches!(
                    violation,
                    HydroUnitViolation::InvalidGenerationBounds {
                        min_generation_mw,
                        max_generation_mw,
                    } if f64_bits_eq(min_generation_mw, min) && f64_bits_eq(max_generation_mw, max)
                ),
                "bounds ({min}, {max}): {violation:?}"
            );
        }
    }

    #[test]
    fn hydro_unit_turbined_bounds_reject_negative_inverted_and_non_finite() {
        for (min, max) in REJECTED_BOUNDS {
            let violation =
                single_unit_violation(&hydro_unit_errors(vec![make_hydro_unit(HydroUnitSpec {
                    id: 1,
                    min_turbined_m3s: min,
                    max_turbined_m3s: max,
                    ..Default::default()
                })]));

            assert!(
                matches!(
                    violation,
                    HydroUnitViolation::InvalidTurbinedBounds {
                        min_turbined_m3s,
                        max_turbined_m3s,
                    } if f64_bits_eq(min_turbined_m3s, min) && f64_bits_eq(max_turbined_m3s, max)
                ),
                "bounds ({min}, {max}): {violation:?}"
            );
        }
    }

    #[test]
    fn hydro_unit_durations_reject_negative_and_non_finite() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let up =
                single_unit_violation(&hydro_unit_errors(vec![make_hydro_unit(HydroUnitSpec {
                    id: 1,
                    min_up_time_hours: value,
                    ..Default::default()
                })]));
            let down =
                single_unit_violation(&hydro_unit_errors(vec![make_hydro_unit(HydroUnitSpec {
                    id: 1,
                    min_down_time_hours: value,
                    ..Default::default()
                })]));

            assert!(
                matches!(
                    up,
                    HydroUnitViolation::InvalidMinUpTime { min_up_time_hours }
                        if f64_bits_eq(min_up_time_hours, value)
                ),
                "min up time {value}: {up:?}"
            );
            assert!(
                matches!(
                    down,
                    HydroUnitViolation::InvalidMinDownTime { min_down_time_hours }
                        if f64_bits_eq(min_down_time_hours, value)
                ),
                "min down time {value}: {down:?}"
            );
        }
    }

    #[test]
    fn hydro_unit_scalar_rules_accept_equal_and_zero_bounds_and_zero_durations() {
        let errors = hydro_unit_errors(vec![
            make_hydro_unit(HydroUnitSpec {
                id: 1,
                min_generation_mw: 5.0,
                max_generation_mw: 5.0,
                min_turbined_m3s: 3.0,
                max_turbined_m3s: 3.0,
                ..Default::default()
            }),
            make_hydro_unit(HydroUnitSpec {
                id: 2,
                min_generation_mw: 0.0,
                max_generation_mw: 0.0,
                min_turbined_m3s: 0.0,
                max_turbined_m3s: 0.0,
                ..Default::default()
            }),
            make_hydro_unit(HydroUnitSpec {
                id: 3,
                min_generation_mw: -0.0,
                max_generation_mw: 0.0,
                min_turbined_m3s: -0.0,
                max_turbined_m3s: 0.0,
                min_up_time_hours: -0.0,
                min_down_time_hours: 0.0,
                ..Default::default()
            }),
        ]);

        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    }

    #[test]
    fn hydro_unit_violations_are_reported_in_rule_order() {
        let errors = hydro_unit_errors(vec![
            make_hydro_unit(HydroUnitSpec {
                id: 1,
                min_generation_mw: 50.0,
                max_generation_mw: 40.0,
                min_turbined_m3s: -1.0,
                max_turbined_m3s: 10.0,
                min_up_time_hours: -2.0,
                min_down_time_hours: f64::INFINITY,
                ..Default::default()
            }),
            make_hydro_unit(HydroUnitSpec {
                id: 2,
                ..Default::default()
            }),
        ]);
        let invalid = |violation| ValidationError::InvalidHydroUnit {
            hydro_id: EntityId(1),
            group_id: EntityId(0),
            unit_id: EntityId(1),
            violation,
        };

        assert_eq!(
            errors,
            vec![
                invalid(HydroUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                }),
                invalid(HydroUnitViolation::InvalidTurbinedBounds {
                    min_turbined_m3s: -1.0,
                    max_turbined_m3s: 10.0,
                }),
                invalid(HydroUnitViolation::InvalidMinUpTime {
                    min_up_time_hours: -2.0,
                }),
                invalid(HydroUnitViolation::InvalidMinDownTime {
                    min_down_time_hours: f64::INFINITY,
                }),
            ]
        );
    }

    fn sized_units(maxima: &[(f64, f64)]) -> Vec<HydroUnit> {
        maxima
            .iter()
            .zip(1..)
            .map(|(&(max_generation_mw, max_turbined_m3s), id)| {
                make_hydro_unit(HydroUnitSpec {
                    id,
                    max_generation_mw,
                    max_turbined_m3s,
                    ..Default::default()
                })
            })
            .collect()
    }

    fn group_capacity_errors(
        max_generation_mw: f64,
        max_turbined_m3s: f64,
        units: Vec<HydroUnit>,
    ) -> Vec<ValidationError> {
        let group = make_unit_group(UnitGroupSpec {
            id: 0,
            bus_id: 1,
            max_generation_mw,
            max_turbined_m3s,
            units,
            ..Default::default()
        });
        let mut errors = Vec::new();
        validate_hydro_units(&[hydro_with_groups(1, vec![group])], &mut errors);
        errors
    }

    fn short_group(violation: HydroUnitGroupViolation) -> ValidationError {
        ValidationError::InvalidHydroUnitGroup {
            hydro_id: EntityId(1),
            group_id: EntityId(0),
            violation,
        }
    }

    #[test]
    fn hydro_unit_capacity_accepts_a_sum_within_tolerance_of_the_group_maximum() {
        let accepts = |group_max_mw: f64, group_max_m3s: f64, maxima: &[(f64, f64)]| {
            let errors = group_capacity_errors(group_max_mw, group_max_m3s, sized_units(maxima));
            assert!(
                errors.is_empty(),
                "group max ({group_max_mw}, {group_max_m3s}): {errors:?}"
            );
        };

        accepts(300.3, 300.3, &[(100.1, 100.1), (200.2, 200.2)]);
        accepts(300.0, 150.0, &[(150.0, 75.0), (150.0, 75.0)]);
        accepts(-5.0, -5.0, &[(1.0, 1.0)]);
    }

    #[test]
    fn hydro_unit_capacity_rejects_a_generation_shortfall() {
        let errors = group_capacity_errors(100.0, 10.0, sized_units(&[(40.0, 5.0), (59.0, 5.0)]));

        assert_eq!(
            errors,
            vec![short_group(
                HydroUnitGroupViolation::InsufficientGenerationCapacity {
                    units_max_mw: 99.0,
                    group_max_mw: 100.0,
                }
            )]
        );
    }

    #[test]
    fn hydro_unit_capacity_rejects_a_turbined_shortfall() {
        let errors = group_capacity_errors(10.0, 100.0, sized_units(&[(5.0, 40.0), (5.0, 59.0)]));

        assert_eq!(
            errors,
            vec![short_group(
                HydroUnitGroupViolation::InsufficientTurbinedCapacity {
                    units_max_m3s: 99.0,
                    group_max_m3s: 100.0,
                }
            )]
        );
    }

    #[test]
    fn hydro_unit_capacity_reports_both_quantities_independently() {
        let errors =
            group_capacity_errors(100.0, 100.0, sized_units(&[(40.0, 40.0), (59.0, 59.0)]));

        assert_eq!(
            errors,
            vec![
                short_group(HydroUnitGroupViolation::InsufficientGenerationCapacity {
                    units_max_mw: 99.0,
                    group_max_mw: 100.0,
                }),
                short_group(HydroUnitGroupViolation::InsufficientTurbinedCapacity {
                    units_max_m3s: 99.0,
                    group_max_m3s: 100.0,
                }),
            ]
        );
    }

    #[test]
    fn hydro_unit_capacity_rejects_a_non_finite_group_maximum() {
        for group_max in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let generation = group_capacity_errors(group_max, 1.0, sized_units(&[(1.0, 1.0)]));
            let turbined = group_capacity_errors(1.0, group_max, sized_units(&[(1.0, 1.0)]));

            assert!(
                matches!(
                    generation.as_slice(),
                    [ValidationError::InvalidHydroUnitGroup {
                        hydro_id: EntityId(1),
                        group_id: EntityId(0),
                        violation: HydroUnitGroupViolation::InsufficientGenerationCapacity {
                            units_max_mw,
                            group_max_mw,
                        },
                    }] if f64_bits_eq(*units_max_mw, 1.0) && f64_bits_eq(*group_max_mw, group_max)
                ),
                "generation group max {group_max}: {generation:?}"
            );
            assert!(
                matches!(
                    turbined.as_slice(),
                    [ValidationError::InvalidHydroUnitGroup {
                        hydro_id: EntityId(1),
                        group_id: EntityId(0),
                        violation: HydroUnitGroupViolation::InsufficientTurbinedCapacity {
                            units_max_m3s,
                            group_max_m3s,
                        },
                    }] if f64_bits_eq(*units_max_m3s, 1.0) && f64_bits_eq(*group_max_m3s, group_max)
                ),
                "turbined group max {group_max}: {turbined:?}"
            );
        }
    }

    #[test]
    fn hydro_unit_capacity_skips_both_quantities_when_any_unit_bound_is_invalid() {
        let invalid_unit_2 = |violation| ValidationError::InvalidHydroUnit {
            hydro_id: EntityId(1),
            group_id: EntityId(0),
            unit_id: EntityId(2),
            violation,
        };
        let units_with = |unit_2: HydroUnitSpec| {
            let mut units = sized_units(&[(1.0, 1.0)]);
            units.push(make_hydro_unit(unit_2));
            units
        };

        let generation = group_capacity_errors(
            100.0,
            100.0,
            units_with(HydroUnitSpec {
                id: 2,
                min_generation_mw: 50.0,
                max_generation_mw: 40.0,
                ..Default::default()
            }),
        );
        let turbined = group_capacity_errors(
            100.0,
            100.0,
            units_with(HydroUnitSpec {
                id: 2,
                min_turbined_m3s: 50.0,
                max_turbined_m3s: 40.0,
                ..Default::default()
            }),
        );

        assert_eq!(
            generation,
            vec![invalid_unit_2(
                HydroUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                }
            )]
        );
        assert_eq!(
            turbined,
            vec![invalid_unit_2(HydroUnitViolation::InvalidTurbinedBounds {
                min_turbined_m3s: 50.0,
                max_turbined_m3s: 40.0,
            })]
        );
    }

    #[test]
    fn hydro_unit_capacity_skips_groups_without_units() {
        assert!(group_capacity_errors(100.0, 100.0, Vec::new()).is_empty());
    }

    fn boxed_unit(id: i32, generation: (f64, f64), turbined: (f64, f64)) -> HydroUnit {
        make_hydro_unit(HydroUnitSpec {
            id,
            min_generation_mw: generation.0,
            max_generation_mw: generation.1,
            min_turbined_m3s: turbined.0,
            max_turbined_m3s: turbined.1,
            ..Default::default()
        })
    }

    fn hydro_status_state(
        (hydro_id, group_id, unit_id): (i32, i32, i32),
        status: HydroUnitStatus,
        previous_generation_mw: f64,
        previous_turbined_m3s: f64,
    ) -> HydroUnitInitialState {
        make_hydro_unit_state(HydroUnitStateSpec {
            hydro_id,
            group_id,
            unit_id,
            status,
            previous_generation_mw,
            previous_turbined_m3s,
            ..Default::default()
        })
    }

    fn hydro_state_errors(
        states: &[HydroUnitInitialState],
        hydros: &[Hydro],
    ) -> Vec<ValidationError> {
        let mut errors = Vec::new();
        validate_hydro_unit_states(states, hydros, &build_index(hydros), &mut errors);
        errors
    }

    #[test]
    fn hydro_unit_state_references_resolve_hydro_then_group_then_unit() {
        let hydros = [
            hydro_with_groups(1, vec![default_group(0, &[1, 2]), default_group(3, &[1])]),
            hydro_with_groups(2, vec![default_group(0, &[5])]),
        ];

        let errors = hydro_state_errors(
            &[
                hydro_state(1, 0, 1),
                hydro_state(1, 0, 4),
                hydro_state(1, 1, 1),
                hydro_state(1, 3, 1),
                hydro_state(2, 0, 1),
                hydro_state(2, 3, 1),
                hydro_state(9, 0, 1),
            ],
            &hydros,
        );

        assert_eq!(
            errors,
            vec![
                invalid_hydro_state(1, 0, 4, HydroUnitStateViolation::UnknownUnit),
                invalid_hydro_state(1, 1, 1, HydroUnitStateViolation::UnknownGroup),
                invalid_hydro_state(2, 0, 1, HydroUnitStateViolation::UnknownUnit),
                invalid_hydro_state(2, 3, 1, HydroUnitStateViolation::UnknownGroup),
                invalid_hydro_state(9, 0, 1, HydroUnitStateViolation::UnknownHydro),
            ]
        );
    }

    #[test]
    fn hydro_unit_state_scalars_reject_negative_and_non_finite() {
        let hydros = [hydro_with_groups(
            1,
            vec![group_without_capacity_floor(
                0,
                vec![boxed_unit(1, (0.0, 10.0), (0.0, 10.0))],
            )],
        )];
        let single_violation = |record| match hydro_state_errors(&[record], &hydros).as_slice() {
            [
                ValidationError::InvalidHydroUnitInitialState {
                    hydro_id: EntityId(1),
                    group_id: EntityId(0),
                    unit_id: EntityId(1),
                    violation,
                },
            ] => *violation,
            other => {
                panic!("expected one InvalidHydroUnitInitialState on (1, 0, 1), got {other:?}")
            }
        };

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let time = single_violation(HydroUnitInitialState {
                time_in_state_hours: value,
                ..hydro_state(1, 0, 1)
            });
            let generation = single_violation(hydro_status_state(
                (1, 0, 1),
                HydroUnitStatus::Off,
                value,
                0.0,
            ));
            let turbined = single_violation(hydro_status_state(
                (1, 0, 1),
                HydroUnitStatus::Off,
                0.0,
                value,
            ));

            assert!(
                matches!(
                    time,
                    HydroUnitStateViolation::InvalidTimeInState { time_in_state_hours }
                        if f64_bits_eq(time_in_state_hours, value)
                ),
                "time {value}: {time:?}"
            );
            assert!(
                matches!(
                    generation,
                    HydroUnitStateViolation::InvalidPreviousGeneration { previous_generation_mw }
                        if f64_bits_eq(previous_generation_mw, value)
                ),
                "generation {value}: {generation:?}"
            );
            assert!(
                matches!(
                    turbined,
                    HydroUnitStateViolation::InvalidPreviousTurbined { previous_turbined_m3s }
                        if f64_bits_eq(previous_turbined_m3s, value)
                ),
                "turbined {value}: {turbined:?}"
            );
        }
    }

    #[test]
    fn hydro_unit_state_off_requires_zero_previous_values() {
        let units = (1..=5)
            .map(|id| boxed_unit(id, (0.0, 10.0), (0.0, 10.0)))
            .collect();
        let hydros = [hydro_with_groups(
            1,
            vec![group_without_capacity_floor(0, units)],
        )];
        let off = |unit_id, generation, turbined| {
            hydro_status_state((1, 0, unit_id), HydroUnitStatus::Off, generation, turbined)
        };

        let errors = hydro_state_errors(
            &[
                off(1, 0.0, 0.0),
                off(2, -0.0, -0.0),
                off(3, 3.0, 0.0),
                off(4, 0.0, 2.5),
                off(5, 3.0, 2.5),
            ],
            &hydros,
        );

        assert_eq!(
            errors,
            vec![
                invalid_hydro_state(
                    1,
                    0,
                    3,
                    HydroUnitStateViolation::OffWithGeneration {
                        previous_generation_mw: 3.0
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    4,
                    HydroUnitStateViolation::OffWithTurbinedFlow {
                        previous_turbined_m3s: 2.5
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    5,
                    HydroUnitStateViolation::OffWithGeneration {
                        previous_generation_mw: 3.0
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    5,
                    HydroUnitStateViolation::OffWithTurbinedFlow {
                        previous_turbined_m3s: 2.5
                    }
                ),
            ]
        );
    }

    #[test]
    fn hydro_unit_state_on_requires_previous_values_inside_unit_bounds() {
        let units = (1..=5)
            .map(|id| boxed_unit(id, (20.0, 60.0), (10.0, 30.0)))
            .collect();
        let hydros = [hydro_with_groups(
            1,
            vec![group_without_capacity_floor(0, units)],
        )];
        let on = |unit_id, generation, turbined| {
            hydro_status_state((1, 0, unit_id), HydroUnitStatus::On, generation, turbined)
        };

        let errors = hydro_state_errors(
            &[
                on(1, 20.0, 10.0),
                on(2, 60.0, 30.0),
                on(3, 19.0, 20.0),
                on(4, 40.0, 31.0),
                on(5, 61.0, 9.0),
            ],
            &hydros,
        );

        assert_eq!(
            errors,
            vec![
                invalid_hydro_state(
                    1,
                    0,
                    3,
                    HydroUnitStateViolation::OnGenerationOutsideBounds {
                        previous_generation_mw: 19.0,
                        min_generation_mw: 20.0,
                        max_generation_mw: 60.0,
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    4,
                    HydroUnitStateViolation::OnTurbinedOutsideBounds {
                        previous_turbined_m3s: 31.0,
                        min_turbined_m3s: 10.0,
                        max_turbined_m3s: 30.0,
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    5,
                    HydroUnitStateViolation::OnGenerationOutsideBounds {
                        previous_generation_mw: 61.0,
                        min_generation_mw: 20.0,
                        max_generation_mw: 60.0,
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    5,
                    HydroUnitStateViolation::OnTurbinedOutsideBounds {
                        previous_turbined_m3s: 9.0,
                        min_turbined_m3s: 10.0,
                        max_turbined_m3s: 30.0,
                    }
                ),
            ]
        );
    }

    #[test]
    fn hydro_unit_state_gates_each_quantity_independently() {
        let hydros = [hydro_with_groups(
            1,
            vec![group_without_capacity_floor(
                0,
                vec![
                    boxed_unit(1, (50.0, 40.0), (0.0, 10.0)),
                    boxed_unit(2, (0.0, 10.0), (50.0, 40.0)),
                    boxed_unit(3, (0.0, 10.0), (0.0, 10.0)),
                    boxed_unit(4, (0.0, 10.0), (0.0, 10.0)),
                ],
            )],
        )];

        let errors = hydro_state_errors(
            &[
                hydro_status_state((1, 0, 1), HydroUnitStatus::On, 45.0, 20.0),
                hydro_status_state((1, 0, 2), HydroUnitStatus::On, 20.0, 45.0),
                hydro_status_state((1, 0, 3), HydroUnitStatus::Off, -1.0, 5.0),
                hydro_status_state((1, 0, 4), HydroUnitStatus::Off, 5.0, f64::INFINITY),
                hydro_status_state((1, 0, 9), HydroUnitStatus::Off, 7.0, 7.0),
            ],
            &hydros,
        );

        assert_eq!(
            errors,
            vec![
                invalid_hydro_state(
                    1,
                    0,
                    1,
                    HydroUnitStateViolation::OnTurbinedOutsideBounds {
                        previous_turbined_m3s: 20.0,
                        min_turbined_m3s: 0.0,
                        max_turbined_m3s: 10.0,
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    2,
                    HydroUnitStateViolation::OnGenerationOutsideBounds {
                        previous_generation_mw: 20.0,
                        min_generation_mw: 0.0,
                        max_generation_mw: 10.0,
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    3,
                    HydroUnitStateViolation::InvalidPreviousGeneration {
                        previous_generation_mw: -1.0
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    3,
                    HydroUnitStateViolation::OffWithTurbinedFlow {
                        previous_turbined_m3s: 5.0
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    4,
                    HydroUnitStateViolation::InvalidPreviousTurbined {
                        previous_turbined_m3s: f64::INFINITY
                    }
                ),
                invalid_hydro_state(
                    1,
                    0,
                    4,
                    HydroUnitStateViolation::OffWithGeneration {
                        previous_generation_mw: 5.0
                    }
                ),
                invalid_hydro_state(1, 0, 9, HydroUnitStateViolation::UnknownUnit),
            ]
        );
    }
}
