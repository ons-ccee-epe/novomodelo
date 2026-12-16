//! `SystemBuilder` — canonical-order assembly and validation of a [`System`].

use std::collections::HashSet;

use chrono::{NaiveDate, NaiveTime};

use super::System;
use super::validate::{
    CrossRefEntities, HasId, build_index, build_stage_index, check_duplicate_hydro_unit_group_ids,
    check_duplicate_hydro_unit_ids, check_duplicate_hydro_unit_states, check_duplicate_ids,
    check_duplicate_thermal_unit_ids, check_duplicate_thermal_unit_states,
    validate_cross_references, validate_filling_configs, validate_hydro_unit_states,
    validate_hydro_units, validate_thermal_unit_past_generation, validate_thermal_unit_states,
    validate_thermal_units,
};
use crate::{
    Bus, CascadeTopology, CorrelationModel, EnergyContract, EntityId, ExternalLoadRow,
    ExternalNcsRow, ExternalScenarioRow, GenericConstraint, HorizonGraph, Hydro, InflowHistoryRow,
    InflowModel, InitialConditions, Line, LoadModel, NcsModel, NonControllableSource,
    PostStudyStages, PumpingStation, ResolvedBounds, ResolvedGenericConstraintBounds,
    ResolvedLoadFactors, ResolvedNcsBounds, ResolvedNcsFactors, ResolvedPenalties, Stage, Thermal,
    ValidationError,
};

/// Builder for constructing a validated, immutable [`System`].
///
/// All entity collections default to empty; supply only the ones you need.
///
/// # Examples
///
/// ```
/// use chrono::NaiveDate;
/// use novomodelo_core::{Bus, DeficitSegment, EntityId, SystemBuilder};
///
/// let early = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
/// let late = NaiveDate::from_ymd_opt(2024, 2, 1).unwrap();
/// let system = SystemBuilder::new()
///     .buses(vec![
///         Bus { id: EntityId(1), name: "B".to_string(), operational_start_date: late, deficit_segments: vec![], excess_cost: 0.0 },
///         Bus { id: EntityId(2), name: "Z".to_string(), operational_start_date: early, deficit_segments: vec![], excess_cost: 0.0 },
///         Bus { id: EntityId(3), name: "A".to_string(), operational_start_date: early, deficit_segments: vec![], excess_cost: 0.0 },
///     ])
///     .build()
///     .expect("valid system");
///
/// // Canonical ordering: by operational_start_date, then by id; never by name.
/// // The two early-date buses order by id (2 then 3), not by name (which would be A then Z).
/// assert_eq!(system.buses()[0].id, EntityId(2));
/// assert_eq!(system.buses()[1].id, EntityId(3));
/// assert_eq!(system.buses()[2].id, EntityId(1));
/// ```
pub struct SystemBuilder {
    buses: Vec<Bus>,
    lines: Vec<Line>,
    hydros: Vec<Hydro>,
    thermals: Vec<Thermal>,
    pumping_stations: Vec<PumpingStation>,
    contracts: Vec<EnergyContract>,
    non_controllable_sources: Vec<NonControllableSource>,
    stages: Vec<Stage>,
    policy_graph: HorizonGraph,
    penalties: ResolvedPenalties,
    bounds: ResolvedBounds,
    resolved_generic_bounds: ResolvedGenericConstraintBounds,
    resolved_load_factors: ResolvedLoadFactors,
    resolved_ncs_bounds: ResolvedNcsBounds,
    resolved_ncs_factors: ResolvedNcsFactors,
    inflow_models: Vec<InflowModel>,
    load_models: Vec<LoadModel>,
    ncs_models: Vec<NcsModel>,
    correlation: CorrelationModel,
    initial_conditions: InitialConditions,
    generic_constraints: Vec<GenericConstraint>,
    inflow_history: Vec<InflowHistoryRow>,
    external_scenarios: Vec<ExternalScenarioRow>,
    external_load_scenarios: Vec<ExternalLoadRow>,
    external_ncs_scenarios: Vec<ExternalNcsRow>,
    post_study_stages: Option<PostStudyStages>,
}

impl Default for SystemBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemBuilder {
    /// Create a new builder with every collection empty and every field at its default.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buses: Vec::new(),
            lines: Vec::new(),
            hydros: Vec::new(),
            thermals: Vec::new(),
            pumping_stations: Vec::new(),
            contracts: Vec::new(),
            non_controllable_sources: Vec::new(),
            stages: Vec::new(),
            policy_graph: HorizonGraph::default(),
            penalties: ResolvedPenalties::empty(),
            bounds: ResolvedBounds::empty(),
            resolved_generic_bounds: ResolvedGenericConstraintBounds::empty(),
            resolved_load_factors: ResolvedLoadFactors::empty(),
            resolved_ncs_bounds: ResolvedNcsBounds::empty(),
            resolved_ncs_factors: ResolvedNcsFactors::empty(),
            inflow_models: Vec::new(),
            load_models: Vec::new(),
            ncs_models: Vec::new(),
            correlation: CorrelationModel::default(),
            initial_conditions: InitialConditions::default(),
            generic_constraints: Vec::new(),
            inflow_history: Vec::new(),
            external_scenarios: Vec::new(),
            external_load_scenarios: Vec::new(),
            external_ncs_scenarios: Vec::new(),
            post_study_stages: None,
        }
    }

    /// Set the bus collection.
    #[must_use]
    pub fn buses(mut self, buses: Vec<Bus>) -> Self {
        self.buses = buses;
        self
    }

    /// Set the line collection.
    #[must_use]
    pub fn lines(mut self, lines: Vec<Line>) -> Self {
        self.lines = lines;
        self
    }

    /// Set the hydro plant collection.
    #[must_use]
    pub fn hydros(mut self, hydros: Vec<Hydro>) -> Self {
        self.hydros = hydros;
        self
    }

    /// Set the thermal plant collection.
    #[must_use]
    pub fn thermals(mut self, thermals: Vec<Thermal>) -> Self {
        self.thermals = thermals;
        self
    }

    /// Set the pumping station collection.
    #[must_use]
    pub fn pumping_stations(mut self, stations: Vec<PumpingStation>) -> Self {
        self.pumping_stations = stations;
        self
    }

    /// Set the energy contract collection.
    #[must_use]
    pub fn contracts(mut self, contracts: Vec<EnergyContract>) -> Self {
        self.contracts = contracts;
        self
    }

    /// Set the non-controllable source collection.
    #[must_use]
    pub fn non_controllable_sources(mut self, sources: Vec<NonControllableSource>) -> Self {
        self.non_controllable_sources = sources;
        self
    }

    /// Set the stage collection (study and pre-study stages).
    ///
    /// Stages are sorted by `id` in [`build`](Self::build) to canonical order.
    #[must_use]
    pub fn stages(mut self, stages: Vec<Stage>) -> Self {
        self.stages = stages;
        self
    }

    /// Set the policy graph.
    #[must_use]
    pub fn policy_graph(mut self, policy_graph: HorizonGraph) -> Self {
        self.policy_graph = policy_graph;
        self
    }

    /// Set the pre-resolved penalty table.
    #[must_use]
    pub fn penalties(mut self, penalties: ResolvedPenalties) -> Self {
        self.penalties = penalties;
        self
    }

    /// Set the pre-resolved bounds table.
    #[must_use]
    pub fn bounds(mut self, bounds: ResolvedBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Set the pre-resolved generic constraint RHS bound table.
    #[must_use]
    pub fn resolved_generic_bounds(
        mut self,
        resolved_generic_bounds: ResolvedGenericConstraintBounds,
    ) -> Self {
        self.resolved_generic_bounds = resolved_generic_bounds;
        self
    }

    /// Set the pre-resolved per-block load scaling factors.
    #[must_use]
    pub fn resolved_load_factors(mut self, resolved_load_factors: ResolvedLoadFactors) -> Self {
        self.resolved_load_factors = resolved_load_factors;
        self
    }

    /// Set the pre-resolved per-stage NCS available generation bounds.
    #[must_use]
    pub fn resolved_ncs_bounds(mut self, resolved_ncs_bounds: ResolvedNcsBounds) -> Self {
        self.resolved_ncs_bounds = resolved_ncs_bounds;
        self
    }

    /// Set the pre-resolved per-block NCS generation scaling factors.
    #[must_use]
    pub fn resolved_ncs_factors(mut self, resolved_ncs_factors: ResolvedNcsFactors) -> Self {
        self.resolved_ncs_factors = resolved_ncs_factors;
        self
    }

    /// Set the PAR(p) inflow model collection.
    #[must_use]
    pub fn inflow_models(mut self, inflow_models: Vec<InflowModel>) -> Self {
        self.inflow_models = inflow_models;
        self
    }

    /// Set the load model collection.
    #[must_use]
    pub fn load_models(mut self, load_models: Vec<LoadModel>) -> Self {
        self.load_models = load_models;
        self
    }

    /// Set the NCS availability noise model collection.
    #[must_use]
    pub fn ncs_models(mut self, ncs_models: Vec<NcsModel>) -> Self {
        self.ncs_models = ncs_models;
        self
    }

    /// Set the correlation model.
    #[must_use]
    pub fn correlation(mut self, correlation: CorrelationModel) -> Self {
        self.correlation = correlation;
        self
    }

    /// Set the initial conditions.
    #[must_use]
    pub fn initial_conditions(mut self, initial_conditions: InitialConditions) -> Self {
        self.initial_conditions = initial_conditions;
        self
    }

    /// Set the generic constraint collection.
    ///
    /// Constraints are sorted by `id` in [`build`](Self::build) to canonical order.
    #[must_use]
    pub fn generic_constraints(mut self, generic_constraints: Vec<GenericConstraint>) -> Self {
        self.generic_constraints = generic_constraints;
        self
    }

    /// Set the raw historical inflow observations; rows must be sorted by
    /// `(hydro_id, start_date)` ascending.
    #[must_use]
    pub fn inflow_history(mut self, rows: Vec<InflowHistoryRow>) -> Self {
        self.inflow_history = rows;
        self
    }

    /// Set the raw external inflow scenario rows; rows must be sorted by
    /// `(stage_id, scenario_id, hydro_id)` ascending.
    #[must_use]
    pub fn external_scenarios(mut self, rows: Vec<ExternalScenarioRow>) -> Self {
        self.external_scenarios = rows;
        self
    }

    /// Set the raw external load scenario rows; rows must be sorted by
    /// `(stage_id, scenario_id, bus_id)` ascending.
    #[must_use]
    pub fn external_load_scenarios(mut self, rows: Vec<ExternalLoadRow>) -> Self {
        self.external_load_scenarios = rows;
        self
    }

    /// Set the raw external NCS scenario rows; rows must be sorted by
    /// `(stage_id, scenario_id, ncs_id)` ascending.
    #[must_use]
    pub fn external_ncs_scenarios(mut self, rows: Vec<ExternalNcsRow>) -> Self {
        self.external_ncs_scenarios = rows;
        self
    }

    /// Set the post-study boundary calendar and cost/bounds; `None` when the
    /// case declares no post-study input.
    #[must_use]
    pub fn post_study_stages(mut self, post_study_stages: Option<PostStudyStages>) -> Self {
        self.post_study_stages = post_study_stages;
        self
    }

    /// Sort every collection into canonical order, validate, and assemble the
    /// immutable [`System`]. Operational entities sort by
    /// `(operational_start_date, id)`; stages and generic constraints sort by
    /// `id`; the resulting slice position is each entity's canonical index.
    /// All validation errors are collected before returning — no
    /// short-circuiting on the first error.
    ///
    /// # Errors
    ///
    /// Returns `Err(Vec<ValidationError>)` if:
    /// - Any hydro declares no unit groups.
    /// - Duplicate IDs are detected in any entity collection or in the stage collection.
    /// - Any cross-reference field refers to an entity ID that does not exist.
    /// - The hydro cascade graph contains a cycle.
    /// - Any hydro filling configuration is invalid (non-positive inflow or missing
    ///   `entry_stage_id`).
    /// - Any of `inflow_models`, `load_models`, `ncs_models` is not in its documented
    ///   canonical order.
    /// - A thermal unit breaks a [`ThermalUnitViolation`](crate::ThermalUnitViolation) rule.
    /// - A thermal plant's units sum to less than its maximum generation ([`ValidationError::InsufficientThermalUnitCapacity`]).
    /// - A thermal unit initial state breaks a [`ThermalUnitStateViolation`](crate::ThermalUnitStateViolation) rule.
    /// - A thermal unit past-generation window breaks a [`ThermalUnitPastGenerationViolation`](crate::ThermalUnitPastGenerationViolation) rule.
    /// - A hydro unit group breaks a [`HydroUnitGroupViolation`](crate::HydroUnitGroupViolation) rule.
    /// - A hydro unit breaks a [`HydroUnitViolation`](crate::HydroUnitViolation) rule.
    /// - A hydro unit initial state breaks a [`HydroUnitStateViolation`](crate::HydroUnitStateViolation) rule.
    // Rationale: sort, duplicate/cross-ref/cycle checks, and `System` assembly share
    // one `errors` accumulator and the intermediate index maps; splitting them would
    // thread those through every call and lose the fail-fast-on-duplicates short-circuit.
    #[allow(clippy::too_many_lines)]
    pub fn build(mut self) -> Result<System, Vec<ValidationError>> {
        sort_canonical(&mut self.buses, |b| b.operational_start_date, |b| b.id.0);
        sort_canonical(&mut self.lines, |l| l.operational_start_date, |l| l.id.0);
        sort_canonical(&mut self.hydros, |h| h.operational_start_date, |h| h.id.0);

        let mut errors: Vec<ValidationError> = self
            .hydros
            .iter()
            .filter(|h| h.unit_groups.is_empty())
            .map(|h| ValidationError::MissingUnitGroups { hydro_id: h.id })
            .collect();

        for hydro in &mut self.hydros {
            hydro.sort_unit_groups();
            for group in &mut hydro.unit_groups {
                group.sort_units();
            }
        }
        sort_canonical(&mut self.thermals, |t| t.operational_start_date, |t| t.id.0);
        for thermal in &mut self.thermals {
            thermal.sort_units();
        }
        sort_canonical(
            &mut self.pumping_stations,
            |p| p.operational_start_date,
            |p| p.id.0,
        );
        sort_canonical(
            &mut self.contracts,
            |c| c.operational_start_date,
            |c| c.id.0,
        );
        sort_canonical(
            &mut self.non_controllable_sources,
            |n| n.operational_start_date,
            |n| n.id.0,
        );
        self.stages.sort_by_key(|s| s.id);
        for (idx, stage) in self.stages.iter_mut().enumerate() {
            stage.index = idx;
        }
        self.generic_constraints.sort_by_key(|c| c.id.0);
        self.initial_conditions
            .thermal_unit_states
            .sort_by_key(|s| (s.thermal_id.0, s.unit_id.0));
        self.initial_conditions
            .thermal_unit_past_generation
            .sort_by(|a, b| {
                (a.thermal_id.0, a.unit_id.0, a.start, a.end)
                    .cmp(&(b.thermal_id.0, b.unit_id.0, b.start, b.end))
                    .then_with(|| a.value_mw.total_cmp(&b.value_mw))
            });
        self.initial_conditions
            .hydro_unit_states
            .sort_by_key(|s| (s.hydro_id.0, s.group_id.0, s.unit_id.0));

        check_duplicate_ids(&self.buses, "Bus", HasId::entity_id, &mut errors);
        check_duplicate_ids(&self.lines, "Line", HasId::entity_id, &mut errors);
        check_duplicate_ids(&self.hydros, "Hydro", HasId::entity_id, &mut errors);
        check_duplicate_ids(&self.thermals, "Thermal", HasId::entity_id, &mut errors);
        check_duplicate_ids(
            &self.pumping_stations,
            "PumpingStation",
            HasId::entity_id,
            &mut errors,
        );
        check_duplicate_ids(
            &self.contracts,
            "EnergyContract",
            HasId::entity_id,
            &mut errors,
        );
        check_duplicate_ids(
            &self.non_controllable_sources,
            "NonControllableSource",
            HasId::entity_id,
            &mut errors,
        );
        check_duplicate_ids(&self.stages, "Stage", |s| EntityId(s.id), &mut errors);
        check_duplicate_thermal_unit_ids(&self.thermals, &mut errors);
        check_duplicate_thermal_unit_states(
            &self.initial_conditions.thermal_unit_states,
            &mut errors,
        );
        check_duplicate_hydro_unit_group_ids(&self.hydros, &mut errors);
        check_duplicate_hydro_unit_ids(&self.hydros, &mut errors);
        check_duplicate_hydro_unit_states(&self.initial_conditions.hydro_unit_states, &mut errors);
        check_canonical_order(
            &self.inflow_models,
            |m| (m.hydro_id.0, m.stage_id),
            "inflow_models",
            &mut errors,
        );
        check_canonical_order(
            &self.load_models,
            |m| (m.bus_id.0, m.stage_id),
            "load_models",
            &mut errors,
        );
        check_canonical_order(
            &self.ncs_models,
            |m| (m.ncs_id.0, m.stage_id),
            "ncs_models",
            &mut errors,
        );

        if !errors.is_empty() {
            return Err(errors);
        }

        let bus_index = build_index(&self.buses);
        let line_index = build_index(&self.lines);
        let hydro_index = build_index(&self.hydros);
        let thermal_index = build_index(&self.thermals);
        let pumping_station_index = build_index(&self.pumping_stations);
        let contract_index = build_index(&self.contracts);
        let non_controllable_source_index = build_index(&self.non_controllable_sources);

        validate_cross_references(
            &CrossRefEntities {
                lines: &self.lines,
                hydros: &self.hydros,
                thermals: &self.thermals,
                pumping_stations: &self.pumping_stations,
                contracts: &self.contracts,
                non_controllable_sources: &self.non_controllable_sources,
            },
            &bus_index,
            &hydro_index,
            &mut errors,
        );

        if !errors.is_empty() {
            return Err(errors);
        }

        let cascade = CascadeTopology::build(&self.hydros);

        if cascade.topological_order().len() < self.hydros.len() {
            let in_topo: HashSet<EntityId> = cascade.topological_order().iter().copied().collect();
            let mut cycle_ids: Vec<EntityId> = self
                .hydros
                .iter()
                .map(|h| h.id)
                .filter(|id| !in_topo.contains(id))
                .collect();
            cycle_ids.sort_by_key(|id| id.0);
            errors.push(ValidationError::CascadeCycle { cycle_ids });
        }

        validate_filling_configs(&self.hydros, &mut errors);
        let study = &self.stages[self.stages.partition_point(|s| s.id < 0)..];
        let t0 = study
            .first()
            .map(|stage| stage.start_date.and_time(NaiveTime::MIN));
        validate_thermal_units(&self.thermals, study, &self.bounds, &mut errors);
        validate_thermal_unit_states(
            &self.initial_conditions.thermal_unit_states,
            &self.initial_conditions.thermal_unit_past_generation,
            &self.thermals,
            &thermal_index,
            t0,
            &mut errors,
        );
        validate_thermal_unit_past_generation(
            &self.initial_conditions.thermal_unit_past_generation,
            &self.initial_conditions.thermal_unit_states,
            &self.thermals,
            &thermal_index,
            t0,
            &mut errors,
        );
        validate_hydro_units(&self.hydros, &mut errors);
        validate_hydro_unit_states(
            &self.initial_conditions.hydro_unit_states,
            &self.hydros,
            &hydro_index,
            t0,
            &mut errors,
        );

        if !errors.is_empty() {
            return Err(errors);
        }

        let stage_index = build_stage_index(&self.stages);

        Ok(System {
            buses: self.buses,
            lines: self.lines,
            hydros: self.hydros,
            thermals: self.thermals,
            pumping_stations: self.pumping_stations,
            contracts: self.contracts,
            non_controllable_sources: self.non_controllable_sources,
            bus_index,
            line_index,
            hydro_index,
            thermal_index,
            pumping_station_index,
            contract_index,
            non_controllable_source_index,
            cascade,
            stages: self.stages,
            policy_graph: self.policy_graph,
            stage_index,
            penalties: self.penalties,
            bounds: self.bounds,
            resolved_generic_bounds: self.resolved_generic_bounds,
            resolved_load_factors: self.resolved_load_factors,
            resolved_ncs_bounds: self.resolved_ncs_bounds,
            resolved_ncs_factors: self.resolved_ncs_factors,
            inflow_models: self.inflow_models,
            load_models: self.load_models,
            ncs_models: self.ncs_models,
            correlation: self.correlation,
            initial_conditions: self.initial_conditions,
            generic_constraints: self.generic_constraints,
            inflow_history: self.inflow_history,
            external_scenarios: self.external_scenarios,
            external_load_scenarios: self.external_load_scenarios,
            external_ncs_scenarios: self.external_ncs_scenarios,
            post_study_stages: self.post_study_stages,
        })
    }
}

/// Sort entities by `(operational_start_date, id)`. The `id` tiebreak is unique
/// within an entity type (duplicates are rejected), so this is a total order and
/// upholds the declaration-order hard rule without relying on input order. The
/// secondary key is the id, not the name, because names are user-chosen and vary
/// between authors of the same system.
fn sort_canonical<T>(entities: &mut [T], date: impl Fn(&T) -> NaiveDate, id: impl Fn(&T) -> i32) {
    entities.sort_by_key(|e| (date(e), id(e)));
}

/// Validate that `rows` is non-decreasing under `key`, pushing at most one
/// [`ValidationError::UnsortedModelTable`] naming `table` and the position of
/// the first offending row. A duplicate key tuple is accepted: the scenario
/// model tables are documented as sorted, not unique.
pub(crate) fn check_canonical_order<T, K: Ord>(
    rows: &[T],
    key: impl Fn(&T) -> K,
    table: &'static str,
    errors: &mut Vec<ValidationError>,
) {
    if let Some(idx) = rows.windows(2).position(|w| key(&w[1]) < key(&w[0])) {
        errors.push(ValidationError::UnsortedModelTable {
            table,
            position: idx + 1,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        BusSpec, HydroSpec, HydroUnitSpec, HydroUnitStateSpec, MirrorUnitGroup, StageSpec,
        ThermalSpec, UnitGroupSpec, date, date_time, make_bus, make_hydro, make_hydro_unit,
        make_hydro_unit_state, make_stage, make_thermal, make_thermal_unit,
        make_thermal_unit_past_generation, make_thermal_unit_state, make_unit_group,
    };
    use crate::{
        Block, BlockMode, BoundsCountsSpec, BoundsDefaults, ContractBlockBounds, DeficitSegment,
        HydroBlockBounds, HydroPenalties, HydroStageBounds, HydroUnitGroupViolation,
        HydroUnitStateViolation, HydroUnitViolation, LineBlockBounds, NoiseMethod, PowerTrajectory,
        PumpingBlockBounds, ScenarioSourceConfig, StageRiskConfig, StageStateConfig,
        ThermalBlockBounds, ThermalUnit, ThermalUnitInitialState, ThermalUnitPastGeneration,
        ThermalUnitPastGenerationViolation, ThermalUnitPhase, ThermalUnitStateViolation,
        ThermalUnitSwitch, ThermalUnitViolation, thermal_unit_phase_at,
    };
    use chrono::NaiveDateTime;

    pub(super) fn zero_penalties() -> HydroPenalties {
        HydroPenalties::uniform(0.0)
    }

    /// Given two hydros with no declared `unit_groups`, `build()` returns `Err`
    /// with exactly one `MissingUnitGroups` per offending hydro, naming both ids —
    /// proving errors are collected rather than short-circuited on the first.
    #[test]
    fn test_builder_rejects_hydro_with_no_unit_groups() {
        let alpha = make_hydro(HydroSpec {
            id: 1,
            name: "AlphaPlant".to_string(),
            max_storage_hm3: 1000.0,
            min_generation_mw: 10.0,
            max_generation_mw: 90.0,
            min_turbined_m3s: 5.0,
            max_turbined_m3s: 200.0,
            penalties: zero_penalties(),
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        let beta = make_hydro(HydroSpec {
            id: 2,
            name: "BetaPlant".to_string(),
            max_storage_hm3: 1000.0,
            min_generation_mw: 25.0,
            max_generation_mw: 150.0,
            min_turbined_m3s: 15.0,
            max_turbined_m3s: 300.0,
            penalties: zero_penalties(),
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });

        let result = SystemBuilder::new()
            .buses(vec![
                make_bus(BusSpec {
                    id: 10,
                    name: format!("bus-{}", 10),
                    deficit_segments: vec![DeficitSegment {
                        depth_mw: None,
                        cost_per_mwh: 5000.0,
                    }],
                    ..Default::default()
                }),
                make_bus(BusSpec {
                    id: 20,
                    name: format!("bus-{}", 20),
                    deficit_segments: vec![DeficitSegment {
                        depth_mw: None,
                        cost_per_mwh: 5000.0,
                    }],
                    ..Default::default()
                }),
            ])
            .hydros(vec![alpha, beta])
            .build();

        let errors = result.expect_err("hydros with no unit groups must be rejected");
        let missing_ids: Vec<EntityId> = errors
            .iter()
            .map(|e| match e {
                ValidationError::MissingUnitGroups { hydro_id } => *hydro_id,
                other => panic!("expected MissingUnitGroups, got {other:?}"),
            })
            .collect();
        assert_eq!(missing_ids, vec![EntityId(1), EntityId(2)]);
    }

    /// Given the same builder with only the first hydro's groups declared,
    /// `build()` reports exactly the hydro that omitted its group — proving the
    /// filter discriminates rather than rejecting every hydro unconditionally.
    #[test]
    fn test_builder_reports_only_the_hydro_missing_unit_groups() {
        let mut alpha = make_hydro(HydroSpec {
            id: 1,
            name: "AlphaPlant".to_string(),
            max_storage_hm3: 1000.0,
            min_generation_mw: 10.0,
            max_generation_mw: 90.0,
            min_turbined_m3s: 5.0,
            max_turbined_m3s: 200.0,
            penalties: zero_penalties(),
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        alpha.declare_mirror_unit_group(EntityId(10));
        let beta = make_hydro(HydroSpec {
            id: 2,
            name: "BetaPlant".to_string(),
            max_storage_hm3: 1000.0,
            min_generation_mw: 25.0,
            max_generation_mw: 150.0,
            min_turbined_m3s: 15.0,
            max_turbined_m3s: 300.0,
            penalties: zero_penalties(),
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });

        let result = SystemBuilder::new()
            .buses(vec![
                make_bus(BusSpec {
                    id: 10,
                    name: format!("bus-{}", 10),
                    deficit_segments: vec![DeficitSegment {
                        depth_mw: None,
                        cost_per_mwh: 5000.0,
                    }],
                    ..Default::default()
                }),
                make_bus(BusSpec {
                    id: 20,
                    name: format!("bus-{}", 20),
                    deficit_segments: vec![DeficitSegment {
                        depth_mw: None,
                        cost_per_mwh: 5000.0,
                    }],
                    ..Default::default()
                }),
            ])
            .hydros(vec![alpha, beta])
            .build();

        let errors = result.expect_err("hydro missing groups must be rejected");
        assert_eq!(errors.len(), 1);
        assert!(matches!(
            errors[0],
            ValidationError::MissingUnitGroups {
                hydro_id: EntityId(2)
            }
        ));
    }

    #[test]
    fn build_sorts_each_thermal_plants_units_by_id() {
        let thermal = make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            units: [7, 3, 5]
                .into_iter()
                .map(|id| ThermalUnit {
                    max_generation_mw: 40.0,
                    ..make_thermal_unit(id)
                })
                .collect(),
            ..Default::default()
        });

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .thermals(vec![thermal])
            .initial_conditions(InitialConditions {
                thermal_unit_states: [7, 3, 5]
                    .into_iter()
                    .map(|unit_id| make_thermal_unit_state(1, unit_id))
                    .collect(),
                ..InitialConditions::default()
            })
            .build()
            .expect("thermal with units is valid");

        let unit_ids: Vec<i32> = system.thermals()[0].units.iter().map(|u| u.id.0).collect();
        assert_eq!(unit_ids, vec![3, 5, 7]);
    }

    #[test]
    fn build_sorts_hydro_units_by_id_within_each_group() {
        let group = |id, unit_ids: &[i32]| {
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
        };
        let mut hydro = make_hydro(HydroSpec {
            id: 1,
            bus_id: 1,
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        hydro.unit_groups = vec![group(0, &[7, 3, 5]), group(1, &[4, 1])];

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .hydros(vec![hydro])
            .initial_conditions(InitialConditions {
                hydro_unit_states: [(1, 0, 3), (1, 0, 5), (1, 0, 7), (1, 1, 1), (1, 1, 4)]
                    .map(|(hydro_id, group_id, unit_id)| {
                        make_hydro_unit_state(HydroUnitStateSpec {
                            hydro_id,
                            group_id,
                            unit_id,
                            ..Default::default()
                        })
                    })
                    .to_vec(),
                ..InitialConditions::default()
            })
            .build()
            .expect("hydro with units is valid");

        let unit_ids = |group: usize| -> Vec<i32> {
            system.hydros()[0].unit_groups[group]
                .units
                .iter()
                .map(|u| u.id.0)
                .collect()
        };
        assert_eq!(unit_ids(0), vec![3, 5, 7]);
        assert_eq!(unit_ids(1), vec![1, 4]);
    }

    #[test]
    fn build_sorts_hydro_unit_states_by_hydro_then_group_then_unit_id() {
        let group = |id, unit_ids: &[i32]| {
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
        };
        let plant = |id, unit_groups| {
            let mut hydro = make_hydro(HydroSpec {
                id,
                bus_id: 1,
                mirror_unit_group: MirrorUnitGroup::None,
                ..Default::default()
            });
            hydro.unit_groups = unit_groups;
            hydro
        };
        let state = |hydro_id, group_id, unit_id| {
            make_hydro_unit_state(HydroUnitStateSpec {
                hydro_id,
                group_id,
                unit_id,
                ..Default::default()
            })
        };

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .hydros(vec![
                plant(1, vec![group(1, &[1, 2]), group(2, &[1])]),
                plant(2, vec![group(1, &[1])]),
            ])
            .initial_conditions(InitialConditions {
                hydro_unit_states: vec![
                    state(2, 1, 1),
                    state(1, 2, 1),
                    state(1, 1, 2),
                    state(1, 1, 1),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect("units and records are valid");

        let keys: Vec<(i32, i32, i32)> = system
            .initial_conditions()
            .hydro_unit_states
            .iter()
            .map(|s| (s.hydro_id.0, s.group_id.0, s.unit_id.0))
            .collect();
        assert_eq!(keys, vec![(1, 1, 1), (1, 1, 2), (1, 2, 1), (2, 1, 1)]);
    }

    #[test]
    fn build_error_list_is_independent_of_declaration_order_for_duplicate_keys() {
        let plant = |id, units| {
            make_thermal(ThermalSpec {
                id,
                bus_id: 1,
                units,
                ..Default::default()
            })
        };
        let default_units = |ids: [i32; 2]| ids.map(make_thermal_unit).to_vec();
        let negative_up_time = || ThermalUnit {
            min_up_time_hours: -1.0,
            ..make_thermal_unit(5)
        };
        let inverted_bounds = || ThermalUnit {
            min_generation_mw: 120.0,
            max_generation_mw: 100.0,
            ..make_thermal_unit(5)
        };
        let off_record = || make_thermal_unit_state(1, 5);
        let on_record = || ThermalUnitInitialState {
            last_switch: ThermalUnitSwitch::On,
            switched_at: date_time("2023-12-31T12:00:00"),
            ..make_thermal_unit_state(1, 5)
        };
        let build_errors = |thermals, thermal_unit_states| {
            SystemBuilder::new()
                .buses(vec![make_bus(BusSpec {
                    id: 1,
                    ..Default::default()
                })])
                .thermals(thermals)
                .initial_conditions(InitialConditions {
                    thermal_unit_states,
                    ..InitialConditions::default()
                })
                .build()
                .expect_err("duplicate ids must be rejected")
        };
        let duplicate_unit = |thermal_id, unit_id| ValidationError::InvalidThermalUnit {
            thermal_id: EntityId(thermal_id),
            unit_id: EntityId(unit_id),
            violation: ThermalUnitViolation::DuplicateId,
        };

        let order_a = build_errors(
            vec![
                plant(1, vec![negative_up_time(), inverted_bounds()]),
                plant(2, default_units([4, 4])),
                plant(2, default_units([3, 3])),
            ],
            vec![off_record(), on_record()],
        );
        let order_b = build_errors(
            vec![
                plant(2, default_units([3, 3])),
                plant(2, default_units([4, 4])),
                plant(1, vec![inverted_bounds(), negative_up_time()]),
            ],
            vec![on_record(), off_record()],
        );

        let expected = vec![
            ValidationError::DuplicateId {
                entity_type: "Thermal",
                id: EntityId(2),
            },
            duplicate_unit(1, 5),
            duplicate_unit(2, 3),
            duplicate_unit(2, 4),
            ValidationError::InvalidThermalUnitInitialState {
                thermal_id: EntityId(1),
                unit_id: EntityId(5),
                violation: ThermalUnitStateViolation::DuplicateRecord,
            },
        ];
        assert_eq!(order_a, expected);
        assert_eq!(order_b, expected);
    }

    #[test]
    fn build_reports_duplicate_hydro_unit_keys_in_first_pass() {
        let group = |id, unit_ids: &[i32]| {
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
        };
        let plant = |id, downstream_id, unit_groups| {
            let mut hydro = make_hydro(HydroSpec {
                id,
                bus_id: 1,
                downstream_id,
                mirror_unit_group: MirrorUnitGroup::None,
                ..Default::default()
            });
            hydro.unit_groups = unit_groups;
            hydro
        };
        let state = |hydro_id, group_id, unit_id| {
            make_hydro_unit_state(HydroUnitStateSpec {
                hydro_id,
                group_id,
                unit_id,
                ..Default::default()
            })
        };
        let build_errors = |hydros, hydro_unit_states| {
            SystemBuilder::new()
                .buses(vec![make_bus(BusSpec {
                    id: 1,
                    ..Default::default()
                })])
                .hydros(hydros)
                .initial_conditions(InitialConditions {
                    hydro_unit_states,
                    ..InitialConditions::default()
                })
                .build()
                .expect_err("duplicate hydro unit keys must be rejected")
        };

        let order_a = build_errors(
            vec![
                plant(
                    1,
                    Some(99),
                    vec![group(0, &[4, 4]), group(2, &[1]), group(2, &[1])],
                ),
                plant(2, None, vec![group(1, &[3, 3])]),
            ],
            vec![state(1, 0, 4), state(1, 0, 4), state(2, 1, 3)],
        );
        let order_b = build_errors(
            vec![
                plant(2, None, vec![group(1, &[3, 3])]),
                plant(
                    1,
                    Some(99),
                    vec![group(2, &[1]), group(2, &[1]), group(0, &[4, 4])],
                ),
            ],
            vec![state(2, 1, 3), state(1, 0, 4), state(1, 0, 4)],
        );

        let expected = vec![
            ValidationError::InvalidHydroUnitGroup {
                hydro_id: EntityId(1),
                group_id: EntityId(2),
                violation: HydroUnitGroupViolation::DuplicateId,
            },
            ValidationError::InvalidHydroUnit {
                hydro_id: EntityId(1),
                group_id: EntityId(0),
                unit_id: EntityId(4),
                violation: HydroUnitViolation::DuplicateId,
            },
            ValidationError::InvalidHydroUnit {
                hydro_id: EntityId(2),
                group_id: EntityId(1),
                unit_id: EntityId(3),
                violation: HydroUnitViolation::DuplicateId,
            },
            ValidationError::InvalidHydroUnitInitialState {
                hydro_id: EntityId(1),
                group_id: EntityId(0),
                unit_id: EntityId(4),
                violation: HydroUnitStateViolation::DuplicateRecord,
            },
        ];
        assert_eq!(order_a, expected);
        assert_eq!(order_b, expected);
    }

    #[test]
    fn build_reports_hydro_unit_field_violations_in_final_pass() {
        let plant = |id, unit_groups| {
            let mut hydro = make_hydro(HydroSpec {
                id,
                bus_id: 1,
                mirror_unit_group: MirrorUnitGroup::None,
                ..Default::default()
            });
            hydro.unit_groups = unit_groups;
            hydro
        };
        let first = make_unit_group(UnitGroupSpec {
            id: 0,
            bus_id: 1,
            max_generation_mw: 10.0,
            max_turbined_m3s: 10.0,
            units: vec![
                make_hydro_unit(HydroUnitSpec {
                    id: 1,
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                    ..Default::default()
                }),
                make_hydro_unit(HydroUnitSpec {
                    id: 2,
                    max_generation_mw: 10.0,
                    max_turbined_m3s: 10.0,
                    ..Default::default()
                }),
            ],
            ..Default::default()
        });
        let second = make_unit_group(UnitGroupSpec {
            id: 0,
            bus_id: 1,
            max_generation_mw: 0.0,
            max_turbined_m3s: 0.0,
            units: vec![make_hydro_unit(HydroUnitSpec {
                id: 3,
                min_turbined_m3s: 5.0,
                max_turbined_m3s: 4.0,
                min_down_time_hours: -2.0,
                ..Default::default()
            })],
            ..Default::default()
        });

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .hydros(vec![plant(2, vec![second]), plant(1, vec![first])])
            .initial_conditions(InitialConditions {
                hydro_unit_states: [(1, 0, 1), (1, 0, 2), (2, 0, 3)]
                    .map(|(hydro_id, group_id, unit_id)| {
                        make_hydro_unit_state(HydroUnitStateSpec {
                            hydro_id,
                            group_id,
                            unit_id,
                            ..Default::default()
                        })
                    })
                    .to_vec(),
                ..InitialConditions::default()
            })
            .build()
            .expect_err("invalid unit fields must be rejected");

        let invalid = |hydro_id, unit_id, violation| ValidationError::InvalidHydroUnit {
            hydro_id: EntityId(hydro_id),
            group_id: EntityId(0),
            unit_id: EntityId(unit_id),
            violation,
        };
        assert_eq!(
            errors,
            vec![
                invalid(
                    1,
                    1,
                    HydroUnitViolation::InvalidGenerationBounds {
                        min_generation_mw: 50.0,
                        max_generation_mw: 40.0,
                    }
                ),
                invalid(
                    2,
                    3,
                    HydroUnitViolation::InvalidTurbinedBounds {
                        min_turbined_m3s: 5.0,
                        max_turbined_m3s: 4.0,
                    }
                ),
                invalid(
                    2,
                    3,
                    HydroUnitViolation::InvalidMinDownTime {
                        min_down_time_hours: -2.0,
                    }
                ),
            ]
        );
    }

    #[test]
    fn build_reports_identical_hydro_unit_errors_regardless_of_declaration_order() {
        let unit = |id, max_turbined_m3s, min_up_time_hours| {
            make_hydro_unit(HydroUnitSpec {
                id,
                max_generation_mw: 10.0,
                max_turbined_m3s,
                min_up_time_hours,
                ..Default::default()
            })
        };
        let inverted = || {
            make_hydro_unit(HydroUnitSpec {
                id: 1,
                min_generation_mw: 50.0,
                max_generation_mw: 40.0,
                max_turbined_m3s: 10.0,
                ..Default::default()
            })
        };
        let group = |id, max_generation_mw, max_turbined_m3s, units| {
            make_unit_group(UnitGroupSpec {
                id,
                bus_id: 1,
                max_generation_mw,
                max_turbined_m3s,
                units,
                ..Default::default()
            })
        };
        let plant = |id, unit_groups| {
            let mut hydro = make_hydro(HydroSpec {
                id,
                bus_id: 1,
                mirror_unit_group: MirrorUnitGroup::None,
                ..Default::default()
            });
            hydro.unit_groups = unit_groups;
            hydro
        };
        let state = |(hydro_id, group_id, unit_id), switched_at| {
            make_hydro_unit_state(HydroUnitStateSpec {
                hydro_id,
                group_id,
                unit_id,
                switched_at: date_time(switched_at),
                ..Default::default()
            })
        };
        let states = || {
            vec![
                state((1, 1, 1), "2023-12-31T00:00:00"),
                state((1, 2, 1), "2024-01-02T00:00:00"),
                state((1, 2, 2), "2024-01-01T00:00:00"),
                state((2, 0, 3), "2023-12-31T00:00:00"),
                state((2, 0, 9), "2023-12-31T00:00:00"),
            ]
        };
        let build_errors = |hydros, hydro_unit_states| {
            SystemBuilder::new()
                .buses(vec![make_bus(BusSpec {
                    id: 1,
                    ..Default::default()
                })])
                .hydros(hydros)
                .stages(vec![make_stage(StageSpec {
                    start_date: date(2024, 1, 1),
                    end_date: date(2024, 2, 1),
                    ..Default::default()
                })])
                .initial_conditions(InitialConditions {
                    hydro_unit_states,
                    ..InitialConditions::default()
                })
                .build()
                .expect_err("invalid hydro unit data must be rejected")
        };

        let order_a = build_errors(
            vec![
                plant(
                    1,
                    vec![
                        group(1, 0.0, 0.0, vec![inverted(), unit(2, 10.0, 0.0)]),
                        group(2, 30.0, 10.0, vec![unit(1, 10.0, 0.0), unit(2, 5.0, 0.0)]),
                    ],
                ),
                plant(
                    2,
                    vec![group(
                        0,
                        0.0,
                        0.0,
                        vec![unit(3, 10.0, -1.0), unit(5, 10.0, 0.0)],
                    )],
                ),
            ],
            states(),
        );
        let mut reversed_states = states();
        reversed_states.reverse();
        let order_b = build_errors(
            vec![
                plant(
                    2,
                    vec![group(
                        0,
                        0.0,
                        0.0,
                        vec![unit(5, 10.0, 0.0), unit(3, 10.0, -1.0)],
                    )],
                ),
                plant(
                    1,
                    vec![
                        group(2, 30.0, 10.0, vec![unit(2, 5.0, 0.0), unit(1, 10.0, 0.0)]),
                        group(1, 0.0, 0.0, vec![unit(2, 10.0, 0.0), inverted()]),
                    ],
                ),
            ],
            reversed_states,
        );

        let invalid_state = |(hydro_id, group_id, unit_id), violation| {
            ValidationError::InvalidHydroUnitInitialState {
                hydro_id: EntityId(hydro_id),
                group_id: EntityId(group_id),
                unit_id: EntityId(unit_id),
                violation,
            }
        };
        let expected = vec![
            ValidationError::InvalidHydroUnit {
                hydro_id: EntityId(1),
                group_id: EntityId(1),
                unit_id: EntityId(1),
                violation: HydroUnitViolation::InvalidGenerationBounds {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                },
            },
            ValidationError::InvalidHydroUnitGroup {
                hydro_id: EntityId(1),
                group_id: EntityId(2),
                violation: HydroUnitGroupViolation::InsufficientGenerationCapacity {
                    units_max_mw: 20.0,
                    group_max_mw: 30.0,
                },
            },
            ValidationError::InvalidHydroUnit {
                hydro_id: EntityId(2),
                group_id: EntityId(0),
                unit_id: EntityId(3),
                violation: HydroUnitViolation::InvalidMinUpTime {
                    min_up_time_hours: -1.0,
                },
            },
            invalid_state(
                (1, 2, 1),
                HydroUnitStateViolation::SwitchedAfterStudyStart {
                    switched_at: date_time("2024-01-02T00:00:00"),
                    t0: date_time("2024-01-01T00:00:00"),
                },
            ),
            invalid_state((2, 0, 9), HydroUnitStateViolation::UnknownUnit),
            invalid_state((1, 1, 2), HydroUnitStateViolation::MissingRecord),
            invalid_state((2, 0, 5), HydroUnitStateViolation::MissingRecord),
        ];
        assert_eq!(order_a, expected);
        assert_eq!(order_b, expected);
    }

    #[test]
    fn build_reports_thermal_unit_field_violations_in_final_pass() {
        let thermal = make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            max_generation_mw: 40.0,
            units: vec![
                ThermalUnit {
                    min_generation_mw: 50.0,
                    max_generation_mw: 40.0,
                    ..make_thermal_unit(1)
                },
                ThermalUnit {
                    min_generation_mw: 0.0,
                    max_generation_mw: 0.0,
                    min_down_time_hours: -2.0,
                    ..make_thermal_unit(2)
                },
            ],
            ..Default::default()
        });

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .thermals(vec![thermal])
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![
                    make_thermal_unit_state(1, 1),
                    make_thermal_unit_state(1, 2),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect_err("invalid unit scalars must be rejected");

        assert_eq!(
            errors,
            vec![
                ValidationError::InvalidThermalUnit {
                    thermal_id: EntityId(1),
                    unit_id: EntityId(1),
                    violation: ThermalUnitViolation::InvalidGenerationBounds {
                        min_generation_mw: 50.0,
                        max_generation_mw: 40.0,
                    },
                },
                ValidationError::InvalidThermalUnit {
                    thermal_id: EntityId(1),
                    unit_id: EntityId(2),
                    violation: ThermalUnitViolation::InvalidMinDownTime {
                        min_down_time_hours: -2.0,
                    },
                },
            ]
        );
    }

    #[test]
    fn build_reports_thermal_unit_state_violations_in_final_pass() {
        let thermal = make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            max_generation_mw: 100.0,
            units: [1, 2]
                .into_iter()
                .map(|id| ThermalUnit {
                    min_generation_mw: 30.0,
                    max_generation_mw: 60.0,
                    ..make_thermal_unit(id)
                })
                .collect(),
            ..Default::default()
        });
        let invalid =
            |thermal_id, unit_id, violation| ValidationError::InvalidThermalUnitInitialState {
                thermal_id: EntityId(thermal_id),
                unit_id: EntityId(unit_id),
                violation,
            };

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .thermals(vec![thermal])
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![
                    make_thermal_unit_state(9, 1),
                    make_thermal_unit_state(1, 3),
                    make_thermal_unit_state(1, 2),
                    make_thermal_unit_state(1, 1),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect_err("invalid initial states must be rejected");

        assert_eq!(
            errors,
            vec![
                invalid(1, 3, ThermalUnitStateViolation::UnknownUnit),
                invalid(9, 1, ThermalUnitStateViolation::UnknownThermal),
            ]
        );
    }

    #[test]
    fn build_sorts_thermal_unit_states_by_thermal_then_unit_id() {
        let plant = |id| {
            make_thermal(ThermalSpec {
                id,
                bus_id: 1,
                units: [1, 2]
                    .into_iter()
                    .map(|unit_id| ThermalUnit {
                        max_generation_mw: 60.0,
                        ..make_thermal_unit(unit_id)
                    })
                    .collect(),
                ..Default::default()
            })
        };
        let state = make_thermal_unit_state;

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .thermals(vec![plant(1), plant(2)])
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![state(2, 2), state(2, 1), state(1, 2), state(1, 1)],
                ..InitialConditions::default()
            })
            .build()
            .expect("units and records are valid");

        let keys: Vec<(i32, i32)> = system
            .initial_conditions()
            .thermal_unit_states
            .iter()
            .map(|s| (s.thermal_id.0, s.unit_id.0))
            .collect();
        assert_eq!(keys, vec![(1, 1), (1, 2), (2, 1), (2, 2)]);
    }

    #[test]
    fn build_sorts_thermal_unit_past_generation_by_unit_then_start() {
        let window =
            |unit_id, start, end| make_thermal_unit_past_generation(1, unit_id, start, end, 40.0);

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .thermals(vec![make_thermal(ThermalSpec {
                id: 1,
                bus_id: 1,
                units: [1, 2].into_iter().map(make_thermal_unit).collect(),
                ..Default::default()
            })])
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![
                    make_thermal_unit_state(1, 1),
                    make_thermal_unit_state(1, 2),
                ],
                thermal_unit_past_generation: vec![
                    window(2, "2023-12-31T23:30:00", "2024-01-01T00:00:00"),
                    window(1, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
                    window(2, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect("windows are well-formed");

        let keys: Vec<(i32, NaiveDateTime)> = system
            .initial_conditions()
            .thermal_unit_past_generation
            .iter()
            .map(|w| (w.unit_id.0, w.start))
            .collect();
        assert_eq!(
            keys,
            vec![
                (1, date_time("2023-12-31T23:00:00")),
                (2, date_time("2023-12-31T23:00:00")),
                (2, date_time("2023-12-31T23:30:00")),
            ]
        );
    }

    #[test]
    fn build_reports_thermal_unit_past_generation_violations_in_final_pass() {
        let window = |thermal_id, start, end| {
            make_thermal_unit_past_generation(thermal_id, 1, start, end, 40.0)
        };

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .thermals(vec![make_thermal(ThermalSpec {
                id: 1,
                bus_id: 1,
                units: vec![make_thermal_unit(1)],
                ..Default::default()
            })])
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![make_thermal_unit_state(1, 1)],
                thermal_unit_past_generation: vec![
                    window(9, "2023-12-31T23:00:00", "2023-12-31T23:30:00"),
                    window(1, "2023-12-31T22:30:00", "2023-12-31T23:30:00"),
                    window(1, "2023-12-31T22:00:00", "2023-12-31T23:00:00"),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect_err("invalid windows must be rejected");

        assert_eq!(
            errors,
            vec![
                ValidationError::InvalidThermalUnitPastGeneration {
                    thermal_id: EntityId(1),
                    unit_id: EntityId(1),
                    start: date_time("2023-12-31T22:30:00"),
                    violation: ThermalUnitPastGenerationViolation::Overlap {
                        previous_end: date_time("2023-12-31T23:00:00"),
                    },
                },
                ValidationError::InvalidThermalUnitPastGeneration {
                    thermal_id: EntityId(9),
                    unit_id: EntityId(1),
                    start: date_time("2023-12-31T23:00:00"),
                    violation: ThermalUnitPastGenerationViolation::UnknownThermal,
                },
            ]
        );
    }

    #[test]
    fn build_error_list_is_invariant_under_window_and_state_permutation() {
        let window =
            |unit_id, start, end| make_thermal_unit_past_generation(1, unit_id, start, end, 40.0);
        let states = vec![
            ThermalUnitInitialState {
                last_switch: ThermalUnitSwitch::On,
                switched_at: date_time("2023-12-31T00:00:00"),
                ..make_thermal_unit_state(1, 10)
            },
            make_thermal_unit_state(9, 1),
        ];
        let windows = vec![
            window(10, "2023-12-31T22:30:00", "2023-12-31T23:30:00"),
            window(10, "2023-12-31T23:00:00", "2024-01-01T00:00:00"),
            window(99, "2023-12-31T23:00:00", "2024-01-01T00:00:00"),
        ];
        let build = |states, windows| {
            SystemBuilder::new()
                .buses(vec![make_bus(BusSpec {
                    id: 1,
                    ..Default::default()
                })])
                .thermals(vec![make_thermal(ThermalSpec {
                    id: 1,
                    bus_id: 1,
                    units: vec![make_thermal_unit(10)],
                    ..Default::default()
                })])
                .stages(vec![make_stage(StageSpec::default())])
                .initial_conditions(InitialConditions {
                    thermal_unit_states: states,
                    thermal_unit_past_generation: windows,
                    ..InitialConditions::default()
                })
                .build()
                .expect_err("the input breaks window and record rules")
        };

        let declared = build(states.clone(), windows.clone());
        let reversed = build(
            states.into_iter().rev().collect(),
            windows.into_iter().rev().collect(),
        );

        assert!(!declared.is_empty());
        assert_eq!(declared, reversed);
    }

    fn deck_example(
        states: Vec<ThermalUnitInitialState>,
        windows: Vec<ThermalUnitPastGeneration>,
    ) -> Result<System, Vec<ValidationError>> {
        let unit = |id| ThermalUnit {
            min_generation_mw: 60.0,
            max_generation_mw: 120.0,
            min_up_time_hours: 4.0,
            min_down_time_hours: 4.0,
            startup_trajectory: PowerTrajectory {
                step_hours: 1.0,
                levels_mw: vec![20.0, 40.0],
            },
            shutdown_trajectory: PowerTrajectory {
                step_hours: 1.0,
                levels_mw: vec![40.0, 20.0],
            },
            ..make_thermal_unit(id)
        };

        SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .thermals(vec![make_thermal(ThermalSpec {
                id: 4,
                bus_id: 1,
                max_generation_mw: 300.0,
                units: vec![unit(1), unit(2), unit(3)],
                ..Default::default()
            })])
            .stages(vec![make_stage(StageSpec {
                id: 0,
                start_date: date(2026, 4, 2),
                end_date: date(2026, 5, 1),
                ..Default::default()
            })])
            .initial_conditions(InitialConditions {
                thermal_unit_states: states,
                thermal_unit_past_generation: windows,
                ..InitialConditions::default()
            })
            .build()
    }

    #[test]
    fn deck_example_builds_with_unit_one_dispatchable_and_unit_two_starting_up() {
        let record = |unit_id, last_switch, switched_at| ThermalUnitInitialState {
            last_switch,
            switched_at: date_time(switched_at),
            ..make_thermal_unit_state(4, unit_id)
        };
        let window =
            |start, end, value_mw| make_thermal_unit_past_generation(4, 1, start, end, value_mw);

        let system = deck_example(
            vec![
                record(1, ThermalUnitSwitch::On, "2026-04-01T06:00:00"),
                record(2, ThermalUnitSwitch::On, "2026-04-01T23:00:00"),
                record(3, ThermalUnitSwitch::Off, "2026-03-20T00:00:00"),
            ],
            vec![
                window("2026-04-01T22:00:00", "2026-04-01T23:00:00", 118.0),
                window("2026-04-01T23:00:00", "2026-04-02T00:00:00", 120.0),
            ],
        )
        .expect("the review's deck example builds");

        let t0 = date_time("2026-04-02T00:00:00");
        let phases: Vec<_> = system.thermals()[0]
            .units
            .iter()
            .zip(&system.initial_conditions().thermal_unit_states)
            .map(|(unit, state)| thermal_unit_phase_at(unit, state, t0))
            .collect();

        assert_eq!(
            phases,
            vec![
                Some(ThermalUnitPhase::Dispatchable {
                    shutdown_allowed_in_hours: 0.0,
                }),
                Some(ThermalUnitPhase::StartingUp { level_index: 1 }),
                Some(ThermalUnitPhase::Off {
                    min_down_remaining_hours: 0.0,
                }),
            ]
        );
    }

    #[test]
    fn deck_example_twins_are_refused_with_the_window_rules() {
        let record = |unit_id, last_switch, switched_at| ThermalUnitInitialState {
            last_switch,
            switched_at: date_time(switched_at),
            ..make_thermal_unit_state(4, unit_id)
        };
        let window = |unit_id, start, end, value_mw| {
            make_thermal_unit_past_generation(4, unit_id, start, end, value_mw)
        };
        let states = vec![
            record(1, ThermalUnitSwitch::On, "2026-04-01T06:00:00"),
            record(2, ThermalUnitSwitch::On, "2026-04-01T23:00:00"),
            record(3, ThermalUnitSwitch::Off, "2026-03-20T00:00:00"),
        ];
        let windows = vec![
            window(1, "2026-04-01T22:00:00", "2026-04-01T23:00:00", 118.0),
            window(1, "2026-04-01T23:00:00", "2026-04-02T00:00:00", 120.0),
        ];
        let missing_past_generation = |unit_id| ValidationError::InvalidThermalUnitInitialState {
            thermal_id: EntityId(4),
            unit_id: EntityId(unit_id),
            violation: ThermalUnitStateViolation::MissingPastGeneration,
        };

        let without_windows =
            deck_example(states.clone(), Vec::new()).expect_err("unit 1 needs its windows");
        assert_eq!(without_windows, vec![missing_past_generation(1)]);

        let mut with_starting_up_window = windows.clone();
        with_starting_up_window.push(window(
            2,
            "2026-04-01T23:00:00",
            "2026-04-02T00:00:00",
            30.0,
        ));
        let starting_up_window = deck_example(states.clone(), with_starting_up_window)
            .expect_err("a unit still starting up takes no window");
        assert_eq!(
            starting_up_window,
            vec![ValidationError::InvalidThermalUnitPastGeneration {
                thermal_id: EntityId(4),
                unit_id: EntityId(2),
                start: date_time("2026-04-01T23:00:00"),
                violation: ThermalUnitPastGenerationViolation::UnitNotDispatchable,
            }]
        );

        let mut past_startup = states;
        past_startup[1] = record(2, ThermalUnitSwitch::On, "2026-04-01T21:00:00");
        let dispatchable_without_windows =
            deck_example(past_startup, windows).expect_err("unit 2 is dispatchable after 3 h");
        assert_eq!(
            dispatchable_without_windows,
            vec![missing_past_generation(2)]
        );
    }

    #[test]
    fn build_accepts_thermal_without_units_unlike_hydro_unit_groups() {
        let thermal = make_thermal(ThermalSpec {
            id: 1,
            bus_id: 1,
            ..Default::default()
        });

        let system = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                name: format!("bus-{}", 1),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            })])
            .thermals(vec![thermal])
            .build()
            .expect("a thermal without units must build");

        assert!(system.thermals()[0].units.is_empty());
    }

    #[test]
    fn build_capacity_rule_reads_study_stages_only() {
        let plant = |id| {
            make_thermal(ThermalSpec {
                id,
                bus_id: 1,
                max_generation_mw: 100.0,
                units: vec![
                    ThermalUnit {
                        max_generation_mw: 60.0,
                        ..make_thermal_unit(1)
                    },
                    ThermalUnit {
                        max_generation_mw: 60.0,
                        ..make_thermal_unit(2)
                    },
                ],
                ..Default::default()
            })
        };
        let mut bounds = ResolvedBounds::new(
            &BoundsCountsSpec {
                n_hydros: 0,
                n_thermals: 2,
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
        );
        bounds.thermal_block_base_mut(1, 0).max_generation_mw = 150.0;

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec {
                id: 1,
                ..Default::default()
            })])
            .thermals(vec![plant(2), plant(1)])
            .stages(vec![
                make_stage(StageSpec {
                    id: -1,
                    blocks: Vec::new(),
                    ..Default::default()
                }),
                make_stage(StageSpec::default()),
            ])
            .bounds(bounds)
            .initial_conditions(InitialConditions {
                thermal_unit_states: vec![
                    make_thermal_unit_state(1, 1),
                    make_thermal_unit_state(1, 2),
                    make_thermal_unit_state(2, 1),
                    make_thermal_unit_state(2, 2),
                ],
                ..InitialConditions::default()
            })
            .build()
            .expect_err("the plant at canonical position 1 is not covered");

        assert_eq!(
            errors,
            vec![ValidationError::InsufficientThermalUnitCapacity {
                thermal_id: EntityId(2),
                units_max_mw: 120.0,
                plant_max_mw: 150.0,
            }]
        );
    }

    #[test]
    fn build_derives_t0_from_the_first_study_stage() {
        let build_with_switch = |switched_at| {
            SystemBuilder::new()
                .buses(vec![make_bus(BusSpec {
                    id: 1,
                    ..Default::default()
                })])
                .thermals(vec![make_thermal(ThermalSpec {
                    id: 1,
                    bus_id: 1,
                    max_generation_mw: 100.0,
                    units: vec![ThermalUnit {
                        max_generation_mw: 100.0,
                        ..make_thermal_unit(1)
                    }],
                    ..Default::default()
                })])
                .stages(vec![
                    make_stage(StageSpec {
                        id: 0,
                        start_date: date(2026, 4, 2),
                        end_date: date(2026, 5, 2),
                        ..Default::default()
                    }),
                    make_stage(StageSpec {
                        id: -1,
                        start_date: date(2026, 3, 1),
                        end_date: date(2026, 4, 2),
                        blocks: Vec::new(),
                        ..Default::default()
                    }),
                ])
                .initial_conditions(InitialConditions {
                    thermal_unit_states: vec![ThermalUnitInitialState {
                        switched_at: date_time(switched_at),
                        ..make_thermal_unit_state(1, 1)
                    }],
                    ..InitialConditions::default()
                })
                .build()
        };

        build_with_switch("2026-03-15T00:00:00").expect("a switch before t0 is accepted");

        let errors =
            build_with_switch("2026-04-02T00:30:00").expect_err("a switch after t0 is refused");
        assert_eq!(
            errors,
            vec![ValidationError::InvalidThermalUnitInitialState {
                thermal_id: EntityId(1),
                unit_id: EntityId(1),
                violation: ThermalUnitStateViolation::SwitchedAfterStudyStart {
                    switched_at: date_time("2026-04-02T00:30:00"),
                    t0: date_time("2026-04-02T00:00:00"),
                },
            }]
        );
    }

    #[test]
    fn missing_unit_groups_is_reported_with_duplicate_ids() {
        let hydro = make_hydro(HydroSpec {
            id: 1,
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        let bus = || {
            make_bus(BusSpec {
                id: 10,
                ..Default::default()
            })
        };

        let errors = SystemBuilder::new()
            .buses(vec![bus(), bus()])
            .hydros(vec![hydro])
            .build()
            .expect_err("a hydro without unit groups and a repeated bus id must be refused");

        assert_eq!(errors.len(), 2);
        assert!(matches!(
            errors[0],
            ValidationError::MissingUnitGroups {
                hydro_id: EntityId(1)
            }
        ));
        assert!(matches!(
            errors[1],
            ValidationError::DuplicateId {
                entity_type: "Bus",
                id: EntityId(10)
            }
        ));
    }

    #[test]
    fn duplicate_thermal_ids_apart_in_canonical_order_are_refused() {
        let thermal = |id, month| {
            make_thermal(ThermalSpec {
                id,
                name: format!("thermal-{id}"),
                operational_start_date: date(2024, month, 1),
                ..Default::default()
            })
        };

        let errors = SystemBuilder::new()
            .buses(vec![make_bus(BusSpec::default())])
            .thermals(vec![thermal(1, 1), thermal(2, 2), thermal(1, 3)])
            .build()
            .expect_err("a repeated thermal id must be refused");

        assert_eq!(errors.len(), 1);
        assert!(matches!(
            errors[0],
            ValidationError::DuplicateId {
                entity_type: "Thermal",
                id: EntityId(1)
            }
        ));
    }

    fn stage_with_index(id: i32, index: usize) -> Stage {
        Stage {
            index,
            id,
            start_date: NaiveDate::from_ymd_opt(2024, 1, 1).expect("valid date"),
            end_date: NaiveDate::from_ymd_opt(2024, 2, 1).expect("valid date"),
            season_id: None,
            blocks: vec![Block {
                index: 0,
                name: "B0".to_string(),
                duration_hours: 744.0,
            }],
            block_mode: BlockMode::Parallel,
            state_config: StageStateConfig {
                storage: true,
                inflow_lags: false,
            },
            risk_config: StageRiskConfig::Expectation,
            scenario_config: ScenarioSourceConfig {
                branching_factor: 1,
                noise_method: NoiseMethod::Saa,
            },
        }
    }

    /// Given stages out of id order with a deliberately wrong incoming `index`,
    /// `build()` overwrites `index` with the post-sort position instead of
    /// preserving what it was handed.
    #[test]
    fn build_assigns_stage_index_by_post_sort_position() {
        let stages = vec![
            stage_with_index(2, 0),
            stage_with_index(0, 0),
            stage_with_index(1, 0),
        ];

        let system = SystemBuilder::new()
            .stages(stages)
            .build()
            .expect("stage-only system is valid");

        let ids: Vec<i32> = system.stages().iter().map(|s| s.id).collect();
        assert_eq!(ids, vec![0, 1, 2]);
        for (i, stage) in system.stages().iter().enumerate() {
            assert_eq!(stage.index, i);
        }
    }

    fn inflow_model(hydro_id: i32, stage_id: i32) -> InflowModel {
        InflowModel {
            hydro_id: EntityId(hydro_id),
            stage_id,
            mean_m3s: 100.0,
            std_m3s: 10.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        }
    }

    fn load_model(bus_id: i32, stage_id: i32) -> LoadModel {
        LoadModel {
            bus_id: EntityId(bus_id),
            stage_id,
            mean_mw: 50.0,
            std_mw: 5.0,
        }
    }

    fn ncs_model(ncs_id: i32, stage_id: i32) -> NcsModel {
        NcsModel {
            ncs_id: EntityId(ncs_id),
            stage_id,
            mean: 0.5,
            std: 0.1,
        }
    }

    /// Given `inflow_models` out of order by `(hydro_id, stage_id)`, `build()`
    /// rejects it naming the offending position.
    #[test]
    fn build_rejects_out_of_order_inflow_models() {
        let result = SystemBuilder::new()
            .inflow_models(vec![inflow_model(2, 0), inflow_model(1, 0)])
            .build();

        let errors = result.expect_err("out-of-order inflow_models must be rejected");
        assert!(
            matches!(
                errors.as_slice(),
                [ValidationError::UnsortedModelTable {
                    table: "inflow_models",
                    position: 1
                }]
            ),
            "expected a single UnsortedModelTable(inflow_models, 1), got {errors:?}"
        );
    }

    /// Given both `load_models` and `ncs_models` out of order, `build()` reports
    /// one `UnsortedModelTable` for each table — the checks do not short-circuit.
    #[test]
    fn build_reports_unsorted_load_and_ncs_tables_together() {
        let result = SystemBuilder::new()
            .load_models(vec![load_model(2, 0), load_model(1, 0)])
            .ncs_models(vec![ncs_model(2, 0), ncs_model(1, 0)])
            .build();

        let errors = result.expect_err("out-of-order load_models and ncs_models must be rejected");
        assert_eq!(errors.len(), 2, "expected one error per table: {errors:?}");
        assert!(matches!(
            errors[0],
            ValidationError::UnsortedModelTable {
                table: "load_models",
                position: 1
            }
        ));
        assert!(matches!(
            errors[1],
            ValidationError::UnsortedModelTable {
                table: "ncs_models",
                position: 1
            }
        ));
    }

    /// Two `inflow_models` rows sharing the same `(hydro_id, stage_id)` are
    /// accepted: the table is documented as sorted, not unique.
    #[test]
    fn build_accepts_duplicate_key_tuple_in_inflow_models() {
        let system = SystemBuilder::new()
            .inflow_models(vec![inflow_model(1, 0), inflow_model(1, 0)])
            .build()
            .expect("a duplicated key tuple must not be rejected as unsorted");

        assert_eq!(system.inflow_models().len(), 2);
    }

    /// Correctly ordered tables for all three model families build
    /// successfully — the happy path, so a too-strict comparison fails loudly.
    #[test]
    fn build_accepts_correctly_ordered_model_tables_for_all_three_families() {
        let system = SystemBuilder::new()
            .inflow_models(vec![
                inflow_model(1, 0),
                inflow_model(1, 1),
                inflow_model(2, 0),
            ])
            .load_models(vec![load_model(1, 0), load_model(2, 0), load_model(2, 1)])
            .ncs_models(vec![ncs_model(1, 0), ncs_model(1, 1), ncs_model(2, 0)])
            .build()
            .expect("correctly ordered model tables must build successfully");

        assert_eq!(system.inflow_models().len(), 3);
        assert_eq!(system.load_models().len(), 3);
        assert_eq!(system.ncs_models().len(), 3);
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use crate::test_support::{
        BusSpec, ContractSpec, HydroSpec, HydroUnitSpec, HydroUnitStateSpec, LineSpec, NcsSpec,
        PumpingSpec, StageSpec, ThermalSpec, date_time, make_bus, make_contract, make_hydro,
        make_hydro_unit, make_hydro_unit_state, make_line, make_ncs, make_pumping_station,
        make_stage, make_thermal, make_thermal_unit, make_thermal_unit_past_generation,
        make_thermal_unit_state,
    };
    use crate::{
        ConstraintExpression, ContractType, DeficitSegment, HydroUnit, HydroUnitInitialState,
        ThermalUnit, ThermalUnitInitialState, ThermalUnitPastGeneration, ThermalUnitSwitch,
    };
    use chrono::NaiveDateTime;
    use proptest::prelude::*;

    fn date_early() -> NaiveDate {
        NaiveDate::from_ymd_opt(2024, 1, 1).expect("valid date")
    }

    fn date_late() -> NaiveDate {
        NaiveDate::from_ymd_opt(2024, 2, 1).expect("valid date")
    }

    fn generic_constraint(id: i32) -> GenericConstraint {
        GenericConstraint {
            id: EntityId(id),
            name: format!("gc{id}"),
            description: None,
            expression: ConstraintExpression { terms: vec![] },
            slack: None,
            bound_lower: None,
            bound_upper: None,
        }
    }

    // Each operational collection mixes two distinct dates so the primary date key
    // is exercised; the bus set additionally carries a same-date pair ("Z"/"A") so
    // the id-not-name tiebreak is exercised. Declaration order is non-canonical so a
    // permutation that happens to be canonical is not the only case the property
    // sees. Cross-references resolve: bus ids {1,2,3}, hydro ids {1,2}.
    fn reference_buses() -> Vec<Bus> {
        vec![
            make_bus(BusSpec {
                id: 1,
                name: "B".to_string(),
                operational_start_date: date_late(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            }),
            make_bus(BusSpec {
                id: 2,
                name: "Z".to_string(),
                operational_start_date: date_early(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            }),
            make_bus(BusSpec {
                id: 3,
                name: "A".to_string(),
                operational_start_date: date_early(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 5000.0,
                }],
                ..Default::default()
            }),
        ]
    }

    fn reference_lines() -> Vec<Line> {
        vec![
            make_line(LineSpec {
                id: 1,
                name: "LB".to_string(),
                operational_start_date: date_late(),
                source_bus_id: 1,
                target_bus_id: 2,
                ..Default::default()
            }),
            make_line(LineSpec {
                id: 2,
                name: "LA".to_string(),
                operational_start_date: date_early(),
                source_bus_id: 2,
                target_bus_id: 3,
                ..Default::default()
            }),
        ]
    }

    fn reference_hydros() -> Vec<Hydro> {
        vec![
            make_hydro(HydroSpec {
                id: 1,
                name: "HB".to_string(),
                operational_start_date: date_late(),
                bus_id: 1,
                max_storage_hm3: 1000.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 100.0,
                penalties: super::tests::zero_penalties(),
                ..Default::default()
            }),
            make_hydro(HydroSpec {
                id: 2,
                name: "HA".to_string(),
                operational_start_date: date_early(),
                bus_id: 2,
                max_storage_hm3: 1000.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 100.0,
                penalties: super::tests::zero_penalties(),
                ..Default::default()
            }),
        ]
    }

    fn reference_thermals() -> Vec<Thermal> {
        vec![
            make_thermal(ThermalSpec {
                id: 1,
                name: "TB".to_string(),
                operational_start_date: date_late(),
                bus_id: 1,
                cost_per_mwh: 10.0,
                ..Default::default()
            }),
            make_thermal(ThermalSpec {
                id: 2,
                name: "TA".to_string(),
                operational_start_date: date_early(),
                bus_id: 3,
                cost_per_mwh: 10.0,
                ..Default::default()
            }),
        ]
    }

    fn reference_units() -> Vec<ThermalUnit> {
        [30, 10, 20]
            .into_iter()
            .map(|id| ThermalUnit {
                max_generation_mw: 50.0,
                ..make_thermal_unit(id)
            })
            .collect()
    }

    fn reference_hydro_units() -> Vec<HydroUnit> {
        [30, 10, 20]
            .into_iter()
            .map(|id| {
                make_hydro_unit(HydroUnitSpec {
                    id,
                    max_generation_mw: 50.0,
                    max_turbined_m3s: 50.0,
                    ..Default::default()
                })
            })
            .collect()
    }

    fn reference_unit_states() -> Vec<ThermalUnitInitialState> {
        [30, 10, 20]
            .into_iter()
            .map(|unit_id| {
                let state = make_thermal_unit_state(1, unit_id);
                if unit_id == 10 {
                    ThermalUnitInitialState {
                        last_switch: ThermalUnitSwitch::On,
                        switched_at: date_time("2023-12-31T00:00:00"),
                        ..state
                    }
                } else {
                    state
                }
            })
            .collect()
    }

    fn reference_hydro_unit_states() -> Vec<HydroUnitInitialState> {
        [30, 10, 20]
            .into_iter()
            .map(|unit_id| {
                make_hydro_unit_state(HydroUnitStateSpec {
                    hydro_id: 1,
                    group_id: 0,
                    unit_id,
                    ..Default::default()
                })
            })
            .collect()
    }

    fn reference_unit_windows() -> Vec<ThermalUnitPastGeneration> {
        [
            ("2023-12-31T22:30:00", "2023-12-31T23:00:00", 40.0),
            ("2023-12-31T23:00:00", "2023-12-31T23:30:00", 45.0),
            ("2023-12-31T23:30:00", "2024-01-01T00:00:00", 50.0),
        ]
        .into_iter()
        .map(|(start, end, value_mw)| {
            make_thermal_unit_past_generation(1, 10, start, end, value_mw)
        })
        .collect()
    }

    fn reference_pumping() -> Vec<PumpingStation> {
        vec![
            make_pumping_station(PumpingSpec {
                id: 1,
                name: "PB".to_string(),
                operational_start_date: date_late(),
                bus_id: 1,
                source_hydro_id: 1,
                destination_hydro_id: 2,
                max_flow_m3s: 100.0,
            }),
            make_pumping_station(PumpingSpec {
                id: 2,
                name: "PA".to_string(),
                operational_start_date: date_early(),
                bus_id: 2,
                source_hydro_id: 2,
                destination_hydro_id: 1,
                max_flow_m3s: 100.0,
            }),
        ]
    }

    fn reference_contracts() -> Vec<EnergyContract> {
        vec![
            make_contract(ContractSpec {
                id: 1,
                name: "CB".to_string(),
                operational_start_date: date_late(),
                bus_id: 1,
                contract_type: ContractType::Import,
                price_per_mwh: 100.0,
                ..Default::default()
            }),
            make_contract(ContractSpec {
                id: 2,
                name: "CA".to_string(),
                operational_start_date: date_early(),
                bus_id: 2,
                contract_type: ContractType::Export,
                price_per_mwh: 100.0,
                ..Default::default()
            }),
        ]
    }

    fn reference_ncs() -> Vec<NonControllableSource> {
        vec![
            make_ncs(NcsSpec {
                id: 1,
                name: "NB".to_string(),
                operational_start_date: date_late(),
                bus_id: 1,
                max_generation_mw: 100.0,
                ..Default::default()
            }),
            make_ncs(NcsSpec {
                id: 2,
                name: "NA".to_string(),
                operational_start_date: date_early(),
                bus_id: 3,
                max_generation_mw: 100.0,
                ..Default::default()
            }),
        ]
    }

    fn reference_stages() -> Vec<Stage> {
        vec![
            make_stage(StageSpec {
                id: 3,
                ..Default::default()
            }),
            make_stage(StageSpec {
                id: 1,
                ..Default::default()
            }),
            make_stage(StageSpec {
                id: 2,
                ..Default::default()
            }),
        ]
    }

    fn reference_generic_constraints() -> Vec<GenericConstraint> {
        vec![
            generic_constraint(30),
            generic_constraint(10),
            generic_constraint(20),
        ]
    }

    /// Canonical key the builder applies to operational entities:
    /// `(operational_start_date, id)`. Returned as owned tuples so the projected
    /// post-`build()` order can be compared against the expected order.
    trait OpKey {
        fn op_date(&self) -> NaiveDate;
        fn op_id(&self) -> i32;
    }

    macro_rules! impl_op_key {
        ($t:ty) => {
            impl OpKey for $t {
                fn op_date(&self) -> NaiveDate {
                    self.operational_start_date
                }
                fn op_id(&self) -> i32 {
                    self.id.0
                }
            }
        };
    }

    impl_op_key!(Bus);
    impl_op_key!(Line);
    impl_op_key!(Hydro);
    impl_op_key!(Thermal);
    impl_op_key!(PumpingStation);
    impl_op_key!(EnergyContract);
    impl_op_key!(NonControllableSource);

    fn project_op<T: OpKey>(entities: &[T]) -> Vec<(NaiveDate, i32)> {
        entities.iter().map(|e| (e.op_date(), e.op_id())).collect()
    }

    /// Expected canonical projection: clone the reference set and apply the SAME
    /// `(date, id)` key `build()` uses, then project. Computed, never hand-typed,
    /// so the expectation tracks the contract rather than a guessed order.
    fn expected_op<T: OpKey>(mut reference: Vec<T>) -> Vec<(NaiveDate, i32)> {
        reference.sort_by(|a, b| {
            a.op_date()
                .cmp(&b.op_date())
                .then_with(|| a.op_id().cmp(&b.op_id()))
        });
        project_op(&reference)
    }

    fn expected_stage_ids() -> Vec<i32> {
        let mut s = reference_stages();
        s.sort_by_key(|s| s.id);
        s.iter().map(|s| s.id).collect()
    }

    fn expected_unit_ids() -> Vec<i32> {
        let mut u = reference_units();
        u.sort_by_key(|u| u.id.0);
        u.iter().map(|u| u.id.0).collect()
    }

    fn expected_hydro_unit_ids() -> Vec<i32> {
        let mut u = reference_hydro_units();
        u.sort_by_key(|u| u.id.0);
        u.iter().map(|u| u.id.0).collect()
    }

    fn expected_unit_state_keys() -> Vec<(i32, i32)> {
        let mut s = reference_unit_states();
        s.sort_by_key(|s| (s.thermal_id.0, s.unit_id.0));
        s.iter().map(|s| (s.thermal_id.0, s.unit_id.0)).collect()
    }

    fn expected_hydro_unit_state_keys() -> Vec<(i32, i32, i32)> {
        let mut s = reference_hydro_unit_states();
        s.sort_by_key(|s| (s.hydro_id.0, s.group_id.0, s.unit_id.0));
        s.iter()
            .map(|s| (s.hydro_id.0, s.group_id.0, s.unit_id.0))
            .collect()
    }

    fn expected_window_keys() -> Vec<(i32, i32, NaiveDateTime)> {
        let mut w = reference_unit_windows();
        w.sort_by_key(|w| (w.thermal_id.0, w.unit_id.0, w.start));
        w.iter()
            .map(|w| (w.thermal_id.0, w.unit_id.0, w.start))
            .collect()
    }

    fn expected_gc_ids() -> Vec<i32> {
        let mut g = reference_generic_constraints();
        g.sort_by_key(|c| c.id.0);
        g.iter().map(|c| c.id.0).collect()
    }

    proptest! {
        /// Declaration-order invariance guard: `SystemBuilder::build()` canonicalizes
        /// every collection identically regardless of input order. Each parameter is
        /// an independent shuffle of a fixed valid reference set — only the ORDER is
        /// random — so each generated `System` stays valid while exercising the sort.
        #[test]
        fn build_canonical_order_invariant_under_input_permutation(
            buses in Just(reference_buses()).prop_shuffle(),
            lines in Just(reference_lines()).prop_shuffle(),
            mut hydros in Just(reference_hydros()).prop_shuffle(),
            hydro_units in Just(reference_hydro_units()).prop_shuffle(),
            mut thermals in Just(reference_thermals()).prop_shuffle(),
            units in Just(reference_units()).prop_shuffle(),
            pumping in Just(reference_pumping()).prop_shuffle(),
            contracts in Just(reference_contracts()).prop_shuffle(),
            ncs in Just(reference_ncs()).prop_shuffle(),
            stages in Just(reference_stages()).prop_shuffle(),
            gcs in Just(reference_generic_constraints()).prop_shuffle(),
            states in Just(reference_unit_states()).prop_shuffle(),
            windows in Just(reference_unit_windows()).prop_shuffle(),
            hydro_states in Just(reference_hydro_unit_states()).prop_shuffle(),
        ) {
            hydros
                .iter_mut()
                .find(|h| h.id == EntityId(1))
                .expect("reference hydros include id 1")
                .unit_groups[0]
                .units = hydro_units;
            thermals
                .iter_mut()
                .find(|t| t.id == EntityId(1))
                .expect("reference thermals include id 1")
                .units = units;
            let system = SystemBuilder::new()
                .buses(buses)
                .lines(lines)
                .hydros(hydros)
                .thermals(thermals)
                .pumping_stations(pumping)
                .contracts(contracts)
                .non_controllable_sources(ncs)
                .stages(stages)
                .generic_constraints(gcs)
                .initial_conditions(InitialConditions {
                    thermal_unit_states: states,
                    thermal_unit_past_generation: windows,
                    hydro_unit_states: hydro_states,
                    ..InitialConditions::default()
                })
                .build()
                .expect("reference system is valid");

            let expected_buses = expected_op(reference_buses());
            let expected_lines = expected_op(reference_lines());
            let expected_hydros = expected_op(reference_hydros());
            let expected_thermals = expected_op(reference_thermals());
            let expected_pumping = expected_op(reference_pumping());
            let expected_contracts = expected_op(reference_contracts());
            let expected_ncs = expected_op(reference_ncs());
            let expected_units = expected_unit_ids();
            let expected_hydro_units = expected_hydro_unit_ids();
            let expected_stages = expected_stage_ids();
            let expected_gcs = expected_gc_ids();
            let expected_states = expected_unit_state_keys();
            let expected_windows = expected_window_keys();
            let expected_hydro_states = expected_hydro_unit_state_keys();

            // Sortedness: the precomputed expectation is itself non-decreasing under
            // the canonical key, so a mistake in the expectation cannot mask a sort bug.
            prop_assert!(expected_buses.is_sorted());
            prop_assert!(expected_lines.is_sorted());
            prop_assert!(expected_hydros.is_sorted());
            prop_assert!(expected_thermals.is_sorted());
            prop_assert!(expected_pumping.is_sorted());
            prop_assert!(expected_contracts.is_sorted());
            prop_assert!(expected_ncs.is_sorted());
            prop_assert!(expected_units.is_sorted());
            prop_assert!(expected_hydro_units.is_sorted());
            prop_assert!(expected_stages.is_sorted());
            prop_assert!(expected_gcs.is_sorted());
            prop_assert!(expected_states.is_sorted());
            prop_assert!(expected_windows.is_sorted());
            prop_assert!(expected_hydro_states.is_sorted());

            prop_assert_eq!(project_op(system.buses()), expected_buses);
            prop_assert_eq!(project_op(system.lines()), expected_lines);
            prop_assert_eq!(project_op(system.hydros()), expected_hydros);
            prop_assert_eq!(project_op(system.thermals()), expected_thermals);
            prop_assert_eq!(project_op(system.pumping_stations()), expected_pumping);
            prop_assert_eq!(project_op(system.contracts()), expected_contracts);
            prop_assert_eq!(project_op(system.non_controllable_sources()), expected_ncs);
            prop_assert_eq!(
                system
                    .thermal(EntityId(1))
                    .expect("thermal 1 is built")
                    .units
                    .iter()
                    .map(|u| u.id.0)
                    .collect::<Vec<_>>(),
                expected_units
            );
            prop_assert_eq!(
                system
                    .hydro(EntityId(1))
                    .expect("hydro 1 is built")
                    .unit_groups[0]
                    .units
                    .iter()
                    .map(|u| u.id.0)
                    .collect::<Vec<_>>(),
                expected_hydro_units
            );
            prop_assert_eq!(
                system.stages().iter().map(|s| s.id).collect::<Vec<_>>(),
                expected_stages
            );
            prop_assert_eq!(
                system.generic_constraints().iter().map(|c| c.id.0).collect::<Vec<_>>(),
                expected_gcs
            );
            prop_assert_eq!(
                system
                    .initial_conditions()
                    .thermal_unit_states
                    .iter()
                    .map(|s| (s.thermal_id.0, s.unit_id.0))
                    .collect::<Vec<_>>(),
                expected_states
            );
            prop_assert_eq!(
                system
                    .initial_conditions()
                    .thermal_unit_past_generation
                    .iter()
                    .map(|w| (w.thermal_id.0, w.unit_id.0, w.start))
                    .collect::<Vec<_>>(),
                expected_windows
            );
            prop_assert_eq!(
                system
                    .initial_conditions()
                    .hydro_unit_states
                    .iter()
                    .map(|s| (s.hydro_id.0, s.group_id.0, s.unit_id.0))
                    .collect::<Vec<_>>(),
                expected_hydro_states
            );
        }
    }
}
