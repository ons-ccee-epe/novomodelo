//! Test-only entity fixture builders shared across this crate's unit and
//! integration tests, and reachable from downstream crates via the
//! `test-support` feature. Compiles only under `cfg(test)` or that feature;
//! must never be enabled in a production build.
//!
//! Every entity gets a `<Entity>Spec` + `Default` + `make_<entity>` triple: a
//! spec value overrides only the fields a fixture cares about, so a call site
//! that needs nothing unusual writes `make_bus(BusSpec { id: 1, ..Default::default() })`.
//! Each `make_<entity>` destructures its spec with no `..`, so a spec that gains
//! a field is a compile error inside `make_<entity>` until that field is routed
//! to the entity — no field is silently dropped between the spec and the entity.
//!
//! Thermal units and their initial states are built by defaulted constructors
//! overridden with struct-update syntax.

use chrono::{Months, NaiveDate, NaiveDateTime};

use crate::scenario::AnnualComponent;
use crate::{
    Block, BlockMode, Bus, ContractType, DeficitSegment, EnergyContract, EntityId, Hydro,
    HydroGenerationModel, HydroPenalties, HydroTurbineType, HydroUnit, HydroUnitGroup,
    HydroUnitInitialState, HydroUnitStatus, InflowModel, Line, NoiseMethod, NonControllableSource,
    PowerTrajectory, PumpingStation, ScenarioSourceConfig, SeasonCycleType, SeasonDefinition,
    SeasonMap, Stage, StageRiskConfig, StageStateConfig, TailraceFlow, Thermal, ThermalUnit,
    ThermalUnitInitialState, ThermalUnitPastGeneration, ThermalUnitSwitch,
};

/// The `NaiveDate` for a calendar-valid `(year, month, day)` triple.
///
/// # Panics
///
/// Never for the literal triples the builders below pass.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: every call site below passes a calendar-valid literal triple, so
// `from_ymd_opt` cannot return `None`.
pub fn date(year: i32, month: u32, day: u32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, month, day).expect("caller passes a calendar-valid triple")
}

/// The `NaiveDateTime` for an ISO-8601 literal with seconds, e.g. `2026-04-01T06:00:00`.
///
/// # Panics
///
/// Never for the literals the fixtures pass.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: every call site passes a literal in the seconds-bearing ISO-8601 form, so
// `FromStr` cannot fail.
pub fn date_time(text: &str) -> NaiveDateTime {
    text.parse()
        .expect("caller passes a seconds-bearing ISO-8601 literal")
}

/// Compares two `f64` values by their IEEE-754 bit pattern, so `NaN == NaN`
/// and `+0.0 != -0.0`.
#[must_use]
pub fn f64_bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

/// Compares two `Option<f64>` values by IEEE-754 bit pattern when both are
/// `Some`, so `NaN == NaN` and `+0.0 != -0.0`; `None` equals only `None`.
#[must_use]
pub fn opt_f64_bits_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => f64_bits_eq(x, y),
        _ => false,
    }
}

/// Fixture fields for [`make_bus`].
#[derive(Debug, Clone)]
pub struct BusSpec {
    /// Bus identifier.
    pub id: i32,
    /// Bus name.
    pub name: String,
    /// Date the bus enters service.
    pub operational_start_date: NaiveDate,
    /// Deficit cost segments, ordered by ascending cost.
    pub deficit_segments: Vec<DeficitSegment>,
    /// Cost per `MWh` for surplus generation absorption.
    pub excess_cost: f64,
}

impl Default for BusSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            deficit_segments: Vec::new(),
            excess_cost: 0.0,
        }
    }
}

/// Build a [`Bus`] from `spec`.
#[must_use]
pub fn make_bus(
    BusSpec {
        id,
        name,
        operational_start_date,
        deficit_segments,
        excess_cost,
    }: BusSpec,
) -> Bus {
    Bus {
        id: EntityId(id),
        name,
        operational_start_date,
        deficit_segments,
        excess_cost,
    }
}

/// Fixture fields for [`make_line`].
#[derive(Debug, Clone)]
pub struct LineSpec {
    /// Line identifier.
    pub id: i32,
    /// Line name.
    pub name: String,
    /// Date the line enters service.
    pub operational_start_date: NaiveDate,
    /// Source bus for direct flow direction.
    pub source_bus_id: i32,
    /// Target bus for direct flow direction.
    pub target_bus_id: i32,
    /// Maximum flow from source to target.
    pub direct_capacity_mw: f64,
    /// Maximum flow from target to source.
    pub reverse_capacity_mw: f64,
}

impl Default for LineSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            source_bus_id: 0,
            target_bus_id: 1,
            direct_capacity_mw: 100.0,
            reverse_capacity_mw: 100.0,
        }
    }
}

/// Build a [`Line`] from `spec`.
#[must_use]
pub fn make_line(
    LineSpec {
        id,
        name,
        operational_start_date,
        source_bus_id,
        target_bus_id,
        direct_capacity_mw,
        reverse_capacity_mw,
    }: LineSpec,
) -> Line {
    Line {
        id: EntityId(id),
        name,
        operational_start_date,
        source_bus_id: EntityId(source_bus_id),
        target_bus_id: EntityId(target_bus_id),
        entry_stage_id: None,
        exit_stage_id: None,
        direct_capacity_mw,
        reverse_capacity_mw,
        losses_percent: 0.0,
        exchange_cost: 0.0,
    }
}

/// Where a hydro fixture's implicit unit group is declared — the three states
/// [`Hydro::declare_mirror_unit_group`] callers across this crate use. Not
/// `Option<EntityId>`: that type cannot distinguish "mirror my own bus" from
/// "mirror entity 0".
#[derive(Debug, Clone, Copy, Default)]
pub enum MirrorUnitGroup {
    /// Declared on [`HydroSpec::bus_id`].
    #[default]
    OwnBus,
    /// Declared on a bus independent of [`HydroSpec::bus_id`].
    FixedBus(i32),
    /// No group is declared; `unit_groups` stays empty.
    None,
}

/// Fixture fields for [`make_hydro`].
#[derive(Debug, Clone)]
pub struct HydroSpec {
    /// Hydro plant identifier.
    pub id: i32,
    /// Plant name.
    pub name: String,
    /// Date the plant enters service.
    pub operational_start_date: NaiveDate,
    /// Bus [`MirrorUnitGroup::OwnBus`] mirrors the plant onto.
    pub bus_id: i32,
    /// Downstream cascade plant; `None` = run-of-river or final plant.
    pub downstream_id: Option<i32>,
    /// Minimum turbined flow.
    pub min_turbined_m3s: f64,
    /// Declared maximum turbined flow.
    pub max_turbined_m3s: f64,
    /// Minimum electrical generation.
    pub min_generation_mw: f64,
    /// Maximum electrical generation (installed capacity).
    pub max_generation_mw: f64,
    /// Maximum operational storage (flood control level).
    pub max_storage_hm3: f64,
    /// Resolved entity-level penalty costs.
    pub penalties: HydroPenalties,
    /// Flow that drives the tailrace level.
    pub tailrace_flow: TailraceFlow,
    /// Which unit group, if any, is declared on construction.
    pub mirror_unit_group: MirrorUnitGroup,
}

impl Default for HydroSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            bus_id: 0,
            downstream_id: None,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 1.0,
            min_generation_mw: 0.0,
            max_generation_mw: 1.0,
            max_storage_hm3: 1.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            tailrace_flow: TailraceFlow::default(),
            mirror_unit_group: MirrorUnitGroup::OwnBus,
        }
    }
}

/// Build a [`Hydro`] from `spec`.
#[must_use]
pub fn make_hydro(
    HydroSpec {
        id,
        name,
        operational_start_date,
        bus_id,
        downstream_id,
        min_turbined_m3s,
        max_turbined_m3s,
        min_generation_mw,
        max_generation_mw,
        max_storage_hm3,
        penalties,
        tailrace_flow,
        mirror_unit_group,
    }: HydroSpec,
) -> Hydro {
    let mut hydro = Hydro {
        id: EntityId(id),
        name,
        operational_start_date,
        downstream_id: downstream_id.map(EntityId),
        travel_time_hours: None,
        entry_stage_id: None,
        exit_stage_id: None,
        min_storage_hm3: 0.0,
        max_storage_hm3,
        min_outflow_m3s: 0.0,
        max_outflow_m3s: None,
        min_spillage_m3s: None,
        max_spillage_m3s: None,
        generation_model: HydroGenerationModel::ConstantProductivity,
        min_turbined_m3s,
        max_turbined_m3s,
        specific_productivity_mw_per_m3s_per_m: None,
        min_generation_mw,
        max_generation_mw,
        unit_groups: Vec::new(),
        tailrace: None,
        hydraulic_losses: None,
        efficiency: None,
        evaporation_coefficients_mm: None,
        evaporation_reference_volumes_hm3: None,
        diversion: None,
        filling: None,
        penalties,
        tailrace_flow,
    };
    match mirror_unit_group {
        MirrorUnitGroup::OwnBus => hydro.declare_mirror_unit_group(EntityId(bus_id)),
        MirrorUnitGroup::FixedBus(fixed_bus_id) => {
            hydro.declare_mirror_unit_group(EntityId(fixed_bus_id));
        }
        MirrorUnitGroup::None => {}
    }
    hydro
}

/// Fixture fields for [`make_thermal`].
#[derive(Debug, Clone)]
pub struct ThermalSpec {
    /// Thermal plant identifier.
    pub id: i32,
    /// Plant name.
    pub name: String,
    /// Date the plant enters service.
    pub operational_start_date: NaiveDate,
    /// Bus receiving this plant's generation.
    pub bus_id: i32,
    /// Marginal cost of generation.
    pub cost_per_mwh: f64,
    /// Minimum electrical generation (minimum stable load).
    pub min_generation_mw: f64,
    /// Maximum electrical generation (installed capacity).
    pub max_generation_mw: f64,
    /// Generating units owned by the plant.
    pub units: Vec<ThermalUnit>,
}

impl Default for ThermalSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            bus_id: 0,
            cost_per_mwh: 50.0,
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            units: Vec::new(),
        }
    }
}

/// Build a [`Thermal`] from `spec`.
#[must_use]
pub fn make_thermal(
    ThermalSpec {
        id,
        name,
        operational_start_date,
        bus_id,
        cost_per_mwh,
        min_generation_mw,
        max_generation_mw,
        units,
    }: ThermalSpec,
) -> Thermal {
    Thermal {
        id: EntityId(id),
        name,
        operational_start_date,
        bus_id: EntityId(bus_id),
        entry_stage_id: None,
        exit_stage_id: None,
        cost_per_mwh,
        min_generation_mw,
        max_generation_mw,
        anticipated_config: None,
        units,
    }
}

/// Build a [`ThermalUnit`] with default operating limits.
#[must_use]
pub fn make_thermal_unit(id: i32) -> ThermalUnit {
    ThermalUnit {
        id: EntityId(id),
        name: String::new(),
        min_generation_mw: 30.0,
        max_generation_mw: 100.0,
        min_up_time_hours: 0.0,
        min_down_time_hours: 0.0,
        startup_trajectory: PowerTrajectory {
            step_hours: 0.5,
            levels_mw: Vec::new(),
        },
        shutdown_trajectory: PowerTrajectory {
            step_hours: 0.5,
            levels_mw: Vec::new(),
        },
    }
}

/// Build a [`ThermalUnitInitialState`] switched off at `2020-01-01T00:00:00`.
#[must_use]
pub fn make_thermal_unit_state(thermal_id: i32, unit_id: i32) -> ThermalUnitInitialState {
    ThermalUnitInitialState {
        thermal_id: EntityId(thermal_id),
        unit_id: EntityId(unit_id),
        last_switch: ThermalUnitSwitch::Off,
        switched_at: date_time("2020-01-01T00:00:00"),
    }
}

/// Build a [`ThermalUnitPastGeneration`] window from ISO-8601 literals with seconds.
#[must_use]
pub fn make_thermal_unit_past_generation(
    thermal_id: i32,
    unit_id: i32,
    start: &str,
    end: &str,
    value_mw: f64,
) -> ThermalUnitPastGeneration {
    ThermalUnitPastGeneration {
        thermal_id: EntityId(thermal_id),
        unit_id: EntityId(unit_id),
        start: date_time(start),
        end: date_time(end),
        value_mw,
    }
}

/// Fixture fields for [`make_ncs`].
#[derive(Debug, Clone)]
pub struct NcsSpec {
    /// Source identifier.
    pub id: i32,
    /// Source name.
    pub name: String,
    /// Date the source enters service.
    pub operational_start_date: NaiveDate,
    /// Bus receiving this source's generation.
    pub bus_id: i32,
    /// Maximum generation (installed capacity).
    pub max_generation_mw: f64,
    /// Resolved cost per `MWh` of curtailed generation.
    pub curtailment_cost: f64,
}

impl Default for NcsSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            bus_id: 0,
            max_generation_mw: 50.0,
            curtailment_cost: 0.0,
        }
    }
}

/// Build a [`NonControllableSource`] from `spec`.
#[must_use]
pub fn make_ncs(
    NcsSpec {
        id,
        name,
        operational_start_date,
        bus_id,
        max_generation_mw,
        curtailment_cost,
    }: NcsSpec,
) -> NonControllableSource {
    NonControllableSource {
        id: EntityId(id),
        name,
        operational_start_date,
        bus_id: EntityId(bus_id),
        entry_stage_id: None,
        exit_stage_id: None,
        max_generation_mw,
        allow_curtailment: true,
        curtailment_cost,
    }
}

/// Fixture fields for [`make_contract`].
#[derive(Debug, Clone)]
pub struct ContractSpec {
    /// Contract identifier.
    pub id: i32,
    /// Contract name.
    pub name: String,
    /// Date the contract enters service.
    pub operational_start_date: NaiveDate,
    /// Bus at which the contracted power is injected or withdrawn.
    pub bus_id: i32,
    /// Direction of energy flow for this contract.
    pub contract_type: ContractType,
    /// Contract price per `MWh`.
    pub price_per_mwh: f64,
    /// Maximum contracted power.
    pub max_mw: f64,
}

impl Default for ContractSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            bus_id: 0,
            contract_type: ContractType::Import,
            price_per_mwh: 0.0,
            max_mw: 100.0,
        }
    }
}

/// Build an [`EnergyContract`] from `spec`.
#[must_use]
pub fn make_contract(
    ContractSpec {
        id,
        name,
        operational_start_date,
        bus_id,
        contract_type,
        price_per_mwh,
        max_mw,
    }: ContractSpec,
) -> EnergyContract {
    EnergyContract {
        id: EntityId(id),
        name,
        operational_start_date,
        bus_id: EntityId(bus_id),
        contract_type,
        entry_stage_id: None,
        exit_stage_id: None,
        price_per_mwh,
        min_mw: 0.0,
        max_mw,
    }
}

/// Fixture fields for [`make_pumping_station`].
#[derive(Debug, Clone)]
pub struct PumpingSpec {
    /// Pumping station identifier.
    pub id: i32,
    /// Pumping station name.
    pub name: String,
    /// Date the station enters service.
    pub operational_start_date: NaiveDate,
    /// Bus from which electrical power is consumed.
    pub bus_id: i32,
    /// Hydro plant from whose reservoir water is extracted.
    pub source_hydro_id: i32,
    /// Hydro plant into whose reservoir water is injected.
    pub destination_hydro_id: i32,
    /// Maximum pumped flow (installed pump capacity).
    pub max_flow_m3s: f64,
}

impl Default for PumpingSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            operational_start_date: date(2024, 1, 1),
            bus_id: 0,
            source_hydro_id: 0,
            destination_hydro_id: 1,
            max_flow_m3s: 10.0,
        }
    }
}

/// Build a [`PumpingStation`] from `spec`.
#[must_use]
pub fn make_pumping_station(
    PumpingSpec {
        id,
        name,
        operational_start_date,
        bus_id,
        source_hydro_id,
        destination_hydro_id,
        max_flow_m3s,
    }: PumpingSpec,
) -> PumpingStation {
    PumpingStation {
        id: EntityId(id),
        name,
        operational_start_date,
        bus_id: EntityId(bus_id),
        source_hydro_id: EntityId(source_hydro_id),
        destination_hydro_id: EntityId(destination_hydro_id),
        entry_stage_id: None,
        exit_stage_id: None,
        consumption_mw_per_m3s: 0.5,
        min_flow_m3s: 0.0,
        max_flow_m3s,
    }
}

/// Fixture fields for [`make_hydro_unit`].
#[derive(Debug, Clone)]
pub struct HydroUnitSpec {
    /// Unit identifier, unique within the owning group.
    pub id: i32,
    /// Unit name.
    pub name: String,
    /// Minimum generation.
    pub min_generation_mw: f64,
    /// Maximum generation.
    pub max_generation_mw: f64,
    /// Minimum turbined flow.
    pub min_turbined_m3s: f64,
    /// Maximum turbined flow.
    pub max_turbined_m3s: f64,
    /// Turbine type.
    pub turbine_type: HydroTurbineType,
    /// Minimum time on before a switch-off.
    pub min_up_time_hours: f64,
    /// Minimum time off before a switch-on.
    pub min_down_time_hours: f64,
}

impl Default for HydroUnitSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            min_generation_mw: 0.0,
            max_generation_mw: 1.0,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 1.0,
            turbine_type: HydroTurbineType::Francis,
            min_up_time_hours: 0.0,
            min_down_time_hours: 0.0,
        }
    }
}

/// Build a [`HydroUnit`] from `spec`.
#[must_use]
pub fn make_hydro_unit(
    HydroUnitSpec {
        id,
        name,
        min_generation_mw,
        max_generation_mw,
        min_turbined_m3s,
        max_turbined_m3s,
        turbine_type,
        min_up_time_hours,
        min_down_time_hours,
    }: HydroUnitSpec,
) -> HydroUnit {
    HydroUnit {
        id: EntityId(id),
        name,
        min_generation_mw,
        max_generation_mw,
        min_turbined_m3s,
        max_turbined_m3s,
        turbine_type,
        min_up_time_hours,
        min_down_time_hours,
    }
}

/// Fixture fields for [`make_unit_group`].
#[derive(Debug, Clone)]
pub struct UnitGroupSpec {
    /// Group identifier, unique within the owning plant.
    pub id: i32,
    /// Group name.
    pub name: String,
    /// Bus to which this group's generation is injected.
    pub bus_id: i32,
    /// Minimum electrical generation.
    pub min_generation_mw: f64,
    /// Maximum electrical generation.
    pub max_generation_mw: f64,
    /// Minimum turbined flow.
    pub min_turbined_m3s: f64,
    /// Maximum turbined flow.
    pub max_turbined_m3s: f64,
    /// Generating units of the group.
    pub units: Vec<HydroUnit>,
}

impl Default for UnitGroupSpec {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            bus_id: 0,
            min_generation_mw: 0.0,
            max_generation_mw: 1.0,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 1.0,
            units: Vec::new(),
        }
    }
}

/// Build a [`HydroUnitGroup`] from `spec`.
#[must_use]
pub fn make_unit_group(
    UnitGroupSpec {
        id,
        name,
        bus_id,
        min_generation_mw,
        max_generation_mw,
        min_turbined_m3s,
        max_turbined_m3s,
        units,
    }: UnitGroupSpec,
) -> HydroUnitGroup {
    HydroUnitGroup {
        id: EntityId(id),
        name,
        bus_id: EntityId(bus_id),
        min_generation_mw,
        max_generation_mw,
        min_turbined_m3s,
        max_turbined_m3s,
        units,
    }
}

/// Fixture fields for [`make_hydro_unit_state`].
#[derive(Debug, Clone)]
pub struct HydroUnitStateSpec {
    /// Owning plant identifier.
    pub hydro_id: i32,
    /// Group identifier, unique within the plant.
    pub group_id: i32,
    /// Unit identifier, unique within the group.
    pub unit_id: i32,
    /// Operating status before the study start.
    pub status: HydroUnitStatus,
    /// Hours in the current status.
    pub time_in_state_hours: f64,
    /// Average generation before the study start.
    pub previous_generation_mw: f64,
    /// Average turbined flow before the study start.
    pub previous_turbined_m3s: f64,
}

impl Default for HydroUnitStateSpec {
    fn default() -> Self {
        Self {
            hydro_id: 0,
            group_id: 0,
            unit_id: 0,
            status: HydroUnitStatus::Off,
            time_in_state_hours: 0.0,
            previous_generation_mw: 0.0,
            previous_turbined_m3s: 0.0,
        }
    }
}

/// Build a [`HydroUnitInitialState`] from `spec`.
#[must_use]
pub fn make_hydro_unit_state(
    HydroUnitStateSpec {
        hydro_id,
        group_id,
        unit_id,
        status,
        time_in_state_hours,
        previous_generation_mw,
        previous_turbined_m3s,
    }: HydroUnitStateSpec,
) -> HydroUnitInitialState {
    HydroUnitInitialState {
        hydro_id: EntityId(hydro_id),
        group_id: EntityId(group_id),
        unit_id: EntityId(unit_id),
        status,
        time_in_state_hours,
        previous_generation_mw,
        previous_turbined_m3s,
    }
}

/// Fixture fields for [`make_stage`].
#[derive(Debug, Clone)]
pub struct StageSpec {
    /// Stage identifier.
    pub id: i32,
    /// Positional index. `None` derives it from `id` — the behaviour every
    /// fixture with contiguous non-negative stage ids wants.
    pub index: Option<usize>,
    /// Stage start date (inclusive).
    pub start_date: NaiveDate,
    /// Stage end date (exclusive).
    pub end_date: NaiveDate,
    /// Season index; `None` for stages without seasonal structure.
    pub season_id: Option<usize>,
    /// Load blocks, sorted by index.
    pub blocks: Vec<Block>,
    /// Scenario source configuration (branching factor and noise method).
    pub scenario_config: ScenarioSourceConfig,
}

impl Default for StageSpec {
    fn default() -> Self {
        Self {
            id: 0,
            index: None,
            start_date: date(2024, 1, 1),
            end_date: date(2024, 2, 1),
            season_id: None,
            blocks: single_block("B0", 744.0),
            scenario_config: ScenarioSourceConfig {
                branching_factor: 1,
                noise_method: NoiseMethod::Saa,
            },
        }
    }
}

/// Build a [`Stage`] from `spec`.
#[must_use]
pub fn make_stage(
    StageSpec {
        id,
        index,
        start_date,
        end_date,
        season_id,
        blocks,
        scenario_config,
    }: StageSpec,
) -> Stage {
    Stage {
        index: index.unwrap_or_else(|| usize::try_from(id.max(0)).unwrap_or(0)),
        id,
        start_date,
        end_date,
        season_id,
        blocks,
        block_mode: BlockMode::Parallel,
        state_config: StageStateConfig {
            storage: true,
            inflow_lags: false,
        },
        risk_config: StageRiskConfig::Expectation,
        scenario_config,
    }
}

/// A one-block vector — the shape nearly every single-block stage fixture
/// needs — with `index` 0.
#[must_use]
pub fn single_block(name: &str, duration_hours: f64) -> Vec<Block> {
    vec![Block {
        index: 0,
        name: name.to_string(),
        duration_hours,
    }]
}

/// Which of the three live monthly-season label spellings
/// [`monthly_season_map`] produces.
#[derive(Debug, Clone, Copy)]
pub enum MonthlyLabels {
    /// `Month1`..`Month12`.
    OneBased,
    /// `Month0`..`Month11`.
    ZeroBased,
    /// `Month01`..`Month12`.
    ZeroPadded,
}

/// A monthly [`SeasonMap`] (12 seasons, `id` 0..11, `month_start` 1..12,
/// [`SeasonCycleType::Monthly`]), labelled per `labels`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
// Rationale: `i` is bounded to 0..12 by the loop range, so the cast to
// `u32` cannot truncate.
pub fn monthly_season_map(labels: MonthlyLabels) -> SeasonMap {
    let seasons: Vec<SeasonDefinition> = (0_usize..12)
        .map(|i| SeasonDefinition {
            id: i,
            label: match labels {
                MonthlyLabels::OneBased => format!("Month{}", i + 1),
                MonthlyLabels::ZeroBased => format!("Month{i}"),
                MonthlyLabels::ZeroPadded => format!("Month{:02}", i + 1),
            },
            month_start: (i as u32) + 1,
            day_start: None,
            month_end: None,
            day_end: None,
        })
        .collect();
    SeasonMap {
        cycle_type: SeasonCycleType::Monthly,
        seasons,
    }
}

/// A quarterly [`SeasonMap`] (`Q1`..`Q4`, [`SeasonCycleType::Custom`]).
#[must_use]
pub fn quarterly_season_map() -> SeasonMap {
    SeasonMap {
        cycle_type: SeasonCycleType::Custom,
        seasons: vec![
            SeasonDefinition {
                id: 0,
                label: "Q1".to_string(),
                month_start: 1,
                day_start: Some(1),
                month_end: Some(3),
                day_end: Some(31),
            },
            SeasonDefinition {
                id: 1,
                label: "Q2".to_string(),
                month_start: 4,
                day_start: Some(1),
                month_end: Some(6),
                day_end: Some(30),
            },
            SeasonDefinition {
                id: 2,
                label: "Q3".to_string(),
                month_start: 7,
                day_start: Some(1),
                month_end: Some(9),
                day_end: Some(30),
            },
            SeasonDefinition {
                id: 3,
                label: "Q4".to_string(),
                month_start: 10,
                day_start: Some(1),
                month_end: Some(12),
                day_end: Some(31),
            },
        ],
    }
}

/// A sparse-id ring [`SeasonMap`] (`Custom`): ids `0` Jan, `1` Feb, `2` Mar,
/// `12` Apr-Jun, `13` Jul-Sep.
#[must_use]
pub fn sparse_ring_season_map() -> SeasonMap {
    let def = |id: usize, month_start: u32, month_end: Option<u32>| SeasonDefinition {
        id,
        label: format!("S{id}"),
        month_start,
        day_start: None,
        month_end,
        day_end: None,
    };
    SeasonMap {
        cycle_type: SeasonCycleType::Custom,
        seasons: vec![
            def(0, 1, None),
            def(1, 2, None),
            def(2, 3, None),
            def(12, 4, Some(6)),
            def(13, 7, Some(9)),
        ],
    }
}

/// D30's layered `Custom` [`SeasonMap`]: months 0–11, then Q3 = 12, Q4 = 13, Q1 = 14, Q2 = 15.
#[must_use]
pub fn monthly_quarterly_season_map() -> SeasonMap {
    const MONTHS: [(&str, u32); 12] = [
        ("January", 31),
        ("February", 28),
        ("March", 31),
        ("April", 30),
        ("May", 31),
        ("June", 30),
        ("July", 31),
        ("August", 31),
        ("September", 30),
        ("October", 31),
        ("November", 30),
        ("December", 31),
    ];
    let def =
        |id: usize, label: &str, month_start: u32, month_end: u32, day_end: u32| SeasonDefinition {
            id,
            label: label.to_string(),
            month_start,
            day_start: Some(1),
            month_end: Some(month_end),
            day_end: Some(day_end),
        };
    let months = MONTHS
        .into_iter()
        .zip(1_u32..)
        .enumerate()
        .map(|(id, ((label, day_end), month))| def(id, label, month, month, day_end));
    let quarters = [
        def(12, "Q3", 7, 9, 30),
        def(13, "Q4", 10, 12, 31),
        def(14, "Q1", 1, 3, 31),
        def(15, "Q2", 4, 6, 30),
    ];
    SeasonMap {
        cycle_type: SeasonCycleType::Custom,
        seasons: months.chain(quarters).collect(),
    }
}

/// A weekly [`SeasonMap`] (52 seasons, `Week1`..`Week52`,
/// [`SeasonCycleType::Weekly`]).
#[must_use]
pub fn weekly_season_map() -> SeasonMap {
    let seasons: Vec<SeasonDefinition> = (0..52u32)
        .map(|i| SeasonDefinition {
            id: i as usize,
            label: format!("Week{}", i + 1),
            month_start: 1,
            day_start: None,
            month_end: None,
            day_end: None,
        })
        .collect();
    SeasonMap {
        cycle_type: SeasonCycleType::Weekly,
        seasons,
    }
}

/// `(start, end, season id)` of the 22 stages of a calendar that opens with five weeks from
/// 2026-05-30 naming June (season 5) and one stage from 2026-07-04 to 2026-08-01 naming July, then
/// runs on calendar months from 2026-08 through 2027-11 naming their own seasons: June 2027 is
/// stage 16.
///
/// # Panics
///
/// Never; every date is a literal or the first of a month of 2026 or 2027.
#[must_use]
#[allow(clippy::expect_used)]
// Rationale: the dates are valid by construction, so no call below can return `None` or `Err`.
pub fn weeks_naming_june_then_months() -> Vec<(NaiveDate, NaiveDate, usize)> {
    let week_starts = [
        date(2026, 5, 30),
        date(2026, 6, 6),
        date(2026, 6, 13),
        date(2026, 6, 20),
        date(2026, 6, 27),
        date(2026, 7, 4),
    ];
    let weeks = week_starts
        .windows(2)
        .map(|week| (week[0], week[1], 5_usize));
    let july = std::iter::once((date(2026, 7, 4), date(2026, 8, 1), 6_usize));
    let months = (2026..=2027)
        .flat_map(|year| (1..=12_u32).map(move |month| (year, month)))
        .filter(|year_month| ((2026, 8)..=(2027, 11)).contains(year_month))
        .map(|(year, month)| {
            let start = date(year, month, 1);
            let end = start
                .checked_add_months(Months::new(1))
                .expect("a month after a date of 2027");
            (
                start,
                end,
                usize::try_from(month - 1).expect("a month index"),
            )
        });
    weeks.chain(july).chain(months).collect()
}

/// Fixture fields for [`make_inflow_model`].
#[derive(Debug, Clone)]
pub struct InflowModelSpec {
    /// Hydro plant this model belongs to.
    pub hydro_id: i32,
    /// Declared study-stage id this model applies to.
    pub stage_id: i32,
    /// Seasonal mean inflow in m³/s.
    pub mean_m3s: f64,
    /// Seasonal standard deviation in m³/s.
    pub std_m3s: f64,
    /// AR lag coefficients, standardized by seasonal std.
    pub ar_coefficients: Vec<f64>,
    /// Ratio of residual standard deviation to seasonal standard deviation.
    pub residual_std_ratio: f64,
    /// Optional annual component; `None` selects the classical PAR(p) model.
    pub annual: Option<AnnualComponent>,
}

impl Default for InflowModelSpec {
    fn default() -> Self {
        Self {
            hydro_id: 0,
            stage_id: 0,
            mean_m3s: 100.0,
            std_m3s: 30.0,
            ar_coefficients: Vec::new(),
            residual_std_ratio: 1.0,
            annual: None,
        }
    }
}

/// Build an [`InflowModel`] from `spec`.
#[must_use]
pub fn make_inflow_model(
    InflowModelSpec {
        hydro_id,
        stage_id,
        mean_m3s,
        std_m3s,
        ar_coefficients,
        residual_std_ratio,
        annual,
    }: InflowModelSpec,
) -> InflowModel {
    InflowModel {
        hydro_id: EntityId(hydro_id),
        stage_id,
        mean_m3s,
        std_m3s,
        ar_coefficients,
        residual_std_ratio,
        annual,
    }
}

/// Approximate `erf(x)` using the Horner-form rational approximation
/// (Abramowitz & Stegun 7.1.26, max error 1.5e-7).
#[must_use]
pub fn approx_erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// The standard normal CDF, via [`approx_erf`].
#[must_use]
pub fn norm_cdf(z: f64) -> f64 {
    0.5 * (1.0 + approx_erf(z / std::f64::consts::SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_hydro_mirror_unit_group_has_three_states() {
        let own_bus = make_hydro(HydroSpec {
            id: 1,
            bus_id: 7,
            ..Default::default()
        });
        assert_eq!(own_bus.unit_groups.len(), 1);
        assert_eq!(own_bus.unit_groups[0].bus_id, EntityId(7));

        let none = make_hydro(HydroSpec {
            id: 2,
            mirror_unit_group: MirrorUnitGroup::None,
            ..Default::default()
        });
        assert!(none.unit_groups.is_empty());

        let fixed = make_hydro(HydroSpec {
            id: 3,
            bus_id: 7,
            mirror_unit_group: MirrorUnitGroup::FixedBus(42),
            ..Default::default()
        });
        assert_eq!(fixed.unit_groups.len(), 1);
        assert_eq!(fixed.unit_groups[0].bus_id, EntityId(42));
    }

    #[test]
    fn make_stage_index_and_dates_are_axes() {
        let derived = make_stage(StageSpec {
            id: 5,
            ..Default::default()
        });
        assert_eq!(derived.index, 5);
        assert_eq!(derived.start_date, date(2024, 1, 1));
        assert_eq!(derived.end_date, date(2024, 2, 1));

        let negative_id = make_stage(StageSpec {
            id: -1,
            ..Default::default()
        });
        assert_eq!(negative_id.index, 0);

        let overridden = make_stage(StageSpec {
            id: 5,
            index: Some(1),
            start_date: date(2020, 3, 1),
            end_date: date(2020, 4, 1),
            ..Default::default()
        });
        assert_eq!(overridden.index, 1);
        assert_eq!(overridden.start_date, date(2020, 3, 1));
        assert_eq!(overridden.end_date, date(2020, 4, 1));
    }

    #[test]
    fn make_inflow_model_routes_every_field() {
        let model = make_inflow_model(InflowModelSpec {
            hydro_id: 7,
            stage_id: 3,
            mean_m3s: 250.5,
            std_m3s: 41.25,
            ar_coefficients: vec![0.4, -0.1],
            residual_std_ratio: 0.8,
            annual: Some(AnnualComponent {
                coefficient: 0.15,
                mean_m3s: 210.0,
                std_m3s: 12.5,
            }),
        });
        assert_eq!(model.hydro_id, EntityId(7));
        assert_eq!(model.stage_id, 3);
        assert!(f64_bits_eq(model.mean_m3s, 250.5));
        assert!(f64_bits_eq(model.std_m3s, 41.25));
        assert_eq!(model.ar_coefficients.len(), 2);
        assert!(f64_bits_eq(model.ar_coefficients[0], 0.4));
        assert!(f64_bits_eq(model.ar_coefficients[1], -0.1));
        assert!(f64_bits_eq(model.residual_std_ratio, 0.8));
        let annual = model.annual.expect("annual component is routed");
        assert!(f64_bits_eq(annual.coefficient, 0.15));
        assert!(f64_bits_eq(annual.mean_m3s, 210.0));
        assert!(f64_bits_eq(annual.std_m3s, 12.5));
    }

    #[test]
    fn monthly_season_map_labels_follow_variant() {
        for (labels, first) in [
            (MonthlyLabels::OneBased, "Month1"),
            (MonthlyLabels::ZeroBased, "Month0"),
            (MonthlyLabels::ZeroPadded, "Month01"),
        ] {
            let map = monthly_season_map(labels);
            assert_eq!(map.seasons.len(), 12);
            assert_eq!(map.seasons[0].label, first);
        }
    }

    #[test]
    fn approx_erf_and_norm_cdf_match_known_values() {
        assert!((norm_cdf(0.0) - 0.5).abs() < 1e-8);
        assert!(approx_erf(0.0).abs() < 1e-8);
        assert!((norm_cdf(1.96) - 0.975).abs() < 1e-4);
        assert!((approx_erf(-0.7) + approx_erf(0.7)).abs() < 1e-12);
    }
}
