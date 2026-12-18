//! `hydro_inflow` equals the water balance's inflow side: each upstream
//! release is weighted by the share the downstream balance row credits to
//! this block, and the maturing transit bucket enters as a rate. Checked
//! without travel time (every share is `1.0`), with travel time on a
//! parallel stage, and with travel time on a chronological stage. It also
//! covers the water an upstream plant that is not yet built passes straight
//! through, the transit water still maturing toward an upstream plant that has
//! retired, a travel time longer than one stage, and a plant with several
//! cells.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]

use std::collections::HashMap;

use chrono::{Duration, NaiveDate};
use novomodelo_core::entities::hydro::HydroGenerationModel;
use novomodelo_core::scenario::InflowModel;
use novomodelo_core::temporal::{
    Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig, StageStateConfig,
};
use novomodelo_core::{
    BlockBoundsCountsSpec, Bus, ConstraintExpression, DeficitSegment, DiversionChannel, EntityId,
    GenericConstraint, HydroStorage, InitialConditions, LinearTerm, ResolvedBlockBounds,
    ResolvedBounds, ResolvedGenericConstraintBounds, System, SystemBuilder, VariableRef,
};
use novomodelo_io::config::{
    Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig, InflowNonNegativityMethod,
    InflowResidualConfig, ModelingConfig, PolicyConfig, RowSelectionConfig,
    SimulationConfig as IoSimulationConfig, SimulationSelection, StoppingMode, StoppingRuleConfig,
    TrainingConfig, TrainingSelection, TrainingSolverConfig, UpperBoundEvaluationConfig,
};
use novomodelo_sddp::hydro_models::{
    FphaPlane, PrepareHydroModelsResult, ProductionModelSet, ResolvedProductionModel,
};
use novomodelo_sddp::indexer::{BlockGrid, BlockIdx, HydroCell, HydroCellIndex, HydroSys};
use novomodelo_sddp::lp::StageGeometry;
use novomodelo_sddp::{SimulationHydroResult, StageTemplates, StudySetup};
use novomodelo_solver::StageTemplate;

mod common;

use common::builders::{BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage};
use common::{build_setup_in_code, build_setup_in_code_with_models, run_simulation};

const BUS_ID: i32 = 1;
const UPSTREAM_ID: i32 = 1;
const DOWNSTREAM_ID: i32 = 2;
const UPSTREAM_POS: usize = 0;
const DOWNSTREAM_POS: usize = 1;
const GENERIC_CONSTRAINT_ID: i32 = 1;
const N_STAGES: usize = 2;
const BLOCK_HOURS: [f64; 2] = [300.0, 444.0];
const TRAVEL_TIME_HOURS: f64 = 372.0;
/// 1.5 stages (`744.0 * 1.5`): a travel time deep enough to widen the bucket
/// ring past depth 1.
const DEEP_TRAVEL_TIME_HOURS: f64 = 1_116.0;
const FORCED_RELEASE_M3S: f64 = 100.0;
const NON_BINDING_BOUND: f64 = 1.0e6;
const PREFILLING_UPSTREAM_A_ID: i32 = 3;
const PREFILLING_UPSTREAM_A_POS: usize = 2;
const PREFILLING_UPSTREAM_B_ID: i32 = 4;
const PREFILLING_UPSTREAM_B_POS: usize = 3;
const DIVERSION_SOURCE_ID: i32 = 5;
const DIVERSION_SOURCE_MAX_FLOW_M3S: f64 = 50.0;
/// Covers [`DIVERTED_M3S`] over both stages: `30 m³/s · 1488 h · 0.0036 = 160.7 hm³`.
const DIVERSION_SOURCE_INITIAL_STORAGE_HM3: f64 = 200.0;
const DIVERSION_SOURCE_POS_NO_CHAIN: usize = 3;
const DIVERSION_SOURCE_POS_CHAIN: usize = 4;
/// Spillage floor \[m³/s\] of hydro 1 per (stage, block), under the [`FORCED_RELEASE_M3S`]
/// inflow its empty reservoir receives; distinct values tell the stages and blocks apart.
const UPSTREAM_MIN_SPILLAGE_M3S: [[f64; 2]; N_STAGES] = [[90.0, 40.0], [80.0, 10.0]];
/// Diversion \[m³/s\] of the diversion source at both stages of the simulated pre-filling cascade.
const DIVERTED_M3S: f64 = 30.0;
const PREFILLING_ENTRY_STAGE_ID: i32 = 2;
const EXITED_PLANT_ID: i32 = 3;
const EXITED_PLANT_POS: usize = 2;
const EXITED_PLANT_EXIT_STAGE_ID: i32 = 1;

fn stages(block_mode: BlockMode) -> Vec<Stage> {
    let base = NaiveDate::from_ymd_opt(2024, 1, 1).expect("2024-01-01 is a valid date");
    (0..N_STAGES)
        .map(|i| {
            let start = base + Duration::days(31 * i64::try_from(i).unwrap_or(0));
            make_stage(
                i,
                StageSpec {
                    start_date: start,
                    end_date: start + Duration::days(31),
                    blocks: vec![
                        Block {
                            index: 0,
                            name: "B0".to_string(),
                            duration_hours: BLOCK_HOURS[0],
                        },
                        Block {
                            index: 1,
                            name: "B1".to_string(),
                            duration_hours: BLOCK_HOURS[1],
                        },
                    ],
                    block_mode,
                    state_config: StageStateConfig {
                        storage: true,
                        inflow_lags: false,
                    },
                    risk_config: StageRiskConfig::Expectation,
                    scenario_config: ScenarioSourceConfig {
                        branching_factor: 1,
                        noise_method: NoiseMethod::Saa,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect()
}

/// The one `GenericConstraint` on `VariableRef::HydroInflow { hydro_id:
/// DOWNSTREAM_ID, block_id: None }`, non-binding, active at stage 1.
fn downstream_inflow_constraint() -> (GenericConstraint, ResolvedGenericConstraintBounds) {
    let generic_constraint = GenericConstraint {
        id: EntityId(GENERIC_CONSTRAINT_ID),
        name: "downstream_inflow_cap".to_string(),
        description: None,
        expression: ConstraintExpression {
            terms: vec![LinearTerm::literal(
                1.0,
                VariableRef::HydroInflow {
                    hydro_id: EntityId(DOWNSTREAM_ID),
                    block_id: None,
                },
            )],
        },
        slack: None,
        bound_lower: None,
        bound_upper: None,
    };
    let id_map: HashMap<i32, usize> = [(GENERIC_CONSTRAINT_ID, 0)].into_iter().collect();
    let rows = vec![(
        GENERIC_CONSTRAINT_ID,
        1_i32,
        None::<i32>,
        None::<f64>,
        Some(NON_BINDING_BOUND),
    )];
    let resolved_generic_bounds = ResolvedGenericConstraintBounds::new(&id_map, rows.into_iter());
    (generic_constraint, resolved_generic_bounds)
}

fn standard_bus() -> Bus {
    make_bus(
        EntityId(BUS_ID),
        BusSpec {
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            excess_cost: 0.0,
            ..BusSpec::default()
        },
    )
}

fn build_system(travel_time_hours: Option<f64>, block_mode: BlockMode) -> System {
    build_system_with_upstream_max_generation(travel_time_hours, block_mode, 1_000.0)
}

/// A minimal upstream (`hydro 1`) -> downstream (`hydro 2`) cascade, each
/// stage two parallel blocks (`BLOCK_HOURS`), with one `GenericConstraint` on
/// `VariableRef::HydroInflow { hydro_id: DOWNSTREAM_ID, block_id: None }` at a
/// non-binding upper bound active at stage 1. `travel_time_hours` toggles the
/// arc's travel-time bucket between present and absent.
/// `upstream_max_generation_mw` is the upstream plant's resolved generation
/// limit at every stage; the entity keeps its declared limit.
fn build_system_with_upstream_max_generation(
    travel_time_hours: Option<f64>,
    block_mode: BlockMode,
    upstream_max_generation_mw: f64,
) -> System {
    build_system_with_bounds(travel_time_hours, block_mode, |bounds| {
        for stage in 0..N_STAGES {
            bounds
                .hydro_block_base_mut(UPSTREAM_POS, stage)
                .max_generation_mw = upstream_max_generation_mw;
        }
    })
}

/// [`build_system`]'s cascade with `adjust` applied to its resolved bounds.
fn build_system_with_bounds(
    travel_time_hours: Option<f64>,
    block_mode: BlockMode,
    adjust: impl FnOnce(&mut ResolvedBounds),
) -> System {
    let bus = standard_bus();

    let downstream = make_hydro(
        EntityId(DOWNSTREAM_ID),
        HydroSpec {
            bus_id: EntityId(BUS_ID),
            min_storage_hm3: 0.0,
            max_storage_hm3: 10_000.0,
            max_turbined_m3s: 500.0,
            max_generation_mw: 1_000.0,
            generation_model: HydroGenerationModel::ConstantProductivity,
            ..HydroSpec::default()
        },
    );

    let upstream = make_hydro(
        EntityId(UPSTREAM_ID),
        HydroSpec {
            bus_id: EntityId(BUS_ID),
            downstream_id: Some(EntityId(DOWNSTREAM_ID)),
            travel_time_hours,
            min_storage_hm3: 0.0,
            max_storage_hm3: 10_000.0,
            max_turbined_m3s: 500.0,
            max_generation_mw: 1_000.0,
            generation_model: HydroGenerationModel::ConstantProductivity,
            ..HydroSpec::default()
        },
    );

    let stages = stages(block_mode);
    let n_stages = stages.len();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(UPSTREAM_ID),
            stage_id: i32::try_from(i).unwrap_or(0),
            mean_m3s: FORCED_RELEASE_M3S,
            std_m3s: 0.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let (generic_constraint, resolved_generic_bounds) = downstream_inflow_constraint();

    let system = novomodelo_sddp::test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .hydros(vec![downstream.clone(), upstream.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .generic_constraints(vec![generic_constraint.clone()])
                .resolved_generic_bounds(resolved_generic_bounds.clone())
                .initial_conditions(InitialConditions {
                    storage: vec![
                        HydroStorage {
                            hydro_id: EntityId(DOWNSTREAM_ID),
                            value_hm3: 0.0,
                        },
                        HydroStorage {
                            hydro_id: EntityId(UPSTREAM_ID),
                            value_hm3: 0.0,
                        },
                    ],
                    ..InitialConditions::default()
                })
        },
        |_, bounds, _| adjust(bounds),
    );

    assert_eq!(
        system.hydros()[UPSTREAM_POS].id,
        EntityId(UPSTREAM_ID),
        "the upstream plant must occupy canonical position {UPSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[DOWNSTREAM_POS].id,
        EntityId(DOWNSTREAM_ID),
        "the downstream plant must occupy canonical position {DOWNSTREAM_POS}"
    );
    system
}

/// Like [`build_system`] (`TRAVEL_TIME_HOURS`, fixed), but the upstream plant
/// declares two unit groups on two buses — the way
/// `examples/deterministic/d51-split-plant-two-bus` does — so it occupies two
/// `HydroCellIndex` cells instead of one.
fn build_two_cell_system(block_mode: BlockMode) -> System {
    let split_bus_id = EntityId(BUS_ID + 1);
    let bus = standard_bus();
    let split_bus = make_bus(split_bus_id, BusSpec::default());

    let downstream = make_hydro(
        EntityId(DOWNSTREAM_ID),
        HydroSpec {
            bus_id: EntityId(BUS_ID),
            min_storage_hm3: 0.0,
            max_storage_hm3: 10_000.0,
            max_turbined_m3s: 500.0,
            max_generation_mw: 1_000.0,
            generation_model: HydroGenerationModel::ConstantProductivity,
            ..HydroSpec::default()
        },
    );

    let upstream = make_hydro(
        EntityId(UPSTREAM_ID),
        HydroSpec {
            downstream_id: Some(EntityId(DOWNSTREAM_ID)),
            travel_time_hours: Some(TRAVEL_TIME_HOURS),
            min_storage_hm3: 0.0,
            max_storage_hm3: 10_000.0,
            max_turbined_m3s: 500.0,
            max_generation_mw: 1_000.0,
            generation_model: HydroGenerationModel::ConstantProductivity,
            unit_groups: vec![
                {
                    let mut group = novomodelo_sddp::test_support::make_unit_group(
                        EntityId(0),
                        EntityId(BUS_ID),
                        0.0,
                        500.0,
                        0.0,
                        250.0,
                    );
                    group.name = "U1-A".to_string();
                    group
                },
                {
                    let mut group = novomodelo_sddp::test_support::make_unit_group(
                        EntityId(1),
                        split_bus_id,
                        0.0,
                        500.0,
                        0.0,
                        250.0,
                    );
                    group.name = "U1-B".to_string();
                    group
                },
            ],
            ..HydroSpec::default()
        },
    );

    let stages = stages(block_mode);
    let n_stages = stages.len();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(UPSTREAM_ID),
            stage_id: i32::try_from(i).unwrap_or(0),
            mean_m3s: FORCED_RELEASE_M3S,
            std_m3s: 0.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let (generic_constraint, resolved_generic_bounds) = downstream_inflow_constraint();

    let system = novomodelo_sddp::test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone(), split_bus.clone()])
                .hydros(vec![downstream.clone(), upstream.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .generic_constraints(vec![generic_constraint.clone()])
                .resolved_generic_bounds(resolved_generic_bounds.clone())
                .initial_conditions(InitialConditions {
                    storage: vec![
                        HydroStorage {
                            hydro_id: EntityId(DOWNSTREAM_ID),
                            value_hm3: 0.0,
                        },
                        HydroStorage {
                            hydro_id: EntityId(UPSTREAM_ID),
                            value_hm3: 0.0,
                        },
                    ],
                    ..InitialConditions::default()
                })
        },
        |_, _, _| {},
    );

    assert_eq!(
        system.hydros()[UPSTREAM_POS].id,
        EntityId(UPSTREAM_ID),
        "the upstream plant must occupy canonical position {UPSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[DOWNSTREAM_POS].id,
        EntityId(DOWNSTREAM_ID),
        "the downstream plant must occupy canonical position {DOWNSTREAM_POS}"
    );
    system
}

fn prefilling_hydro_defaults() -> HydroSpec {
    HydroSpec {
        bus_id: EntityId(BUS_ID),
        min_storage_hm3: 0.0,
        max_storage_hm3: 10_000.0,
        max_turbined_m3s: 500.0,
        max_generation_mw: 1_000.0,
        generation_model: HydroGenerationModel::ConstantProductivity,
        ..HydroSpec::default()
    }
}

/// A source `W` -> `H` cascade routed through one `PreFilling` plant `U_a`
/// (`chain: false`, `W -> U_a -> H`) or two (`chain: true`,
/// `W -> U_a -> U_b -> H`), plus a diversion source `S` feeding `U_a`. Every
/// `U` has `entry_stage_id: Some(PREFILLING_ENTRY_STAGE_ID)`, so it is
/// `PreFilling` at both study stages. `travel_time_hours` sits on the one arc
/// into `H` (`U_a`'s without `chain`, `U_b`'s with it); every other arc is
/// lag-free, because `novomodelo-io`'s `TRAVEL_TIME_DOWNSTREAM_NOT_OPERATING`
/// rejects a lagged arc into a plant that is not yet operating.
fn build_prefilling_system(
    chain: bool,
    travel_time_hours: Option<f64>,
    block_mode: BlockMode,
) -> System {
    let diversion_pos = if chain {
        DIVERSION_SOURCE_POS_CHAIN
    } else {
        DIVERSION_SOURCE_POS_NO_CHAIN
    };
    build_prefilling_system_with_bounds(chain, travel_time_hours, block_mode, |bounds| {
        for stage in 0..N_STAGES {
            bounds
                .hydro_block_base_mut(diversion_pos, stage)
                .max_diversion_m3s = Some(0.0);
        }
    })
}

/// [`build_prefilling_system`]'s cascade with `adjust` applied to its resolved bounds.
fn build_prefilling_system_with_bounds(
    chain: bool,
    travel_time_hours: Option<f64>,
    block_mode: BlockMode,
    adjust: impl FnOnce(&mut ResolvedBounds),
) -> System {
    let bus = standard_bus();

    let w = make_hydro(
        EntityId(UPSTREAM_ID),
        HydroSpec {
            downstream_id: Some(EntityId(PREFILLING_UPSTREAM_A_ID)),
            ..prefilling_hydro_defaults()
        },
    );
    let h = make_hydro(EntityId(DOWNSTREAM_ID), prefilling_hydro_defaults());
    let upstream_a = make_hydro(
        EntityId(PREFILLING_UPSTREAM_A_ID),
        HydroSpec {
            downstream_id: Some(if chain {
                EntityId(PREFILLING_UPSTREAM_B_ID)
            } else {
                EntityId(DOWNSTREAM_ID)
            }),
            travel_time_hours: if chain { None } else { travel_time_hours },
            entry_stage_id: Some(PREFILLING_ENTRY_STAGE_ID),
            ..prefilling_hydro_defaults()
        },
    );
    let diversion_source = make_hydro(
        EntityId(DIVERSION_SOURCE_ID),
        HydroSpec {
            diversion: Some(DiversionChannel {
                downstream_id: EntityId(PREFILLING_UPSTREAM_A_ID),
                max_flow_m3s: Some(DIVERSION_SOURCE_MAX_FLOW_M3S),
            }),
            ..prefilling_hydro_defaults()
        },
    );

    let mut hydros = vec![w, h, upstream_a];
    if chain {
        hydros.push(make_hydro(
            EntityId(PREFILLING_UPSTREAM_B_ID),
            HydroSpec {
                downstream_id: Some(EntityId(DOWNSTREAM_ID)),
                travel_time_hours,
                entry_stage_id: Some(PREFILLING_ENTRY_STAGE_ID),
                ..prefilling_hydro_defaults()
            },
        ));
    }
    hydros.push(diversion_source);

    let stages = stages(block_mode);
    let n_stages = stages.len();

    let mut inflow_models = Vec::new();
    for hydro_id in [UPSTREAM_ID, PREFILLING_UPSTREAM_A_ID] {
        for i in 0..n_stages {
            inflow_models.push(InflowModel {
                hydro_id: EntityId(hydro_id),
                stage_id: i32::try_from(i).unwrap_or(0),
                mean_m3s: FORCED_RELEASE_M3S,
                std_m3s: 0.0,
                ar_coefficients: vec![],
                residual_std_ratio: 1.0,
                annual: None,
            });
        }
    }

    let diversion_pos = if chain {
        DIVERSION_SOURCE_POS_CHAIN
    } else {
        DIVERSION_SOURCE_POS_NO_CHAIN
    };

    let (generic_constraint, resolved_generic_bounds) = downstream_inflow_constraint();
    let storage: Vec<HydroStorage> = hydros
        .iter()
        .map(|h| HydroStorage {
            hydro_id: h.id,
            value_hm3: if h.id == EntityId(DIVERSION_SOURCE_ID) {
                DIVERSION_SOURCE_INITIAL_STORAGE_HM3
            } else {
                0.0
            },
        })
        .collect();

    let system = novomodelo_sddp::test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .hydros(hydros.clone())
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .generic_constraints(vec![generic_constraint.clone()])
                .resolved_generic_bounds(resolved_generic_bounds.clone())
                .initial_conditions(InitialConditions {
                    storage: storage.clone(),
                    ..InitialConditions::default()
                })
        },
        |_, bounds, _| adjust(bounds),
    );

    assert_eq!(
        system.hydros()[UPSTREAM_POS].id,
        EntityId(UPSTREAM_ID),
        "the source plant must occupy canonical position {UPSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[DOWNSTREAM_POS].id,
        EntityId(DOWNSTREAM_ID),
        "the downstream plant must occupy canonical position {DOWNSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[PREFILLING_UPSTREAM_A_POS].id,
        EntityId(PREFILLING_UPSTREAM_A_ID),
        "the first pre-filling upstream plant must occupy canonical position \
         {PREFILLING_UPSTREAM_A_POS}"
    );
    if chain {
        assert_eq!(
            system.hydros()[PREFILLING_UPSTREAM_B_POS].id,
            EntityId(PREFILLING_UPSTREAM_B_ID),
            "the second pre-filling upstream plant must occupy canonical position \
             {PREFILLING_UPSTREAM_B_POS}"
        );
    }
    assert_eq!(
        system.hydros()[diversion_pos].id,
        EntityId(DIVERSION_SOURCE_ID),
        "the diversion source must occupy canonical position {diversion_pos}"
    );
    system
}

/// `upstream (hydro 1) -> exited plant (hydro 3) -> downstream (hydro 2)` on
/// parallel stages, with `TRAVEL_TIME_HOURS` on the arc into the exited plant.
/// Its `exit_stage_id` makes it `PreFilling` at stage 1, the stage the bucket
/// filled by the upstream's stage-0 release matures.
fn build_exited_plant_system() -> System {
    let bus = standard_bus();

    let upstream = make_hydro(
        EntityId(UPSTREAM_ID),
        HydroSpec {
            downstream_id: Some(EntityId(EXITED_PLANT_ID)),
            travel_time_hours: Some(TRAVEL_TIME_HOURS),
            ..prefilling_hydro_defaults()
        },
    );
    let downstream = make_hydro(EntityId(DOWNSTREAM_ID), prefilling_hydro_defaults());
    let exited = make_hydro(
        EntityId(EXITED_PLANT_ID),
        HydroSpec {
            downstream_id: Some(EntityId(DOWNSTREAM_ID)),
            exit_stage_id: Some(EXITED_PLANT_EXIT_STAGE_ID),
            ..prefilling_hydro_defaults()
        },
    );
    let hydros = vec![upstream, downstream, exited];

    let stages = stages(BlockMode::Parallel);
    let n_stages = stages.len();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(UPSTREAM_ID),
            stage_id: i32::try_from(i).unwrap_or(0),
            mean_m3s: FORCED_RELEASE_M3S,
            std_m3s: 0.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let (generic_constraint, resolved_generic_bounds) = downstream_inflow_constraint();
    let storage: Vec<HydroStorage> = hydros
        .iter()
        .map(|h| HydroStorage {
            hydro_id: h.id,
            value_hm3: 0.0,
        })
        .collect();

    let system = novomodelo_sddp::test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .hydros(hydros.clone())
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .generic_constraints(vec![generic_constraint.clone()])
                .resolved_generic_bounds(resolved_generic_bounds.clone())
                .initial_conditions(InitialConditions {
                    storage: storage.clone(),
                    ..InitialConditions::default()
                })
        },
        |_, _, _| {},
    );

    assert_eq!(
        system.hydros()[UPSTREAM_POS].id,
        EntityId(UPSTREAM_ID),
        "the upstream plant must occupy canonical position {UPSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[DOWNSTREAM_POS].id,
        EntityId(DOWNSTREAM_ID),
        "the downstream plant must occupy canonical position {DOWNSTREAM_POS}"
    );
    assert_eq!(
        system.hydros()[EXITED_PLANT_POS].id,
        EntityId(EXITED_PLANT_ID),
        "the exited plant must occupy canonical position {EXITED_PLANT_POS}"
    );
    system
}

fn fpha_upstream_models(system: &System) -> PrepareHydroModelsResult {
    let mut hydro_models = PrepareHydroModelsResult::default_from_system(system);
    let downstream_models: Vec<ResolvedProductionModel> = (0..N_STAGES)
        .map(|stage| hydro_models.production.model(DOWNSTREAM_POS, stage).clone())
        .collect();
    let upstream_models = vec![
        ResolvedProductionModel::Fpha {
            planes: vec![FphaPlane {
                intercept: 0.0,
                gamma_v: 0.0,
                gamma_q: 1.0,
                gamma_s: 0.0,
            }],
        };
        N_STAGES
    ];
    hydro_models.production = ProductionModelSet::new(
        vec![upstream_models, downstream_models],
        system.hydros(),
        N_STAGES,
    );
    hydro_models
}

fn fpha_upstream_setup(
    travel_time_hours: Option<f64>,
    upstream_max_generation_mw: f64,
) -> StudySetup {
    let system = build_system_with_upstream_max_generation(
        travel_time_hours,
        BlockMode::Parallel,
        upstream_max_generation_mw,
    );
    let hydro_models = fpha_upstream_models(&system);
    build_setup_in_code_with_models(system, &config(), hydro_models)
}

fn config() -> Config {
    config_with(InflowNonNegativityMethod::Penalty)
}

fn config_with(method: InflowNonNegativityMethod) -> Config {
    Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig { method },
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: Some(1.0),
        },
        training: TrainingConfig {
            enabled: true,
            tree_seed: Some(42),
            stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 1 }]),
            stopping_mode: StoppingMode::Any,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: Some(TrainingSelection::sampled(1)),
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig::default(),
        simulation: IoSimulationConfig {
            enabled: true,
            io_channel_capacity: 16,
            selection: Some(SimulationSelection::Sampled { num_scenarios: 1 }),
            ..IoSimulationConfig::default()
        },
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    }
}

/// The physical (unscaled) coefficient at `[row, col]`: `postprocess_templates`
/// prescales every stored value by `col_scale[col] * row_scale[row]`
/// (`D_r * A * D_c`), so a raw CSC read compares apples to oranges across
/// columns with different scale factors.
fn matrix_entry(tpl: &StageTemplate, row: usize, col: usize) -> f64 {
    let start = tpl.col_starts[col] as usize;
    let end = tpl.col_starts[col + 1] as usize;
    let stored = tpl.row_indices[start..end]
        .iter()
        .zip(&tpl.values[start..end])
        .find(|&(&r, _)| r as usize == row)
        .map_or(0.0, |(_, &v)| v);
    let col_scale = tpl.col_scale.get(col).copied().unwrap_or(1.0);
    let row_scale = tpl.row_scale.get(row).copied().unwrap_or(1.0);
    stored / (col_scale * row_scale)
}

/// The first `hydro_inflow` row for `stage`: generic-constraint rows are the
/// last row family the builder allocates (`layout.rows.row_generic_start =
/// row.pos()` immediately before `enumerate_generic_constraint_rows`, and no
/// row family is allocated after it), so they occupy the trailing
/// `generic_constraint_row_entries[stage].len()` rows of `[0, num_rows)`.
fn generic_row_start(templates: &StageTemplates, stage: usize) -> usize {
    let tpl = &templates.templates[stage];
    let n_generic = templates.generic_constraint_row_entries[stage].len();
    tpl.num_rows - n_generic
}

/// Every one of the plant's cells' turbine columns for `block`, `cells` in
/// declaration order (never derived from `geom.turbine.start` arithmetic).
fn turbine_cols(geom: &StageGeometry, cells: &[usize], block: usize) -> Vec<usize> {
    cells
        .iter()
        .map(|&c| geom.turbine_col(HydroCell::new(c), BlockIdx::new(block)))
        .collect()
}

fn spillage_col(geom: &StageGeometry, hydro_pos: usize, block: usize) -> usize {
    BlockGrid::new(geom.n_blks, 0).flat(geom.spillage.start, hydro_pos, BlockIdx::new(block))
}

fn diversion_col(geom: &StageGeometry, hydro_pos: usize, block: usize) -> usize {
    BlockGrid::new(geom.n_blks, 0).flat(geom.diversion.start, hydro_pos, BlockIdx::new(block))
}

fn inflow_columns(
    geom: &StageGeometry,
    turbine_cells: &[usize],
    spillage_plants: &[usize],
    diversion_plants: &[usize],
) -> Vec<usize> {
    let mut columns = Vec::new();
    for b in 0..geom.n_blks {
        columns.extend(turbine_cols(geom, turbine_cells, b));
        for &p in spillage_plants {
            columns.push(spillage_col(geom, p, b));
        }
        for &p in diversion_plants {
            columns.push(diversion_col(geom, p, b));
        }
    }
    columns
}

fn sink_entry(setup: &StudySetup, stage: usize, p: usize, row: usize) -> f64 {
    setup.stage_ctx().inflow_coupling[stage]
        .hydro_entries(HydroSys::new(p))
        .filter(|&(r, _)| r == row)
        .fold(-0.0_f64, |acc, (_, coefficient)| acc + coefficient)
}

/// Every nonzero column of generic constraint row `row` must be one of
/// `allowed` — a stray pair breaks the closed-column-set contract this test
/// pins.
fn assert_generic_row_columns_are_closed(tpl: &StageTemplate, row: usize, allowed: &[usize]) {
    for col in 0..tpl.num_cols {
        let entry = matrix_entry(tpl, row, col);
        assert!(
            entry == 0.0 || allowed.contains(&col),
            "row {row}: unexpected nonzero column {col} (value {entry}) outside the checked set"
        );
    }
}

/// For downstream hydro 2 at `stage`, checks that the per-block `k`-weighted
/// `hydro_inflow` rate matches the water-balance row's own inflow-side volume,
/// for every column in `inflow_columns` and every `transit_buckets_in` column
/// the balance row actually reads, and for every plant in `z_plants` through the
/// inflow-coupling sink. Every other column of each generic row must be zero
/// (the closed-set contract), and so must the sink entry of every other plant.
fn assert_hydro_inflow_matches_water_balance(
    setup: &StudySetup,
    stage: usize,
    downstream_cell: usize,
    z_plants: &[usize],
    inflow_columns: &[usize],
) {
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[stage];
    let geom = &templates.geometry_per_stage[stage];
    let state_space = setup.stage_state();
    let n_blks = geom.n_blks;

    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));
    let g_row_start = generic_row_start(templates, stage);
    let g_row = |b: usize| g_row_start + b;

    let tau: Vec<f64> = (0..n_blks)
        .map(|b| matrix_entry(tpl, w_row, turbine_cols(geom, &[downstream_cell], b)[0]))
        .collect();

    let mut columns: Vec<usize> = inflow_columns.to_vec();
    columns.extend(
        state_space
            .transit_buckets_in
            .clone()
            .filter(|&c| matrix_entry(tpl, w_row, c) != 0.0),
    );

    for &c in &columns {
        let lhs: f64 = (0..n_blks)
            .map(|b| tau[b] * matrix_entry(tpl, g_row(b), c))
            .sum();
        let w_entry = matrix_entry(tpl, w_row, c);
        let rhs = -w_entry;
        let scale = 1.0_f64.max(w_entry.abs());
        assert!(
            (lhs - rhs).abs() <= 1e-9 * scale,
            "stage {stage} column {c}: hydro_inflow sum={lhs} does not match \
             -water_balance[{w_row}, {c}]={rhs} (tol {})",
            1e-9 * scale
        );
    }

    for &p in z_plants {
        let lhs: f64 = (0..n_blks)
            .map(|b| tau[b] * sink_entry(setup, stage, p, g_row(b)))
            .sum();
        let w_entry = sink_entry(setup, stage, p, w_row);
        let rhs = -w_entry;
        let scale = 1.0_f64.max(w_entry.abs());
        assert!(
            (lhs - rhs).abs() <= 1e-9 * scale,
            "stage {stage} plant {p}: hydro_inflow sink sum={lhs} does not match \
             -sink[{w_row}]={rhs} (tol {})",
            1e-9 * scale
        );
    }

    let covered = columns;
    for b in 0..n_blks {
        assert_generic_row_columns_are_closed(tpl, g_row(b), &covered);
        for h in 0..state_space.hydro_count {
            assert!(
                sink_entry(setup, stage, h, g_row(b)) == 0.0 || z_plants.contains(&h),
                "stage {stage} block {b}: hydro {h} has a sink entry on generic \
                 row {} but is not among the checked plants {z_plants:?}",
                g_row(b)
            );
        }
    }
}

/// For downstream hydro 2 at `stage`, checks each block's own chronological
/// water-balance row against `hydro_inflow`'s per-block generic row: for
/// every column in `inflow_columns`, `τ_b · g[b, c] == -w_b[c]`, and for every
/// plant in `z_plants` the same identity on its inflow-coupling sink entries.
/// Every other column of each generic row must be zero (the closed-set
/// contract), and so must the sink entry of every other plant.
fn assert_hydro_inflow_matches_each_chronological_water_balance_row(
    setup: &StudySetup,
    stage: usize,
    downstream_cell: usize,
    z_plants: &[usize],
    inflow_columns: &[usize],
) {
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[stage];
    let geom = &templates.geometry_per_stage[stage];
    let state_space = setup.stage_state();
    let n_blks = geom.n_blks;

    let g_row_start = generic_row_start(templates, stage);
    let g_row = |b: usize| g_row_start + b;
    let w_row = |b: usize| geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(b));

    let mut columns: Vec<usize> = inflow_columns.to_vec();
    columns.extend(
        state_space
            .transit_buckets_in
            .clone()
            .filter(|&c| (0..n_blks).any(|b| matrix_entry(tpl, w_row(b), c) != 0.0)),
    );
    let covered = columns.clone();

    for b in 0..n_blks {
        let row_w = w_row(b);
        let row_g = g_row(b);
        let tau_b = matrix_entry(tpl, row_w, turbine_cols(geom, &[downstream_cell], b)[0]);

        for &c in &columns {
            let lhs = tau_b * matrix_entry(tpl, row_g, c);
            let w_entry = matrix_entry(tpl, row_w, c);
            let rhs = -w_entry;
            let scale = 1.0_f64.max(w_entry.abs());
            assert!(
                (lhs - rhs).abs() <= 1e-9 * scale,
                "stage {stage} block {b} column {c}: hydro_inflow={lhs} does not \
                 match -water_balance[{row_w}, {c}]={rhs} (tol {})",
                1e-9 * scale
            );
        }

        for &p in z_plants {
            let lhs = tau_b * sink_entry(setup, stage, p, row_g);
            let w_entry = sink_entry(setup, stage, p, row_w);
            let rhs = -w_entry;
            let scale = 1.0_f64.max(w_entry.abs());
            assert!(
                (lhs - rhs).abs() <= 1e-9 * scale,
                "stage {stage} block {b} plant {p}: hydro_inflow sink \
                 entry={lhs} does not match -sink[{row_w}]={rhs} (tol {})",
                1e-9 * scale
            );
        }

        assert_generic_row_columns_are_closed(tpl, row_g, &covered);
        for h in 0..state_space.hydro_count {
            assert!(
                sink_entry(setup, stage, h, row_g) == 0.0 || z_plants.contains(&h),
                "stage {stage} block {b}: hydro {h} has a sink entry on generic \
                 row {row_g} but is not among the checked plants {z_plants:?}"
            );
        }
    }
}

#[test]
fn hydro_inflow_rows_match_the_water_balance_inflow_side_without_travel_time() {
    let setup = build_setup_in_code(build_system(None, BlockMode::Parallel), &config());
    let geom = &setup.inputs.stage_data.stage_templates.geometry_per_stage[1];
    let columns = inflow_columns(geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

#[test]
fn hydro_inflow_rows_match_the_water_balance_inflow_side_with_travel_time() {
    let setup = build_setup_in_code(
        build_system(Some(TRAVEL_TIME_HOURS), BlockMode::Parallel),
        &config(),
    );
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let state = setup.stage_state();
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    let has_bucket_contribution = state
        .transit_buckets_in
        .clone()
        .any(|c| matrix_entry(tpl, w_row, c) != 0.0);
    assert!(
        has_bucket_contribution,
        "power guard: the water-balance row must carry a nonzero \
         transit_buckets_in entry, or the arc never routes water through a bucket"
    );

    let tau_0 = matrix_entry(tpl, w_row, turbine_cols(geom, &[DOWNSTREAM_POS], 0)[0]);
    let same_stage_share =
        -matrix_entry(tpl, w_row, turbine_cols(geom, &[UPSTREAM_POS], 0)[0]) / tau_0;
    assert!(
        same_stage_share > 0.0 && same_stage_share < 1.0,
        "power guard: hydro 1's block-0 same-stage share must be a genuine \
         split (0, 1), got {same_stage_share}"
    );

    let columns = inflow_columns(geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

/// derived: the gate and the fold change no water-balance coefficient, so the
/// dormant and capable builds carry the same spillage coefficient.
#[test]
fn dormant_upstream_plant_spills_into_the_downstream_water_balance() {
    let dormant = fpha_upstream_setup(None, 0.0);
    let dormant_templates = &dormant.inputs.stage_data.stage_templates;
    let dormant_tpl = &dormant_templates.templates[1];
    let dormant_geom = &dormant_templates.geometry_per_stage[1];
    assert!(
        dormant_geom.fpha_hydro_indices.is_empty(),
        "a plant with a resolved generation limit of 0 MW must not take FPHA planes"
    );
    for block in 0..dormant_geom.n_blks {
        let col = turbine_cols(dormant_geom, &[UPSTREAM_POS], block)[0];
        assert!(
            dormant_tpl.col_upper[col] * dormant_tpl.col_scale[col] == 0.0,
            "block {block}: the dormant plant's turbine column must be frozen at 0"
        );
    }
    let dormant_w_row =
        dormant_geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));
    let dormant_spill = matrix_entry(
        dormant_tpl,
        dormant_w_row,
        spillage_col(dormant_geom, UPSTREAM_POS, 0),
    );
    assert!(
        dormant_spill != 0.0,
        "the dormant plant's spillage must enter the downstream water-balance row"
    );
    let columns = inflow_columns(dormant_geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &dormant,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );

    let capable = fpha_upstream_setup(None, 1_000.0);
    let capable_templates = &capable.inputs.stage_data.stage_templates;
    let capable_tpl = &capable_templates.templates[1];
    let capable_geom = &capable_templates.geometry_per_stage[1];
    assert_eq!(
        capable_geom.fpha_hydro_indices,
        [HydroSys::new(UPSTREAM_POS)],
        "twin: a plant with a resolved generation limit of 1000 MW takes FPHA planes"
    );
    for block in 0..capable_geom.n_blks {
        let col = turbine_cols(capable_geom, &[UPSTREAM_POS], block)[0];
        let upper = capable_tpl.col_upper[col] * capable_tpl.col_scale[col];
        assert!(
            (upper - 500.0).abs() <= 1e-9 * 500.0,
            "twin block {block}: the turbine column keeps the plant's turbined limit, got {upper}"
        );
    }
    let capable_w_row =
        capable_geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));
    let capable_spill = matrix_entry(
        capable_tpl,
        capable_w_row,
        spillage_col(capable_geom, UPSTREAM_POS, 0),
    );
    assert_eq!(
        dormant_spill.to_bits(),
        capable_spill.to_bits(),
        "the spillage coefficient on the downstream water balance must not depend on capacity"
    );
}

#[test]
fn dormant_upstream_plant_routes_its_spillage_through_the_transit_buckets() {
    let setup = fpha_upstream_setup(Some(TRAVEL_TIME_HOURS), 0.0);
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let state = setup.stage_state();
    assert!(
        geom.fpha_hydro_indices.is_empty(),
        "a plant with a resolved generation limit of 0 MW must not take FPHA planes"
    );
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    let has_bucket_contribution = state
        .transit_buckets_in
        .clone()
        .any(|c| matrix_entry(tpl, w_row, c) != 0.0);
    assert!(
        has_bucket_contribution,
        "power guard: the water-balance row must carry a nonzero \
         transit_buckets_in entry, or the arc never routes water through a bucket"
    );

    let tau_0 = matrix_entry(tpl, w_row, turbine_cols(geom, &[DOWNSTREAM_POS], 0)[0]);
    let same_stage_share = -matrix_entry(tpl, w_row, spillage_col(geom, UPSTREAM_POS, 0)) / tau_0;
    assert!(
        same_stage_share > 0.0 && same_stage_share < 1.0,
        "power guard: the dormant plant's block-0 spillage same-stage share must \
         be a genuine split (0, 1), got {same_stage_share}"
    );

    let columns = inflow_columns(geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

/// A release in block 0 (0-300h) arrives at 372-672h, all of it within the
/// same stage's block 1. A block-1 release (300-744h local) arrives at
/// 672-1116h, so part of it lands past the stage and matures into stage 1 —
/// exercising the crossing deposit into the bucket, then the bucket's
/// per-block arrival density on the receiving side.
#[test]
fn hydro_inflow_rows_match_each_chronological_water_balance_row_with_travel_time() {
    let setup = build_setup_in_code(
        build_system(Some(TRAVEL_TIME_HOURS), BlockMode::Chronological),
        &config(),
    );
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let state = setup.stage_state();

    let w_row_1 = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(1));
    assert!(
        matrix_entry(tpl, w_row_1, turbine_cols(geom, &[UPSTREAM_POS], 0)[0]) != 0.0,
        "power guard: hydro 1's block-0 turbine column must have a nonzero \
         entry on downstream balance row 1"
    );

    let has_bucket_contribution = (0..geom.n_blks).any(|b| {
        let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(b));
        state
            .transit_buckets_in
            .clone()
            .any(|c| matrix_entry(tpl, w_row, c) != 0.0)
    });
    assert!(
        has_bucket_contribution,
        "power guard: some transit_buckets_in column must be nonzero on \
         some downstream balance row"
    );

    let columns = inflow_columns(geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_each_chronological_water_balance_row(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

#[test]
fn hydro_inflow_rows_count_a_prefilling_upstream_plants_water_on_a_parallel_stage() {
    let setup = build_setup_in_code(
        build_prefilling_system(false, Some(TRAVEL_TIME_HOURS), BlockMode::Parallel),
        &config(),
    );
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    assert!(
        sink_entry(&setup, 1, PREFILLING_UPSTREAM_A_POS, w_row) != 0.0,
        "power guard: the pre-filling upstream plant's short-circuit route \
         to hydro 2 must be live"
    );
    let tau_0 = matrix_entry(tpl, w_row, turbine_cols(geom, &[DOWNSTREAM_POS], 0)[0]);
    assert!(
        (matrix_entry(tpl, w_row, turbine_cols(geom, &[UPSTREAM_POS], 0)[0]) + tau_0).abs() < 1e-9,
        "power guard: the source plant's block-0 release must reach hydro 2 \
         whole, in its own block"
    );

    let columns = inflow_columns(
        geom,
        &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
        &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
        &[DIVERSION_SOURCE_POS_NO_CHAIN],
    );
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS, PREFILLING_UPSTREAM_A_POS],
        &columns,
    );
}

#[test]
fn hydro_inflow_rows_count_a_prefilling_upstream_plants_water_on_each_chronological_block() {
    let setup = build_setup_in_code(
        build_prefilling_system(false, Some(TRAVEL_TIME_HOURS), BlockMode::Chronological),
        &config(),
    );
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    assert!(
        sink_entry(&setup, 1, PREFILLING_UPSTREAM_A_POS, w_row) != 0.0,
        "power guard: the pre-filling upstream plant's short-circuit route \
         to hydro 2 must be live"
    );
    let tau_0 = matrix_entry(tpl, w_row, turbine_cols(geom, &[DOWNSTREAM_POS], 0)[0]);
    assert!(
        (matrix_entry(tpl, w_row, turbine_cols(geom, &[UPSTREAM_POS], 0)[0]) + tau_0).abs() < 1e-9,
        "power guard: the source plant's block-0 release must reach hydro 2 \
         whole, in its own block"
    );

    let columns = inflow_columns(
        geom,
        &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
        &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
        &[DIVERSION_SOURCE_POS_NO_CHAIN],
    );
    assert_hydro_inflow_matches_each_chronological_water_balance_row(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS, PREFILLING_UPSTREAM_A_POS],
        &columns,
    );
}

#[test]
fn hydro_inflow_rows_count_a_two_plant_prefilling_chain_on_a_parallel_stage() {
    let setup = build_setup_in_code(
        build_prefilling_system(true, None, BlockMode::Parallel),
        &config(),
    );
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    assert!(
        sink_entry(&setup, 1, PREFILLING_UPSTREAM_A_POS, w_row) != 0.0,
        "power guard: the pre-filling upstream plant's short-circuit route \
         to hydro 2 must be live"
    );
    let tau_0 = matrix_entry(tpl, w_row, turbine_cols(geom, &[DOWNSTREAM_POS], 0)[0]);
    assert!(
        (matrix_entry(tpl, w_row, turbine_cols(geom, &[UPSTREAM_POS], 0)[0]) + tau_0).abs() < 1e-9,
        "power guard: the source plant's block-0 release must reach hydro 2 \
         whole, in its own block"
    );

    let columns = inflow_columns(
        geom,
        &[
            PREFILLING_UPSTREAM_B_POS,
            PREFILLING_UPSTREAM_A_POS,
            UPSTREAM_POS,
        ],
        &[
            PREFILLING_UPSTREAM_B_POS,
            PREFILLING_UPSTREAM_A_POS,
            UPSTREAM_POS,
        ],
        &[DIVERSION_SOURCE_POS_CHAIN],
    );
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[
            DOWNSTREAM_POS,
            PREFILLING_UPSTREAM_A_POS,
            PREFILLING_UPSTREAM_B_POS,
        ],
        &columns,
    );
}

#[test]
fn hydro_inflow_rows_count_an_exited_plants_maturing_transit_water_on_a_parallel_stage() {
    let setup = build_setup_in_code(build_exited_plant_system(), &config());
    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let state = setup.stage_state();
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));

    assert_eq!(
        state.transit_buckets_in.len(),
        1,
        "power guard: one depth-1 arc into the exited plant gives one \
         bucket column"
    );
    assert!(
        (matrix_entry(tpl, w_row, state.transit_buckets_in.start) + 1.0).abs() < 1e-9,
        "power guard: the exited plant's maturing bucket must reach hydro \
         2's water row at -1.0"
    );

    let columns = inflow_columns(
        geom,
        &[EXITED_PLANT_POS, UPSTREAM_POS],
        &[EXITED_PLANT_POS, UPSTREAM_POS],
        &[],
    );
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS, EXITED_PLANT_POS],
        &columns,
    );
}

/// A travel time deeper than one stage (`DEEP_TRAVEL_TIME_HOURS`, 1.5
/// stages): the bucket ring widens past depth 1, and the same per-block
/// `k`-weighted identity still holds over every bucket slot.
#[test]
fn hydro_inflow_rows_match_the_water_balance_inflow_side_with_a_two_stage_travel_time() {
    let setup = build_setup_in_code(
        build_system(Some(DEEP_TRAVEL_TIME_HOURS), BlockMode::Parallel),
        &config(),
    );
    let state = setup.stage_state();
    assert_eq!(
        state.transit_bucket_column_order.len(),
        2,
        "power guard: a travel time of 1.5 stages must widen the bucket ring \
         to depth 2"
    );

    let templates = &setup.inputs.stage_data.stage_templates;
    let tpl = &templates.templates[1];
    let geom = &templates.geometry_per_stage[1];
    let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));
    let bucket_cols: Vec<usize> = state.transit_buckets_in.clone().collect();
    assert_eq!(
        bucket_cols.len(),
        2,
        "power guard: one arc at depth 2 must yield exactly 2 bucket columns"
    );
    assert!(
        matrix_entry(tpl, w_row, bucket_cols[0]) != 0.0,
        "power guard: the maturing (slot-0) bucket column must carry the \
         water-balance entry, not a deeper, not-yet-mature slot"
    );
    assert!(
        matrix_entry(tpl, w_row, bucket_cols[1]) == 0.0,
        "power guard: the not-yet-mature (slot-1) bucket column must carry \
         no water-balance entry"
    );

    let columns = inflow_columns(geom, &[UPSTREAM_POS], &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        DOWNSTREAM_POS,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

/// A multi-cell upstream plant (`build_two_cell_system`): each of its two
/// bus-split cells carries its own turbine column, and the closed-column-set
/// identity holds independently at each cell's column (an arc's release
/// weight is replicated onto every cell, never apportioned).
#[test]
fn hydro_inflow_rows_match_the_water_balance_inflow_side_with_a_two_cell_upstream_plant() {
    let system = build_two_cell_system(BlockMode::Parallel);
    let cell_index = HydroCellIndex::build(system.hydros());
    let upstream_cells: Vec<usize> = cell_index.cells_of(HydroSys::new(UPSTREAM_POS)).collect();
    let downstream_cell = cell_index
        .cells_of(HydroSys::new(DOWNSTREAM_POS))
        .next()
        .expect("power guard: the downstream plant must have a cell");
    assert_eq!(
        upstream_cells.len(),
        2,
        "power guard: the upstream plant must have two turbine columns per \
         block (split across two buses)"
    );

    let setup = build_setup_in_code(system, &config());
    let geom = &setup.inputs.stage_data.stage_templates.geometry_per_stage[1];

    let columns = inflow_columns(geom, &upstream_cells, &[UPSTREAM_POS], &[]);
    assert_hydro_inflow_matches_water_balance(
        &setup,
        1,
        downstream_cell,
        &[DOWNSTREAM_POS],
        &columns,
    );
}

/// The generic `hydro_inflow` term counts the inflow-slack column of the plant and
/// of a `PreFilling` upstream short-circuiting into it only under the truncation
/// methods, matching the water-balance entry; under `Penalty` the slack never
/// enters it although it sits on the water-balance row.
#[test]
fn hydro_inflow_counts_the_truncation_correction_only_under_truncation_methods() {
    for mode in [BlockMode::Parallel, BlockMode::Chronological] {
        for method in [
            InflowNonNegativityMethod::Penalty,
            InflowNonNegativityMethod::Truncation,
            InflowNonNegativityMethod::TruncationWithPenalty,
        ] {
            let setup = build_setup_in_code(
                build_prefilling_system(false, Some(TRAVEL_TIME_HOURS), mode),
                &config_with(method),
            );
            let templates = &setup.inputs.stage_data.stage_templates;
            let tpl = &templates.templates[1];
            let geom = &templates.geometry_per_stage[1];
            let mut columns = inflow_columns(
                geom,
                &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
                &[PREFILLING_UPSTREAM_A_POS, UPSTREAM_POS],
                &[DIVERSION_SOURCE_POS_NO_CHAIN],
            );
            let slacks = [
                geom.inflow_slack_col(HydroSys::new(DOWNSTREAM_POS)),
                geom.inflow_slack_col(HydroSys::new(PREFILLING_UPSTREAM_A_POS)),
            ];
            if method == InflowNonNegativityMethod::Penalty {
                let g_row_start = generic_row_start(templates, 1);
                for b in 0..geom.n_blks {
                    for &slack in &slacks {
                        assert!(
                            matrix_entry(tpl, g_row_start + b, slack) == 0.0,
                            "{mode:?} {method:?}: the penalty slack {slack} \
                             stays out of hydro_inflow (block {b})"
                        );
                    }
                }
                let w_row = geom.water_balance_row(HydroSys::new(DOWNSTREAM_POS), BlockIdx::new(0));
                assert!(
                    matrix_entry(tpl, w_row, slacks[0]) != 0.0,
                    "{mode:?} {method:?}: the downstream slack sits on its \
                     water-balance row"
                );
            } else {
                columns.extend(slacks);
            }
            let z_plants = [DOWNSTREAM_POS, PREFILLING_UPSTREAM_A_POS];
            match mode {
                BlockMode::Parallel => {
                    assert_hydro_inflow_matches_water_balance(
                        &setup,
                        1,
                        DOWNSTREAM_POS,
                        &z_plants,
                        &columns,
                    );
                }
                BlockMode::Chronological => {
                    assert_hydro_inflow_matches_each_chronological_water_balance_row(
                        &setup,
                        1,
                        DOWNSTREAM_POS,
                        &z_plants,
                        &columns,
                    );
                }
            }
        }
    }
}

/// Hold hydro 1's spillage above [`UPSTREAM_MIN_SPILLAGE_M3S`].
fn force_upstream_spillage(bounds: &mut ResolvedBounds, n_hydros: usize) {
    let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
        n_hydros,
        n_thermals: 0,
        n_lines: 0,
        n_pumping: 0,
        n_contracts: 0,
        n_stages: N_STAGES,
        max_blocks: BLOCK_HOURS.len(),
    });
    for (stage, by_block) in UPSTREAM_MIN_SPILLAGE_M3S.iter().enumerate() {
        for (blk, &floor) in by_block.iter().enumerate() {
            overlay
                .hydro_override_mut(UPSTREAM_POS, stage, blk)
                .expect("the overlay covers every hydro, stage and block")
                .min_spillage_m3s = Some(floor);
        }
    }
    bounds.set_block_overlay(overlay);
}

/// Train `system`, simulate its one scenario and return the hydro rows of each stage.
fn simulated_hydros(system: System) -> Vec<Vec<SimulationHydroResult>> {
    let mut setup = build_setup_in_code(system, &config());
    let mut scenarios = run_simulation(&mut setup, 1);
    assert_eq!(scenarios.len(), 1, "the study simulates one scenario");
    scenarios
        .remove(0)
        .stages
        .into_iter()
        .map(|stage| stage.hydros)
        .collect()
}

fn block_row(rows: &[SimulationHydroResult], hydro_id: i32, blk: usize) -> &SimulationHydroResult {
    rows.iter()
        .find(|r| r.hydro_id == hydro_id && r.block_id.is_some_and(|b| b as usize == blk))
        .unwrap_or_else(|| panic!("hydro {hydro_id} has a row for block {blk}"))
}

/// Hydro 1's total outflow \[m³/s\] per block, checked against the floor that forces it.
fn upstream_outflow(stage: usize, rows: &[SimulationHydroResult]) -> [f64; 2] {
    let outflow = [0, 1].map(|blk| {
        let row = block_row(rows, UPSTREAM_ID, blk);
        row.turbined_m3s + row.spillage_m3s
    });
    for (blk, q) in outflow.iter().enumerate() {
        assert!(
            *q >= UPSTREAM_MIN_SPILLAGE_M3S[stage][blk] - 1e-6,
            "stage {stage} block {blk}: the upstream plant releases {q} m3/s"
        );
    }
    outflow
}

/// derived: downstream inflow \[m³/s\] of a chronological stage. Water released over
/// `[a, b)` arrives over `[a, b) + TRAVEL_TIME_HOURS`, so a block receives every release
/// times the hours of its arrival window inside the block, over the block's hours.
/// `releases` holds the (start hour, hours, m³/s) of each upstream block on the study clock.
fn chronological_arrival(
    releases: &[(f64, f64, f64)],
    block_start_hours: f64,
    block_hours: f64,
) -> f64 {
    releases
        .iter()
        .map(|&(start, hours, q)| {
            let arrival = start + TRAVEL_TIME_HOURS;
            let overlap = (arrival + hours).min(block_start_hours + block_hours)
                - arrival.max(block_start_hours);
            q * overlap.max(0.0) / block_hours
        })
        .sum()
}

/// derived: downstream inflow \[m³/s\] of a parallel stage. With `H` the stage hours and
/// `k₀ = (H − TRAVEL_TIME_HOURS)/H`, block `b` receives `k₀·q_b` of its own stage and the
/// share `1 − k₀` of the previous stage's mean release.
fn parallel_arrival(previous: Option<[f64; 2]>, current_block: f64) -> f64 {
    let stage_hours: f64 = BLOCK_HOURS.iter().sum();
    let same_stage = (stage_hours - TRAVEL_TIME_HOURS) / stage_hours;
    let previous_mean = previous.map_or(0.0, |q| {
        (q[0] * BLOCK_HOURS[0] + q[1] * BLOCK_HOURS[1]) / stage_hours
    });
    same_stage * current_block + (1.0 - same_stage) * previous_mean
}

#[test]
fn simulated_inflow_matches_the_closed_form_in_both_block_modes() {
    let stage_hours: f64 = BLOCK_HOURS.iter().sum();
    for mode in [BlockMode::Parallel, BlockMode::Chronological] {
        let system = build_system_with_bounds(Some(TRAVEL_TIME_HOURS), mode, |bounds| {
            force_upstream_spillage(bounds, 2);
        });
        let stages = simulated_hydros(system);
        assert_eq!(stages.len(), N_STAGES);

        let mut releases = Vec::new();
        let mut previous = None;
        let mut largest_upstream_term = 0.0_f64;
        for (t, rows) in stages.iter().enumerate() {
            let outflow = upstream_outflow(t, rows);
            let stage_start = if t == 0 { 0.0 } else { stage_hours };
            let block_starts = [stage_start, stage_start + BLOCK_HOURS[0]];
            for b in 0..BLOCK_HOURS.len() {
                releases.push((block_starts[b], BLOCK_HOURS[b], outflow[b]));
            }
            for b in 0..BLOCK_HOURS.len() {
                let expected = match mode {
                    BlockMode::Parallel => parallel_arrival(previous, outflow[b]),
                    BlockMode::Chronological => {
                        chronological_arrival(&releases, block_starts[b], BLOCK_HOURS[b])
                    }
                };
                let row = block_row(rows, DOWNSTREAM_ID, b);
                assert!(
                    (row.inflow_m3s - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                    "{mode:?} stage {t} block {b}: inflow_m3s={} but the upstream \
                     releases give {expected}",
                    row.inflow_m3s
                );
                assert!(
                    row.incremental_inflow_m3s == 0.0,
                    "{mode:?} stage {t} block {b}: the downstream plant has no inflow of its own"
                );
                largest_upstream_term = largest_upstream_term.max(expected);
            }
            previous = Some(outflow);
        }
        assert!(
            largest_upstream_term > 1.0,
            "{mode:?}: power guard: the largest upstream term is {largest_upstream_term} m3/s"
        );
    }
}

/// derived: the pre-filling plant stores nothing, so the downstream plant receives, in the same
/// block, its inflow, the release of the plant above it and the diversion that reaches it:
/// `FORCED_RELEASE_M3S + q_W + DIVERTED_M3S`.
#[test]
fn simulated_inflow_counts_a_prefilling_upstream_plants_water() {
    for mode in [BlockMode::Parallel, BlockMode::Chronological] {
        let system =
            build_prefilling_system_with_bounds(false, Some(TRAVEL_TIME_HOURS), mode, |bounds| {
                force_upstream_spillage(bounds, 4);
                for stage in 0..N_STAGES {
                    let source = bounds.hydro_block_base_mut(DIVERSION_SOURCE_POS_NO_CHAIN, stage);
                    source.min_diversion_m3s = Some(DIVERTED_M3S);
                    source.max_diversion_m3s = Some(DIVERTED_M3S);
                }
            });
        let stages = simulated_hydros(system);
        assert_eq!(stages.len(), N_STAGES);
        for (t, rows) in stages.iter().enumerate() {
            for (b, q) in upstream_outflow(t, rows).into_iter().enumerate() {
                let expected = FORCED_RELEASE_M3S + q + DIVERTED_M3S;
                let row = block_row(rows, DOWNSTREAM_ID, b);
                assert!(
                    (row.inflow_m3s - expected).abs() <= 1e-9 * expected,
                    "{mode:?} stage {t} block {b}: inflow_m3s={} but the water passed \
                     through gives {expected}",
                    row.inflow_m3s
                );
            }
        }
    }
}
