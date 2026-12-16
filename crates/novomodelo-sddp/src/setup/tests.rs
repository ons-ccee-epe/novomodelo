use super::lag_points::classify_lag_points;
use super::{
    BoundaryStateRequirements, NodeId, NodePos, PhaseLibraries, PhaseLibraryRefs,
    ScenarioLibraries, SimulationCountRequest, StageInterval, StudyParams, StudySetup,
    assert_external_library_widths, bucket_arrival, build_contract_prices_per_stage,
    build_extended_arrival_dates, build_extended_delivery_dates, stage_interval, study_horizon_end,
    validate_par_shape,
};
use crate::SddpError;
use crate::block_clock::M3S_TO_HM3;
use crate::build_generic_constraint_echo;
use crate::hydro_models::{PrepareHydroModelsResult, ProductionModelSet, ResolvedProductionModel};
use crate::lp::builder::StageGeometry;
use crate::lp::indexer::{
    AnticipatedPlants, ChainRuleSlots, LagPointMode, LagPointRule, StateSpace, ThermalSys,
};
use crate::simulation::SimulationScenarioResult;
use crate::test_support;
use crate::test_support::builders::{
    self, BusSpec, ContractSpec, HydroSpec, NcsSpec, StageSpec, ThermalSpec,
};
use crate::time_value::{DeliveryCalendar, WaterDeliveryBasis};
use novomodelo_io::constraints::ScenarioLayer;
use novomodelo_io::test_support::{case_artifacts_for_partial_case, owned_piece_defaults};
use novomodelo_stochastic::par::precompute::PrecomputedPar;
use novomodelo_stochastic::season_cast::StageCalendar;
use novomodelo_stochastic::test_support::WarnRecorder;
use novomodelo_stochastic::{ExternalScenarioLibrary, HistoricalScenarioLibrary};

use chrono::{Duration, NaiveDate};
use novomodelo_core::test_support::{LoadSpec, make_load};
use novomodelo_core::{
    BlockBoundsCountsSpec, BoundsCountsSpec, BoundsDefaults, BusStagePenalties,
    ContractBlockBounds, ContractBlockOverride, HydroBlockBounds, HydroPenalties, HydroStageBounds,
    LineBlockBounds, LineStagePenalties, NcsStagePenalties, PenaltiesCountsSpec, PenaltiesDefaults,
    PumpingBlockBounds, ResolvedBlockBounds, ResolvedBounds, ResolvedLoadFactors,
    ResolvedPenalties, ThermalBlockBounds,
};
use novomodelo_core::{
    EntityId, HorizonGraph, HydroPastDefluence, InitialConditions, Load, PostStudyStage,
    PostStudyStages, System, SystemBuilder, WaterBucketStages,
    entities::{
        bus::DeficitSegment,
        hydro::{Hydro, HydroGenerationModel},
        thermal::{AnticipatedConfig, Thermal},
    },
    scenario::{InflowHistoryRow, InflowModel, LoadModel, LoadSeriesRow, SamplingScheme},
    temporal::{
        Block, NoiseMethod, PolicyGraphType, ScenarioSourceConfig, SeasonMap, Stage,
        StageLagTransition, StageStateConfig,
    },
};
use novomodelo_io::config::{
    Config, EstimationConfig, ExportsConfig, InflowNonNegativityConfig,
    InflowNonNegativityMethod as CfgInflowMethod, InflowResidualConfig, InflowResidualDistribution,
    ModelingConfig, PolicyConfig, RawClassConfigEntry, RawSamplingScheme, RawScenarioSourceConfig,
    RowSelectionConfig, SimulationConfig as IoSimulationConfig, SimulationSelection, StoppingMode,
    StoppingRuleConfig, TrainingConfig, TrainingSelection, TrainingSolverConfig,
    UpperBoundEvaluationConfig,
};
use novomodelo_stochastic::{
    ClassSchemes, DerivedInflowSeeds, OpeningTreeInputs, build_stochastic_context,
    effective_load_moments,
};

fn loads_for(ids: &[i32]) -> Vec<Load> {
    let on_own_bus: Vec<(i32, i32)> = ids.iter().map(|&id| (id, id)).collect();
    loads_on_buses(&on_own_bus)
}

fn loads_on_buses(loads: &[(i32, i32)]) -> Vec<Load> {
    loads
        .iter()
        .map(|&(id, bus_id)| {
            make_load(LoadSpec {
                id,
                name: format!("B{id}"),
                bus_id,
            })
        })
        .collect()
}

/// Bounds and penalties are non-zero so the training tests below (e.g.
/// `train_generates_cuts_in_fcf`) solve a genuinely optimized LP with real
/// duals, not a degenerate all-zero one.
fn minimal_system(n_stages: usize) -> novomodelo_core::System {
    minimal_system_with_policy_graph(n_stages, HorizonGraph::default(), 0.0)
}

/// [`minimal_system`]'s body, generalized to accept a caller-supplied
/// `policy_graph` (a node-native or discount-override fixture, e.g.) instead
/// of always defaulting to a plain chain, and the standard deviation
/// `load_std_mw` of the load of bus 1.
#[expect(
    clippy::too_many_lines,
    clippy::items_after_statements,
    reason = "the fixture spells out one complete study inline so each assertion traces to a literal, and fixture-local helper items sit beside the entities that use them"
)]
fn minimal_system_with_policy_graph(
    n_stages: usize,
    policy_graph: HorizonGraph,
    load_std_mw: f64,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: load_std_mw,
        })
        .collect();

    let n_st = n_stages.max(1);

    fn default_hydro_bounds() -> HydroStageBounds {
        HydroStageBounds {
            min_storage_hm3: 0.0,
            max_storage_hm3: 200.0,
            filling_min_rate_m3s: 0.0,
            water_withdrawal_m3s: 0.0,
        }
    }

    fn default_hydro_block_bounds() -> HydroBlockBounds {
        HydroBlockBounds {
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            ..Default::default()
        }
    }

    fn default_hydro_penalties() -> HydroPenalties {
        HydroPenalties {
            spillage_cost: 0.01,
            diversion_cost: 0.0,
            turbined_cost: 0.0,
            storage_violation_below_cost: 500.0,
            filling_target_violation_cost: 0.0,
            turbined_violation_below_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            generation_violation_below_cost: 0.0,
            fpha_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            water_withdrawal_violation_cost: 0.0,
            water_withdrawal_violation_pos_cost: 0.0,
            water_withdrawal_violation_neg_cost: 0.0,
            evaporation_violation_pos_cost: 0.0,
            evaporation_violation_neg_cost: 0.0,
            inflow_nonnegativity_cost: 1000.0,
        }
    }

    let bounds = ResolvedBounds::new(
        &BoundsCountsSpec {
            n_hydros: 1,
            n_thermals: 1,
            n_lines: 0,
            n_pumping: 0,
            n_contracts: 0,
            n_stages: n_st,
        },
        &BoundsDefaults {
            hydro: default_hydro_bounds(),
            hydro_block: default_hydro_block_bounds(),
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

    let penalties = ResolvedPenalties::new(
        &PenaltiesCountsSpec {
            n_hydros: 1,
            n_buses: 1,
            n_lines: 0,
            n_ncs: 0,
            n_stages: n_st,
        },
        &PenaltiesDefaults {
            hydro: default_hydro_penalties(),
            bus: BusStagePenalties { excess_cost: 0.0 },
            line: LineStagePenalties { exchange_cost: 0.0 },
            ncs: NcsStagePenalties {
                curtailment_cost: 0.0,
            },
        },
    );

    SystemBuilder::new()
        .buses(vec![bus])
        .loads(loads_for(&[1]))
        .thermals(vec![thermal])
        .hydros(vec![hydro])
        .stages(stages)
        .inflow_models(inflow_models)
        .load_models(load_models)
        .bounds(bounds)
        .penalties(penalties)
        .policy_graph(policy_graph)
        .build()
        .expect("minimal_system: valid")
}

/// FPHA hydro with no VHA rows or `specific_productivity_mw_per_m3s_per_m`, so
/// the energy-conversion gate must reject it.
fn minimal_fpha_misconfigured_system(n_stages: usize) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H_FPHA_BAD".to_string(),
            max_storage_hm3: 200.0,
            generation_model: HydroGenerationModel::Fpha,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                fpha_violation_cost: 5000.0,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..n_stages {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

fn minimal_config(forward_passes: u32, max_iterations: u32) -> Config {
    Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig {
                method: CfgInflowMethod::Penalty,
            },
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: None,
        },
        training: TrainingConfig {
            enabled: true,
            tree_seed: Some(42),
            stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit {
                limit: max_iterations,
            }]),
            stopping_mode: StoppingMode::Any,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: Some(TrainingSelection::sampled(forward_passes)),
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig::default(),
        simulation: IoSimulationConfig::default(),
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    }
}

/// `inflow_scheme`/`load_scheme`/`ncs_scheme` select each class's scheme; `None`
/// leaves the class at `in_sample`.
fn minimal_config_with_schemes(
    forward_passes: u32,
    max_iterations: u32,
    inflow_scheme: Option<RawSamplingScheme>,
    load_scheme: Option<RawSamplingScheme>,
    ncs_scheme: Option<RawSamplingScheme>,
) -> Config {
    let needs_seed = [inflow_scheme, load_scheme, ncs_scheme]
        .into_iter()
        .any(|scheme| {
            matches!(
                scheme,
                Some(RawSamplingScheme::OutOfSample | RawSamplingScheme::External)
            )
        });
    let scenario_source = RawScenarioSourceConfig {
        seed: if needs_seed { Some(42) } else { None },
        historical_years: None,
        inflow: inflow_scheme.map(|scheme| RawClassConfigEntry { scheme }),
        load: load_scheme.map(|scheme| RawClassConfigEntry { scheme }),
        ncs: ncs_scheme.map(|scheme| RawClassConfigEntry { scheme }),
        openings: None,
    };
    let mut config = minimal_config(forward_passes, max_iterations);
    config.training.scenario_source = Some(scenario_source);
    config
}

#[test]
fn new_minimal_valid_system_returns_ok() {
    let system = minimal_system(2);
    let config = minimal_config(1, 10);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );
    assert!(result.is_ok(), "expected Ok, got {result:?}");
    let setup = result.unwrap();
    assert!(!setup.inputs.stage_data.stage_templates.templates.is_empty());
}

/// [`minimal_config`] training for one iteration and simulating `num_scenarios` scenarios.
fn simulation_config(num_scenarios: u32) -> Config {
    let mut config = minimal_config(1, 1);
    config.simulation = IoSimulationConfig {
        enabled: true,
        selection: Some(SimulationSelection::Sampled { num_scenarios }),
        io_channel_capacity: 8,
        ..IoSimulationConfig::default()
    };
    config
}

/// `setup` trained and then simulated, returning the scenario results.
fn train_and_simulate(mut setup: StudySetup) -> Vec<SimulationScenarioResult> {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");
    setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train");
    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("sim pool");

    let io_capacity = setup.simulation_config.io_channel_capacity.max(1);
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
    setup
        .simulate(&mut pool.workspaces, &comm, &result_tx, None, None, &[])
        .expect("simulate");
    drop(result_tx);
    drain_handle.join().expect("drain thread")
}

/// The stage-0 template as a solve from the initial state patches it, with the raw noise
/// `load_eta` on every load bus and zero elsewhere.
fn patched_stage_0_template(setup: &StudySetup, load_eta: f64) -> novomodelo_solver::StageTemplate {
    let graph = &setup.inputs.node_graph;
    let root = (0..graph.nodes.len())
        .map(NodePos)
        .find(|&pos| graph.nodes[pos].stage == super::node_graph::StageIdx(0))
        .expect("a stage-0 node");
    let mut noise = vec![0.0; setup.inputs.stochastic.dim()];
    noise[setup.inputs.stochastic.class_dimensions().load_range()].fill(load_eta);
    test_support::capture_patched_node_template_at(setup, root, &noise, &setup.inputs.initial.state)
}

/// [`minimal_system`] over two stages with the load of bus 1 at mean 100 MW and standard
/// deviation 10 MW and hydro 3 generating 1 MW per m³/s it turbines, set up with the generic
/// constraint 800 `hydro_generation(3) >= 10`, active at every stage with no table endpoint, and
/// the scenario layer `layer`.
fn setup_with_a_generic_constraint(layer: novomodelo_io::constraints::ScenarioLayer) -> StudySetup {
    setup_with_generic_constraint(hydro_3_floor(), layer)
}

/// The generic constraint 800 `hydro_generation(3) >= 10`.
fn hydro_3_floor() -> novomodelo_core::GenericConstraint {
    use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, ScalarExpr};

    GenericConstraint {
        id: EntityId(800),
        name: "gated".to_string(),
        description: None,
        expression: ConstraintExpression {
            terms: vec![LinearTerm::literal(1.0, hydro_3_generation())],
        },
        slack: None,
        bound_lower: Some(ScalarExpr::literal(10.0)),
        bound_upper: None,
    }
}

fn hydro_3_generation() -> novomodelo_core::VariableRef {
    novomodelo_core::VariableRef::HydroGeneration {
        hydro_id: EntityId(3),
        block_id: None,
        bus_id: None,
    }
}

/// [`setup_with_a_generic_constraint`] with `constraint` in place of constraint 800.
fn setup_with_generic_constraint(
    constraint: novomodelo_core::GenericConstraint,
    layer: novomodelo_io::constraints::ScenarioLayer,
) -> StudySetup {
    setup_with_generic_constraints(vec![constraint], layer, 1, &minimal_config(1, 10))
}

/// [`setup_with_generic_constraint`] with every constraint of `constraints`,
/// `branching_factor` openings per stage, over the study `config`.
fn setup_with_generic_constraints(
    constraints: Vec<novomodelo_core::GenericConstraint>,
    layer: novomodelo_io::constraints::ScenarioLayer,
    branching_factor: usize,
    config: &Config,
) -> StudySetup {
    setup_over_generic_system(
        &system_with_generic_constraints(constraints, branching_factor),
        layer,
        config,
    )
}

/// [`minimal_system`] over two stages with the load of bus 1 at mean 100 MW and standard
/// deviation 10 MW, `branching_factor` openings per stage and every constraint of `constraints`,
/// in any order, each with a bounds row without endpoints at block 0 of every one-block stage.
fn system_with_generic_constraints(
    constraints: Vec<novomodelo_core::GenericConstraint>,
    branching_factor: usize,
) -> System {
    system_with_generic_constraints_and_load(constraints, branching_factor, (100.0, 10.0))
}

/// [`system_with_generic_constraints`] with the load of bus 1 at mean `mean_mw` and standard
/// deviation `std_mw`.
fn system_with_generic_constraints_and_load(
    constraints: Vec<novomodelo_core::GenericConstraint>,
    branching_factor: usize,
    (mean_mw, std_mw): (f64, f64),
) -> System {
    let base = minimal_system_with_policy_graph(2, HorizonGraph::default(), 10.0);
    let load_models = base
        .load_models()
        .iter()
        .map(|model| LoadModel {
            load_id: model.load_id,
            stage_id: model.stage_id,
            mean_mw,
            std_mw,
        })
        .collect();
    system_with_generic_constraints_over_loads(
        &base,
        constraints,
        branching_factor,
        base.loads().to_vec(),
        load_models,
        Vec::new(),
    )
}

/// [`system_with_generic_constraints`] over `base`, with `loads`, `load_models` and `load_series`
/// as its loads, load models and load series.
fn system_with_generic_constraints_over_loads(
    base: &System,
    constraints: Vec<novomodelo_core::GenericConstraint>,
    branching_factor: usize,
    loads: Vec<Load>,
    load_models: Vec<LoadModel>,
    load_series: Vec<LoadSeriesRow>,
) -> System {
    use std::collections::HashMap;

    use novomodelo_core::ResolvedGenericConstraintBounds;

    let mut ids: Vec<i32> = constraints
        .iter()
        .map(|constraint| constraint.id.0)
        .collect();
    ids.sort_unstable();
    let id_map: HashMap<i32, usize> = ids.iter().copied().zip(0..).collect();
    let mut stages = base.stages().to_vec();
    for stage in &mut stages {
        stage.scenario_config.branching_factor = branching_factor;
    }
    SystemBuilder::new()
        .buses(base.buses().to_vec())
        .loads(loads)
        .thermals(base.thermals().to_vec())
        .hydros(base.hydros().to_vec())
        .stages(stages)
        .inflow_models(base.inflow_models().to_vec())
        .load_models(load_models)
        .load_series(load_series)
        .bounds(base.bounds().clone())
        .penalties(base.penalties().clone())
        .policy_graph(base.policy_graph().clone())
        .generic_constraints(constraints)
        .resolved_generic_bounds(ResolvedGenericConstraintBounds::new(
            &id_map,
            ids.iter()
                .flat_map(|&id| (0..2).map(move |stage_id| (id, stage_id, Some(0), None, None))),
        ))
        .build()
        .expect("adding generic constraints keeps the fixture valid")
}

/// `system`, with hydro 3 generating 1 MW per m³/s it turbines, set up over the scenario layer
/// `layer` and the study `config`.
fn setup_over_generic_system(
    system: &System,
    layer: novomodelo_io::constraints::ScenarioLayer,
    config: &Config,
) -> StudySetup {
    use std::path::Path;

    let stochastic = build_stochastic_context(
        system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");
    let params = super::StudyParams::from_config(config, Vec::new(), layer).expect("from_config");
    let mut hydro_models = PrepareHydroModelsResult::default_from_system(system);
    hydro_models.production = ProductionModelSet::new(
        vec![vec![
            ResolvedProductionModel::ConstantProductivity {
                productivity: 1.0
            };
            2
        ]],
        system.hydros(),
        2,
    );
    let sentinel = Path::new("config.json");
    StudySetup::from_broadcast_params(
        system,
        stochastic,
        params,
        hydro_models,
        &config
            .training_scenario_source(sentinel)
            .expect("training source"),
        &config
            .simulation_scenario_source(sentinel)
            .expect("simulation source"),
    )
    .expect("setup")
}

/// The scenario layer of [`setup_with_a_generic_constraint`] gating constraint 800 by
/// `bus_load_value(1) > 100`.
fn load_value_gate() -> novomodelo_io::constraints::ScenarioLayer {
    load_value_gate_at(novomodelo_io::constraints::scenario::CompareOp::Gt, 100.0)
}

/// The scenario layer gating constraint 800 by `bus_load_value(1) <op> threshold`.
fn load_value_gate_at(
    op: novomodelo_io::constraints::scenario::CompareOp,
    threshold: f64,
) -> novomodelo_io::constraints::ScenarioLayer {
    use novomodelo_core::ScalarExpr;
    use novomodelo_io::constraints::ConstraintScenario;
    use novomodelo_io::constraints::scenario::{DataAtom, ResolvedCondition};

    novomodelo_io::constraints::ScenarioLayer {
        data_atoms: vec![(
            EntityId(1000),
            DataAtom::BusLoadValue {
                bus_id: EntityId(1),
                block_id: None,
            },
        )],
        constraints: vec![ConstraintScenario {
            constraint_id: EntityId(800),
            active_when: Some(ResolvedCondition::Compare {
                lhs: ScalarExpr::param(EntityId(1000)),
                op,
                rhs: ScalarExpr::literal(threshold),
            }),
            endpoint_shift: None,
        }],
        ..Default::default()
    }
}

#[test]
fn the_stage_context_lends_the_generic_row_owner() {
    let setup = setup_with_a_generic_constraint(load_value_gate());
    let ctx = setup.inputs.stage_ctx();
    assert!(std::ptr::eq(
        ctx.resolved_generic_coefficients,
        &raw const setup.inputs.stage_data.resolved_generic_coefficients
    ));
    assert_eq!(
        ctx.resolved_generic_coefficients
            .per_solve_tables()
            .conditions
            .len(),
        1
    );

    let setup =
        setup_with_a_generic_constraint(novomodelo_io::constraints::ScenarioLayer::default());
    let ctx = setup.inputs.stage_ctx();
    assert!(
        ctx.resolved_generic_coefficients
            .per_solve_tables()
            .conditions
            .is_empty()
    );
    assert!(
        ctx.geometry_per_stage
            .iter()
            .all(|geometry| geometry.per_solve_rows.is_empty())
    );
}

/// derived: load 1 is the noise member of bus 1 and load 2 a series load of bus 1, so bus 1 is
/// patched with the sum of both and a read of `bus_load_value(1)` takes that bus at slot 0 of the
/// patched buses.
#[test]
fn a_bus_load_read_of_a_mixed_bus_reads_the_bus_sum() {
    use novomodelo_core::{GenericConstraint, ScalarExpr};
    use novomodelo_io::constraints::scenario::DataAtom;

    use crate::policy::resolved_generic_coefficients::LoadSource;

    let base = minimal_system_with_policy_graph(2, HorizonGraph::default(), 10.0);
    let mut loads = base.loads().to_vec();
    loads.extend(loads_on_buses(&[(2, 1)]));
    let system = system_with_generic_constraints_over_loads(
        &base,
        vec![GenericConstraint {
            bound_upper: Some(ScalarExpr::param(EntityId(1000))),
            ..hydro_3_floor()
        }],
        1,
        loads,
        base.load_models().to_vec(),
        vec![series_row(2, 0, 40.0), series_row(2, 1, 40.0)],
    );
    let layer = ScenarioLayer {
        data_atoms: vec![(
            EntityId(1000),
            DataAtom::BusLoadValue {
                bus_id: EntityId(1),
                block_id: None,
            },
        )],
        ..ScenarioLayer::default()
    };

    let setup = setup_over_generic_system(&system, layer, &minimal_config(1, 10));

    let stage_data = &setup.inputs.stage_data;
    assert_eq!(stage_data.stage_templates.load_bus_terms.n_buses(), 1);
    assert_eq!(stage_data.stage_templates.load_bus_terms.terms(0).len(), 2);
    let tables = stage_data.resolved_generic_coefficients.per_solve_tables();
    assert_eq!(tables.load_buses.len(), 1);
    let (bus, source) = tables.load_buses[0];
    assert_eq!(bus, EntityId(1));
    assert!(matches!(source, LoadSource::Patched { slot: 0 }));
}

/// derived: bus 1 loads a deterministic 5775 MW, which its load-balance row holds scaled by
/// `s = 1/sqrt(5·21.07)`, and `5775·s/s` is not 5775; the solve reads the unscaled load, so the
/// gate `bus_load_value(1) >= 5775` holds and the row takes its operator's bound 10.
#[test]
fn a_gate_at_a_deterministic_load_holds_under_a_non_dyadic_row_scale() {
    use crate::lp::indexer::{BlockIdx, BusSys};
    use novomodelo_io::constraints::scenario::CompareOp;

    let s = 1.0 / (5.0_f64 * 21.07).sqrt();
    assert_ne!(5775.0 * s / s, 5775.0);
    let mut setup = setup_over_generic_system(
        &system_with_generic_constraints_and_load(vec![hydro_3_floor()], 1, (5775.0, 0.0)),
        load_value_gate_at(CompareOp::Ge, 5775.0),
        &minimal_config(1, 10),
    );
    let stage_templates = &mut setup.inputs.stage_data.stage_templates;
    assert_eq!(stage_templates.deterministic_loads_per_stage[0], [5775.0]);
    let geometry = &stage_templates.geometry_per_stage[0];
    let [row] = geometry.per_solve_rows.as_slice() else {
        panic!(
            "one row per block of the one-block stage: {:?}",
            geometry.per_solve_rows
        );
    };
    let r = row.row;
    let load_row = geometry.load_balance_row(BusSys::new(0), BlockIdx::new(0));
    let template = &mut stage_templates.templates[0];
    if template.row_scale.is_empty() {
        template.row_scale = vec![1.0; template.num_rows];
    }
    template.row_scale[load_row] = s;
    template.row_lower[load_row] = 5775.0 * s;
    template.row_upper[load_row] = 5775.0 * s;
    template.row_lower[r] = 0.0;
    template.row_upper[r] = 0.0;
    let scale = template.row_scale[r];

    let patched = patched_stage_0_template(&setup, 0.0);

    assert_eq!(
        (patched.row_lower[r], patched.row_upper[r]),
        (10.0 * scale, f64::INFINITY)
    );
}

/// derived: bus 1 loads a deterministic 0 MW, so the upper bound `1000 / bus_load_value(1)` of
/// constraint 800 is `+inf` at every solve: training stops at its first, the forward solve of
/// stage 0 at iteration 1 and scenario 0, and a simulation at the solve of stage 0 of scenario 0.
#[test]
fn a_bound_a_zero_load_makes_non_finite_stops_the_solve_that_reads_it() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_core::{GenericConstraint, ScalarExpr};
    use novomodelo_io::constraints::scenario::DataAtom;
    use novomodelo_solver::ActiveSolver;

    use crate::SimulationError;

    let constraint = GenericConstraint {
        bound_upper: Some(ScalarExpr::literal(1000.0) / ScalarExpr::param(EntityId(1000))),
        ..hydro_3_floor()
    };
    let layer = ScenarioLayer {
        data_atoms: vec![(
            EntityId(1000),
            DataAtom::BusLoadValue {
                bus_id: EntityId(1),
                block_id: None,
            },
        )],
        ..ScenarioLayer::default()
    };
    let system = system_with_generic_constraints_and_load(vec![constraint], 1, (0.0, 0.0));
    let setup = |config: &Config| setup_over_generic_system(&system, layer.clone(), config);

    let mut training = setup(&minimal_config(1, 10));
    assert_eq!(
        training
            .inputs
            .stage_data
            .stage_templates
            .deterministic_loads_per_stage[0],
        [0.0]
    );
    let mut solver = ActiveSolver::new().expect("solver");
    let outcome = training
        .train(&mut solver, &LocalBackend, 1, ActiveSolver::new, None, None)
        .expect("train");
    let Some(err) = outcome.error else {
        panic!("training must stop at the non-finite bound");
    };
    assert_eq!(outcome.result.iterations, 0);
    assert!(
        matches!(
            err,
            SddpError::NonFiniteGenericConstraint {
                constraint_id: 800,
                location: "the upper bound",
                value,
                stage: 0,
                block: 0,
                iteration: 1,
                scenario: 0,
            } if value == f64::INFINITY
        ),
        "{err:?}"
    );

    let simulation = setup(&simulation_config(1));
    let mut pool = simulation
        .create_workspace_pool(&LocalBackend, 1, ActiveSolver::new)
        .expect("sim pool");
    let (result_tx, _result_rx) = std::sync::mpsc::sync_channel(8);
    let Err(err) = simulation.simulate(
        &mut pool.workspaces,
        &LocalBackend,
        &result_tx,
        None,
        None,
        &[],
    ) else {
        panic!("simulation must stop at the non-finite bound");
    };
    let stage_0_id = u32::try_from(system.stages()[0].id).expect("a study stage id");
    assert!(
        matches!(
            err,
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 0,
                stage_id,
                block: 0,
                constraint_id: 800,
                location: "the upper bound",
                value,
            } if stage_id == stage_0_id && value == f64::INFINITY
        ),
        "{err:?}"
    );
}

/// derived: the load of bus 1 is `100 + 10η`: 120 at `η = +2`, where the condition holds and the
/// row takes its operator's bound 10, and 80 at `η = -2`, where it is open. The template's own
/// bounds on the row are cleared first, so only the solve's patch can write them.
#[test]
fn the_stage_solve_writes_the_bounds_of_the_generic_rows_it_gates() {
    let mut setup = setup_with_a_generic_constraint(load_value_gate());
    let stage_templates = &mut setup.inputs.stage_data.stage_templates;
    let [row] = stage_templates.geometry_per_stage[0]
        .per_solve_rows
        .as_slice()
    else {
        panic!(
            "one row per block of the one-block stage: {:?}",
            stage_templates.geometry_per_stage[0].per_solve_rows
        );
    };
    let entry = &stage_templates.generic_constraint_row_entries[0][row.entry];
    assert_eq!((entry.entity_id, entry.block_idx), (800, 0));
    assert_eq!(row.base_lower, None);
    let r = row.row;
    let template = &mut stage_templates.templates[0];
    let scale = template.row_scale.get(r).copied().unwrap_or(1.0);
    assert_eq!(
        (template.row_lower[r], template.row_upper[r]),
        (10.0 * scale, f64::INFINITY)
    );
    template.row_lower[r] = 0.0;
    template.row_upper[r] = 0.0;

    let active = patched_stage_0_template(&setup, 2.0);
    let inactive = patched_stage_0_template(&setup, -2.0);

    assert_eq!(
        (active.row_lower[r], active.row_upper[r]),
        (10.0 * scale, f64::INFINITY)
    );
    assert_eq!(
        (inactive.row_lower[r], inactive.row_upper[r]),
        (f64::NEG_INFINITY, f64::INFINITY)
    );
    assert_only_the_row_bounds_differ(&active, &inactive);
}

/// derived: the load of bus 1 is `100 + 10η`, so [`load_value_gate`] holds where a solve draws
/// `η > 0`: the row of the gated constraint 800 then takes its operator's bound 10, and is open
/// otherwise. Constraint 801 reads no scenario data, so no solve bounds its row and it reports
/// nothing. Four openings per stage put the eight scenarios on both sides of the gate.
#[test]
fn the_simulation_reports_the_activation_of_the_generic_rows_a_solve_bounds() {
    use novomodelo_core::{ConstraintExpression, GenericConstraint, LinearTerm, ScalarExpr};

    let capped = |id, cap| GenericConstraint {
        id: EntityId(id),
        name: format!("cap {id}"),
        description: None,
        expression: ConstraintExpression {
            terms: vec![LinearTerm::literal(1.0, hydro_3_generation())],
        },
        slack: None,
        bound_lower: None,
        bound_upper: Some(ScalarExpr::literal(cap)),
    };
    let scenarios = train_and_simulate(setup_with_generic_constraints(
        vec![capped(800, 10.0), capped(801, 1000.0)],
        load_value_gate(),
        4,
        &simulation_config(8),
    ));

    assert_eq!(scenarios.len(), 8);
    let mut seen = [false; 2];
    for scenario in &scenarios {
        assert_eq!(scenario.stages.len(), 2);
        for stage in &scenario.stages {
            let [record] = stage.generic_activation.as_slice() else {
                panic!(
                    "one record per stage of one block: {:?}",
                    stage.generic_activation
                );
            };
            assert_eq!(
                (record.stage_id, record.block_id, record.constraint_id),
                (stage.stage_id, Some(0), 800)
            );
            let [bus] = stage.buses.as_slice() else {
                panic!("one bus: {:?}", stage.buses);
            };
            assert_eq!(record.active, bus.load_mw > 100.0, "{record:?} {bus:?}");
            let bounds = if record.active {
                (None, Some(10.0))
            } else {
                (None, None)
            };
            assert_eq!((record.bound_lower, record.bound_upper), bounds);
            seen[usize::from(record.active)] = true;
        }
    }
    assert_eq!(seen, [true, true], "scenarios on both sides of the gate");
}

/// derived: hydro 3 turbines at most 100 m³/s at 1 MW per m³/s, so the soft constraint 800
/// `hydro_generation(3) >= 1000` is short wherever [`load_value_gate`] holds, `load > 100`;
/// where it fails the row is open and its slack, still priced, stays 0. Four openings per stage
/// put the eight scenarios on both sides of the gate.
#[test]
fn the_generic_violation_cost_closes_over_the_rows_a_solve_bounds() {
    use novomodelo_core::{
        ConstraintExpression, GenericConstraint, LinearTerm, PenaltyBasis, ScalarExpr, SlackConfig,
    };

    let scenarios = train_and_simulate(setup_with_generic_constraints(
        vec![GenericConstraint {
            id: EntityId(800),
            name: "short".to_string(),
            description: None,
            expression: ConstraintExpression {
                terms: vec![LinearTerm::literal(1.0, hydro_3_generation())],
            },
            slack: Some(SlackConfig {
                penalty: 100.0,
                penalty_basis: PenaltyBasis::PerHour,
            }),
            bound_lower: Some(ScalarExpr::literal(1000.0)),
            bound_upper: None,
        }],
        load_value_gate(),
        4,
        &simulation_config(8),
    ));

    assert_eq!(scenarios.len(), 8);
    let mut seen = [false; 2];
    for scenario in &scenarios {
        assert_eq!(scenario.stages.len(), 2);
        for stage in &scenario.stages {
            let [violation] = stage.generic_violations.as_slice() else {
                panic!(
                    "one record per stage of one block: {:?}",
                    stage.generic_violations
                );
            };
            assert_eq!(
                (violation.stage_id, violation.constraint_id),
                (stage.stage_id, 800)
            );
            let [bus] = stage.buses.as_slice() else {
                panic!("one bus: {:?}", stage.buses);
            };
            let active = bus.load_mw > 100.0;
            if active {
                assert!(
                    violation.slack_value != 0.0 && violation.slack_cost > 0.0,
                    "{violation:?} {bus:?}"
                );
            } else {
                assert_eq!(
                    (violation.slack_value, violation.slack_cost),
                    (0.0, 0.0),
                    "{violation:?} {bus:?}"
                );
            }
            seen[usize::from(active)] = true;

            let cost = &stage.costs[0];
            let slack_cost: f64 = stage.generic_violations.iter().map(|v| v.slack_cost).sum();
            assert!(
                (slack_cost - cost.generic_violation_cost).abs()
                    <= 1e-9 * cost.generic_violation_cost.abs().max(1.0),
                "Σ slack_cost {slack_cost} must close to {}",
                cost.generic_violation_cost
            );
        }
    }
    assert_eq!(seen, [true, true], "scenarios on both sides of the gate");
}

/// 10 times the 500 $/`MWh` deficit of bus 1, charged per hour of the row.
const TEN_DEFICITS_PER_HOUR: novomodelo_core::SlackConfig = novomodelo_core::SlackConfig {
    penalty: 5000.0,
    penalty_basis: novomodelo_core::PenaltyBasis::PerHour,
};

/// Generic constraint `id`, named `constraint_<id>`, over `terms`, relaxed by `slack`, within
/// `lower` and `upper`.
fn generic_constraint(
    id: i32,
    terms: Vec<novomodelo_core::LinearTerm>,
    slack: Option<novomodelo_core::SlackConfig>,
    lower: Option<novomodelo_core::ScalarExpr>,
    upper: Option<novomodelo_core::ScalarExpr>,
) -> novomodelo_core::GenericConstraint {
    novomodelo_core::GenericConstraint {
        id: EntityId(id),
        name: format!("constraint_{id}"),
        description: None,
        expression: novomodelo_core::ConstraintExpression { terms },
        slack,
        bound_lower: lower,
        bound_upper: upper,
    }
}

fn only_hydro_3_generation() -> Vec<novomodelo_core::LinearTerm> {
    vec![novomodelo_core::LinearTerm::literal(
        1.0,
        hydro_3_generation(),
    )]
}

/// The entry gating constraint `constraint_id` by `bus_load_value(1) <= threshold`, the load
/// read through data atom 1000.
fn active_while_load_value_at_most(
    constraint_id: i32,
    threshold: f64,
) -> novomodelo_io::constraints::ConstraintScenario {
    use novomodelo_core::ScalarExpr;
    use novomodelo_io::constraints::scenario::{CompareOp, ResolvedCondition};

    novomodelo_io::constraints::ConstraintScenario {
        constraint_id: EntityId(constraint_id),
        active_when: Some(ResolvedCondition::Compare {
            lhs: ScalarExpr::param(EntityId(1000)),
            op: CompareOp::Le,
            rhs: ScalarExpr::literal(threshold),
        }),
        endpoint_shift: None,
    }
}

/// derived: hydro 3 turbines at most 100 m³/s at 1 MW per m³/s, so the soft constraint 800
/// `hydro_generation(3) >= 1000` is short in every block, and its slack costs its 5000 $/`MWh`
/// over the 744 h of the stage's single block.
#[test]
fn a_generic_slack_reaches_the_simulation_cost_breakdown() {
    const BLOCK_HOURS: f64 = 744.0;
    let scenarios = train_and_simulate(setup_with_generic_constraints(
        vec![generic_constraint(
            800,
            only_hydro_3_generation(),
            Some(TEN_DEFICITS_PER_HOUR),
            Some(novomodelo_core::ScalarExpr::literal(1000.0)),
            None,
        )],
        novomodelo_io::constraints::ScenarioLayer::default(),
        1,
        &simulation_config(2),
    ));

    assert_eq!(scenarios.len(), 2);
    for scenario in &scenarios {
        assert_eq!(scenario.stages.len(), 2);
        for stage in &scenario.stages {
            let [violation] = stage.generic_violations.as_slice() else {
                panic!("one record per stage: {:?}", stage.generic_violations);
            };
            assert_eq!(
                (violation.constraint_id, violation.block_id),
                (800, Some(0))
            );
            assert!(violation.slack_value > 0.0, "{violation:?}");
            let expected = violation.slack_value * TEN_DEFICITS_PER_HOUR.penalty * BLOCK_HOURS;
            assert!(
                (violation.slack_cost - expected).abs() <= 1e-9 * expected,
                "{violation:?} must cost {expected}"
            );

            let cost = &stage.costs[0];
            assert_eq!(cost.generic_violation_cost, violation.slack_cost);
            let breakdown = cost.thermal_cost
                + cost.anticipated_thermal_cost
                + cost.contract_cost
                + cost.deficit_cost
                + cost.excess_cost
                + cost.storage_violation_cost
                + cost.filling_target_cost
                + cost.hydro_violation_cost
                + cost.inflow_penalty_cost
                + cost.generic_violation_cost
                + cost.spillage_cost
                + cost.turbined_cost
                + cost.curtailment_cost
                + cost.exchange_cost
                + cost.pumping_cost;
            assert!(
                (breakdown - cost.immediate_cost).abs() <= 1e-9 * cost.immediate_cost.abs(),
                "Σ(breakdown) {breakdown} must close to immediate_cost {}",
                cost.immediate_cost
            );
        }
    }
}

/// Constraints 800 `hydro_generation(3) <= 10`, active while `bus_load_value(1) <= 1e9`, and
/// 801 `hydro_generation(3) <= 5`, active while `bus_load_value(1) <= 0`, both soft, declared in
/// reverse when `reversed`, trained and simulated over two scenarios.
fn simulate_two_gated_generic_rows(reversed: bool) -> Vec<SimulationScenarioResult> {
    use novomodelo_core::ScalarExpr;
    use novomodelo_io::constraints::scenario::DataAtom;

    let capped = |id, cap| {
        generic_constraint(
            id,
            only_hydro_3_generation(),
            Some(TEN_DEFICITS_PER_HOUR),
            None,
            Some(ScalarExpr::literal(cap)),
        )
    };
    let mut constraints = vec![capped(800, 10.0), capped(801, 5.0)];
    if reversed {
        constraints.reverse();
    }
    train_and_simulate(setup_with_generic_constraints(
        constraints,
        novomodelo_io::constraints::ScenarioLayer {
            data_atoms: vec![(
                EntityId(1000),
                DataAtom::BusLoadValue {
                    bus_id: EntityId(1),
                    block_id: None,
                },
            )],
            constraints: vec![
                active_while_load_value_at_most(800, 1e9),
                active_while_load_value_at_most(801, 0.0),
            ],
            ..Default::default()
        },
        1,
        &simulation_config(2),
    ))
}

/// derived: the load of bus 1 is `100 + 10η`, positive and below 1e9 at every draw, so
/// `bus_load_value(1) <= 1e9` holds and `bus_load_value(1) <= 0` does not, at every stage of
/// every scenario; an inactive row is open on both sides, an active one keeps the 10 MW of its
/// constraint.
#[test]
fn the_simulation_reports_the_activation_of_every_gated_generic_row() {
    let scenarios = simulate_two_gated_generic_rows(false);

    assert_eq!(scenarios.len(), 2);
    for scenario in &scenarios {
        assert_eq!(scenario.stages.len(), 2);
        for stage in &scenario.stages {
            let [bus] = stage.buses.as_slice() else {
                panic!("one bus: {:?}", stage.buses);
            };
            assert!(bus.load_mw > 0.0 && bus.load_mw <= 1e9, "{bus:?}");
            let [active, inactive] = stage.generic_activation.as_slice() else {
                panic!("one record per gated row: {:?}", stage.generic_activation);
            };

            assert_eq!(
                (active.stage_id, active.block_id, active.constraint_id),
                (stage.stage_id, Some(0), 800)
            );
            assert!(active.active, "{active:?}");
            assert_eq!((active.bound_lower, active.bound_upper), (None, Some(10.0)));

            assert_eq!(
                (inactive.stage_id, inactive.block_id, inactive.constraint_id),
                (stage.stage_id, Some(0), 801)
            );
            assert!(!inactive.active, "{inactive:?}");
            assert_eq!((inactive.bound_lower, inactive.bound_upper), (None, None));
        }
    }
}

#[test]
fn generic_activation_is_declaration_order_invariant() {
    let declared = simulate_two_gated_generic_rows(false);
    let reversed = simulate_two_gated_generic_rows(true);

    assert_eq!(declared.len(), reversed.len());
    for (declared, reversed) in declared.iter().zip(&reversed) {
        assert_eq!(declared.scenario_id, reversed.scenario_id);
        assert_eq!(declared.stages.len(), reversed.stages.len());
        for (declared, reversed) in declared.stages.iter().zip(&reversed.stages) {
            assert_eq!(declared.generic_activation.len(), 2);
            assert_eq!(declared.generic_activation, reversed.generic_activation);
        }
    }
}

/// Constraints 800 `hydro_generation(3) <= hydro_availability(3)`, active while
/// `bus_load_value(1) <= 1e9`, 801 `hydro_generation(3) <= bus_load_value(1)` without a
/// condition and 802 `hydro_generation(3) <= 5`, active while `bus_load_value(1) <= 0`, all
/// soft, declared in reverse when `reversed`, with the system that carries them, set up.
fn generic_echo_setup(reversed: bool) -> (System, StudySetup) {
    use novomodelo_core::ScalarExpr;
    use novomodelo_io::constraints::scenario::{AvailabilityAtom, DataAtom};

    let capped = |id, cap| {
        generic_constraint(
            id,
            only_hydro_3_generation(),
            Some(TEN_DEFICITS_PER_HOUR),
            None,
            Some(cap),
        )
    };
    let mut constraints = vec![
        capped(800, ScalarExpr::param(EntityId(1002))),
        capped(801, ScalarExpr::param(EntityId(1001))),
        capped(802, ScalarExpr::literal(5.0)),
    ];
    if reversed {
        constraints.reverse();
    }
    let system = system_with_generic_constraints(constraints, 1);
    let setup = setup_over_generic_system(
        &system,
        novomodelo_io::constraints::ScenarioLayer {
            data_atoms: vec![
                (
                    EntityId(1000),
                    DataAtom::BusLoadValue {
                        bus_id: EntityId(1),
                        block_id: None,
                    },
                ),
                (
                    EntityId(1001),
                    DataAtom::BusLoadValue {
                        bus_id: EntityId(1),
                        block_id: None,
                    },
                ),
            ],
            availability_atoms: vec![(
                EntityId(1002),
                AvailabilityAtom {
                    hydro_id: EntityId(3),
                    block_id: None,
                },
            )],
            selectors: Vec::new(),
            constraints: vec![
                active_while_load_value_at_most(800, 1e9),
                active_while_load_value_at_most(802, 0.0),
            ],
        },
        &minimal_config(1, 10),
    );
    (system, setup)
}

/// derived: the mirror unit group of hydro 3 declares its 250 MW, so `hydro_availability(3)` reads
/// 250 at both stages (ids 0 and 1, one block each) and is the upper bound of 800; 801 reads the
/// load of bus 1, which a solve evaluates, so its bound has no static value; every row carries its
/// constraint's slack of 5000 $/`MWh`, charged per hour.
#[test]
fn the_generic_echo_reflects_terms_bounds_conditions_and_plant_capacities() {
    const CAPACITY: f64 = 250.0;
    let (system, setup) = generic_echo_setup(false);

    let echo = build_generic_constraint_echo(&setup, &system).unwrap();

    assert_eq!(
        (echo.rows.len(), echo.terms.len(), echo.data_reads.len()),
        (6, 6, 2)
    );
    let order = |key: &novomodelo_io::GenericConstraintEchoKey| {
        (key.constraint_id, key.stage_id, key.block_id)
    };
    for keys in [
        echo.rows.iter().map(|r| order(&r.key)).collect::<Vec<_>>(),
        echo.terms.iter().map(|t| order(&t.key)).collect(),
        echo.data_reads.iter().map(|d| order(&d.key)).collect(),
    ] {
        assert!(keys.is_sorted(), "{keys:?}");
    }
    for row in &echo.rows {
        assert_eq!(
            row.constraint_name,
            format!("constraint_{}", row.key.constraint_id)
        );
        assert_eq!(row.key.block_id, Some(0));
        assert_eq!(row.slack, Some(TEN_DEFICITS_PER_HOUR));
        assert_eq!(row.bound_lower, None);
        assert!(!row.lower_per_solve);
        assert_eq!(row.derived_shape, "cap");
    }
    for stage_id in 0..2 {
        let at = |key: &novomodelo_io::GenericConstraintEchoKey, constraint_id| {
            key.constraint_id == constraint_id && key.stage_id == stage_id
        };
        let row = |constraint_id| {
            echo.rows
                .iter()
                .find(|r| at(&r.key, constraint_id))
                .unwrap()
        };
        let terms = |constraint_id| {
            echo.terms
                .iter()
                .filter(|t| at(&t.key, constraint_id))
                .collect::<Vec<_>>()
        };

        let [generation] = terms(800)[..] else {
            panic!("one term: {:?}", terms(800));
        };
        assert_eq!(generation.term_index, 0);
        assert_eq!(generation.variable_kind, "hydro_generation");
        assert_eq!(
            generation.variable,
            "hydro_generation(id=3, bus=all, block=all)"
        );
        assert_eq!(
            (
                generation.variable_entity_id,
                generation.variable_block_id,
                generation.variable_bus_id
            ),
            (3, None, None)
        );
        assert_eq!(generation.coefficient, 1.0);
        assert_eq!(row(800).bound_upper, Some(CAPACITY));
        assert!(!row(800).upper_per_solve);
        assert!(row(800).has_active_when);
        let reads: Vec<_> = echo.data_reads.iter().filter(|d| at(&d.key, 800)).collect();
        let [capacity] = reads[..] else {
            panic!("one capacity read: {reads:?}");
        };
        assert_eq!(
            (
                capacity.data_kind.as_str(),
                capacity.data_entity_id,
                capacity.data_block_id
            ),
            ("hydro_availability", 3, None)
        );
        assert_eq!(capacity.value, CAPACITY);

        let [load] = terms(801)[..] else {
            panic!("one term: {:?}", terms(801));
        };
        assert_eq!(load.term_index, 0);
        assert_eq!(load.coefficient, 1.0);
        assert_eq!(row(801).bound_upper, None);
        assert!(row(801).upper_per_solve);
        assert!(!row(801).has_active_when);

        assert_eq!(terms(802).len(), 1);
        assert_eq!(row(802).bound_upper, Some(5.0));
        assert!(!row(802).upper_per_solve);
        assert!(row(802).has_active_when);
    }
}

#[test]
fn the_generic_echo_is_declaration_order_invariant() {
    let (system, setup) = generic_echo_setup(false);
    let declared = build_generic_constraint_echo(&setup, &system).unwrap();
    let (system, setup) = generic_echo_setup(true);
    let reversed = build_generic_constraint_echo(&setup, &system).unwrap();

    assert_eq!(
        (
            declared.rows.len(),
            declared.terms.len(),
            declared.data_reads.len()
        ),
        (6, 6, 2)
    );
    assert_eq!(format!("{declared:?}"), format!("{reversed:?}"));
}

#[test]
fn the_generic_echo_of_a_setup_without_constraints_is_empty() {
    let system = system_with_generic_constraints(Vec::new(), 1);
    let setup = setup_over_generic_system(
        &system,
        novomodelo_io::constraints::ScenarioLayer::default(),
        &minimal_config(1, 10),
    );

    assert_eq!(
        build_generic_constraint_echo(&setup, &system).unwrap(),
        novomodelo_io::GenericConstraintEcho::default()
    );
}

/// derived: a constraint with no variable and no capacity, `0 <= 5`, holds one row per stage,
/// bounded above by 5, and no term or data read.
#[test]
fn the_generic_echo_of_a_constraint_with_no_term_and_no_capacity_has_only_its_rows() {
    let system = system_with_generic_constraints(
        vec![generic_constraint(
            804,
            Vec::new(),
            Some(TEN_DEFICITS_PER_HOUR),
            None,
            Some(novomodelo_core::ScalarExpr::literal(5.0)),
        )],
        1,
    );
    let setup = setup_over_generic_system(
        &system,
        novomodelo_io::constraints::ScenarioLayer::default(),
        &minimal_config(1, 10),
    );

    let echo = build_generic_constraint_echo(&setup, &system).unwrap();

    assert_eq!(echo.rows.len(), 2);
    for (row, stage_id) in echo.rows.iter().zip(0..) {
        assert_eq!(
            (row.key.constraint_id, row.key.stage_id, row.key.block_id),
            (804, stage_id, Some(0))
        );
        assert_eq!(row.bound_upper, Some(5.0));
    }
    assert!(echo.terms.is_empty());
    assert!(echo.data_reads.is_empty());
}

/// derived: the load of bus 1 is `100 + 10η`: 100 at `η = 0`, 80 at `η = -2` and 120 at `η = +2`,
/// so the upper bound of `hydro_generation(3) <= 200 - bus_load_value(1)` is `200 - 100`,
/// `200 - 80` and `200 - 120`. The template's own bounds on the row are cleared first, so only the
/// solve's patch can write them.
#[test]
fn the_stage_solve_bounds_a_generic_row_by_the_load_value_of_its_bus() {
    use novomodelo_core::ScalarExpr;
    use novomodelo_io::constraints::scenario::DataAtom;

    let mut setup = setup_with_generic_constraint(
        generic_constraint(
            800,
            only_hydro_3_generation(),
            Some(TEN_DEFICITS_PER_HOUR),
            None,
            Some(ScalarExpr::literal(200.0) - ScalarExpr::param(EntityId(1000))),
        ),
        novomodelo_io::constraints::ScenarioLayer {
            data_atoms: vec![(
                EntityId(1000),
                DataAtom::BusLoadValue {
                    bus_id: EntityId(1),
                    block_id: None,
                },
            )],
            ..Default::default()
        },
    );
    let stage_templates = &mut setup.inputs.stage_data.stage_templates;
    let [row] = stage_templates.geometry_per_stage[0]
        .per_solve_rows
        .as_slice()
    else {
        panic!(
            "one row per block of the one-block stage: {:?}",
            stage_templates.geometry_per_stage[0].per_solve_rows
        );
    };
    let r = row.row;
    stage_templates.templates[0].row_lower[r] = 0.0;
    stage_templates.templates[0].row_upper[r] = 0.0;

    for (load_eta, load) in [(0.0, 100.0), (-2.0, 80.0), (2.0, 120.0)] {
        let template = patched_stage_0_template(&setup, load_eta);

        let scale = template.row_scale.get(r).copied().unwrap_or(1.0);
        assert_eq!(
            (template.row_lower[r], template.row_upper[r]),
            (f64::NEG_INFINITY, (200.0 - load) * scale),
            "load {load}"
        );
    }
}

/// derived: the load of bus 1 is `100 + 10η`, so [`load_value_gate`] holds at `η = +2` and fails
/// at `η = -2`. A full hydro 3 spills, at a cost, the inflow it cannot turbine under the gated
/// row, so the row binds the first solve; the second takes the open row's bounds and the first
/// solve's basis and must reach the optimum a fresh solver finds.
#[test]
fn a_flipped_generic_activation_keeps_the_warm_start_valid() {
    use novomodelo_solver::{ActiveSolver, Basis, SolverInterface};

    let setup = with_hydro_3_full(setup_with_generic_constraint(
        generic_constraint(
            800,
            only_hydro_3_generation(),
            Some(TEN_DEFICITS_PER_HOUR),
            None,
            Some(novomodelo_core::ScalarExpr::literal(10.0)),
        ),
        load_value_gate(),
    ));
    let [row] = setup.inputs.stage_data.stage_templates.geometry_per_stage[0]
        .per_solve_rows
        .as_slice()
    else {
        panic!("one gated row");
    };
    let r = row.row;
    let active = patched_stage_0_template(&setup, 2.0);
    let inactive = patched_stage_0_template(&setup, -2.0);
    let scale = active.row_scale.get(r).copied().unwrap_or(1.0);
    assert_eq!(active.row_upper[r], 10.0 * scale);
    assert_eq!(inactive.row_upper[r], f64::INFINITY);

    let mut solver = ActiveSolver::new().expect("solver");
    solver.load_model(&active);
    let gated_dual = solver.solve(None).expect("the gated template solves").dual[r];
    assert_ne!(gated_dual, 0.0, "the gated row must bind");
    let mut basis = Basis::new(active.num_cols, active.num_rows);
    solver.get_basis(&mut basis);
    let rows: Vec<usize> = (0..inactive.num_rows).collect();
    solver.set_row_bounds(&rows, &inactive.row_lower, &inactive.row_upper);
    let warm = solver
        .solve(Some(&basis))
        .expect("the flipped template solves warm")
        .objective;

    let mut fresh = ActiveSolver::new().expect("solver");
    fresh.load_model(&inactive);
    let cold = fresh
        .solve(None)
        .expect("the flipped template solves")
        .objective;

    assert!(
        (warm - cold).abs() <= 1e-9 * cold.abs().max(1.0),
        "warm {warm}, cold {cold}"
    );
}

#[test]
fn the_load_buses_add_the_buses_of_the_noise_member_loads_to_those_of_the_load_models() {
    let system = SystemBuilder::new()
        .buses(
            [1, 2]
                .into_iter()
                .map(|id| builders::make_bus(EntityId(id), BusSpec::default()))
                .collect(),
        )
        .loads(vec![
            make_load(LoadSpec {
                id: 1,
                name: "L1".into(),
                bus_id: 1,
            }),
            make_load(LoadSpec {
                id: 7,
                name: "L7".into(),
                bus_id: 2,
            }),
        ])
        .load_models(vec![LoadModel {
            load_id: EntityId(1),
            stage_id: 0,
            mean_mw: 100.0,
            std_mw: 0.0,
        }])
        .build()
        .expect("valid system");

    assert_eq!(
        super::buses_with_load(
            &system,
            &effective_load_moments(&system, SamplingScheme::InSample),
            &[EntityId(7)]
        ),
        [EntityId(1), EntityId(2)]
    );
}

#[test]
fn series_load_bus_is_a_load_bus() {
    let system = SystemBuilder::new()
        .buses(
            [1, 2]
                .into_iter()
                .map(|id| builders::make_bus(EntityId(id), BusSpec::default()))
                .collect(),
        )
        .loads(vec![
            make_load(LoadSpec {
                id: 1,
                name: "L1".into(),
                bus_id: 1,
            }),
            make_load(LoadSpec {
                id: 7,
                name: "L7".into(),
                bus_id: 2,
            }),
        ])
        .load_series(vec![series_row(1, 0, 100.0)])
        .build()
        .expect("valid system");

    assert!(system.load_models().is_empty());
    assert_eq!(
        super::buses_with_load(
            &system,
            &effective_load_moments(&system, SamplingScheme::InSample),
            &[]
        ),
        [EntityId(1)]
    );
}

fn model_row(load_id: i32, stage_id: i32, mean_mw: f64, std_mw: f64) -> LoadModel {
    LoadModel {
        load_id: EntityId(load_id),
        stage_id,
        mean_mw,
        std_mw,
    }
}

fn series_row(load_id: i32, stage_id: i32, value_mw: f64) -> LoadSeriesRow {
    LoadSeriesRow {
        load_id: EntityId(load_id),
        stage_id,
        value_mw,
    }
}

/// [`minimal_system`] with the loads `1..=n_loads`, each at the bus of its own id, over the given
/// load declarations and per-block load factors.
fn system_with_load_declarations(
    n_loads: i32,
    load_models: &[LoadModel],
    load_series: &[LoadSeriesRow],
    load_factors: &ResolvedLoadFactors,
) -> System {
    let loads: Vec<(i32, i32)> = (1..=n_loads).map(|id| (id, id)).collect();
    system_with_loads_on_buses(&loads, n_loads, load_models, load_series, load_factors)
}

/// [`minimal_system`] over the buses `1..=n_buses` with the loads `(id, bus_id)`, over the given
/// load declarations and per-block load factors.
fn system_with_loads_on_buses(
    loads: &[(i32, i32)],
    n_buses: i32,
    load_models: &[LoadModel],
    load_series: &[LoadSeriesRow],
    load_factors: &ResolvedLoadFactors,
) -> System {
    let base = minimal_system(2);
    test_support::build_with_resolved_tables(
        || {
            let mut buses = base.buses().to_vec();
            buses.extend((2..=n_buses).map(|id| {
                let mut bus = base.buses()[0].clone();
                bus.id = EntityId(id);
                bus.name = format!("B{id}");
                bus
            }));
            SystemBuilder::new()
                .buses(buses)
                .loads(loads_on_buses(loads))
                .thermals(base.thermals().to_vec())
                .hydros(base.hydros().to_vec())
                .stages(base.stages().to_vec())
                .inflow_models(base.inflow_models().to_vec())
                .load_models(load_models.to_vec())
                .load_series(load_series.to_vec())
                .resolved_load_factors(load_factors.clone())
                .policy_graph(base.policy_graph().clone())
        },
        |_, _, _| {},
    )
}

fn deterministic_load_bits(setup: &StudySetup) -> Vec<Vec<u64>> {
    setup
        .inputs
        .stage_data
        .stage_templates
        .deterministic_loads_per_stage
        .iter()
        .map(|loads| loads.iter().map(|mw| mw.to_bits()).collect())
        .collect()
}

/// A load with fractional means and a non-unit block profile, declared as a zero-deviation model
/// or as a series, builds the same stage LPs: the same bits of every bus load, and the same
/// canonical facts, among them the `lp.deterministic_loads` group.
#[test]
fn series_load_builds_the_same_lp_as_a_zero_std_model() {
    let means_mw = [0.1 + 0.2 + 100.0, 123.456_789_012_345_67];
    let factors = [0.92, 1.08];
    let mut load_factors = ResolvedLoadFactors::new(1, 2, 1);
    for (stage, factor) in factors.into_iter().enumerate() {
        load_factors.set(0, stage, 0, factor);
    }
    let as_model: Vec<LoadModel> = (0..)
        .zip(means_mw)
        .map(|(stage, mean_mw)| model_row(1, stage, mean_mw, 0.0))
        .collect();
    let as_series: Vec<LoadSeriesRow> = (0..)
        .zip(means_mw)
        .map(|(stage, mean_mw)| series_row(1, stage, mean_mw))
        .collect();
    let model_system = system_with_load_declarations(1, &as_model, &[], &load_factors);
    let series_system = system_with_load_declarations(1, &[], &as_series, &load_factors);
    assert!(series_system.load_models().is_empty());
    assert!(model_system.load_series().is_empty());

    let model_setup = setup_from_system(&model_system);
    let series_setup = setup_from_system(&series_system);

    let expected: Vec<Vec<u64>> = means_mw
        .iter()
        .zip(factors)
        .map(|(mean_mw, factor)| vec![(mean_mw * factor).to_bits()])
        .collect();
    assert_eq!(deterministic_load_bits(&model_setup), expected);
    assert_eq!(deterministic_load_bits(&series_setup), expected);
    let facts = test_support::template_fact_groups(&series_setup);
    assert!(facts.contains_key("lp.deterministic_loads"));
    assert_eq!(facts, test_support::template_fact_groups(&model_setup));
    test_support::assert_all_templates_byte_identical(
        &series_setup.inputs.stage_data.stage_templates.templates,
        &model_setup.inputs.stage_data.stage_templates.templates,
        "series vs zero-std model",
    );
}

/// derived: loads 1 and 2 are series loads of 0.1 and 0.2 MW on bus 1 and load 3 is the noise
/// member of bus 2, so the template holds the sum `0.1 + 0.2`, which is not 0.3, at bus 1 in both
/// stages.
#[test]
fn two_loads_on_one_bus_build_a_setup() {
    let series = [
        series_row(1, 0, 0.1),
        series_row(1, 1, 0.1),
        series_row(2, 0, 0.2),
        series_row(2, 1, 0.2),
    ];
    let load_models = [model_row(3, 0, 100.0, 10.0), model_row(3, 1, 100.0, 10.0)];
    let system = system_with_loads_on_buses(
        &[(1, 1), (2, 1), (3, 2)],
        2,
        &load_models,
        &series,
        &ResolvedLoadFactors::empty(),
    );
    let bus_1 = system
        .buses()
        .iter()
        .position(|bus| bus.id == EntityId(1))
        .expect("a declared bus");

    let setup = setup_from_system(&system);

    let sum = 0.1_f64 + 0.2;
    assert_ne!(sum, 0.3);
    for loads in deterministic_load_bits(&setup) {
        assert_eq!(loads[bus_1], sum.to_bits());
    }
}

/// Bus 1 serves the noise member D, bus 2 the series-only load C, declared at stage 0 alone.
#[test]
fn series_load_stage_without_a_row_or_model_loads_zero() {
    let load_models = [model_row(1, 0, 100.0, 10.0), model_row(1, 1, 100.0, 10.0)];
    let system = system_with_load_declarations(
        2,
        &load_models,
        &[series_row(2, 0, 50.5)],
        &ResolvedLoadFactors::empty(),
    );
    let bus_position = |id: i32| {
        system
            .buses()
            .iter()
            .position(|bus| bus.id == EntityId(id))
            .expect("a declared bus")
    };
    let (d_bus, c_bus) = (bus_position(1), bus_position(2));

    let setup = setup_from_system(&system);

    let loads = &setup
        .inputs
        .stage_data
        .stage_templates
        .deterministic_loads_per_stage;
    assert_eq!(
        loads[0][d_bus], 0.0,
        "the noise member's row is patched per solve"
    );
    assert_eq!(loads[0][c_bus], 50.5);
    assert_eq!(loads[1][d_bus], 0.0);
    assert_eq!(loads[1][c_bus], 0.0, "no series row at stage 1");
}

/// derived: constraint 800 bounds `hydro_generation(3)` below only, so its soft row takes one
/// slack column.
#[test]
fn a_soft_generic_row_takes_one_slack_column_a_hard_one_does_not() {
    let num_cols = |slack| {
        setup_with_generic_constraint(
            generic_constraint(
                800,
                only_hydro_3_generation(),
                slack,
                Some(novomodelo_core::ScalarExpr::literal(10.0)),
                None,
            ),
            novomodelo_io::constraints::ScenarioLayer::default(),
        )
        .inputs
        .stage_data
        .stage_templates
        .templates[0]
            .num_cols
    };

    assert_eq!(num_cols(Some(TEN_DEFICITS_PER_HOUR)), num_cols(None) + 1);
}

/// derived: hydro 3 turbines at most 100 m³/s at 1 MW per m³/s, so no scenario meets
/// `hydro_generation(3) >= 1e9`: without slack the stage LP is infeasible, and a soft constraint
/// relaxes the row by a positive slack, the one column whose only entry is in the row.
#[test]
fn a_hard_generic_constraint_no_scenario_meets_makes_the_stage_infeasible() {
    use novomodelo_core::{PenaltyBasis, SlackConfig};
    use novomodelo_solver::{ActiveSolver, SolverError, SolverInterface};

    let unmeetable = |slack| {
        setup_with_generic_constraint(
            generic_constraint(
                800,
                only_hydro_3_generation(),
                slack,
                Some(novomodelo_core::ScalarExpr::literal(1e9)),
                None,
            ),
            novomodelo_io::constraints::ScenarioLayer::default(),
        )
    };

    let hard = patched_stage_0_template(&unmeetable(None), 0.0);
    let mut solver = ActiveSolver::new().expect("solver");
    solver.load_model(&hard);
    let result = solver.solve(None);
    assert!(matches!(result, Err(SolverError::Infeasible)), "{result:?}");

    let setup = unmeetable(Some(SlackConfig {
        penalty: 10.0,
        penalty_basis: PenaltyBasis::PerHour,
    }));
    let [entry] = setup
        .inputs
        .stage_data
        .stage_templates
        .generic_constraint_row_entries[0]
        .as_slice()
    else {
        panic!("one row of constraint 800 at stage 0");
    };
    let slack = entry.slack_plus_col.expect("a soft row has a slack column");
    let soft = patched_stage_0_template(&setup, 0.0);
    let offset = |k: i32| usize::try_from(k).expect("a CSC offset");
    let entries = |j: usize| offset(soft.col_starts[j])..offset(soft.col_starts[j + 1]);
    let [r] = soft.row_indices[entries(slack)] else {
        panic!("the slack enters one row");
    };
    let r = offset(r);
    let scale = soft.row_scale.get(r).copied().unwrap_or(1.0);
    assert_eq!(soft.row_lower[r], 1e9 * scale, "the row of constraint 800");
    let slacks: Vec<usize> = (0..soft.num_cols)
        .filter(|&j| {
            soft.row_indices[entries(j)]
                .iter()
                .map(|&row| offset(row))
                .eq([r])
        })
        .collect();
    assert_eq!(slacks, [slack]);
    let mut solver = ActiveSolver::new().expect("solver");
    solver.load_model(&soft);
    let solution = solver.solve(None).expect("the soft template solves");
    assert!(solution.primal[slack] > 0.0, "{}", solution.primal[slack]);
}

fn with_hydro_3_full(mut setup: StudySetup) -> StudySetup {
    let [storage] = setup.inputs.initial.state.as_mut_slice() else {
        panic!("one state: the storage of hydro 3");
    };
    *storage = 200.0;
    setup
}

/// Panics unless `a` and `b` differ in their row bounds only: the same matrix, column bounds and
/// objective, bit for bit.
fn assert_only_the_row_bounds_differ(
    a: &novomodelo_solver::StageTemplate,
    b: &novomodelo_solver::StageTemplate,
) {
    assert_eq!(a.col_starts, b.col_starts);
    assert_eq!(a.row_indices, b.row_indices);
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (name, a, b) in [
        ("values", &a.values, &b.values),
        ("col_lower", &a.col_lower, &b.col_lower),
        ("col_upper", &a.col_upper, &b.col_upper),
        ("objective", &a.objective, &b.objective),
    ] {
        assert_eq!(bits(a), bits(b), "{name}");
    }
}

/// The `error` events `run` logs on this thread, as `fmt` lines; `with_default` is thread-local,
/// so `run` must solve on the calling thread.
fn error_log_of(run: impl FnOnce()) -> String {
    #[derive(Clone, Default)]
    struct Sink(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let sink = Sink::default();
    let writer = sink.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::ERROR)
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, run);
    String::from_utf8(sink.0.lock().unwrap().clone()).unwrap()
}

/// The `error` log of the production stage solve of stage 0, scenario 0 over the patched stage-0
/// template of `setup`, which must stop with the `SddpError::Infeasible` of that stage and
/// scenario.
fn infeasible_stage_solve_log(setup: &StudySetup) -> String {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::{ActiveSolver, SolverInterface};

    use crate::solve::stage_solve::{StageInputs, run_stage_solve};

    let graph = &setup.inputs.node_graph;
    let root = (0..graph.nodes.len())
        .map(NodePos)
        .find(|&pos| graph.nodes[pos].stage == super::node_graph::StageIdx(0))
        .expect("a stage-0 node");
    let mut workspaces = setup
        .create_workspace_pool(&LocalBackend, 1, ActiveSolver::new)
        .expect("workspace pool");
    let ws = &mut workspaces.workspaces[0];
    ws.solver.load_model(&patched_stage_0_template(setup, 0.0));
    let ctx = setup.stage_ctx();

    error_log_of(|| {
        let result = run_stage_solve(
            ws,
            &StageInputs {
                stage_context: &ctx,
                pool: &setup.fcf.pools[0],
                stored_basis: None,
                stage_index: super::node_graph::StageIdx(0),
                scenario_index: 0,
                iteration: None,
                node_id: graph.node_ids[root],
            },
        );
        assert!(
            matches!(
                result,
                Err(SddpError::Infeasible {
                    stage: 0,
                    iteration: 0,
                    scenario: 0
                })
            ),
            "{result:?}"
        );
    })
}

/// [`infeasible_stage_solve_log`] through the lazy (`dynamic`) forward stage solve.
fn infeasible_lazy_stage_solve_log(setup: &StudySetup) -> String {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    use crate::dcs::DcsParams;
    use crate::training::TrajectoryRecord;
    use crate::training::forward::{StageKey, run_forward_stage};
    use crate::workspace::BasisStore;

    let graph = &setup.inputs.node_graph;
    let root = (0..graph.nodes.len())
        .map(NodePos)
        .find(|&pos| graph.nodes[pos].stage == super::node_graph::StageIdx(0))
        .expect("a stage-0 node");
    let mut workspaces = setup
        .create_workspace_pool(&LocalBackend, 1, ActiveSolver::new)
        .expect("workspace pool");
    let ws = &mut workspaces.workspaces[0];
    ws.current_state.clear();
    ws.current_state
        .extend_from_slice(&setup.inputs.initial.state);
    let ctx = setup.stage_ctx();
    let training_ctx = setup.training_ctx();
    let raw_noise = vec![0.0; setup.inputs.stochastic.dim()];
    let key = StageKey {
        t: super::node_graph::StageIdx(0),
        m: 0,
        local_m: 0,
        iteration: 0,
        raw_noise: &raw_noise,
        basis_row_capacity: ctx.templates[0].num_rows,
        pool: &setup.fcf.pools[graph.nodes[root].pool_id],
        dcs: Some(DcsParams {
            candidate_recency: None,
            seed_window: 2,
            max_added_per_round: 10,
            violation_tolerance: 1e-9,
            start_iteration: 0,
            max_inner_iterations: 50,
        }),
        node: root,
    };
    let mut basis_store = BasisStore::new(1, graph.nodes.len());
    let mut slices = Vec::new();
    basis_store.split_workers_into(1, 1, &mut slices);
    let mut records = TrajectoryRecord::allocate(1, &training_ctx);
    records[0].node_id = graph.node_ids[root];

    error_log_of(|| {
        let result = run_forward_stage(ws, &mut slices[0], &ctx, &training_ctx, &key, &mut records);
        assert!(
            matches!(
                result,
                Err(SddpError::Infeasible {
                    stage: 0,
                    iteration: 0,
                    scenario: 0
                })
            ),
            "{result:?}"
        );
    })
}

/// [`setup_with_generic_constraint`] with constraint 701 `hydro_generation(3) >= 1e9` without
/// slack, which no scenario meets.
fn setup_with_an_unmeetable_generic_constraint() -> StudySetup {
    setup_with_generic_constraint(
        generic_constraint(
            701,
            only_hydro_3_generation(),
            None,
            Some(novomodelo_core::ScalarExpr::literal(1e9)),
            None,
        ),
        novomodelo_io::constraints::ScenarioLayer::default(),
    )
}

fn assert_logs_the_generic_constraint_701_of_stage_0(log: &str) {
    assert_eq!(log.lines().count(), 1, "{log}");
    for needle in [
        "ERROR",
        "generic constraints without slack: [701]",
        "stage=0",
        "scenario=0",
        "iteration=0",
        "constraints=[701]",
    ] {
        assert!(log.contains(needle), "{needle} missing from: {log}");
    }
}

/// The production stage solve of a stage whose constraint 701 has no slack stops with the
/// `SddpError::Infeasible` of stage 0, scenario 0 and logs constraint 701 at `error`.
#[test]
fn an_infeasible_stage_solve_logs_the_generic_constraints_without_slack() {
    let log = infeasible_stage_solve_log(&setup_with_an_unmeetable_generic_constraint());
    assert_logs_the_generic_constraint_701_of_stage_0(&log);
}

/// The lazy (`dynamic`) forward stage solve of the same stage stops with the same
/// `SddpError::Infeasible` and logs the same constraint.
#[test]
fn an_infeasible_lazy_stage_solve_logs_the_generic_constraints_without_slack() {
    let log = infeasible_lazy_stage_solve_log(&setup_with_an_unmeetable_generic_constraint());
    assert_logs_the_generic_constraint_701_of_stage_0(&log);
}

#[test]
fn new_zero_stages_returns_validation_error() {
    let system = minimal_system(0);
    let config = minimal_config(1, 10);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );
    assert!(result.is_err(), "expected Err, got Ok");
    let err = result.unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("no study stages"),
        "error message should contain 'no study stages': {msg}"
    );
}

#[test]
fn accessor_methods_return_expected_values() {
    let n_stages = 3;
    let system = minimal_system(n_stages);
    let config = minimal_config(2, 50);
    let setup = setup_with_config(&system, &config);

    assert_eq!(
        setup.inputs.stage_data.stage_templates.templates.len(),
        n_stages
    );

    assert_eq!(setup.loop_params.seed, 42);
    assert_eq!(setup.loop_params.forward_passes, 2);
    assert_eq!(setup.loop_params.max_iterations, 50);
    assert_eq!(setup.simulation_config.n_scenarios, 0); // simulation disabled by default
    assert_eq!(setup.policy_path, "./policy");

    assert_eq!(
        setup
            .inputs
            .stage_data
            .stage_templates
            .geometry_per_stage
            .len(),
        n_stages
    );
    assert!(
        StageGeometry::max_blocks(&setup.inputs.stage_data.stage_templates.geometry_per_stage) > 0
    );

    assert_eq!(setup.inputs.horizon.num_stages(), n_stages);

    assert_eq!(setup.inputs.cut_management.risk_measures.len(), n_stages);

    assert_eq!(setup.fcf.pools.len(), n_stages);

    assert_eq!(setup.inputs.stage_data.entity_counts.hydro_ids.len(), 1);
    assert_eq!(setup.inputs.stage_data.entity_counts.thermal_ids.len(), 1);
}

#[test]
fn fcf_mut_allows_cut_insertion() {
    let system = minimal_system(2);
    let mut setup = setup_from_system(&system);

    let n_state = setup.inputs.stage_data.state.n_state;
    let coefficients = vec![1.0_f64; n_state];
    setup.fcf.add_cut(NodeId(0), 0, 0, 0, 42.0, &coefficients);
    assert_eq!(setup.fcf.total_active_cuts(), 1);
}

#[test]
fn inflow_method_reflects_config() {
    use crate::InflowNonNegativityMethod;

    let system = minimal_system(2);
    let setup = setup_from_system(&system);

    assert!(
        !matches!(
            setup.inputs.stage_data.study_dims.inflow_method,
            InflowNonNegativityMethod::None
        ),
        "expected penalty or truncation method"
    );
}

#[test]
fn cut_selection_none_when_disabled() {
    let system = minimal_system(2);
    let setup = setup_from_system(&system);

    assert!(
        setup.inputs.cut_management.cut_selection.is_none(),
        "cut_selection should be None when disabled"
    );
}

#[test]
fn stage_ctx_fields_match_study_setup() {
    let n_stages = 3;
    let system = minimal_system(n_stages);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);
    let ctx = setup.stage_ctx();

    assert_eq!(
        ctx.templates.len(),
        setup.inputs.stage_data.stage_templates.templates.len(),
        "templates length mismatch"
    );
    assert_eq!(
        setup.inputs.stage_data.state.hydro_count,
        setup.inputs.stage_data.entity_counts.hydro_ids.len(),
        "n_hydros mismatch"
    );
    assert_eq!(
        ctx.geometry_per_stage.len(),
        n_stages,
        "geometry_per_stage length mismatch"
    );
}

#[test]
fn training_ctx_fields_match_study_setup() {
    let n_stages = 3;
    let system = minimal_system(n_stages);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);
    let ctx = setup.training_ctx();

    assert_eq!(
        ctx.horizon.num_stages(),
        setup.inputs.horizon.num_stages(),
        "horizon num_stages mismatch"
    );
    assert_eq!(
        ctx.state.n_state, setup.inputs.stage_data.state.n_state,
        "indexer n_state mismatch"
    );
    assert_eq!(
        ctx.initial_state.len(),
        setup.inputs.initial.state.len(),
        "initial_state length mismatch"
    );
}

#[test]
fn simulation_ctx_propagates_dynamic_dcs_from_setup() {
    use crate::dcs::DcsConfig;
    use novomodelo_io::config::SelectionMethod;
    use std::num::NonZeroU32;

    let n_stages = 3;
    let system = minimal_system(n_stages);
    let mut config = minimal_config(2, 10);
    config.training.cut_selection = RowSelectionConfig {
        selection: Some(SelectionMethod::Dynamic {
            start_iteration: NonZeroU32::new(2).unwrap(),
            seed_window: 5,
            candidate_recency: None,
            max_added_per_round: NonZeroU32::new(10).unwrap(),
            violation_tolerance: None,
        }),
        ..RowSelectionConfig::default()
    };
    let setup = setup_with_config(&system, &config);
    let ctx = setup.simulation_ctx();

    let expected = DcsConfig {
        candidate_recency: None,
        seed_window: 5,
        max_added_per_round: 10,
        violation_tolerance: None,
        start_iteration: 2,
    };
    assert_eq!(
        ctx.dcs,
        Some(expected),
        "simulation_ctx().dcs must carry the configured dynamic DcsConfig, got {:?}",
        ctx.dcs
    );
}

#[test]
fn training_and_simulation_contexts_carry_the_inflow_residual() {
    let system = minimal_system(3);
    let mut config = minimal_config(2, 10);
    config.modeling.inflow_residual.distribution = InflowResidualDistribution::Lognormal3p;
    let setup = setup_with_config(&system, &config);

    assert_eq!(
        setup.training_ctx().inflow_residual,
        InflowResidualDistribution::Lognormal3p
    );
    assert_eq!(
        setup.simulation_ctx().inflow_residual,
        InflowResidualDistribution::Lognormal3p
    );
}

#[test]
fn training_and_simulation_contexts_default_the_inflow_residual_to_normal() {
    let system = minimal_system(3);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);

    assert_eq!(
        setup.training_ctx().inflow_residual,
        InflowResidualDistribution::Normal
    );
    assert_eq!(
        setup.simulation_ctx().inflow_residual,
        InflowResidualDistribution::Normal
    );
}

#[test]
fn train_completes_within_iteration_limit() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = minimal_system(2);
    let config = minimal_config(1, 3);
    let mut setup = setup_with_config(&system, &config);
    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");

    let result = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train");

    assert!(
        result.result.iterations <= 3,
        "expected iterations <= 3, got {}",
        result.result.iterations
    );
    assert!(
        result.result.iterations >= 1,
        "expected at least 1 iteration, got {}",
        result.result.iterations
    );
}

#[test]
fn train_generates_cuts_in_fcf() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = minimal_system(2);
    let config = minimal_config(1, 3);
    let mut setup = setup_with_config(&system, &config);
    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");

    setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train");

    assert!(
        setup.fcf.pools[0].populated() > 0,
        "expected at least one cut in FCF pool[0] after training"
    );
}

/// A 3-stage binary tree (root fanning ×2 at stage 0, ×2 again at stage 1 —
/// the design's own headline node-native shape, DESIGN-node-native-engine.md's
/// fixture (b)) loads end-to-end through `StudySetup::new` and constructs
/// the runtime node graph correctly: node identity/count, the `node → pool`
/// map with leaf sharing, and canonical (ascending child id) successor lists.
/// All 7 nodes are generated (`scenario_id: None`).
///
/// TODO(per-node-backward-traversal): assert end-to-end branching training
/// here once per-node opening-to-child-node substrate routing and per-node
/// pools land. The backward pass still routes openings per STAGE
/// (`tree_view.n_openings(successor_stage)`), so training this graph panics
/// today: a node with more than one child duplicates or exceeds that stage's
/// raw opening count, violating `by_scenario.rs`'s "`solve_order(s)` must be a
/// permutation of `0..n_openings`" invariant. Chain topologies are unaffected
/// and stay bit-for-bit pinned by the golden parity suite.
#[test]
fn node_native_binary_tree_loads_and_constructs_node_graph() {
    use novomodelo_core::temporal::{Node, Transition};
    use std::collections::BTreeMap;

    let policy_graph = HorizonGraph {
        graph_type: PolicyGraphType::FiniteHorizon,
        annual_discount_rate: 0.0,
        nodes: vec![
            Node {
                id: 0,
                stage_id: 0,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 1,
                stage_id: 1,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 2,
                stage_id: 1,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 3,
                stage_id: 2,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 4,
                stage_id: 2,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 5,
                stage_id: 2,
                scenario_id: None,
                label: None,
            },
            Node {
                id: 6,
                stage_id: 2,
                scenario_id: None,
                label: None,
            },
        ],
        transitions: vec![
            Transition {
                source_id: 0,
                target_id: 1,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
            Transition {
                source_id: 0,
                target_id: 2,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
            Transition {
                source_id: 1,
                target_id: 3,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
            Transition {
                source_id: 1,
                target_id: 4,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
            Transition {
                source_id: 2,
                target_id: 5,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
            Transition {
                source_id: 2,
                target_id: 6,
                probability: 0.5,
                annual_discount_rate_override: None,
            },
        ],
        stage_discount_rate_overrides: BTreeMap::new(),
        season_map: None,
    };

    let system = minimal_system_with_policy_graph(3, policy_graph, 0.0);
    let config = minimal_config(1, 1);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup: node-native binary tree must load end-to-end");

    // The runtime node graph mirrors the declared 7-node binary tree: nodes
    // 0/1/2 have successors and own their own pool; nodes 3/4/5/6 are leaves
    // and share exactly one pool.
    assert_eq!(setup.inputs.node_graph.nodes.len(), 7);
    assert_eq!(
        setup.inputs.node_graph.n_pools, 4,
        "3 internal nodes each own a pool, 4 leaves share one"
    );
    // The FCF and its paired cut-state layouts are sized to the pool axis
    // (`n_pools`), NOT the node count or the stage count (3).
    assert_eq!(
        setup.fcf.pools.len(),
        setup.inputs.node_graph.n_pools,
        "FutureCostFunction.pools is sized to n_pools, not node count or stage count"
    );
    assert_eq!(
        setup.inputs.cut_state_layouts.len(),
        setup.inputs.node_graph.n_pools,
        "cut_state_layouts is sized to n_pools, paired 1:1 with fcf.pools"
    );

    // Canonical (ascending child node id) successor structure, matching the
    // declared transitions: 0->{1,2}, 1->{3,4}, 2->{5,6}; leaves have none.
    let child_ids = |pos: usize| -> Vec<NodeId> {
        setup.inputs.node_graph.successors[NodePos(pos)]
            .iter()
            .map(|s| setup.inputs.node_graph.node_ids[s.child])
            .collect()
    };
    assert_eq!(child_ids(0), vec![NodeId(1), NodeId(2)]);
    assert_eq!(child_ids(1), vec![NodeId(3), NodeId(4)]);
    assert_eq!(child_ids(2), vec![NodeId(5), NodeId(6)]);
    for leaf_pos in 3..7 {
        assert!(setup.inputs.node_graph.successors[NodePos(leaf_pos)].is_empty());
    }
}

/// Counterpart to [`node_native_binary_tree_loads_and_constructs_node_graph`]:
/// on the chain degeneracy (`nodes[]` absent), `StudySetup`'s FCF has exactly
/// `num_stages` pools and every node's `pool_id` is the identity `t`, so the
/// pool re-key reduces byte-for-byte to the pre-node-native per-stage FCF.
#[test]
fn chain_fcf_pools_len_equals_num_stages_with_pool_id_identity() {
    let n_stages = 4;
    let system = minimal_system(n_stages);
    let config = minimal_config(1, 1);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup: chain must load end-to-end");

    assert_eq!(setup.inputs.node_graph.n_pools, n_stages);
    assert_eq!(setup.fcf.pools.len(), n_stages);
    assert_eq!(setup.inputs.cut_state_layouts.len(), n_stages);
    for t in 0..n_stages {
        assert_eq!(
            setup.inputs.node_graph.nodes[NodePos(t)].pool_id,
            t,
            "chain degeneracy: pool_id must equal stage index {t}"
        );
    }
}

#[test]
fn simulation_config_reflects_setup_fields() {
    let mut config = minimal_config(1, 5);
    config.simulation = IoSimulationConfig {
        enabled: true,
        selection: Some(SimulationSelection::Sampled { num_scenarios: 50 }),
        io_channel_capacity: 16,
        ..IoSimulationConfig::default()
    };

    let system = minimal_system(2);
    let setup = setup_with_config(&system, &config);

    let sim_cfg = setup.simulation_config();
    assert_eq!(sim_cfg.n_scenarios, setup.simulation_config.n_scenarios);
    assert_eq!(
        sim_cfg.io_channel_capacity,
        setup.simulation_config.io_channel_capacity
    );
}

#[test]
fn create_workspace_pool_returns_correct_size() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = minimal_system(2);
    let config = minimal_config(1, 3);
    let setup = setup_with_config(&system, &config);

    let comm = LocalBackend;
    let pool = setup
        .create_workspace_pool(&comm, 2, ActiveSolver::new)
        .expect("workspace pool");

    assert_eq!(pool.workspaces.len(), 2);
}

#[test]
fn simulation_pool_scratch_is_sized_from_the_study_owners() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = minimal_system(2);
    let config = minimal_config(1, 3);
    let setup = setup_with_config(&system, &config);

    let comm = LocalBackend;
    let pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("workspace pool");

    let state = &setup.inputs.stage_data.state;
    let max_n_blks = setup
        .inputs
        .stage_data
        .stage_templates
        .geometry_per_stage
        .iter()
        .map(|g| g.n_blks)
        .max()
        .unwrap_or(0);
    let n_loads = setup.inputs.stage_data.stage_templates.n_loads();

    let scratch = &pool.workspaces[0].scratch;
    assert_eq!(scratch.lag_accumulator.len(), state.hydro_count);
    assert_eq!(
        scratch.downstream_completed_lags.len(),
        state.hydro_count * setup.inputs.stage_data.study_dims.downstream_par_order
    );
    assert!(scratch.load_rhs_buf.capacity() >= n_loads * max_n_blks);
    assert_eq!(scratch.raw_noise_buf.capacity(), 0);
}

#[test]
fn build_training_output_non_empty() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = minimal_system(2);
    let config = minimal_config(1, 2);
    let mut setup = setup_with_config(&system, &config);
    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");

    let (event_tx, event_rx) = std::sync::mpsc::channel();
    let result = setup
        .train(
            &mut solver,
            &comm,
            1,
            ActiveSolver::new,
            Some(event_tx),
            None,
        )
        .expect("train");

    let events: Vec<novomodelo_core::TrainingEvent> = event_rx.try_iter().collect();

    let output = setup.build_training_output(&result.result, &events);
    assert!(
        !output.convergence_records.is_empty(),
        "convergence_records must be non-empty after training"
    );
}

#[test]
fn simulate_after_train_returns_nonempty_costs() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let mut config = minimal_config(1, 3);
    config.simulation = IoSimulationConfig {
        enabled: true,
        selection: Some(SimulationSelection::Sampled { num_scenarios: 3 }),
        io_channel_capacity: 8,
        ..IoSimulationConfig::default()
    };

    let system = minimal_system(2);
    let mut setup = setup_with_config(&system, &config);

    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");
    setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train");

    let mut pool = setup
        .create_workspace_pool(&comm, 1, ActiveSolver::new)
        .expect("sim pool");

    let io_capacity = setup.simulation_config.io_channel_capacity.max(1);
    let (result_tx, result_rx) = std::sync::mpsc::sync_channel(io_capacity);
    let drain_handle = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let sim_result = setup
        .simulate(&mut pool.workspaces, &comm, &result_tx, None, None, &[])
        .expect("simulate");

    // Drop the sender so the drain thread terminates.
    drop(result_tx);
    let _results = drain_handle.join().expect("drain thread");

    assert!(
        !sim_result.costs.is_empty(),
        "simulate must return at least one cost entry"
    );
    assert_eq!(
        sim_result.solver_stats.len(),
        sim_result.costs.len(),
        "one solver stats entry per scenario"
    );
}

#[test]
fn study_params_from_config_defaults() {
    use super::{DEFAULT_FORWARD_PASSES, DEFAULT_SEED, StudyParams};
    use crate::stopping_rule::{StoppingMode, StoppingRule};

    let config = Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig {
                method: CfgInflowMethod::None,
            },
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: None,
        },
        training: TrainingConfig {
            enabled: true,
            tree_seed: None,
            stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 7 }]),
            stopping_mode: novomodelo_io::config::StoppingMode::Any,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: None,
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig::default(),
        simulation: IoSimulationConfig::default(),
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    };

    let params = StudyParams::from_config(&config, Vec::new(), ScenarioLayer::default())
        .expect("from_config");

    assert_eq!(
        params.seed, DEFAULT_SEED,
        "seed should default to DEFAULT_SEED"
    );
    assert_eq!(
        params.forward_passes, DEFAULT_FORWARD_PASSES,
        "forward_passes should default to DEFAULT_FORWARD_PASSES"
    );
    assert!(
        matches!(
            params.stopping_rule_set.rules.as_slice(),
            [StoppingRule::IterationLimit { limit: 7 }]
        ),
        "expected exactly the configured IterationLimit rule: {:?}",
        params.stopping_rule_set.rules
    );
    assert!(
        matches!(params.stopping_rule_set.mode, StoppingMode::Any),
        "default stopping mode should be Any"
    );
    assert_eq!(
        params.n_scenarios, 0,
        "n_scenarios should be 0 when simulation disabled"
    );
    assert!(
        params.cut_selection.is_none(),
        "cut_selection should be None by default"
    );
}

#[test]
fn iteration_budget_is_the_largest_iteration_limit_rule() {
    use crate::stopping_rule::{StoppingMode, StoppingRule, StoppingRuleSet};

    for mode in [StoppingMode::Any, StoppingMode::All] {
        let rules = StoppingRuleSet {
            rules: vec![
                StoppingRule::IterationLimit { limit: 30 },
                StoppingRule::TimeLimit { seconds: 60.0 },
                StoppingRule::IterationLimit { limit: 80 },
            ],
            mode,
        };
        let budget = super::max_iterations_from_rules(&rules);
        assert!(matches!(budget, Ok(80)), "mode {mode:?}: {budget:?}");
    }
}

#[test]
fn rule_set_without_an_iteration_limit_rule_has_no_iteration_budget() {
    use crate::stopping_rule::{StoppingMode, StoppingRule, StoppingRuleSet};

    for rules in [vec![], vec![StoppingRule::TimeLimit { seconds: 60.0 }]] {
        let rules = StoppingRuleSet {
            rules,
            mode: StoppingMode::Any,
        };
        match super::max_iterations_from_rules(&rules) {
            Err(SddpError::Validation(msg)) => {
                assert!(msg.contains("iteration_limit"), "message: {msg}");
            }
            other => panic!("expected SddpError::Validation, got {other:?}"),
        }
    }
}

#[test]
fn study_params_from_config_explicit() {
    use super::StudyParams;
    use crate::stopping_rule::{StoppingMode, StoppingRule};

    let config = Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig {
                method: CfgInflowMethod::Penalty,
            },
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: None,
        },
        training: TrainingConfig {
            enabled: true,
            tree_seed: Some(1234),
            stopping_rules: Some(vec![
                StoppingRuleConfig::IterationLimit { limit: 50 },
                StoppingRuleConfig::TimeLimit { seconds: 60.0 },
            ]),
            stopping_mode: novomodelo_io::config::StoppingMode::All,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: Some(TrainingSelection::sampled(5)),
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig {
            path: "./my_policy".to_string(),
            ..PolicyConfig::default()
        },
        simulation: IoSimulationConfig {
            enabled: true,
            selection: Some(SimulationSelection::Sampled { num_scenarios: 200 }),
            ..IoSimulationConfig::default()
        },
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    };

    let params = StudyParams::from_config(&config, Vec::new(), ScenarioLayer::default())
        .expect("from_config");

    // Seed: i64::unsigned_abs(1234) == 1234
    assert_eq!(params.seed, 1234, "seed mismatch");
    assert_eq!(params.forward_passes, 5, "forward_passes mismatch");
    assert_eq!(
        params.stopping_rule_set.rules.len(),
        2,
        "stopping rule count mismatch"
    );
    assert!(
        matches!(
            params.stopping_rule_set.rules[0],
            StoppingRule::IterationLimit { limit: 50 }
        ),
        "first rule should be IterationLimit(50)"
    );
    assert!(
        matches!(
            params.stopping_rule_set.rules[1],
            StoppingRule::TimeLimit { seconds } if (seconds - 60.0).abs() < 1e-9
        ),
        "second rule should be TimeLimit(60.0)"
    );
    assert!(
        matches!(params.stopping_rule_set.mode, StoppingMode::All),
        "stopping mode should be All"
    );
    assert_eq!(params.n_scenarios, 200, "n_scenarios mismatch");
    assert_eq!(params.policy_path, "./my_policy", "policy_path mismatch");
}

/// Writes the structural files `validate_structure` requires. The optional
/// estimation and opening-tree files are left out; tests add them as needed.
fn write_minimal_case_dir(root: &std::path::Path) {
    use std::fs;

    fs::create_dir_all(root.join("system")).unwrap();
    fs::write(root.join("config.json"), b"{}").unwrap();
    fs::write(root.join("penalties.json"), b"{}").unwrap();
    fs::write(root.join("stages.json"), b"{}").unwrap();
    fs::write(root.join("initial_conditions.json"), b"{}").unwrap();
    fs::write(root.join("system/buses.json"), b"{}").unwrap();
    fs::write(root.join("system/lines.json"), b"{}").unwrap();
    fs::write(root.join("system/hydros.json"), b"{}").unwrap();
    fs::write(root.join("system/thermals.json"), b"{}").unwrap();
}

fn minimal_prepare_config() -> novomodelo_io::Config {
    Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig {
                method: CfgInflowMethod::None,
            },
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: None,
        },
        training: TrainingConfig {
            enabled: true,
            tree_seed: None,
            stopping_rules: None,
            stopping_mode: StoppingMode::Any,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: None,
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig::default(),
        simulation: IoSimulationConfig::default(),
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    }
}

#[test]
fn prepare_stochastic_no_history_no_tree_returns_none_report_and_generated_provenance() {
    use super::prepare_stochastic;
    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_stochastic::provenance::ComponentProvenance;
    use tempfile::TempDir;

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    write_minimal_case_dir(root);

    let system = minimal_system(2);
    let config = minimal_prepare_config();
    let seed = 42_u64;

    let source = ScenarioSource {
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        seed: None,
        historical_years: None,
    };
    let result = prepare_stochastic(
        system,
        root,
        &case_artifacts_for_partial_case(root),
        &config,
        seed,
        &source,
        None,
    )
    .expect("prepare_stochastic should succeed with no optional files");

    assert!(
        result.estimation_report.is_none(),
        "estimation_report must be None when no inflow_history.parquet is present"
    );
    assert_eq!(
        result.stochastic.provenance().opening_tree,
        ComponentProvenance::Generated,
        "opening_tree provenance must be Generated when no user tree is supplied"
    );
}

#[test]
fn prepare_stochastic_with_stats_file_present_skips_estimation() {
    use super::prepare_stochastic;
    use novomodelo_core::scenario::ScenarioSource;
    use std::fs;
    use tempfile::TempDir;

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    write_minimal_case_dir(root);

    // No `inflow_history.parquet`: the estimation-skip path does not need it, and
    // its absence avoids parse errors (`validate_structure` checks existence,
    // not content).
    fs::create_dir_all(root.join("scenarios")).unwrap();
    fs::write(root.join("scenarios/inflow_seasonal_stats.parquet"), b"").unwrap();
    fs::write(root.join("scenarios/inflow_ar_coefficients.parquet"), b"").unwrap();

    let system = minimal_system(2);
    let config = minimal_prepare_config();
    let seed = 42_u64;

    let source = ScenarioSource {
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        seed: None,
        historical_years: None,
    };
    let result = prepare_stochastic(
        system,
        root,
        &case_artifacts_for_partial_case(root),
        &config,
        seed,
        &source,
        None,
    )
    .expect("prepare_stochastic should succeed when stats file is present");

    assert!(
        result.estimation_report.is_none(),
        "estimation_report must be None when inflow_seasonal_stats.parquet is present"
    );
}

/// `load_user_opening_tree_inner` is exercised indirectly through
/// `prepare_stochastic`: with no `scenarios/noise_openings.parquet`, the
/// resulting context must not claim `UserSupplied` provenance.
#[test]
fn prepare_stochastic_no_opening_tree_gives_non_user_supplied_provenance() {
    use super::prepare_stochastic;
    use novomodelo_core::scenario::ScenarioSource;
    use novomodelo_stochastic::provenance::ComponentProvenance;
    use tempfile::TempDir;

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    write_minimal_case_dir(root);

    let system = minimal_system(2);
    let config = minimal_prepare_config();

    let source = ScenarioSource {
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        seed: None,
        historical_years: None,
    };
    let result = prepare_stochastic(
        system,
        root,
        &case_artifacts_for_partial_case(root),
        &config,
        0,
        &source,
        None,
    )
    .expect("prepare_stochastic must succeed with no opening tree file");

    assert_ne!(
        result.stochastic.provenance().opening_tree,
        ComponentProvenance::UserSupplied,
        "opening_tree provenance must not be UserSupplied when file is absent"
    );
}

#[test]
fn test_prepare_stochastic_historical_residuals_noise_method() {
    use super::prepare_stochastic;
    use novomodelo_core::scenario::ScenarioSource;
    use tempfile::TempDir;

    let n_stages = 2usize;

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    // branching_factor=2 → each stage selects 2 historical windows as openings.
    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 28).unwrap(),
                    season_id: Some(i % 12),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 720.0,
                    }],
                    scenario_config: ScenarioSourceConfig {
                        branching_factor: 2,
                        noise_method: NoiseMethod::HistoricalResiduals,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    // Historical inflow data: 1990 and 1991 cover 12 months each — 2 valid windows.
    let inflow_history: Vec<InflowHistoryRow> = (1990_i32..=1991)
        .flat_map(|year| {
            (1u32..=12).map(move |month| {
                let start_date = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
                InflowHistoryRow {
                    hydro_id: EntityId(3),
                    start_date,
                    end_date: start_date.succ_opt().unwrap(),
                    value_m3s: 80.0 + f64::from(year - 1990) * 5.0,
                }
            })
        })
        .collect();

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .inflow_history(inflow_history.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..n_stages {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    );

    let dir = TempDir::new().unwrap();
    let root = dir.path();
    write_minimal_case_dir(root);

    let config = minimal_prepare_config();
    let source = ScenarioSource {
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        seed: None,
        historical_years: None,
    };
    let result = prepare_stochastic(
        system,
        root,
        &case_artifacts_for_partial_case(root),
        &config,
        42,
        &source,
        None,
    )
    .expect("prepare_stochastic must succeed with HistoricalResiduals noise method");

    assert_eq!(
        result.stochastic.opening_tree().n_stages(),
        n_stages,
        "opening_tree must have n_stages == {n_stages}"
    );
}

#[test]
fn default_from_system_gives_constant_and_no_evaporation() {
    use crate::hydro_models::{EvaporationModel, ProductionModelSource, ResolvedProductionModel};

    let system = minimal_system(2);
    let result = PrepareHydroModelsResult::default_from_system(&system);

    assert_eq!(
        result.provenance.production_sources.len(),
        system.hydros().len(),
        "production_sources length must equal n_hydros"
    );
    for (_, source) in &result.provenance.production_sources {
        assert_eq!(
            *source,
            ProductionModelSource::DefaultConstant,
            "all hydros must use DefaultConstant"
        );
    }

    assert_eq!(
        result.provenance.evaporation_sources.len(),
        system.hydros().len(),
        "evaporation_sources length must equal n_hydros"
    );
    assert!(
        !result.evaporation.has_evaporation(),
        "default result must have no evaporation"
    );

    let model = result.production.model(0, 0);
    assert!(
        matches!(model, ResolvedProductionModel::ConstantProductivity { .. }),
        "default production model must be ConstantProductivity"
    );

    let evap = result.evaporation.model(0);
    assert!(
        matches!(evap, EvaporationModel::None),
        "default evaporation model must be None"
    );
}

#[test]
fn hydro_models_accessor_returns_stored_result() {
    use crate::hydro_models::ProductionModelSource;

    let system = minimal_system(2);
    let config = minimal_config(1, 5);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");
    let hydro_result = PrepareHydroModelsResult::default_from_system(&system);

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        hydro_result,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let models = &setup.hydro_models;
    assert_eq!(
        models.provenance.production_sources.len(),
        system.hydros().len(),
        "hydro_models() must return the stored result (provenance length mismatch)"
    );
    for (_, source) in &models.provenance.production_sources {
        assert_eq!(
            *source,
            ProductionModelSource::DefaultConstant,
            "stored result must preserve DefaultConstant provenance"
        );
    }
}

/// The hydro has `ρ_eq=2.5` and no downstream, so `ρ_acum=2.5` at every stage.
#[test]
fn energy_conversion_accessor_returns_built_set() {
    let system = minimal_system(2);
    let config = minimal_config(1, 5);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    // default_from_system seeds productivity 0.0; supply 2.5 so the ρ_acum
    // assertion has a non-zero expected value.
    let n_study_stages = system.stages().iter().filter(|s| s.id >= 0).count();
    let hydro_models_result = {
        let mut result = PrepareHydroModelsResult::default_from_system(&system);
        result.production = ProductionModelSet::new(
            vec![vec![
                ResolvedProductionModel::ConstantProductivity {
                    productivity: 2.5
                };
                n_study_stages
            ]],
            system.hydros(),
            n_study_stages,
        );
        result
    };

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        hydro_models_result,
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let ec = setup.energy_conversion();
    assert_eq!(ec.n_hydros(), system.hydros().len());
    for s in 0..ec.n_stages() {
        assert!(
            (ec.accumulated_productivity(0, s) - 2.5).abs() < f64::EPSILON,
            "stage {s}: expected ρ_acum=2.5, got {}",
            ec.accumulated_productivity(0, s)
        );
    }
}

#[test]
fn study_setup_propagates_fpha_missing_equivalent_productivity() {
    let system = minimal_fpha_misconfigured_system(2);
    let config = minimal_config(1, 5);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let err = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect_err("setup must reject misconfigured FPHA hydro");

    let msg = err.to_string();
    assert!(
        msg.contains("cannot derive ρ_eq"),
        "error must come from FphaMissingEquivalentProductivity Display; got: {msg}"
    );
    assert!(
        msg.contains("H_FPHA_BAD"),
        "error must mention the offending hydro by name; got: {msg}"
    );
}

fn layout_for_lag_test(hydro_count: usize, max_par_order: usize) -> StateSpace {
    test_support::state_layout(hydro_count, max_par_order)
}

/// Must match [`counts_with_anticipated`]'s `n_anticipated` (`k_values.len()`):
/// 1 hydro, 0 lags, one plant per `k_values` entry.
fn layout_with_anticipated(k_values: &[usize]) -> StateSpace {
    test_support::state_layout_full(1, 0, k_values.to_vec())
}

/// 2-hydro PAR(2) system with `inflow_lags`, `season_map`, and
/// `inflow_history` threaded through (empty/`None` when a caller does not
/// need them) so a caller can exercise the derived-seed path end-to-end.
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn minimal_system_2_hydros_with_history(
    n_stages: usize,
    season_map: Option<SeasonMap>,
    inflow_history: Vec<InflowHistoryRow>,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let make_hydro = |id: i32, name: &str| {
        builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: name.to_string(),
                max_storage_hm3: 200.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 250.0,
                penalties: HydroPenalties {
                    spillage_cost: 0.01,
                    inflow_nonnegativity_cost: 1000.0,
                    ..HydroPenalties::uniform(0.0)
                },
                bus_id: EntityId(1),
                ..HydroSpec::default()
            },
        )
    };

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2020, (i % 12 + 1) as u32, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(
                        if (i % 12 + 1) == 12 { 2021 } else { 2020 },
                        ((i % 12 + 1) % 12 + 1) as u32,
                        1,
                    )
                    .unwrap(),
                    season_id: Some(i),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    state_config: StageStateConfig {
                        storage: true,
                        inflow_lags: true,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = [1_i32, 2]
        .into_iter()
        .flat_map(|hid| {
            (0..n_stages).map(move |i| InflowModel {
                hydro_id: EntityId(hid),
                stage_id: i as i32,
                mean_m3s: 80.0,
                std_m3s: 20.0,
                ar_coefficients: vec![0.5, 0.3],
                residual_std_ratio: 0.8,
                annual: None,
            })
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![])
                .hydros(vec![make_hydro(1, "H1"), make_hydro(2, "H2")])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .inflow_history(inflow_history.clone())
                .policy_graph(HorizonGraph {
                    stage_discount_rate_overrides: std::collections::BTreeMap::new(),
                    graph_type: PolicyGraphType::FiniteHorizon,
                    annual_discount_rate: 0.0,
                    transitions: vec![],
                    nodes: Vec::new(),
                    season_map: season_map.clone(),
                })
                .initial_conditions(novomodelo_core::InitialConditions {
                    storage: vec![],
                    filling_storage: vec![],
                    past_anticipated_commitments: vec![],
                    recent_observations: vec![],
                    past_defluences: vec![],
                })
        },
        |_, _, penalties| {
            for hydro in 0..2 {
                for stage in 0..n_stages {
                    penalties
                        .hydro_penalties_mut(hydro, stage)
                        .storage_violation_below_cost = 500.0;
                }
            }
        },
    )
}

/// A default (no PAR model) is `Ok` regardless of the system's shape.
#[test]
fn validate_par_shape_default_is_ok() {
    let system = minimal_system_2_hydros_with_history(2, None, vec![]);
    assert!(validate_par_shape(&system, &PrecomputedPar::default()).is_ok());
}

/// A PAR built over the system's own hydros and study stages is `Ok`.
#[test]
fn validate_par_shape_matching_shape_is_ok() {
    let system = minimal_system_2_hydros_with_history(2, None, vec![]);
    let hydro_ids: Vec<_> = system.hydros().iter().map(|h| h.id).collect();
    let par = PrecomputedPar::build(system.inflow_models(), system.stages(), &hydro_ids, None)
        .expect("par build ok");
    assert!(validate_par_shape(&system, &par).is_ok());
}

/// A PAR built over only one of the system's two hydros is rejected, naming
/// both shapes.
#[test]
fn validate_par_shape_hydro_count_mismatch_is_err() {
    let system = minimal_system_2_hydros_with_history(2, None, vec![]);
    let hydro_ids: Vec<_> = system.hydros().iter().take(1).map(|h| h.id).collect();
    let par = PrecomputedPar::build(system.inflow_models(), system.stages(), &hydro_ids, None)
        .expect("par build ok");
    let err = validate_par_shape(&system, &par).expect_err("hydro count mismatch must be rejected");
    let SddpError::Validation(msg) = err else {
        panic!("expected SddpError::Validation, got {err:?}");
    };
    assert!(msg.contains("shape mismatch"), "message: {msg}");
    assert!(msg.contains("1 hydros"), "message: {msg}");
    assert!(msg.contains("2 hydros"), "message: {msg}");
}

/// A PAR built over one fewer stage than the system declares is rejected.
#[test]
fn validate_par_shape_stage_count_mismatch_is_err() {
    let system = minimal_system_2_hydros_with_history(2, None, vec![]);
    let hydro_ids: Vec<_> = system.hydros().iter().map(|h| h.id).collect();
    let short_stages = &system.stages()[..system.stages().len() - 1];
    let par = PrecomputedPar::build(system.inflow_models(), short_stages, &hydro_ids, None)
        .expect("par build ok");
    let err = validate_par_shape(&system, &par).expect_err("stage count mismatch must be rejected");
    assert!(matches!(err, SddpError::Validation(_)));
}

/// 12-month `Monthly` season map (`id == month_start - 1`), matching
/// [`minimal_system_2_hydros_with_history`]'s `season_id: Some(i)` stage
/// convention.
fn monthly_season_map_for_lag_seed_test() -> SeasonMap {
    let seasons = (0..12u32)
        .map(|i| novomodelo_core::temporal::SeasonDefinition {
            id: i as usize,
            label: format!("Month{}", i + 1),
            month_start: i + 1,
            day_start: None,
            month_end: None,
            day_end: None,
        })
        .collect();
    SeasonMap {
        cycle_type: novomodelo_core::temporal::SeasonCycleType::Monthly,
        seasons,
    }
}

/// Expected lag seeds — hydro 0 (id=1): lag0=600, lag1=500;
/// hydro 1 (id=2): lag0=200, lag1=100.
#[test]
fn build_initial_state_populates_lags_from_derived_values() {
    use super::build_initial_state;

    let system = minimal_system_2_hydros_with_history(1, None, vec![]);
    let layout = layout_for_lag_test(2, 2);
    // Entity-major: hydro 0 (id=1) at [0]=lag0, [1]=lag1; hydro 1 (id=2) at
    // [2]=lag0, [3]=lag1.
    let derived_lag_values = [600.0, 500.0, 200.0, 100.0];

    let state = build_initial_state(
        &system,
        &test_support::study_dims(),
        &layout,
        &derived_lag_values,
    );

    // State layout: storage(0..2), lags(2..6) in lag-major order.
    // Lag-major: slot = s + lag * N + h, where N = 2.
    let s = layout.state_dim_lag_range().start;
    assert!(
        (state[s] - 600.0).abs() < 1e-10,
        "lag0 hydro 0: expected 600.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 200.0).abs() < 1e-10,
        "lag0 hydro 1: expected 200.0, got {}",
        state[s + 1]
    );
    assert!(
        (state[s + 2] - 500.0).abs() < 1e-10,
        "lag1 hydro 0: expected 500.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 100.0).abs() < 1e-10,
        "lag1 hydro 1: expected 100.0, got {}",
        state[s + 3]
    );
    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
}

#[test]
fn build_initial_state_zero_derived_lag_values_leaves_zero_lags() {
    use super::build_initial_state;

    let system = minimal_system(2);
    let layout = layout_for_lag_test(1, 3);
    let derived_lag_values = [0.0; 3];

    let state = build_initial_state(
        &system,
        &test_support::study_dims(),
        &layout,
        &derived_lag_values,
    );

    let s = layout.state_dim_lag_range().start;
    for l in 0..3 {
        assert!(
            state[s + l].abs() < 1e-10,
            "lag slot {l} should be 0.0 when the derived lag values are zero, got {}",
            state[s + l]
        );
    }
}

/// No `recent_observations`, a monthly full-coverage `inflow_history` record:
/// the derived lag block orders December 2019 as lag0 and November 2019 as
/// lag1, per hydro.
#[test]
fn build_initial_state_derived_lags_match_positional_seed() {
    use super::build_initial_state;
    use novomodelo_stochastic::derive_inflow_seeds;

    let inflow_history = vec![
        InflowHistoryRow {
            hydro_id: EntityId(1),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
            value_m3s: 600.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(1),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 11, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            value_m3s: 500.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(2),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
            value_m3s: 200.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(2),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 11, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            value_m3s: 100.0,
        },
    ];
    let system = minimal_system_2_hydros_with_history(
        3,
        Some(monthly_season_map_for_lag_seed_test()),
        inflow_history,
    );
    let layout = layout_for_lag_test(2, 2);
    let first_stage = system
        .stages()
        .iter()
        .find(|s| s.id >= 0)
        .expect("study has a stage");
    let season_map = system
        .policy_graph()
        .season_map
        .as_ref()
        .expect("season map is set");

    let seeds = derive_inflow_seeds(
        system.inflow_history(),
        &system.initial_conditions().recent_observations,
        system.hydros(),
        first_stage,
        season_map,
        layout.max_par_order,
    );

    let state = build_initial_state(
        &system,
        &test_support::study_dims(),
        &layout,
        &seeds.lag_values,
    );

    // Lag-major: slot = s + lag * N + h, with h1=[600, 500] and h2=[200, 100].
    let s = layout.state_dim_lag_range().start;
    assert!(
        (state[s] - 600.0).abs() < 1e-10,
        "lag0 hydro 0: expected 600.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 200.0).abs() < 1e-10,
        "lag0 hydro 1: expected 200.0, got {}",
        state[s + 1]
    );
    assert!(
        (state[s + 2] - 500.0).abs() < 1e-10,
        "lag1 hydro 0: expected 500.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 100.0).abs() < 1e-10,
        "lag1 hydro 1: expected 100.0, got {}",
        state[s + 3]
    );
}

/// Build a 2-hydro system where hydro id=1 (the SMALLER id) has a LATER
/// `operational_start_date` than hydro id=2 (the LARGER id), so the canonical
/// `(operational_start_date, id)` order (`System::hydros()`) is
/// `[id=2, id=1]` — id-DESCENDING, not id-ascending. Accepts a caller-supplied
/// `InitialConditions` so a test can seed `storage` per hydro and check each
/// lands on its OWN coordinate.
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn staggered_dates_system_2_hydros(
    n_stages: usize,
    initial_conditions: novomodelo_core::InitialConditions,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let make_hydro = |id: i32, name: &str, start: NaiveDate| {
        builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: name.to_string(),
                operational_start_date: start,
                max_storage_hm3: 200.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 250.0,
                penalties: HydroPenalties {
                    spillage_cost: 0.01,
                    inflow_nonnegativity_cost: 1000.0,
                    ..HydroPenalties::uniform(0.0)
                },
                bus_id: EntityId(1),
                ..HydroSpec::default()
            },
        )
    };

    let earlier = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
    let later = NaiveDate::from_ymd_opt(2025, 6, 1).unwrap();

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2020, (i % 12 + 1) as u32, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(
                        if (i % 12 + 1) == 12 { 2021 } else { 2020 },
                        ((i % 12 + 1) % 12 + 1) as u32,
                        1,
                    )
                    .unwrap(),
                    season_id: Some(i),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    state_config: StageStateConfig {
                        storage: true,
                        inflow_lags: true,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .flat_map(|i| {
            [1_i32, 2].map(|hid| InflowModel {
                hydro_id: EntityId(hid),
                stage_id: i as i32,
                mean_m3s: 80.0,
                std_m3s: 20.0,
                ar_coefficients: vec![0.5, 0.3],
                residual_std_ratio: 0.8,
                annual: None,
            })
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![])
                .hydros(vec![
                    make_hydro(1, "H1_later", later),
                    make_hydro(2, "H2_earlier", earlier),
                ])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(initial_conditions.clone())
        },
        |_, _, penalties| {
            for hydro in 0..2 {
                for stage in 0..n_stages {
                    penalties
                        .hydro_penalties_mut(hydro, stage)
                        .storage_violation_below_cost = 500.0;
                }
            }
        },
    );

    // Canonical order sorts by (operational_start_date, id): the earlier-date
    // hydro (id=2) must land at position 0, the later-date hydro (id=1) at
    // position 1 — id-descending. A test relying on this fixture to trigger
    // the staggered-order bug depends on this invariant holding.
    assert_eq!(system.hydros()[0].id, EntityId(2));
    assert_eq!(system.hydros()[1].id, EntityId(1));

    system
}

/// Regression: under a STAGGERED-commissioning system where the canonical
/// `(operational_start_date, id)` hydro order is id-DESCENDING (hydro id=1's
/// later commissioning date sorts it after hydro id=2), `build_initial_state`
/// must seed each hydro's OWN declared storage and lag values —
/// `binary_search_by_key` over `hydros()` requires id-ascending order and
/// silently drops the out-of-order record to the default `0.0`. The lag block
/// is fed positionally via `derived_lag_values` (entity-major, position 0 =
/// hydro id=2, position 1 = hydro id=1 — the canonical order), so this also
/// exercises that `build_initial_state` trusts the caller's pre-ordering with
/// no id lookup of its own.
#[test]
fn test_initial_state_seeds_correctly_under_staggered_commissioning_dates() {
    use super::build_initial_state;

    let h1_storage = 111.0_f64;
    let h2_storage = 222.0_f64;
    let h1_past = [11.0_f64, 12.0_f64];
    let h2_past = [21.0_f64, 22.0_f64];

    let ic = novomodelo_core::InitialConditions {
        storage: vec![
            novomodelo_core::HydroStorage {
                hydro_id: EntityId(1),
                value_hm3: h1_storage,
            },
            novomodelo_core::HydroStorage {
                hydro_id: EntityId(2),
                value_hm3: h2_storage,
            },
        ],
        filling_storage: vec![],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let system = staggered_dates_system_2_hydros(1, ic);
    let layout = layout_for_lag_test(2, 2);
    // Entity-major, canonical position order [id=2, id=1]: position 0 (h2)
    // carries h2_past, position 1 (h1) carries h1_past.
    let derived_lag_values = [h2_past[0], h2_past[1], h1_past[0], h1_past[1]];

    let state = build_initial_state(
        &system,
        &test_support::study_dims(),
        &layout,
        &derived_lag_values,
    );

    // Storage: state[0] is hydro id=2's own coordinate (canonical position 0),
    // state[1] is hydro id=1's own coordinate (canonical position 1).
    assert!(
        (state[0] - h2_storage).abs() < 1e-10,
        "hydro id=2 (canonical position 0) storage should be its own IC value {h2_storage}, got {}",
        state[0]
    );
    assert!(
        (state[1] - h1_storage).abs() < 1e-10,
        "hydro id=1 (canonical position 1) storage should be its own IC value {h1_storage}, got {}",
        state[1]
    );

    // Lag block: lag-major layout, slot = lag_start + lag * N + idx.
    let s = layout.state_dim_lag_range().start;
    assert!(
        (state[s] - h2_past[0]).abs() < 1e-10,
        "hydro id=2 lag0 should be its own derived value {}, got {}",
        h2_past[0],
        state[s]
    );
    assert!(
        (state[s + 1] - h1_past[0]).abs() < 1e-10,
        "hydro id=1 lag0 should be its own derived value {}, got {}",
        h1_past[0],
        state[s + 1]
    );
    assert!(
        (state[s + 2] - h2_past[1]).abs() < 1e-10,
        "hydro id=2 lag1 should be its own derived value {}, got {}",
        h2_past[1],
        state[s + 2]
    );
    assert!(
        (state[s + 3] - h1_past[1]).abs() < 1e-10,
        "hydro id=1 lag1 should be its own derived value {}, got {}",
        h1_past[1],
        state[s + 3]
    );
}

/// 2-hydro fixture: hydro 2 is a filling reservoir, hydro 1 operating, with
/// caller-supplied `initial_conditions`. `start_stage_id` sets hydro 2's
/// filling start stage (0 = mid-filling seed; >0 = empty pit).
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn filling_system_2_hydros(
    n_stages: usize,
    start_stage_id: i32,
    initial_conditions: novomodelo_core::InitialConditions,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let make_hydro = |id: i32, name: &str, filling: Option<novomodelo_core::FillingConfig>| {
        builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: name.to_string(),
                entry_stage_id: filling.as_ref().map(|f| f.start_stage_id + 1),
                max_storage_hm3: 200.0,
                max_turbined_m3s: 100.0,
                max_generation_mw: 250.0,
                filling,
                penalties: HydroPenalties {
                    spillage_cost: 0.01,
                    inflow_nonnegativity_cost: 1000.0,
                    ..HydroPenalties::uniform(0.0)
                },
                bus_id: EntityId(1),
                ..HydroSpec::default()
            },
        )
    };

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2020, (i % 12 + 1) as u32, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(
                        if (i % 12 + 1) == 12 { 2021 } else { 2020 },
                        ((i % 12 + 1) % 12 + 1) as u32,
                        1,
                    )
                    .unwrap(),
                    season_id: Some(i),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    state_config: StageStateConfig {
                        storage: true,
                        inflow_lags: true,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .flat_map(|i| {
            [1_i32, 2].map(|hid| InflowModel {
                hydro_id: EntityId(hid),
                stage_id: i as i32,
                mean_m3s: 80.0,
                std_m3s: 20.0,
                ar_coefficients: vec![0.5, 0.3],
                residual_std_ratio: 0.8,
                annual: None,
            })
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let filling = Some(novomodelo_core::FillingConfig {
        start_stage_id,
        filling_min_rate_m3s: 50.0,
    });

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![])
                .hydros(vec![
                    make_hydro(1, "H1", None),
                    make_hydro(2, "H2_FILL", filling),
                ])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(initial_conditions.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..n_stages {
                bounds.hydro_bounds_mut(1, stage).filling_min_rate_m3s = 0.0;
                for hydro in 0..2 {
                    penalties
                        .hydro_penalties_mut(hydro, stage)
                        .storage_violation_below_cost = 500.0;
                }
            }
        },
    )
}

#[test]
fn build_initial_state_seeds_filling_storage() {
    use super::build_initial_state;

    let seed = 120.0_f64;
    let ic = novomodelo_core::InitialConditions {
        storage: vec![],
        filling_storage: vec![novomodelo_core::HydroStorage {
            hydro_id: EntityId(2),
            value_hm3: seed,
        }],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let system = filling_system_2_hydros(1, 0, ic);
    let layout = layout_for_lag_test(2, 2);

    let state = build_initial_state(&system, &test_support::study_dims(), &layout, &[0.0; 4]);

    // Hydro id=2 is at system index 1; its storage coordinate is state[1].
    assert!(
        (state[1] - seed).abs() < 1e-10,
        "filling hydro storage coordinate should carry the seed {seed}, got {}",
        state[1]
    );
    // The operating hydro (id=1) had no storage IC, so its coordinate is 0.
    assert!(
        state[0].abs() < 1e-10,
        "non-seeded operating hydro storage should be 0.0, got {}",
        state[0]
    );
}

#[test]
fn build_initial_state_filling_empty_pit_is_zero() {
    use super::build_initial_state;

    let ic = novomodelo_core::InitialConditions {
        storage: vec![],
        filling_storage: vec![novomodelo_core::HydroStorage {
            hydro_id: EntityId(2),
            value_hm3: 0.0,
        }],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let system = filling_system_2_hydros(1, 1, ic);
    let layout = layout_for_lag_test(2, 2);

    let state = build_initial_state(&system, &test_support::study_dims(), &layout, &[0.0; 4]);

    assert!(
        state[1].abs() < 1e-10,
        "empty-pit filling hydro storage should be 0.0, got {}",
        state[1]
    );
}

#[test]
fn build_initial_state_unknown_filling_hydro_skipped() {
    use super::build_initial_state;

    let layout = layout_for_lag_test(2, 2);
    let study_dims = test_support::study_dims();

    let baseline_ic = novomodelo_core::InitialConditions {
        storage: vec![],
        filling_storage: vec![],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let baseline_system = filling_system_2_hydros(1, 0, baseline_ic);
    let baseline = build_initial_state(&baseline_system, &study_dims, &layout, &[0.0; 4]);

    let ic = novomodelo_core::InitialConditions {
        storage: vec![],
        filling_storage: vec![novomodelo_core::HydroStorage {
            hydro_id: EntityId(99),
            value_hm3: 150.0,
        }],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let system = filling_system_2_hydros(1, 0, ic);
    let state = build_initial_state(&system, &study_dims, &layout, &[0.0; 4]);

    assert_eq!(
        state, baseline,
        "an unknown filling hydro_id must be silently skipped, leaving the \
             no-filling baseline state unchanged"
    );
}

#[test]
fn build_initial_state_mixed_operating_and_filling_seeds() {
    use super::build_initial_state;

    let operating_seed = 175.0_f64;
    let filling_seed = 90.0_f64;
    let ic = novomodelo_core::InitialConditions {
        storage: vec![novomodelo_core::HydroStorage {
            hydro_id: EntityId(1),
            value_hm3: operating_seed,
        }],
        filling_storage: vec![novomodelo_core::HydroStorage {
            hydro_id: EntityId(2),
            value_hm3: filling_seed,
        }],
        past_anticipated_commitments: vec![],
        recent_observations: vec![],
        past_defluences: vec![],
    };
    let system = filling_system_2_hydros(1, 0, ic);
    let layout = layout_for_lag_test(2, 2);
    // Entity-major: hydro 0 (id=1) at [0]=lag0, [1]=lag1; hydro 1 (id=2) at
    // [2]=lag0, [3]=lag1 — identical to the operating-only case.
    let derived_lag_values = [600.0, 500.0, 200.0, 100.0];

    let state = build_initial_state(
        &system,
        &test_support::study_dims(),
        &layout,
        &derived_lag_values,
    );

    assert!(
        (state[0] - operating_seed).abs() < 1e-10,
        "operating hydro storage should be {operating_seed}, got {}",
        state[0]
    );
    assert!(
        (state[1] - filling_seed).abs() < 1e-10,
        "filling hydro storage should be {filling_seed}, got {}",
        state[1]
    );

    // Lag block, identical to the operating-only case (lag-major: slot = s +
    // lag * N + h, N = 2).
    let s = layout.state_dim_lag_range().start;
    assert!(
        (state[s] - 600.0).abs() < 1e-10,
        "lag0 hydro 0: expected 600.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 200.0).abs() < 1e-10,
        "lag0 hydro 1: expected 200.0, got {}",
        state[s + 1]
    );
    assert!(
        (state[s + 2] - 500.0).abs() < 1e-10,
        "lag1 hydro 0: expected 500.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 100.0).abs() < 1e-10,
        "lag1 hydro 1: expected 100.0, got {}",
        state[s + 3]
    );
}

/// End-to-end: `StudySetup::new`'s hoisted `derive_inflow_seeds` call feeds
/// `build_initial_state`'s lag block from `inflow_history`. Stage 0 is
/// January 2020 (`season_id: Some(0)`, a full-coverage month), so each
/// hydro's k=1/k=2 previous-occurrence windows (December/November 2019)
/// resolve to their record's `value_m3s` verbatim.
#[test]
fn study_setup_initial_state_has_nonzero_lags_from_derived_inflow_history() {
    let inflow_history = vec![
        InflowHistoryRow {
            hydro_id: EntityId(1),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
            value_m3s: 600.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(1),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 11, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            value_m3s: 500.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(2),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(),
            value_m3s: 200.0,
        },
        InflowHistoryRow {
            hydro_id: EntityId(2),
            start_date: chrono::NaiveDate::from_ymd_opt(2019, 11, 1).unwrap(),
            end_date: chrono::NaiveDate::from_ymd_opt(2019, 12, 1).unwrap(),
            value_m3s: 100.0,
        },
    ];
    let system = minimal_system_2_hydros_with_history(
        3,
        Some(monthly_season_map_for_lag_seed_test()),
        inflow_history,
    );
    let config = minimal_config(1, 10);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup with inflow_history");

    let state = &setup.inputs.initial.state;

    // With 2 hydros (N=2) and max_par_order=2 (L=2), lag slots start at N=2.
    // Lag-major layout: slot = lag_start + lag * N + h.
    let n_hydros = 2;
    let lag_start = n_hydros;
    assert!(
        (state[lag_start] - 600.0).abs() < 1e-10,
        "lag0 hydro 0 should be 600.0 via StudySetup, got {}",
        state[lag_start]
    );
    assert!(
        (state[lag_start + 1] - 200.0).abs() < 1e-10,
        "lag0 hydro 1 should be 200.0 via StudySetup, got {}",
        state[lag_start + 1]
    );
    assert!(
        (state[lag_start + 2] - 500.0).abs() < 1e-10,
        "lag1 hydro 0 should be 500.0 via StudySetup, got {}",
        state[lag_start + 2]
    );
    assert!(
        (state[lag_start + 3] - 100.0).abs() < 1e-10,
        "lag1 hydro 1 should be 100.0 via StudySetup, got {}",
        state[lag_start + 3]
    );
}

#[test]
fn build_initial_state_no_lags_state_is_storage_only() {
    use super::build_initial_state;

    let system = minimal_system(2);
    let layout = layout_for_lag_test(1, 0);

    // n_state = N*(1+L) = 1*(1+0) = 1
    assert_eq!(layout.n_state, 1);
    assert!(
        layout.state_dim_lag_range().is_empty(),
        "inflow_lags range should be empty for L=0"
    );

    let state = build_initial_state(&system, &test_support::study_dims(), &layout, &[]);

    assert_eq!(state.len(), 1, "state length must equal n_state=1");
}

// -----------------------------------------------------------------------
// build_initial_state — commit_in seed
// -----------------------------------------------------------------------

/// `GeometryDims` for 1 hydro, 0 lags, and the given anticipated metadata. The
/// anticipated `build_initial_state` tests derive their `StudyDimensions` from
/// these dims (`study_dims_for`), so geometry and study shape stay aligned.
fn counts_with_anticipated(
    n_anticipated: usize,
    k_values: &[usize],
    anticipated_positions: &[usize],
) -> test_support::GeometryDims {
    let lead_stages = k_values.iter().copied().max().unwrap_or(0);
    test_support::GeometryDims {
        hydro_count: 1,
        n_thermals: n_anticipated, // at least cover the anticipated plants
        n_buses: 1,
        n_blks: 1,
        n_anticipated,
        lead_stages,
        anticipated_plants: test_support::anticipated_plants_at(anticipated_positions),
        ..Default::default()
    }
}

/// The `i`-th stage's `[start_date, end_date)` window shared by
/// `system_with_anticipated_thermals` and
/// `system_with_two_anticipated_thermals_staggered_dates`: a fixed 31-day
/// block chained from `2024-01-01`. A window's real calendar span must equal
/// its stage's declared `duration_hours` (744.0) for `StageCalendar::coverage`
/// to resolve a whole-stage window at fraction 1.0 — a true calendar month
/// (28-31 days) would drift against the fixed 744-hour declaration.
fn anticipated_stage_window(i: usize) -> (chrono::NaiveDate, chrono::NaiveDate) {
    use chrono::TimeDelta;
    let start = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap() + TimeDelta::days(31 * i as i64);
    let end = start + TimeDelta::days(31);
    (start, end)
}

/// N anticipated thermals with the given `lead_stages`; IDs are `10 + i` (kept
/// clear of the bus id 1 and hydro id 3). `past_commits` must be pre-sorted by
/// `thermal_id`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn system_with_anticipated_thermals(
    k_values: &[u32],
    past_commits: Vec<novomodelo_core::AnticipatedCommitmentHistory>,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermals: Vec<Thermal> = k_values
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            builders::make_thermal(
                EntityId(10 + i as i32),
                ThermalSpec {
                    name: format!("AT{i}"),
                    bus_id: EntityId(1),
                    max_generation_mw: 500.0,
                    cost_per_mwh: 50.0,
                    anticipated_config: Some(AnticipatedConfig::LeadStages(k)),
                    ..ThermalSpec::default()
                },
            )
        })
        .collect();

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let n_stages = 3_usize;
    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            let (start_date, end_date) = anticipated_stage_window(i);
            builders::make_stage(
                i,
                StageSpec {
                    start_date,
                    end_date,
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(thermals.clone())
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(novomodelo_core::InitialConditions {
                    storage: vec![],
                    filling_storage: vec![],
                    past_anticipated_commitments: past_commits.clone(),
                    recent_observations: vec![],
                    past_defluences: vec![],
                })
        },
        |system, bounds, penalties| {
            for thermal in 0..system.thermals().len() {
                for stage in 0..bounds.n_stages() {
                    bounds.thermal_block_base_mut(thermal, stage).cost_per_mwh = 0.0;
                }
            }
            for stage in 0..penalties.n_stages() {
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

/// Build a 1-bus / 1-hydro / 2-thermal system where thermal id=10 (K=2, the
/// SMALLER id) has a LATER `operational_start_date` than thermal id=11 (K=3,
/// the LARGER id), so the canonical `(operational_start_date, id)` order
/// (`System::thermals()`) is `[id=11, id=10]` — id-DESCENDING, not
/// id-ascending. Mirrors [`system_with_anticipated_thermals`] but with
/// staggered dates, exercising the thermal id->position lookup under the
/// same bug trigger as the hydro-side fixtures.
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn system_with_two_anticipated_thermals_staggered_dates(
    past_commits: Vec<novomodelo_core::AnticipatedCommitmentHistory>,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let earlier = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
    let later = NaiveDate::from_ymd_opt(2025, 6, 1).unwrap();

    let thermals = vec![
        builders::make_thermal(
            EntityId(10),
            ThermalSpec {
                name: "AT10_later".to_string(),
                operational_start_date: later,
                bus_id: EntityId(1),
                max_generation_mw: 500.0,
                cost_per_mwh: 50.0,
                anticipated_config: Some(AnticipatedConfig::LeadStages(2)),
                ..ThermalSpec::default()
            },
        ),
        builders::make_thermal(
            EntityId(11),
            ThermalSpec {
                name: "AT11_earlier".to_string(),
                operational_start_date: earlier,
                bus_id: EntityId(1),
                max_generation_mw: 500.0,
                cost_per_mwh: 50.0,
                anticipated_config: Some(AnticipatedConfig::LeadStages(3)),
                ..ThermalSpec::default()
            },
        ),
    ];

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let n_stages = 3_usize;
    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            let (start_date, end_date) = anticipated_stage_window(i);
            builders::make_stage(
                i,
                StageSpec {
                    start_date,
                    end_date,
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(thermals.clone())
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(novomodelo_core::InitialConditions {
                    storage: vec![],
                    filling_storage: vec![],
                    past_anticipated_commitments: past_commits.clone(),
                    recent_observations: vec![],
                    past_defluences: vec![],
                })
        },
        |system, bounds, penalties| {
            for thermal in 0..system.thermals().len() {
                for stage in 0..bounds.n_stages() {
                    bounds.thermal_block_base_mut(thermal, stage).cost_per_mwh = 0.0;
                }
            }
            for stage in 0..penalties.n_stages() {
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    );

    // Canonical order sorts by (operational_start_date, id): the earlier-date
    // thermal (id=11) must land at position 0, the later-date thermal (id=10)
    // at position 1 — id-descending. A test relying on this fixture to
    // trigger the staggered-order bug depends on this invariant holding.
    assert_eq!(system.thermals()[0].id, EntityId(11));
    assert_eq!(system.thermals()[1].id, EntityId(10));

    system
}

/// Regression: under a STAGGERED-commissioning system where the canonical
/// `(operational_start_date, id)` thermal order is id-DESCENDING (thermal
/// id=10's later commissioning date sorts it after thermal id=11),
/// `build_initial_state` must seed each anticipated thermal's OWN declared
/// `past_anticipated_commitments` — `binary_search_by_key` over `thermals()`
/// requires id-ascending order and silently drops the out-of-order thermal's
/// entire commitment history.
#[test]
fn build_initial_state_anticipated_seed_correct_under_staggered_commissioning_dates() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let (s2_start, s2_end) = anticipated_stage_window(2);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 10.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 20.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 100.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 200.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s2_start,
            end_date: s2_end,
            value_mw: 300.0,
        },
    ];
    let system = system_with_two_anticipated_thermals_staggered_dates(past_commits);

    // Canonical (global) order is [id=11 (K=3), id=10 (K=2)]: k_values and
    // thermal_indices follow that order, not declaration order.
    let layout = layout_with_anticipated(&[3, 2]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(2, &[3, 2], &[0, 1])),
        &layout,
        &[],
    );

    let s = layout.commit_out.start;
    // plant 0 = thermal id=11 (canonical position 0, K=3, own values [100,200,300])
    // plant 1 = thermal id=10 (canonical position 1, K=2, own values [10,20])
    assert!(
        (state[s] - 100.0).abs() < 1e-10,
        "thermal id=11 slot 0 should be its own IC value 100.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 10.0).abs() < 1e-10,
        "thermal id=10 slot 0 should be its own IC value 10.0, got {}",
        state[s + 1]
    );
    assert!(
        (state[s + 2] - 200.0).abs() < 1e-10,
        "thermal id=11 slot 1 should be its own IC value 200.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 20.0).abs() < 1e-10,
        "thermal id=10 slot 1 should be its own IC value 20.0, got {}",
        state[s + 3]
    );
    assert!(
        (state[s + 4] - 300.0).abs() < 1e-10,
        "thermal id=11 slot 2 should be its own IC value 300.0, got {}",
        state[s + 4]
    );
    assert!(
        state[s + 5].abs() < 1e-10,
        "thermal id=10 slot 2 (K=2 padding) should be 0.0, got {}",
        state[s + 5]
    );

    // Numeric neutrality: resolving through StageCalendar::coverage lands
    // bit-identical (`==`, not an epsilon compare) to a positional per-stage
    // splice for the same values.
    assert_eq!(
        state[s..s + 6],
        [100.0, 10.0, 200.0, 20.0, 300.0, 0.0],
        "anticipated seed must be bit-identical to a positional splice"
    );
}

#[test]
fn build_initial_state_no_anticipated_is_all_zero() {
    use super::build_initial_state;

    let system = minimal_system(2);
    let layout = layout_for_lag_test(1, 0);

    assert_eq!(layout.n_anticipated, 0);
    assert!(layout.commit_out.is_empty());

    let state = build_initial_state(&system, &test_support::study_dims(), &layout, &[]);

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    // All slots are 0.0 — storage IC is empty in minimal_system.
    assert!(
        state.iter().all(|&v| v == 0.0),
        "all state slots must be 0.0 when no anticipated thermals and no ICs set"
    );
}

/// Slot-major layout (`n_ant=1`), per-stage windowed values `[50.0, 75.0]`:
///   slot 0 (`ant_start`)   → 50.0
///   slot 1 (`ant_start+1`) → 75.0
#[test]
fn build_initial_state_single_anticipated_thermal_k2() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    // Thermal ID 10 is the first (and only) anticipated plant.
    // The system thermals() sorts by ID, so global_idx == 0 for ID 10.
    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 50.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 75.0,
        },
    ];
    let system = system_with_anticipated_thermals(&[2], past_commits);

    let layout = layout_with_anticipated(&[2]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(1, &[2], &[0])),
        &layout,
        &[],
    );

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    let ant_start = layout.commit_out.start;
    assert!(
        (state[ant_start] - 50.0).abs() < 1e-10,
        "slot 0 expected 50.0, got {}",
        state[ant_start]
    );
    assert!(
        (state[ant_start + 1] - 75.0).abs() < 1e-10,
        "slot 1 expected 75.0, got {}",
        state[ant_start + 1]
    );
}

/// Slot-major layout (`n_ant=2`, `k_max=3`):
/// - (slot 0, plant 0) `ant_start+0*2+0` → 10.0
/// - (slot 0, plant 1) `ant_start+0*2+1` → 100.0
/// - (slot 1, plant 0) `ant_start+1*2+0` → 20.0
/// - (slot 1, plant 1) `ant_start+1*2+1` → 200.0
/// - (slot 2, plant 0) `ant_start+2*2+0` → 0.0  (padding: `K_0=2` < `k_max=3`)
/// - (slot 2, plant 1) `ant_start+2*2+1` → 300.0
#[test]
fn build_initial_state_two_anticipated_thermals_mixed_k() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    // Thermal IDs 10 (K=2) and 11 (K=3); sorted ascending so global order
    // in system.thermals() is idx 0 → ID 10, idx 1 → ID 11.
    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let (s2_start, s2_end) = anticipated_stage_window(2);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 10.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 20.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 100.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 200.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s2_start,
            end_date: s2_end,
            value_mw: 300.0,
        },
    ];
    let system = system_with_anticipated_thermals(&[2, 3], past_commits);

    let layout = layout_with_anticipated(&[2, 3]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(2, &[2, 3], &[0, 1])),
        &layout,
        &[],
    );

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    // offset from ant_start = slot * n_ant + plant.
    let s = layout.commit_out.start;

    assert!(
        (state[s] - 10.0).abs() < 1e-10,
        "slot 0 plant 0: expected 10.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 100.0).abs() < 1e-10,
        "slot 0 plant 1: expected 100.0, got {}",
        state[s + 1]
    );
    assert!(
        (state[s + 2] - 20.0).abs() < 1e-10,
        "slot 1 plant 0: expected 20.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 200.0).abs() < 1e-10,
        "slot 1 plant 1: expected 200.0, got {}",
        state[s + 3]
    );
    assert!(
        state[s + 4].abs() < 1e-10,
        "slot 2 plant 0 (K_0=2 padding): expected 0.0, got {}",
        state[s + 4]
    );
    assert!(
        (state[s + 5] - 300.0).abs() < 1e-10,
        "slot 2 plant 1: expected 300.0, got {}",
        state[s + 5]
    );
}

#[test]
fn build_initial_state_empty_past_commitments_leaves_zeros() {
    use super::build_initial_state;

    let system = system_with_anticipated_thermals(&[2], vec![]);

    let layout = layout_with_anticipated(&[2]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(1, &[2], &[0])),
        &layout,
        &[],
    );

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    let ant_start = layout.commit_out.start;
    let ant_end = layout.commit_out.end;
    for (i, &v) in state[ant_start..ant_end].iter().enumerate() {
        assert!(v.abs() < 1e-10, "commit_in slot {i} expected 0.0, got {v}");
    }
}

#[test]
fn build_initial_state_unknown_thermal_id_silently_skipped() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    let (s0_start, s0_end) = anticipated_stage_window(0);
    let past_commits = vec![AnticipatedCommitmentHistory {
        thermal_id: EntityId(99999),
        start_date: s0_start,
        end_date: s0_end,
        value_mw: 42.0,
    }];
    let system = system_with_anticipated_thermals(&[2], past_commits);

    let layout = layout_with_anticipated(&[2]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(1, &[2], &[0])),
        &layout,
        &[],
    );

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    let ant_start = layout.commit_out.start;
    let ant_end = layout.commit_out.end;
    for (i, &v) in state[ant_start..ant_end].iter().enumerate() {
        assert!(
            v.abs() < 1e-10,
            "commit_in slot {i} expected 0.0 for unknown ID, got {v}"
        );
    }
}

/// `past_anticipated_commitments` carries one window `100.0` for plant 0
/// (`K_0=1`, tiling its single leading stage) and two windows `[50.0, 75.0]`
/// for plant 1 (`K_1=2`, one per leading stage) — each plant's windows tile
/// its leading `K_i` stages exactly (the contract novomodelo-io's validator
/// enforces in production).
///
/// Expected layout (`n_ant = 2`, slot-major):
///   - `ant_start + 0*2 + 0` (slot 0, plant 0) -> 100.0  (seed)
///   - `ant_start + 0*2 + 1` (slot 0, plant 1) ->  50.0  (seed)
///   - `ant_start + 1*2 + 0` (slot 1, plant 0) ->   0.0  (padding; `K_0=1` < `k_max=2`)
///   - `ant_start + 1*2 + 1` (slot 1, plant 1) ->  75.0  (seed)
///
/// The padding-slot `debug_assert!` must not fire — the `.take(k_i)` clamp on
/// the resolved coverage iterator prevents writing past slot `K_0=1` on plant 0.
#[test]
fn build_initial_state_anticipated_seed_padding_slot_stays_zero() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 100.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 50.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 75.0,
        },
    ];
    let system = system_with_anticipated_thermals(&[1, 2], past_commits);
    let layout = layout_with_anticipated(&[1, 2]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(2, &[1, 2], &[0, 1])),
        &layout,
        &[],
    );

    assert_eq!(
        state.len(),
        layout.n_state,
        "state length must equal n_state"
    );
    let s = layout.commit_out.start;
    let n_ant = layout.n_anticipated;
    assert_eq!(n_ant, 2);
    assert_eq!(layout.k_max, 2);

    assert!(
        (state[s] - 100.0).abs() < 1e-10,
        "slot 0 plant 0 expected 100.0, got {}",
        state[s]
    );
    assert!(
        (state[s + 1] - 50.0).abs() < 1e-10,
        "slot 0 plant 1 expected 50.0, got {}",
        state[s + 1]
    );
    // Padding slot: the invariant the debug_assert! protects.
    assert!(
        state[s + 2].abs() < 1e-10,
        "padding slot 1 plant 0 expected 0.0, got {}",
        state[s + 2]
    );
    assert!(
        (state[s + 3] - 75.0).abs() < 1e-10,
        "slot 1 plant 1 expected 75.0, got {}",
        state[s + 3]
    );
}

/// The ring-depth under-sizing reproduction's seeds (the sizing contract lives
/// in `.claude/rules/sddp.md`, "Ring depth sizing"): four
/// `AnticipatedCommitmentHistory` windows tiling
/// [`minimal_system_with_anticipated_and_commitments`]'s `[168.0, 168.0, 168.0,
/// 648.0]`-hour calendar (`2024-01-01` cursor) at distinct values
/// `100/200/300/400`.
fn bug_doc_reproduction_past_commits() -> Vec<novomodelo_core::AnticipatedCommitmentHistory> {
    use novomodelo_core::AnticipatedCommitmentHistory;

    vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 8).unwrap(),
            value_mw: 100.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 8).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 15).unwrap(),
            value_mw: 200.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 15).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 1, 22).unwrap(),
            value_mw: 300.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2024, 1, 22).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2024, 2, 18).unwrap(),
            value_mw: 400.0,
        },
    ]
}

/// Bug doc's reproduction shape: a `LeadTime(1160.0)` thermal whose lead
/// resolves all four study deliveries pre-study, plus one post-study month —
/// [`resolve_anticipated_commitments_widens_lead_time_plant_lead_to_the_ring_depth`]
/// pins `resolution.anchored_depth() == 4` and `lead_stages == [4]` for this exact shape.
fn bug_doc_reproduction_system() -> novomodelo_core::System {
    let post_study = PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: NaiveDate::from_ymd_opt(2024, 2, 18).unwrap(),
            duration_hours: 648.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    minimal_system_with_anticipated_and_commitments(
        &[168.0, 168.0, 168.0, 648.0],
        AnticipatedConfig::LeadTime(1160.0),
        Some(post_study),
        bug_doc_reproduction_past_commits(),
    )
}

/// Reproduces the ring-depth under-sizing defect (the sizing contract in
/// `.claude/rules/sddp.md`, "Ring depth sizing"): when `K_i` is
/// undersized to the occupancy max `3`, the `.take(k_i)` clamp drops the stage-3
/// window and modular aliasing fishes stage 0's `100.0` for stage 3. With `K_i`
/// sized to the ring depth `4`, all four leading stages seed at four distinct
/// offsets, stage 3 holding its own `400.0`.
#[test]
fn initial_state_seeds_every_leading_commitment_under_the_widened_ring_depth() {
    use super::build_initial_state;

    let system = bug_doc_reproduction_system();
    let layout = layout_with_anticipated(&[4]);

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(1, &[4], &[0])),
        &layout,
        &[],
    );

    let s = layout.commit_out.start;
    assert_eq!(
        state[s..s + 4],
        [100.0, 200.0, 300.0, 400.0],
        "all four leading stages must land at four distinct offsets"
    );
    assert!(
        (state[s + 3] - 400.0).abs() < 1e-10,
        "stage-3 slot must hold its own seed 400.0, not stage 0's aliased 100.0, got {}",
        state[s + 3]
    );
}

/// A short-lead plant's padding range `[K_i, k_max)` stays zero even when a
/// sibling plant's own lead widens the shared ring past it: plant 0 tiles
/// every ring slot with its own seed while plant 1 covers only its own
/// leading stage, leaving plant 1's remaining slots as genuine, non-empty
/// padding for the encoder-driven loop to protect.
#[test]
fn initial_state_leaves_padding_slots_zero() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let (s2_start, s2_end) = anticipated_stage_window(2);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 111.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 222.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s2_start,
            end_date: s2_end,
            value_mw: 333.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(11),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 444.0,
        },
    ];
    let system = system_with_anticipated_thermals(&[3, 1], past_commits);
    let layout = layout_with_anticipated(&[3, 1]);
    let k_i_short = layout.anticipated_lead_stages[1];
    assert!(
        k_i_short < layout.k_max,
        "fixture must leave a non-empty padding range to exercise"
    );

    let state = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(2, &[3, 1], &[0, 1])),
        &layout,
        &[],
    );

    let s = layout.commit_out.start;
    let plant0_seeds = [111.0, 222.0, 333.0];
    for (slot, &expected) in plant0_seeds.iter().enumerate() {
        let off = s + layout.commitment_hold_in_study_offset(0, slot);
        assert!(
            (state[off] - expected).abs() < 1e-10,
            "plant 0 slot {slot} expected {expected}, got {}",
            state[off]
        );
    }
    let off_plant1_seed = s + layout.commitment_hold_in_study_offset(1, 0);
    assert!(
        (state[off_plant1_seed] - 444.0).abs() < 1e-10,
        "plant 1 slot 0 expected 444.0, got {}",
        state[off_plant1_seed]
    );

    for slot in k_i_short..layout.k_max {
        let off = s + layout.commitment_hold_in_study_offset(1, slot);
        assert_eq!(state[off], 0.0, "padding slot {slot} must be 0.0");
    }
}

/// The seed walk's covered-stage cross-check: a layout whose `anticipated_lead_stages`
/// is deliberately narrower than a covered stage in `past_anticipated_commitments`
/// simulates a resolver/validator desync — never reachable through novomodelo-io's own
/// coverage rule — and the `debug_assert!` guarding the silent-drop replacement
/// fires in a debug build.
#[test]
#[should_panic(expected = "covered stage beyond plant's own lead")]
fn initial_state_rejects_a_covered_stage_beyond_the_plants_own_lead() {
    use super::build_initial_state;
    use novomodelo_core::AnticipatedCommitmentHistory;

    let (s0_start, s0_end) = anticipated_stage_window(0);
    let (s1_start, s1_end) = anticipated_stage_window(1);
    let past_commits = vec![
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s0_start,
            end_date: s0_end,
            value_mw: 100.0,
        },
        AnticipatedCommitmentHistory {
            thermal_id: EntityId(10),
            start_date: s1_start,
            end_date: s1_end,
            value_mw: 200.0,
        },
    ];
    let system = system_with_anticipated_thermals(&[2], past_commits);
    // Deliberately narrower than a resolved K_i would ever be for this
    // fully-covered history: simulates the desync the cross-check guards.
    let layout = layout_with_anticipated(&[1]);

    let _ = build_initial_state(
        &system,
        &test_support::study_dims_for(&counts_with_anticipated(1, &[1], &[0])),
        &layout,
        &[],
    );
}

#[test]
fn historical_library_none_for_insample() {
    let system = minimal_system(2);
    let config = minimal_config(1, 5);
    let setup = setup_with_config(&system, &config);

    assert!(
        setup
            .inputs
            .scenario_libraries
            .training
            .historical
            .is_none(),
        "historical_library must be None for InSample scheme"
    );
    assert!(
        setup
            .inputs
            .scenario_libraries
            .training
            .external_inflow
            .is_none(),
        "external_inflow_library must be None for InSample scheme"
    );
    assert!(
        setup
            .inputs
            .scenario_libraries
            .training
            .external_load
            .is_none(),
        "external_load_library must be None for InSample load scheme"
    );
    assert!(
        setup
            .inputs
            .scenario_libraries
            .training
            .external_ncs
            .is_none(),
        "external_ncs_library must be None for InSample ncs scheme"
    );
}

/// `Historical`-scheme fixture with the inflow history needed to discover at
/// least one window: 2 monthly stages (seasons 0-1) and data covering
/// 1990-1991. With `max_par_order = 0`, a window is valid when both study
/// months are observed — year 1990 covers months 0-1, so it qualifies.
fn system_with_historical_inflow(n_stages: usize) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 28).unwrap(),
                    season_id: Some(i % 12),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 720.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let inflow_history: Vec<InflowHistoryRow> = (1990_i32..=1991)
        .flat_map(|year| {
            (1u32..=12).map(move |month| {
                let start_date = NaiveDate::from_ymd_opt(year, month, 1).unwrap();
                InflowHistoryRow {
                    hydro_id: EntityId(3),
                    start_date,
                    end_date: start_date.succ_opt().unwrap(),
                    value_m3s: 80.0 + f64::from(year - 1990) * 5.0,
                }
            })
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .inflow_history(inflow_history.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

#[test]
fn historical_library_built_when_scheme_is_historical() {
    let system = system_with_historical_inflow(2);
    let config = minimal_config_with_schemes(1, 5, Some(RawSamplingScheme::Historical), None, None);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::Historical),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let lib = setup
        .inputs
        .scenario_libraries
        .training
        .historical
        .as_ref()
        .expect("expected Some(HistoricalScenarioLibrary) for Historical scheme");
    assert!(
        lib.n_windows() > 0,
        "expected at least one historical window, got 0"
    );
    assert_eq!(
        lib.n_stages(),
        2,
        "expected n_stages == 2 matching the system's study stages"
    );
    assert_eq!(lib.n_hydros(), 1, "expected n_hydros == 1");
}

#[test]
#[expect(
    clippy::cast_lossless,
    reason = "fixture values widen with as to match the literals beside them"
)]
fn external_inflow_library_built_when_scheme_is_external() {
    use novomodelo_core::scenario::ExternalScenarioRow;
    use novomodelo_core::scenario::InflowModel as CoreInflowModel;

    let hydro_id = EntityId(3);
    let mut external_rows: Vec<ExternalScenarioRow> = Vec::new();
    for stage_id in 0i32..2 {
        for scenario_id in 0i32..3 {
            external_rows.push(ExternalScenarioRow {
                stage_id,
                scenario_id,
                hydro_id,
                value_m3s: 80.0 + scenario_id as f64 * 5.0,
            });
        }
    }

    // minimal_system has no seam to inject external rows, so rebuild the system
    // directly to carry them.
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );
    let stages: Vec<Stage> = (0..2usize)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<CoreInflowModel> = (0..2usize)
        .map(|i| CoreInflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..2usize)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .external_scenarios(external_rows.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    );

    let config = minimal_config_with_schemes(1, 5, Some(RawSamplingScheme::External), None, None);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::External),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let lib = setup
        .inputs
        .scenario_libraries
        .training
        .external_inflow
        .as_ref()
        .expect("expected Some(ExternalScenarioLibrary) for External inflow scheme");
    assert!(
        lib.n_entities() > 0,
        "expected n_entities > 0 in external inflow library"
    );
    assert_eq!(lib.n_stages(), 2);
    assert_eq!(lib.n_scenarios(), 3);
    assert_eq!(lib.entity_class(), "inflow");
}

#[test]
#[expect(
    clippy::cast_lossless,
    reason = "fixture values widen with as to match the literals beside them"
)]
fn external_load_library_built_when_scheme_is_external() {
    use novomodelo_core::scenario::ExternalLoadRow;
    use novomodelo_core::scenario::InflowModel as CoreInflowModel;

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..2usize)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<CoreInflowModel> = (0..2usize)
        .map(|i| CoreInflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..2usize)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 10.0,
        })
        .collect();

    let mut external_load_rows: Vec<ExternalLoadRow> = Vec::new();
    for stage_id in 0i32..2 {
        for scenario_id in 0i32..3 {
            external_load_rows.push(ExternalLoadRow {
                stage_id,
                scenario_id,
                load_id: EntityId(1),
                value_mw: 90.0 + scenario_id as f64 * 10.0,
            });
        }
    }

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .external_load_scenarios(external_load_rows.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    );

    let config = minimal_config_with_schemes(1, 5, None, Some(RawSamplingScheme::External), None);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::External),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let lib = setup
        .inputs
        .scenario_libraries
        .training
        .external_load
        .as_ref()
        .expect("expected Some(ExternalScenarioLibrary) for External load scheme");
    assert!(
        lib.n_entities() > 0,
        "expected n_entities > 0 in external load library"
    );
    assert_eq!(lib.n_stages(), 2);
    assert_eq!(lib.n_scenarios(), 3);
    assert_eq!(lib.entity_class(), "load");
}

/// A two-stage, one-hydro/one-thermal system with two load buses — `B1`
/// (`std_mw = 10.0`) and `B2` (`std_mw = 0.0`, deterministic) — and
/// three-scenario external load rows for both, shared by
/// [`external_load_library_includes_zero_sigma_bus_when_scheme_is_external`]
/// and [`sim_external_load_with_sigma_zero_bus_rejects_width_mismatch`].
#[expect(
    clippy::cast_lossless,
    reason = "fixture values widen with as to match the literals beside them"
)]
fn zero_sigma_external_load_system() -> System {
    use novomodelo_core::scenario::ExternalLoadRow;
    use novomodelo_core::scenario::InflowModel as CoreInflowModel;

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let deterministic_bus = builders::make_bus(
        EntityId(4),
        BusSpec {
            name: "B2".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..2usize)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<CoreInflowModel> = (0..2usize)
        .map(|i| CoreInflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let mut load_models: Vec<LoadModel> = Vec::new();
    for i in 0i32..2 {
        load_models.push(LoadModel {
            load_id: EntityId(1),
            stage_id: i,
            mean_mw: 100.0,
            std_mw: 10.0,
        });
    }
    for i in 0i32..2 {
        load_models.push(LoadModel {
            load_id: EntityId(4),
            stage_id: i,
            mean_mw: 50.0,
            std_mw: 0.0,
        });
    }

    let mut external_load_rows: Vec<ExternalLoadRow> = Vec::new();
    for stage_id in 0i32..2 {
        for scenario_id in 0i32..3 {
            external_load_rows.push(ExternalLoadRow {
                stage_id,
                scenario_id,
                load_id: EntityId(1),
                value_mw: 90.0 + scenario_id as f64 * 10.0,
            });
            external_load_rows.push(ExternalLoadRow {
                stage_id,
                scenario_id,
                load_id: EntityId(4),
                value_mw: 50.0,
            });
        }
    }

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone(), deterministic_bus.clone()])
                .loads(vec![
                    make_load(LoadSpec {
                        id: 1,
                        name: "B1".to_string(),
                        bus_id: 1,
                    }),
                    make_load(LoadSpec {
                        id: 4,
                        name: "B2".to_string(),
                        bus_id: 4,
                    }),
                ])
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .external_load_scenarios(external_load_rows.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

/// A `std_mw = 0.0` (deterministic) load bus under the `External` scheme keeps
/// a noise-vector slot (`noise_entity_order`'s `std_mw > 0.0 || scheme ==
/// External` membership rule) — `build_external_load_library` must include it
/// too, or setup rejects the study (`V3.5`/width mismatch) the moment its
/// external file carries a row for that bus. End-to-end proof: two buses, one
/// with `std_mw > 0.0` and one with `std_mw == 0.0`, both present in the
/// external load rows; setup must succeed and the library must carry both.
#[test]
fn external_load_library_includes_zero_sigma_bus_when_scheme_is_external() {
    use novomodelo_comm::LocalBackend;
    use novomodelo_solver::ActiveSolver;

    let system = zero_sigma_external_load_system();
    let config = minimal_config_with_schemes(1, 5, None, Some(RawSamplingScheme::External), None);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::External),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let mut setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup must accept a sigma=0 External-scheme load bus");

    let lib = setup
        .inputs
        .scenario_libraries
        .training
        .external_load
        .as_ref()
        .expect("expected Some(ExternalScenarioLibrary) for External load scheme");
    assert_eq!(
        lib.n_entities(),
        2,
        "the zero-sigma bus must occupy a noise-vector slot alongside the nonzero-sigma bus"
    );
    assert_eq!(lib.n_stages(), 2);
    assert_eq!(lib.n_scenarios(), 3);
    assert_eq!(lib.entity_class(), "load");

    // Train-through smoke: the same setup, bounded by minimal_config_with_schemes's
    // 5-iteration limit. The thermal (100 MW @ 50/MWh) and deficit segment
    // (500/MWh) keep every stage trivially feasible.
    let comm = LocalBackend;
    let mut solver = ActiveSolver::new().expect("solver");
    setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("train: a sigma=0 External-scheme load bus must not block training");
}

/// A σ=0 load bus is a training-scheme noise member only under `External`
/// (`LoadModel::is_noise_member`): training here stays `InSample`, so its
/// `normal_load_ids` excludes the σ=0 bus while a divergent simulation
/// `External` scheme includes it via `external_load_scenarios`.
/// `assert_external_library_widths` checks the SIMULATION library's width
/// against the TRAINING-scheme-gated block, so the resulting narrower-vs-wider
/// mismatch must reject setup rather than pass silently.
#[test]
fn sim_external_load_with_sigma_zero_bus_rejects_width_mismatch() {
    let system = zero_sigma_external_load_system();
    let mut config = minimal_config_with_schemes(1, 5, None, None, None);
    config.simulation.scenario_source = Some(RawScenarioSourceConfig {
        seed: Some(42),
        historical_years: None,
        inflow: None,
        load: Some(RawClassConfigEntry {
            scheme: RawSamplingScheme::External,
        }),
        ncs: None,
        openings: None,
    });

    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );

    match result {
        Err(SddpError::Validation(msg)) => {
            assert!(
                msg.contains("load") && msg.contains("width mismatch"),
                "expected a load width-mismatch Validation error, got: {msg}"
            );
        }
        other => panic!("expected a load width-mismatch Validation error, got {other:?}"),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_lossless,
    reason = "the fixture spells out one complete study inline so each assertion traces to a literal, and fixture values widen with as to match the literals beside them"
)]
fn external_ncs_library_built_when_scheme_is_external() {
    use novomodelo_core::scenario::InflowModel as CoreInflowModel;
    use novomodelo_core::scenario::{ExternalNcsRow, NcsModel};

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let ncs_id = EntityId(4);
    let ncs_source = builders::make_ncs(
        ncs_id,
        NcsSpec {
            name: "Wind1".to_string(),
            bus_id: EntityId(1),
            curtailment_cost: 0.01,
            ..NcsSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..2usize)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<CoreInflowModel> = (0..2usize)
        .map(|i| CoreInflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..2usize)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let ncs_models: Vec<NcsModel> = (0..2usize)
        .map(|i| NcsModel {
            ncs_id,
            stage_id: i as i32,
            mean: 0.8,
            std: 0.1,
        })
        .collect();

    let mut external_ncs_rows: Vec<ExternalNcsRow> = Vec::new();
    for stage_id in 0i32..2 {
        for scenario_id in 0i32..3 {
            external_ncs_rows.push(ExternalNcsRow {
                stage_id,
                scenario_id,
                ncs_id,
                value: 0.7 + scenario_id as f64 * 0.1,
            });
        }
    }

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .non_controllable_sources(vec![ncs_source.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .ncs_models(ncs_models.clone())
                .external_ncs_scenarios(external_ncs_rows.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
                penalties.ncs_penalties_mut(0, stage).curtailment_cost = 0.0;
            }
        },
    );

    let config = minimal_config_with_schemes(1, 5, None, None, Some(RawSamplingScheme::External));
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::External),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup");

    let lib = setup
        .inputs
        .scenario_libraries
        .training
        .external_ncs
        .as_ref()
        .expect("expected Some(ExternalScenarioLibrary) for External NCS scheme");
    assert!(
        lib.n_entities() > 0,
        "expected n_entities > 0 in external NCS library"
    );
    assert_eq!(lib.n_stages(), 2);
    assert_eq!(lib.n_scenarios(), 3);
    assert_eq!(lib.entity_class(), "ncs");
}

#[test]
fn historical_library_fails_when_no_valid_windows() {
    // Historical scheme with empty inflow_history guarantees zero candidate
    // years in discovery.
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let stages: Vec<Stage> = (0..2usize)
        .map(|i| {
            builders::make_stage(
                i,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, (i as u32 % 12) + 1, 28).unwrap(),
                    season_id: Some(i % 12),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 720.0,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..2usize)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..2usize)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let system = test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    );

    let config = minimal_config_with_schemes(1, 5, Some(RawSamplingScheme::Historical), None, None);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::Historical),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );

    assert!(result.is_err(), "expected Err when no historical data");
    let err_msg = result.unwrap_err().to_string();
    assert!(
        err_msg.contains("window") || err_msg.contains("historical"),
        "error should mention windows or historical, got: {err_msg}"
    );
}

#[test]
fn test_simulate_uses_simulation_scheme() {
    let system = minimal_system(2);

    let mut config = minimal_config(1, 5);
    config.simulation.scenario_source = Some(RawScenarioSourceConfig {
        seed: Some(99),
        historical_years: None,
        inflow: Some(RawClassConfigEntry {
            scheme: RawSamplingScheme::OutOfSample,
        }),
        load: None,
        ncs: None,
        openings: None,
    });

    let setup = setup_with_config(&system, &config);

    let train_ctx = setup.training_ctx();
    assert_eq!(
        train_ctx.inflow_scheme,
        SamplingScheme::InSample,
        "training context must use InSample inflow scheme"
    );

    let sim_ctx = setup.simulation_ctx();
    assert_eq!(
        sim_ctx.inflow_scheme,
        SamplingScheme::OutOfSample,
        "simulation context must use OutOfSample inflow scheme"
    );
}

#[test]
fn simulation_config_carries_the_simulation_sources_forward_seed() {
    let system = minimal_system(2);
    let simulation_forward_seed = |simulation_seed: Option<i64>| {
        let mut config = minimal_config(1, 5);
        config.simulation.scenario_source = simulation_seed.map(|seed| RawScenarioSourceConfig {
            seed: Some(seed),
            inflow: Some(RawClassConfigEntry {
                scheme: RawSamplingScheme::OutOfSample,
            }),
            ..Default::default()
        });
        let stochastic = build_stochastic_context(
            &system,
            42,
            None,
            &[],
            &[],
            OpeningTreeInputs::default(),
            ClassSchemes {
                inflow: Some(SamplingScheme::InSample),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
        )
        .expect("stochastic context");
        StudySetup::new(
            &system,
            &config,
            stochastic,
            PrepareHydroModelsResult::default_from_system(&system),
            Vec::new(),
            ScenarioLayer::default(),
        )
        .expect("setup")
        .simulation_config()
        .forward_seed
    };

    assert_eq!(simulation_forward_seed(Some(99)), Some(99));
    assert_eq!(simulation_forward_seed(Some(-99)), Some(99));
    assert_eq!(simulation_forward_seed(None), None);
}

#[test]
fn test_sim_historical_library_built_when_sim_scheme_is_historical() {
    let system = system_with_historical_inflow(2);

    let mut config = minimal_config(1, 5);
    config.simulation.scenario_source = Some(RawScenarioSourceConfig {
        seed: Some(42),
        historical_years: None,
        inflow: Some(RawClassConfigEntry {
            scheme: RawSamplingScheme::Historical,
        }),
        load: None,
        ncs: None,
        openings: None,
    });

    // The stochastic context is built for the training scheme (InSample).
    let setup = setup_with_config(&system, &config);

    assert!(
        setup.training_ctx().historical_library.is_none(),
        "training context must NOT have a historical library when scheme is InSample"
    );
    assert!(
        setup.simulation_ctx().historical_library.is_some(),
        "simulation context must have a historical library when sim scheme is Historical"
    );
}

fn study_with_historical_training(simulation_inflow: Option<RawSamplingScheme>) -> StudySetup {
    let system = system_with_historical_inflow(2);
    let mut config =
        minimal_config_with_schemes(1, 5, Some(RawSamplingScheme::Historical), None, None);
    config.simulation.scenario_source = simulation_inflow.map(|scheme| RawScenarioSourceConfig {
        inflow: Some(RawClassConfigEntry { scheme }),
        ..Default::default()
    });
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::Historical),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");
    StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup")
}

#[test]
fn simulation_view_reads_the_training_library_when_the_schemes_match() {
    let setup = study_with_historical_training(None);
    let libraries = &setup.inputs.scenario_libraries;
    let training = libraries
        .training
        .historical
        .as_ref()
        .expect("training historical library");

    assert!(libraries.simulation.historical.is_none());
    assert!(std::ptr::eq(
        libraries
            .simulation_view()
            .historical
            .expect("viewed historical library"),
        training
    ));
    assert!(std::ptr::eq(
        setup
            .simulation_ctx()
            .historical_library
            .expect("simulation historical library"),
        training
    ));
}

#[test]
fn simulation_view_holds_no_library_for_a_class_the_simulation_samples_in_sample() {
    let setup = study_with_historical_training(Some(RawSamplingScheme::InSample));
    let libraries = &setup.inputs.scenario_libraries;

    assert!(libraries.training.historical.is_some());
    assert!(libraries.simulation_view().historical.is_none());
    assert!(setup.simulation_ctx().historical_library.is_none());
}

fn replay_count(
    historical_windows: Option<usize>,
    external_load_members: Option<usize>,
) -> Result<u32, SddpError> {
    let historical = historical_windows
        .map(|windows| HistoricalScenarioLibrary::new(windows, 2, 1, 0, vec![1990; windows]));
    let external_load = external_load_members
        .map(|members| ExternalScenarioLibrary::new(2, members, 1, "load", vec![members; 2]));
    super::resolve_replay_simulation_count(PhaseLibraryRefs {
        historical: historical.as_ref(),
        external_inflow: None,
        external_load: external_load.as_ref(),
        external_ncs: None,
    })
}

fn historical_simulation_setup(
    inflow_residual: InflowResidualDistribution,
    edit_params: impl FnOnce(&mut StudyParams),
) -> Result<StudySetup, SddpError> {
    let system = system_with_historical_inflow(2);
    let mut config = minimal_config(1, 5);
    config.simulation = IoSimulationConfig {
        enabled: true,
        selection: Some(SimulationSelection::Sampled { num_scenarios: 5 }),
        scenario_source: Some(RawScenarioSourceConfig {
            seed: Some(42),
            inflow: Some(RawClassConfigEntry {
                scheme: RawSamplingScheme::Historical,
            }),
            ..Default::default()
        }),
        ..IoSimulationConfig::default()
    };
    config.modeling.inflow_residual.distribution = inflow_residual;
    let mut params = StudyParams::from_config(&config, Vec::new(), ScenarioLayer::default())?;
    edit_params(&mut params);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");
    StudySetup::new_from_params(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        BoundaryStateRequirements::none(),
        params,
    )
}

#[test]
fn replay_count_is_the_size_of_the_shared_library() {
    assert_eq!(
        replay_count(Some(4), Some(4)).expect("libraries of one size"),
        4
    );
}

#[test]
fn replay_count_refuses_a_study_with_no_library() {
    match replay_count(None, None) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("simulation.selection"), "names the key: {msg}");
            assert!(msg.contains("replay"), "names the method: {msg}");
            assert!(
                msg.contains("historical") && msg.contains("external"),
                "names the admitting schemes: {msg}"
            );
        }
        other => panic!("expected a Validation error, got {other:?}"),
    }
}

#[test]
fn replay_count_refuses_libraries_of_different_sizes_naming_each_class() {
    match replay_count(Some(4), Some(3)) {
        Err(SddpError::Validation(msg)) => {
            assert!(
                msg.contains("inflow historical = 4"),
                "names a class: {msg}"
            );
            assert!(msg.contains("load external = 3"), "names a class: {msg}");
        }
        other => panic!("expected a Validation error, got {other:?}"),
    }
}

#[test]
fn replay_request_sets_the_simulation_count_to_the_window_count() {
    let replay = historical_simulation_setup(InflowResidualDistribution::Normal, |params| {
        params.simulation_count = SimulationCountRequest::Replay;
    })
    .expect("replay setup");
    let windows = replay
        .inputs
        .scenario_libraries
        .simulation_view()
        .historical
        .expect("simulation historical library")
        .n_windows();
    assert_eq!(windows, 2, "the history covers the two stages in two years");
    assert_eq!(replay.simulation_config().n_scenarios, 2);

    let sampled = historical_simulation_setup(InflowResidualDistribution::Normal, |_| {})
        .expect("sampled setup");
    assert_eq!(sampled.simulation_config().n_scenarios, 5);
}

#[test]
fn replay_under_lognormal_3p_refuses_the_historical_simulation_scheme() {
    let replay_without_count = |params: &mut StudyParams| {
        params.n_scenarios = 0;
        params.simulation_count = SimulationCountRequest::Replay;
    };
    historical_simulation_setup(InflowResidualDistribution::Normal, replay_without_count)
        .expect("the same study under normal");

    match historical_simulation_setup(
        InflowResidualDistribution::Lognormal3p,
        replay_without_count,
    ) {
        Err(SddpError::Validation(msg)) => assert!(
            msg.contains("simulation.scenario_source.inflow.scheme = \"historical\""),
            "names the simulation scheme: {msg}"
        ),
        Ok(_) => panic!("expected the lognormal_3p refusal, got a setup"),
        Err(other) => panic!("expected a Validation error, got {other:?}"),
    }
}

/// [`minimal_system_with_anticipated_and_commitments`] with no
/// `past_anticipated_commitments` — the thermal-only system every caller but
/// the seed-walk fixtures wants.
fn minimal_system_with_anticipated(
    stage_hours: &[f64],
    anticipated_config: AnticipatedConfig,
    post_study_stages: Option<PostStudyStages>,
) -> novomodelo_core::System {
    minimal_system_with_anticipated_and_commitments(
        stage_hours,
        anticipated_config,
        post_study_stages,
        Vec::new(),
    )
}

/// Like [`minimal_system`] but the thermal carries `anticipated_config` and each
/// stage's block runs for the matching `stage_hours` entry.
/// `post_study_stages` threads straight onto the built system for post-horizon
/// commitment-window fixtures. `past_commits` seeds
/// `initial_conditions.past_anticipated_commitments` directly.
#[expect(
    clippy::needless_pass_by_value,
    reason = "build_with_resolved_tables runs its make closure twice, so the by-value arguments are cloned into each build"
)]
fn minimal_system_with_anticipated_and_commitments(
    stage_hours: &[f64],
    anticipated_config: AnticipatedConfig,
    post_study_stages: Option<PostStudyStages>,
    past_commits: Vec<novomodelo_core::AnticipatedCommitmentHistory>,
) -> novomodelo_core::System {
    let n_stages = stage_hours.len();

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 500.0,
            cost_per_mwh: 50.0,
            anticipated_config: Some(anticipated_config),
            ..ThermalSpec::default()
        },
    );

    let hydro = builders::make_hydro(
        EntityId(3),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 200.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 250.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    // Each stage's real calendar span (whole days, `stage_hours[i] / 24`) must
    // match its own declared `duration_hours` for `StageCalendar::coverage` to
    // resolve a whole-stage window at fraction 1.0 — a fixed date range shared
    // by every stage (the pre-StageCalendar fixture) leaves the calendar
    // overlapping and violates `StageCalendar::new`'s ordering precondition.
    let mut stage_cursor = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
    let stages: Vec<Stage> = (0..n_stages)
        .map(|i| {
            let width_days = (stage_hours[i] / 24.0).round() as i64;
            let start_date = stage_cursor;
            let end_date = start_date + chrono::TimeDelta::days(width_days);
            stage_cursor = end_date;
            builders::make_stage(
                i,
                StageSpec {
                    start_date,
                    end_date,
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: stage_hours[i],
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(3),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 20.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(InitialConditions {
                    past_anticipated_commitments: past_commits.clone(),
                    ..InitialConditions::default()
                })
                .post_study_stages(post_study_stages.clone())
        },
        |system, bounds, penalties| {
            for thermal in 0..system.thermals().len() {
                for stage in 0..bounds.n_stages() {
                    bounds.thermal_block_base_mut(thermal, stage).cost_per_mwh = 0.0;
                }
            }
            for stage in 0..penalties.n_stages() {
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

fn minimal_system_with_anticipated_lead_stages(
    n_stages: usize,
    lead_stages: u32,
) -> novomodelo_core::System {
    minimal_system_with_anticipated(
        &vec![744.0; n_stages],
        AnticipatedConfig::LeadStages(lead_stages),
        None,
    )
}

#[test]
fn setup_wires_anticipated_metadata_into_indexer() {
    let system = minimal_system_with_anticipated_lead_stages(2, 2);
    let setup = setup_from_system(&system);

    assert_eq!(
        setup.inputs.stage_data.state.n_anticipated, 1,
        "expected n_anticipated == 1"
    );
    assert_eq!(
        setup.inputs.stage_data.state.k_max, 2,
        "expected k_max == 2"
    );
    assert_eq!(
        setup.inputs.stage_data.state.anticipated_lead_stages,
        vec![2],
        "expected anticipated_lead_stages == [2]"
    );
}

/// A `LeadStages(2)` plant on a 5-stage uniform study resolves to per-plant
/// depth max 2 with singleton decision sets `{t+2}`; `k_max == 2` and
/// `n_state == 3` (the delivery-anchored values).
#[test]
fn setup_leadstages_resolution_preserves_k_max_and_state_dimension() {
    let system = minimal_system_with_anticipated_lead_stages(5, 2);
    let (resolution, lead_stages) = super::resolve_anticipated_commitments(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(lead_stages, vec![2], "LeadStages keeps the constant ℓ == 2");
    let point = &resolution.per_plant[0];
    assert_eq!(
        point.depth.iter().copied().max(),
        Some(2),
        "per-plant depth max == ℓ == 2"
    );
    assert_eq!(point.decision_sets[0], vec![2], "C(0) == {{2}}");
    assert_eq!(point.decision_sets[1], vec![3], "C(1) == {{3}}");
    assert_eq!(point.decision_sets[2], vec![4], "C(2) == {{4}}");
    assert_eq!(
        resolution.anchored_depth(),
        2,
        "delivery-anchored ring depth == 2"
    );

    let setup = setup_from_system(&system);

    assert_eq!(setup.inputs.stage_data.state.k_max, 2, "k_max unchanged");
    // n_state = N*(1+L) + A*k_max = 1*(1+0) + 1*2 = 3 (no PAR lags, one hydro).
    assert_eq!(
        setup.inputs.stage_data.state.n_state, 3,
        "state_dimension unchanged"
    );
    assert_eq!(
        setup
            .inputs
            .stage_data
            .state
            .anticipated_resolution
            .per_plant
            .len(),
        1,
        "resolution threaded onto StageData.state"
    );
}

/// Hand-derived: a `LeadTime(720.0)` plant on the weekly-then-monthly PMO
/// calendar `[168,168,168,168,720,720]` resolves (end-anchored `resolve_point`)
/// to `decider == [None,None,None,None,Some(3),Some(4)]`, `C(3) == {4}`,
/// `C(4) == {5}`, `depth == [0,0,0,1,1,0]`, `occupancy == [3,2,1,1,1,0]`. Its
/// leading None-run (4) exceeds both its max depth (1) and its max occupancy
/// (3, which subtracts the seed maturing at stage 0), so `ring_depth` sizes the
/// ring at 4 to hold every simultaneous pre-study seed.
#[test]
fn test_anticipated_resolve_point_pmo_calendar() {
    let system = minimal_system_with_anticipated(
        &[168.0, 168.0, 168.0, 168.0, 720.0, 720.0],
        AnticipatedConfig::LeadTime(720.0),
        None,
    );
    let (resolution, _) = super::resolve_anticipated_commitments(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );
    let point = &resolution.per_plant[0];

    assert_eq!(
        point.decider,
        vec![None, None, None, None, Some(3), Some(4)]
    );
    assert_eq!(point.decision_sets[3], vec![4]);
    assert_eq!(point.decision_sets[4], vec![5]);
    assert_eq!(point.depth, vec![0, 0, 0, 1, 1, 0]);
    assert_eq!(point.occupancy, vec![3, 2, 1, 1, 1, 0]);
    assert_eq!(resolution.anchored_depth(), 4);
}

/// Anchor: a `LeadTime(350.0)` plant on the uniform `[100.0; 4]` calendar
/// resolves cumulative boundaries `[0, 100, 200, 300, 400]`; the per-delivery
/// targets `end_m - 350` are `-250, -150, -50, +50`, so only delivery 3 has a
/// non-negative target and decides at stage 0 — `decider == [None, None,
/// None, Some(0)]`.
#[test]
fn lead_time_three_stage_lead_resolves_a_pre_study_prefix() {
    let system =
        minimal_system_with_anticipated(&[100.0; 4], AnticipatedConfig::LeadTime(350.0), None);
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );
    let point = &resolution.per_plant[0];

    assert_eq!(point.decider, vec![None, None, None, Some(0)]);
}

/// Ring-undersizing reproduction: the same four-stage `LeadTime` shape's true
/// stage-0 in-flight set is `{1, 2, 3}` (delivery 1 and 2 are pre-study,
/// `None`-decided; delivery 3 is decided at stage 0) — three items, so the
/// ring must be at least `k_max == 3` deep to hold them. `AnticipatedResolution::anchored_depth`
/// derives from `PointResolution::depth`, which structurally excludes
/// pre-study (`None`-decider) occupancy from its running count, so it
/// resolves a ring too narrow to hold the true in-flight set.
#[test]
fn ring_depth_counts_pre_study_occupancy() {
    let system =
        minimal_system_with_anticipated(&[100.0; 4], AnticipatedConfig::LeadTime(350.0), None);
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(resolution.anchored_depth(), 3);
}

/// `LeadStages` at `ℓ == n_stages` with no post-study calendar: every delivery
/// is pre-study, so the leading None-run (`n_stages`) exceeds the occupancy max
/// (`n_stages − 1`, which subtracts the seed maturing at stage 0). `ring_depth`
/// sizes `k_max` at `ℓ` directly, and the per-plant lead stays `ℓ`, so the two
/// agree without leaning on `resolve_state_layout`'s
/// `.max(anticipated_lead_stages)` clamp.
#[test]
fn leadstages_ring_depth_covers_full_lead_when_lead_equals_horizon() {
    let n_stages = 4;
    let system =
        minimal_system_with_anticipated_lead_stages(n_stages, u32::try_from(n_stages).unwrap());
    let (resolution, lead_stages) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(resolution.anchored_depth(), n_stages);
    assert_eq!(lead_stages, vec![n_stages]);
}

/// Hand-derived: a `LeadTime(720.0)` plant on the monthly-then-weekly fan-out
/// calendar `[720,168,168,168,168,168]` resolves to coarse decider 0 committing
/// four fine delivery stages — `C(0) == {1,2,3,4}` — `depth == [4,4,3,2,1,0]`,
/// ring depth 4.
#[test]
fn test_anticipated_resolve_point_fanout_calendar() {
    let system = minimal_system_with_anticipated(
        &[720.0, 168.0, 168.0, 168.0, 168.0, 168.0],
        AnticipatedConfig::LeadTime(720.0),
        None,
    );
    let (resolution, _) = super::resolve_anticipated_commitments(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );
    let point = &resolution.per_plant[0];

    assert_eq!(point.decision_sets[0], vec![1, 2, 3, 4]);
    assert_eq!(point.decision_sets[0].len(), 4);
    assert_eq!(point.depth, vec![4, 4, 3, 2, 1, 0]);
    assert_eq!(resolution.anchored_depth(), 4);
}

/// A `System` with a `LeadTime(1160)` thermal whose lead resolves all four study
/// deliveries pre-study, plus one post-study month.
/// `resolve_anticipated_commitments_core` widens the per-plant lead to the ring
/// depth `4` — every simultaneous pre-study seed — matching
/// `resolution.anchored_depth()`, not the occupancy max `3`.
#[test]
fn resolve_anticipated_commitments_widens_lead_time_plant_lead_to_the_ring_depth() {
    let post_study = PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: NaiveDate::from_ymd_opt(2024, 2, 18).unwrap(),
            duration_hours: 648.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    let system = minimal_system_with_anticipated(
        &[168.0, 168.0, 168.0, 648.0],
        AnticipatedConfig::LeadTime(1160.0),
        Some(post_study),
    );
    let (resolution, lead_stages) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(
        resolution.per_plant[0].occupancy.iter().copied().max(),
        Some(3),
        "occupancy max stays 3; ring_depth restores the fourth simultaneous seed"
    );
    assert_eq!(resolution.anchored_depth(), 4);
    assert_eq!(
        lead_stages,
        vec![4],
        "per-plant lead widened to ring_depth == k_max"
    );
}

/// Assert `state` is finalized and byte-for-byte reproduces a fresh
/// `StateSpace::new` over the same `(N, L, A, k_max, leads)` — the single-owner
/// property `resolve_state_layout` guarantees. Role-(b) equipment geometry lives
/// on `StageGeometry`, so there is no state half to compare here.
fn assert_state_layout_finalized(state: &StateSpace) {
    assert_eq!(
        state.state_to_lp_column_map.len(),
        state.n_state,
        "state_to_lp_column_map must be finalized to n_state length"
    );
    let reference = StateSpace::new(
        state.hydro_count,
        state.max_par_order,
        state.transit_bucket_column_order.clone(),
        state.anticipated_lead_stages.clone(),
        state.anticipated_resolution.clone(),
        &vec![state.max_par_order; state.hydro_count],
    );
    assert_eq!(
        state.state_to_lp_column_map, reference.state_to_lp_column_map,
        "state_to_lp_column_map must match a fresh StateSpace::new"
    );
    assert_eq!(state.n_state, reference.n_state, "n_state must match");
    assert_eq!(state.theta, reference.theta, "theta column must match");
    assert_eq!(state.storage, reference.storage, "storage range must match");
    assert_eq!(
        state.state_dim_lag_range(),
        reference.state_dim_lag_range(),
        "lag range must match"
    );
    assert_eq!(
        state.transit_buckets_out, reference.transit_buckets_out,
        "transit_buckets_out range must match"
    );
    assert_eq!(
        state.commit_in, reference.commit_in,
        "commit_in range must match"
    );
    assert_eq!(
        state.commit_out, reference.commit_out,
        "commit_out range must match"
    );
    assert_eq!(
        state.storage_in, reference.storage_in,
        "storage_in range must match"
    );
    assert_eq!(
        state.transit_buckets_in, reference.transit_buckets_in,
        "transit_buckets_in range must match"
    );
}

/// `StateSpace::build`, resolved from a system's hydros/topology, must be
/// byte-for-byte identical to a fresh `StateSpace::new` fed the same six
/// values — the parity the constructor split (owner + loose) must preserve.
/// The fixture declares a real travel-time arc (`B > 0`) and a real
/// anticipated thermal, whose count sizes the independently-built leads
/// (`A > 0`), at a non-zero lag depth (`L > 0`).
#[test]
fn state_space_build_matches_the_loose_constructor() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream = bucket_seed_hydro(2, Some(1), Some(24.0));
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    let thermal = builders::make_thermal(
        EntityId(3),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            anticipated_config: Some(AnticipatedConfig::LeadStages(2)),
            ..ThermalSpec::default()
        },
    );
    let system = SystemBuilder::new()
        .buses(vec![bus])
        .thermals(vec![thermal])
        .hydros(vec![downstream, upstream])
        .stages(bucket_seed_study_stages(4, 24.0))
        .build()
        .expect("valid system");

    let basis = WaterDeliveryBasis::of(&system);
    let calendar = DeliveryCalendar::water(&system, basis);
    let topology =
        crate::bucket_topology::build_transit_bucket_topology(&system, &calendar, basis, false);
    let anticipated_plants = AnticipatedPlants::build(system.thermals());
    let leads = vec![2; anticipated_plants.len()];
    let n_stages = leads.iter().copied().max().unwrap_or(0) + 2;
    let resolution = test_support::constant_lead_resolution(&leads, n_stages);
    let max_par_order = 1;
    let effective_lag_counts = vec![max_par_order; system.hydros().len()];

    assert!(topology.n_buckets() > 0, "fixture sanity: B > 0");
    assert!(!leads.is_empty(), "fixture sanity: A > 0");
    assert!(max_par_order > 0, "fixture sanity: L > 0");

    let built = StateSpace::build(
        system.hydros(),
        max_par_order,
        &effective_lag_counts,
        &topology,
        leads.clone(),
        resolution.clone(),
    );
    let loose = StateSpace::new(
        system.hydros().len(),
        max_par_order,
        topology.column_order.clone(),
        leads,
        resolution,
        &effective_lag_counts,
    );

    assert_eq!(format!("{built:?}"), format!("{loose:?}"));
}

#[test]
fn stage_data_state_matches_indexer_role_a_uniform() {
    let system = minimal_system(3);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);

    assert_state_layout_finalized(&setup.inputs.stage_data.state);
}

/// Given a boundary-inferred depth (24) greater than the fitted AR order
/// (2, from `minimal_system_2_hydros_with_history`'s `ar_coefficients: vec![0.5,
/// 0.3]`), `resolve_state_layout` must widen BOTH the dense stride
/// (`max_par_order`) AND the per-hydro activeness mask in lockstep: the
/// `StateRegion::Lag` mask must contain `24 * hydro_count` active entries, not
/// `2 * hydro_count` — a regression that fails if the mask is left un-widened
/// while the dense stride grows (the exact wrong-but-compiling outcome this
/// lockstep widening exists to prevent).
#[test]
fn resolve_state_layout_widens_dense_stride_and_mask_to_declared_depth() {
    let system = minimal_system_2_hydros_with_history(3, None, vec![]);
    let config = minimal_config(1, 5);

    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new_with_boundary_requirements(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        BoundaryStateRequirements::present(24),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup with a boundary depth exceeding the AR order");

    let state = &setup.inputs.stage_data.state;
    assert_eq!(
        state.max_par_order, 24,
        "dense stride must widen to the boundary-inferred depth (AR order is 2)"
    );

    let lag_active_count = state
        .nonzero_state_indices
        .iter()
        .filter(|d| state.state_dim_lag_range().contains(&d.get()))
        .count();
    assert_eq!(
        lag_active_count,
        24 * system.hydros().len(),
        "lag mask must mark all 24 declared slots active per hydro, not just the AR order"
    );
}

/// Given a boundary-inferred depth (1) LESS than the fitted AR order (2),
/// `resolve_state_layout` must never shrink below the AR order: `max(AR order,
/// declared depth)` floors at AR order, both for the dense stride and for every
/// hydro's activeness-mask entry.
#[test]
fn resolve_state_layout_floors_declared_depth_at_ar_order() {
    let system = minimal_system_2_hydros_with_history(3, None, vec![]);
    let config = minimal_config(1, 5);

    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let setup = StudySetup::new_with_boundary_requirements(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        BoundaryStateRequirements::present(1),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup with a boundary depth below the AR order");

    let state = &setup.inputs.stage_data.state;
    assert_eq!(
        state.max_par_order, 2,
        "a boundary depth below the AR order must not shrink the dense stride"
    );

    let lag_active_count = state
        .nonzero_state_indices
        .iter()
        .filter(|d| state.state_dim_lag_range().contains(&d.get()))
        .count();
    assert_eq!(
        lag_active_count,
        2 * system.hydros().len(),
        "a boundary depth below the AR order must leave the mask at the unwidened AR order"
    );
}

/// Cross-crate coherence: the validation's seed lag depth
/// (`novomodelo_stochastic::par::lag_state_depth`, which `max_seed_lag_depth` calls)
/// and `resolve_state_layout`'s dense stride (`state.max_par_order`) agree without a
/// loaded boundary. A loaded boundary may widen the runtime deeper (its own lags are
/// supplied by the boundary cuts, not seeded), so this coherence is the no-boundary
/// case. The fixture's fitted AR order is 2 with no annual component.
#[test]
fn lag_state_depth_matches_resolve_state_layout_depth() {
    const FIXTURE_AR_ORDER: usize = 2;

    let system = minimal_system_2_hydros_with_history(3, None, vec![]);
    let config = minimal_config(1, 5);

    let setup = setup_with_config(&system, &config);

    let seed_depth = novomodelo_stochastic::par::lag_state_depth(FIXTURE_AR_ORDER, false);
    assert_eq!(
        setup.inputs.stage_data.state.max_par_order, seed_depth,
        "the validation's seed lag depth and resolve_state_layout's dense stride must \
         agree without a loaded boundary"
    );
}

/// Cross-crate coherence: a `StageIdResolver` built (via the novomodelo-io
/// constructor) from a `System`'s study stages agrees, in both directions, with
/// the canonical `study_stage_ids` slice `StudySetup` carries. Fails if the
/// resolver's index semantics ever diverge from that slice.
#[test]
fn stage_id_resolver_agrees_with_study_stage_ids() {
    let system = minimal_system_2_hydros_with_history(3, None, vec![]);
    let config = minimal_config(1, 5);
    let setup = setup_with_config(&system, &config);

    // Resolver built independently from the System's study stages.
    let ids: Vec<i32> = system
        .stages()
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect();
    let resolver = novomodelo_io::StageIdResolver::from_study_stage_ids(&ids);

    assert_eq!(
        resolver.study_stage_ids(),
        setup.inputs.study_stage_ids.as_slice()
    );
    for (i, &id) in setup.inputs.study_stage_ids.iter().enumerate() {
        assert_eq!(resolver.resolve(id), Some(i));
        assert_eq!(resolver.id_at(i), Some(id));
    }
}

/// Geometry byte-identity (the role-(b) analogue of
/// `assert_state_layout_finalized`): the production stage-0 `StageGeometry` is
/// byte-identical to an independent `test_support::geometry` build; a divergence
/// means the per-stage geometry drifted from the fixture's column/row arithmetic.
#[test]
fn stage_data_geometry_role_b_matches_reference_build() {
    let system = minimal_system(3);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);

    let geometry = &setup.inputs.stage_data.stage_templates.geometry_per_stage[0];
    let study_dims = &setup.inputs.stage_data.study_dims;
    let dims = test_support::GeometryDims {
        hydro_count: geometry.water_balance.range().len(),
        max_par_order: 0, // role-(b) ranges do not depend on L
        n_thermals: system.thermals().len(),
        n_lines: system.lines().len(),
        n_buses: system.buses().len(),
        n_blks: geometry.n_blks,
        has_inflow_penalty: study_dims.inflow_method.has_slack_columns(),
        max_deficit_segments: study_dims.max_deficit_segments,
        n_anticipated: study_dims.anticipated_plants.len(),
        lead_stages: 0,
        anticipated_plants: study_dims.anticipated_plants.clone(),
    };
    let reference = test_support::geometry(
        &dims,
        geometry
            .fpha_hydro_indices
            .iter()
            .map(|h| h.get())
            .collect(),
        // minimal_system has no FPHA planes; mirror the built geometry's
        // FPHA-hydro count with a placeholder plane count per hydro.
        &vec![1usize; geometry.fpha_hydro_indices.len()],
        geometry
            .evap_hydro_indices
            .iter()
            .map(|h| h.get())
            .collect(),
    );

    assert_eq!(reference.turbine, geometry.turbine, "turbine range");
    assert_eq!(reference.spillage, geometry.spillage, "spillage range");
    assert_eq!(reference.diversion, geometry.diversion, "diversion range");
    assert_eq!(reference.thermal, geometry.thermal, "thermal range");
    assert_eq!(
        reference.anticipated_decision, geometry.anticipated_decision,
        "anticipated_decision range"
    );
    assert_eq!(reference.line_fwd, geometry.line_fwd, "line_fwd range");
    assert_eq!(reference.line_rev, geometry.line_rev, "line_rev range");
    assert_eq!(reference.deficit, geometry.deficit, "deficit range");
    assert_eq!(reference.excess, geometry.excess, "excess range");
    assert_eq!(
        reference.withdrawal_slack_neg, geometry.withdrawal_slack_neg,
        "withdrawal_slack_neg range"
    );
    assert_eq!(
        reference.withdrawal_slack_pos, geometry.withdrawal_slack_pos,
        "withdrawal_slack_pos range"
    );
    assert_eq!(
        reference.water_balance, geometry.water_balance,
        "water_balance"
    );
    assert_eq!(
        reference.load_balance, geometry.load_balance,
        "load_balance"
    );
    assert_eq!(reference.n_blks, geometry.n_blks, "n_blks");
}

/// `StageData.state` byte-identity with anticipated thermals present (`K_i = 2`),
/// exercising the `commit_out`/`commit_in` ranges.
#[test]
fn stage_data_state_matches_indexer_role_a_anticipated() {
    let system = minimal_system_with_anticipated_lead_stages(2, 2);
    let setup = setup_from_system(&system);

    assert_eq!(
        setup.inputs.stage_data.state.n_anticipated, 1,
        "fixture sanity"
    );
    assert_state_layout_finalized(&setup.inputs.stage_data.state);
}

/// Cut-row byte-identity: the production `build_cut_row_batch` reading role-(a)
/// from `StageData.state` matches an independent reference loop over the same
/// `StateSpace` (mask, `theta`, `lp_column_for_state`) — the substitutability
/// guarantee the cut-path repoint relies on (same LP columns, same
/// negated-scaled coefficients).
#[test]
fn cut_row_from_state_matches_reference_loop() {
    use crate::cut::FutureCostFunction;
    use crate::cut::row::build_cut_row_batch;

    let system = minimal_system(3);
    let config = minimal_config(2, 10);
    let setup = setup_with_config(&system, &config);

    let state = &setup.inputs.stage_data.state;
    let n_state = state.n_state;
    assert!(n_state > 0, "fixture must have a non-empty state vector");

    // `u32::try_from` + `f64::from` keeps the indices lossless without a
    // cast-precision lint relaxation.
    let mut fcf = FutureCostFunction::new(2, n_state, 1, 4, &[0; 2]);
    let coefficients: Vec<f64> = (0..n_state)
        .map(|j| 1.0 + f64::from(u32::try_from(j).expect("state index fits u32")))
        .collect();
    fcf.add_cut(NodeId(0), 0, 0, 0, 7.5, &coefficients);

    let from_production = build_cut_row_batch(
        &fcf,
        0,
        state,
        &test_support::cut_state_projection(state),
        &[],
    );

    // Mirror of `build_cut_row_batch_into`'s mask-driven body; a disagreement
    // means the cut-path repoint changed the emitted row.
    let mut from_state = novomodelo_solver::RowBatch {
        num_rows: 0,
        row_starts: Vec::new(),
        col_indices: Vec::new(),
        values: Vec::new(),
        row_lower: Vec::new(),
        row_upper: Vec::new(),
    };
    let theta_col = state.theta;
    let mask = &state.nonzero_state_indices;
    for (_slot, intercept, coeffs) in fcf.active_cuts(0) {
        from_state.row_starts.push(0);
        for &j in mask {
            let lp_col = state.lp_column_for_state(j).get();
            from_state
                .col_indices
                .push(i32::try_from(lp_col).expect("col fits i32"));
            from_state.values.push(-coeffs[j.get()]);
        }
        from_state
            .col_indices
            .push(i32::try_from(theta_col).expect("theta fits i32"));
        from_state.values.push(1.0);
        from_state.row_lower.push(intercept);
        from_state.row_upper.push(f64::INFINITY);
    }
    from_state
        .row_starts
        .push(i32::try_from(mask.len() + 1).expect("nnz fits i32"));
    from_state.num_rows = 1;

    assert_eq!(
        from_production.row_starts, from_state.row_starts,
        "row_starts must be byte-identical"
    );
    assert_eq!(
        from_production.col_indices, from_state.col_indices,
        "col_indices must be byte-identical"
    );
    assert_eq!(
        from_production.values, from_state.values,
        "values must be byte-identical"
    );
    assert_eq!(
        from_production.row_lower, from_state.row_lower,
        "row_lower must be byte-identical"
    );
    assert_eq!(
        from_production.row_upper, from_state.row_upper,
        "row_upper must be byte-identical"
    );
    assert_eq!(
        from_production.num_rows, from_state.num_rows,
        "num_rows must match"
    );
}

// ── per-stage cut-pool sizing (build_cut_state_layouts) ───────────────────

/// PAR(2) study (one stage per `state_configs` entry): AR(2) coefficients plus
/// pre-study inflow models at stage ids -1/-2 give the PAR builder its lag
/// statistics, so the global `StateSpace` has `n_state = N*(1 + 2)`.
fn par2_system_with_state_configs(state_configs: &[StageStateConfig]) -> novomodelo_core::System {
    const PHI_1: f64 = 0.5;
    const PHI_2: f64 = 0.2;
    const N_SEASONS: usize = 12;
    let hydro_id = EntityId(3);

    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let thermal = builders::make_thermal(
        EntityId(2),
        ThermalSpec {
            name: "T1".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            ..ThermalSpec::default()
        },
    );

    let hydro = builders::make_hydro(
        hydro_id,
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 500.0,
            max_turbined_m3s: 200.0,
            max_generation_mw: 200.0,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            bus_id: EntityId(1),
            ..HydroSpec::default()
        },
    );

    let n_stages = state_configs.len();
    let stages: Vec<Stage> = state_configs
        .iter()
        .enumerate()
        .map(|(i, &state_config)| {
            builders::make_stage(
                i,
                StageSpec {
                    season_id: Some(i % N_SEASONS),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    state_config,
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let mut inflow_models: Vec<InflowModel> = Vec::new();
    for pre_id in [-2_i32, -1_i32] {
        inflow_models.push(InflowModel {
            hydro_id,
            stage_id: pre_id,
            mean_m3s: 1000.0,
            std_m3s: 200.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        });
    }
    for i in 0..n_stages {
        inflow_models.push(InflowModel {
            hydro_id,
            stage_id: i as i32,
            mean_m3s: 1000.0,
            std_m3s: 200.0,
            ar_coefficients: vec![PHI_1, PHI_2],
            residual_std_ratio: 0.7,
            annual: None,
        });
    }

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![thermal.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .initial_conditions(InitialConditions::default())
        },
        |_, bounds, penalties| {
            for stage in 0..bounds.n_stages() {
                bounds.thermal_block_base_mut(0, stage).cost_per_mwh = 0.0;
                penalties
                    .hydro_penalties_mut(0, stage)
                    .storage_violation_below_cost = 500.0;
            }
        },
    )
}

fn setup_with_config(system: &novomodelo_core::System, config: &Config) -> StudySetup {
    let stochastic = build_stochastic_context(
        system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");
    StudySetup::new(
        system,
        config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(system),
        Vec::new(),
        ScenarioLayer::default(),
    )
    .expect("setup")
}

fn setup_from_system(system: &novomodelo_core::System) -> StudySetup {
    setup_with_config(system, &minimal_config(1, 10))
}

/// The `t + 1` governance rule: with `stages[1].state_config.inflow_lags =
/// false` and all other stages enabling lags, only `pools[0]` (governed by
/// stage 1) drops the lag dimensions; every other pool keeps the full global
/// `n_state`. With N=1 hydro, L=2, A=0: storage-only is `N = 1`,
/// `n_state = N*(1 + L) = 3`.
#[test]
fn cut_pool_sizing_t_plus_1_reduces_pool_zero_for_lagless_successor() {
    let lags = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    let storage_only = StageStateConfig {
        storage: true,
        inflow_lags: false,
    };
    // Stage 1 is lag-less; it governs pool 0 (its predecessor).
    let system = par2_system_with_state_configs(&[lags, storage_only, lags, lags]);
    let setup = setup_from_system(&system);

    let global_n_state = setup.inputs.stage_data.state.n_state;
    assert_eq!(global_n_state, 3, "N=1, L=2 → n_state = N*(1+L) = 3");
    assert_eq!(setup.fcf.pools.len(), 4);

    // pool 0 ← stages[1] (inflow_lags=false) → storage-only = N + A*k_max = 1.
    assert_eq!(
        setup.fcf.pools[0].state_dimension, 1,
        "pool 0 is governed by stage 1's lag-less config (the t+1 rule)"
    );
    // pools 1, 2 ← stages[2], stages[3] (lags) → global n_state.
    assert_eq!(setup.fcf.pools[1].state_dimension, global_n_state);
    assert_eq!(setup.fcf.pools[2].state_dimension, global_n_state);
    // Terminal pool 3 ← full global n_state (no successor stage).
    assert_eq!(setup.fcf.pools[3].state_dimension, global_n_state);
}

/// Result-neutrality: when every stage enables all dimensions (the default
/// for every shipped case), every pool's `state_dimension` equals the global
/// `StateSpace::n_state`.
#[test]
fn cut_pool_sizing_all_enabled_matches_global_n_state() {
    let lags = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    let system = par2_system_with_state_configs(&[lags, lags, lags, lags]);
    let setup = setup_from_system(&system);

    let global_n_state = setup.inputs.stage_data.state.n_state;
    assert_eq!(global_n_state, 3);
    assert_eq!(setup.fcf.pools.len(), 4);
    for (t, pool) in setup.fcf.pools.iter().enumerate() {
        assert_eq!(
            pool.state_dimension, global_n_state,
            "all-enabled pool {t} must equal the global n_state"
        );
    }
    assert_eq!(setup.fcf.state_dimension, global_n_state);
}

/// Each pool's `CutStateProjection` has `n_slots()` equal to the pool's
/// `state_dimension` — the pairing the backward pass relies on to extract duals
/// at the right dimension.
#[test]
fn cut_state_layouts_stored_one_per_pool_and_reachable() {
    let lags = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    let storage_only = StageStateConfig {
        storage: true,
        inflow_lags: false,
    };
    let system = par2_system_with_state_configs(&[lags, storage_only, lags, lags]);
    let setup = setup_from_system(&system);

    assert_eq!(
        setup.inputs.cut_state_layouts.len(),
        setup.fcf.pools.len(),
        "exactly one CutStateProjection per pool",
    );
    for (t, layout) in setup.inputs.cut_state_layouts.iter().enumerate() {
        assert_eq!(
            layout.n_slots(),
            setup.fcf.pools[t].state_dimension,
            "cut_state_layouts[{t}].n_slots() must match pool {t} dimension",
        );
    }

    // Pool `t` is sized by stage `t+1`'s config. The `storage_only` config sits
    // at stage index 1, so it sizes pool 0: its cut dimension drops the AR lags
    // to exactly the hydro (storage) count N, while pool 1 (sized by stage 2's
    // lag-enabled config) carries storage + lags (N*(1+L) > N).
    let n_hydros = setup.inputs.stage_data.state.hydro_count;
    assert_eq!(
        setup.fcf.pools[0].state_dimension, n_hydros,
        "storage-only pool 0 must have cut dimension N (lags dropped)",
    );
    assert!(
        setup.fcf.pools[1].state_dimension > n_hydros,
        "lag-enabled pool 1 must carry storage + lags (dimension > N)",
    );
}

#[test]
fn cut_state_layouts_resolve_the_lag_point_per_pool() {
    let lags = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    let storage_only = StageStateConfig {
        storage: true,
        inflow_lags: false,
    };
    let system = par2_system_with_state_configs(&[lags, storage_only, lags, lags]);
    let setup = setup_from_system(&system);
    let layouts = &setup.inputs.cut_state_layouts;

    assert_eq!(layouts[0].lag_point().full(), 0..0);
    for layout in &layouts[1..] {
        assert_eq!(layout.lag_point().full(), 1..3);
    }
}

#[test]
fn chain_rule_slots_of_a_pool_pair_follow_each_pools_layout() {
    let lags = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    let storage_only = StageStateConfig {
        storage: true,
        inflow_lags: false,
    };
    let slots_of_pools_1_and_0 = |state_configs: &[StageStateConfig]| {
        let setup = setup_from_system(&par2_system_with_state_configs(state_configs));
        let layouts = &setup.inputs.cut_state_layouts;
        ChainRuleSlots::compose(&setup.inputs.stage_data.state, &layouts[1], &layouts[0])
    };

    let resident_lag_region =
        |slots: &ChainRuleSlots| slots.resident_lag0().start..slots.resident_shifted().end;
    let storage_only_extracted = slots_of_pools_1_and_0(&[lags, storage_only, lags, lags]);
    assert_eq!(storage_only_extracted.extracted_lag(), 0..0);
    assert_eq!(resident_lag_region(&storage_only_extracted), 1..3);

    let storage_only_resident = slots_of_pools_1_and_0(&[lags, lags, storage_only, lags]);
    assert_eq!(resident_lag_region(&storage_only_resident), 0..0);
    assert_eq!(storage_only_resident.extracted_lag(), 1..3);
}

// ---------------------------------------------------------------------------
// K = 0 sub-stage lead (`c(m) = m`) — exclude-with-advisory
// ---------------------------------------------------------------------------

/// Hand-derived: a `LeadTime(720.0)` plant on the uniform 31-day-month
/// calendar `[744, 744, 744, 744]` h resolves `c(m) = m` at every delivery
/// stage (the 720h lead is shorter than each 744h stage, so `end_m - 720`
/// always lands inside stage `m`'s own window) — the `K = 0` sub-stage-lead
/// degeneracy, `depth == [0, 0, 0, 0]` and `resolution.anchored_depth() == 0` (never an
/// underflow).
#[test]
fn test_anticipated_resolve_point_k0_uniform_calendar() {
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0, 744.0, 744.0],
        AnticipatedConfig::LeadTime(720.0),
        None,
    );
    let (resolution, lead_stages) = super::resolve_anticipated_commitments(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );
    let point = &resolution.per_plant[0];

    assert_eq!(
        point.decider,
        vec![Some(0), Some(1), Some(2), Some(3)],
        "every delivery stage self-delivers (K=0)"
    );
    assert_eq!(point.depth, vec![0, 0, 0, 0]);
    assert_eq!(resolution.anchored_depth(), 0, "ring depth collapses to 0");
    assert_eq!(resolution.max_fanout(), 0, "no genuine fan-out either");
    assert_eq!(
        point.self_delivered_stages().collect::<Vec<_>>(),
        vec![0, 1, 2, 3],
        "every stage is a self-delivery"
    );
    // The still-live constant-lead machinery's placeholder is the per-plant
    // max depth — 0 here, never underflowed downstream.
    assert_eq!(lead_stages, vec![0]);
}

/// `resolve_anticipated_commitments` emits one `tracing::WARN` event per
/// `K = 0` self-delivered stage (exclude-with-advisory, never a hard
/// error), naming the thermal, the stage, and the `lead_stages == 0`
/// stage-count alternative. Setup/load-time only (this is a direct,
/// non-per-trajectory call).
#[test]
fn resolve_anticipated_commitments_warns_on_k0_sub_stage_lead() {
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0, 744.0, 744.0],
        AnticipatedConfig::LeadTime(720.0),
        None,
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        let _ = super::resolve_anticipated_commitments(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
        );
    });
    let recorded = messages.lock().unwrap();
    let relevant: Vec<&str> = recorded
        .iter()
        .filter(|msg| msg.contains("lead_stages == 0"))
        .map(std::string::String::as_str)
        .collect();
    assert_eq!(
        relevant.len(),
        4,
        "expected one advisory per self-delivered stage (4 stages), got: {recorded:?}"
    );
    for (stage, msg) in relevant.iter().enumerate() {
        assert!(
            msg.contains(&format!("stage {stage}")),
            "advisory {stage} must name its stage; got: {msg}"
        );
        assert!(
            msg.contains("T1"),
            "advisory {stage} must name the plant; got: {msg}"
        );
    }
}

/// A `LeadStages` plant never triggers the `K = 0` advisory: a positive
/// stage-count lead never resolves `c(m) = m`.
#[test]
fn resolve_anticipated_commitments_leadstages_never_warns() {
    let system = minimal_system_with_anticipated_lead_stages(5, 2);

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        let _ = super::resolve_anticipated_commitments(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
        );
    });
    let recorded = messages.lock().unwrap();
    assert!(
        recorded.iter().all(|msg| !msg.contains("lead_stages == 0")),
        "LeadStages must never trigger the K=0 advisory; got: {recorded:?}"
    );
}

/// A mixed-cadence calendar where exactly ONE of several delivery stages
/// self-delivers (`c(m) = m`): three weekly (168h) stages decided ahead of
/// time, then one monthly (744h) stage whose 200h lead is shorter than its
/// own duration. Discriminates the fixture above (every stage self-delivers,
/// so it cannot tell "one advisory per self-delivered stage" apart from "one
/// advisory per stage"): exactly one advisory fires, naming that stage and
/// the plant.
#[test]
fn warn_on_sub_stage_lead_emits_once_per_self_delivered_stage() {
    let system = minimal_system_with_anticipated(
        &[168.0, 168.0, 168.0, 744.0],
        AnticipatedConfig::LeadTime(200.0),
        None,
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        let _ = super::resolve_anticipated_commitments(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
        );
    });
    let recorded = messages.lock().unwrap();
    let relevant: Vec<&str> = recorded
        .iter()
        .filter(|msg| msg.contains("lead_stages == 0"))
        .map(std::string::String::as_str)
        .collect();
    assert_eq!(
        relevant.len(),
        1,
        "expected exactly one advisory for the single self-delivered stage, got: {recorded:?}"
    );
    assert!(
        relevant[0].contains("stage 3"),
        "advisory must name stage 3, got: {}",
        relevant[0]
    );
    assert!(
        relevant[0].contains("T1"),
        "advisory must name the plant, got: {}",
        relevant[0]
    );
}

// ---------------------------------------------------------------------------
// Extended delivery axis — n_delivery spans n_stages + n_post
// ---------------------------------------------------------------------------

/// The no-half-switch invariant: `resolve_anticipated_commitments_core`'s
/// primary axis site resolves a plant's `decider` vector to the EXTENDED
/// delivery width `n_stages + n_post`, not the study-only `n_stages` a
/// half-switched site would still report. Two study stages plus two declared
/// post-study stages resolve `decider.len() == 4`.
#[test]
fn resolve_anticipated_commitments_core_reports_the_extended_delivery_width() {
    let post_study = PostStudyStages {
        thermal_stages: vec![
            PostStudyStage {
                start_date: NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
                duration_hours: 744.0,
            },
            PostStudyStage {
                start_date: NaiveDate::from_ymd_opt(2024, 4, 1).unwrap(),
                duration_hours: 720.0,
            },
        ],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        Some(post_study),
    );

    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(
        resolution.per_plant[0].decider.len(),
        4,
        "n_stages (2) + n_post (2) must resolve to 4, the extended delivery axis"
    );
}

/// A study declaring no post-study stages leaves the primary axis site
/// byte-identical to the pre-widening study-only axis: `decider.len() ==
/// n_stages`.
#[test]
fn resolve_anticipated_commitments_core_matches_study_only_width_without_post_study() {
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        None,
    );

    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    assert_eq!(resolution.per_plant[0].decider.len(), 3);
}

// ---------------------------------------------------------------------------
// Boundary-absent post-study delivery advisory
// ---------------------------------------------------------------------------

/// A `LeadStages(1)` plant with one declared post-study stage decides its
/// post-study-targeted delivery in-study (`m = n_stages`, `c(m) = n_stages -
/// 1 < n_stages`). With no `config.policy.boundary` declared, exactly one
/// advisory fires naming the plant, once at setup.
#[test]
fn warn_on_boundary_absent_post_study_delivery_fires_once_when_boundary_absent() {
    let post_study = PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
            duration_hours: 744.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        Some(post_study),
    );
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        super::warn_on_boundary_absent_post_study_delivery(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
            &resolution,
            false,
        );
    });
    let recorded = messages.lock().unwrap();
    let relevant: Vec<&str> = recorded
        .iter()
        .filter(|msg| msg.contains("post-study-targeted delivery"))
        .map(std::string::String::as_str)
        .collect();
    assert_eq!(
        relevant.len(),
        1,
        "expected exactly one boundary-absent advisory, got: {recorded:?}"
    );
    assert!(
        relevant[0].contains("T1"),
        "advisory must name the plant, got: {}",
        relevant[0]
    );
}

/// The same fixture with `boundary_present == true` emits no advisory — the
/// post-study delivery has a real terminal FCF to price against.
#[test]
fn warn_on_boundary_absent_post_study_delivery_silent_when_boundary_present() {
    let post_study = PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
            duration_hours: 744.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    let system = minimal_system_with_anticipated(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        Some(post_study),
    );
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        super::warn_on_boundary_absent_post_study_delivery(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
            &resolution,
            true,
        );
    });
    let recorded = messages.lock().unwrap();
    assert!(
        recorded
            .iter()
            .all(|msg| !msg.contains("post-study-targeted delivery")),
        "a declared boundary must suppress the advisory; got: {recorded:?}"
    );
}

/// A plant with NO class-3 reach (no post-study stages declared, so
/// `decider.get(n_stages..)` is empty) that declares one non-zero class-4
/// fixed post-horizon window (`start_date >= horizon_end`) and no boundary:
/// exactly one advisory fires and names it.
#[test]
fn warn_on_boundary_absent_fires_for_nonzero_fixed_value_without_boundary() {
    use novomodelo_core::AnticipatedCommitmentHistory;

    let system = minimal_system_with_anticipated_and_commitments(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        None,
        vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
            value_mw: 42.0,
        }],
    );
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        super::warn_on_boundary_absent_post_study_delivery(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
            &resolution,
            false,
        );
    });
    let recorded = messages.lock().unwrap();
    let relevant: Vec<&str> = recorded
        .iter()
        .filter(|msg| msg.contains("post-study-targeted delivery"))
        .map(std::string::String::as_str)
        .collect();
    assert_eq!(
        relevant.len(),
        1,
        "expected exactly one boundary-absent advisory for the non-zero fixed value, got: {recorded:?}"
    );
    assert!(
        relevant[0].contains("T1"),
        "advisory must name the plant, got: {}",
        relevant[0]
    );
}

/// The same no-class-3-reach fixture, but the plant's only post-horizon
/// declaration is an all-zero tiling (the mandatory horizon-end 0 MW stub):
/// a zero value is provably inert, so no advisory fires.
#[test]
fn warn_on_boundary_absent_silent_for_all_zero_stub_without_boundary() {
    use novomodelo_core::AnticipatedCommitmentHistory;

    let system = minimal_system_with_anticipated_and_commitments(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        None,
        vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
            value_mw: 0.0,
        }],
    );
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        super::warn_on_boundary_absent_post_study_delivery(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
            &resolution,
            false,
        );
    });
    let recorded = messages.lock().unwrap();
    assert!(
        recorded
            .iter()
            .all(|msg| !msg.contains("post-study-targeted delivery")),
        "an all-zero fixed post-horizon window must not trigger the advisory; got: {recorded:?}"
    );
}

/// A plant hitting BOTH the class-3 condition (the `_fires_once_when_boundary_absent`
/// fixture) AND a non-zero class-4 fixed window: the merged predicate still
/// names it exactly once in the one emitted event, never a duplicate.
#[test]
fn warn_on_boundary_absent_names_dual_cause_plant_once() {
    use novomodelo_core::AnticipatedCommitmentHistory;

    let post_study = PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: NaiveDate::from_ymd_opt(2024, 3, 1).unwrap(),
            duration_hours: 744.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
    };
    let system = minimal_system_with_anticipated_and_commitments(
        &[744.0, 744.0],
        AnticipatedConfig::LeadStages(1),
        Some(post_study),
        vec![AnticipatedCommitmentHistory {
            thermal_id: EntityId(2),
            start_date: NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
            end_date: NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
            value_mw: 42.0,
        }],
    );
    let (resolution, _) = super::resolve_anticipated_commitments_core(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        super::warn_on_boundary_absent_post_study_delivery(
            &system,
            &DeliveryCalendar::thermal(&system),
            &AnticipatedPlants::build(system.thermals()),
            &resolution,
            false,
        );
    });
    let recorded = messages.lock().unwrap();
    let relevant: Vec<&str> = recorded
        .iter()
        .filter(|msg| msg.contains("post-study-targeted delivery"))
        .map(std::string::String::as_str)
        .collect();
    assert_eq!(
        relevant.len(),
        1,
        "both causes on one plant must still emit a single merged event, got: {recorded:?}"
    );
    assert!(
        relevant[0].contains("1 anticipated thermal(s)"),
        "the plant must be counted exactly once, not once per cause; got: {}",
        relevant[0]
    );
    assert_eq!(
        relevant[0].matches("T1").count(),
        1,
        "the plant must be named exactly once in the merged list, got: {}",
        relevant[0]
    );
}

// ---------------------------------------------------------------------------
// LeadTime fan-out — rejected at setup, not silently dropped, no panic
// ---------------------------------------------------------------------------

/// A fan-out `LeadTime` calendar (`max_fanout > 1`) is rejected at
/// `StudySetup::new` with `SddpError::Validation` naming the fanned plant —
/// no panic, no silently dropped fan member.
#[test]
fn lead_time_fanout_rejected_at_setup() {
    use crate::error::SddpError;

    let system = minimal_system_with_anticipated(
        &[744.0, 168.0, 168.0],
        AnticipatedConfig::LeadTime(900.0),
        None,
    );

    // Sanity: the fixture genuinely fans out (guards the guard's own fixture).
    let (resolution, _) = super::resolve_anticipated_commitments(
        &system,
        &DeliveryCalendar::thermal(&system),
        &AnticipatedPlants::build(system.thermals()),
    );
    assert_eq!(
        resolution.max_fanout(),
        2,
        "fixture must fan out with width 2 at decision stage 0"
    );

    let config = minimal_config(1, 10);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );

    let err = result.expect_err("a fan-out LeadTime study must be rejected at setup, not panic");
    assert!(
        matches!(err, SddpError::Validation(_)),
        "expected SddpError::Validation, got: {err:?}"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("anticipated thermal 2"),
        "message should name the fanned plant (thermal id 2), got: {msg}"
    );
    assert!(
        msg.contains("LeadTime fan-out"),
        "message should state LeadTime fan-out, got: {msg}"
    );
    assert!(
        msg.contains("not yet supported"),
        "message should state fan-out output is not yet supported, got: {msg}"
    );
}

/// Two anticipated thermals: id=20 non-fanning `LeadStages(1)`, id=21
/// `LeadTime(900.0)` fanning (`max_fanout == 2`) on `[744,168,168]` h. Declared
/// `[fanning, non_fanning]` (`SystemBuilder` re-sorts by `EntityId` ascending) so
/// the declaration-order-invariance test proves rejection is input-order-independent.
fn system_with_two_thermals_one_fanning() -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let durations = [744.0_f64, 168.0, 168.0];
    let n_stages = durations.len();

    let non_fanning = builders::make_thermal(
        EntityId(20),
        ThermalSpec {
            name: "T_non_fanning".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            anticipated_config: Some(AnticipatedConfig::LeadStages(1)),
            ..ThermalSpec::default()
        },
    );
    let fanning = builders::make_thermal(
        EntityId(21),
        ThermalSpec {
            name: "T_fanning".to_string(),
            bus_id: EntityId(1),
            max_generation_mw: 100.0,
            cost_per_mwh: 50.0,
            anticipated_config: Some(AnticipatedConfig::LeadTime(900.0)),
            ..ThermalSpec::default()
        },
    );

    let stages: Vec<Stage> = durations
        .iter()
        .enumerate()
        .map(|(i, &duration)| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: duration,
                    }],
                    state_config: StageStateConfig {
                        storage: false,
                        inflow_lags: false,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![fanning.clone(), non_fanning.clone()])
                .stages(stages.clone())
                .load_models(load_models.clone())
                .initial_conditions(InitialConditions {
                    storage: vec![],
                    filling_storage: vec![],
                    past_anticipated_commitments: vec![],
                    recent_observations: vec![],
                    past_defluences: vec![],
                })
        },
        |_, _, _| {},
    )
}

/// Only the second declared thermal (canonical order: `non_fanning`=20 before
/// `fanning`=21) fans out; the rejection still fires and names it, because
/// `system.thermals()` is canonical (ID-sorted) — order-invariant by construction.
#[test]
fn lead_time_fanout_rejection_is_declaration_order_invariant() {
    use crate::error::SddpError;

    let system = system_with_two_thermals_one_fanning();

    let config = minimal_config(1, 10);
    let stochastic = build_stochastic_context(
        &system,
        42,
        None,
        &[],
        &[],
        OpeningTreeInputs::default(),
        ClassSchemes {
            inflow: Some(SamplingScheme::InSample),
            load: Some(SamplingScheme::InSample),
            ncs: Some(SamplingScheme::InSample),
        },
    )
    .expect("stochastic context");

    let result = StudySetup::new(
        &system,
        &config,
        stochastic,
        PrepareHydroModelsResult::default_from_system(&system),
        Vec::new(),
        ScenarioLayer::default(),
    );

    let err = result.expect_err(
        "the fanning plant must still be rejected regardless of its declaration position",
    );
    assert!(matches!(err, SddpError::Validation(_)));
    let msg = err.to_string();
    assert!(
        msg.contains("anticipated thermal 21"),
        "message should name the fanning plant (thermal id 21), not the non-fanning one, got: {msg}"
    );
}

/// Anticipated (`T1`=20, `T3`=22) and non-anticipated (`T2`=21) thermals
/// interleaved in declaration order, sharing one `operational_start_date` so
/// canonical order matches declaration order.
fn system_with_interleaved_anticipated_thermals() -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );

    let durations = [744.0_f64, 168.0];
    let n_stages = durations.len();
    let make_thermal = |id: i32, anticipated_config: Option<AnticipatedConfig>| {
        builders::make_thermal(
            EntityId(id),
            ThermalSpec {
                name: format!("T{id}"),
                bus_id: EntityId(1),
                max_generation_mw: 100.0,
                cost_per_mwh: 50.0,
                anticipated_config,
                ..ThermalSpec::default()
            },
        )
    };
    let t1 = make_thermal(20, Some(AnticipatedConfig::LeadStages(1)));
    let t2 = make_thermal(21, None);
    let t3 = make_thermal(22, Some(AnticipatedConfig::LeadStages(1)));

    let stages: Vec<Stage> = durations
        .iter()
        .enumerate()
        .map(|(i, &duration)| {
            builders::make_stage(
                i,
                StageSpec {
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: duration,
                    }],
                    state_config: StageStateConfig {
                        storage: false,
                        inflow_lags: false,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            load_id: EntityId(1),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .loads(loads_for(&[1]))
                .thermals(vec![t1.clone(), t2.clone(), t3.clone()])
                .stages(stages.clone())
                .load_models(load_models.clone())
                .initial_conditions(InitialConditions {
                    storage: vec![],
                    filling_storage: vec![],
                    past_anticipated_commitments: vec![],
                    recent_observations: vec![],
                    past_defluences: vec![],
                })
        },
        |_, _, _| {},
    )
}

#[test]
fn anticipated_plants_build_returns_canonical_order_of_anticipated_thermals() {
    let system = system_with_interleaved_anticipated_thermals();
    let plants = AnticipatedPlants::build(system.thermals());
    assert_eq!(
        plants.thermals().collect::<Vec<_>>(),
        vec![ThermalSys::new(0), ThermalSys::new(2)],
        "must skip the interleaved non-anticipated thermal and return canonical ascending positions"
    );
}

// -------------------------------------------------------------------------
// build_contract_prices_per_stage
// -------------------------------------------------------------------------

/// Two-contract, no-hydro/thermal system for exercising
/// `build_contract_prices_per_stage` directly, with a caller-supplied `bounds`
/// table (its contract/stage counts must match `blocks_per_stage`).
fn system_with_contracts(
    blocks_per_stage: &[usize],
    bounds: ResolvedBounds,
) -> novomodelo_core::System {
    let date = NaiveDate::from_ymd_opt(2024, 1, 1).unwrap();
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![],
            ..BusSpec::default()
        },
    );

    let stages: Vec<Stage> = blocks_per_stage
        .iter()
        .enumerate()
        .map(|(i, &n_blk)| {
            builders::make_stage(
                i,
                StageSpec {
                    end_date: date,
                    blocks: (0..n_blk)
                        .map(|b| Block {
                            index: b,
                            name: format!("blk{b}"),
                            duration_hours: 100.0,
                        })
                        .collect(),
                    state_config: StageStateConfig {
                        storage: false,
                        inflow_lags: false,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();

    let contract_a = builders::make_contract(
        EntityId(10),
        ContractSpec {
            name: "CA".to_string(),
            bus_id: EntityId(1),
            price_per_mwh: 80.0,
            max_mw: 100.0,
            ..ContractSpec::default()
        },
    );
    let mut contract_b = contract_a.clone();
    contract_b.id = EntityId(11);
    contract_b.name = "CB".to_string();

    SystemBuilder::new()
        .buses(vec![bus])
        .contracts(vec![contract_a, contract_b])
        .stages(stages)
        .bounds(bounds)
        .build()
        .expect("contract-price fixture system: valid")
}

/// Zero-sized hydro/thermal/line/pumping defaults plus the given uniform
/// contract price, for a `ResolvedBounds` covering only contracts.
fn zero_bounds_defaults(contract_price: f64) -> BoundsDefaults {
    BoundsDefaults {
        hydro: HydroStageBounds {
            min_storage_hm3: 0.0,
            max_storage_hm3: 0.0,
            filling_min_rate_m3s: 0.0,
            water_withdrawal_m3s: 0.0,
        },
        hydro_block: HydroBlockBounds::default(),
        thermal_block: ThermalBlockBounds {
            min_generation_mw: 0.0,
            max_generation_mw: 0.0,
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
            max_mw: 100.0,
            price_per_mwh: contract_price,
        },
    }
}

/// A two-contract study with per-stage block counts `[3, 2]` (differing,
/// so a stride bug reading a global max-blocks count instead of the
/// per-stage geometry would misreport stage 1's length), a price that
/// varies per contract AND per stage (so a stage-axis bug — reading stage 0's
/// price for every `t` — cannot hide behind a uniform fixture), and no
/// per-block price row — every one of the `n_contracts * n_blks` cells per
/// stage compares equal under `f64::to_bits` to that contract's OWN stage-level
/// `price_per_mwh`.
#[test]
fn test_contract_prices_per_block_are_uniform_without_overlay() {
    let blocks_per_stage = [3_usize, 2_usize];
    let n_contracts = 2;
    let mut bounds = ResolvedBounds::new(
        &BoundsCountsSpec {
            n_hydros: 0,
            n_thermals: 0,
            n_lines: 0,
            n_pumping: 0,
            n_contracts,
            n_stages: blocks_per_stage.len(),
        },
        &zero_bounds_defaults(80.0),
    );
    bounds.contract_bounds_mut(0, 0).price_per_mwh = 80.0;
    bounds.contract_bounds_mut(0, 1).price_per_mwh = 130.0;
    bounds.contract_bounds_mut(1, 0).price_per_mwh = 95.0;
    bounds.contract_bounds_mut(1, 1).price_per_mwh = 150.0;
    let system = system_with_contracts(&blocks_per_stage, bounds);

    let prices = build_contract_prices_per_stage(
        &system,
        &test_support::equipment_free_geometry(&blocks_per_stage),
    );

    assert_eq!(prices.len(), blocks_per_stage.len());
    for (t, &n_blks) in blocks_per_stage.iter().enumerate() {
        assert_eq!(
            prices[t].len(),
            n_contracts * n_blks,
            "stage {t}: price table length must be n_contracts * n_blks"
        );
        for c in 0..n_contracts {
            let stage_price = system.bounds().contract_block_base(c, t).price_per_mwh;
            for blk in 0..n_blks {
                assert_eq!(
                    prices[t][c * n_blks + blk].to_bits(),
                    stage_price.to_bits(),
                    "stage {t} contract {c} block {blk} must equal the stage-level price"
                );
            }
        }
    }
}

/// Contract 0's stage-0 (three-block) inner slice carries a `120.0`
/// override at block 1 over the stage-wide `80.0`; contract 1's three cells
/// are unaffected by contract 0's override.
#[test]
fn test_contract_price_table_carries_per_block_override() {
    let blocks_per_stage = [3_usize];
    let mut bounds = ResolvedBounds::new(
        &BoundsCountsSpec {
            n_hydros: 0,
            n_thermals: 0,
            n_lines: 0,
            n_pumping: 0,
            n_contracts: 2,
            n_stages: 1,
        },
        &zero_bounds_defaults(80.0),
    );
    let mut overlay = ResolvedBlockBounds::new(&BlockBoundsCountsSpec {
        n_hydros: 0,
        n_thermals: 0,
        n_lines: 0,
        n_pumping: 0,
        n_contracts: 2,
        n_stages: 1,
        max_blocks: 3,
    });
    *overlay
        .contract_override_mut(0, 0, 1)
        .expect("in-range override cell") = ContractBlockOverride {
        min_mw: None,
        max_mw: None,
        price_per_mwh: Some(120.0),
    };
    bounds.set_block_overlay(overlay);

    let system = system_with_contracts(&blocks_per_stage, bounds);

    let prices = build_contract_prices_per_stage(
        &system,
        &test_support::equipment_free_geometry(&blocks_per_stage),
    );

    assert_eq!(
        prices[0],
        vec![80.0, 120.0, 80.0, 80.0, 80.0, 80.0],
        "contract 0 carries the block-1 override ([80, 120, 80]); contract 1's three cells are unaffected"
    );
}

// ── External-library width assertion ─────────────────────────────────────────

/// Build a `ScenarioLibraries` whose training phase carries `inflow` as its
/// external inflow library and no other external libraries.
fn scenario_libraries_with_inflow(inflow: Option<ExternalScenarioLibrary>) -> ScenarioLibraries {
    let empty = || PhaseLibraries {
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        historical: None,
        external_inflow: None,
        external_load: None,
        external_ncs: None,
    };
    let mut training = empty();
    if inflow.is_some() {
        training.inflow_scheme = SamplingScheme::External;
    }
    training.external_inflow = inflow;
    ScenarioLibraries {
        training,
        simulation: empty(),
    }
}

/// A standardized external library whose `n_entities()` disagrees with its
/// `noise_entity_order` block width is rejected naming the class and both widths.
#[test]
fn g2_rejects_external_library_width_mismatch() {
    use novomodelo_core::scenario::ScenarioSource;

    // minimal_system has one hydro, so the inflow block width is 1.
    let system = minimal_system(1);
    let libs = scenario_libraries_with_inflow(Some(ExternalScenarioLibrary::new(
        1,
        2,
        2,
        "inflow",
        vec![2],
    )));
    match assert_external_library_widths(&system, &libs, &ScenarioSource::default()) {
        Err(SddpError::Validation(msg)) => assert!(
            msg.contains("inflow") && msg.contains('2') && msg.contains('1'),
            "the error names the class and both widths, got: {msg}"
        ),
        other => panic!("expected a width-mismatch Validation error, got {other:?}"),
    }
}

/// A library whose width matches the `noise_entity_order` block width passes —
/// the entity order used is `noise_entity_order`'s, not a re-derivation.
#[test]
fn g2_accepts_matching_external_library_width() {
    use novomodelo_core::scenario::ScenarioSource;

    let system = minimal_system(1);
    let libs = scenario_libraries_with_inflow(Some(ExternalScenarioLibrary::new(
        1,
        2,
        1,
        "inflow",
        vec![2],
    )));
    assert!(
        assert_external_library_widths(&system, &libs, &ScenarioSource::default()).is_ok(),
        "a library width matching noise_entity_order's block width must pass"
    );
}

// ---------------------------------------------------------------------------
// Admission gate: risk-measure arm, census substrate, enumeration cross-check
// ---------------------------------------------------------------------------

/// A generated-source runtime node with an `openings.len` of `len`. `pool_id`,
/// `offset`, and `q` are irrelevant to `enumerated_scenario_count`, which reads
/// only `stage`, `successors`, and `openings.len`.
fn ng_node(stage: usize, len: usize) -> super::NodeRuntime {
    super::NodeRuntime {
        stage: super::node_graph::StageIdx(stage),
        pool_id: 0,
        openings: super::NodeOpenings {
            source: super::OpeningSource::Generated,
            offset: 0,
            len,
            q: 0.0,
        },
    }
}

fn ng_edge(child: usize) -> super::NodeSuccessor {
    super::NodeSuccessor {
        child: NodePos(child),
        probability: 0.5,
    }
}

/// Root (stage 0, |Ω|=2) fans to child A (stage 1, |Ω|=3) → leaf grandchild
/// (stage 2, |Ω|=5), and directly to leaf B (stage 1, |Ω|=7): the root→leaf
/// path-product-sum is 2·3·5 + 2·7 = 44. Asymmetric so the test cannot pass a
/// uniform-fan tautology.
fn asymmetric_fan_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)].into(),
        vec![ng_node(0, 2), ng_node(1, 3), ng_node(2, 5), ng_node(1, 7)].into(),
        vec![
            vec![ng_edge(1), ng_edge(3)],
            vec![ng_edge(2)],
            vec![],
            vec![],
        ]
        .into(),
        1,
        vec![super::node_graph::StageIdx(0)],
    )
}

/// A 3-node chain whose per-node |Ω| = 6·10⁹ makes the path product overflow
/// `u64` (`u64::MAX ≈ 1.8·10¹⁹`, so the first multiply already overflows).
fn overflowing_chain_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(0), NodeId(1), NodeId(2)].into(),
        vec![
            ng_node(0, 6_000_000_000),
            ng_node(1, 6_000_000_000),
            ng_node(2, 6_000_000_000),
        ]
        .into(),
        vec![vec![ng_edge(1)], vec![ng_edge(2)], vec![]].into(),
        1,
        vec![super::node_graph::StageIdx(0)],
    )
}

fn rules_with_gap() -> crate::stopping_rule::StoppingRuleSet {
    use crate::stopping_rule::{StoppingMode, StoppingRule, StoppingRuleSet};
    StoppingRuleSet {
        rules: vec![
            StoppingRule::IterationLimit { limit: 100 },
            StoppingRule::Gap {
                tolerance: Some(1000.0),
                relative_tolerance: None,
            },
        ],
        mode: StoppingMode::Any,
    }
}

fn rules_without_gap() -> crate::stopping_rule::StoppingRuleSet {
    use crate::stopping_rule::{StoppingMode, StoppingRule, StoppingRuleSet};
    StoppingRuleSet {
        rules: vec![StoppingRule::IterationLimit { limit: 100 }],
        mode: StoppingMode::Any,
    }
}

/// A `gap` rule under enumerated forwards whose per-stage measures are NOT
/// uniform (here `Expectation` at stage 0, effective `CVaR` at stage 1) is
/// rejected, the message naming the rule, the offending stage, the measure, and
/// the admitting (uniform-measure) condition.
#[test]
fn admission_gate_rejects_gap_under_nonuniform_risk_enumerated() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![
        RiskMeasure::Expectation,
        RiskMeasure::CVaR {
            alpha: 0.1,
            lambda: 0.5,
        },
    ];
    match super::admission_gate(&measures, &rules_with_gap(), true, None, None) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("gap"), "names the rule: {msg}");
            assert!(msg.contains("CVaR"), "names the measure: {msg}");
            assert!(msg.contains("stage 1"), "names the offending stage: {msg}");
            assert!(
                msg.contains("uniform"),
                "names the admitting condition: {msg}"
            );
        }
        other => panic!("expected a Validation reject, got {other:?}"),
    }
}

/// A `gap` rule under enumerated forwards with a UNIFORM effective `CVaR` at
/// every stage is admitted: the enumerated engine makes the exact risk-adjusted
/// upper bound computable, so the gap brackets the risk-adjusted lower bound.
#[test]
fn admission_gate_accepts_gap_under_enumerated_uniform_cvar() {
    use crate::risk_measure::RiskMeasure;
    let cvar = RiskMeasure::CVaR {
        alpha: 0.15,
        lambda: 0.4,
    };
    let measures = vec![cvar, cvar, cvar];
    assert!(
        super::admission_gate(&measures, &rules_with_gap(), true, None, None).is_ok(),
        "a uniform CVaR under enumerated forwards must admit a gap rule"
    );
}

/// A `gap` rule under a uniform `CVaR` but SAMPLED forwards stays rejected: the
/// upper bound is then a statistical estimate, so there is no exact risk-adjusted
/// bound to gap against.
#[test]
fn admission_gate_rejects_gap_under_uniform_cvar_sampled() {
    use crate::risk_measure::RiskMeasure;
    let cvar = RiskMeasure::CVaR {
        alpha: 0.15,
        lambda: 0.4,
    };
    let measures = vec![cvar, cvar];
    match super::admission_gate(&measures, &rules_with_gap(), false, None, None) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("gap"), "names the rule: {msg}");
            assert!(
                msg.contains("sampled"),
                "names the offending selection: {msg}"
            );
        }
        other => panic!("expected a Validation reject, got {other:?}"),
    }
}

/// `CVaR { lambda: 0 }` is documented-equivalent to `Expectation`, so a `gap`
/// rule under it is admitted — the effective-measure predicate must not trip.
#[test]
fn admission_gate_accepts_gap_under_cvar_lambda_zero() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::CVaR {
        alpha: 0.1,
        lambda: 0.0,
    }];
    assert!(
        super::admission_gate(&measures, &rules_with_gap(), true, None, None).is_ok(),
        "CVaR with lambda == 0 is effectively expectation and must admit a gap rule"
    );
}

/// A `gap` rule with an expectation measure at every stage is admitted.
#[test]
fn admission_gate_accepts_gap_under_all_expectation() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::Expectation, RiskMeasure::Expectation];
    assert!(super::admission_gate(&measures, &rules_with_gap(), true, None, None).is_ok());
}

/// An effective `CVaR` measure with no `gap` rule present is admitted — the arm
/// gates the pairing, not risk aversion alone.
#[test]
fn admission_gate_accepts_cvar_without_gap() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::CVaR {
        alpha: 0.1,
        lambda: 0.9,
    }];
    assert!(super::admission_gate(&measures, &rules_without_gap(), true, None, None).is_ok());
}

/// The default study shape (expectation everywhere, an iteration-limit rule)
/// returns `Ok(())` unconditionally — the byte-neutral path.
#[test]
fn admission_gate_accepts_default_shape() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::Expectation; 4];
    assert!(super::admission_gate(&measures, &rules_without_gap(), true, None, None).is_ok());
}

/// A `gap` rule under sampled forward selection (`training_enumerated == false`)
/// is rejected even with an expectation measure at every stage — the exact upper
/// bound the gap needs is produced only by the enumerated engine.
#[test]
fn admission_gate_rejects_gap_under_sampled_selection() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::Expectation, RiskMeasure::Expectation];
    match super::admission_gate(&measures, &rules_with_gap(), false, None, None) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("gap"), "names the rule: {msg}");
            assert!(
                msg.contains("sampled"),
                "names the offending selection: {msg}"
            );
            assert!(
                msg.contains("enumerated"),
                "names the admitting condition: {msg}"
            );
        }
        other => panic!("expected a Validation reject, got {other:?}"),
    }
}

/// A `gap` rule under enumerated selection with an expectation measure at every
/// stage is admitted — the sampled arm gates selection, not the presence of a
/// gap rule alone.
#[test]
fn admission_gate_accepts_gap_under_enumerated_expectation() {
    use crate::risk_measure::RiskMeasure;
    let measures = vec![RiskMeasure::Expectation, RiskMeasure::Expectation];
    assert!(super::admission_gate(&measures, &rules_with_gap(), true, None, None).is_ok());
}

/// `enumerated_scenario_count` returns Σ over root→leaf paths of Π |Ω|: for the
/// asymmetric fan that is 2·3·5 + 2·7 = 44.
#[test]
fn enumerated_scenario_count_returns_path_product_sum() {
    let ng = asymmetric_fan_node_graph();
    assert_eq!(
        super::node_graph::enumerated_scenario_count(&ng).unwrap(),
        44
    );
}

/// `enumerated_scenario_count` returns an overflow `Err` (never a wrapped
/// count) when the path product exceeds `u64`.
#[test]
fn enumerated_scenario_count_errors_on_overflow() {
    let ng = overflowing_chain_node_graph();
    match super::node_graph::enumerated_scenario_count(&ng) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("overflow"), "names the overflow: {msg}");
        }
        other => panic!("expected an overflow Validation error, got {other:?}"),
    }
}

/// Exactly one phase declaring `enumerated` emits an advisory naming both
/// phases and the specific unavailable capability — never a generic message.
/// Both asymmetric directions are exercised.
#[test]
fn enumeration_asymmetry_warns_naming_both_phases_and_capability() {
    // Training enumerated, simulation sampled: the weighted simulation
    // statistics are the missing capability.
    {
        let (subscriber, messages) = WarnRecorder::new();
        tracing::subscriber::with_default(subscriber, || {
            super::warn_on_enumeration_asymmetry(true, false);
        });
        let recorded = messages.lock().unwrap();
        assert_eq!(recorded.len(), 1, "exactly one advisory, got: {recorded:?}");
        let msg = &recorded[0];
        assert!(
            msg.contains("training") && msg.contains("simulation"),
            "names both phases: {msg}"
        );
        assert!(
            msg.contains("simulation statistics"),
            "names the weighted simulation statistics as unavailable: {msg}"
        );
    }
    // Simulation enumerated, training sampled: the exact lower bound is the
    // missing capability.
    {
        let (subscriber, messages) = WarnRecorder::new();
        tracing::subscriber::with_default(subscriber, || {
            super::warn_on_enumeration_asymmetry(false, true);
        });
        let recorded = messages.lock().unwrap();
        assert_eq!(recorded.len(), 1, "exactly one advisory, got: {recorded:?}");
        let msg = &recorded[0];
        assert!(
            msg.contains("training") && msg.contains("simulation"),
            "names both phases: {msg}"
        );
        assert!(
            msg.contains("exact lower bound"),
            "names the exact lower bound as unavailable: {msg}"
        );
    }
}

/// Symmetric declarations (both enumerated, or neither) emit no advisory.
#[test]
fn enumeration_asymmetry_symmetric_declarations_do_not_warn() {
    for (t, s) in [(true, true), (false, false)] {
        let (subscriber, messages) = WarnRecorder::new();
        tracing::subscriber::with_default(subscriber, || {
            super::warn_on_enumeration_asymmetry(t, s);
        });
        let recorded = messages.lock().unwrap();
        assert!(
            recorded.is_empty(),
            "symmetric declaration ({t}, {s}) must not warn, got: {recorded:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// enumerated_admissible_count: the shared guard both enumerated axes call
// ---------------------------------------------------------------------------

/// Root (stage 0, `|Ω| = 1`) branches structurally to three stage-1 leaves
/// (each `|Ω| = 1`): a single-predecessor tree with no within-node opening and
/// no recombination, whose derived scenario count is the leaf count,
/// `K = 3` — the shape both `resolve_enumerated_training_count` and
/// `resolve_enumerated_simulation_count` must admit under the open derived-≥-1
/// census gate.
fn terminal_fan_tree_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)].into(),
        vec![ng_node(0, 1), ng_node(1, 1), ng_node(1, 1), ng_node(1, 1)].into(),
        vec![
            vec![ng_edge(1), ng_edge(2), ng_edge(3)],
            vec![],
            vec![],
            vec![],
        ]
        .into(),
        1,
        vec![super::node_graph::StageIdx(0)],
    )
}

/// A `K = 3` branching tree is admitted for TRAINING through the shared
/// guard.
#[test]
fn resolve_enumerated_training_count_admits_branching_tree() {
    let ng = terminal_fan_tree_node_graph();
    assert_eq!(super::resolve_enumerated_training_count(&ng).unwrap(), 3);
}

/// The SAME `K = 3` branching tree is admitted for SIMULATION — the
/// derived-≥-1 census gate is open, so a non-degenerate leaf-path count
/// resolves rather than rejects.
#[test]
fn resolve_enumerated_simulation_count_admits_branching_tree() {
    let ng = terminal_fan_tree_node_graph();
    assert_eq!(super::resolve_enumerated_simulation_count(&ng).unwrap(), 3);
}

/// A `K^T` overflow propagates unchanged from `enumerated_scenario_count`
/// through the shared guard — the derived count is unrepresentable, never
/// silently admitted.
#[test]
fn resolve_enumerated_simulation_count_propagates_kt_overflow_guard() {
    let ng = overflowing_chain_node_graph();
    match super::resolve_enumerated_simulation_count(&ng) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("overflow"), "names the overflow: {msg}");
        }
        other => panic!("expected an overflow Validation error, got {other:?}"),
    }
}

/// A 2-node chain whose root carries `|Ω| = 2` (a within-node opening set) and
/// a singleton-opening leaf: no recombination (the root is the sole
/// predecessor of its one child), so `reject_within_node_opening_enumeration`
/// is the guard that fires, not `reject_recombining_node_enumeration`.
fn within_node_multi_opening_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(0), NodeId(1)].into(),
        vec![ng_node(0, 2), ng_node(1, 1)].into(),
        vec![vec![ng_edge(1)], vec![]].into(),
        1,
        vec![super::node_graph::StageIdx(0)],
    )
}

/// A within-node multi-opening node (`|Ω| > 1`) under enumerated SIMULATION is
/// a named `Validation` rejection — the sibling requirement to the
/// recombination guard tested below, both preconditions the exact node-dedup
/// traversal needs.
#[test]
fn resolve_enumerated_simulation_count_rejects_within_node_multi_opening() {
    let ng = within_node_multi_opening_node_graph();
    match super::resolve_enumerated_simulation_count(&ng) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("node id 0"), "names the offending node: {msg}");
            assert!(msg.contains("stage 0"), "names its stage: {msg}");
            assert!(msg.contains("2 openings"), "names the opening count: {msg}");
        }
        other => panic!("expected a within-node-opening Validation error, got {other:?}"),
    }
}

/// Root (stage 0) fans to two stage-1 nodes that both point at one stage-2 leaf
/// (node id 3): that leaf is reached from two distinct parents, so its
/// in-degree is 2 — a recombination join. Every node carries a singleton
/// opening set, so the within-node-opening rejection passes and the
/// recombination guard is what fires.
fn recombining_tree_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)].into(),
        vec![ng_node(0, 1), ng_node(1, 1), ng_node(1, 1), ng_node(2, 1)].into(),
        vec![
            vec![ng_edge(1), ng_edge(2)],
            vec![ng_edge(3)],
            vec![ng_edge(3)],
            vec![],
        ]
        .into(),
        1,
        vec![super::node_graph::StageIdx(0)],
    )
}

/// A recombining node (in-degree ≥ 2) under enumerated TRAINING is a named
/// `Validation` rejection — the release-active guard that stands in for
/// `build_parent_map`'s single-predecessor `debug_assert`, so the enumerated
/// engine never reconstructs a multi-parent node's incoming state from one
/// arbitrary parent.
#[test]
fn resolve_enumerated_training_count_rejects_recombining_node() {
    let ng = recombining_tree_node_graph();

    // Confirm the fixture genuinely recombines before asserting: node id 3 must
    // be reached by two distinct parents, or the rejection assertion is vacuous.
    let leaf_in_degree = ng
        .successors
        .iter()
        .flatten()
        .filter(|s| s.child == NodePos(3))
        .count();
    assert_eq!(leaf_in_degree, 2, "fixture must recombine at node id 3");

    match super::resolve_enumerated_training_count(&ng) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("node id 3"), "names the offending node: {msg}");
            assert!(msg.contains("stage 2"), "names its stage: {msg}");
            assert!(
                msg.contains("recombination"),
                "names the recombination cause: {msg}"
            );
        }
        other => panic!("expected a recombination Validation error, got {other:?}"),
    }
}

/// The SAME recombining graph is rejected under enumerated SIMULATION too —
/// the guard is shared (`enumerated_admissible_count`), so the two axes
/// cannot admit different graph shapes.
#[test]
fn resolve_enumerated_simulation_count_rejects_recombining_node() {
    let ng = recombining_tree_node_graph();
    match super::resolve_enumerated_simulation_count(&ng) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("node id 3"), "names the offending node: {msg}");
            assert!(msg.contains("stage 2"), "names its stage: {msg}");
            assert!(
                msg.contains("recombination"),
                "names the recombination cause: {msg}"
            );
        }
        other => panic!("expected a recombination Validation error, got {other:?}"),
    }
}

/// The SAME recombining graph is admitted by the sampled forward's setup-time
/// consumer (`pool_cut_stride`): sampled carries per-trajectory state and
/// needs no single-predecessor assumption, so the recombination guard is
/// enumerated-only.
#[test]
fn sampled_admits_the_recombining_node_graph() {
    let ng = recombining_tree_node_graph();
    let bound = ng.pool_cut_stride(8);
    assert_eq!(
        bound.len(),
        ng.n_pools,
        "the sampled visit-bound path consumes the recombining graph without rejection"
    );
}

// ---------------------------------------------------------------------------
// reject_scenario_id_under_sampled_selection: the footgun-close guard
// ---------------------------------------------------------------------------

/// A runtime node whose `openings.source` is `External` with scenario column
/// `offset` — the shape a declared node `scenario_id` produces.
fn ng_external_node(stage: usize, offset: usize) -> super::NodeRuntime {
    super::NodeRuntime {
        stage: super::node_graph::StageIdx(stage),
        pool_id: 0,
        openings: super::NodeOpenings {
            source: super::OpeningSource::External,
            offset,
            len: 1,
            q: 1.0,
        },
    }
}

/// Root (stage 0, Generated, node id 7) → child (stage 1, External scenario
/// column 2, node id 9): the child's `scenario_id` surfaces as an `External`
/// opening, the shape the sampled-selection guard rejects.
fn external_pointer_node_graph() -> super::NodeGraph {
    super::NodeGraph::new(
        vec![NodeId(7), NodeId(9)].into(),
        vec![ng_node(0, 3), ng_external_node(1, 2)].into(),
        vec![vec![ng_edge(1)], vec![]].into(),
        2,
        vec![
            super::node_graph::StageIdx(0),
            super::node_graph::StageIdx(1),
        ],
    )
}

/// A node carrying a scenario pointer (`External` opening) under sampled forward
/// selection is a named `Validation` rejection — closing the footgun where a
/// `scenario_id` under sampled would be validated at load and silently ignored
/// at solve.
#[test]
fn scenario_id_under_sampled_selection_is_rejected_naming_node_and_stage() {
    let ng = external_pointer_node_graph();

    // Confirm the fixture genuinely carries an external pointer before asserting.
    assert!(
        ng.nodes
            .iter()
            .any(|n| n.openings.source == super::OpeningSource::External),
        "fixture must carry an external-bound node"
    );

    match super::reject_scenario_id_under_sampled_selection(&ng, false) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("node 9"), "names the offending node: {msg}");
            assert!(msg.contains("stage 1"), "names its stage: {msg}");
            assert!(
                msg.contains("enumerated selection"),
                "names the admitting condition: {msg}"
            );
        }
        other => panic!("expected a sampled-selection Validation error, got {other:?}"),
    }
}

/// The SAME external-pointer graph is admitted under enumerated selection — the
/// pointer is legal there (its count resolution is a separate concern).
#[test]
fn scenario_id_under_enumerated_selection_is_admitted() {
    let ng = external_pointer_node_graph();
    super::reject_scenario_id_under_sampled_selection(&ng, true)
        .expect("enumerated selection admits a node scenario_id");
}

// ---------------------------------------------------------------------------
// reject_insample_class_under_external_nodes: the unsupported-mixed-config guard
// ---------------------------------------------------------------------------

/// A non-empty in-sample class alongside an external-column node graph is a named
/// `Validation` rejection: the in-sample class would sample a wrong opening at the
/// external column offset, so the mixed config is refused at setup rather than
/// silently mis-sampled.
#[test]
fn insample_class_under_external_nodes_is_rejected_naming_class() {
    let ng = external_pointer_node_graph();

    // Confirm the fixture genuinely carries an external-column node before asserting.
    assert!(
        ng.nodes
            .iter()
            .any(|n| n.openings.source == super::OpeningSource::External),
        "fixture must carry an external-column node"
    );

    match super::reject_insample_class_under_external_nodes(
        &ng,
        (Some(SamplingScheme::External), 1),
        (Some(SamplingScheme::InSample), 1),
        (Some(SamplingScheme::InSample), 0),
    ) {
        Err(SddpError::Validation(msg)) => {
            assert!(msg.contains("load"), "names the offending class: {msg}");
            assert!(
                msg.contains("external"),
                "names the admitting condition: {msg}"
            );
        }
        other => panic!("expected a mixed-config Validation error, got {other:?}"),
    }
}

/// The all-external config whose only in-sample class is zero-entity (the
/// degenerate NCS an all-external study still carries) is admitted — a class that
/// draws nothing never trips the guard.
#[test]
fn all_external_with_empty_insample_ncs_is_admitted() {
    let ng = external_pointer_node_graph();
    super::reject_insample_class_under_external_nodes(
        &ng,
        (Some(SamplingScheme::External), 1),
        (Some(SamplingScheme::External), 1),
        (Some(SamplingScheme::InSample), 0),
    )
    .expect("all-external with an empty in-sample NCS class is admitted");
}

/// A graph with no external-column node admits non-empty in-sample classes: the
/// guard is gated on external-node presence, so an ordinary generated graph is
/// never touched.
#[test]
fn insample_classes_without_external_nodes_are_admitted() {
    let ng = asymmetric_fan_node_graph();
    assert!(
        ng.nodes
            .iter()
            .all(|n| n.openings.source == super::OpeningSource::Generated),
        "fixture must be all-generated"
    );
    super::reject_insample_class_under_external_nodes(
        &ng,
        (Some(SamplingScheme::InSample), 1),
        (Some(SamplingScheme::InSample), 1),
        (Some(SamplingScheme::InSample), 0),
    )
    .expect("a generated-only graph admits in-sample classes");
}

// ---------------------------------------------------------------------------
// reject_unsupported_combinations_under_lognormal: the lognormal_3p refusals
// ---------------------------------------------------------------------------

const LOGNORMAL_3P_PREFIX: &str =
    "modeling.inflow_residual.distribution = \"lognormal_3p\" does not support ";

fn lognormal_3p_check(
    schemes: (SamplingScheme, Option<SamplingScheme>),
    enumerated: (bool, bool),
    historical_residuals_stage: Option<i32>,
    scenario_id_node: Option<(NodeId, super::StageIdx)>,
) -> Result<(), SddpError> {
    super::reject_unsupported_combinations_under_lognormal(
        InflowResidualDistribution::Lognormal3p,
        true,
        schemes,
        enumerated,
        historical_residuals_stage,
        scenario_id_node,
    )
}

fn refusal_items(result: Result<(), SddpError>) -> String {
    match result {
        Err(SddpError::Validation(msg)) => msg
            .strip_prefix(LOGNORMAL_3P_PREFIX)
            .unwrap_or_else(|| panic!("message lacks the lognormal_3p prefix: {msg}"))
            .to_string(),
        other => panic!("expected a lognormal_3p Validation error, got {other:?}"),
    }
}

#[test]
fn lognormal_3p_refuses_external_and_historical_inflow_schemes() {
    use SamplingScheme::{External, Historical, InSample, OutOfSample};
    let items = |schemes| refusal_items(lognormal_3p_check(schemes, (false, false), None, None));

    assert_eq!(
        items((External, None)),
        "training.scenario_source.inflow.scheme = \"external\""
    );
    assert_eq!(
        items((Historical, None)),
        "training.scenario_source.inflow.scheme = \"historical\""
    );
    assert_eq!(
        items((InSample, Some(External))),
        "simulation.scenario_source.inflow.scheme = \"external\""
    );
    assert_eq!(
        items((OutOfSample, Some(Historical))),
        "simulation.scenario_source.inflow.scheme = \"historical\""
    );
    assert_eq!(
        items((External, Some(External))),
        "training.scenario_source.inflow.scheme = \"external\"",
        "a simulation scheme inherited from training is not named"
    );
    assert_eq!(
        items((External, Some(Historical))),
        "training.scenario_source.inflow.scheme = \"external\"; \
         simulation.scenario_source.inflow.scheme = \"historical\""
    );

    for schemes in [
        (InSample, None),
        (OutOfSample, Some(InSample)),
        (InSample, Some(OutOfSample)),
    ] {
        lognormal_3p_check(schemes, (false, false), None, None)
            .expect("in-sample and out-of-sample inflow schemes are admitted");
    }
}

#[test]
fn lognormal_3p_refuses_a_historical_residuals_stage_and_a_scenario_id_node() {
    let in_sample = (SamplingScheme::InSample, None);

    assert_eq!(
        refusal_items(lognormal_3p_check(in_sample, (false, false), Some(3), None)),
        "stages[].sampling_method = \"historical_residuals\" (stage 3)"
    );
    assert_eq!(
        refusal_items(lognormal_3p_check(
            in_sample,
            (false, false),
            None,
            Some((NodeId(9), super::StageIdx(1))),
        )),
        "policy_graph.nodes[].scenario_id (node 9, stage 1)"
    );
}

#[test]
fn lognormal_3p_refuses_enumerated_selection_in_either_phase() {
    let in_sample = (SamplingScheme::InSample, Some(SamplingScheme::InSample));
    let items = |enumerated| refusal_items(lognormal_3p_check(in_sample, enumerated, None, None));

    assert_eq!(
        items((true, false)),
        "training.selection.method = \"enumerated\""
    );
    assert_eq!(
        items((false, true)),
        "simulation.selection.method = \"enumerated\""
    );
    assert_eq!(
        items((true, true)),
        "training.selection.method = \"enumerated\"; \
         simulation.selection.method = \"enumerated\""
    );
}

#[test]
fn lognormal_3p_refuses_every_conflict_in_one_error() {
    let all = lognormal_3p_check(
        (SamplingScheme::External, Some(SamplingScheme::Historical)),
        (true, true),
        Some(0),
        Some((NodeId(9), super::StageIdx(1))),
    );
    assert_eq!(
        refusal_items(all),
        "policy_graph.nodes[].scenario_id (node 9, stage 1); \
         training.scenario_source.inflow.scheme = \"external\"; \
         simulation.scenario_source.inflow.scheme = \"historical\"; \
         stages[].sampling_method = \"historical_residuals\" (stage 0); \
         training.selection.method = \"enumerated\"; \
         simulation.selection.method = \"enumerated\""
    );

    let four = lognormal_3p_check(
        (SamplingScheme::External, Some(SamplingScheme::External)),
        (false, true),
        Some(2),
        Some((NodeId(4), super::StageIdx(2))),
    );
    assert_eq!(
        refusal_items(four),
        "policy_graph.nodes[].scenario_id (node 4, stage 2); \
         training.scenario_source.inflow.scheme = \"external\"; \
         stages[].sampling_method = \"historical_residuals\" (stage 2); \
         simulation.selection.method = \"enumerated\""
    );
}

#[test]
fn lognormal_3p_refuses_nothing_under_normal_or_without_a_par_model() {
    let conflicts = (
        (SamplingScheme::External, Some(SamplingScheme::Historical)),
        (true, true),
        Some(0),
        Some((NodeId(9), super::StageIdx(1))),
    );
    for (distribution, has_par_model) in [
        (InflowResidualDistribution::Normal, true),
        (InflowResidualDistribution::Normal, false),
        (InflowResidualDistribution::Lognormal3p, false),
    ] {
        super::reject_unsupported_combinations_under_lognormal(
            distribution,
            has_par_model,
            conflicts.0,
            conflicts.1,
            conflicts.2,
            conflicts.3,
        )
        .unwrap_or_else(|e| {
            panic!("{distribution:?} with has_par_model = {has_par_model} refused: {e:?}")
        });
    }
}

/// Documented exhaustive-destructure guard (a compile-fail proxy; trybuild is
/// not wired in this workspace). `is_effective_non_expectation` destructures
/// `RiskMeasure` and `rule_is_gap` destructures `StoppingRule` with every field
/// and variant named — no `..` on the gated variants, no `_ =>` arm — so adding
/// a field to `RiskMeasure::CVaR` / `StoppingRule::Gap`, or a new variant to
/// either enum, fails to compile until it is dispositioned in those matches.
/// This test exercises every current arm so the totality is executed, not only
/// asserted in prose.
#[test]
fn admission_gate_predicates_destructure_exhaustively() {
    use crate::risk_measure::RiskMeasure;
    use crate::stopping_rule::StoppingRule;

    assert!(!super::is_effective_non_expectation(
        &RiskMeasure::Expectation
    ));
    assert!(!super::is_effective_non_expectation(&RiskMeasure::CVaR {
        alpha: 0.1,
        lambda: 0.0,
    }));
    assert!(super::is_effective_non_expectation(&RiskMeasure::CVaR {
        alpha: 0.1,
        lambda: 0.5,
    }));

    assert!(super::rule_is_gap(&StoppingRule::Gap {
        tolerance: Some(1.0),
        relative_tolerance: None,
    }));
    assert!(!super::rule_is_gap(&StoppingRule::IterationLimit {
        limit: 1
    }));
    assert!(!super::rule_is_gap(&StoppingRule::TimeLimit {
        seconds: 1.0
    }));
    assert!(!super::rule_is_gap(&StoppingRule::BoundStalling {
        tolerance: 0.1,
        iterations: 1,
    }));
}

// ---------------------------------------------------------------------------
// Travel-time bucket seed (`build_initial_transit_bucket_state`)
// ---------------------------------------------------------------------------

fn bucket_seed_hydro(id: i32, downstream_id: Option<i32>, travel_time_hours: Option<f64>) -> Hydro {
    builders::make_hydro(
        EntityId(id),
        HydroSpec {
            name: format!("H{id}"),
            downstream_id: downstream_id.map(EntityId),
            travel_time_hours,
            max_storage_hm3: 100.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 100.0,
            bus_id: EntityId(1),
            penalties: HydroPenalties::uniform(0.0),
            ..HydroSpec::default()
        },
    )
}

/// `n` study stages (`id = 0..n`), each carrying a single `hours`-long block,
/// all anchored at `start_0 = 2024-01-01`.
/// One whole calendar day per stage, independent of `hours`: `NaiveDate` has
/// no sub-day resolution, and `StageCalendar::hour_window_shares` (the seed's
/// resolver) reads only each `Stage`'s `duration_hours`, never its calendar
/// dates — the nominal one-day-per-stage span exists solely to satisfy
/// `StageCalendar::new`'s chronological-ordering precondition.
fn bucket_seed_study_stages(n: i32, hours: f64) -> Vec<Stage> {
    (0..n)
        .map(|id| {
            let start_date = test_support::ymd(2024, 1, 1) + Duration::days(i64::from(id));
            let end_date = start_date + Duration::days(1);
            builders::make_stage(
                usize::try_from(id).unwrap_or(0),
                StageSpec {
                    start_date,
                    end_date,
                    blocks: vec![Block {
                        index: 0,
                        name: "FLAT".to_string(),
                        duration_hours: hours,
                    }],
                    ..StageSpec::default()
                },
            )
        })
        .collect()
}

fn bucket_seed_build_system(
    hydros: Vec<Hydro>,
    stages: Vec<Stage>,
    past_defluences: Vec<HydroPastDefluence>,
) -> novomodelo_core::System {
    let bus = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 500.0,
            }],
            ..BusSpec::default()
        },
    );
    SystemBuilder::new()
        .buses(vec![bus])
        .hydros(hydros)
        .stages(stages)
        .initial_conditions(InitialConditions {
            past_defluences,
            ..InitialConditions::default()
        })
        .build()
        .expect("valid system")
}

fn bucket_seed_water_topology(system: &System) -> crate::bucket_topology::TransitBucketTopology {
    let basis = WaterDeliveryBasis::of(system);
    let calendar = DeliveryCalendar::water(system, basis);
    crate::bucket_topology::build_transit_bucket_topology(system, &calendar, basis, false)
}

/// `start_0 = 2024-01-01`. A single `past_defluences` window ending
/// `start_0_minus_hours` before `start_0` and spanning `width_hours`, at rate
/// `value` m³/s.
fn bucket_seed_defluence_window(
    hydro_id: i32,
    start_0_minus_hours: f64,
    width_hours: f64,
    value: f64,
) -> HydroPastDefluence {
    let start_0 = test_support::ymd(2024, 1, 1);
    let end_date = start_0 - Duration::hours(start_0_minus_hours as i64);
    let start_date = end_date - Duration::hours(width_hours as i64);
    HydroPastDefluence {
        hydro_id: EntityId(hydro_id),
        start_date,
        end_date,
        value_m3s: value,
    }
}

/// Single arc, `k = [1/2, 1/2]`, one window `[start_0 − 24h, start_0)` at
/// 100 m³/s ⇒ `b_1 = k_1 · D = 1/2 · D` (`D` the width-scaled volume,
/// mirroring how an in-study release is already volume-scaled by `τ`).
#[test]
fn test_single_arc_unroll_seeds_k1_share_of_window_volume() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream = bucket_seed_hydro(2, Some(1), Some(24.0));
    let system = bucket_seed_build_system(
        vec![downstream, upstream],
        bucket_seed_study_stages(4, 12.0),
        vec![bucket_seed_defluence_window(2, 0.0, 24.0, 100.0)],
    );

    let topology = bucket_seed_water_topology(&system);
    let state = crate::test_support::bucket_seed_state(&system, &topology);
    assert_eq!(
        state
            .transit_bucket_plants()
            .map(|(_, r)| r.len())
            .collect::<Vec<_>>(),
        vec![2],
        "sanity: 2-bucket depth"
    );

    let seed = super::build_initial_transit_bucket_state(&system, &topology, &state);
    assert_eq!(seed.len(), topology.n_buckets());

    let volume = 24.0 * M3S_TO_HM3 * 100.0;
    assert!(
        (seed[0] - 0.5 * volume).abs() < 1e-9,
        "b_1 must equal 1/2 * volume, got {} vs expected {}",
        seed[0],
        0.5 * volume
    );
}

/// A mid-horizon upstream entrant (`entry_stage_id`
/// mid-study) supplies a zero-valued `past_defluences` window -- the
/// physically correct value, since the plant did not exist pre-study --
/// and every stage-0 bucket the arc feeds comes out zero.
/// [`super::build_initial_transit_bucket_state`] never reads `entry_stage_id`;
/// conservation is forced by the input data, not a code branch.
#[test]
fn test_mid_horizon_entrant_zero_history_zero_seeds_stage_0_transit_buckets() {
    let downstream = bucket_seed_hydro(1, None, None);
    let mut upstream = bucket_seed_hydro(2, Some(1), Some(24.0));
    upstream.entry_stage_id = Some(2);
    let system = bucket_seed_build_system(
        vec![downstream, upstream],
        bucket_seed_study_stages(4, 12.0),
        vec![bucket_seed_defluence_window(2, 0.0, 24.0, 0.0)],
    );

    let topology = bucket_seed_water_topology(&system);
    let state = crate::test_support::bucket_seed_state(&system, &topology);
    assert_eq!(
        state
            .transit_bucket_plants()
            .map(|(_, r)| r.len())
            .collect::<Vec<_>>(),
        vec![2],
        "sanity: 2-bucket depth"
    );

    let seed = super::build_initial_transit_bucket_state(&system, &topology, &state);

    assert!(
        seed.iter().all(|&v| v.abs() < 1e-9),
        "a mid-horizon entrant's zero-valued pre-study history must zero-seed \
         every stage-0 bucket, got {seed:?}"
    );
}

/// Confluence: two upstreams with different `t_v` feeding one downstream
/// plant sum their unrolled shares into the SAME per-plant bucket block.
#[test]
fn test_confluence_aggregates_two_upstreams_into_shared_transit_buckets() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream_a = bucket_seed_hydro(2, Some(1), Some(24.0));
    let upstream_b = bucket_seed_hydro(3, Some(1), Some(12.0));
    let system = bucket_seed_build_system(
        vec![downstream, upstream_a, upstream_b],
        bucket_seed_study_stages(4, 12.0),
        vec![
            bucket_seed_defluence_window(2, 0.0, 24.0, 100.0),
            bucket_seed_defluence_window(3, 0.0, 24.0, 50.0),
        ],
    );

    let topology = bucket_seed_water_topology(&system);
    let state = crate::test_support::bucket_seed_state(&system, &topology);
    assert_eq!(
        state
            .transit_bucket_plants()
            .map(|(_, r)| r.len())
            .collect::<Vec<_>>(),
        vec![2],
        "sanity: 2-bucket depth"
    );

    let seed = super::build_initial_transit_bucket_state(&system, &topology, &state);

    let vol_a = 24.0 * M3S_TO_HM3 * 100.0;
    let vol_b = 24.0 * M3S_TO_HM3 * 50.0;
    let expected_b1 = 0.5 * vol_a + 0.5 * vol_b;
    let expected_b2 = 0.5 * vol_a;

    assert!(
        (seed[0] - expected_b1).abs() < 1e-9,
        "b_1 must sum both arcs' shares, got {} vs expected {expected_b1}",
        seed[0]
    );
    assert!(
        (seed[1] - expected_b2).abs() < 1e-9,
        "b_2 must carry only the deeper arc's share, got {} vs expected {expected_b2}",
        seed[1]
    );
}

/// Declaration-order invariance: swapping the hydro input order must not
/// change the seed (canonical sort in `SystemBuilder::build` plus the
/// canonical-index-driven aggregation loop).
#[test]
fn test_seed_is_declaration_order_invariant() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream_a = bucket_seed_hydro(2, Some(1), Some(24.0));
    let upstream_b = bucket_seed_hydro(3, Some(1), Some(12.0));
    let defluences = vec![
        bucket_seed_defluence_window(2, 0.0, 24.0, 100.0),
        bucket_seed_defluence_window(3, 0.0, 24.0, 50.0),
    ];

    let system_a = bucket_seed_build_system(
        vec![downstream.clone(), upstream_a.clone(), upstream_b.clone()],
        bucket_seed_study_stages(4, 12.0),
        defluences.clone(),
    );
    let system_b = bucket_seed_build_system(
        vec![upstream_b, upstream_a, downstream],
        bucket_seed_study_stages(4, 12.0),
        defluences,
    );

    let topology_a = bucket_seed_water_topology(&system_a);
    let topology_b = bucket_seed_water_topology(&system_b);
    let state_a = crate::test_support::bucket_seed_state(&system_a, &topology_a);
    let state_b = crate::test_support::bucket_seed_state(&system_b, &topology_b);
    let seed_a = super::build_initial_transit_bucket_state(&system_a, &topology_a, &state_a);
    let seed_b = super::build_initial_transit_bucket_state(&system_b, &topology_b, &state_b);

    assert_eq!(
        seed_a, seed_b,
        "seed must be bit-identical across input order"
    );
}

/// `seed.len() == B` for every declared topology, including when no arc
/// is declared at all (`B == 0`).
#[test]
fn test_seed_len_matches_n_buckets() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream = bucket_seed_hydro(2, Some(1), Some(24.0));
    let system = bucket_seed_build_system(
        vec![downstream, upstream],
        bucket_seed_study_stages(4, 12.0),
        vec![bucket_seed_defluence_window(2, 0.0, 24.0, 100.0)],
    );
    let topology = bucket_seed_water_topology(&system);
    let state = crate::test_support::bucket_seed_state(&system, &topology);
    let seed = super::build_initial_transit_bucket_state(&system, &topology, &state);
    assert_eq!(seed.len(), topology.n_buckets());

    let no_arc_downstream = bucket_seed_hydro(1, None, None);
    let no_arc_system = bucket_seed_build_system(
        vec![no_arc_downstream],
        bucket_seed_study_stages(3, 24.0),
        vec![],
    );
    let no_arc_topology = bucket_seed_water_topology(&no_arc_system);
    assert_eq!(no_arc_topology.n_buckets(), 0);
    let no_arc_state = crate::test_support::bucket_seed_state(&no_arc_system, &no_arc_topology);
    let no_arc_seed =
        super::build_initial_transit_bucket_state(&no_arc_system, &no_arc_topology, &no_arc_state);
    assert_eq!(no_arc_seed.len(), 0);
}

/// Two gapped (non-contiguous) windows for the same 72h arc land in
/// DISJOINT bucket pairs: the recent window `[start_0 − 24h, start_0)`
/// arrives at buckets 4-5 (`k = [0, 0, 0, 0, 1/2, 1/2]`), the older
/// window `[start_0 − 72h, start_0 − 48h)` arrives at buckets 0-1
/// (`k = [1/2, 1/2]`) -- a genuine 24h gap (`[start_0 − 48h,
/// start_0 − 24h)`) separates the two release windows. Because the
/// windows land in disjoint buckets, dropping the older one (the bug a
/// `.find()` in place of `.filter()` would introduce) zeroes buckets 0-1
/// and fails the assertion below.
#[test]
fn test_gapped_windows_contribute_additively() {
    let downstream = bucket_seed_hydro(1, None, None);
    let upstream = bucket_seed_hydro(2, Some(1), Some(72.0));
    let system = bucket_seed_build_system(
        vec![downstream, upstream],
        bucket_seed_study_stages(6, 12.0),
        vec![
            bucket_seed_defluence_window(2, 0.0, 24.0, 100.0),
            bucket_seed_defluence_window(2, 48.0, 24.0, 40.0),
        ],
    );

    let topology = bucket_seed_water_topology(&system);
    let state = crate::test_support::bucket_seed_state(&system, &topology);
    let seed = super::build_initial_transit_bucket_state(&system, &topology, &state);

    let vol_recent = 24.0 * M3S_TO_HM3 * 100.0;
    let vol_older = 24.0 * M3S_TO_HM3 * 40.0;
    let study_stages: Vec<Stage> = system
        .stages()
        .iter()
        .filter(|s| s.id >= 0)
        .cloned()
        .collect();
    let calendar = StageCalendar::new(&study_stages);
    let k_recent = calendar.hour_window_shares(72.0, 0.0, 24.0);
    let k_older = calendar.hour_window_shares(72.0, 48.0, 24.0);

    let mut expected = vec![0.0_f64; topology.n_buckets()];
    for (d, &k_val) in k_recent.iter().enumerate() {
        expected[d] += k_val * vol_recent;
    }
    for (d, &k_val) in k_older.iter().enumerate() {
        expected[d] += k_val * vol_older;
    }

    assert_eq!(seed.len(), expected.len());
    for (idx, (&got, &want)) in seed.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-9,
            "bucket {idx}: gapped windows must contribute additively, got {got} vs expected {want}"
        );
    }
}

// ── resolve_state_and_topology: declared water calendar coverage ────────────

const SHORT_POST_STUDY_HOURS: [f64; 2] = [168.0, 167.0];

fn post_study_stage_hours(hours: &[f64]) -> Vec<PostStudyStage> {
    hours
        .iter()
        .zip(0_i64..)
        .map(|(&duration_hours, week)| PostStudyStage {
            start_date: test_support::ymd(2024, 1, 5) + Duration::weeks(week),
            duration_hours,
        })
        .collect()
}

/// Hydro 2 declares a 336 h arc into hydro 1. The water calendar is
/// `declared_water_hours` when given; otherwise the deck carries no post-study
/// input and the water calendar is the padded study calendar.
fn system_with_water_arc(declared_water_hours: Option<&[f64]>) -> System {
    SystemBuilder::new()
        .buses(vec![builders::make_bus(
            EntityId(1),
            BusSpec {
                name: "B1".to_string(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                ..BusSpec::default()
            },
        )])
        .hydros(vec![
            bucket_seed_hydro(1, None, None),
            bucket_seed_hydro(2, Some(1), Some(336.0)),
        ])
        .stages(bucket_seed_study_stages(4, 168.0))
        .post_study_stages(declared_water_hours.map(|hours| PostStudyStages {
            thermal_stages: Vec::new(),
            thermal_bounds: Vec::new(),
            water_bucket_stages: WaterBucketStages::Declared(post_study_stage_hours(hours)),
        }))
        .build()
        .expect("valid system")
}

fn resolve_water_arc_system(system: &System) -> Result<(), SddpError> {
    let basis = WaterDeliveryBasis::of(system);
    super::resolve_state_and_topology(
        system,
        &DeliveryCalendar::thermal(system),
        &DeliveryCalendar::water(system, basis),
        basis,
        &PrecomputedPar::default(),
        None,
        false,
    )
    .map(|_| ())
}

#[test]
fn resolve_state_and_topology_refuses_uncovered_declared_water_calendar() {
    let system = system_with_water_arc(Some(&SHORT_POST_STUDY_HOURS));

    let result = resolve_water_arc_system(&system);
    let Err(SddpError::Validation(msg)) = result else {
        panic!("expected a Validation refusal, got {result:?}");
    };
    assert!(msg.contains("hydro 2 "), "{msg}");
    assert!(msg.contains("336 h"), "{msg}");
    assert!(msg.contains("335 h"), "{msg}");
}

#[test]
fn resolve_state_and_topology_accepts_covering_declared_water_calendar() {
    let system = system_with_water_arc(Some(&[168.0, 168.0]));

    resolve_water_arc_system(&system).expect("a calendar spanning the travel time resolves");
}

#[test]
fn resolve_state_and_topology_pads_a_deck_without_a_declared_water_calendar() {
    let system = system_with_water_arc(None);

    resolve_water_arc_system(&system)
        .expect("a deck without a declared water calendar is padded, not refused");
}

// ── study_horizon_end ───────────────────────────────────────────────────────

/// Given a system whose stages are `[-2, -1, 0, 1, 2]` (pre-study stages carry
/// negative ids) with stage `2` ending `2031-12-01`, `study_horizon_end`
/// returns `Some(2031-12-01)`, ignoring the pre-study stages entirely.
#[test]
fn study_horizon_end_ignores_pre_study_stages() {
    let stage = |id: i32, start: NaiveDate, end: NaiveDate| {
        let mut s = builders::make_stage(
            0,
            StageSpec {
                start_date: start,
                end_date: end,
                blocks: vec![Block {
                    index: 0,
                    name: "S".to_string(),
                    duration_hours: 744.0,
                }],
                ..StageSpec::default()
            },
        );
        s.id = id;
        s
    };
    let stages = vec![
        stage(
            -2,
            test_support::ymd(2030, 9, 1),
            test_support::ymd(2030, 10, 1),
        ),
        stage(
            -1,
            test_support::ymd(2030, 10, 1),
            test_support::ymd(2030, 11, 1),
        ),
        stage(
            0,
            test_support::ymd(2030, 11, 1),
            test_support::ymd(2030, 12, 1),
        ),
        stage(
            1,
            test_support::ymd(2030, 12, 1),
            test_support::ymd(2031, 1, 1),
        ),
        stage(
            2,
            test_support::ymd(2031, 11, 1),
            test_support::ymd(2031, 12, 1),
        ),
    ];

    let system = SystemBuilder::new()
        .stages(stages)
        .build()
        .expect("a stages-only system with no cross-referenced entities is valid");

    assert_eq!(
        study_horizon_end(&system),
        Some(test_support::ymd(2031, 12, 1))
    );
}

// ── Terminal boundary flag: S1 vs S2/S3 formula agreement ───────────────────

/// The bake's active-cut-count classification (S1, `training/session/mod.rs`)
/// and the per-solve `has_prefix_cuts` read (S2/S3, the forward pass and the
/// simulation pipeline) must classify the terminal pool identically, on a
/// plain and on an injected terminal pool, on a chain and on a terminal fan.
#[test]
fn terminal_boundary_flag_formulas_agree_on_chain_and_terminal_fan() {
    fn boundary_record(state_dimension: usize) -> novomodelo_io::OwnedPolicyCutRecord {
        novomodelo_io::OwnedPolicyCutRecord {
            slot_index: 0,
            coefficients: vec![0.0; state_dimension],
            intercept: 100.0,
            is_active: true,
            iteration: 0,
            ..owned_piece_defaults()
        }
    }

    fn check(setup: &StudySetup, min_terminal_nodes: usize, injected: bool) {
        let node_graph = &setup.inputs.node_graph;
        let num_stages = setup.training_ctx().horizon.num_stages();
        let last = super::node_graph::StageIdx(num_stages - 1);
        let terminal_pool_id = node_graph
            .terminal_pool(num_stages)
            .expect("terminal stage carries an alive node");

        let terminal_nodes: Vec<_> = node_graph
            .nodes
            .iter()
            .filter(|n| n.stage == last)
            .collect();
        assert!(
            terminal_nodes.len() >= min_terminal_nodes,
            "expected at least {min_terminal_nodes} terminal-stage node(s), got {}",
            terminal_nodes.len()
        );
        assert!(
            terminal_nodes.iter().all(|n| n.pool_id == terminal_pool_id),
            "every terminal-stage node must share the highest-id pool"
        );

        let s1_pool = (0..node_graph.n_pools)
            .rfind(|&p| node_graph.pool_stage[p] == last)
            .expect("a terminal stage owns at least one pool");
        let s1 = setup.fcf.pools[s1_pool].active_count() > 0;

        let s2s3_node = node_graph
            .any_stage_node(last)
            .expect("terminal stage carries an alive node");
        let s2s3_pool = node_graph.nodes[s2s3_node].pool_id;
        let s2s3 = setup.fcf.pools[s2s3_pool].has_prefix_cuts();

        assert_eq!(s1, s2s3, "the S1 and S2/S3 formulas must agree");
        assert_eq!(
            s1, injected,
            "both formulas must equal whether a boundary record was injected"
        );
    }

    let chain_plain = test_support::oracle_chain_setup(1);
    check(&chain_plain, 1, false);

    let mut chain_injected = test_support::oracle_chain_setup(1);
    let record = boundary_record(chain_injected.fcf.state_dimension);
    crate::inject_boundary_cuts(
        &mut chain_injected,
        &crate::ValidatedBoundaryCuts::from_broadcast_records(vec![record]),
    )
    .unwrap();
    check(&chain_injected, 1, true);

    let fan_plain = test_support::terminal_generated_fan_setup(2, 1);
    check(&fan_plain, 2, false);

    let mut fan_injected = test_support::terminal_generated_fan_setup(2, 1);
    let record = boundary_record(fan_injected.fcf.state_dimension);
    crate::inject_boundary_cuts(
        &mut fan_injected,
        &crate::ValidatedBoundaryCuts::from_broadcast_records(vec![record]),
    )
    .unwrap();
    check(&fan_injected, 2, true);
}

fn lag_transition(accumulate_weight: f64, finalize_period: bool) -> StageLagTransition {
    StageLagTransition {
        accumulate_weight,
        spillover_weight: 0.0,
        finalize_period,
        accumulate_downstream: false,
        downstream_accumulate_weight: 0.0,
        downstream_spillover_weight: 0.0,
        downstream_finalize: false,
        rebuild_from_downstream: false,
    }
}

fn ring_closing_transition() -> StageLagTransition {
    StageLagTransition {
        accumulate_downstream: true,
        downstream_accumulate_weight: 1.0,
        downstream_finalize: true,
        ..lag_transition(0.5, false)
    }
}

fn rebuild_transition(finalize_period: bool) -> StageLagTransition {
    StageLagTransition {
        rebuild_from_downstream: true,
        ..lag_transition(0.5, finalize_period)
    }
}

fn lag_seed(weight: &[f64], accum: &[f64]) -> DerivedInflowSeeds {
    DerivedInflowSeeds {
        lag_values: vec![0.0; weight.len()],
        accum: accum.to_vec(),
        weight: weight.to_vec(),
        ..DerivedInflowSeeds::zero(weight.len(), 1)
    }
}

/// Hand-derived from the kernel's update order over two hydros seeded at weights `[0.0, 0.5]`:
/// every hydro must sit at a zero weight for a closing stage to stay shifted, `49·(1/49)` is
/// not 1.0, a rebuild stage over a filled ring is shifted whatever else it does, the rebuild
/// leaves the primary weight alone, a rebuild over an empty ring does nothing, and a seeded
/// accumulator keeps a zero-weight closing stage off the shifted point until a period finalizes.
#[test]
fn lag_point_modes_follow_the_kernel_order() {
    let transitions = [
        lag_transition(1.0, true),
        lag_transition(1.0, true),
        lag_transition(0.25, false),
        lag_transition(0.25, true),
        lag_transition(49.0, true),
        ring_closing_transition(),
        rebuild_transition(true),
        lag_transition(0.5, true),
        rebuild_transition(false),
        lag_transition(0.5, true),
    ];
    let stage_ids: Vec<i32> = (0..10).collect();

    let classes = classify_lag_points(
        &stage_ids,
        &transitions,
        1,
        &lag_seed(&[0.0, 0.5], &[0.0; 2]),
    );

    let modes: Vec<LagPointMode> = classes.iter().map(LagPointRule::mode).collect();
    assert_eq!(
        modes,
        [
            LagPointMode::Closing,
            LagPointMode::Shifted,
            LagPointMode::Carry,
            LagPointMode::Closing,
            LagPointMode::Closing,
            LagPointMode::Carry,
            LagPointMode::Shifted,
            LagPointMode::Closing,
            LagPointMode::Carry,
            LagPointMode::Closing,
        ]
    );
    for class in classes
        .iter()
        .filter(|class| class.mode() != LagPointMode::Closing)
    {
        assert!(class.closing().is_none());
    }
    let closing = |stage: usize| classes[stage].closing().unwrap();

    let seeded_half = 1.0 / 1.5;
    assert_eq!(closing(0).incoming_weight(), [0.0, 0.5]);
    assert_eq!(closing(0).inverse_weight(), [1.0, seeded_half]);
    assert_eq!(closing(0).share(), [1.0, seeded_half]);

    assert_eq!(closing(3).incoming_weight(), [0.25, 0.25]);
    assert_eq!(closing(3).inverse_weight(), [2.0, 2.0]);
    assert_eq!(closing(3).share(), [0.5, 0.5]);

    let inverse_of_49 = 1.0 / 49.0;
    assert_eq!(closing(4).inverse_weight(), [inverse_of_49; 2]);
    assert_eq!(closing(4).share(), [49.0 * inverse_of_49; 2]);

    assert_eq!(closing(7).incoming_weight(), [1.0, 1.0]);
    assert_eq!(closing(7).share(), [0.5 * seeded_half; 2]);
    assert_eq!(closing(9).incoming_weight(), [0.5, 0.5]);
    assert_eq!(closing(9).share(), [0.5, 0.5]);

    let seeded_accumulator = classify_lag_points(
        &[0, 1],
        &[lag_transition(1.0, true), lag_transition(1.0, true)],
        0,
        &lag_seed(&[0.0], &[3.0]),
    );
    assert_eq!(seeded_accumulator[0].mode(), LagPointMode::Closing);
    assert_eq!(seeded_accumulator[0].closing().unwrap().share(), [1.0]);
    assert_eq!(seeded_accumulator[1].mode(), LagPointMode::Shifted);
}

#[test]
fn lag_point_mode_of_a_rebuild_stage_warns_once_naming_the_stage() {
    let transitions = [
        lag_transition(1.0, true),
        ring_closing_transition(),
        rebuild_transition(true),
        lag_transition(1.0, true),
    ];

    let (subscriber, messages) = WarnRecorder::new();
    tracing::subscriber::with_default(subscriber, || {
        classify_lag_points(&[5, 6, 7, 8], &transitions, 1, &lag_seed(&[0.0], &[0.0]));
    });

    let recorded = messages.lock().unwrap();
    assert_eq!(recorded.len(), 1, "got: {recorded:?}");
    assert!(recorded[0].contains("stage 7"), "got: {}", recorded[0]);
}

#[test]
fn bucket_arrival_dates_stage_t_plus_lag() {
    let extended = [10, 20, 30, 40];

    assert_eq!(bucket_arrival(&extended, 1, 2), Some(40));
    assert_eq!(bucket_arrival(&extended, 2, 2), None);
}

#[test]
fn stage_interval_end_is_exclusive() {
    let stage = builders::make_stage(
        0,
        StageSpec {
            start_date: test_support::ymd(2024, 7, 1),
            end_date: test_support::ymd(2024, 8, 1),
            ..StageSpec::default()
        },
    );

    assert_eq!(
        stage_interval(&stage),
        StageInterval {
            start: test_support::ymd(2024, 7, 1),
            end: test_support::ymd(2024, 8, 1),
        }
    );
}

#[test]
fn extended_delivery_dates_carry_exact_stage_interval() {
    let system = SystemBuilder::new()
        .buses(vec![builders::make_bus(
            EntityId(1),
            BusSpec {
                name: "B1".to_string(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                ..BusSpec::default()
            },
        )])
        .hydros(vec![bucket_seed_hydro(1, None, None)])
        .stages(bucket_seed_study_stages(2, 744.0))
        .post_study_stages(Some(PostStudyStages {
            thermal_stages: vec![PostStudyStage {
                start_date: test_support::ymd(2024, 7, 15),
                duration_hours: 744.0,
            }],
            thermal_bounds: Vec::new(),
            water_bucket_stages: WaterBucketStages::Declared(Vec::new()),
        }))
        .build()
        .expect("valid system");

    let dates = build_extended_delivery_dates(&system, &DeliveryCalendar::thermal(&system));

    assert_eq!(
        dates,
        [
            StageInterval {
                start: test_support::ymd(2024, 1, 1),
                end: test_support::ymd(2024, 1, 2),
            },
            StageInterval {
                start: test_support::ymd(2024, 1, 2),
                end: test_support::ymd(2024, 1, 3),
            },
            StageInterval {
                start: test_support::ymd(2024, 7, 15),
                end: test_support::ymd(2024, 8, 15),
            },
        ]
    );
}

fn monthly_arrival_system(post_study: Option<PostStudyStages>) -> System {
    let stages = [(1, 2), (2, 3)]
        .into_iter()
        .enumerate()
        .map(|(id, (from, to))| {
            builders::make_stage(
                id,
                StageSpec {
                    start_date: test_support::ymd(2024, from, 1),
                    end_date: test_support::ymd(2024, to, 1),
                    ..StageSpec::default()
                },
            )
        })
        .collect();
    SystemBuilder::new()
        .buses(vec![builders::make_bus(
            EntityId(1),
            BusSpec {
                name: "B1".to_string(),
                deficit_segments: vec![DeficitSegment {
                    depth_mw: None,
                    cost_per_mwh: 500.0,
                }],
                ..BusSpec::default()
            },
        )])
        .hydros(vec![bucket_seed_hydro(1, None, None)])
        .stages(stages)
        .post_study_stages(post_study)
        .build()
        .expect("valid system")
}

fn month_interval(from_month: u32, to_month: u32) -> StageInterval {
    StageInterval {
        start: test_support::ymd(2024, from_month, 1),
        end: test_support::ymd(2024, to_month, 1),
    }
}

#[test]
fn arrival_dates_follow_the_declared_water_calendar() {
    let system = monthly_arrival_system(Some(PostStudyStages {
        thermal_stages: vec![PostStudyStage {
            start_date: test_support::ymd(2024, 3, 5),
            duration_hours: 720.0,
        }],
        thermal_bounds: Vec::new(),
        water_bucket_stages: WaterBucketStages::Declared(vec![PostStudyStage {
            start_date: test_support::ymd(2024, 3, 1),
            duration_hours: 744.0,
        }]),
    }));

    assert_eq!(
        build_extended_arrival_dates(&system),
        [
            month_interval(1, 2),
            month_interval(2, 3),
            month_interval(3, 4)
        ]
    );
}

#[test]
fn padded_basis_arrival_dates_use_unpadded_calendar() {
    let system = monthly_arrival_system(None);

    assert_eq!(
        build_extended_arrival_dates(&system),
        [month_interval(1, 2), month_interval(2, 3)]
    );
}
