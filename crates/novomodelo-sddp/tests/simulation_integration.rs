//! End-to-end integration test for the train + simulate + write cycle.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines
)]
// `..Default::default()` in the make_* Spec calls is the intentional future-field
// seam from `common::builders` — a no-op today, not dead code.
#![allow(clippy::needless_update)]

use novomodelo_io::config::{
    InflowResidualDistribution, SimulationSelection, StoppingRuleConfig, TrainingSelection,
};
use novomodelo_io::test_support::{producer_block_defaults, stage_cuts_payload_defaults};
use novomodelo_sddp::scenario_result_channel;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::mpsc;

use chrono::NaiveDate;
use novomodelo_comm::Communicator;
use novomodelo_core::{
    DeficitSegment, EntityId, SystemBuilder, TrainingEvent,
    entities::bus::Bus,
    scenario::{
        CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile, LoadModel,
        SamplingScheme,
    },
    temporal::{
        Block, BlockMode, NoiseMethod, ScenarioSourceConfig, Stage, StageRiskConfig,
        StageStateConfig,
    },
};
use novomodelo_solver::{
    ActiveProfile, ActiveSolver, Basis, RowBatch, SolverError, SolverInterface, SolverStatistics,
    StageTemplate,
};
use novomodelo_stochastic::{
    ClassSchemes, OpeningTreeInputs, StochasticContext, build_stochastic_context,
};

use novomodelo_io::output::simulation_writer::{
    ScenarioWritePayload, SimulationParquetWriter, write_scenario_summary,
};
use novomodelo_io::{
    Config, EstimationConfig, MetadataSimulationSolveStats, PolicyCutRecord, PolicyMode,
    STAGE_CUTS_PRICED_STATE_DATE_SENTINEL, SimulationOutput, StageCutsPayload,
    read_policy_checkpoint, write_policy_checkpoint, write_results,
};
use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadKind, LoadedSlotMap};
use novomodelo_sddp::{
    CapturedBasis, LoadedPolicy, Phase, PrepareHydroModelsResult, ResolvedParameters,
    SimulationSummary, SolverProfiles, StoppingMode, StoppingRule, StoppingRuleSet, TrainingConfig,
    aggregate_simulation, build_basis_cache_from_checkpoint, build_training_output,
    config::{CutManagementConfig, EventConfig, LoopConfig},
    context::TrainingContext,
    cut::FutureCostFunction,
    energy_conversion::{EnergyConversion, EnergyConversionSet},
    horizon_mode::HorizonMode,
    indexer::{AnticipatedPlants, CutStateProjection, StateSpace, StudyDimensions},
    inflow_method::InflowNonNegativityMethod,
    lead_time::AnticipatedResolution,
    lp::builder::{PatchBuffer, StageGeometry},
    policy::orchestration::{CheckpointParams, write_checkpoint},
    risk_measure::RiskMeasure,
    setup::{
        ExtendedStageDates, SimulationCountRequest, StudySetup,
        node_graph::{NodePos, Traversal},
    },
    simulate,
    simulation::{
        EntityCounts, HydroCommissioning, SimulationConfig, SimulationOutputSpec,
        SimulationScenarioResult, SimulationTailrace, StudyExtractionInputs, TransitSeedInputs,
        aggregation::GatheredScenarioCosts,
    },
    solver_stats::SolverStatsDelta,
    test_support::{
        StageContextFixture, branching_tree_setup_enumerated, extensive_form_optimum,
        hydro_only_bus_geometry, k_fan_setup_enumerated, node_prefix_counts, node_scenario_count,
        permissive_state_boxes, single_path_enumerated_setup, trunk_fan_setup_enumerated,
        water_binding_external_fan_setup,
    },
    train,
    workspace::{SolverWorkspace, WorkspaceSizing},
};

mod common;
use common::Rank0Of2;
use common::StubComm;
use common::builders::{BusSpec, HydroSpec, StageSpec, make_bus, make_hydro, make_stage};
use common::enable_simulation_warm_start;
use common::fresh_system_and_setup_with;
use common::row_layout;

/// Mirrors the gated `test_support::state_layout_for` via the public
/// [`StateSpace::new`] constructor: this external test crate cannot see the parent
/// crate's `#[cfg(test)]` surface, so it rebuilds byte-identical patch columns here.
fn state_layout_for(hydro_count: usize, max_par_order: usize) -> StateSpace {
    StateSpace::new(
        hydro_count,
        max_par_order,
        Vec::new(),
        vec![],
        AnticipatedResolution::default(),
        &vec![max_par_order; hydro_count],
    )
}

/// Carries the non-state study shape directly: this external test crate cannot see
/// the parent crate's `#[cfg(test)]`/`test-support` surface. `max_deficit_segments`
/// is `1`; anticipated is empty for these fixtures.
fn study_dims_for(has_inflow_penalty: bool) -> StudyDimensions {
    StudyDimensions {
        max_deficit_segments: 1,
        inflow_method: if has_inflow_penalty {
            InflowNonNegativityMethod::Penalty
        } else {
            InflowNonNegativityMethod::None
        },
        anticipated_plants: AnticipatedPlants::default(),
        downstream_par_order: 0,
    }
}

fn default_bus() -> Bus {
    make_bus(
        EntityId(0),
        BusSpec {
            name: "B0".to_string(),
            operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 1000.0,
            }],
            excess_cost: 0.0,
            ..Default::default()
        },
    )
}

fn default_correlation_model() -> CorrelationModel {
    let mut profiles = BTreeMap::new();
    profiles.insert(
        "default".to_string(),
        CorrelationProfile {
            groups: vec![CorrelationGroup {
                name: "g1".to_string(),
                entities: vec![CorrelationEntity {
                    entity_type: "inflow".to_string(),
                    id: EntityId(1),
                }],
                matrix: vec![vec![1.0]],
            }],
        },
    );
    CorrelationModel {
        method: "spectral".to_string(),
        profiles,
        schedule: vec![],
    }
}

struct MockSolver {
    objectives: Vec<f64>,
    call_count: usize,
}

impl MockSolver {
    fn with_fixed(objective: f64) -> Self {
        Self {
            objectives: vec![objective],
            call_count: 0,
        }
    }
}

impl SolverInterface for MockSolver {
    type Profile = ActiveProfile;

    fn apply_profile(&mut self, _profile: &ActiveProfile) {}

    fn solver_name_version(&self) -> String {
        "MockSolver 0.0.0".to_string()
    }
    fn load_model(&mut self, _template: &StageTemplate) {}
    fn add_rows(&mut self, _cuts: &RowBatch) {}
    fn set_row_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn set_row_lower_bounds_range(&mut self, _first_row: usize, _lower: &[f64]) {}
    fn set_col_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn solve(
        &mut self,
        _basis: Option<&Basis>,
    ) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
        let call = self.call_count;
        self.call_count += 1;
        let obj = self.objectives[call % self.objectives.len()];
        Ok(novomodelo_solver::SolutionView {
            objective: obj,
            primal: &[0.0; 15],
            dual: &[0.0; 7],
            reduced_costs: &[0.0; 15],
            iterations: 0,
            solve_time_seconds: 0.0,
        })
    }

    fn get_basis(&mut self, out: &mut Basis) {
        novomodelo_sddp::test_support::fill_consistent_basis(out);
    }

    fn statistics(&self) -> SolverStatistics {
        SolverStatistics::default()
    }

    fn statistics_into(&self, out: &mut SolverStatistics) {
        *out = self.statistics();
    }

    fn name(&self) -> &'static str {
        "MockIntegration"
    }
}

#[allow(clippy::cast_possible_wrap)]
fn make_stochastic_context(n_stages: usize, n_openings: usize) -> StochasticContext {
    use novomodelo_core::entities::hydro::{HydroGenerationModel, HydroPenalties};
    use novomodelo_core::scenario::InflowModel;

    let bus = default_bus();
    let hydro = make_hydro(
        EntityId(1),
        HydroSpec {
            name: "H1".to_string(),
            operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            bus_id: EntityId(0),
            downstream_id: None,
            entry_stage_id: None,
            exit_stage_id: None,
            min_storage_hm3: 0.0,
            max_storage_hm3: 100.0,
            min_outflow_m3s: 0.0,
            max_outflow_m3s: None,
            generation_model: HydroGenerationModel::ConstantProductivity,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 100.0,
            specific_productivity_mw_per_m3s_per_m: None,
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            tailrace: None,
            hydraulic_losses: None,
            efficiency: None,
            evaporation_coefficients_mm: None,
            evaporation_reference_volumes_hm3: None,
            diversion: None,
            filling: None,
            penalties: HydroPenalties {
                spillage_cost: 0.0,
                diversion_cost: 0.0,
                turbined_cost: 0.0,
                storage_violation_below_cost: 0.0,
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
            },
            ..Default::default()
        },
    );

    let stages: Vec<Stage> = (0..n_stages)
        .map(|idx| {
            make_stage(
                idx,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    season_id: Some(0),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    block_mode: BlockMode::Parallel,
                    state_config: StageStateConfig {
                        storage: true,
                        inflow_lags: false,
                    },
                    risk_config: StageRiskConfig::Expectation,
                    scenario_config: ScenarioSourceConfig {
                        branching_factor: n_openings,
                        noise_method: NoiseMethod::Saa,
                    },
                    ..Default::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(1),
            stage_id: i as i32,
            mean_m3s: 100.0,
            std_m3s: 30.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let correlation = default_correlation_model();

    let system = SystemBuilder::new()
        .buses(vec![bus])
        .hydros(vec![hydro])
        .stages(stages)
        .inflow_models(inflow_models)
        .correlation(correlation)
        .build()
        .unwrap();

    build_stochastic_context(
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
    .unwrap()
}

fn minimal_template() -> StageTemplate {
    // N=1, L=0 → cols: storage(0), z_inflow(1), storage_in(2), theta(3), then
    // the decoupled hydro+bus equipment padding `test_support::geometry`
    // addresses for N=1 hydro, 1 bus, 1 block (turbine..generation_below_slack,
    // cols 4-14); `MockSolver::solve` mirrors this column count.
    //             rows: z_inflow(0), mock_pin(1), then that same
    //             layout's water_balance/load_balance/oper_violation rows (2-6)
    let num_cols = 15;
    let num_rows = 7;
    let mut col_lower = vec![0.0; num_cols];
    col_lower[1] = f64::NEG_INFINITY;
    let mut objective = vec![0.0; num_cols];
    objective[3] = 1.0;
    StageTemplate {
        num_cols,
        num_rows,
        num_nz: 2,
        col_starts: {
            let mut v = vec![2_i32; num_cols + 1];
            v[0] = 0;
            v[1] = 0;
            v[2] = 1;
            v
        },
        row_indices: vec![0, 1],
        values: vec![1.0, 1.0],
        col_lower,
        col_upper: vec![f64::INFINITY; num_cols],
        objective,
        row_lower: vec![0.0; num_rows],
        row_upper: vec![0.0; num_rows],
        col_scale: Vec::new(),
        row_scale: Vec::new(),
    }
}

fn make_fcf(n_stages: usize) -> FutureCostFunction {
    FutureCostFunction::new(n_stages, 1, 1, FCF_CAPACITY_ITERATIONS, &vec![0; n_stages])
}

fn iteration_limit(limit: u64) -> StoppingRuleSet {
    StoppingRuleSet {
        rules: vec![StoppingRule::IterationLimit { limit }],
        mode: StoppingMode::Any,
    }
}

fn default_single_hydro_entity_counts() -> EntityCounts {
    EntityCounts {
        hydro_ids: vec![1],
        hydro_commissioning: vec![HydroCommissioning::default(); 1],
        hydro_productivities: vec![1.0],
        thermal_ids: vec![],
        thermal_windows: vec![],
        line_ids: vec![],
        bus_ids: vec![0],
        pumping_station_ids: vec![],
        contract_ids: vec![],
        non_controllable_ids: vec![],
    }
}

fn zero_energy_conversion_set(n_stages: usize) -> EnergyConversionSet {
    let zero_ec = EnergyConversion {
        equivalent_productivity_mw_per_m3s: 0.0,
        reference_volume_hm3: 0.0,
        reference_outflow_m3s: 0.0,
    };
    EnergyConversionSet::new(
        vec![vec![zero_ec; n_stages]; 1],
        vec![vec![0.0_f64; n_stages]; 1],
        &novomodelo_sddp::test_support::minimal_hydros(1),
        n_stages,
    )
}

/// All training parameters for a 2-stage, N=1 toy system.
struct Fixture {
    n_stages: usize,
    templates: Vec<StageTemplate>,
    state: StateSpace,
    initial_state: Vec<f64>,
    stochastic: StochasticContext,
    horizon: HorizonMode,
    risk_measures: Vec<RiskMeasure>,
}

const FCF_CAPACITY_ITERATIONS: u64 = 50;

impl Fixture {
    fn new(n_stages: usize) -> Self {
        let state = state_layout_for(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let risk_measures = vec![RiskMeasure::Expectation; n_stages];

        Self {
            n_stages,
            templates,
            state,
            initial_state,
            stochastic,
            horizon,
            risk_measures,
        }
    }
}

fn make_config() -> Config {
    use novomodelo_io::config::{
        CheckpointingConfig, ExportsConfig, InflowNonNegativityConfig, InflowResidualConfig,
        ModelingConfig, PolicyConfig, RowSelectionConfig, SimulationConfig as IoSimulationConfig,
        StoppingRuleConfig, TrainingConfig as IoTrainingConfig, TrainingSolverConfig,
        UpperBoundEvaluationConfig,
    };
    Config {
        schema: None,
        modeling: ModelingConfig {
            inflow_non_negativity: InflowNonNegativityConfig::default(),
            inflow_residual: InflowResidualConfig::default(),
            cost_scale_factor: None,
        },
        training: IoTrainingConfig {
            enabled: true,
            tree_seed: None,
            stopping_rules: Some(vec![StoppingRuleConfig::IterationLimit { limit: 3 }]),
            stopping_mode: novomodelo_io::config::StoppingMode::Any,
            cut_selection: RowSelectionConfig::default(),
            solver: TrainingSolverConfig::default(),
            parallelism: novomodelo_io::config::ParallelismConfig::default(),
            scenario_source: None,
            selection: Some(TrainingSelection::sampled(1)),
        },
        upper_bound_evaluation: UpperBoundEvaluationConfig::default(),
        policy: PolicyConfig {
            path: "./policy".to_string(),
            mode: PolicyMode::Fresh,
            checkpointing: CheckpointingConfig::default(),
            boundary: None,
        },
        simulation: IoSimulationConfig {
            enabled: false,
            io_channel_capacity: 64,
            scenario_source: None,
            solver: None,
            selection: Some(SimulationSelection::Sampled { num_scenarios: 0 }),
            cut_set: novomodelo_io::config::SimulationRowSet::All,
        },
        exports: ExportsConfig::default(),
        estimation: EstimationConfig::default(),
    }
}

fn make_system() -> novomodelo_core::System {
    use novomodelo_core::entities::hydro::{HydroGenerationModel, HydroPenalties};
    use novomodelo_core::scenario::InflowModel;

    let bus = default_bus();
    let hydro = make_hydro(
        EntityId(1),
        HydroSpec {
            name: "H1".to_string(),
            operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            bus_id: EntityId(0),
            downstream_id: None,
            entry_stage_id: None,
            exit_stage_id: None,
            min_storage_hm3: 0.0,
            max_storage_hm3: 100.0,
            min_outflow_m3s: 0.0,
            max_outflow_m3s: None,
            generation_model: HydroGenerationModel::ConstantProductivity,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 100.0,
            specific_productivity_mw_per_m3s_per_m: None,
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            tailrace: None,
            hydraulic_losses: None,
            efficiency: None,
            evaporation_coefficients_mm: None,
            evaporation_reference_volumes_hm3: None,
            diversion: None,
            filling: None,
            penalties: HydroPenalties {
                spillage_cost: 0.0,
                diversion_cost: 0.0,
                turbined_cost: 0.0,
                storage_violation_below_cost: 0.0,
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
            },
            ..Default::default()
        },
    );

    let stages: Vec<_> = (0..2usize)
        .map(|idx| {
            make_stage(
                idx,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    season_id: Some(0),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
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
                    ..Default::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..2usize)
        .map(|i| InflowModel {
            hydro_id: EntityId(1),
            stage_id: i as i32,
            mean_m3s: 100.0,
            std_m3s: 30.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let correlation = default_correlation_model();

    SystemBuilder::new()
        .buses(vec![bus])
        .hydros(vec![hydro])
        .stages(stages)
        .inflow_models(inflow_models)
        .correlation(correlation)
        .build()
        .unwrap()
}

#[test]
fn train_simulate_write_cycle() {
    let fx = Fixture::new(2);
    let mut fcf = make_fcf(fx.n_stages);
    let mut solver = MockSolver::with_fixed(100.0);
    let comm = StubComm;

    let (tx, rx) = mpsc::channel::<TrainingEvent>();
    let training_config = TrainingConfig {
        loop_config: LoopConfig {
            forward_passes: 1,
            training_enumerated: false,
            max_iterations: 10,
            start_iteration: 0,
            resume_lower_bound_history: Vec::new(),
            n_fwd_threads: 1,
            stopping_rules: iteration_limit(3),
            storage_grid: None,
        },
        cut_management: CutManagementConfig {
            cut_selection: None,
            budget: None,
            cut_activity_tolerance: 0.0,
            risk_measures: fx.risk_measures.clone(),
        },
        events: EventConfig {
            event_sender: Some(tx),
            periodic_checkpoint: None,
            shutdown_flag: None,
            export_states: false,
        },
    };

    let geometry = vec![hydro_only_bus_geometry(); fx.n_stages];
    let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
    let stage_ctx_fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
        .without_inflow_entries(fx.state.hydro_count);
    let stage_ctx = stage_ctx_fixture.ctx();
    let cut_state_layouts = all_enabled_cut_state_layouts(&fx.state, fx.n_stages);
    let study_dims = study_dims_for(false);
    let training_context = TrainingContext {
        node_graph: &novomodelo_sddp::test_support::chain_node_graph(&fx.stochastic),
        horizon: &fx.horizon,
        state: &fx.state,
        cut_state_layouts: &cut_state_layouts,
        study_dims: &study_dims,
        inflow_method: &InflowNonNegativityMethod::None,
        inflow_residual: InflowResidualDistribution::Normal,
        stochastic: &fx.stochastic,
        initial_state: &fx.initial_state,
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        historical_library: None,
        external_inflow_library: None,
        external_load_library: None,
        external_ncs_library: None,
        lag_accum_seed: &[],
        lag_weight_seed: &[],
        dcs: None,
        stages: &[],
    };
    let result = train(
        &mut solver,
        training_config,
        &mut fcf,
        &stage_ctx,
        &training_context,
        &comm,
        || Ok(MockSolver::with_fixed(100.0)),
        LoadedPolicy::default(),
        SolverProfiles::default(),
    )
    .expect("train must succeed");

    assert_eq!(result.result.iterations, 3);

    let events: Vec<TrainingEvent> = rx.try_iter().collect();

    let training_output = build_training_output(&result.result, &events, &fcf, false);

    assert_eq!(training_output.convergence_records.len(), 3);

    let tmp = tempfile::tempdir().expect("tempdir must succeed");
    let policy_dir = tmp.path().join("policy");

    let cut_records_per_stage: Vec<Vec<PolicyCutRecord<'_>>> = fcf
        .pools
        .iter()
        .map(|pool| {
            (0..pool.populated())
                .map(|slot| {
                    let meta = pool.metadata(slot);
                    PolicyCutRecord {
                        slot_index: slot as u32,
                        iteration: meta.iteration_generated as u32,
                        forward_pass_index: meta.forward_pass_index,
                        intercept: pool.intercept(slot),
                        coefficients: pool.coefficient_row(slot),
                        is_active: pool.is_active(slot),
                        scored: pool.role(slot).scored,
                        active_count: None,
                        last_active_iteration: None,
                    }
                })
                .collect()
        })
        .collect();

    let stage_cuts_payloads: Vec<StageCutsPayload<'_>> = fcf
        .pools
        .iter()
        .enumerate()
        .map(|(stage_idx, pool)| StageCutsPayload {
            stage_id: stage_idx as u32,
            state_dimension: pool.state_dimension as u32,
            capacity: pool.capacity as u32,
            warm_start_count: pool.prefix_len() as u32,
            cuts: &cut_records_per_stage[stage_idx],
            populated_count: pool.populated() as u32,
            entity_manifest: &[],
            cost_scale_factor: 1_000_000.0,
            node_id: i32::try_from(stage_idx).unwrap_or(-1),
            priced_state_date: STAGE_CUTS_PRICED_STATE_DATE_SENTINEL,
            ..stage_cuts_payload_defaults()
        })
        .collect();

    let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();
    let policy_metadata = novomodelo_sddp::test_support::checkpoint_metadata(
        fx.n_stages as u32,
        novomodelo_io::GraphManifest::default(),
        novomodelo_io::ProducerBlock {
            completed_iterations: result.result.iterations as u32,
            final_lower_bound: result.result.final_lb,
            best_upper_bound: Some(result.result.final_ub),
            max_iterations: 3,
            forward_passes: 1,
            warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
            warm_start_counts,
            rng_seed: 42,
            cost_scale_factor: None,
            ..producer_block_defaults()
        },
    );

    write_policy_checkpoint(
        &policy_dir,
        &stage_cuts_payloads,
        &[],
        &policy_metadata,
        &[],
    )
    .expect("write_policy_checkpoint must succeed");

    let sim_solver = MockSolver::with_fixed(100.0);
    let sim_comm = StubComm;

    let sim_config = SimulationConfig {
        n_scenarios: 2,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };

    let entity_counts = default_single_hydro_entity_counts();

    let (result_tx, result_rx) = scenario_result_channel(4);

    let io_thread = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let mut sim_workspaces = vec![SolverWorkspace::new(
        0,
        0,
        sim_solver,
        PatchBuffer::new(&fx.state, &[], &[], &[]),
        &training_context,
        &stage_ctx,
        WorkspaceSizing::default(),
    )];

    let ec = zero_energy_conversion_set(fx.n_stages);

    simulate(
        &mut sim_workspaces,
        &stage_ctx,
        &fcf,
        &training_context,
        &sim_config,
        SimulationOutputSpec {
            result_tx: &result_tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &novomodelo_sddp::hydro_models::ProductionModelSet::new(
                    Vec::new(),
                    &[],
                    0,
                ),
                hydro_cell_index: &novomodelo_sddp::test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &vec![vec![744.0]; fx.n_stages],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &vec![Vec::new(); fx.n_stages],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &vec![Vec::new(); fx.n_stages],
                line_capacities_per_stage: &vec![Vec::new(); fx.n_stages],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &vec![vec![1.0]; fx.n_stages],
                energy_conversion: &ec,
                hydro_min_storage_hm3: &[0.0],
                extended_stage_dates: &ExtendedStageDates::empty(),
            },
            transit_seed: TransitSeedInputs {
                transit_seed_arcs: &[],
                past_defluences: &[],
                study_stage_dates: &[],
            },
        },
        None,
        &[],
        &sim_comm,
        &Traversal::default(),
    )
    .expect("simulate must succeed");

    drop(result_tx);

    let simulation_results = io_thread.join().expect("I/O thread must not panic");

    assert_eq!(simulation_results.len(), 2);

    let sim_output = SimulationOutput {
        n_scenarios: 2,
        completed: 2,
        total_time_ms: 0,
        cost: None,
        solve_stats: MetadataSimulationSolveStats::default(),
    };

    let system = make_system();
    let config = make_config();
    let output_dir = tmp.path();

    let output_ctx = novomodelo_io::OutputContext {
        hostname: "test-host".to_string(),
        solver: "highs".to_string(),
        solver_version: None,
        started_at: "2026-01-17T08:00:00Z".to_string(),
        completed_at: "2026-01-17T12:30:00Z".to_string(),
        distribution: novomodelo_io::DistributionInfo {
            backend: "local".to_string(),
            world_size: 1,
            ranks_participated: 1,
            num_hosts: 1,
            threads_per_rank: 1,
            mpi_library: None,
            mpi_standard: None,
            thread_level: None,
            slurm_job_id: None,
            hosts: Vec::new(),
        },
        setup: None,
        production_fit_deviation: None,
    };
    write_results(
        output_dir,
        &training_output,
        Some(&sim_output),
        &system,
        &config,
        &output_ctx,
    )
    .expect("write_results must succeed");

    let convergence_path = output_dir.join("training/convergence.parquet");
    assert!(convergence_path.is_file());
    {
        use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
        let file = std::fs::File::open(&convergence_path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap();
        let total_rows: usize = reader
            .map(|b| b.expect("batch must be Ok").num_rows())
            .sum();
        assert_eq!(total_rows, 3);
    }

    assert!(
        output_dir
            .join("training/timing/iterations.parquet")
            .is_file()
    );

    let metadata_path = output_dir.join("training/metadata.json");
    assert!(metadata_path.is_file());
    {
        let content = std::fs::read_to_string(&metadata_path).unwrap();
        let value: serde_json::Value =
            serde_json::from_str(&content).expect("metadata.json must be valid JSON");
        assert_eq!(value["status"].as_str(), Some("complete"));
        assert_eq!(value["problem_dimensions"]["num_hydros"].as_u64(), Some(1));
    }

    assert!(!output_dir.join("training/_SUCCESS").exists());

    let codes_path = output_dir.join("training/dictionaries/codes.json");
    assert!(codes_path.is_file());
    {
        let content = std::fs::read_to_string(&codes_path).unwrap();
        let _value: serde_json::Value =
            serde_json::from_str(&content).expect("codes.json must be valid JSON");
    }

    let sim_metadata_path = output_dir.join("simulation/metadata.json");
    assert!(sim_metadata_path.is_file());

    assert!(!output_dir.join("simulation/_SUCCESS").exists());

    let policy_manifest_path = policy_dir.join("manifest.bin");
    assert!(policy_manifest_path.is_file());
    {
        let checkpoint =
            read_policy_checkpoint(&policy_dir).expect("policy manifest.bin must read back");
        assert_eq!(checkpoint.metadata.producer.completed_iterations, 3);
    }

    let stage_bin_path = policy_dir.join("cuts/000.bin");
    assert!(stage_bin_path.is_file());
    {
        let metadata = std::fs::metadata(&stage_bin_path).unwrap();
        assert!(metadata.len() > 0);
    }

    assert!(policy_dir.join("basis").is_dir());
}

/// Mock solver that returns a configurable primal vector sized to match a
/// real LP template. Used to verify the extraction path reads slack columns.
struct SizedMockSolver {
    primal: Vec<f64>,
    dual: Vec<f64>,
}

impl SizedMockSolver {
    fn new(num_cols: usize, num_rows: usize) -> Self {
        Self {
            primal: vec![0.0; num_cols],
            dual: vec![0.0; num_rows],
        }
    }

    fn set_primal(&mut self, index: usize, value: f64) {
        self.primal[index] = value;
    }
}

impl SolverInterface for SizedMockSolver {
    type Profile = ActiveProfile;

    fn apply_profile(&mut self, _profile: &ActiveProfile) {}

    fn solver_name_version(&self) -> String {
        "MockSolver 0.0.0".to_string()
    }
    fn load_model(&mut self, template: &StageTemplate) {
        self.primal.resize(template.num_cols, 0.0);
        self.dual.resize(template.num_rows, 0.0);
    }

    fn add_rows(&mut self, cuts: &RowBatch) {
        self.dual.resize(self.dual.len() + cuts.num_rows, 0.0);
    }

    fn set_row_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn set_row_lower_bounds_range(&mut self, _first_row: usize, _lower: &[f64]) {}
    fn set_col_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn solve(
        &mut self,
        _basis: Option<&Basis>,
    ) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
        Ok(novomodelo_solver::SolutionView {
            objective: 1000.0,
            primal: &self.primal,
            dual: &self.dual,
            reduced_costs: &self.primal,
            iterations: 0,
            solve_time_seconds: 0.0,
        })
    }

    fn get_basis(&mut self, out: &mut Basis) {
        novomodelo_sddp::test_support::fill_consistent_basis(out);
    }

    fn statistics(&self) -> SolverStatistics {
        SolverStatistics::default()
    }

    fn statistics_into(&self, out: &mut SolverStatistics) {
        *out = self.statistics();
    }

    fn name(&self) -> &'static str {
        "SizedMockSolver"
    }
}

/// Build a 1-hydro, 1-bus system with `min_outflow_m3s` > 0 for integration testing.
#[allow(clippy::cast_possible_wrap)]
fn make_min_outflow_system() -> novomodelo_core::System {
    use novomodelo_core::HydroPenalties;
    use novomodelo_core::entities::hydro::HydroGenerationModel;
    use novomodelo_core::scenario::InflowModel;

    let bus = default_bus();

    let hydro = make_hydro(
        EntityId(1),
        HydroSpec {
            name: "H1".to_string(),
            operational_start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
            bus_id: EntityId(0),
            downstream_id: None,
            entry_stage_id: None,
            exit_stage_id: None,
            min_storage_hm3: 0.0,
            max_storage_hm3: 200.0,
            min_outflow_m3s: 50.0,
            max_outflow_m3s: None,
            generation_model: HydroGenerationModel::ConstantProductivity,
            min_turbined_m3s: 0.0,
            max_turbined_m3s: 100.0,
            specific_productivity_mw_per_m3s_per_m: None,
            min_generation_mw: 0.0,
            max_generation_mw: 100.0,
            tailrace: None,
            hydraulic_losses: None,
            efficiency: None,
            evaporation_coefficients_mm: None,
            evaporation_reference_volumes_hm3: None,
            diversion: None,
            filling: None,
            penalties: HydroPenalties {
                spillage_cost: 0.01,
                diversion_cost: 0.0,
                turbined_cost: 0.0,
                storage_violation_below_cost: 0.0,
                filling_target_violation_cost: 0.0,
                turbined_violation_below_cost: 0.0,
                outflow_violation_below_cost: 5000.0,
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
            },
            ..Default::default()
        },
    );

    let n_stages = 2;
    let stages: Vec<_> = (0..n_stages)
        .map(|idx| {
            make_stage(
                idx,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    season_id: Some(0),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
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
                    ..Default::default()
                },
            )
        })
        .collect();

    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| InflowModel {
            hydro_id: EntityId(1),
            stage_id: i as i32,
            mean_m3s: 80.0,
            std_m3s: 0.0,
            ar_coefficients: vec![],
            residual_std_ratio: 1.0,
            annual: None,
        })
        .collect();

    let load_models: Vec<LoadModel> = (0..n_stages)
        .map(|i| LoadModel {
            bus_id: EntityId(0),
            stage_id: i as i32,
            mean_mw: 100.0,
            std_mw: 0.0,
        })
        .collect();

    let correlation = default_correlation_model();

    novomodelo_sddp::test_support::build_with_resolved_tables(
        || {
            SystemBuilder::new()
                .buses(vec![bus.clone()])
                .hydros(vec![hydro.clone()])
                .stages(stages.clone())
                .inflow_models(inflow_models.clone())
                .load_models(load_models.clone())
                .correlation(correlation.clone())
        },
        |_, _, _| {},
    )
}

/// A sentinel value injected at the `outflow_below_slack` primal column (via a
/// `SizedMockSolver` over a real `build_stage_templates_resolving_layout` template) must propagate
/// to `outflow_slack_below_m3s` in the simulation output.
#[test]
fn simulation_min_outflow_slack_extracted_from_primal() {
    use novomodelo_sddp::build_stage_templates_resolving_layout;

    let system = make_min_outflow_system();
    let n_stages = 2;

    let stochastic = make_stochastic_context(n_stages, 1);

    let hydro_models = PrepareHydroModelsResult::default_from_system(&system);

    let templates_result = build_stage_templates_resolving_layout(
        &system,
        InflowNonNegativityMethod::None,
        stochastic.par(),
        stochastic.normal(),
        &hydro_models.production,
        &hydro_models.evaporation,
        &ResolvedParameters::default(),
    )
    .expect("build_stage_templates_resolving_layout must succeed");

    let t0 = &templates_result.templates[0];

    let study_dims = study_dims_for(false);
    // The operational-violation constraint *row* range is owned by `StageLayout` and
    // pinned by `stage_layout_operational_violation_rows_are_contiguous_blocks`; this
    // end-to-end test covers only the slack-*column* extraction path.
    let geometry = &templates_result.geometry_per_stage[0];
    let state = state_layout_for(1, 0);

    assert!(!geometry.outflow_below_slack.is_empty());

    let slack_col = geometry.outflow_below_slack.start;
    assert!(
        slack_col < t0.num_cols,
        "outflow_below_slack col {} must be within template cols {}",
        slack_col,
        t0.num_cols
    );
    assert_eq!(
        t0.col_upper[slack_col],
        f64::INFINITY,
        "outflow_below_slack col_upper must be +inf when min_outflow > 0"
    );

    let total_hours = 744.0_f64;
    let m3s_to_hm3 = 3_600.0 / 1_000_000.0;
    let zeta = total_hours * m3s_to_hm3;

    // The slack column value is in m3/s, so no zeta conversion is applied.
    let sentinel_m3s = 5.0;
    let expected_slack_m3s = sentinel_m3s;
    let mut solver = SizedMockSolver::new(t0.num_cols, t0.num_rows);
    solver.set_primal(slack_col, sentinel_m3s);

    let templates = vec![t0.clone(); n_stages];
    // Every stage clones `t0`, so stage-0 geometry must be replicated across all
    // stages for extraction to read the stage-correct slack columns.
    let equipment_geometry = vec![templates_result.geometry_per_stage[0].clone(); n_stages];
    let initial_state = vec![100.0_f64; state.n_state];
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };

    let mut fcf = make_fcf(n_stages);

    let state_boxes = permissive_state_boxes(state.n_state, n_stages);
    let stage_ctx_fixture = StageContextFixture::new(&templates, &state_boxes, &equipment_geometry)
        .without_inflow_entries(state.hydro_count);
    let stage_ctx = stage_ctx_fixture.ctx();

    let training_config = TrainingConfig {
        loop_config: LoopConfig {
            forward_passes: 1,
            training_enumerated: false,
            max_iterations: 1,
            start_iteration: 0,
            resume_lower_bound_history: Vec::new(),
            n_fwd_threads: 1,
            stopping_rules: iteration_limit(1),
            storage_grid: None,
        },
        cut_management: CutManagementConfig {
            cut_selection: None,
            budget: None,
            cut_activity_tolerance: 0.0,
            risk_measures: vec![RiskMeasure::Expectation; n_stages],
        },
        events: EventConfig {
            event_sender: None,
            periodic_checkpoint: None,
            shutdown_flag: None,
            export_states: false,
        },
    };

    let cut_state_layouts = all_enabled_cut_state_layouts(&state, n_stages);
    let training_context = TrainingContext {
        node_graph: &novomodelo_sddp::test_support::chain_node_graph(&stochastic),
        horizon: &horizon,
        state: &state,
        cut_state_layouts: &cut_state_layouts,
        study_dims: &study_dims,
        inflow_method: &InflowNonNegativityMethod::None,
        inflow_residual: InflowResidualDistribution::Normal,
        stochastic: &stochastic,
        initial_state: &initial_state,
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        historical_library: None,
        external_inflow_library: None,
        external_load_library: None,
        external_ncs_library: None,
        lag_accum_seed: &[],
        lag_weight_seed: &[],
        dcs: None,
        stages: &[],
    };
    train(
        &mut solver,
        training_config,
        &mut fcf,
        &stage_ctx,
        &training_context,
        &StubComm,
        || Ok(SizedMockSolver::new(t0.num_cols, t0.num_rows)),
        LoadedPolicy::default(),
        SolverProfiles::default(),
    )
    .expect("training must succeed");

    let sim_config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };

    let entity_counts = default_single_hydro_entity_counts();

    let block_hours_per_stage = vec![vec![total_hours]; n_stages];
    let hydro_productivities_per_stage = vec![vec![1.0]; n_stages];

    let (result_tx, result_rx) = scenario_result_channel(4);

    let io_thread = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());

    let mut sim_solver = SizedMockSolver::new(t0.num_cols, t0.num_rows);
    sim_solver.set_primal(slack_col, sentinel_m3s);

    let mut sim_workspaces = vec![SolverWorkspace::new(
        0,
        0,
        sim_solver,
        PatchBuffer::new(&state, &[], &[], &[]),
        &training_context,
        &stage_ctx,
        WorkspaceSizing::default(),
    )];

    let ec2 = zero_energy_conversion_set(n_stages);

    simulate(
        &mut sim_workspaces,
        &stage_ctx,
        &fcf,
        &training_context,
        &sim_config,
        SimulationOutputSpec {
            result_tx: &result_tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &novomodelo_sddp::hydro_models::ProductionModelSet::new(
                    Vec::new(),
                    &[],
                    0,
                ),
                hydro_cell_index: &novomodelo_sddp::test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &block_hours_per_stage,
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &vec![Vec::new(); n_stages],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &vec![Vec::new(); n_stages],
                line_capacities_per_stage: &vec![Vec::new(); n_stages],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hydro_productivities_per_stage,
                energy_conversion: &ec2,
                hydro_min_storage_hm3: &[0.0],
                extended_stage_dates: &ExtendedStageDates::empty(),
            },
            transit_seed: TransitSeedInputs {
                transit_seed_arcs: &[],
                past_defluences: &[],
                study_stage_dates: &[],
            },
        },
        None,
        &[],
        &StubComm,
        &Traversal::default(),
    )
    .expect("simulate must succeed");

    drop(result_tx);

    let results = io_thread.join().expect("I/O thread must not panic");
    assert_eq!(results.len(), 1, "expected exactly 1 scenario result");

    let scenario = &results[0];
    let found_nonzero_slack = scenario.stages.iter().any(|stage_result| {
        stage_result
            .hydros
            .iter()
            .filter(|hydro_result| hydro_result.block_id.is_some())
            .any(|hydro_result| {
                (row_layout::held(hydro_result.outflow_slack_below_m3s) - expected_slack_m3s).abs()
                    < 1e-6
            })
    });
    assert!(
        found_nonzero_slack,
        "Expected at least one hydro result with outflow_slack_below_m3s = {expected_slack_m3s:.6} \
         (sentinel_m3s={sentinel_m3s} / zeta={zeta}), but all were zero. \
         This indicates the extraction path does not read from the slack column.",
    );
}

/// A `SimulationSelection::Enumerated` study with derived
/// `K == 1` (the [`Fixture`]'s single-opening chain) dispatches
/// `SimulationState::run` to `run_enumerated_simulation`, and its single
/// `SimulationScenarioResult` is bit-for-bit equal to the sampled
/// simulation's single scenario on the same trained study — both walks visit
/// the graph's one and only root-to-leaf path, drawing noise from the same
/// `(scenario = 0, iteration = 0, stage)` seed either way, so the two must
/// coincide exactly.
#[test]
fn enumerated_census_k1_matches_sampled_single_scenario() {
    let fx = Fixture::new(2);
    let mut fcf = make_fcf(fx.n_stages);
    let mut solver = MockSolver::with_fixed(100.0);
    let comm = StubComm;

    let training_config = TrainingConfig {
        loop_config: LoopConfig {
            forward_passes: 1,
            training_enumerated: false,
            max_iterations: 3,
            start_iteration: 0,
            resume_lower_bound_history: Vec::new(),
            n_fwd_threads: 1,
            stopping_rules: iteration_limit(3),
            storage_grid: None,
        },
        cut_management: CutManagementConfig {
            cut_selection: None,
            budget: None,
            cut_activity_tolerance: 0.0,
            risk_measures: fx.risk_measures.clone(),
        },
        events: EventConfig {
            event_sender: None,
            periodic_checkpoint: None,
            shutdown_flag: None,
            export_states: false,
        },
    };

    // `default_single_hydro_entity_counts` (used below) declares both a hydro
    // and a bus, so the geometry must address both families, matching
    // `minimal_template`'s N=1 hydro, 1 bus, 1-block layout.
    let geometry: Vec<StageGeometry> = vec![hydro_only_bus_geometry(); fx.n_stages];
    let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
    let stage_ctx_fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
        .without_inflow_entries(fx.state.hydro_count);
    let stage_ctx = stage_ctx_fixture.ctx();
    let cut_state_layouts = all_enabled_cut_state_layouts(&fx.state, fx.n_stages);
    let study_dims = study_dims_for(false);
    let node_graph = novomodelo_sddp::test_support::chain_node_graph(&fx.stochastic);
    let training_context = TrainingContext {
        node_graph: &node_graph,
        horizon: &fx.horizon,
        state: &fx.state,
        cut_state_layouts: &cut_state_layouts,
        study_dims: &study_dims,
        inflow_method: &InflowNonNegativityMethod::None,
        inflow_residual: InflowResidualDistribution::Normal,
        stochastic: &fx.stochastic,
        initial_state: &fx.initial_state,
        inflow_scheme: SamplingScheme::InSample,
        load_scheme: SamplingScheme::InSample,
        ncs_scheme: SamplingScheme::InSample,
        historical_library: None,
        external_inflow_library: None,
        external_load_library: None,
        external_ncs_library: None,
        lag_accum_seed: &[],
        lag_weight_seed: &[],
        dcs: None,
        stages: &[],
    };
    train(
        &mut solver,
        training_config,
        &mut fcf,
        &stage_ctx,
        &training_context,
        &comm,
        || Ok(MockSolver::with_fixed(100.0)),
        LoadedPolicy::default(),
        SolverProfiles::default(),
    )
    .expect("train must succeed");

    let derived_k = novomodelo_sddp::test_support::node_scenario_count(&node_graph)
        .expect("node_scenario_count must not overflow on this trivial fixture");
    assert_eq!(
        derived_k, 1,
        "the fixture's single-opening chain must derive exactly one enumerated path"
    );

    let entity_counts = default_single_hydro_entity_counts();
    let ec = zero_energy_conversion_set(fx.n_stages);
    let sim_config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let hydro_cell_index = novomodelo_sddp::test_support::identity_hydro_cell_index(256);
    let hydro_productivities_per_stage = vec![vec![1.0]; fx.n_stages];
    let block_hours_per_stage = vec![vec![1.0]; fx.n_stages];

    let run_sim =
        |traversal: &Traversal| -> novomodelo_sddp::simulation::types::SimulationScenarioResult {
            let sim_solver = MockSolver::with_fixed(100.0);
            let mut sim_workspaces = vec![SolverWorkspace::new(
                0,
                0,
                sim_solver,
                PatchBuffer::new(&fx.state, &[], &[], &[]),
                &training_context,
                &stage_ctx,
                WorkspaceSizing::default(),
            )];
            let (result_tx, result_rx) = scenario_result_channel(4);
            simulate(
                &mut sim_workspaces,
                &stage_ctx,
                &fcf,
                &training_context,
                &sim_config,
                SimulationOutputSpec {
                    result_tx: &result_tx,
                    event_sender: None,
                    extraction: StudyExtractionInputs {
                        duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                        production_models: &novomodelo_sddp::hydro_models::ProductionModelSet::new(
                            Vec::new(),
                            &[],
                            0,
                        ),
                        hydro_cell_index: &hydro_cell_index,
                        block_hours_per_stage: &block_hours_per_stage,
                        entity_counts: &entity_counts,
                        generic_constraint_row_entries: &vec![Vec::new(); fx.n_stages],
                        pumping_consumption_mw_per_m3s: &[],
                        contract_prices_per_stage: &vec![Vec::new(); fx.n_stages],
                        line_capacities_per_stage: &vec![Vec::new(); fx.n_stages],
                        delivery_total_hours: &[],
                        contract_slots: &[],
                        diversion_upstream: &HashMap::new(),
                        tailrace: &SimulationTailrace::default(),
                        hydro_productivities_per_stage: &hydro_productivities_per_stage,
                        energy_conversion: &ec,
                        hydro_min_storage_hm3: &[0.0],
                        extended_stage_dates: &ExtendedStageDates::empty(),
                    },
                    transit_seed: TransitSeedInputs {
                        transit_seed_arcs: &[],
                        past_defluences: &[],
                        study_stage_dates: &[],
                    },
                },
                None,
                &[],
                &comm,
                traversal,
            )
            .expect("simulate must succeed");
            drop(result_tx);
            let mut results: Vec<_> = result_rx.into_iter().collect();
            assert_eq!(results.len(), 1, "K=1 must produce exactly one scenario");
            results.remove(0)
        };

    let enumerated_plan = Traversal::resolve(&node_graph, true, 1);
    let enum_scenario = run_sim(&enumerated_plan);
    let sampled_scenario = run_sim(&Traversal::default());

    assert_eq!(
        enum_scenario, sampled_scenario,
        "the enumerated K=1 census's single scenario must be bit-for-bit equal to the \
         sampled simulation's single scenario on the same trained study"
    );
}

/// Local mirror of the gated `test_support::all_enabled_cut_state_layouts`
/// via the public `CutStateProjection::new`, so this external test crate (which cannot
/// see the parent crate's `#[cfg(test)]` surface) builds the default all-enabled
/// per-pool projection. Every pool projects the full global state, keeping the
/// extracted subgradient bit-identical to the global-loop result.
fn all_enabled_cut_state_layouts(global: &StateSpace, n_stages: usize) -> Vec<CutStateProjection> {
    let full = StageStateConfig {
        storage: true,
        inflow_lags: true,
    };
    (0..n_stages)
        .map(|_| CutStateProjection::new(global, full))
        .collect()
}

// ── Census execution: value oracle, exact mean/variance, dedup, thread
//    determinism ────────────────────────────────────────────────────────────

/// Relative + absolute LP tolerance for census-mean-vs-extensive-form-value
/// comparison. Mirrors `extensive_form_oracle.rs`'s `REL_TOL`/`ABS_TOL`
/// unchanged (not re-derived): the backend primal/dual feasibility tolerance is
/// `≈ 1e-9`, scaled by the objective magnitude, bounding the gap between the
/// extensive-form LP and the trained policy's own accumulated solves.
const CENSUS_REL_TOL: f64 = 1e-6;
const CENSUS_ABS_TOL: f64 = 1e-4;

/// `true` when `a` and `b` agree within [`CENSUS_REL_TOL`]·|scale| + [`CENSUS_ABS_TOL`].
fn census_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= CENSUS_ABS_TOL + CENSUS_REL_TOL * a.abs().max(b.abs())
}

/// Train `setup` single-rank/single-thread to convergence (mirrors
/// `extensive_form_oracle.rs`'s `train_bounds`, dropping the returned bounds —
/// callers here read the trained policy's simulated cost instead).
fn train_census_fixture_to_convergence(mut setup: StudySetup) -> StudySetup {
    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("training must return Ok");
    assert!(
        outcome.error.is_none(),
        "training must not error: {:?}",
        outcome.error
    );
    setup
}

/// Convert a trained `setup` to a census (`enumerated`) simulation: derives
/// `K` from the graph itself ([`node_scenario_count`]) and installs it onto
/// `simulation_config.n_scenarios` — the field `Traversal::resolve`'s
/// `SimulationSelection::Enumerated` arm derives its own plan from
/// `node_graph` regardless, but `assign_scenarios`/`aggregate_simulation`
/// read `simulation_config.n_scenarios` directly, so it must match `K`.
fn as_enumerated_census(mut setup: StudySetup) -> StudySetup {
    let derived_k: u32 = node_scenario_count(&setup.inputs.node_graph)
        .expect("node_scenario_count must not overflow on these fixtures")
        .try_into()
        .expect("K must fit u32 on these fixtures");
    setup.simulation_count = SimulationCountRequest::Enumerated;
    setup.simulation_config.n_scenarios = derived_k;
    setup
}

/// One census `simulate()` call's full outcome: the per-scenario detailed
/// results (canonical `scenario_id` order), the aggregated summary and
/// gathered `(scenario_id, cost, probability)` rows, and the total realized
/// LP-solve count across every workspace this run used (the dedup-scale
/// invariant checks) — measured via the solver-statistics delta around
/// `simulate()`, the same source `run_worker_scenarios` uses, since
/// `SimulationRunResult::solver_stats` is per-LEAF (a shared node's stats are
/// replicated into every leaf that visits it) and cannot answer "how many
/// solves actually happened."
struct CensusRun {
    results: Vec<SimulationScenarioResult>,
    summary: SimulationSummary,
    gathered: GatheredScenarioCosts,
    actual_lp_solves: u64,
}

/// Run `setup`'s (already-census-converted) simulation under `n_threads`
/// workers on `comm`, aggregating with the traversal-derived
/// [`novomodelo_sddp::SimulationWeighting`]. Generic over the communicator so the
/// same path runs under a single-rank stub and the 2-rank `Rank0Of2` shape.
fn run_census<C: Communicator>(setup: &StudySetup, comm: &C, n_threads: usize) -> CensusRun {
    let mut pool = setup
        .create_workspace_pool(comm, n_threads, ActiveSolver::new)
        .expect("workspace pool");
    let stats_before: Vec<SolverStatistics> = pool
        .workspaces
        .iter()
        .map(|ws| ws.solver.statistics())
        .collect();

    let n_scenarios = setup.simulation_config().n_scenarios.max(1) as usize;
    let (result_tx, result_rx) = scenario_result_channel(n_scenarios);
    let sim_run_result = setup
        .simulate(&mut pool.workspaces, comm, &result_tx, None, None, &[])
        .expect("census simulate must succeed");
    drop(result_tx);
    let mut results: Vec<SimulationScenarioResult> = result_rx.into_iter().collect();
    results.sort_by_key(|r| r.scenario_id);

    let actual_lp_solves: u64 = stats_before
        .iter()
        .zip(pool.workspaces.iter().map(|ws| ws.solver.statistics()))
        .map(|(before, after)| SolverStatsDelta::from_snapshots(before, &after).lp_solves)
        .sum();

    let traversal = Traversal::resolve(
        &setup.inputs.node_graph,
        true,
        setup.simulation_config().n_scenarios,
    );
    let weighting = traversal.simulation_weighting();
    let (summary, gathered) = aggregate_simulation(
        &sim_run_result.costs,
        setup.simulation_config(),
        comm,
        weighting,
    )
    .expect("aggregate_simulation must succeed");

    CensusRun {
        results,
        summary,
        gathered,
        actual_lp_solves,
    }
}

/// One census run's warm-start accounting: per-scenario cost as raw bits (for
/// bit-identity comparison), the summed warm-start basis offers, and the summed
/// basis-consistency rejections across every workspace.
struct WarmStartRun {
    per_scenario_cost_bits: Vec<(u32, u64)>,
    basis_offered: u64,
    basis_consistency_failures: u64,
    /// The scenario-sorted results as JSON, whose shortest round-trip float
    /// text tells every finite `f64` bit pattern apart.
    results_json: Vec<u8>,
    per_scenario_counters: Vec<(u32, i32, Vec<u64>)>,
}

fn solver_counters(delta: &SolverStatsDelta) -> Vec<u64> {
    let SolverStatsDelta {
        lp_solves,
        lp_successes,
        first_try_successes,
        lp_failures,
        retry_attempts,
        basis_offered,
        basis_consistency_failures,
        row_violations,
        simplex_iterations,
        solve_time_ms: _,
        load_model_count,
        load_model_time_ms: _,
        set_bounds_time_ms: _,
        basis_set_time_ms: _,
        retry_level_histogram,
    } = delta;
    [
        *lp_solves,
        *lp_successes,
        *first_try_successes,
        *lp_failures,
        *retry_attempts,
        *basis_offered,
        *basis_consistency_failures,
        *row_violations,
        *simplex_iterations,
        *load_model_count,
    ]
    .into_iter()
    .chain(retry_level_histogram.iter().copied())
    .collect()
}

/// Census `simulate()` with a caller-supplied warm-start cache, measuring the
/// warm-start offer/reject deltas across a fresh workspace pool.
fn run_census_with_bases<C: Communicator>(
    setup: &StudySetup,
    comm: &C,
    n_threads: usize,
    stage_bases: &[Option<CapturedBasis>],
) -> WarmStartRun {
    let mut pool = setup
        .create_workspace_pool(comm, n_threads, ActiveSolver::new)
        .expect("workspace pool");
    let before: Vec<SolverStatistics> = pool
        .workspaces
        .iter()
        .map(|ws| ws.solver.statistics())
        .collect();

    let n_scenarios = setup.simulation_config().n_scenarios.max(1) as usize;
    let (result_tx, result_rx) = scenario_result_channel(n_scenarios);
    let sim_run_result = setup
        .simulate(
            &mut pool.workspaces,
            comm,
            &result_tx,
            None,
            None,
            stage_bases,
        )
        .expect("census simulate must succeed");
    drop(result_tx);
    let mut results: Vec<SimulationScenarioResult> = result_rx.into_iter().collect();
    results.sort_by_key(|r| r.scenario_id);

    let (basis_offered, basis_consistency_failures) = before
        .iter()
        .zip(pool.workspaces.iter().map(|ws| ws.solver.statistics()))
        .map(|(b, a)| SolverStatsDelta::from_snapshots(b, &a))
        .fold((0_u64, 0_u64), |(off, fail), d| {
            (off + d.basis_offered, fail + d.basis_consistency_failures)
        });

    WarmStartRun {
        per_scenario_cost_bits: results
            .iter()
            .map(|r| (r.scenario_id, r.total_cost.to_bits()))
            .collect(),
        basis_offered,
        basis_consistency_failures,
        results_json: serde_json::to_vec(&results).expect("scenario results must serialize"),
        per_scenario_counters: sim_run_result
            .solver_stats
            .iter()
            .map(|(scenario_id, opening, delta)| (*scenario_id, *opening, solver_counters(delta)))
            .collect(),
    }
}

/// Pool-fill warms the previously-cold terminal leaves of an enumerated census:
/// training captures a basis only at the scenario-0 leaf, so every sibling leaf
/// starts `None`; `StudySetup::simulate` fills them from the shared pool. Stripping
/// the leaf pool of every capture (`stripped`) removes the fill's source, so its
/// leaves stay cold — the offered-basis delta between the two is the fill's work.
/// The filled bases must be ACCEPTED (0 consistency failures) and must not move
/// the objective (per-scenario cost bit-identical warm-vs-cold), and the run must
/// be bit-reproducible across thread shapes (never `hot == cold`).
#[test]
fn enumerated_census_pool_fill_warms_previously_cold_leaves() {
    let mut setup = branching_tree_setup_enumerated(30);
    let comm = StubComm;
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &comm, 1, ActiveSolver::new, None, None)
        .expect("training must return Ok");
    assert!(
        outcome.error.is_none(),
        "training must not error: {:?}",
        outcome.error
    );
    let sparse = outcome.result.basis_cache;

    let mut setup = as_enumerated_census(setup);
    enable_simulation_warm_start(&mut setup);

    let leaves: Vec<usize> = (0..setup.inputs.node_graph.successors.len())
        .filter(|&i| setup.inputs.node_graph.successors[NodePos(i)].is_empty())
        .collect();
    assert!(
        leaves.len() >= 2,
        "fixture must fan into >= 2 same-pool terminal leaves; got {}",
        leaves.len()
    );
    let captured_leaves = leaves.iter().filter(|&&i| sparse[i].is_some()).count();
    assert!(
        captured_leaves >= 1,
        "training must capture >= 1 terminal-leaf basis to seed the fill"
    );

    let mut stripped = sparse.clone();
    for &i in &leaves {
        stripped[i] = None;
    }

    let filled = run_census_with_bases(&setup, &comm, 1, &sparse);
    let no_leaf_source = run_census_with_bases(&setup, &comm, 1, &stripped);

    assert!(
        filled.basis_offered >= no_leaf_source.basis_offered + leaves.len() as u64,
        "pool-fill must warm every terminal leaf: offered {} vs stripped {} (>= +{} leaves)",
        filled.basis_offered,
        no_leaf_source.basis_offered,
        leaves.len()
    );
    assert_eq!(
        filled.basis_consistency_failures, 0,
        "every re-tagged filled basis must be accepted (same-pool template, own node_id)"
    );
    assert_eq!(
        filled.per_scenario_cost_bits, no_leaf_source.per_scenario_cost_bits,
        "warm != cold: the moved dispatch vertex must not move the per-scenario cost"
    );

    let filled_4 = run_census_with_bases(&setup, &comm, 4, &sparse);
    assert_eq!(
        filled.per_scenario_cost_bits, filled_4.per_scenario_cost_bits,
        "per-scenario cost must be bit-identical at threads=1 vs threads=4"
    );
}

/// Nodes 1 and 2 get a stored basis one column wider than their LP, so the load
/// drops them while nodes 0 and 3 keep theirs.
#[test]
fn simulation_only_with_partly_dropped_stored_bases_is_bit_identical_across_thread_counts() {
    let case_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/1dtoy");
    let (system, mut setup) = fresh_system_and_setup_with(&case_dir, |config| {
        config.training.stopping_rules =
            Some(vec![StoppingRuleConfig::IterationLimit { limit: 3 }]);
        config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 16 });
    });
    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
        .expect("training must return Ok");
    assert!(
        outcome.error.is_none(),
        "training must not error: {:?}",
        outcome.error
    );

    let policy_dir = tempfile::TempDir::new().expect("TempDir::new");
    let params = CheckpointParams {
        max_iterations: setup.loop_params.max_iterations,
        forward_passes: setup.loop_params.forward_passes,
        seed: setup.loop_params.seed,
    };
    write_checkpoint(policy_dir.path(), &setup, &system, &outcome.result, &params)
        .expect("write_checkpoint must succeed");
    let checkpoint =
        read_policy_checkpoint(policy_dir.path()).expect("read_policy_checkpoint must succeed");

    let mut records = checkpoint.stage_bases.clone();
    for record in records.iter_mut().filter(|r| matches!(r.stage_id, 1 | 2)) {
        let code = record.entries[0].column_status[0];
        record.entries[0].column_status.push(code);
    }
    let slot_maps =
        LoadedSlotMap::for_pools(FullFcfLoadKind::SimulationOnly, &checkpoint.stage_cuts);
    let load = build_basis_cache_from_checkpoint(&records, &slot_maps, &setup);
    let unused = load
        .unused
        .as_ref()
        .expect("the widened records must be reported unused");
    assert_eq!(
        unused.count, 2,
        "exactly the two widened records are dropped"
    );
    assert!(
        0 < unused.count && unused.count < unused.total,
        "some but not all stored bases are dropped: {} of {}",
        unused.count,
        unused.total
    );
    assert!(
        load.cache[1].is_none() && load.cache[2].is_none(),
        "the dropped nodes must have no cached basis"
    );

    enable_simulation_warm_start(&mut setup);
    let one = run_census_with_bases(&setup, &StubComm, 1, &load.cache);
    let four = run_census_with_bases(&setup, &StubComm, 4, &load.cache);

    assert_eq!(
        one.per_scenario_counters, four.per_scenario_counters,
        "per-scenario solver counters must be equal at threads=1 vs threads=4"
    );
    assert!(
        one.results_json == four.results_json,
        "scenario results must be bit-identical at threads=1 vs threads=4"
    );
    assert!(
        one.basis_offered > 0,
        "the fitting nodes must warm-start from their stored bases"
    );
    assert_eq!(
        one.basis_consistency_failures, 0,
        "every offered stored basis must be accepted"
    );
}

/// Value oracle. `branching_tree_setup_enumerated` branches at BOTH
/// interior stages under non-uniform weights (the shape a shape-based
/// admission clause would have rejected — see `extensive_form_oracle.rs`);
/// trained to convergence, its census `mean_cost` must close to the
/// independently-computed extensive-form optimum, never `hot == cold`.
#[test]
fn census_mean_cost_closes_to_extensive_form_value() {
    let setup = branching_tree_setup_enumerated(30);
    let optimum = extensive_form_optimum(&setup);
    let setup = as_enumerated_census(train_census_fixture_to_convergence(setup));

    let comm = StubComm;
    let run = run_census(&setup, &comm, 1);

    assert!(
        census_close(run.summary.mean_cost, optimum),
        "census mean_cost {} must close to the extensive-form optimum {optimum} (gap {})",
        run.summary.mean_cost,
        run.summary.mean_cost - optimum
    );
}

/// Exact mean + variance on the DECOMP K-fan's known per-leaf weights.
/// `k_fan_policy_graph`'s leaf `i` (`1..=k`) carries the declared, non-uniform
/// edge probability `i / Σj` — hand-derived here from the fixture's own
/// documented construction, independent of the engine's plan weights — and
/// `summary.mean_cost`/`std_cost` must equal the weighted `Σ w·c` /
/// `√Σ w(c−μ)²` computed independently in this test from the per-path costs
/// `aggregate_simulation` gathers.
#[test]
fn census_mean_and_variance_match_hand_computed_weighted_formula() {
    let k = 4usize;
    let fixture = k_fan_setup_enumerated(k, 30);
    let setup = as_enumerated_census(train_census_fixture_to_convergence(fixture.setup));

    let comm = StubComm;
    let run = run_census(&setup, &comm, 1);

    assert_eq!(
        run.gathered.len(),
        k,
        "gathered rows must have exactly k entries"
    );
    let total_weight: f64 = (1..=k).map(|i| i as f64).sum();
    let mut costs = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    for (idx, &(scenario_id, cost, weight)) in run.gathered.iter().enumerate() {
        assert_eq!(
            scenario_id, idx as u32,
            "gathered rows must be canonical ascending scenario_id"
        );
        let w = weight.expect("census weight must be populated (Some) under Census weighting");
        let expected_w = (idx + 1) as f64 / total_weight;
        assert!(
            (w - expected_w).abs() < 1e-9,
            "leaf {idx}'s weight {w} must equal the fixture's declared edge probability \
             {expected_w} (= (idx+1)/Σj)"
        );
        costs.push(cost);
        weights.push(w);
    }

    let weight_sum: f64 = weights.iter().sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-9,
        "weights must sum to 1.0, got {weight_sum}"
    );

    let hand_mean: f64 = costs.iter().zip(&weights).map(|(c, w)| c * w).sum();
    let hand_var: f64 = costs
        .iter()
        .zip(&weights)
        .map(|(c, w)| w * (c - hand_mean).powi(2))
        .sum();
    let hand_std = hand_var.sqrt();

    assert!(
        (run.summary.mean_cost - hand_mean).abs() < 1e-9,
        "summary.mean_cost {} must equal the hand-computed Σw·c {hand_mean} within 1e-9",
        run.summary.mean_cost
    );
    assert!(
        (run.summary.std_cost - hand_std).abs() < 1e-9,
        "summary.std_cost {} must equal the hand-computed √Σw(c−μ)² {hand_std} within 1e-9",
        run.summary.std_cost
    );
}

/// Exact mean + variance census oracle on genuinely DISTINCT per-leaf costs.
/// `census_mean_and_variance_match_hand_computed_weighted_formula` above runs on
/// `k_fan_setup_enumerated`, whose deficit-dominated leaves are bit-identical
/// (`ρ = 0` placeholder) — so `Σ w·c = c` for any weight vector and the weighted
/// variance is `≈ 0`, neither assertion has power to catch a mis-weighted or
/// uniform-weighted census. `water_binding_external_fan_setup`'s scarce reservoir
/// and non-zero productivity (`ρ = 0.95`) make each leaf's own inflow bind,
/// producing distinct costs; its leaf `i` (`1..=k`) carries the same declared edge
/// probability `i / Σj` as the k-fan above, hand-derived here independent of the
/// engine's plan weights.
#[test]
fn census_distinct_cost_mean_and_variance_match_hand_computed_weighted_formula() {
    let k = 3usize;
    let fixture = water_binding_external_fan_setup(k, 30);
    let setup = as_enumerated_census(train_census_fixture_to_convergence(fixture));

    let comm = StubComm;
    let run = run_census(&setup, &comm, 1);

    assert_eq!(
        run.gathered.len(),
        k,
        "gathered rows must have exactly k entries"
    );
    let total_weight: f64 = (1..=k).map(|i| i as f64).sum();
    let mut costs = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    for (idx, &(scenario_id, cost, weight)) in run.gathered.iter().enumerate() {
        assert_eq!(
            scenario_id, idx as u32,
            "gathered rows must be canonical ascending scenario_id"
        );
        let w = weight.expect("census weight must be populated (Some) under Census weighting");
        let expected_w = (idx + 1) as f64 / total_weight;
        assert!(
            (w - expected_w).abs() < 1e-9,
            "leaf {idx}'s weight {w} must equal the fixture's declared edge probability \
             {expected_w} (= (idx+1)/Σj)"
        );
        costs.push(cost);
        weights.push(w);
    }

    let weight_sum: f64 = weights.iter().sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-9,
        "weights must sum to 1.0, got {weight_sum}"
    );

    // Non-degeneracy self-check: without this, a fixture that silently degenerated
    // to equal per-leaf costs would leave the mean/variance assertions below vacuous.
    let max_cost = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_cost = costs.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        max_cost - min_cost > 1.0,
        "per-leaf costs must be genuinely distinct (max {max_cost} - min {min_cost} must exceed \
         1.0); a fixture that degenerated to equal costs would make the mean/variance \
         assertions below vacuous: {costs:?}"
    );

    let hand_mean: f64 = costs.iter().zip(&weights).map(|(c, w)| c * w).sum();
    let hand_var: f64 = costs
        .iter()
        .zip(&weights)
        .map(|(c, w)| w * (c - hand_mean).powi(2))
        .sum();
    let hand_std = hand_var.sqrt();

    assert!(
        (run.summary.mean_cost - hand_mean).abs() < 1e-9,
        "summary.mean_cost {} must equal the hand-computed Σw·c {hand_mean} within 1e-9",
        run.summary.mean_cost
    );
    assert!(
        (run.summary.std_cost - hand_std).abs() < 1e-9,
        "summary.std_cost {} must equal the hand-computed √Σw(c−μ)² {hand_std} within 1e-9",
        run.summary.std_cost
    );
    assert!(
        run.summary.std_cost > 0.0,
        "summary.std_cost must be strictly positive on this distinct-cost fixture, got {}",
        run.summary.std_cost
    );
}

/// Dedup correctness + solve count, on a trunk-then-fan graph whose
/// `t_trunk` trunk nodes are shared by every one of the `k` leaves.
///
/// (a) Extract-once identity: every leaf's stage-`t` per-entity row for a
/// shared trunk stage must equal every OTHER leaf's — both are copies of the
/// SAME node's single extracted result, so they must be bit-identical.
/// (b) Dedup-scale: the single-rank solve count must equal the enumerated
/// forward's own `Σ forward_solve_counts` dedup-scale assertion — that
/// quantity is `pub(crate)`-only, but on any admitted enumerated fixture
/// (single-predecessor, one opening per node) `node_prefix_counts` gives
/// exactly `1` per node (`assert_reachable_prefixes_match`'s precondition,
/// `extensive_form_oracle.rs`) — the same equality
/// `forward_solve_counts_k_fan_matches_hand_computed_prefix_counts`
/// (`setup/node_graph.rs`) pins from inside the crate — so their sum equals
/// the node count, proving no per-path re-solve.
#[test]
fn census_shared_trunk_rows_extract_once_and_solve_count_matches_dedup() {
    let t_trunk = 3usize;
    let k = 3usize;
    let fixture = trunk_fan_setup_enumerated(t_trunk, k, 5);
    let setup = as_enumerated_census(train_census_fixture_to_convergence(fixture.setup));

    let comm = StubComm;
    let run = run_census(&setup, &comm, 1);
    assert_eq!(run.results.len(), k, "census must produce exactly k leaves");

    for t in 0..t_trunk {
        let first = &run.results[0].stages[t];
        for other in &run.results[1..] {
            assert_eq!(
                &other.stages[t], first,
                "leaf {}'s stage {t} row must equal leaf {}'s — both extract the same \
                 shared trunk node's single result",
                other.scenario_id, run.results[0].scenario_id
            );
        }
    }

    let prefix_counts =
        node_prefix_counts(&setup.inputs.node_graph).expect("node_prefix_counts must not overflow");
    assert!(
        prefix_counts.iter().all(|&c| c == 1),
        "every node on this admitted (single-predecessor, |Ω|=1) fixture must have exactly \
         one root-to-node prefix: {prefix_counts:?}"
    );
    let expected_solves: u64 = prefix_counts.iter().sum();
    assert_eq!(
        run.actual_lp_solves, expected_solves,
        "single-rank census solve count must equal Σ forward_solve_counts (no per-path re-solve)"
    );
}

/// A [`novomodelo_core::System`] whose only purpose is driving
/// [`SimulationParquetWriter::new`]'s directory/block-hours setup for the
/// byte-comparison — the writer reads only `system.stages()` (block hours)
/// and entity counts, never the policy graph, so this need not reproduce a
/// census fixture's branching structure. Mirrors the single-hydro/single-bus,
/// one-744h-block-per-stage shape every K-fan/branching-tree/trunk-fan fixture
/// in `test_support.rs` documents, parameterized only by stage count.
fn writer_shape_system(n_stages: usize) -> novomodelo_core::System {
    let stages: Vec<_> = (0..n_stages)
        .map(|idx| {
            make_stage(
                idx,
                StageSpec {
                    start_date: NaiveDate::from_ymd_opt(2024, 1, 1).unwrap(),
                    end_date: NaiveDate::from_ymd_opt(2024, 2, 1).unwrap(),
                    season_id: Some(0),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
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
                },
            )
        })
        .collect();
    SystemBuilder::new()
        .stages(stages)
        .build()
        .expect("writer_shape_system: SystemBuilder::build must succeed")
}

/// Write `results`/`gathered`'s `scenario_summary.parquet` and per-entity
/// (hydros) Parquet under a fresh `TempDir`, returning the raw bytes of both
/// — `scenario_summary.parquet` verbatim, the hydros files concatenated in
/// sorted-path order (one file per `scenario_id=NNNN/` Hive partition).
fn write_census_parquet_outputs(
    n_stages: usize,
    results: Vec<SimulationScenarioResult>,
    gathered: &GatheredScenarioCosts,
) -> (Vec<u8>, Vec<u8>) {
    let tmp = tempfile::TempDir::new().expect("tempdir must succeed");
    let system = writer_shape_system(n_stages);
    let mut writer = SimulationParquetWriter::new(tmp.path(), &system)
        .expect("SimulationParquetWriter::new must succeed");
    for scenario in results {
        writer
            .write_scenario(ScenarioWritePayload::from(scenario))
            .expect("write_scenario must succeed");
    }
    let _ = writer.finalize(0);

    let rows: Vec<(u32, Option<f64>, f64)> = gathered
        .iter()
        .map(|&(id, cost, weight)| (id, weight, cost))
        .collect();
    write_scenario_summary(tmp.path(), &rows).expect("write_scenario_summary must succeed");

    let summary_bytes = std::fs::read(tmp.path().join("simulation/scenario_summary.parquet"))
        .expect("read scenario_summary.parquet");

    let hydros_dir = tmp.path().join("simulation/hydros");
    let mut hydro_files: Vec<std::path::PathBuf> = if hydros_dir.is_dir() {
        std::fs::read_dir(&hydros_dir)
            .expect("read_dir simulation/hydros")
            .filter_map(std::result::Result::ok)
            .flat_map(|partition| {
                std::fs::read_dir(partition.path())
                    .expect("read_dir a hydros scenario partition")
                    .filter_map(std::result::Result::ok)
                    .map(|e| e.path())
                    .collect::<Vec<_>>()
            })
            .collect()
    } else {
        Vec::new()
    };
    hydro_files.sort();
    assert!(
        !hydro_files.is_empty(),
        "the writer must have produced at least one simulation/hydros/ parquet file"
    );
    let mut hydro_bytes = Vec::new();
    for f in hydro_files {
        hydro_bytes.extend(std::fs::read(&f).expect("read a hydros parquet file"));
    }

    (summary_bytes, hydro_bytes)
}

/// Thread bit-invariance. For a fixed `K >= 2` census, `mean_cost`/
/// `std_cost` (`to_bits()`), the `scenario_summary.parquet` bytes (including
/// the `probability` column), and a per-entity (hydros) Parquet file must be
/// bit-identical across `--threads 1`, `2`, and `4` — the replicate model's
/// canonical claim-order-independent scatter plus the fixed-order gather-then-
/// sum reduction make the whole output topology-invariant, never merely the
/// aggregate scalars.
#[test]
fn census_output_is_bit_identical_across_thread_counts() {
    let k = 4usize;
    let fixture = k_fan_setup_enumerated(k, 30);
    let setup = as_enumerated_census(train_census_fixture_to_convergence(fixture.setup));
    let n_stages = setup.num_stages();
    let comm = StubComm;

    let mut summaries = Vec::with_capacity(3);
    let mut parquet_outputs = Vec::with_capacity(3);
    for &n_threads in &[1usize, 2, 4] {
        let run = run_census(&setup, &comm, n_threads);
        summaries.push((
            run.summary.mean_cost.to_bits(),
            run.summary.std_cost.to_bits(),
        ));
        parquet_outputs.push(write_census_parquet_outputs(
            n_stages,
            run.results,
            &run.gathered,
        ));
    }

    for n_threads in [2usize, 4] {
        let idx = if n_threads == 2 { 1 } else { 2 };
        assert_eq!(
            summaries[idx], summaries[0],
            "mean_cost/std_cost bit patterns must be identical between threads=1 and \
             threads={n_threads}"
        );
        assert_eq!(
            parquet_outputs[idx].0, parquet_outputs[0].0,
            "scenario_summary.parquet bytes must be identical between threads=1 and \
             threads={n_threads}"
        );
        assert_eq!(
            parquet_outputs[idx].1, parquet_outputs[0].1,
            "the hydros Parquet bytes must be identical between threads=1 and \
             threads={n_threads}"
        );
    }
}

/// Rank-shape invariance of the census SWEEP. Mirrors the forward engine's
/// `enumerated_single_path_2rank_stub_matches_single_rank`: a single-path
/// (`K == 1`) census driven end-to-end through `StudySetup::simulate` must
/// produce bit-identical `mean_cost`/`std_cost` under a single-rank stub and the
/// 2-rank `Rank0Of2` shape. Unlike `census_output_is_bit_identical_across_thread_counts`
/// (threads only, `world_size == 1`) and the `mpi_wire.rs` rank-shape gate
/// (`aggregate_simulation` on hand-built costs, never the sweep), this exercises
/// the full `world_size == 2` sweep pipeline — `assign_scenarios` /
/// `mark_own_paths` / `run_sweep` / `re_expand`, then the gather-then-sum
/// aggregate. `Rank0Of2` is faithful ONLY at `K == 1`, where rank 1's
/// `assign_scenarios` share is empty (the zero it leaves unwritten IS what a
/// genuine rank 1 would send); genuine cross-rank trunk replication is covered
/// by the real-MPI SLURM job, the same ceiling the forward engine's stub carries.
#[test]
fn census_single_path_sweep_bit_identical_across_rank_shapes() {
    let setup = as_enumerated_census(train_census_fixture_to_convergence(
        single_path_enumerated_setup(30),
    ));

    // Power self-checks: `Rank0Of2` is faithful only when rank 1 does zero work,
    // i.e. the census resolves to a single path, and the stub genuinely presents
    // a 2-rank world (never a vacuous size-1 comparison).
    assert_eq!(
        setup.simulation_config().n_scenarios,
        1,
        "single_path fixture must resolve to K == 1 for Rank0Of2 faithfulness"
    );
    assert_eq!(Rank0Of2.size(), 2, "Rank0Of2 must present a 2-rank world");

    let single = run_census(&setup, &StubComm, 1);
    let two_rank = run_census(&setup, &Rank0Of2, 1);

    assert_eq!(
        single.summary.mean_cost.to_bits(),
        two_rank.summary.mean_cost.to_bits(),
        "census mean_cost must be bitwise identical between world_size 1 and 2"
    );
    assert_eq!(
        single.summary.std_cost.to_bits(),
        two_rank.summary.std_cost.to_bits(),
        "census std_cost must be bitwise identical between world_size 1 and 2"
    );
    assert_eq!(
        single.summary.std_cost, 0.0,
        "a single-path census is a degenerate zero-variance distribution"
    );
}

/// Chosen with margin above the first row violation seen without the
/// `no_unnecessary_rebuild_refactor` default option.
const WARM_4REE_ITERATIONS: u32 = 64;

#[test]
fn warm_4ree_solves_meet_every_row() {
    let (_system, mut setup) =
        fresh_system_and_setup_with(Path::new("../../examples/4ree"), |config| {
            config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
                limit: WARM_4REE_ITERATIONS,
            }]);
        });
    enable_simulation_warm_start(&mut setup);
    assert!(
        matches!(setup.simulation_count, SimulationCountRequest::Sampled),
        "examples/4ree must simulate sampled scenarios"
    );

    let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
    let outcome = setup
        .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
        .expect("train must return Ok");
    assert!(
        outcome.error.is_none(),
        "training error: {:?}",
        outcome.error
    );
    assert_eq!(outcome.result.iterations, u64::from(WARM_4REE_ITERATIONS));

    let mut pool = setup
        .create_workspace_pool(&StubComm, 1, ActiveSolver::new)
        .expect("workspace pool");
    let n_scenarios = setup.simulation_config().n_scenarios.max(1) as usize;
    let (result_tx, result_rx) = scenario_result_channel(n_scenarios);
    let drain = std::thread::spawn(move || result_rx.into_iter().count());
    let simulation = setup
        .simulate(
            &mut pool.workspaces,
            &StubComm,
            &result_tx,
            None,
            None,
            &outcome.result.basis_cache,
        )
        .expect("simulate must succeed");
    drop(result_tx);
    assert_eq!(drain.join().expect("drain thread"), n_scenarios);

    let mut violations = BTreeMap::<&str, u64>::new();
    let mut forward_basis_offered = 0_u64;
    for entry in &outcome.result.solver_stats_log {
        *violations.entry(entry.phase).or_default() += entry.delta.row_violations;
        if entry.phase == "forward" {
            forward_basis_offered += entry.delta.basis_offered;
        }
    }
    assert!(forward_basis_offered > 0, "the forward pass must run warm");
    let simulation_delta =
        SolverStatsDelta::aggregate(simulation.solver_stats.iter().map(|(_, _, delta)| delta));
    assert!(
        simulation_delta.basis_offered > 0,
        "the simulation must run warm"
    );
    violations.insert("simulation", simulation_delta.row_violations);

    assert!(
        violations.values().all(|&count| count == 0),
        "every solve must meet its rows; row violations by phase: {violations:?}"
    );
}

mod compact_simulation_outputs {
    use novomodelo_sddp::scenario_result_channel;

    use novomodelo_io::Config;
    use novomodelo_io::config::{
        RawClassConfigEntry, RawSamplingScheme, RawScenarioSourceConfig, SimulationConfig,
        SimulationRowSet, SimulationSelection,
    };
    use novomodelo_sddp::StudySetup;
    use novomodelo_sddp::indexer::CutSlot;
    use novomodelo_sddp::simulation::{SimulationScenarioResult, SimulationStageResult};
    use novomodelo_sddp::test_support::template_structure::state_lag_dims;
    use novomodelo_solver::ActiveSolver;

    use crate::common::in_code_studies::fpha_lag_study;
    use crate::common::stored_cut_oracles::apply_oracle_config;
    use crate::common::{StubComm, build_setup_in_code_with_models, row_layout};

    const LAG_REL_TOL: f64 = 1e-12;
    const NUM_SCENARIOS: u32 = 4;
    const SIMULATION_SEED: i64 = 7;

    pub(super) fn simulate_sampled(setup: &StudySetup) -> Vec<SimulationScenarioResult> {
        let mut pool = setup
            .create_workspace_pool(&StubComm, 1, ActiveSolver::new)
            .expect("workspace pool");
        let (result_tx, result_rx) = scenario_result_channel(NUM_SCENARIOS as usize);
        setup
            .simulate(&mut pool.workspaces, &StubComm, &result_tx, None, None, &[])
            .expect("simulate must succeed");
        drop(result_tx);
        let mut results: Vec<SimulationScenarioResult> = result_rx.into_iter().collect();
        results.sort_by_key(|r| r.scenario_id);
        results
    }

    fn pool_zero_lag_cuts(setup: &StudySetup) -> usize {
        let layout = &setup.training_ctx().cut_state_layouts[0];
        let lag_dims = state_lag_dims(setup.stage_state());
        setup
            .fcf
            .active_cuts(0)
            .filter(|(_, _, coefficients)| {
                coefficients.iter().enumerate().any(|(j, &c)| {
                    c != 0.0 && lag_dims.contains(&layout.global_state_index(CutSlot::new(j)).get())
                })
            })
            .count()
    }

    fn assert_every_stage_has_lags(results: &[SimulationScenarioResult]) {
        for result in results {
            for stage in &result.stages {
                assert!(
                    !stage.inflow_lags.is_empty(),
                    "scenario {} stage {}: no inflow_lags record, so no lag output is read",
                    result.scenario_id,
                    stage.stage_id
                );
            }
        }
    }

    pub(super) fn trained(edit: impl FnOnce(&mut Config)) -> StudySetup {
        let (system, mut config, hydro_models) = fpha_lag_study();
        apply_oracle_config(&mut config);
        config.simulation = SimulationConfig {
            enabled: true,
            io_channel_capacity: 64,
            scenario_source: Some(RawScenarioSourceConfig {
                seed: Some(SIMULATION_SEED),
                inflow: Some(RawClassConfigEntry {
                    scheme: RawSamplingScheme::OutOfSample,
                }),
                ..RawScenarioSourceConfig::default()
            }),
            solver: None,
            selection: Some(SimulationSelection::Sampled {
                num_scenarios: NUM_SCENARIOS,
            }),
            cut_set: SimulationRowSet::All,
        };
        edit(&mut config);
        let mut setup = build_setup_in_code_with_models(system, &config, hydro_models);
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("training must return Ok");
        assert!(
            outcome.error.is_none(),
            "training must not error: {:?}",
            outcome.error
        );
        assert!(
            pool_zero_lag_cuts(&setup) > 0,
            "pool 0 holds no active cut with a nonzero lag coefficient, so a missing lag pin goes unseen"
        );
        setup
    }

    fn simulated() -> (StudySetup, Vec<SimulationScenarioResult>) {
        let setup = trained(|_| {});
        let results = simulate_sampled(&setup);
        assert_eq!(results.len(), NUM_SCENARIOS as usize);
        assert_every_stage_has_lags(&results);
        let first_stage_inflows: Vec<Vec<u64>> = results
            .iter()
            .map(|r| {
                let rows = &r.stages[0].hydros;
                rows.iter()
                    .filter(|h| h.block_id.is_some())
                    .map(|h| {
                        row_layout::hydro_stage_value(rows, h.hydro_id, |row| {
                            row.incremental_inflow_m3s
                        })
                        .to_bits()
                    })
                    .collect()
            })
            .collect();
        assert!(
            first_stage_inflows.windows(2).any(|w| w[0] != w[1]),
            "every scenario draws the same first-stage inflow, so the noise never moves the realized inflow"
        );
        (setup, results)
    }

    #[test]
    fn lag_outputs_carry_the_previous_stage_inflow() {
        let (_, results) = simulated();
        for result in &results {
            for t in 1..result.stages.len() {
                let (previous, stage) = (&result.stages[t - 1], &result.stages[t]);
                for hydro in previous.hydros.iter().filter(|h| h.block_id.is_some()) {
                    let lags = |stage: &SimulationStageResult| {
                        let mut lags: Vec<_> = stage
                            .inflow_lags
                            .iter()
                            .filter(|r| r.hydro_id == hydro.hydro_id)
                            .collect();
                        lags.sort_by_key(|r| r.lag_index);
                        lags.into_iter().map(|r| r.inflow_m3s).collect::<Vec<f64>>()
                    };
                    let (now, before) = (lags(stage), lags(previous));
                    for (l, &got) in now.iter().enumerate() {
                        let want = if l == 0 {
                            row_layout::hydro_stage_value(&previous.hydros, hydro.hydro_id, |row| {
                                row.incremental_inflow_m3s
                            })
                        } else {
                            before[l - 1]
                        };
                        assert!(
                            (got - want).abs() <= LAG_REL_TOL * want.abs().max(1.0),
                            "scenario {} stage {t} hydro {} lag {l}: got {got:?}, want {want:?}",
                            result.scenario_id,
                            hydro.hydro_id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compact_simulation_is_reproducible() {
        let (setup, results) = simulated();
        let again = simulate_sampled(&setup);
        assert_eq!(
            serde_json::to_vec(&results).expect("results serialize"),
            serde_json::to_vec(&again).expect("results serialize"),
            "a second compact simulation on a fresh pool moved a result"
        );
    }
}

mod compact_dcs_simulation {
    use std::num::NonZeroU32;

    use novomodelo_io::config::{SelectionMethod, SimulationRowSet};

    use super::compact_simulation_outputs::{simulate_sampled, trained};

    #[test]
    fn compact_dcs_simulation_is_reproducible() {
        let compact = trained(|config| {
            config.training.cut_selection.selection = Some(SelectionMethod::Dynamic {
                start_iteration: NonZeroU32::MIN,
                seed_window: 2,
                candidate_recency: None,
                max_added_per_round: NonZeroU32::MIN,
                violation_tolerance: None,
            });
            config.simulation.cut_set = SimulationRowSet::Active;
        });
        assert!(
            compact.training_ctx().dcs.is_some(),
            "the compact form has no dynamic cut selection, so no lazy solve runs"
        );
        assert!(
            compact.fcf.active_cuts(0).nth(1).is_some(),
            "pool 0 holds fewer than two active cuts, so the one-per-round limit never forces a second round"
        );
        assert_eq!(
            serde_json::to_vec(&simulate_sampled(&compact)).expect("results serialize"),
            serde_json::to_vec(&simulate_sampled(&compact)).expect("results serialize"),
            "a second compact simulation on a fresh pool moved a result"
        );
    }
}

mod replay_draw {
    use std::collections::BTreeSet;

    use novomodelo_io::config::{
        InflowNonNegativityMethod as CfgInflowMethod, SimulationSelection,
    };
    use novomodelo_sddp::setup::SimulationCountRequest;
    use novomodelo_sddp::simulation::SimulationScenarioResult;

    use crate::common::in_code_studies::historical_par0_study;
    use crate::common::{build_setup_in_code, row_layout, run_simulation};

    const N_WINDOWS: usize = 5;
    const INITIAL_STORAGE_HM3: f64 = 100.0;

    fn records() -> [[f64; 3]; N_WINDOWS] {
        std::array::from_fn(|w| {
            let w = w as f64;
            [10.0 + w, 20.0 + w, 30.0 + w]
        })
    }

    fn simulated(
        request: SimulationCountRequest,
        n_threads: usize,
    ) -> Vec<SimulationScenarioResult> {
        let (system, config) =
            historical_par0_study(&records(), CfgInflowMethod::Truncation, INITIAL_STORAGE_HM3);
        let mut setup = build_setup_in_code(system, &config);
        setup.simulation_count = request;
        let mut results = run_simulation(&mut setup, n_threads);
        results.sort_by_key(|r| r.scenario_id);
        results
    }

    fn incremental_inflows(scenario: &SimulationScenarioResult) -> Vec<f64> {
        scenario
            .stages
            .iter()
            .map(|stage| {
                let block_rows: Vec<_> = stage
                    .hydros
                    .iter()
                    .filter(|h| h.block_id.is_some())
                    .collect();
                let [hydro] = block_rows.as_slice() else {
                    panic!(
                        "stage {} has {} hydro block rows",
                        stage.stage_id,
                        block_rows.len()
                    );
                };
                row_layout::hydro_stage_value(&stage.hydros, hydro.hydro_id, |h| {
                    h.incremental_inflow_m3s
                })
            })
            .collect()
    }

    fn bits(results: &[SimulationScenarioResult]) -> Vec<u64> {
        results
            .iter()
            .flat_map(|scenario| {
                let inflows = incremental_inflows(scenario).into_iter().map(f64::to_bits);
                let costs = scenario
                    .stages
                    .iter()
                    .flat_map(|stage| stage.costs.iter().map(|c| c.total_cost.to_bits()));
                inflows.chain(costs)
            })
            .collect()
    }

    fn assert_scenario_s_reads_window_s(results: &[SimulationScenarioResult]) {
        let windows = records();
        assert_eq!(results.len(), windows.len(), "one scenario per window");
        for (s, (scenario, window)) in results.iter().zip(windows).enumerate() {
            assert_eq!(scenario.scenario_id as usize, s, "scenario ids run 0..N");
            let inflows = incremental_inflows(scenario);
            assert_eq!(
                inflows.len(),
                window.len(),
                "scenario {s}: one inflow per stage"
            );
            for (t, (z, record)) in inflows.into_iter().zip(window).enumerate() {
                assert!(
                    (z - record).abs() <= 1e-9 * record.abs().max(1.0),
                    "scenario {s} stage {t}: incremental inflow {z} must be the record {record}"
                );
            }
        }
    }

    #[test]
    fn replay_request_simulates_window_s_at_scenario_s() {
        let results = simulated(SimulationCountRequest::Replay, 1);
        assert_scenario_s_reads_window_s(&results);
        assert_eq!(
            bits(&results),
            bits(&simulated(SimulationCountRequest::Replay, 3)),
            "1 and 3 threads must agree bit for bit"
        );
    }

    #[test]
    fn a_replay_selection_simulates_each_window_once() {
        let (system, mut config) =
            historical_par0_study(&records(), CfgInflowMethod::Truncation, INITIAL_STORAGE_HM3);
        config.simulation.selection = Some(SimulationSelection::Replay {});
        let mut setup = build_setup_in_code(system, &config);
        let mut results = run_simulation(&mut setup, 1);
        results.sort_by_key(|r| r.scenario_id);
        assert_scenario_s_reads_window_s(&results);
    }

    #[test]
    fn sampled_request_on_the_same_study_repeats_a_window() {
        let results = simulated(SimulationCountRequest::Sampled, 1);
        assert_eq!(results.len(), N_WINDOWS, "one scenario per requested draw");
        let windows_read: BTreeSet<i64> = results
            .iter()
            .map(|scenario| (incremental_inflows(scenario)[0] - 10.0).round() as i64)
            .collect();
        assert!(
            windows_read.len() < N_WINDOWS,
            "the hashed draw read every window once: {windows_read:?}"
        );
    }
}

mod duals_export {
    use std::path::Path;

    use novomodelo_io::config::{DualFamily, DualsExportConfig, SimulationSelection};
    use novomodelo_io::output::policy::{BasisEntry, PolicyBasisRecord, StageStatesPayload};
    use novomodelo_io::output::simulation_writer::{HydroLimitPrices, HydroProductionPrices};
    use novomodelo_io::{
        PolicyCheckpoint, PolicyCutRecord, StageCutsPayload, parse_fpha_hyperplanes,
        read_policy_checkpoint, write_fpha_hyperplanes, write_policy_checkpoint,
    };
    use novomodelo_sddp::scenario_result_channel;
    use std::collections::BTreeMap;

    use novomodelo_sddp::indexer::{BlockIdx, ThermalSys};
    use novomodelo_sddp::policy::full_fcf_load::{FullFcfLoadKind, check_full_fcf_load};
    use novomodelo_sddp::policy::orchestration::{CheckpointParams, write_checkpoint};
    use novomodelo_sddp::simulation::types::{
        SimulationAnticipatedInTransitResult, SimulationStageResult,
    };
    use novomodelo_sddp::test_support::{last_recorded_solution, write_synthetic_boundary, ymd};
    use novomodelo_sddp::{
        BoundaryLoadRequest, StudySetup, inject_boundary_cuts, load_boundary_cuts,
    };
    use novomodelo_solver::ActiveSolver;

    use tempfile::TempDir;

    use super::common::parquet_fixtures::write_seasonal_stats;
    use super::common::{
        StubComm, copy_toy_case, edit_json, fresh_setup_with, fresh_system_and_setup_with,
        row_layout, run_simulation, simulate_policy,
    };

    const D53: &str = "../../examples/deterministic/d53-hydro-cell-min-floor";

    fn simulate_case(
        case: &Path,
        num_scenarios: u32,
        duals: DualsExportConfig,
    ) -> Vec<SimulationStageResult> {
        let mut setup = fresh_setup_with(case, |config| {
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios });
            config.exports.duals = duals;
        });
        run_simulation(&mut setup, 1)
            .into_iter()
            .flat_map(|scenario| scenario.stages)
            .collect()
    }

    fn deck(relative: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
    }

    fn copy_deck(relative: &str) -> TempDir {
        let case = TempDir::new().expect("tempdir");
        copy_toy_case(&deck(relative), case.path());
        case
    }

    fn simulate(duals: DualsExportConfig) -> Vec<SimulationStageResult> {
        let stages = simulate_case(&deck(D53), 1, duals);
        assert!(!stages.is_empty(), "the simulation must return stages");
        for stage in &stages {
            assert!(!stage.hydros.is_empty(), "d53 has a hydro");
            assert!(
                !stage.hydro_bus_generation.is_empty(),
                "d53 has a hydro cell"
            );
            assert!(!stage.thermals.is_empty(), "d53 has a thermal");
            assert!(!stage.exchanges.is_empty(), "d53 has a line");
        }
        stages
    }

    fn every<T>(
        stages: &[SimulationStageResult],
        rows: impl Fn(&SimulationStageResult) -> &[T],
        check: impl Fn(&T) -> bool,
    ) -> bool {
        stages.iter().flat_map(&rows).all(check)
    }

    fn exchange_prices_filled(stages: &[SimulationStageResult]) -> bool {
        every(
            stages,
            |s| &s.exchanges,
            |r| {
                r.direct_exchange_benefit_per_mwh.is_some()
                    && r.reverse_exchange_benefit_per_mwh.is_some()
            },
        )
    }

    #[test]
    fn default_fills_only_the_always_written_prices() {
        let stages = simulate(DualsExportConfig::Default {});

        assert!(every(
            &stages,
            |s| &s.hydros,
            |r| r.limit_prices == HydroLimitPrices::default()
        ));
        assert!(every(
            &stages,
            |s| &s.hydro_bus_generation,
            |r| r.limit_prices == HydroProductionPrices::default()
        ));
        assert!(every(
            &stages,
            |s| &s.thermals,
            |r| r.min_generation_marginal_cost_per_mwh.is_none()
                && r.max_generation_benefit_per_mwh.is_none()
        ));
        assert!(
            exchange_prices_filled(&stages),
            "the exchange prices are always written"
        );
    }

    #[test]
    fn selected_fills_exactly_its_families() {
        let stages = simulate(DualsExportConfig::Selected {
            families: vec![DualFamily::HydroOutflow, DualFamily::ThermalGeneration],
        });

        assert!(every(
            &stages,
            |s| &s.hydros,
            |r| {
                let prices = r.limit_prices;
                if r.block_id.is_none() {
                    return prices == HydroLimitPrices::default();
                }
                prices
                    == HydroLimitPrices {
                        min_outflow_marginal_cost_per_hm3: prices.min_outflow_marginal_cost_per_hm3,
                        max_outflow_benefit_per_hm3: prices.max_outflow_benefit_per_hm3,
                        ..HydroLimitPrices::default()
                    }
                    && prices.min_outflow_marginal_cost_per_hm3.is_some()
                    && prices.max_outflow_benefit_per_hm3.is_some()
            }
        ));
        assert!(every(
            &stages,
            |s| &s.thermals,
            |r| r.min_generation_marginal_cost_per_mwh.is_some()
                && r.max_generation_benefit_per_mwh.is_some()
        ));
        assert!(every(
            &stages,
            |s| &s.hydro_bus_generation,
            |r| r.limit_prices == HydroProductionPrices::default()
        ));
        assert!(exchange_prices_filled(&stages));
    }

    #[test]
    fn all_fills_every_family_the_stage_lp_carries() {
        let stages = simulate(DualsExportConfig::All {});

        assert!(every(
            &stages,
            |s| &s.hydros,
            |r| {
                let prices = r.limit_prices;
                if r.block_id.is_none() {
                    prices.min_storage_marginal_cost_per_hm3.is_some()
                        && prices.max_storage_benefit_per_hm3.is_some()
                } else {
                    prices.min_outflow_marginal_cost_per_hm3.is_some()
                        && prices.max_outflow_benefit_per_hm3.is_some()
                }
            }
        ));
        assert!(every(
            &stages,
            |s| &s.hydro_bus_generation,
            |r| {
                r.limit_prices.min_turbined_marginal_cost_per_hm3.is_some()
                    && r.limit_prices.max_turbined_benefit_per_hm3.is_some()
                    && r.limit_prices
                        .min_generation_marginal_cost_per_mwh
                        .is_some()
            }
        ));
        assert!(every(
            &stages,
            |s| &s.thermals,
            |r| r.min_generation_marginal_cost_per_mwh.is_some()
                && r.max_generation_benefit_per_mwh.is_some()
        ));
        assert!(exchange_prices_filled(&stages));
    }

    const SLACK: f64 = 1e-6;

    const D25: &str = "../../examples/deterministic/d25-discount-rate";

    /// The weights are theta's reduced-cost identity: its objective coefficient is
    /// the discount factor, so the duals of the cut rows sum to it while theta is
    /// above its zero lower bound.
    ///
    /// derived: the factor of d25's 12% annual rate over January 2024,
    /// `1.12^(-31/365.25)`.
    #[test]
    fn the_cut_duals_of_a_stage_sum_to_its_discount_factor() {
        let mut setup = fresh_setup_with(&deck(D25), |config| {
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });
            config.exports.duals = DualsExportConfig::All {};
        });
        let stages: Vec<_> = run_simulation(&mut setup, 1)
            .into_iter()
            .flat_map(|scenario| scenario.stages)
            .collect();

        let discount_factor = 1.12_f64.powf(-31.0 / 365.25);
        let mut zero_weights = 0;
        let mut priced = 0;
        for (stage, pool) in stages.iter().zip(&setup.fcf.pools) {
            let slots: Vec<usize> = stage
                .cut_weights
                .iter()
                .map(|row| usize::try_from(row.slot_index).unwrap())
                .collect();
            let lp_rows: Vec<usize> = pool.active_cuts().map(|(slot, ..)| slot).collect();
            assert_eq!(slots, lp_rows, "stage {} cut rows", stage.stage_id);
            if slots.is_empty() {
                continue;
            }
            priced += 1;
            let sum: f64 = stage.cut_weights.iter().map(|row| row.weight).sum();
            assert!(
                (sum - discount_factor).abs() <= 1e-9,
                "stage {}: the weights sum to {sum}, not {discount_factor}",
                stage.stage_id
            );
            zero_weights += stage
                .cut_weights
                .iter()
                .filter(|row| row.weight == 0.0)
                .count();
        }
        assert!(priced > 0, "some stage must hold cuts");
        assert!(zero_weights > 0, "some cut row must be slack");
    }

    /// Writes `checkpoint` to `dir` with every stored slot `s` moved to `2 * s + 1`.
    fn write_with_slot_gaps(dir: &Path, checkpoint: &PolicyCheckpoint) {
        let moved = |slots: &[u32]| -> Vec<u32> { slots.iter().map(|s| 2 * s + 1).collect() };

        let cuts: Vec<Vec<PolicyCutRecord<'_>>> = checkpoint
            .stage_cuts
            .iter()
            .map(|pool| {
                pool.cuts
                    .iter()
                    .map(|cut| PolicyCutRecord {
                        slot_index: 2 * cut.slot_index + 1,
                        iteration: cut.iteration,
                        forward_pass_index: cut.forward_pass_index,
                        intercept: cut.intercept,
                        coefficients: &cut.coefficients,
                        is_active: cut.is_active,
                        scored: cut.scored,
                        active_count: cut.active_count,
                        last_active_iteration: cut.last_active_iteration,
                    })
                    .collect()
            })
            .collect();
        let stage_cuts: Vec<StageCutsPayload<'_>> = checkpoint
            .stage_cuts
            .iter()
            .zip(&cuts)
            .map(|(pool, cuts)| StageCutsPayload {
                stage_id: pool.stage_id,
                state_dimension: pool.state_dimension,
                capacity: 2 * pool.capacity + 1,
                warm_start_count: pool.warm_start_count,
                cuts,
                populated_count: pool.populated_count,
                entity_manifest: &pool.entity_manifest,
                cost_scale_factor: pool.cost_scale_factor.expect("a written scale"),
                node_id: pool.node_id,
                graph_stage_id: pool.graph_stage_id,
                priced_state_date: pool.priced_state_date,
            })
            .collect();

        let basis_slots: Vec<Vec<Vec<u32>>> = checkpoint
            .stage_bases
            .iter()
            .map(|basis| {
                basis
                    .entries
                    .iter()
                    .map(|e| moved(&e.piece_row_slots))
                    .collect()
            })
            .collect();
        let entries: Vec<Vec<BasisEntry<'_>>> = checkpoint
            .stage_bases
            .iter()
            .zip(&basis_slots)
            .map(|(basis, slots)| {
                basis
                    .entries
                    .iter()
                    .zip(slots)
                    .map(|(entry, piece_row_slots)| BasisEntry {
                        scenario: entry.scenario,
                        column_status: &entry.column_status,
                        row_status: &entry.row_status,
                        piece_row_slots,
                    })
                    .collect()
            })
            .collect();
        let stage_bases: Vec<PolicyBasisRecord<'_>> = checkpoint
            .stage_bases
            .iter()
            .zip(&entries)
            .map(|(basis, entries)| PolicyBasisRecord {
                stage_id: basis.stage_id,
                iteration: basis.iteration,
                entries,
            })
            .collect();

        let state_slots: Vec<Vec<u32>> = checkpoint
            .stage_states
            .iter()
            .map(|states| moved(&states.slots))
            .collect();
        let stage_states: Vec<StageStatesPayload<'_>> = checkpoint
            .stage_states
            .iter()
            .zip(&state_slots)
            .map(|(states, slots)| StageStatesPayload {
                stage_id: states.stage_id,
                node_id: states.node_id,
                state_dimension: states.state_dimension,
                count: states.count,
                data: &states.data,
                entity_manifest: &states.entity_manifest,
                slots,
            })
            .collect();

        write_policy_checkpoint(
            dir,
            &stage_cuts,
            &stage_bases,
            &checkpoint.metadata,
            &stage_states,
        )
        .expect("write the renumbered policy");
    }

    /// A simulation-only load packs the records, and each row still names the slot
    /// its record holds in the policy files.
    #[test]
    fn cut_weights_name_the_slots_of_a_loaded_policy_with_gaps() {
        let build = || {
            fresh_system_and_setup_with(&deck(D53), |config| {
                config.simulation.enabled = true;
                config.simulation.selection =
                    Some(SimulationSelection::Sampled { num_scenarios: 1 });
                config.exports.duals = DualsExportConfig::All {};
            })
        };
        let policies = TempDir::new().expect("tempdir");
        let trained_dir = policies.path().join("trained");
        let gapped_dir = policies.path().join("gapped");

        let (system, mut setup) = build();
        let mut solver = ActiveSolver::new().expect("solver");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("train");
        assert!(outcome.error.is_none());
        let params = CheckpointParams {
            max_iterations: setup.loop_params.max_iterations,
            forward_passes: setup.loop_params.forward_passes,
            seed: setup.loop_params.seed,
        };
        write_checkpoint(&trained_dir, &setup, &system, &outcome.result, &params)
            .expect("write_checkpoint");
        let checkpoint = read_policy_checkpoint(&trained_dir).expect("read the trained policy");
        write_with_slot_gaps(&gapped_dir, &checkpoint);

        let rows = |policy_dir: &Path| -> Vec<(u32, u32, u64)> {
            let (system, mut setup) = build();
            let (fcf, result) = check_full_fcf_load(
                FullFcfLoadKind::SimulationOnly,
                policy_dir,
                &system,
                &setup,
                &mut |_| {},
            )
            .expect("the policy loads")
            .into_simulation_policy();
            setup.replace_fcf(fcf);
            simulate_policy(&mut setup, &result)
                .into_iter()
                .flat_map(|scenario| scenario.stages)
                .flat_map(|stage| stage.cut_weights)
                .map(|row| (row.stage_id, row.slot_index, row.weight.to_bits()))
                .collect()
        };
        let trained = rows(&trained_dir);
        assert!(trained.len() > 1, "the policy must hold several cut rows");
        let expected: Vec<_> = trained
            .iter()
            .map(|&(stage, slot, weight)| (stage, 2 * slot + 1, weight))
            .collect();
        assert_eq!(rows(&gapped_dir), expected);
    }

    const D13: &str = "../../examples/deterministic/d13-generic-constraint";
    /// derived: d13's `generic_constraints.json`, constraint 1 (`cap_T0`), whose
    /// slack is priced `per_hour`.
    const CAP_T0_PENALTY: f64 = 5_000.0;
    /// derived: d13's `generic_constraint_bounds.parquet`, `cap_T0`'s upper bound
    /// at both stages.
    const CAP_T0_MW: f64 = 10.0;
    const D54: &str = "../../examples/deterministic/d54-range-constraint";
    /// derived: d54's `generic_constraint_bounds.parquet`, `band_T0`'s lower bound
    /// at both stages; its slack is priced `per_hour` at `CAP_T0_PENALTY` too.
    const BAND_T0_FLOOR_MW: f64 = 35.0;

    fn simulate_d13(duals: DualsExportConfig) -> Vec<SimulationStageResult> {
        let stages = simulate_case(&deck(D13), 1, duals);
        assert!(
            stages.iter().all(|s| !s.generic_violations.is_empty()),
            "d13 has a generic constraint row at every stage"
        );
        stages
    }

    /// derived: a violated row has a basic slack, whose zero reduced cost makes
    /// the row dual its penalty; the penalty is lowered below the 950 the cap
    /// would otherwise price at, so the cap is violated and its upper bound is
    /// worth exactly the penalty.
    #[test]
    fn a_violated_generic_upper_bound_is_priced_at_its_slack_penalty() {
        const LOWERED_PENALTY: f64 = 500.0;
        let room = copy_deck(D13);
        edit_json(
            &room.path().join("constraints/generic_constraints.json"),
            |deck| {
                deck["constraints"][0]["slack"]["penalty"] = serde_json::json!(LOWERED_PENALTY);
            },
        );
        let stages = simulate_case(room.path(), 1, DualsExportConfig::Default {});

        let mut violated = 0;
        for violation in stages.iter().flat_map(|s| &s.generic_violations) {
            assert!(
                violation.slack_value > SLACK,
                "{violation:?} is not violated"
            );
            assert_price(
                violation.bound_upper_benefit,
                LOWERED_PENALTY,
                "violated cap upper benefit",
            );
            assert!(violation.bound_lower_marginal_cost.is_none());
            violated += 1;
        }
        assert!(violated > 0, "d13 has generic rows");
    }

    /// A one-scenario simulation under `default` and the unscaled solution of its last
    /// stage solve.
    struct LastSolve {
        setup: StudySetup,
        stages: Vec<SimulationStageResult>,
        dual: Vec<f64>,
        reduced_cost: Vec<f64>,
    }

    fn simulate_keeping_the_last_solve(case: &Path) -> LastSolve {
        let mut setup = fresh_setup_with(case, |config| {
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });
        });
        let mut solver = ActiveSolver::new().expect("ActiveSolver::new must succeed");
        let outcome = setup
            .train(&mut solver, &StubComm, 1, ActiveSolver::new, None, None)
            .expect("train must return Ok");
        assert!(
            outcome.error.is_none(),
            "training error: {:?}",
            outcome.error
        );
        let mut pool = setup
            .create_workspace_pool(&StubComm, 1, ActiveSolver::new)
            .expect("workspace pool");
        let (result_tx, result_rx) = scenario_result_channel(1);
        let drain = std::thread::spawn(move || result_rx.into_iter().collect::<Vec<_>>());
        setup
            .simulate(
                &mut pool.workspaces,
                &StubComm,
                &result_tx,
                None,
                None,
                &outcome.result.basis_cache,
            )
            .expect("simulate must succeed");
        drop(result_tx);
        let scenarios = drain.join().expect("drain thread");
        assert_eq!(scenarios.len(), 1);
        let (dual, reduced_cost) = last_recorded_solution(&pool.workspaces[0]);
        LastSolve {
            setup,
            stages: scenarios.into_iter().flat_map(|s| s.stages).collect(),
            dual: dual.to_vec(),
            reduced_cost: reduced_cost.to_vec(),
        }
    }

    /// The row duals and reduced costs the extraction reads close the stage LP:
    /// `d_j = c_j − Σ_i a_ij·π_i` for every column of d13's last stage, which
    /// holds a hydro, a thermal, a line and a generic row and no cut row. `c` and
    /// `A` are unscaled from the template (`c̃_j/s_j`, `ã_ij/(r_i·s_j)`), so a
    /// dual multiplied by its row scale or a reduced cost multiplied by its
    /// column scale fails it.
    #[test]
    fn the_recorded_duals_close_the_stage_lp_column_by_column() {
        let LastSolve {
            setup,
            dual,
            reduced_cost,
            ..
        } = simulate_keeping_the_last_solve(&deck(D13));

        let templates = &setup.inputs.stage_data.stage_templates.templates;
        let template = templates.last().expect("d13 has stages");
        assert_eq!(reduced_cost.len(), template.num_cols);
        assert_eq!(
            dual.len(),
            template.num_rows,
            "the last stage loads no cut row"
        );
        let scale = |scales: &[f64], i: usize| scales.get(i).copied().unwrap_or(1.0);

        let mut priced_cols = 0;
        for (col, &reduced) in reduced_cost.iter().enumerate() {
            let col_scale = scale(&template.col_scale, col);
            let start = usize::try_from(template.col_starts[col]).expect("start fits usize");
            let end = usize::try_from(template.col_starts[col + 1]).expect("end fits usize");
            let cost = template.objective[col] / col_scale;
            let mut row_terms = 0.0;
            let mut magnitude = cost.abs();
            for k in start..end {
                let row = usize::try_from(template.row_indices[k]).expect("row fits usize");
                let entry = template.values[k] / (scale(&template.row_scale, row) * col_scale);
                row_terms += entry * dual[row];
                magnitude += (entry * dual[row]).abs();
            }
            let gap = (cost - row_terms - reduced).abs();
            assert!(
                gap <= 1e-6 * magnitude.max(1.0),
                "column {col}: c − Aᵀπ = {} but the reduced cost is {reduced} (gap {gap:e})",
                cost - row_terms,
            );
            priced_cols += usize::from(reduced != 0.0);
        }
        assert!(dual.iter().any(|&y| y != 0.0), "some row must carry a dual");
        assert!(priced_cols > 0, "some column must carry a reduced cost");
    }

    /// The water and load balances keep their prices: exporting every dual
    /// family leaves `water_value_per_hm3` and `spot_price` bit for bit as
    /// `default` writes them, on every hydro, bus, stage and block of d13.
    #[test]
    fn exporting_every_family_keeps_the_balance_prices_bit_for_bit() {
        let default = simulate_d13(DualsExportConfig::Default {});
        let all = simulate_d13(DualsExportConfig::All {});
        assert_eq!(default.len(), all.len());
        assert!(
            default.iter().all(|s| s.cut_weights.is_empty())
                && all.iter().any(|s| !s.cut_weights.is_empty()),
            "only all writes the cut weights"
        );
        let mut compared = 0;
        for (d, a) in default.iter().zip(&all) {
            assert_eq!(d.hydros.len(), a.hydros.len());
            assert_eq!(d.buses.len(), a.buses.len());
            for (dh, ah) in d.hydros.iter().zip(&a.hydros) {
                assert_eq!(
                    dh.water_value_per_hm3.map(f64::to_bits),
                    ah.water_value_per_hm3.map(f64::to_bits),
                    "stage {} hydro {} block {:?}",
                    d.stage_id,
                    dh.hydro_id,
                    dh.block_id
                );
                compared += 1;
            }
            for (db, ab) in d.buses.iter().zip(&a.buses) {
                assert_eq!(
                    db.spot_price.to_bits(),
                    ab.spot_price.to_bits(),
                    "stage {} bus {} block {:?}",
                    d.stage_id,
                    db.bus_id,
                    db.block_id
                );
                compared += 1;
            }
        }
        assert!(compared > 0, "d13 has hydros and buses to compare");
    }

    const D51: &str = "../../examples/deterministic/d51-split-plant-two-bus";

    fn simulate_d51(duals: DualsExportConfig) -> Vec<SimulationStageResult> {
        simulate_case(&deck(D51), 1, duals)
    }

    /// Every row of `fpha_active_planes`, its price as bits.
    fn plane_rows(stages: &[SimulationStageResult]) -> Vec<(u32, u32, i32, i32, i32, u64)> {
        stages
            .iter()
            .flat_map(|stage| &stage.fpha_active_planes)
            .map(|row| {
                (
                    row.stage_id,
                    row.block_id,
                    row.hydro_id,
                    row.bus_id,
                    row.plane_id,
                    row.plane_benefit_per_mwh.to_bits(),
                )
            })
            .collect()
    }

    #[test]
    fn fpha_active_planes_reports_declared_plane_ids() {
        let case = copy_deck(D51);
        let planes_path = case.path().join("system/fpha_hyperplanes.parquet");
        let mut planes = parse_fpha_hyperplanes(&planes_path).expect("parse the planes");
        let mut declared: BTreeMap<(i32, Option<i32>), BTreeMap<i32, i32>> = BTreeMap::new();
        for plane in &mut planes {
            let renumbered = declared
                .entry((plane.hydro_id.0, plane.stage_id))
                .or_default();
            let id = 10 << renumbered.len();
            renumbered.insert(plane.plane_id, id);
            plane.plane_id = id;
        }
        write_fpha_hyperplanes(&planes_path, &planes).expect("write the planes");

        let shipped = simulate_d51(DualsExportConfig::All {});
        let renumbered = simulate_case(case.path(), 1, DualsExportConfig::All {});

        let expected: Vec<_> = plane_rows(&shipped)
            .into_iter()
            .map(|(stage, block, hydro, bus, plane, price)| {
                let stage_key = i32::try_from(stage).unwrap();
                let ids = declared
                    .get(&(hydro, Some(stage_key)))
                    .or_else(|| declared.get(&(hydro, None)))
                    .expect("the plant declares planes at the stage");
                (stage, block, hydro, bus, ids[&plane], price)
            })
            .collect();
        assert_eq!(plane_rows(&renumbered), expected);
    }

    /// d51 with its planes declared in reverse and bus 1 short at 800, so a plane other
    /// than the first binds and the two cells have different prices.
    ///
    /// derived: the generation of a cell has no cost, so its plane prices sum to the
    /// spot price of its bus plus the price of its minimum less that of its maximum.
    #[test]
    fn the_active_planes_of_a_cell_sum_to_the_price_of_its_generation() {
        let case = copy_deck(D51);
        edit_json(&case.path().join("system/buses.json"), |deck| {
            deck["buses"][1]["deficit_segments"][0]["cost"] = serde_json::json!(800.0);
        });
        let planes_path = case.path().join("system/fpha_hyperplanes.parquet");
        let mut planes = parse_fpha_hyperplanes(&planes_path).expect("parse the planes");
        let last = planes
            .iter()
            .map(|plane| plane.plane_id)
            .max()
            .expect("planes");
        assert!(last > 0, "d51 declares several planes");
        for plane in &mut planes {
            plane.plane_id = last - plane.plane_id;
        }
        write_fpha_hyperplanes(&planes_path, &planes).expect("write the planes");

        let stages = simulate_case(case.path(), 1, DualsExportConfig::All {});
        let mut last_is_active = false;
        for stage in &stages {
            let mut sums: BTreeMap<(u32, i32, i32), f64> = BTreeMap::new();
            for row in &stage.fpha_active_planes {
                assert!(row.plane_benefit_per_mwh != 0.0, "{row:?} is not active");
                last_is_active |= row.plane_id == last;
                *sums
                    .entry((row.block_id, row.hydro_id, row.bus_id))
                    .or_default() += row.plane_benefit_per_mwh;
            }
            let mut spots = Vec::new();
            for cell in &stage.hydro_bus_generation {
                let block = cell.block_id.expect("a cell row is per block");
                let spot = stage
                    .buses
                    .iter()
                    .find(|bus| bus.bus_id == cell.bus_id && bus.block_id == cell.block_id)
                    .expect("the cell's bus")
                    .spot_price;
                let expected = spot
                    + cell
                        .limit_prices
                        .min_generation_marginal_cost_per_mwh
                        .unwrap()
                    - cell.limit_prices.max_generation_benefit_per_mwh.unwrap();
                let sum = sums
                    .remove(&(block, cell.hydro_id, cell.bus_id))
                    .unwrap_or(0.0);
                assert!(
                    (sum - expected).abs() <= 1e-9 * spot.abs(),
                    "stage {} block {block} bus {}: the planes sum to {sum}, not {expected}",
                    stage.stage_id,
                    cell.bus_id
                );
                spots.push(sum);
            }
            assert!(sums.is_empty(), "planes of no cell: {sums:?}");
            if stage.stage_id == 0 {
                assert_ne!(spots[0], spots[1], "the cells must have different prices");
            }
        }
        assert!(last_is_active, "the last declared plane must bind");
    }

    #[test]
    fn the_plane_and_weight_tables_each_follow_their_own_family() {
        let filled = |duals| {
            let stages = simulate_d51(duals);
            (
                stages.iter().any(|s| !s.fpha_active_planes.is_empty()),
                stages.iter().any(|s| !s.cut_weights.is_empty()),
            )
        };
        let selected = |family| DualsExportConfig::Selected {
            families: vec![family],
        };

        assert_eq!(filled(DualsExportConfig::Default {}), (false, false));
        assert_eq!(
            filled(selected(DualFamily::FphaActivePlanes)),
            (true, false)
        );
        assert_eq!(filled(selected(DualFamily::CutWeights)), (false, true));
    }

    const D44: &str = "../../examples/deterministic/d44-travel-time-substage";

    fn simulate_d44(duals: DualsExportConfig) -> Vec<SimulationStageResult> {
        simulate_case(&deck(D44), 1, duals)
    }

    /// derived: d44's travel-time arc holds water in transit at stage 0 only, so
    /// the bucket's definition row carries the value of that water, signed like
    /// `water_value_per_hm3`, and no row exists at stage 1.
    #[test]
    fn in_transit_water_has_the_value_of_its_lag_row() {
        let stages = simulate_d44(DualsExportConfig::Default {});
        let value_at = |stage: usize| -> Vec<Option<f64>> {
            stages[stage]
                .transit_buckets
                .iter()
                .map(|b| b.in_transit_water_value_per_hm3)
                .collect()
        };
        let first = value_at(0);
        assert!(!first.is_empty(), "d44 has transit buckets at stage 0");
        assert_price(first[0], -10.0, "stage 0 in-transit water value");
        assert!(
            value_at(1).iter().all(Option::is_none),
            "stage 1 has no bucket row"
        );
    }

    /// d47 with U1 feeding K, a copy of J, so U2's water reaches J at lags 1 and 2
    /// and U1's reaches K at lag 1. `mwh_per_hm3[p][t]` is the productivity of J
    /// (`p = 0`) and K (`p = 1`) at stage `t`.
    fn d47_with_two_confluences(mwh_per_hm3: [[f64; 3]; 2]) -> TempDir {
        const MWH_PER_HM3_TO_MW_PER_M3S: f64 = 0.0036;
        let case = copy_deck("../../examples/deterministic/d47-travel-time-confluence");
        edit_json(&case.path().join("system/hydros.json"), |deck| {
            let hydros = deck["hydros"].as_array_mut().expect("hydros");
            hydros[0]["downstream_id"] = 3.into();
            let mut k = hydros[2].clone();
            k["id"] = 3.into();
            k["name"] = "K".into();
            k["operational_start_date"] = "2020-01-04".into();
            hydros.push(k);
        });
        edit_json(
            &case.path().join("system/hydro_production_models.json"),
            |deck| {
                let models = deck["production_models"].as_array_mut().expect("models");
                models.truncate(2);
                for (hydro_id, by_stage) in [2, 3].into_iter().zip(mwh_per_hm3) {
                    let ranges: Vec<_> = by_stage
                        .into_iter()
                        .enumerate()
                        .map(|(stage, mwh)| {
                            serde_json::json!({
                                "start_stage_id": stage,
                                "end_stage_id": stage,
                                "model": "constant_productivity",
                                "productivity_mw_per_m3s": mwh * MWH_PER_HM3_TO_MW_PER_M3S,
                            })
                        })
                        .collect();
                    models.push(serde_json::json!({
                        "hydro_id": hydro_id,
                        "selection_mode": "stage_ranges",
                        "stage_ranges": ranges,
                    }));
                }
            },
        );
        edit_json(&case.path().join("boundary_conditions.json"), |boundary| {
            boundary["hydros"]
                .as_array_mut()
                .expect("hydros")
                .push(serde_json::json!({"hydro_id": 3, "storage_hm3": 0.0}));
        });
        let no_inflow: Vec<_> = (0..4)
            .flat_map(|hydro| (0..3).map(move |stage| (hydro, stage, 0.0, 0.0)))
            .collect();
        write_seasonal_stats(
            &case.path().join("scenarios/inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &no_inflow,
        );
        case
    }

    /// derived: J and K store nothing, so a hm3 in transit is worth the generation
    /// of its plant at its arrival stage, at the cost 10 of the marginal thermal. A
    /// lag that arrives after the study has no row.
    #[test]
    fn in_transit_water_is_priced_per_plant_and_lag() {
        const THERMAL_COST: f64 = 10.0;
        const MWH_PER_HM3: [[f64; 3]; 2] = [[1.0, 2.0, 3.0], [1.0, 4.0, 5.0]];
        let case = d47_with_two_confluences(MWH_PER_HM3);
        let stages = simulate_case(case.path(), 1, DualsExportConfig::Default {});
        assert_eq!(stages.len(), 3, "d47 has three stages");
        for (t, stage) in stages.iter().enumerate() {
            let buckets: Vec<_> = stage
                .transit_buckets
                .iter()
                .map(|b| (b.hydro_id, b.lag))
                .collect();
            assert_eq!(buckets, [(2, 1), (2, 2), (3, 1)], "stage {t}");
            for (bucket, (plant, lag)) in stage.transit_buckets.iter().zip([(0, 1), (0, 2), (1, 1)])
            {
                let at = format!("stage {t} hydro {} lag {lag}", bucket.hydro_id);
                let value = bucket.in_transit_water_value_per_hm3;
                match MWH_PER_HM3[plant].get(t + lag) {
                    Some(mwh) => assert_price(value, -THERMAL_COST * mwh, &at),
                    None => assert_eq!(value, None, "{at}"),
                }
            }
        }
    }

    /// The `(generation of thermal 0, lower price, upper price)` of every block row
    /// of a d13-shaped deck at `case`, whose one constraint bounds thermal 0 in every
    /// block of every stage.
    fn thermal0_rows(case: &Path) -> Vec<(f64, Option<f64>, Option<f64>)> {
        let rows: Vec<_> = simulate_case(case, 2, DualsExportConfig::All {})
            .into_iter()
            .flat_map(|stage| {
                let blocks: Vec<_> = stage
                    .thermals
                    .iter()
                    .filter(|t| t.thermal_id == 0)
                    .map(|t| t.block_id)
                    .collect();
                let priced: Vec<_> = stage
                    .generic_violations
                    .iter()
                    .map(|row| row.block_id)
                    .collect();
                assert_eq!(priced, blocks, "generic rows of stage {}", stage.stage_id);
                stage
                    .generic_violations
                    .iter()
                    .map(|row| {
                        let generation = stage
                            .thermals
                            .iter()
                            .find(|t| t.thermal_id == 0 && t.block_id == row.block_id)
                            .expect("thermal 0 dispatches on every block")
                            .generation_mw;
                        let generation = row_layout::held(generation);
                        (
                            generation,
                            row.bound_lower_marginal_cost,
                            row.bound_upper_benefit,
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert!(!rows.is_empty(), "the deck writes generic rows");
        rows
    }

    /// A generic row prices only where it binds, never past its slack penalty,
    /// on the side of the bound that binds, and not at all where it is inactive.
    /// d13 caps thermal 0 at 10 MW, and as shipped every row sits on the cap and
    /// is worth 950 per MW of cap; with thermal 0 limited to 8 MW no row reaches it.
    /// d54 floors thermal 0 at 35 MW, which its 30 MW thermal cannot reach, so the
    /// floor is violated and priced at the penalty. A d13 copy whose row is
    /// inactive prices neither side.
    #[test]
    fn a_generic_row_prices_only_where_it_binds() {
        let d13 = Path::new(env!("CARGO_MANIFEST_DIR")).join(D13);
        for (generation, lower, upper) in thermal0_rows(&d13) {
            assert!(
                (generation - CAP_T0_MW).abs() <= SLACK,
                "{generation} is off the cap"
            );
            assert!(lower.is_none(), "d13 has no lower bound");
            assert_price(upper, 950.0, "binding cap upper benefit");
        }

        let room = copy_deck(D13);
        edit_json(&room.path().join("system/thermals.json"), |deck| {
            deck["thermals"][0]["generation"]["max_mw"] = serde_json::json!(8.0);
        });
        for (generation, lower, upper) in thermal0_rows(room.path()) {
            assert!(generation <= 8.0 + SLACK, "thermal 0 is limited to 8 MW");
            assert!(lower.is_none());
            let upper = upper.expect("the cap side is priced");
            assert!(
                upper.abs() <= SLACK && upper.is_sign_positive(),
                "a cap with room prices: {upper}"
            );
        }

        let d54 = Path::new(env!("CARGO_MANIFEST_DIR")).join(D54);
        for (generation, lower, upper) in thermal0_rows(&d54) {
            assert!(
                generation < BAND_T0_FLOOR_MW,
                "{generation} reaches the floor"
            );
            assert_price(lower, CAP_T0_PENALTY, "violated floor lower marginal cost");
            assert!(
                upper.is_none_or(|u| u.abs() <= SLACK),
                "the cap side is idle"
            );
        }

        let inactive = copy_deck(D13);
        edit_json(
            &inactive.path().join("constraints/generic_constraints.json"),
            |deck| {
                deck["constraints"][0]["active_when"] = serde_json::json!("bus_load_value(0) < 0");
            },
        );
        for (_, lower, upper) in thermal0_rows(inactive.path()) {
            assert!(
                lower.is_none() && upper.is_none(),
                "an inactive row prices nothing"
            );
        }
    }

    #[test]
    fn the_cut_weights_are_the_same_on_one_and_four_threads() {
        let rows = |threads| {
            let case = Path::new(env!("CARGO_MANIFEST_DIR")).join(D13);
            let mut setup = fresh_setup_with(&case, |config| {
                config.simulation.enabled = true;
                config.simulation.selection =
                    Some(SimulationSelection::Sampled { num_scenarios: 8 });
                config.exports.duals = DualsExportConfig::All {};
            });
            let mut rows: Vec<_> = run_simulation(&mut setup, threads)
                .into_iter()
                .flat_map(|scenario| {
                    let id = scenario.scenario_id;
                    scenario.stages.into_iter().flat_map(move |stage| {
                        stage.cut_weights.into_iter().map(move |row| {
                            (id, row.stage_id, row.slot_index, row.weight.to_bits())
                        })
                    })
                })
                .collect();
            rows.sort_unstable();
            rows
        };

        let one = rows(1);
        assert!(!one.is_empty(), "d13 writes cut weights under all");
        assert_eq!(one, rows(4));
    }

    fn assert_price(actual: Option<f64>, expected: f64, what: &str) {
        let actual = actual.unwrap_or_else(|| panic!("{what} is null"));
        assert!(
            (actual - expected).abs() <= 1e-6 * expected.abs(),
            "{what}: {actual} against {expected}"
        );
        assert!(
            actual != 0.0 || actual.is_sign_positive(),
            "{what} is a negative zero"
        );
    }

    const D04: &str = "../../examples/deterministic/d04-transmission";

    /// derived: each price is the cost difference across its limit. Bus 1 is in
    /// deficit at 1000 and H0 serves bus 0 at its turbined cost 0.01, so one more `MWh`
    /// of direct capacity saves `1000 - 0.01 - 0.01`, the last term the exchange cost,
    /// and one `MWh` forced from the thermal of cost 50 at bus 0 costs `50 - 0.01` more.
    #[test]
    fn exchange_and_thermal_prices_of_d04() {
        let stages = simulate_case(&deck(D04), 1, DualsExportConfig::All {});
        assert_eq!(stages.len(), 2, "d04 has two stages");
        for stage in &stages {
            for row in &stage.exchanges {
                let at = format!("stage {} exchange", row.stage_id);
                assert_price(
                    row.direct_exchange_benefit_per_mwh,
                    1000.0 - 0.01 - 0.01,
                    &format!("{at} direct benefit"),
                );
                assert_price(
                    row.reverse_exchange_benefit_per_mwh,
                    0.0,
                    &format!("{at} reverse benefit"),
                );
            }
            for row in &stage.thermals {
                let at = format!("stage {} thermal", row.stage_id);
                assert_price(
                    row.min_generation_marginal_cost_per_mwh,
                    50.0 - 0.01,
                    &format!("{at} minimum"),
                );
                assert_price(
                    row.max_generation_benefit_per_mwh,
                    0.0,
                    &format!("{at} maximum"),
                );
            }
            assert!(!stage.exchanges.is_empty() && !stage.thermals.is_empty());
        }
    }

    const D08: &str = "../../examples/deterministic/d08-evaporation";
    /// hm³ per (m³/s)·h.
    const HM3_PER_M3S_HOUR: f64 = 0.0036;

    /// derived: a hm³ of d08 displaces `1/0.0036` `MWh` of the thermal of cost 50. The
    /// stage-0 hm³ is worth less: the mean storage of each stage evaporates, so it
    /// loses half of stage 0's share when stored and half of stage 1's when it enters.
    /// On d51's stage 0 energy is at the deficit cost 1000 and plane
    /// `0.80·q + 0.002·v` binds, so a hm³ turbined yields `0.80/0.0036` `MWh` less the
    /// turbined cost, and a hm³ kept yields the head of half its volume over 730 h. On
    /// its stage 1 the thermal of cost 200 is marginal, and a hydro `MWh` takes
    /// `1/(0.80 - head)` m³/s·h at the turbined cost 0.01, where `head` is the
    /// generation that each m³/s drawn loses over the stage; bus 1 also pays the
    /// exchange cost to reach the thermal's bus.
    #[test]
    fn hydro_prices_of_d08_and_d51() {
        const STAGE_HOURS: f64 = 730.0;
        const THERMAL_COST: f64 = 50.0;
        const AREA_SLOPE_KM2_PER_HM3: f64 = 0.005;
        const EVAPORATION_MM: f64 = 100.0;
        let evaporated_share = |calendar_hours: f64| {
            STAGE_HOURS * HM3_PER_M3S_HOUR * EVAPORATION_MM * AREA_SLOPE_KM2_PER_HM3
                / (3.6 * calendar_hours)
        };
        let last = THERMAL_COST / HM3_PER_M3S_HOUR;
        let first =
            last * (1.0 - evaporated_share(696.0) / 2.0) / (1.0 + evaporated_share(744.0) / 2.0);

        let d08 = simulate_case(&deck(D08), 1, DualsExportConfig::All {});
        assert_eq!(d08.len(), 2, "d08 has two stages");
        for (stage, expected) in d08.iter().zip([first, last]) {
            let hydro_id = stage.hydros[0].hydro_id;
            assert_eq!(
                stage.hydros.len(),
                2,
                "d08 has one hydro and one block: a stage row and a block row"
            );
            let at = format!("d08 stage {}", stage.hydros[0].stage_id);
            assert_price(
                Some(row_layout::hydro_value_at_block(
                    &stage.hydros,
                    hydro_id,
                    0,
                    |r| r.limit_prices.evaporation_marginal_cost_per_hm3,
                )),
                expected,
                &format!("{at} evaporation"),
            );
            assert_price(
                Some(-row_layout::hydro_value_at_block(
                    &stage.hydros,
                    hydro_id,
                    0,
                    |r| r.water_value_per_hm3,
                )),
                expected,
                &format!("{at} negated water value"),
            );
        }

        let d51 = simulate_d51(DualsExportConfig::All {});
        let turbined =
            (0.80 * 1000.0 - 0.01) / HM3_PER_M3S_HOUR - 1000.0 * STAGE_HOURS * 0.002 / 2.0;
        let d51_blocks: Vec<_> =
            row_layout::hydro_block_rows(&d51[0].hydros, d51[0].hydros[0].hydro_id).collect();
        assert!(!d51_blocks.is_empty(), "d51 stage 0 has hydro block rows");
        for row in d51_blocks {
            assert_price(
                row.limit_prices.production.max_turbined_benefit_per_hm3,
                turbined,
                &format!(
                    "d51 stage 0 block {:?} plant turbined maximum",
                    row.block_id
                ),
            );
        }
        let head = HM3_PER_M3S_HOUR * STAGE_HOURS * 0.002 / 2.0;
        assert_eq!(d51[1].hydro_bus_generation.len(), 2, "two cells, one block");
        let exchange_cost = 0.01;
        for (row, energy) in d51[1]
            .hydro_bus_generation
            .iter()
            .zip([200.0, 200.0 - exchange_cost])
        {
            assert_price(
                row.limit_prices.max_generation_benefit_per_mwh,
                energy - 0.01 / (0.80 - head),
                &format!("d51 stage 1 bus {} generation maximum", row.bus_id),
            );
        }
    }

    /// Writes `constraints/hydro_bounds.parquet` of a case copy with the two named
    /// columns, one `(hydro, stage, turbined, generation)` row per element of `rows`.
    fn write_plant_bounds(
        case: &Path,
        turbined: &str,
        generation: &str,
        rows: &[(i32, i32, f64, f64)],
    ) {
        let dir = case.join("constraints");
        std::fs::create_dir_all(&dir).expect("create constraints dir");
        write_seasonal_stats(
            &dir.join("hydro_bounds.parquet"),
            "hydro_id",
            turbined,
            generation,
            rows,
        );
    }

    /// derived: a positive slack has zero reduced cost. A cell slack is in its own row
    /// and in the plant row, so `cell + plant = cost` where a cell is short, and
    /// `plant = cost` where the plant slack is positive; a row with room prices 0.
    ///
    /// Stage 0 has 1 m³/s, too little for any floor, and the plant floors exceed the
    /// sums of the cell floors: the plant rows take the whole cost and the cell rows
    /// none. In stage 1 a m³/s yields `0.80 * 1000` at bus 1, in deficit, against
    /// `0.80 * (200 + 250) + 300` at bus 0, where the thermal is marginal. The cell of
    /// bus 1 then runs at its 20 MW, above its floors, and the cell of bus 0 gets the
    /// rest, below its own: its rows take the cost and the plant rows have room.
    #[test]
    fn violated_hydro_minimums_have_the_price_of_their_violation_cost() {
        const MIN_OUTFLOW_M3S: f64 = 20.0;
        const CELL_TURBINED_M3S: [f64; 2] = [8.0, 10.0];
        const CELL_GENERATION_MW: [f64; 2] = [6.0, 8.0];
        const PLANT_TURBINED_M3S: f64 = 22.0;
        const PLANT_GENERATION_MW: f64 = 17.0;
        const OUTFLOW_COST: f64 = 10_000.0;
        const TURBINED_COST: f64 = 300.0;
        const GENERATION_COST: f64 = 250.0;

        let case = copy_deck(D53);
        edit_json(&case.path().join("penalties.json"), |penalties| {
            let hydro = &mut penalties["hydro"];
            hydro["outflow_violation_below_cost"] = serde_json::json!(OUTFLOW_COST);
            hydro["turbined_violation_below_cost"] = serde_json::json!(TURBINED_COST);
            hydro["generation_violation_below_cost"] = serde_json::json!(GENERATION_COST);
        });
        edit_json(&case.path().join("system/hydros.json"), |deck| {
            let hydro = &mut deck["hydros"][0];
            hydro["outflow"]["min_outflow_m3s"] = serde_json::json!(MIN_OUTFLOW_M3S);
            for cell in 0..2 {
                let group = &mut hydro["unit_groups"][cell];
                group["min_turbined_m3s"] = serde_json::json!(CELL_TURBINED_M3S[cell]);
                group["min_generation_mw"] = serde_json::json!(CELL_GENERATION_MW[cell]);
            }
        });
        edit_json(&case.path().join("boundary_conditions.json"), |seed| {
            seed["hydros"][0]["storage_hm3"] = serde_json::json!(0.0);
        });
        write_seasonal_stats(
            &case.path().join("scenarios/inflow_seasonal_stats.parquet"),
            "hydro_id",
            "mean_m3s",
            "std_m3s",
            &[(0, 0, 1.0, 0.0), (0, 1, 30.0, 0.0)],
        );
        write_seasonal_stats(
            &case.path().join("scenarios/load_seasonal_stats.parquet"),
            "bus_id",
            "mean_mw",
            "std_mw",
            &[
                (0, 0, 10.0, 0.0),
                (0, 1, 10.0, 0.0),
                (1, 0, 100.0, 0.0),
                (1, 1, 100.0, 0.0),
            ],
        );
        write_plant_bounds(
            case.path(),
            "min_turbined_m3s",
            "min_generation_mw",
            &[
                (0, 0, PLANT_TURBINED_M3S, PLANT_GENERATION_MW),
                (0, 1, PLANT_TURBINED_M3S, PLANT_GENERATION_MW),
            ],
        );

        let stages = simulate_case(case.path(), 1, DualsExportConfig::All {});
        let hydro_id = stages[0].hydros[0].hydro_id;
        let blocks: Vec<_> = stages
            .iter()
            .map(|stage| row_layout::hydro_block_rows(&stage.hydros, hydro_id).count())
            .collect();
        assert_eq!(blocks, [2, 1], "one hydro, two blocks and then one");
        for (stage, row) in stages.iter().flat_map(|stage| {
            row_layout::hydro_block_rows(&stage.hydros, hydro_id).map(move |row| (stage, row))
        }) {
            let dry = stage.stage_id == 0;
            let at = format!("stage {} block {:?}", stage.stage_id, row.block_id);

            let outflow = row_layout::held(row.turbined_m3s) + row_layout::held(row.spillage_m3s);
            assert_eq!(
                row_layout::held(row.outflow_slack_below_m3s) > SLACK,
                dry,
                "{at} outflow"
            );
            assert!(dry || outflow > MIN_OUTFLOW_M3S + SLACK, "{at}: {outflow}");
            assert_price(
                row.limit_prices.min_outflow_marginal_cost_per_hm3,
                if dry {
                    OUTFLOW_COST / HM3_PER_M3S_HOUR
                } else {
                    0.0
                },
                &format!("{at} minimum outflow"),
            );

            let cells: Vec<_> = stage
                .hydro_bus_generation
                .iter()
                .filter(|cell| cell.block_id == row.block_id)
                .collect();
            assert_eq!(cells.len(), 2, "{at}: the plant has two cells");
            let plant = row.limit_prices.production;
            for (family, cost, plant_floor, slack, plant_price, cell_rows) in [
                (
                    "turbined",
                    TURBINED_COST / HM3_PER_M3S_HOUR,
                    PLANT_TURBINED_M3S,
                    row_layout::held(row.turbined_slack_m3s),
                    plant.min_turbined_marginal_cost_per_hm3,
                    [0, 1].map(|c| {
                        (
                            cells[c].turbined_m3s,
                            CELL_TURBINED_M3S[c],
                            cells[c].limit_prices.min_turbined_marginal_cost_per_hm3,
                        )
                    }),
                ),
                (
                    "generation",
                    GENERATION_COST,
                    PLANT_GENERATION_MW,
                    row_layout::held(row.generation_slack_mw),
                    plant.min_generation_marginal_cost_per_mwh,
                    [0, 1].map(|c| {
                        (
                            cells[c].generation_mw,
                            CELL_GENERATION_MW[c],
                            cells[c].limit_prices.min_generation_marginal_cost_per_mwh,
                        )
                    }),
                ),
            ] {
                let total: f64 = cell_rows.iter().map(|(value, ..)| value).sum();
                let cell_slack: f64 = cell_rows
                    .iter()
                    .map(|(value, floor, _)| (floor - value).max(0.0))
                    .sum();
                assert!(slack > SLACK, "{at} {family}: no minimum is violated");
                assert!(
                    if dry {
                        slack > cell_slack + SLACK
                    } else {
                        (slack - cell_slack).abs() <= SLACK && total + slack > plant_floor + SLACK
                    },
                    "{at} {family}: slack {slack}, cells short by {cell_slack}, total {total}"
                );
                assert_price(
                    plant_price,
                    if dry { cost } else { 0.0 },
                    &format!("{at} plant minimum {family}"),
                );
                for (bus, (value, floor, price)) in cell_rows.into_iter().enumerate() {
                    let short = dry || bus == 0;
                    assert!(
                        if short {
                            value < floor - SLACK
                        } else {
                            value > floor + SLACK
                        },
                        "{at} bus {bus} {family}: {value} against the floor {floor}"
                    );
                    assert_price(
                        price,
                        if short && !dry { cost } else { 0.0 },
                        &format!("{at} bus {bus} minimum {family}"),
                    );
                }
            }
        }
    }

    /// derived: with its plant flow maximum out of reach, d51's stage 0 generates its
    /// plant maximum of 28 MW. One more `MWh` replaces deficit at 1000 and draws
    /// `1/(0.80 - head)` m³/s·h, `head` the generation each m³/s drawn loses over the
    /// stage. Each costs the turbined cost 0.01 plus the `2 * head/(0.80 - head)` m³/s·h
    /// more that stage 1 turbines to hold its own generation at the lower storage.
    #[test]
    fn the_plant_generation_maximum_has_the_price_of_its_cap_row() {
        const MAX_TURBINED_M3S: f64 = 60.0;
        const MAX_GENERATION_MW: f64 = 28.0;

        let case = copy_deck(D51);
        write_plant_bounds(
            case.path(),
            "max_turbined_m3s",
            "max_generation_mw",
            &[(0, 0, MAX_TURBINED_M3S, MAX_GENERATION_MW)],
        );

        let head = HM3_PER_M3S_HOUR * 730.0 * 0.002 / 2.0;
        let water = 0.01 * (1.0 + 2.0 * head / (0.80 - head));
        let stages = simulate_case(case.path(), 1, DualsExportConfig::All {});
        let block_rows: Vec<_> =
            row_layout::hydro_block_rows(&stages[0].hydros, stages[0].hydros[0].hydro_id).collect();
        assert_eq!(block_rows.len(), 2, "one hydro, two blocks");
        for row in block_rows {
            let at = format!("block {:?}", row.block_id);
            assert!(
                (row_layout::held(row.generation_mw) - MAX_GENERATION_MW).abs() <= SLACK
                    && row_layout::held(row.turbined_m3s) < MAX_TURBINED_M3S - SLACK,
                "{at}: {} MW, {} m³/s",
                row_layout::held(row.generation_mw),
                row_layout::held(row.turbined_m3s)
            );
            let prices = row.limit_prices.production;
            assert_price(
                prices.max_generation_benefit_per_mwh,
                1000.0 - water / (0.80 - head),
                &format!("{at} plant generation maximum"),
            );
            assert_price(
                prices.max_turbined_benefit_per_hm3,
                0.0,
                &format!("{at} plant turbined maximum"),
            );
        }
    }

    /// derived: d33 ends with its reservoir full, where one more hm³ of maximum storage
    /// saves the spillage cost 0.01. d02 ends empty, where one less hm³ of minimum
    /// storage displaces `1/0.0036` `MWh` of the thermal of cost 50 at the turbined
    /// cost 0.01.
    #[test]
    fn a_hard_storage_bound_is_priced_on_the_side_that_binds() {
        let empty = (50.0 - 0.01) / HM3_PER_M3S_HOUR;
        let full = 0.01 / HM3_PER_M3S_HOUR;
        for (case, last_stage, minimum, maximum) in [
            ("d02-single-hydro", 1, empty, 0.0),
            ("d33-per-stage-block-counts", 2, 0.0, full),
        ] {
            let path = deck("../../examples/deterministic").join(case);
            let stages = simulate_case(&path, 1, DualsExportConfig::All {});
            let stage_rows: Vec<_> = stages[last_stage]
                .hydros
                .iter()
                .filter(|row| row.block_id.is_none())
                .collect();
            assert!(!stage_rows.is_empty(), "{case} has a hydro stage row");
            for row in stage_rows {
                let prices = row.limit_prices;
                assert_price(
                    prices.min_storage_marginal_cost_per_hm3,
                    minimum,
                    &format!("{case} minimum storage"),
                );
                assert_price(
                    prices.max_storage_benefit_per_hm3,
                    maximum,
                    &format!("{case} maximum storage"),
                );
            }
        }
    }

    /// The (decision, committed) prices of `thermal_id` at `stage_id`, which its stage
    /// row holds and no block row does.
    fn anticipated_prices(
        stages: &[SimulationStageResult],
        stage_id: u32,
        thermal_id: i32,
    ) -> (Option<f64>, Option<f64>) {
        let rows: Vec<_> = stages
            .iter()
            .flat_map(|s| &s.thermals)
            .filter(|r| r.stage_id == stage_id)
            .cloned()
            .collect();
        assert!(
            row_layout::thermal_block_rows(&rows, thermal_id).all(|r| {
                r.anticipated_decision_benefit_per_mwh.is_none()
                    && r.anticipated_committed_benefit_per_mwh.is_none()
            }),
            "stage {stage_id} thermal {thermal_id}: a block row holds no stage price"
        );
        (
            row_layout::thermal_stage_value(&rows, thermal_id, |r| {
                r.anticipated_decision_benefit_per_mwh
            }),
            row_layout::thermal_stage_value(&rows, thermal_id, |r| {
                r.anticipated_committed_benefit_per_mwh
            }),
        )
    }

    /// d37 with T1 entering at stage 0 and capped at 50 MW, 40 MW committed to each
    /// boundary delivery, and loads that leave stage 1 in surplus and stage 3 in
    /// deficit. T1 decides its maximum at every stage, so each price is unique.
    fn d37_with_interior_decisions() -> TempDir {
        let case = copy_deck("../../examples/deterministic/d37-anticipated-commissioning");
        edit_json(&case.path().join("system/thermals.json"), |thermals| {
            let thermal = &mut thermals["thermals"][1];
            thermal["generation"]["max_mw"] = serde_json::json!(50.0);
            thermal["entry_stage_id"] = 0.into();
        });
        edit_json(&case.path().join("boundary_conditions.json"), |boundary| {
            for commitment in boundary["thermals"][0]["commitments"]
                .as_array_mut()
                .expect("commitments")
            {
                commitment["value_mw"] = serde_json::json!(40.0);
            }
        });
        edit_json(
            &case.path().join("scenarios/load_factors.json"),
            |factors| {
                for entry in factors["load_factors"]
                    .as_array_mut()
                    .expect("load factors")
                {
                    let scale = match entry["stage_id"].as_u64() {
                        Some(1) => 0.1,
                        Some(3) => 4.0,
                        _ => continue,
                    };
                    for block in entry["block_factors"]
                        .as_array_mut()
                        .expect("block factors")
                    {
                        let factor = block["factor"].as_f64().expect("factor");
                        block["factor"] = serde_json::json!(factor * scale);
                    }
                }
            },
        );
        case
    }

    /// derived: in d34 T1 costs 5, so an undecided `MWh` is worth its own cost 5 where
    /// T1 is marginal at the delivery, and the backup's 100 where T1 cannot deliver
    /// enough. In the d37 copy T1 decides its maximum: a decided `MWh` is worth the
    /// backup's 100 where the backup runs at the delivery and the deficit cost 1000
    /// where the deficit does. A delivered `MWh` is worth the same at its own stage,
    /// also where it fills T1 in every block, and minus the excess cost 0.01 where it
    /// only feeds the surplus.
    #[test]
    fn anticipated_prices_follow_the_delivery_stage() {
        let d34 = simulate_case(
            &deck("../../examples/deterministic/d34-anticipated-varying-blocks"),
            1,
            DualsExportConfig::Default {},
        );
        for stage in [0, 1] {
            assert_price(
                anticipated_prices(&d34, stage, 1).0,
                5.0,
                &format!("d34 stage {stage} decision"),
            );
        }
        assert_price(
            anticipated_prices(&d34, 0, 1).1,
            100.0,
            "d34 stage 0 committed",
        );
        assert_eq!(
            anticipated_prices(&d34, 2, 1).0,
            None,
            "the last stage of d34 decides nothing"
        );
        assert_eq!(
            anticipated_prices(&d34, 0, 0),
            (None, None),
            "the backup is not anticipated"
        );

        let d37_copy = d37_with_interior_decisions();
        let d37 = simulate_case(d37_copy.path(), 1, DualsExportConfig::Default {});
        for (stage, decision) in [(0, 100.0), (1, 1000.0)] {
            let decided = anticipated_prices(&d37, stage, 1).0;
            assert_price(decided, decision, &format!("d37 stage {stage} decision"));
        }
        for (stage, committed) in [(0, 100.0), (1, -0.01), (2, 100.0), (3, 1000.0)] {
            let matured = anticipated_prices(&d37, stage, 1).1;
            assert_price(matured, committed, &format!("d37 stage {stage} committed"));
        }

        let d55 = simulate_case(
            &deck("../../examples/deterministic/d55-post-study-anticipated-lanes"),
            1,
            DualsExportConfig::Default {},
        );
        assert_eq!(
            anticipated_prices(&d55, 5, 1).0,
            None,
            "a post-study delivery is priced in its lane, not in thermals"
        );
        let lanes: Vec<_> = d55.iter().flat_map(|s| &s.anticipated_lanes).collect();
        assert_eq!(lanes.len(), 1, "d55 opens one lane");
        assert_eq!((lanes[0].stage_id, lanes[0].thermal_id), (5, 1));
        assert!(lanes[0].anticipated_decision_benefit_per_mwh.is_some());
    }

    /// The d37 copy with `committed_mw` of T1 maturing at stage 1, whose load leaves
    /// block 0 in deficit at 1000 and the backup of cost 100 marginal in blocks 1 and 2.
    fn d37_with_a_deficit_in_one_block(committed_mw: f64) -> TempDir {
        let case = d37_with_interior_decisions();
        edit_json(&case.path().join("boundary_conditions.json"), |boundary| {
            boundary["thermals"][0]["commitments"][1]["value_mw"] = serde_json::json!(committed_mw);
        });
        edit_json(
            &case.path().join("scenarios/load_factors.json"),
            |factors| {
                let stage_1 = factors["load_factors"]
                    .as_array_mut()
                    .expect("load factors")
                    .iter_mut()
                    .find(|entry| entry["stage_id"] == 1)
                    .expect("stage 1 has load factors");
                for (block, factor) in [4.0, 1.0, 1.0].into_iter().enumerate() {
                    stage_1["block_factors"][block]["factor"] = serde_json::json!(factor);
                }
            },
        );
        case
    }

    /// derived: with T1 at its maximum in every block, one `MWh` less leaves the block
    /// where it is worth least, the backup's 100. With nothing committed, one `MWh` more
    /// enters the block where it is worth most, the deficit's 1000.
    #[test]
    fn a_commitment_at_the_plant_limit_is_priced_at_the_block_that_would_take_it() {
        for (committed_mw, expected) in [(50.0, 100.0), (0.0, 1000.0)] {
            let case = d37_with_a_deficit_in_one_block(committed_mw);
            let [default, all] = [DualsExportConfig::Default {}, DualsExportConfig::All {}]
                .map(|duals| simulate_case(case.path(), 1, duals));
            assert_mw(delivered_mw(&default, 1, 1), committed_mw, "T1 at stage 1");
            let spot: Vec<f64> = default[1].buses.iter().map(|r| r.spot_price).collect();
            assert_eq!(spot.len(), 3, "one bus, three blocks");
            for (price, block) in spot.into_iter().zip([1000.0, 100.0, 100.0]) {
                assert_price(Some(price), block, "stage 1 spot price");
            }

            let price = anticipated_prices(&default, 1, 1).1;
            assert_price(price, expected, &format!("{committed_mw} MW committed"));
            assert_eq!(
                price.map(f64::to_bits),
                anticipated_prices(&all, 1, 1).1.map(f64::to_bits),
                "{committed_mw} MW committed: the price must not follow exports.duals"
            );
        }
    }

    /// T1 exits at stage 4, so at stage 5 its generation is held at 0 by its window, not
    /// by a limit a commitment could meet.
    #[test]
    fn a_commitment_outside_the_window_is_priced_by_its_row_alone() {
        let case = d37_with_interior_decisions();
        let LastSolve {
            setup,
            stages,
            dual,
            reduced_cost,
        } = simulate_keeping_the_last_solve(case.path());
        let geometry = setup
            .inputs
            .stage_data
            .stage_templates
            .geometry_per_stage
            .last()
            .expect("d37 has stages");
        let maturity = &geometry.anticipated_fishing;
        assert_eq!(maturity.len(), 1, "T1 is the one anticipated thermal");
        let t1 = ThermalSys::new(1);
        let generation: Vec<f64> = (0..geometry.n_blks)
            .map(|block| reduced_cost[geometry.thermal_col(t1, BlockIdx::new(block))])
            .collect();
        assert!(
            generation.iter().all(|&d| d < 0.0),
            "every block must price the held generation, or the window decides nothing: {generation:?}"
        );

        let row_price = 0.0 - dual[maturity.start] * setup.stage_ctx().cost_scale_factor;
        assert_eq!(
            anticipated_prices(&stages, 5, 1).1.map(f64::to_bits),
            Some(row_price.to_bits()),
            "the price must be the row's {row_price}"
        );
    }

    /// The most thermal 1 can commit to each post-study stage of the d55 copy.
    const POST_STUDY_MAX_MW: [f64; 2] = [150.0, 120.0];

    /// d55 with a second, shorter post-study stage, a second anticipated thermal, a
    /// lead time that puts each commitment in transit over two stages and a load that
    /// leaves the second block of stage 2 in deficit.
    fn d55_with_two_post_study_stages() -> TempDir {
        let case = copy_deck("../../examples/deterministic/d55-post-study-anticipated-lanes");
        edit_json(&case.path().join("stages.json"), |stages| {
            stages["post_study_thermal_stages"] = serde_json::json!([
                {"id": 6, "start_date": "2024-07-01", "end_date": "2024-08-01"},
                {"id": 7, "start_date": "2024-08-01", "end_date": "2024-08-16"},
            ]);
        });
        edit_json(&case.path().join("system/thermals.json"), |thermals| {
            let thermals = thermals["thermals"].as_array_mut().expect("thermals");
            thermals[1]["anticipated_config"]["lead_time_hours"] = serde_json::json!(2500.0);
            let mut second = thermals[1].clone();
            second["id"] = 2.into();
            second["name"] = "T2_anticipated".into();
            second["generation"]["max_mw"] = serde_json::json!(10.0);
            thermals.push(second);
        });
        edit_json(
            &case.path().join("scenarios/load_factors.json"),
            |factors| {
                factors["load_factors"][2]["block_factors"][1]["factor"] = serde_json::json!(4.0);
            },
        );
        edit_json(&case.path().join("boundary_conditions.json"), |boundary| {
            let of = |thermal_id: i32, commitments: [f64; 3], max_mw: [f64; 2]| {
                serde_json::json!({
                    "thermal_id": thermal_id,
                    "commitments": [
                        {"start_date": "2024-01-01", "end_date": "2024-02-01", "value_mw": commitments[0]},
                        {"start_date": "2024-02-01", "end_date": "2024-03-01", "value_mw": commitments[1]},
                        {"start_date": "2024-03-01", "end_date": "2024-04-01", "value_mw": commitments[2]},
                    ],
                    "post_study_bounds": [
                        {"stage_id": 6, "cost_per_mwh": 5.0, "min_mw": 0.0, "max_mw": max_mw[0]},
                        {"stage_id": 7, "cost_per_mwh": 5.0, "min_mw": 0.0, "max_mw": max_mw[1]},
                    ],
                })
            };
            boundary["thermals"] = serde_json::json!([
                of(1, [0.0, 10.0, 20.0], POST_STUDY_MAX_MW),
                of(2, [1.0, 2.0, 3.0], [10.0, 10.0]),
            ]);
        });
        case
    }

    /// Gives `setup` a terminal value that falls by `saving_per_mw[i]` per MW thermal 1
    /// holds for the `i`-th post-study delivery and stays positive at every held MW.
    fn inject_post_study_savings(setup: &mut StudySetup, saving_per_mw: [f64; 2]) {
        let state = setup.stage_state();
        let mut coefficients = vec![0.0; setup.fcf.state_dimension];
        let mut intercept = 1.0;
        for (i, saving) in saving_per_mw.into_iter().enumerate() {
            let delivery = setup.num_stages() + i;
            let slot = state.commit_out.start + (delivery % state.k_max) * state.n_anticipated;
            coefficients[slot] = -saving;
            intercept += saving * POST_STUDY_MAX_MW[i];
        }
        let dimension = u32::try_from(coefficients.len()).expect("state dimension");
        let room = TempDir::new().expect("tempdir");
        let date = ymd(2030, 1, 1);
        write_synthetic_boundary(room.path(), dimension, intercept, &coefficients, date);
        let scale = setup.stage_ctx().cost_scale_factor;
        let cuts = load_boundary_cuts(&BoundaryLoadRequest::new(
            room.path(),
            date,
            dimension,
            &[],
            scale,
        ))
        .expect("the boundary cut loads");
        inject_boundary_cuts(setup, &cuts).expect("the boundary cut injects");
    }

    fn in_transit_rows(
        stages: &[SimulationStageResult],
    ) -> Vec<&SimulationAnticipatedInTransitResult> {
        stages
            .iter()
            .flat_map(|s| &s.anticipated_in_transit)
            .collect()
    }

    /// The MW of `thermal_id` that matures at `stage_id`, as `thermals` reports it.
    fn delivered_mw(stages: &[SimulationStageResult], stage_id: u32, thermal_id: i32) -> f64 {
        stages
            .iter()
            .flat_map(|s| &s.thermals)
            .find(|r| r.stage_id == stage_id && r.thermal_id == thermal_id)
            .and_then(|r| r.anticipated_committed_mw)
            .expect("an anticipated thermal reports its maturing commitment")
    }

    fn assert_mw(actual: f64, expected: f64, what: &str) {
        assert!(
            (actual - expected).abs() <= 1e-6 * expected.abs(),
            "{what}: {actual} MW against {expected}"
        );
    }

    /// derived: of the d37 copy, a committed `MWh` displaces the backup of cost 100 at
    /// stage 2, relieves the deficit of cost 1000 at stage 3 and only feeds the excess
    /// of cost 0.01 at stage 1. The lead is two stages, so each delivery is in transit
    /// at the stage before it alone. T1 exits at stage 4, so its deliveries at stages 4
    /// and 5 carry 0 MW at no value.
    #[test]
    fn anticipated_in_transit_lists_each_undelivered_commitment() {
        let case = d37_with_interior_decisions();
        let stages = simulate_case(case.path(), 1, DualsExportConfig::Default {});
        let expected = [(1, -0.01), (2, 100.0), (3, 1000.0), (4, 0.0), (5, 0.0)];
        let rows = in_transit_rows(&stages);
        assert_eq!(rows.len(), expected.len(), "{rows:?}");
        for (row, (delivery, benefit)) in rows.into_iter().zip(expected) {
            let at = format!("delivery at stage {delivery}");
            assert_eq!((row.stage_id, row.thermal_id), (delivery - 1, 1), "{at}");
            assert_eq!(
                (row.delivery_start_date, row.delivery_end_date),
                (ymd(2024, delivery + 1, 1), ymd(2024, delivery + 2, 1)),
                "{at}"
            );
            assert_price(Some(row.committed_benefit_per_mwh), benefit, &at);
            assert_mw(row.committed_mw, delivered_mw(&stages, delivery, 1), &at);
        }
        assert!(
            delivered_mw(&stages, 2, 1) > 1.0 && delivered_mw(&stages, 3, 1) > 1.0,
            "both commitments of d37 carry power"
        );
    }

    /// derived: the terminal value gives each `MWh` of thermal 1 a saving of 20 in July
    /// (744 h) and 30 in the August stage (360 h), above its cost 5, so it commits its
    /// maximum; a post-study `MWh` of thermal 2 saves nothing, so it commits 0. A
    /// committed `MWh` displaces the backup of cost 100 at stage 1. At stage 2 it enters
    /// the block where it is worth most and relieves the deficit of cost 1000.
    #[test]
    fn anticipated_in_transit_includes_post_study_deliveries() {
        let case = d55_with_two_post_study_stages();
        let mut setup = fresh_setup_with(case.path(), |config| {
            config.simulation.enabled = true;
            config.simulation.selection = Some(SimulationSelection::Sampled { num_scenarios: 1 });
        });
        inject_post_study_savings(&mut setup, [20.0 * 744.0, 30.0 * 360.0]);
        let stages: Vec<_> = run_simulation(&mut setup, 1)
            .into_iter()
            .flat_map(|s| s.stages)
            .collect();

        let mut expected = Vec::new();
        for stage in 0..6_u32 {
            for thermal in [1, 2] {
                expected.extend([(stage, thermal, stage + 1), (stage, thermal, stage + 2)]);
            }
        }
        let rows = in_transit_rows(&stages);
        assert_eq!(rows.len(), expected.len(), "{rows:?}");
        for (row, (stage, thermal, delivery)) in rows.into_iter().zip(expected) {
            let at = format!("stage {stage} thermal {thermal} delivery {delivery}");
            assert_eq!((row.stage_id, row.thermal_id), (stage, thermal), "{at}");
            let end = if delivery == 7 {
                ymd(2024, 8, 16)
            } else {
                ymd(2024, delivery + 2, 1)
            };
            assert_eq!(
                (row.delivery_start_date, row.delivery_end_date),
                (ymd(2024, delivery + 1, 1), end),
                "{at}"
            );
            let post_study = match (thermal, delivery) {
                (1, 6) => Some((POST_STUDY_MAX_MW[0], 20.0)),
                (1, 7) => Some((POST_STUDY_MAX_MW[1], 30.0)),
                (_, 6 | 7) => Some((0.0, 0.0)),
                _ => None,
            };
            if let Some((committed, benefit)) = post_study {
                assert_mw(row.committed_mw, committed, &at);
                assert_price(Some(row.committed_benefit_per_mwh), benefit, &at);
            } else {
                assert_mw(
                    row.committed_mw,
                    delivered_mw(&stages, delivery, thermal),
                    &at,
                );
            }
            let boundary_commitment = match delivery {
                1 => Some(100.0),
                2 => Some(1000.0),
                _ => None,
            };
            if let Some(benefit) = boundary_commitment {
                assert_price(Some(row.committed_benefit_per_mwh), benefit, &at);
            }
        }
    }

    /// The added thermal has no capacity and no window, so its column bounds are the
    /// `[0, 0]` of a thermal outside its window.
    #[test]
    fn a_line_and_a_thermal_outside_their_window_have_null_prices() {
        let case = copy_deck("../../examples/deterministic/d36-thermal-line-commissioning");
        edit_json(&case.path().join("system/thermals.json"), |deck| {
            let thermals = deck["thermals"].as_array_mut().expect("thermals");
            let mut idle = thermals[0].clone();
            let fields = idle.as_object_mut().expect("thermal object");
            fields.remove("entry_stage_id");
            fields.remove("exit_stage_id");
            fields.insert("id".into(), 1.into());
            fields.insert("name".into(), "T1".into());
            fields.insert(
                "generation".into(),
                serde_json::json!({"min_mw": 0.0, "max_mw": 0.0}),
            );
            thermals.push(idle);
        });

        let stages = simulate_case(case.path(), 1, DualsExportConfig::All {});
        assert_eq!(stages.len(), 3, "d36 has three stages");
        for stage in &stages {
            for row in &stage.exchanges {
                let in_window = row.stage_id >= 1;
                for price in [
                    row.direct_exchange_benefit_per_mwh,
                    row.reverse_exchange_benefit_per_mwh,
                ] {
                    assert_eq!(price.is_some(), in_window, "line at stage {}", row.stage_id);
                }
            }
            for row in &stage.thermals {
                let in_window = row.thermal_id == 1 || row.stage_id == 1;
                for price in [
                    row.min_generation_marginal_cost_per_mwh,
                    row.max_generation_benefit_per_mwh,
                ] {
                    assert_eq!(
                        price.is_some(),
                        in_window,
                        "thermal {} at stage {}",
                        row.thermal_id,
                        row.stage_id
                    );
                }
            }
            assert_eq!(stage.exchanges.len(), 1);
            assert_eq!(stage.thermals.len(), 2);
        }
    }
}
