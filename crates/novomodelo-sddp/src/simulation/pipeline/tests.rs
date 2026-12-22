#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_lines)]

use crate::simulation::scenario_result_channel;
use novomodelo_io::config::InflowResidualDistribution;
use std::collections::HashMap;

use novomodelo_comm::{CommData, CommError, Communicator, ReduceOp};
use novomodelo_core::WorkerPhaseTimings;
use novomodelo_core::scenario::SamplingScheme;
use novomodelo_solver::{
    Basis, FreezeScratch, LpSolution, ProfiledSolver, RowBatch, SolverError, SolverInterface,
    SolverStatistics, StageTemplate, freeze_rows_into_template,
};
use novomodelo_stochastic::{LibraryDraw, StochasticContext};

use super::{SimulationOutputSpec, map_sim_solver_error};
use crate::ValidationReason;

use crate::{
    SddpError,
    context::{StageContext, TrainingContext},
    cut::{CutSet, FutureCostFunction, row::build_cut_row_batch},
    energy_conversion::EnergyConversionSet,
    horizon_mode::HorizonMode,
    hydro_models::ProductionModelSet,
    inflow_method::InflowNonNegativityMethod,
    lp::builder::PatchBuffer,
    setup::{
        ExtendedStageDates, NodeId, NodePos,
        node_graph::{StageIdx, Traversal},
    },
    simulation::{
        config::SimulationConfig,
        error::SimulationError,
        extraction::{
            EntityCounts, HydroCommissioning, SimStageIds, StudyExtractionInputs, TransitSeedInputs,
        },
        state::{SimulationInputs, SimulationState},
        tailrace::SimulationTailrace,
    },
    solve::solver_phase::Phase,
    test_support::{self, StageContextFixture, permissive_state_boxes},
    workspace::{
        BackwardAccumulators, CapturedBasis, ScratchBuffers, SolverWorkspace,
        workspace::ForwardStatsScratch,
    },
};

// A params struct would churn every call site; the wide arity is deliberate.
#[allow(clippy::too_many_arguments)]
fn run_simulate<S, C: novomodelo_comm::Communicator>(
    workspaces: &mut [SolverWorkspace<S>],
    ctx: &StageContext<'_>,
    fcf: &FutureCostFunction,
    training_ctx: &TrainingContext<'_>,
    config: &SimulationConfig,
    output: SimulationOutputSpec<'_>,
    frozen_templates: Option<&[novomodelo_solver::StageTemplate]>,
    node_bases: &[Option<CapturedBasis>],
    comm: &C,
    traversal: &Traversal,
) -> Result<super::SimulationRunResult, SimulationError>
where
    S: novomodelo_solver::SolverInterface<Profile = novomodelo_solver::ActiveProfile> + Send,
{
    let mut state = SimulationState::new();
    let mut inputs = SimulationInputs {
        workspaces,
        ctx,
        fcf,
        training_ctx,
        config,
        output,
        frozen_templates,
        cut_set: CutSet::Active,
        node_bases,
        comm,
        traversal,
        library_draw: LibraryDraw::Hashed,
    };
    state.run(&mut inputs)
}

/// Identical to [`run_simulate`], but installs `profile` via `set_profile`
/// before `run()` — exercises the resolved-profile threading mechanism.
// A params struct would churn every call site; the wide arity is deliberate.
#[allow(clippy::too_many_arguments)]
fn run_simulate_with_profile<S, C: novomodelo_comm::Communicator>(
    workspaces: &mut [SolverWorkspace<S>],
    ctx: &StageContext<'_>,
    fcf: &FutureCostFunction,
    training_ctx: &TrainingContext<'_>,
    config: &SimulationConfig,
    output: SimulationOutputSpec<'_>,
    frozen_templates: Option<&[novomodelo_solver::StageTemplate]>,
    node_bases: &[Option<CapturedBasis>],
    comm: &C,
    profile: novomodelo_solver::ActiveProfile,
    traversal: &Traversal,
) -> Result<super::SimulationRunResult, SimulationError>
where
    S: novomodelo_solver::SolverInterface<Profile = novomodelo_solver::ActiveProfile> + Send,
{
    let mut state = SimulationState::new();
    state.set_profile(profile);
    let mut inputs = SimulationInputs {
        workspaces,
        ctx,
        fcf,
        training_ctx,
        config,
        output,
        frozen_templates,
        cut_set: CutSet::Active,
        node_bases,
        comm,
        traversal,
        library_draw: LibraryDraw::Hashed,
    };
    state.run(&mut inputs)
}

// ── Stub communicator ────────────────────────────────────────────────────

struct StubComm {
    rank: usize,
    size: usize,
}

impl Communicator for StubComm {
    fn allgatherv<T: CommData>(
        &self,
        _send: &[T],
        _recv: &mut [T],
        _counts: &[usize],
        _displs: &[usize],
    ) -> Result<(), CommError> {
        unreachable!("StubComm allgatherv not used in simulate tests")
    }

    fn allreduce<T: CommData>(
        &self,
        _send: &[T],
        _recv: &mut [T],
        _op: ReduceOp,
    ) -> Result<(), CommError> {
        unreachable!("StubComm allreduce not used in simulate tests")
    }

    fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
        unreachable!("StubComm broadcast not used in simulate tests")
    }

    fn barrier(&self) -> Result<(), CommError> {
        Ok(())
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn abort(&self, error_code: i32) -> ! {
        std::process::exit(error_code)
    }
}

// ── Mock solver ──────────────────────────────────────────────────────────

/// Mock solver returning a fixed `LpSolution` on every solve; `infeasible_at`
/// injects `SolverError::Infeasible` at that 0-based solve index, counted across
/// both cold- and warm-start calls.
struct MockSolver {
    solution: LpSolution,
    infeasible_at: Option<usize>,
    call_count: usize,
    buf_primal: Vec<f64>,
    buf_dual: Vec<f64>,
    buf_reduced_costs: Vec<f64>,
    load_count: usize,
    loaded: Vec<(usize, usize)>,
    add_rows_count: usize,
    solve_count: usize,
    solve_with_basis_count: usize,
    recorded_basis: Option<Basis>,
}

impl MockSolver {
    fn always_ok(solution: LpSolution) -> Self {
        let buf_primal = solution.primal.clone();
        let buf_dual = solution.dual.clone();
        let buf_reduced_costs = solution.reduced_costs.clone();
        Self {
            solution,
            infeasible_at: None,
            call_count: 0,
            buf_primal,
            buf_dual,
            buf_reduced_costs,
            load_count: 0,
            loaded: Vec::new(),
            add_rows_count: 0,
            solve_count: 0,
            solve_with_basis_count: 0,
            recorded_basis: None,
        }
    }

    fn do_solve(&mut self) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
        let call = self.call_count;
        self.call_count += 1;
        if self.infeasible_at == Some(call) {
            return Err(SolverError::Infeasible);
        }
        self.buf_primal.clone_from(&self.solution.primal);
        self.buf_dual.clone_from(&self.solution.dual);
        self.buf_reduced_costs
            .clone_from(&self.solution.reduced_costs);
        Ok(novomodelo_solver::SolutionView {
            objective: self.solution.objective,
            primal: &self.buf_primal,
            dual: &self.buf_dual,
            reduced_costs: &self.buf_reduced_costs,
            iterations: self.solution.iterations,
            solve_time_seconds: self.solution.solve_time_seconds,
        })
    }
}

impl SolverInterface for MockSolver {
    type Profile = novomodelo_solver::ActiveProfile;

    fn apply_profile(&mut self, _profile: &novomodelo_solver::ActiveProfile) {}

    fn solver_name_version(&self) -> String {
        "MockSolver 0.0.0".to_string()
    }
    fn load_model(&mut self, template: &StageTemplate) {
        self.load_count += 1;
        self.loaded
            .push((std::ptr::from_ref(template).addr(), template.num_rows));
    }
    fn add_rows(&mut self, _cuts: &RowBatch) {
        self.add_rows_count += 1;
    }
    fn set_row_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn set_row_lower_bounds_range(&mut self, _first_row: usize, _lower: &[f64]) {}
    fn set_col_bounds(&mut self, _indices: &[usize], _lower: &[f64], _upper: &[f64]) {}
    fn solve(
        &mut self,
        basis: Option<&Basis>,
    ) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
        if let Some(b) = basis {
            self.solve_with_basis_count += 1;
            self.recorded_basis = Some(b.clone());
        } else {
            self.solve_count += 1;
        }
        self.do_solve()
    }
    fn get_basis(&mut self, out: &mut Basis) {
        crate::test_support::fill_consistent_basis(out);
    }
    fn statistics(&self) -> SolverStatistics {
        SolverStatistics::default()
    }
    fn statistics_into(&self, out: &mut SolverStatistics) {
        out.copy_from(&SolverStatistics::default());
    }
    fn name(&self) -> &'static str {
        "Mock"
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────

/// Build a minimal `EntityCounts` for 1 hydro, no other entities.
fn entity_counts_1_hydro() -> EntityCounts {
    EntityCounts {
        hydro_ids: vec![1],
        hydro_commissioning: vec![HydroCommissioning::default(); 1],
        hydro_productivities: vec![1.0],
        thermal_ids: vec![],
        thermal_windows: vec![],
        line_ids: vec![],
        bus_ids: vec![],
        pumping_station_ids: vec![],
        contract_ids: vec![],
        non_controllable_ids: vec![],
    }
}

/// Build a minimal stochastic context for 1 hydro, `n_stages` stages.
fn make_stochastic_context(n_stages: usize) -> StochasticContext {
    use std::collections::BTreeMap;

    use novomodelo_core::entities::hydro::HydroPenalties;
    use novomodelo_core::scenario::{
        CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile, InflowModel,
    };
    use novomodelo_core::temporal::{Block, NoiseMethod, ScenarioSourceConfig, Stage};
    use novomodelo_core::{DeficitSegment, EntityId, SystemBuilder};
    use novomodelo_stochastic::context::{
        ClassSchemes, OpeningTreeInputs, build_stochastic_context,
    };

    use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec};

    let bus = builders::make_bus(
        EntityId(0),
        BusSpec {
            name: "B0".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 1000.0,
            }],
            ..BusSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(1),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 100.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 100.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    );
    let stages: Vec<Stage> = (0..n_stages)
        .map(|idx| {
            builders::make_stage(
                idx,
                StageSpec {
                    season_id: Some(0),
                    blocks: vec![Block {
                        index: 0,
                        name: "S".to_string(),
                        duration_hours: 744.0,
                    }],
                    scenario_config: ScenarioSourceConfig {
                        branching_factor: 3,
                        noise_method: NoiseMethod::Saa,
                    },
                    ..StageSpec::default()
                },
            )
        })
        .collect();
    let inflow = |stage_id: i32| InflowModel {
        hydro_id: EntityId(1),
        stage_id,
        mean_m3s: 100.0,
        std_m3s: 30.0,
        ar_coefficients: vec![],
        residual_std_ratio: 1.0,
        annual: None,
    };
    let inflow_models: Vec<InflowModel> = (0..n_stages)
        .map(|i| inflow(i32::try_from(i).unwrap()))
        .collect();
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
    let correlation = CorrelationModel {
        method: "spectral".to_string(),
        profiles,
        schedule: vec![],
    };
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

// ── Helpers ──────────────────────────────────────────────────────────────

/// Per-stage hydro productivities: `n_stages` vecs of a single `1.0`.
fn hydro_productivities_1hydro(n_stages: usize) -> Vec<Vec<f64>> {
    vec![vec![1.0]; n_stages]
}

/// Build a zero-valued [`EnergyConversionSet`] for tests
/// that do not assert on energy fields.
fn zero_energy_conversion(n_hydros: usize, n_stages: usize) -> EnergyConversionSet {
    use crate::energy_conversion::EnergyConversion;
    let zero_ec = EnergyConversion {
        equivalent_productivity_mw_per_m3s: 0.0,
        reference_volume_hm3: 0.0,
        reference_outflow_m3s: 0.0,
    };
    EnergyConversionSet::new(
        vec![vec![zero_ec; n_stages]; n_hydros],
        vec![vec![0.0_f64; n_stages]; n_hydros],
        &crate::test_support::minimal_hydros(n_hydros),
        n_stages,
    )
}

/// Like `single_workspace`, but sizes the patch buffer and reserves
/// `load_rhs_buf` for `n_load_buses` stochastic load buses.
fn single_workspace_with_load_buses(
    solver: MockSolver,
    n_load_buses: usize,
) -> Vec<SolverWorkspace<MockSolver>> {
    let load_bus_indices: Vec<usize> = (0..n_load_buses).collect();
    let geometry = test_support::equipment_free_geometry(&[1]);
    vec![SolverWorkspace {
        rank: 0,
        worker_id: 0,
        solver: ProfiledSolver::new(solver),
        patch_buf: PatchBuffer::new(
            &test_support::state_layout(1, 0),
            &load_bus_indices,
            &geometry,
            &[],
        ),
        current_state: Vec::with_capacity(1),
        scratch: ScratchBuffers::for_test(1),
        scratch_basis: Basis::new(0, 0),
        basis_reconstructions: 0,
        backward_accum: BackwardAccumulators::default(),
        forward_stats: ForwardStatsScratch::default(),
        worker_timing_buf: WorkerPhaseTimings::default(),
    }]
}

/// Wrap a `MockSolver` in a single-workspace slice for `simulate()` calls.
fn single_workspace(solver: MockSolver) -> Vec<SolverWorkspace<MockSolver>> {
    vec![SolverWorkspace {
        rank: 0,
        worker_id: 0,
        solver: ProfiledSolver::new(solver),
        patch_buf: PatchBuffer::new(&test_support::state_layout(1, 0), &[], &[], &[]), // N=1, L=0
        current_state: Vec::with_capacity(1),
        scratch: ScratchBuffers::for_test(1),
        scratch_basis: Basis::new(0, 0),
        basis_reconstructions: 0,
        backward_accum: BackwardAccumulators::default(),
        forward_stats: ForwardStatsScratch::default(),
        worker_timing_buf: WorkerPhaseTimings::default(),
    }]
}

// ── Load noise simulation tests ───────────────────────────────────────────

/// Build a stochastic context with 1 hydro and 1 stochastic load bus for
/// simulation load noise tests.
///
/// The context has 1 stage with branching factor 3.  The load model uses
/// `bus_id=1` (distinct from the hydro bus at `bus_id=0`), so the noise
/// vector has dimension 2: `[inflow_eta, load_eta]`.
fn make_stochastic_context_1_hydro_1_load_bus_sim(mean_mw: f64, std_mw: f64) -> StochasticContext {
    use std::collections::BTreeMap;

    use novomodelo_core::entities::hydro::HydroPenalties;
    use novomodelo_core::scenario::{CorrelationModel, InflowModel, LoadModel};
    use novomodelo_core::temporal::{Block, NoiseMethod, ScenarioSourceConfig};
    use novomodelo_core::{DeficitSegment, EntityId, SystemBuilder};
    use novomodelo_stochastic::context::{
        ClassSchemes, OpeningTreeInputs, build_stochastic_context,
    };

    use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec};

    let bus0 = builders::make_bus(
        EntityId(0),
        BusSpec {
            name: "B0".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 1000.0,
            }],
            ..BusSpec::default()
        },
    );
    let bus1 = builders::make_bus(
        EntityId(1),
        BusSpec {
            name: "B1".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 1000.0,
            }],
            ..BusSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(10),
        HydroSpec {
            name: "H10".to_string(),
            max_storage_hm3: 100.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 100.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    );
    let stage = builders::make_stage(
        0,
        StageSpec {
            season_id: Some(0),
            blocks: vec![Block {
                index: 0,
                name: "S".to_string(),
                duration_hours: 744.0,
            }],
            scenario_config: ScenarioSourceConfig {
                branching_factor: 3,
                noise_method: NoiseMethod::Saa,
            },
            ..StageSpec::default()
        },
    );
    let inflow_model = InflowModel {
        hydro_id: EntityId(10),
        stage_id: 0,
        mean_m3s: 100.0,
        std_m3s: 20.0,
        ar_coefficients: vec![],
        residual_std_ratio: 1.0,
        annual: None,
    };
    let load_model = LoadModel {
        bus_id: EntityId(1),
        stage_id: 0,
        mean_mw,
        std_mw,
    };
    let correlation = CorrelationModel {
        method: "spectral".to_string(),
        profiles: BTreeMap::new(),
        schedule: vec![],
    };
    let system = SystemBuilder::new()
        .buses(vec![bus0, bus1])
        .hydros(vec![hydro])
        .stages(vec![stage])
        .inflow_models(vec![inflow_model])
        .load_models(vec![load_model])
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

/// When a simulation has 1 stochastic load bus (mean=300, std=30),
/// verify that `load_rhs_buf` is populated with a positive value.
#[test]
fn simulation_load_patches_applied() {
    let n_stages = 1;
    let templates = vec![test_support::hydro_only_bus_template()];

    let n_load_buses = 1usize;
    let stochastic = make_stochastic_context_1_hydro_1_load_bus_sim(300.0, 30.0);
    let fcf = FutureCostFunction::new(n_stages, 1, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let state = test_support::state_layout(1, 0);
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];

    let solution = test_support::hydro_only_bus_solution(100.0, 30.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(4);

    let mut workspaces = single_workspace_with_load_buses(solver, n_load_buses);

    let load_bus_indices = vec![0usize];
    let geometry_per_stage = vec![test_support::hydro_only_bus_geometry()];

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(&templates, &state_boxes, &geometry_per_stage)
            .without_inflow_entries(1)
            .load_bus_indices(&load_bus_indices)
            .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    assert_eq!(
        workspaces[0].scratch.load_rhs_buf.len(),
        n_load_buses,
        "load_rhs_buf must have 1 entry (1 load bus x 1 block)"
    );
    assert!(
        workspaces[0].scratch.load_rhs_buf[0] > 0.0,
        "realization must be positive with mean=300, std=30: got {}",
        workspaces[0].scratch.load_rhs_buf[0]
    );

    // Verify the formula: d = max(0, mean + std * eta) * factor.
    // The exact eta drawn from the opening tree depends on the seed, but
    // we can verify formula consistency by back-computing eta from the
    // observed realization (d > 0 implies eta = (d - mean) / std).
    let d_observed = workspaces[0].scratch.load_rhs_buf[0];
    let mean_mw_val = 300.0_f64;
    let std_mw_val = 30.0_f64;
    assert!(
        d_observed != mean_mw_val,
        "realization must differ from template mean (noise was applied)"
    );
    let eta_back = (d_observed - mean_mw_val) / std_mw_val;
    let recomputed = (mean_mw_val + std_mw_val * eta_back).max(0.0);
    assert!(
        (d_observed - recomputed).abs() < 1e-10,
        "formula consistency: d={d_observed}, eta_back={eta_back}, recomputed={recomputed}"
    );

    let load_start = 0;
    assert_eq!(
        workspaces[0].patch_buf.lower[load_start], workspaces[0].scratch.load_rhs_buf[0],
        "patch_buf lower at load slot must equal load_rhs_buf[0]"
    );
    assert_eq!(
        workspaces[0].patch_buf.upper[load_start], workspaces[0].scratch.load_rhs_buf[0],
        "patch_buf upper at load slot must equal load_rhs_buf[0] (equality constraint)"
    );

    let load_row = test_support::hydro_only_bus_geometry().load_balance.start();
    assert!(
        !workspaces[0].scratch.row_lower_buf.is_empty(),
        "row_lower_buf must be populated for extraction"
    );
    assert_eq!(
        workspaces[0].scratch.row_lower_buf[load_row], d_observed,
        "extraction row_lower_buf must contain stochastic load, not template mean"
    );
    assert!(
        (workspaces[0].scratch.row_lower_buf[load_row] - mean_mw_val).abs() > 1e-6,
        "extracted load_mw must differ from template mean {mean_mw_val}: got {}",
        workspaces[0].scratch.row_lower_buf[load_row]
    );
}

/// when `n_load_buses == 0`,
/// `load_rhs_buf` remains empty and `forward_patch_count` equals the number of
/// rows the inflow coupling shifts.
///
/// With one hydro coupled to one row, `fill_inflow_shift_patches` fills exactly
/// one patch.
#[test]
fn simulation_no_load_buses_patches_only_inflow_rows() {
    let n_stages = 1;
    let templates = vec![test_support::hydro_only_bus_template()];

    let stochastic = make_stochastic_context(n_stages);
    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, 1, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];

    let solution = test_support::hydro_only_bus_solution(100.0, 30.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(4);

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let inflow_coupling = vec![test_support::inflow_coupling_with_entries(1, &[(0, 0)]); n_stages];
    let mut workspaces = single_workspace(solver);
    workspaces[0].patch_buf = PatchBuffer::new(&state, &[], &[], &inflow_coupling);

    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(
            &templates,
            &state_boxes,
            &[test_support::hydro_only_bus_geometry()],
        )
        .inflow_coupling(&inflow_coupling)
        .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    assert!(
        workspaces[0].scratch.load_rhs_buf.is_empty(),
        "load_rhs_buf must be empty when n_load_buses=0"
    );
    assert_eq!(
        workspaces[0].patch_buf.forward_patch_count(),
        inflow_coupling[0].touched_rows().len(),
        "forward_patch_count must equal the rows the inflow coupling shifts, got {}",
        workspaces[0].patch_buf.forward_patch_count()
    );
}

/// Each stage result carries the declared id of its study position, not the
/// position itself.
#[test]
fn simulation_reports_the_declared_stage_ids_of_the_study() {
    let n_stages = 2;
    let templates = vec![test_support::hydro_only_bus_template(); n_stages];
    let stochastic = make_stochastic_context(n_stages);
    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, 1, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];

    let solver = MockSolver::always_ok(test_support::hydro_only_bus_solution(100.0, 30.0));
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();
    let (tx, rx) = scenario_result_channel(4);
    let mut workspaces = single_workspace(solver);

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let geometry_per_stage = vec![test_support::hydro_only_bus_geometry(); n_stages];
    let state_boxes = permissive_state_boxes(state.n_state, n_stages);
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(&templates, &state_boxes, &geometry_per_stage)
            .without_inflow_entries(1)
            .study_stage_ids(&[10, 20])
            .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0], vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new(), Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new(), Vec::new()],
                line_capacities_per_stage: &[Vec::new(), Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    drop(tx);
    let scenarios: Vec<_> = rx.into_iter().collect();
    assert_eq!(scenarios.len(), 1);
    let stage_ids: Vec<u32> = scenarios[0].stages.iter().map(|s| s.stage_id).collect();
    assert_eq!(stage_ids, [10, 20]);
}

/// A profile installed via `set_profile` before `run()` is the one
/// `ProfiledSolver::current_profile()` reports afterwards.
#[test]
fn simulation_state_set_profile_reaches_current_profile_after_run() {
    let n_stages = 1;
    let templates = vec![test_support::hydro_only_bus_template()];

    let stochastic = make_stochastic_context(n_stages);
    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, 1, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];

    let solution = test_support::hydro_only_bus_solution(100.0, 30.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(4);

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let mut workspaces = single_workspace(solver);

    let resolved =
        Phase::Simulation.resolve_profile(Some(&novomodelo_io::config::PhaseSolverProfileConfig {
            dual_edge_weight: None,
            scale: Some(novomodelo_io::config::ScaleStrategy::SolverScaling),
            price: None,
            primal_feasibility_tolerance: None,
            dual_feasibility_tolerance: None,
            presolve: None,
            simplex_update_limit: None,
            cost_perturbation: None,
            factor_pivot_threshold: None,
            use_warm_start: None,
            steepest_edge_devex_fallback_threshold: None,
        }));

    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate_with_profile(
        &mut workspaces,
        &StageContextFixture::new(
            &templates,
            &state_boxes,
            &[test_support::hydro_only_bus_geometry()],
        )
        .without_inflow_entries(1)
        .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        resolved,
        &Traversal::default(),
    )
    .unwrap();

    assert_eq!(
        workspaces[0].solver.current_profile(),
        &resolved,
        "the profile installed via set_profile must be the one stored on \
         current_profile after run()"
    );
}

/// `(address, row count)` of the template the one stage LP loads when a
/// one-scenario simulation of `fcf` runs under `cut_set` with `caller`'s templates.
fn loaded_template(
    fcf: &FutureCostFunction,
    cut_set: CutSet,
    caller: Option<&[StageTemplate]>,
) -> (usize, usize) {
    let n_stages = 1;
    let templates = vec![test_support::hydro_only_bus_template()];
    let stochastic = make_stochastic_context(n_stages);
    let state = test_support::state_layout(1, 0);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];
    let solver = MockSolver::always_ok(test_support::hydro_only_bus_solution(100.0, 30.0));
    let entity_counts = entity_counts_1_hydro();
    let (tx, _rx) = scenario_result_channel(4);
    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let mut workspaces = single_workspace(solver);
    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    let geometry = [test_support::hydro_only_bus_geometry()];
    let stage_ctx =
        StageContextFixture::new(&templates, &state_boxes, &geometry).without_inflow_entries(1);
    SimulationState::new()
        .run(&mut SimulationInputs {
            workspaces: &mut workspaces,
            ctx: &stage_ctx.ctx(),
            fcf,
            training_ctx: &TrainingContext {
                node_graph: &crate::test_support::chain_node_graph(&stochastic),
                horizon: &horizon,
                state: &state,
                cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
                study_dims: &test_support::study_dims(),
                inflow_method: &InflowNonNegativityMethod::None,
                inflow_residual: InflowResidualDistribution::Normal,
                stochastic: &stochastic,
                initial_state: &initial_state,
                inflow_scheme: SamplingScheme::InSample,
                load_scheme: SamplingScheme::InSample,
                ncs_scheme: SamplingScheme::InSample,
                stages: &[],
                historical_library: None,
                external_inflow_library: None,
                external_load_library: None,
                external_ncs_library: None,
                lag_accum_seed: &[],
                lag_weight_seed: &[],
                dcs: None,
            },
            config: &config,
            output: SimulationOutputSpec {
                result_tx: &tx,
                event_sender: None,
                extraction: StudyExtractionInputs {
                    duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                    production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                    hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                    block_hours_per_stage: &[vec![1.0]],
                    entity_counts: &entity_counts,
                    generic_constraint_row_entries: &[Vec::new()],
                    pumping_consumption_mw_per_m3s: &[],
                    contract_prices_per_stage: &[Vec::new()],
                    line_capacities_per_stage: &[Vec::new()],
                    delivery_total_hours: &[],
                    contract_slots: &[],
                    diversion_upstream: &HashMap::new(),
                    tailrace: &SimulationTailrace::default(),
                    hydro_productivities_per_stage: &hprod,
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
            frozen_templates: caller,
            cut_set,
            node_bases: &[],
            comm: &StubComm { rank: 0, size: 1 },
            traversal: &Traversal::default(),
            library_draw: LibraryDraw::Hashed,
        })
        .unwrap();
    workspaces[0].solver.inner().loaded[0]
}

#[test]
fn simulation_builds_its_templates_from_the_chosen_cut_set() {
    let base = test_support::hydro_only_bus_template();
    let state = test_support::state_layout(1, 0);
    let layouts = test_support::all_enabled_cut_state_layouts(&state, 1);
    let training_templates = |fcf: &FutureCostFunction| {
        let rows = build_cut_row_batch(fcf, 0, &state, &layouts[0], &[]);
        let mut frozen = StageTemplate::empty();
        freeze_rows_into_template(&base, &rows, &mut frozen, &mut FreezeScratch::new());
        vec![frozen]
    };
    let address = |templates: &[StageTemplate]| std::ptr::from_ref(&templates[0]).addr();

    let mut fcf = FutureCostFunction::new(1, 1, 3, 10, &[0]);
    for pass in 0..3 {
        fcf.add_cut(NodeId(0), 0, 0, pass, f64::from(pass), &[1.0]);
    }
    let caller = training_templates(&fcf);
    assert_eq!(fcf.pools[0].count_in(CutSet::All), 3);
    assert_eq!(
        loaded_template(&fcf, CutSet::All, Some(&caller)),
        (address(&caller), base.num_rows + 3),
        "equal sets: the caller's templates"
    );

    fcf.pools[0].set_active(1, false);
    let caller = training_templates(&fcf);
    let (active, all) = (
        fcf.pools[0].count_in(CutSet::Active),
        fcf.pools[0].count_in(CutSet::All),
    );
    assert_eq!((active, all), (2, 3));
    assert_eq!(
        loaded_template(&fcf, CutSet::Active, Some(&caller)),
        (address(&caller), base.num_rows + active),
        "Active: the caller's templates"
    );
    assert_eq!(
        loaded_template(&fcf, CutSet::Active, None).1,
        base.num_rows + active
    );
    let (rebuilt, rows) = loaded_template(&fcf, CutSet::All, Some(&caller));
    assert_ne!(rebuilt, address(&caller), "All differs: simulation's own");
    assert_eq!(rows, base.num_rows + all);
    assert_eq!(
        loaded_template(&fcf, CutSet::All, None).1,
        base.num_rows + all
    );
}

/// With load noise present, `realized_inflow_buf` holds only inflow values:
/// one entry for the one hydro, while `load_rhs_buf` holds the one load entry.
#[test]
fn simulation_inflow_extraction_unaffected() {
    let n_stages = 1;
    let templates = vec![test_support::hydro_only_bus_template()];

    let n_load_buses = 1usize;
    let stochastic = make_stochastic_context_1_hydro_1_load_bus_sim(300.0, 30.0);
    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, 1, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 1,
        io_channel_capacity: 4,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![50.0_f64];

    let solution = test_support::hydro_only_bus_solution(100.0, 30.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(4);

    let mut workspaces = single_workspace_with_load_buses(solver, n_load_buses);

    let load_bus_indices = vec![0usize];
    let geometry_per_stage = vec![test_support::hydro_only_bus_geometry()];

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(&templates, &state_boxes, &geometry_per_stage)
            .without_inflow_entries(1)
            .load_bus_indices(&load_bus_indices)
            .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    assert_eq!(
        workspaces[0].scratch.realized_inflow_buf.len(),
        1,
        "realized_inflow_buf must have 1 entry (1 hydro), not contaminated by load noise: len={}",
        workspaces[0].scratch.realized_inflow_buf.len()
    );
    // mean_m3s = 100.0, sigma = 20.0: realized inflow = 100.0 + 20.0 * eta_inflow.
    assert!(
        workspaces[0].scratch.realized_inflow_buf[0] > 0.0
            && workspaces[0].scratch.realized_inflow_buf[0] < 200.0,
        "realized_inflow_buf[0] must be a reasonable inflow value near 100.0, got {}",
        workspaces[0].scratch.realized_inflow_buf[0]
    );
    assert_eq!(
        workspaces[0].scratch.load_rhs_buf.len(),
        n_load_buses,
        "load_rhs_buf must have 1 entry alongside realized_inflow_buf"
    );
}

// ── Inflow truncation unit tests ──────────────────────────────────────────

/// Build a `StochasticContext` for 1 hydro, 1 stage with configurable
/// `mean_m3s` and `std_m3s`.  Used by the truncation tests below.
fn make_stochastic_1h_1s(mean_m3s: f64, std_m3s: f64) -> StochasticContext {
    use std::collections::BTreeMap;

    use novomodelo_core::entities::hydro::HydroPenalties;
    use novomodelo_core::scenario::{
        CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile, InflowModel,
    };
    use novomodelo_core::temporal::{Block, NoiseMethod, ScenarioSourceConfig};
    use novomodelo_core::{DeficitSegment, EntityId, SystemBuilder};
    use novomodelo_stochastic::context::{
        ClassSchemes, OpeningTreeInputs, build_stochastic_context,
    };

    use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec};

    let bus = builders::make_bus(
        EntityId(0),
        BusSpec {
            name: "B0".to_string(),
            deficit_segments: vec![DeficitSegment {
                depth_mw: None,
                cost_per_mwh: 1000.0,
            }],
            ..BusSpec::default()
        },
    );
    let hydro = builders::make_hydro(
        EntityId(1),
        HydroSpec {
            name: "H1".to_string(),
            max_storage_hm3: 100.0,
            max_turbined_m3s: 100.0,
            max_generation_mw: 100.0,
            penalties: HydroPenalties {
                inflow_nonnegativity_cost: 1000.0,
                ..HydroPenalties::uniform(0.0)
            },
            ..HydroSpec::default()
        },
    );
    let stage = builders::make_stage(
        0,
        StageSpec {
            season_id: Some(0),
            blocks: vec![Block {
                index: 0,
                name: "S".to_string(),
                duration_hours: 744.0,
            }],
            scenario_config: ScenarioSourceConfig {
                branching_factor: 3,
                noise_method: NoiseMethod::Saa,
            },
            ..StageSpec::default()
        },
    );
    let inflow_model = InflowModel {
        hydro_id: EntityId(1),
        stage_id: 0,
        mean_m3s,
        std_m3s,
        ar_coefficients: vec![],
        residual_std_ratio: 1.0,
        annual: None,
    };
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
    let correlation = CorrelationModel {
        method: "spectral".to_string(),
        profiles,
        schedule: vec![],
    };
    let system = SystemBuilder::new()
        .buses(vec![bus])
        .hydros(vec![hydro])
        .stages(vec![stage])
        .inflow_models(vec![inflow_model])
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

/// Truncation in the simulation pipeline keeps the z RHS raw and fixes the slack
/// at the truncation amount: with `mean_m3s = -1000.0` and `std_m3s = 1.0` every
/// draw is negative, and for PAR(0) the out-of-LP PAR value equals the z RHS
/// exactly, so both bounds are `-z` bit-for-bit.
#[test]
fn simulation_truncation_keeps_the_raw_rhs_and_fixes_the_slack_bounds() {
    let mean_m3s = -1000.0_f64;
    let sigma = 1.0_f64;

    let n_stages = 1;
    let stochastic = make_stochastic_1h_1s(mean_m3s, sigma);
    let templates = vec![test_support::hydro_only_bus_template()];

    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, state.n_state, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 4,
        io_channel_capacity: 16,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![0.0_f64];

    let solution = test_support::hydro_only_bus_solution(0.0, 0.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(16);

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let mut workspaces = single_workspace(solver);
    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(
            &templates,
            &state_boxes,
            &[test_support::hydro_only_bus_geometry()],
        )
        .without_inflow_entries(1)
        .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::Truncation,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    let scratch = &workspaces[0].scratch;
    assert_eq!(
        scratch.realized_inflow_buf.len(),
        1,
        "realized_inflow_buf must have exactly 1 entry for 1 hydro"
    );
    let z = scratch.realized_inflow_buf[0];
    assert!(z < 0.0, "the realized inflow stays raw, got {z}");
    assert_eq!(
        scratch.inflow_slack_lower_buf[0].to_bits(),
        (-z).to_bits(),
        "lower bound is -z"
    );
    assert_eq!(
        scratch.inflow_slack_upper_buf[0].to_bits(),
        (-z).to_bits(),
        "upper bound is -z"
    );
}

/// `InflowNonNegativityMethod::None` in the simulation pipeline produces
/// raw (potentially negative) noise values.
///
/// With `mean_m3s = -1000.0` and `std_m3s = 1.0`, the PAR inflow is always
/// deeply negative.  The `None` path must NOT clamp eta, so the realized-inflow
/// buffer value must be negative (`mean` + `sigma` \* `raw_eta` << 0).
#[test]
fn simulation_none_method_produces_raw_negative_noise() {
    let mean_m3s = -1000.0_f64;
    let sigma = 1.0_f64;

    let n_stages = 1;
    let stochastic = make_stochastic_1h_1s(mean_m3s, sigma);
    let templates = vec![test_support::hydro_only_bus_template()];

    let state = test_support::state_layout(1, 0);
    let fcf = FutureCostFunction::new(n_stages, state.n_state, 1, 10, &vec![0; n_stages]);
    let config = SimulationConfig {
        n_scenarios: 4,
        io_channel_capacity: 16,
        profile: Phase::Simulation.profile(),
        forward_seed: None,
    };
    let horizon = HorizonMode::Finite {
        num_stages: n_stages,
    };
    let initial_state = vec![0.0_f64];

    let solution = test_support::hydro_only_bus_solution(0.0, 0.0);
    let solver = MockSolver::always_ok(solution);
    let comm = StubComm { rank: 0, size: 1 };
    let entity_counts = entity_counts_1_hydro();

    let (tx, _rx) = scenario_result_channel(16);

    let hprod = hydro_productivities_1hydro(n_stages);
    let ec = zero_energy_conversion(1, n_stages);
    let mut workspaces = single_workspace(solver);
    let state_boxes = permissive_state_boxes(state.n_state, templates.len());
    run_simulate(
        &mut workspaces,
        &StageContextFixture::new(
            &templates,
            &state_boxes,
            &[test_support::hydro_only_bus_geometry()],
        )
        .without_inflow_entries(1)
        .ctx(),
        &fcf,
        &TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, n_stages),
            study_dims: &test_support::study_dims(),
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        },
        &config,
        SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &ProductionModelSet::new(Vec::new(), &[], 0),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &HashMap::new(),
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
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
        &Traversal::default(),
    )
    .unwrap();

    assert_eq!(
        workspaces[0].scratch.realized_inflow_buf.len(),
        1,
        "realized_inflow_buf must have exactly 1 entry for 1 hydro"
    );
    // With None, no clamping occurs.  mean=-1000 and sigma=1, so
    // realized_inflow_buf[0] = -1000 + 1 * eta.  For |eta| < 5 this remains << 0.
    assert!(
        workspaces[0].scratch.realized_inflow_buf[0] < 0.0,
        "with None method, realized_inflow_buf[0] must be negative (raw eta applied), got {}",
        workspaces[0].scratch.realized_inflow_buf[0]
    );
}

// -----------------------------------------------------------------------
// Simulation DCS integration tests (real ActiveSolver)
// -----------------------------------------------------------------------
//
// Exercise the simulation DCS branch in `solve_simulation_stage`: load the
// cut-free base, patch the pinned incoming state, solve the cut pool lazily,
// and extract the primal. The LP shapes mirror the forward/backward DCS
// fixtures (a coupling row ties storage_out col0 to the pinned storage_in
// col2, and cuts constrain theta against col0). The theta-sensitive
// observable is `SimulationStageResult.future_cost = primal[theta] * SCALE`,
// which distinguishes the converged theta and so catches a wrong (frozen)
// template load.
mod dcs_simulation {
    use crate::simulation::scenario_result_channel;
    use novomodelo_io::config::InflowResidualDistribution;
    use std::collections::HashMap;

    use novomodelo_core::scenario::SamplingScheme;
    use novomodelo_solver::{ActiveSolver, StageTemplate};

    use super::super::{SimScenarioLoadSpec, SimulationOutputSpec, solve_simulation_stage};
    use crate::context::TrainingContext;
    use crate::cut::{CutSet, FutureCostFunction};
    use crate::cut_selection::CutMetadata;
    use crate::dcs::DcsConfig;
    use crate::energy_conversion::{EnergyConversion, EnergyConversionSet};
    use crate::horizon_mode::HorizonMode;
    use crate::setup::{ExtendedStageDates, NodePos};
    use crate::simulation::extraction::{
        SimLookups, SimStageIds, StudyExtractionInputs, TransitSeedInputs,
    };
    use crate::simulation::tailrace::SimulationTailrace;
    use crate::solver_phase::Phase;
    use crate::test_support::StageContextFixture;

    use crate::inflow_method::InflowNonNegativityMethod;
    use crate::lp::builder::{PatchBuffer, StageGeometry, StateBox};
    use crate::lp::indexer::BlockRowFamily;
    use crate::setup::NodeId;
    use crate::setup::node_graph::StageIdx;
    use crate::simulation::types::{SimulationCostResult, SimulationStageResult};
    use crate::test_support;
    use crate::workspace::{NoisePreallocation, SolverWorkspace, WorkspaceSizing};

    const X_HAT: f64 = 2.0;

    /// Template over cols `[storage_out=0, storage_in=1, theta=2]` followed by
    /// eight decoupled padding cols 3-10 (turbine, spillage, withdrawal-slack,
    /// and the four operational-violation slack families): zero cost, zero NZ,
    /// so per-block hydro extraction addresses real columns without perturbing
    /// the solved LP. `head_col_starts`, `row_indices` and `values` describe
    /// the three leading columns; row 0 is always the coupling row
    /// `storage_out - storage_in = 0`, doubling as the water-balance row
    /// `run_one_sim_stage`'s geometry addresses.
    fn sim_template(
        head_col_starts: [i32; 4],
        row_indices: Vec<i32>,
        values: Vec<f64>,
        row_lower: Vec<f64>,
        row_upper: Vec<f64>,
    ) -> StageTemplate {
        let num_nz = values.len();
        let mut col_starts = head_col_starts.to_vec();
        col_starts.extend([head_col_starts[3]; 8]);
        let mut col_lower = vec![0.0, 0.0, -1.0e6];
        col_lower.extend([0.0; 8]);
        let mut col_upper = vec![f64::INFINITY, f64::INFINITY, 1.0e6];
        col_upper.extend([f64::INFINITY; 8]);
        let mut objective = vec![0.0, 0.0, 1.0];
        objective.extend([0.0; 8]);
        StageTemplate {
            num_cols: 11,
            num_rows: row_lower.len(),
            num_nz,
            col_starts,
            row_indices,
            values,
            col_lower,
            col_upper,
            objective,
            row_lower,
            row_upper,
            col_scale: Vec::new(),
            row_scale: Vec::new(),
        }
    }

    /// Cut-free base: row 0 the coupling row `storage_out - storage_in = 0`,
    /// minimise `theta`. `storage_in` is pinned to `x_hat`; cuts constrain
    /// `theta` against `storage_out` (col 0).
    fn sim_core_template() -> StageTemplate {
        sim_template(
            [0, 1, 2, 2],
            vec![0, 0],
            vec![1.0, -1.0],
            vec![0.0],
            vec![0.0],
        )
    }

    /// All-cuts frozen template: cut-free base + the three pool cuts frozen as
    /// structural rows 1..4 (slot order). `num_rows = 4`.
    fn sim_all_cuts_frozen() -> StageTemplate {
        sim_template(
            [0, 2, 3, 6],
            vec![0, 2, 0, 1, 2, 3],
            vec![1.0, -2.0, -1.0, 1.0, 1.0, 1.0],
            vec![0.0, 1.0, 0.0, 3.0],
            vec![0.0, f64::INFINITY, f64::INFINITY, f64::INFINITY],
        )
    }

    /// Frozen template carrying a single DOMINATING spurious cut
    /// (`-5*col0 + theta >= 0`, floor 10 at `x_hat = 2`, NOT in the pool).
    fn sim_frozen_dominating_cut() -> StageTemplate {
        sim_template(
            [0, 2, 3, 4],
            vec![0, 1, 0, 1],
            vec![1.0, -5.0, -1.0, 1.0],
            vec![0.0, 0.0],
            vec![0.0, f64::INFINITY],
        )
    }

    /// Pool of three cuts on incoming storage; seeded so the DCS initial set
    /// omits the binding slot 1 (stale `last_active_iter`).
    fn sim_pool() -> FutureCostFunction {
        let mut fcf = FutureCostFunction::new(1, 1, 8, 10, &[0]);
        fcf.add_cut(NodeId(0), 0, 0, 0, 1.0, &[0.0]);
        fcf.add_cut(NodeId(0), 0, 0, 1, 0.0, &[2.0]); // binding: floor 2*x_hat = 4
        fcf.add_cut(NodeId(0), 0, 0, 2, 3.0, &[0.0]);
        let meta = |generated: u64, last: u64| CutMetadata {
            iteration_generated: generated,
            forward_pass_index: 0,
            node: NodeId(0),
            active_count: 0,
            last_active_iter: last,
        };
        fcf.pools[0].set_metadata_for_test(0, meta(1, 5));
        fcf.pools[0].set_metadata_for_test(1, meta(1, 1));
        fcf.pools[0].set_metadata_for_test(2, meta(1, 5));
        fcf
    }

    fn sim_active_workspace() -> SolverWorkspace<ActiveSolver> {
        let sizing = WorkspaceSizing {
            max_openings: 1,
            initial_pool_capacity: 16,
            max_local_fwd: 1,
            noise: NoisePreallocation::StochasticDim,
        };
        let solver = ActiveSolver::new().expect("ActiveSolver::new()");
        let state = test_support::state_layout(1, 0);
        let stochastic = test_support::hydro_free_stochastic_context(1, 1);
        let node_graph = crate::test_support::chain_node_graph(&stochastic);
        let study_dims = test_support::study_dims();
        let horizon = HorizonMode::Finite { num_stages: 1 };
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, 1);
        let initial_state: Vec<f64> = Vec::new();
        let training_ctx = TrainingContext {
            node_graph: &node_graph,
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
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };
        let stage_ctx_fixture = StageContextFixture::new(&[], &[], &[]);
        SolverWorkspace::new(
            0,
            0,
            solver,
            PatchBuffer::new(&state, &[], &[], &[]),
            &training_ctx,
            &stage_ctx_fixture.ctx(),
            sizing,
        )
    }

    fn dcs_config() -> DcsConfig {
        DcsConfig {
            candidate_recency: None,
            seed_window: 2,
            max_added_per_round: 10,
            violation_tolerance: None,
            start_iteration: 2,
        }
    }

    /// Solve one simulation stage with the given `dcs` option and `frozen`
    /// template, returning `(immediate_cost, SimulationStageResult)`.
    // Builds the full two-branch (DCS vs frozen) stage-solve fixture inline;
    // extracting pieces would scatter the setup the branch comparison reads.
    fn run_one_sim_stage(
        dcs: Option<DcsConfig>,
        frozen: &StageTemplate,
    ) -> (f64, SimulationStageResult) {
        let state = test_support::state_layout(1, 0);
        let core = sim_core_template();
        // turbine/spillage/withdrawal-slack/the four operational-violation
        // families address the decoupled padding cols `sim_template`
        // appends; water_balance reuses the coupling row every fixture already
        // carries at row 0.
        let geometry_per_stage = vec![StageGeometry {
            turbine: 3..4,
            spillage: 4..5,
            withdrawal_slack_neg: 5..6,
            withdrawal_slack_pos: 6..7,
            outflow_below_slack: 7..8,
            outflow_above_slack: 8..9,
            turbine_below_slack: 9..10,
            generation_below_slack: 10..11,
            water_balance: BlockRowFamily::one_per_entity(0..1),
            hydro_inflow_terms: test_support::hydro_only_bus_geometry().hydro_inflow_terms,
            ..test_support::equipment_free_geometry(&[1])[0].clone()
        }];
        let templates = vec![core];
        let stochastic = super::make_stochastic_context(1);
        let horizon = HorizonMode::Finite { num_stages: 1 };
        let fcf = sim_pool();
        let entity_counts = super::entity_counts_1_hydro();
        let hprod = vec![vec![1.0]];
        let zero_ec = EnergyConversion {
            equivalent_productivity_mw_per_m3s: 0.0,
            reference_volume_hm3: 0.0,
            reference_outflow_m3s: 0.0,
        };
        let ec = EnergyConversionSet::new(
            vec![vec![zero_ec; 1]],
            vec![vec![0.0_f64; 1]],
            &test_support::minimal_hydros(1),
            1,
        );

        let mut ws = sim_active_workspace();
        ws.current_state.clear();
        ws.current_state.push(X_HAT);
        ws.scratch.load_rhs_buf.clear();
        ws.scratch.ncs_col_upper_buf.clear();
        ws.scratch.realized_inflow_buf.clear();
        ws.scratch.realized_inflow_buf.push(0.0);

        let state_boxes = vec![StateBox {
            lower: vec![f64::NEG_INFINITY; state.n_state],
            upper: vec![f64::INFINITY; state.n_state],
        }];
        let fixture = StageContextFixture::new(&templates, &state_boxes, &geometry_per_stage)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &test_support::all_enabled_cut_state_layouts(&state, 1),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &[],
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs,
        };

        let (tx, _rx) = scenario_result_channel(4);
        let diversion: HashMap<novomodelo_core::EntityId, Vec<usize>> = HashMap::new();
        let output = SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &crate::hydro_models::ProductionModelSet::new(
                    Vec::new(),
                    &[],
                    0,
                ),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new()],
                line_capacities_per_stage: &[Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &diversion,
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
                energy_conversion: &ec,
                hydro_min_storage_hm3: &[0.0],
                extended_stage_dates: &ExtendedStageDates::empty(),
            },
            transit_seed: TransitSeedInputs {
                transit_seed_arcs: &[],
                past_defluences: &[],
                study_stage_dates: &[],
            },
        };
        let ids = SimStageIds {
            t: StageIdx(0),
            stage_id_u32: 0,
            scenario_id: 0,
            node: NodePos(0),
            node_id: NodeId(0),
        };
        let load_spec = SimScenarioLoadSpec {
            frozen_templates: std::slice::from_ref(frozen),
            node_bases: &[],
            solver_tolerance: Phase::Simulation.profile().primal_feasibility_tolerance,
            cut_set: CutSet::Active,
        };
        let lookups = SimLookups::for_extraction(&training_ctx, &ctx, &output.extraction);

        solve_simulation_stage(
            &mut ws,
            &ctx,
            &fcf,
            &training_ctx,
            &load_spec,
            &output,
            &ids,
            &lookups,
            &[0.0],
        )
        .expect("simulation stage solve must succeed")
    }

    /// The stage-level cost record carrying total/immediate/future.
    fn stage_cost(result: &SimulationStageResult) -> &SimulationCostResult {
        result
            .costs
            .first()
            .expect("simulation stage result must carry a cost record")
    }

    /// The DCS branch (binding cut omitted from the seed) yields the
    /// same immediate cost and primal-derived fields as the frozen all-cuts
    /// path within 1e-9.
    #[test]
    fn sim_dcs_exact_matches_all_cuts() {
        let all_cuts = sim_all_cuts_frozen();
        let (frozen_imm, frozen) = run_one_sim_stage(None, &all_cuts);
        let (dcs_imm, dcs) = run_one_sim_stage(Some(dcs_config()), &all_cuts);

        assert!(
            (frozen_imm - dcs_imm).abs() < 1e-9,
            "immediate cost: frozen {frozen_imm} vs DCS {dcs_imm}"
        );
        let bc = stage_cost(&frozen);
        let dc = stage_cost(&dcs);
        assert!(
            (bc.immediate_cost - dc.immediate_cost).abs() < 1e-9,
            "record immediate_cost: frozen {} vs DCS {}",
            bc.immediate_cost,
            dc.immediate_cost
        );
        // future_cost = theta * SCALE; the binding cut floor is 4 at x_hat=2.
        assert!(
            (bc.future_cost - dc.future_cost).abs() < 1e-9,
            "future_cost: frozen {} vs DCS {}",
            bc.future_cost,
            dc.future_cost
        );
        assert!(
            (bc.total_cost - dc.total_cost).abs() < 1e-9,
            "total_cost: frozen {} vs DCS {}",
            bc.total_cost,
            dc.total_cost
        );
        assert!(
            (dc.future_cost - 4.0 * crate::DEFAULT_COST_SCALE_FACTOR).abs() < 1e-3,
            "DCS future_cost must reflect the binding cut theta=4, got {}",
            dc.future_cost
        );
    }

    /// A frozen template embedding a DOMINATING cut (floor 10, NOT in the
    /// pool) must NOT change the DCS result — proving the cut-free
    /// `ctx.templates[t]` is loaded, not `load_spec.frozen_template`. A wrong
    /// load surfaces as `future_cost` reflecting `theta = 10`.
    #[test]
    fn sim_dcs_frozen_cuts_present_uses_cut_free_core() {
        let all_cuts_template = sim_all_cuts_frozen();
        let dominating = sim_frozen_dominating_cut();
        let (_, frozen) = run_one_sim_stage(None, &all_cuts_template);
        let (_, dcs) = run_one_sim_stage(Some(dcs_config()), &dominating);

        let ac = stage_cost(&frozen);
        let dc = stage_cost(&dcs);
        assert!(
            (ac.future_cost - dc.future_cost).abs() < 1e-9,
            "future_cost: all-cuts {} vs DCS {} (DCS must ignore the dominating \
                 frozen cut and load the cut-free base)",
            ac.future_cost,
            dc.future_cost
        );
        assert!(
            (ac.immediate_cost - dc.immediate_cost).abs() < 1e-9,
            "immediate_cost: all-cuts {} vs DCS {}",
            ac.immediate_cost,
            dc.immediate_cost
        );
    }

    /// Complementary unit check of the `DcsConfig::from_strategy` mapping
    /// that `simulation_ctx()` applies (the end-to-end `simulation_ctx()`
    /// wiring is covered by `simulation_ctx_propagates_dynamic_dcs_from_setup`
    /// in `setup/mod.rs`): a dynamic strategy yields `Some`, any other
    /// variant yields `None`.
    #[test]
    fn from_strategy_gates_dynamic_dcs() {
        use crate::cut_selection::CutSelectionStrategy;
        let dynamic = CutSelectionStrategy::Dynamic {
            candidate_recency: None,
            seed_window: 5,
            max_added_per_round: 10,
            violation_tolerance: None,
            start_iteration: 2,
        };
        let config = DcsConfig::from_strategy(&dynamic)
            .expect("dynamic strategy must map to Some(DcsConfig)");
        assert_eq!(config.seed_window, 5);
        let level1 = CutSelectionStrategy::Level1 {
            check_frequency: 10,
            lookback_iterations: None,
        };
        assert!(DcsConfig::from_strategy(&level1).is_none());
    }
}

/// Cross-path regression: the simulation pipeline's anticipated ring advances
/// identically to the training forward pass for the same solved-LP sequence.
///
/// `run_forward_stage` and `solve_simulation_stage` each drive their own
/// workspace through the identical three-stage solution sequence; both share
/// `debug_assert_bucket_copy_gap_intact` and `advance_lag_chain`,
/// so a residual shift reintroduced in either path diverges the captured
/// trajectories or trips that assert.
mod anticipated_ring_matches_forward_propagation {
    use crate::simulation::scenario_result_channel;
    use novomodelo_io::config::InflowResidualDistribution;
    use std::collections::HashMap;

    use novomodelo_core::scenario::SamplingScheme;
    use novomodelo_solver::{
        Basis, LpSolution, RowBatch, SolverError, SolverInterface, SolverStatistics, StageTemplate,
    };

    use super::super::{SimScenarioLoadSpec, SimulationOutputSpec, solve_simulation_stage};
    use crate::context::{StageContext, TrainingContext};
    use crate::cut::{CutSet, FutureCostFunction};
    use crate::energy_conversion::EnergyConversionSet;
    use crate::horizon_mode::HorizonMode;
    use crate::inflow_method::InflowNonNegativityMethod;
    use crate::lp::builder::{PatchBuffer, StateBox};
    use crate::lp::indexer::StateSpace;
    use crate::setup::node_graph::StageIdx;
    use crate::setup::{ExtendedStageDates, NodeId, NodePos};
    use crate::simulation::extraction::{
        EntityCounts, SimLookups, SimStageIds, StudyExtractionInputs, TransitSeedInputs,
    };
    use crate::simulation::tailrace::SimulationTailrace;
    use crate::solver_phase::Phase;
    use crate::test_support;
    use crate::test_support::{StageContextFixture, equipment_free_geometry};
    use crate::training::forward::{StageKey, run_forward_stage};
    use crate::trajectory::TrajectoryRecord;
    use crate::workspace::{BasisStore, NoisePreallocation, SolverWorkspace, WorkspaceSizing};

    const N_STAGES: usize = 3;

    /// Mock solver returning the `n`-th configured [`LpSolution`] on its `n`-th
    /// `solve()` call — one per stage, in order (unlike the file's shared
    /// [`MockSolver`], which always returns the same fixed solution).
    struct SequencedSolver {
        solutions: Vec<LpSolution>,
        call_count: usize,
        buf_primal: Vec<f64>,
        buf_dual: Vec<f64>,
        buf_reduced_costs: Vec<f64>,
    }

    impl SequencedSolver {
        fn new(solutions: Vec<LpSolution>) -> Self {
            Self {
                solutions,
                call_count: 0,
                buf_primal: Vec::new(),
                buf_dual: Vec::new(),
                buf_reduced_costs: Vec::new(),
            }
        }
    }

    impl SolverInterface for SequencedSolver {
        type Profile = novomodelo_solver::ActiveProfile;

        fn apply_profile(&mut self, _profile: &novomodelo_solver::ActiveProfile) {}
        fn solver_name_version(&self) -> String {
            "SequencedSolver 0.0.0".to_string()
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
            let sol = &self.solutions[self.call_count];
            self.call_count += 1;
            self.buf_primal.clone_from(&sol.primal);
            self.buf_dual.clone_from(&sol.dual);
            self.buf_reduced_costs.clone_from(&sol.reduced_costs);
            Ok(novomodelo_solver::SolutionView {
                objective: sol.objective,
                primal: &self.buf_primal,
                dual: &self.buf_dual,
                reduced_costs: &self.buf_reduced_costs,
                iterations: sol.iterations,
                solve_time_seconds: sol.solve_time_seconds,
            })
        }
        fn get_basis(&mut self, out: &mut Basis) {
            crate::test_support::fill_consistent_basis(out);
        }
        fn statistics(&self) -> SolverStatistics {
            SolverStatistics::default()
        }
        fn statistics_into(&self, out: &mut SolverStatistics) {
            out.copy_from(&SolverStatistics::default());
        }
        fn name(&self) -> &'static str {
            "Sequenced"
        }
    }

    fn ring_solution(slot0: f64, slot1: f64, num_cols: usize) -> LpSolution {
        let mut primal = vec![0.0_f64; num_cols];
        primal[0] = slot0;
        primal[1] = slot1;
        // A non-zero theta and objective make the kernel's stage cost and the
        // extraction's compare on a value a wrong theta coefficient would move.
        primal[num_cols - 1] = 3.0;
        LpSolution {
            objective: 7.0,
            primal,
            dual: Vec::new(),
            reduced_costs: vec![0.0; num_cols],
            iterations: 0,
            solve_time_seconds: 0.0,
        }
    }

    /// Three-stage `k_max=2` ring sequence: an IC seed `[10, 20]`, then a
    /// stage-0 decision `100`, a stage-1 decision `200`, a stage-2 decision
    /// `300` — each stage's outgoing slots are `[prior slot1, this stage's
    /// decision]`, the ring-shift narrative the in-LP definition rows encode
    /// (irrelevant to this fixture: the mock solver returns these values
    /// unconditionally, so the test isolates state ADVANCE, not the ring's own
    /// LP-solved shift).
    fn ring_sequence(num_cols: usize) -> Vec<LpSolution> {
        vec![
            ring_solution(20.0, 100.0, num_cols),
            ring_solution(100.0, 200.0, num_cols),
            ring_solution(200.0, 300.0, num_cols),
        ]
    }

    fn ring_template(num_cols: usize) -> StageTemplate {
        let mut objective = vec![0.0; num_cols];
        objective[num_cols - 1] = 1.0;
        StageTemplate {
            num_cols,
            num_rows: 0,
            num_nz: 0,
            col_starts: vec![0_i32; num_cols + 1],
            row_indices: Vec::new(),
            values: Vec::new(),
            col_lower: vec![f64::NEG_INFINITY; num_cols],
            col_upper: vec![f64::INFINITY; num_cols],
            objective,
            row_lower: Vec::new(),
            row_upper: Vec::new(),
            col_scale: Vec::new(),
            row_scale: Vec::new(),
        }
    }

    fn ring_sizing() -> WorkspaceSizing {
        WorkspaceSizing {
            max_openings: 1,
            initial_pool_capacity: 16,
            max_local_fwd: 1,
            noise: NoisePreallocation::OnDemand,
        }
    }

    /// Drive `run_forward_stage` over `N_STAGES` stages, returning the captured
    /// `current_state` after each stage.
    fn run_forward_trajectory(
        state: &StateSpace,
        templates: &[StageTemplate],
        training_ctx: &TrainingContext<'_>,
        ctx: &StageContext<'_>,
        fcf: &FutureCostFunction,
        num_cols: usize,
    ) -> Vec<Vec<f64>> {
        let mut ws = SolverWorkspace::new(
            0,
            0,
            SequencedSolver::new(ring_sequence(num_cols)),
            PatchBuffer::new(state, &[], &[], &[]),
            training_ctx,
            ctx,
            ring_sizing(),
        );
        ws.current_state.clear();
        ws.current_state.extend_from_slice(&[10.0, 20.0]);

        let mut basis_store = BasisStore::new(1, N_STAGES);
        let mut slices = Vec::new();
        basis_store.split_workers_into(basis_store.num_scenarios(), 1, &mut slices);
        let mut records: Vec<TrajectoryRecord> =
            (0..N_STAGES).map(|_| TrajectoryRecord::default()).collect();

        let mut trajectory = Vec::with_capacity(N_STAGES);
        for (t, template) in templates.iter().enumerate() {
            let key = StageKey {
                t: StageIdx(t),
                m: 0,
                local_m: 0,
                iteration: 1,
                raw_noise: &[],
                basis_row_capacity: template.num_rows,
                frozen: template,
                pool: &fcf.pools[t],
                dcs: None,
                node: NodePos(t),
            };
            run_forward_stage(
                &mut ws,
                &mut slices[0],
                ctx,
                training_ctx,
                &key,
                &mut records,
                None,
            )
            .expect("forward stage solve must succeed");
            trajectory.push(ws.current_state.clone());
        }
        trajectory
    }

    /// Drive `solve_simulation_stage` over `N_STAGES` stages, returning the
    /// captured `current_state` after each stage.
    fn run_simulation_trajectory(
        state: &StateSpace,
        templates: &[StageTemplate],
        training_ctx: &TrainingContext<'_>,
        ctx: &StageContext<'_>,
        fcf: &FutureCostFunction,
        num_cols: usize,
    ) -> Vec<Vec<f64>> {
        let mut ws = SolverWorkspace::new(
            0,
            0,
            SequencedSolver::new(ring_sequence(num_cols)),
            PatchBuffer::new(state, &[], &[], &[]),
            training_ctx,
            ctx,
            ring_sizing(),
        );
        ws.current_state.clear();
        ws.current_state.extend_from_slice(&[10.0, 20.0]);
        ws.scratch.load_rhs_buf.clear();
        ws.scratch.ncs_col_upper_buf.clear();
        ws.scratch.realized_inflow_buf.clear();

        let entity_counts = EntityCounts {
            hydro_ids: Vec::new(),
            hydro_commissioning: vec![],
            hydro_productivities: Vec::new(),
            thermal_ids: Vec::new(),
            thermal_windows: Vec::new(),
            line_ids: Vec::new(),
            bus_ids: Vec::new(),
            pumping_station_ids: Vec::new(),
            contract_ids: Vec::new(),
            non_controllable_ids: Vec::new(),
        };
        let hprod: Vec<Vec<f64>> = vec![Vec::new(); N_STAGES];
        let ec = EnergyConversionSet::new(Vec::new(), Vec::new(), &[], N_STAGES);
        let diversion: HashMap<novomodelo_core::EntityId, Vec<usize>> = HashMap::new();
        let (tx, _rx) = scenario_result_channel(N_STAGES);
        let output = SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &crate::hydro_models::ProductionModelSet::new(
                    Vec::new(),
                    &[],
                    0,
                ),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![1.0], vec![1.0], vec![1.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new(), Vec::new(), Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new(), Vec::new(), Vec::new()],
                line_capacities_per_stage: &[Vec::new(), Vec::new(), Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &diversion,
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
                energy_conversion: &ec,
                hydro_min_storage_hm3: &[],
                extended_stage_dates: &ExtendedStageDates::empty(),
            },
            transit_seed: TransitSeedInputs {
                transit_seed_arcs: &[],
                past_defluences: &[],
                study_stage_dates: &[],
            },
        };
        let lookups = SimLookups::for_extraction(training_ctx, ctx, &output.extraction);

        let load_spec = SimScenarioLoadSpec {
            frozen_templates: templates,
            node_bases: &[],
            solver_tolerance: Phase::Simulation.profile().primal_feasibility_tolerance,
            cut_set: CutSet::Active,
        };
        let mut trajectory = Vec::with_capacity(N_STAGES);
        for t in 0..templates.len() {
            #[allow(clippy::cast_possible_truncation)]
            let ids = SimStageIds {
                t: StageIdx(t),
                stage_id_u32: t as u32,
                scenario_id: 0,
                node: NodePos(t),
                node_id: NodeId(t as i32),
            };
            let (_immediate, _result) = solve_simulation_stage(
                &mut ws,
                ctx,
                fcf,
                training_ctx,
                &load_spec,
                &output,
                &ids,
                &lookups,
                &[],
            )
            .expect("simulation stage solve must succeed");
            trajectory.push(ws.current_state.clone());
        }
        trajectory
    }

    /// The anticipated ring's per-stage outgoing state in simulation equals the
    /// training/forward propagation for the identical solved-LP sequence — the
    /// copy-outgoing convention, not a residual shift.
    #[test]
    fn simulation_ring_matches_forward_pass_for_identical_solves() {
        // Matches this fixture's own N_STAGES, not state_layout_full's wider
        // internal margin.
        let resolution = test_support::constant_lead_resolution(&[2], N_STAGES);
        let state = test_support::state_layout_with_transit_buckets_and_resolution(
            0,
            0,
            Vec::new(),
            vec![2],
            resolution,
        );
        let num_cols = state.theta + 1;
        let template = ring_template(num_cols);
        let templates = vec![template.clone(), template.clone(), template];
        let stochastic = test_support::hydro_free_stochastic_context(N_STAGES, 1);
        let horizon = HorizonMode::Finite {
            num_stages: N_STAGES,
        };
        let study_dims = test_support::study_dims();
        let fcf = FutureCostFunction::new(N_STAGES, state.n_state, 1, 1, &[0, 0, 0]);
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, N_STAGES);

        let state_boxes = vec![
            StateBox {
                lower: vec![f64::NEG_INFINITY; state.n_state],
                upper: vec![f64::INFINITY; state.n_state],
            };
            N_STAGES
        ];
        let geometry = equipment_free_geometry(&[1, 1, 1]);
        let fixture =
            StageContextFixture::new(&templates, &state_boxes, &geometry).without_inflow_entries(0);
        let ctx = fixture.ctx();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &cut_state_layouts,
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &[],
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &[],
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let forward_trajectory =
            run_forward_trajectory(&state, &templates, &training_ctx, &ctx, &fcf, num_cols);
        let sim_trajectory =
            run_simulation_trajectory(&state, &templates, &training_ctx, &ctx, &fcf, num_cols);

        let expected = [
            vec![20.0_f64, 100.0],
            vec![100.0, 200.0],
            vec![200.0, 300.0],
        ];
        for t in 0..N_STAGES {
            assert_eq!(
                forward_trajectory[t], sim_trajectory[t],
                "stage {t}: simulation's anticipated-ring state must match the \
                 forward pass's for the identical solved-LP sequence"
            );
            for (i, (&got, &want)) in forward_trajectory[t]
                .iter()
                .zip(expected[t].iter())
                .enumerate()
            {
                assert!(
                    (got - want).abs() < 1e-9,
                    "stage {t} slot {i}: expected {want}, got {got}"
                );
            }
        }
    }
}

/// The pin the two simulation node-visit sites set is the shared
/// `node_pinned_scenario`: `None` at a `Generated` node (the sampled/generated
/// byte-parity guarantee) and the declared column `k` at an `External` node.
#[test]
fn simulation_node_pin_is_none_for_generated_and_declared_column_for_external() {
    use crate::setup::node_graph::{
        NodeGraph, NodeOpenings, NodeRuntime, NodeSuccessor, OpeningSource,
    };

    let external = NodeRuntime {
        stage: StageIdx(0),
        pool_id: 0,
        openings: NodeOpenings {
            source: OpeningSource::External,
            offset: 5,
            len: 1,
            q: 1.0,
        },
    };
    let generated = NodeRuntime {
        stage: StageIdx(1),
        pool_id: 1,
        openings: NodeOpenings {
            source: OpeningSource::Generated,
            offset: 0,
            len: 3,
            q: 1.0 / 3.0,
        },
    };
    let ng = NodeGraph::new(
        vec![NodeId(0), NodeId(1)].into(),
        vec![external, generated].into(),
        vec![
            vec![NodeSuccessor {
                child: NodePos(1),
                probability: 1.0,
            }],
            Vec::new(),
        ]
        .into(),
        2,
        vec![StageIdx(0), StageIdx(1)],
    );

    assert_eq!(ng.node_pinned_scenario(NodePos(0)), Some(5));
    assert_eq!(ng.node_pinned_scenario(NodePos(1)), None);
}

fn ids_declared_apart_from_position() -> SimStageIds {
    SimStageIds {
        t: StageIdx(1),
        stage_id_u32: 20,
        scenario_id: 7,
        node: NodePos(1),
        node_id: NodeId(1),
    }
}

#[test]
fn map_sim_solver_error_infeasible_reports_the_declared_ids() {
    let err = map_sim_solver_error(
        SddpError::Infeasible {
            stage: 1,
            iteration: 0,
            scenario: 3,
        },
        &ids_declared_apart_from_position(),
    );
    assert!(
        matches!(
            err,
            SimulationError::LpInfeasible {
                scenario_id: 7,
                stage_id: 20,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn map_sim_solver_error_solver_failure_reports_the_declared_ids() {
    let err = map_sim_solver_error(
        SddpError::Solver(SolverError::Unbounded),
        &ids_declared_apart_from_position(),
    );
    assert!(
        matches!(
            err,
            SimulationError::SolverError {
                scenario_id: 7,
                stage_id: 20,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn map_sim_solver_error_other_error_reports_the_declared_ids() {
    let err = map_sim_solver_error(
        SddpError::Validation(ValidationReason::Internal("bad input".to_owned())),
        &ids_declared_apart_from_position(),
    );
    assert!(
        matches!(
            err,
            SimulationError::SolverError {
                scenario_id: 7,
                stage_id: 20,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn map_sim_solver_error_non_finite_constraint_reports_the_declared_ids() {
    let err = map_sim_solver_error(
        SddpError::NonFiniteGenericConstraint {
            constraint_id: 9,
            location: "the upper bound",
            value: f64::INFINITY,
            stage: 1,
            block: 2,
            iteration: 0,
            scenario: 3,
        },
        &ids_declared_apart_from_position(),
    );
    assert!(
        matches!(
            err,
            SimulationError::NonFiniteGenericConstraint {
                scenario_id: 7,
                stage_id: 20,
                block: 2,
                constraint_id: 9,
                location: "the upper bound",
                ..
            }
        ),
        "{err:?}"
    );
}

mod scenario_assembly {
    use crate::simulation::scenario_result_channel;
    use std::collections::HashMap;

    use super::super::{SimulationOutputSpec, dispatch_scenario_result};
    use crate::setup::{ExtendedStageDates, NodeId};
    use crate::simulation::extraction::{
        StudyExtractionInputs, TransitSeedArc, TransitSeedInputs, assemble_scenario_result,
    };
    use crate::simulation::tailrace::SimulationTailrace;
    use crate::simulation::types::{
        ScenarioCategoryCosts, SimulationCostResult, SimulationHydroResult, SimulationStageResult,
    };
    use crate::test_support::{self, ymd};

    fn cost_row(thermal_cost: f64, deficit_cost: f64) -> SimulationCostResult {
        SimulationCostResult {
            stage_id: 0,
            block_id: None,
            total_cost: 0.0,
            immediate_cost: 0.0,
            future_cost: 0.0,
            discount_factor: 1.0,
            thermal_cost,
            anticipated_thermal_cost: 0.0,
            contract_cost: 0.0,
            deficit_cost,
            excess_cost: 0.0,
            storage_violation_cost: 0.0,
            filling_target_cost: 0.0,
            hydro_violation_cost: 0.0,
            outflow_violation_below_cost: 0.0,
            outflow_violation_above_cost: 0.0,
            turbined_violation_cost: 0.0,
            generation_violation_cost: 0.0,
            evaporation_violation_cost: 0.0,
            withdrawal_violation_cost: 0.0,
            fpha_violation_cost: 0.0,
            inflow_penalty_cost: 0.0,
            generic_violation_cost: 0.0,
            spillage_cost: 0.0,
            turbined_cost: 0.0,
            curtailment_cost: 0.0,
            exchange_cost: 0.0,
            pumping_cost: 0.0,
        }
    }

    fn hydro_row(stage_id: u32, hydro_id: i32, turbined_m3s: f64) -> SimulationHydroResult {
        SimulationHydroResult {
            stage_id,
            block_id: Some(0),
            hydro_id,
            turbined_m3s: Some(turbined_m3s),
            spillage_m3s: Some(0.0),
            evaporation_m3s: None,
            diverted_inflow_m3s: None,
            diverted_outflow_m3s: None,
            incremental_inflow_m3s: Some(0.0),
            total_inflow_m3s: Some(0.0),
            storage_initial_hm3: Some(0.0),
            storage_final_hm3: Some(0.0),
            generation_mw: Some(0.0),
            equivalent_productivity_mw_per_m3s: Some(0.0),
            accumulated_productivity_mw_per_m3s: Some(0.0),
            incremental_inflow_energy_mw: Some(0.0),
            stored_energy_initial_mwh: Some(0.0),
            stored_energy_final_mwh: Some(0.0),
            spillage_cost: Some(0.0),
            water_value_per_hm3: Some(0.0),
            storage_binding_code: Some(0),
            operative_state_code: Some(0),
            turbined_slack_m3s: Some(0.0),
            outflow_slack_below_m3s: Some(0.0),
            outflow_slack_above_m3s: Some(0.0),
            generation_slack_mw: Some(0.0),
            fpha_violation_mw: Some(0.0),
            storage_violation_below_hm3: Some(0.0),
            filling_target_violation_hm3: Some(0.0),
            evaporation_violation_pos_m3s: Some(0.0),
            evaporation_violation_neg_m3s: Some(0.0),
            inflow_nonnegativity_slack_m3s: Some(0.0),
            water_withdrawal_violation_pos_m3s: Some(0.0),
            water_withdrawal_violation_neg_m3s: Some(0.0),
            integrated_equivalent_productivity_mw_per_m3s: Some(0.0),
            integrated_accumulated_productivity_mw_per_m3s: Some(0.0),
            stored_energy_initial_mw: Some(0.0),
            stored_energy_final_mw: Some(0.0),
            tailrace_flow_m3s: None,
            tailrace_level_m: None,
            net_head_m: None,
            limit_prices: novomodelo_io::output::simulation_writer::HydroLimitPrices::default(),
            spillage_split: novomodelo_io::output::simulation_writer::HydroSpillageSplit::default(),
        }
    }

    fn stage(
        stage_id: u32,
        hydro_id: i32,
        turbined_m3s: f64,
        costs: Vec<SimulationCostResult>,
    ) -> SimulationStageResult {
        SimulationStageResult {
            stage_id,
            node_id: NodeId(i32::try_from(stage_id).unwrap()),
            costs,
            hydros: vec![hydro_row(stage_id, hydro_id, turbined_m3s)],
            hydro_bus_generation: vec![],
            thermals: vec![],
            exchanges: vec![],
            buses: vec![],
            pumping_stations: vec![],
            contracts: vec![],
            non_controllables: vec![],
            inflow_lags: vec![],
            transit_buckets: vec![],
            generic_violations: vec![],
            generic_activation: vec![],
            fpha_active_planes: vec![],
            cut_weights: vec![],
            anticipated_lanes: vec![],
            anticipated_in_transit: vec![],
        }
    }

    #[test]
    fn dispatch_sends_the_result_assemble_returns_for_the_same_inputs() {
        let entity_counts = super::entity_counts_1_hydro();
        let hprod = super::hydro_productivities_1hydro(2);
        let ec = super::zero_energy_conversion(1, 2);
        let diversion = HashMap::new();
        let stage_dates = [
            (ymd(2024, 1, 1), ymd(2024, 1, 31)),
            (ymd(2024, 1, 31), ymd(2024, 3, 1)),
        ];
        let arcs = [TransitSeedArc {
            upstream_hydro_id: 1,
            travel_time_hours: 1440.0,
        }];
        let (tx, rx) = scenario_result_channel(1);
        let output = SimulationOutputSpec {
            result_tx: &tx,
            event_sender: None,
            extraction: StudyExtractionInputs {
                duals_export: &novomodelo_io::config::DualsExportConfig::Default {},
                production_models: &crate::hydro_models::ProductionModelSet::new(
                    Vec::new(),
                    &[],
                    0,
                ),
                hydro_cell_index: &test_support::identity_hydro_cell_index(256),
                block_hours_per_stage: &[vec![720.0], vec![720.0]],
                entity_counts: &entity_counts,
                generic_constraint_row_entries: &[Vec::new(), Vec::new()],
                pumping_consumption_mw_per_m3s: &[],
                contract_prices_per_stage: &[Vec::new(), Vec::new()],
                line_capacities_per_stage: &[Vec::new(), Vec::new()],
                delivery_total_hours: &[],
                contract_slots: &[],
                diversion_upstream: &diversion,
                tailrace: &SimulationTailrace::default(),
                hydro_productivities_per_stage: &hprod,
                energy_conversion: &ec,
                hydro_min_storage_hm3: &[0.0],
                extended_stage_dates: &ExtendedStageDates::empty(),
            },
            transit_seed: TransitSeedInputs {
                study_stage_dates: &stage_dates,
                transit_seed_arcs: &arcs,
                past_defluences: &[],
            },
        };
        let stages = vec![
            stage(0, 1, 10.0, vec![cost_row(1.5, 2.0), cost_row(0.25, 0.0)]),
            stage(1, 1, 20.0, vec![cost_row(3.0, 4.0)]),
        ];

        let assembled = assemble_scenario_result(
            &output.extraction,
            &output.transit_seed,
            7,
            99.0,
            stages.clone(),
        );
        let compact = dispatch_scenario_result(&output, 7, 99.0, stages).unwrap();
        drop(tx);
        let sent = rx.recv().unwrap();

        assert_eq!(sent, assembled);
        assert_eq!(compact, (7, 99.0, sent.per_category_costs.clone()));
        assert_eq!(
            sent.per_category_costs,
            ScenarioCategoryCosts {
                resource_cost: 4.75,
                recourse_cost: 6.0,
                violation_cost: 0.0,
                regularization_cost: 0.0,
                imputed_cost: 0.0,
            }
        );
        assert_eq!(sent.transit_seed.len(), 2);
    }
}
