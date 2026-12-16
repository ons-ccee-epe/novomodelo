//! Simulation forward pass for policy evaluation.
//!
//! [`simulate`] evaluates the trained policy on scenarios. Scenarios distributed
//! across ranks via two-level distribution; within-rank parallelism via Rayon.
//! Seed domain separated from training. No per-scenario allocations on hot path.

use std::sync::mpsc::{Sender, SyncSender};

use novomodelo_comm::Communicator;
use novomodelo_core::TrainingEvent;
use novomodelo_solver::{ActiveProfile, SolverInterface, StageTemplate};
use novomodelo_stochastic::{ClassSampleRequest, ForwardNoiseTables, ForwardSampler, LibraryDraw};

use crate::cut::CutSet;
use crate::error::SddpError::{Infeasible, NonFiniteGenericConstraint, Solver};
use crate::simulation::state::{SimulationInputs, SimulationState};
use crate::{
    FutureCostFunction, SddpError,
    context::{SampleDraw, StageContext, TrainingContext},
    setup::node_graph::{NodePos, StageIdx, Traversal, advance_sampled_node},
    simulation::{
        config::SimulationConfig,
        error::SimulationError,
        extraction::{
            SimLookups, SimStageIds, StudyExtractionInputs, TransitSeedInputs,
            assemble_scenario_result,
        },
        types::{ScenarioCategoryCosts, SimulationScenarioResult, SimulationStageResult},
    },
    solve::{
        StageOpeningSolver,
        node_solve::{
            BasisApply, StageBasis, StageModel, StageNodeOutputs, StageNodeSolve, StagePolicy,
            StageRecording, TerminalTheta, solve_stage_node,
        },
    },
    solver_stats::SolverStatsDelta,
    workspace::{CapturedBasis, SolverWorkspace},
};

/// Reserved sentinel iteration for every simulation seed derivation call
/// (noise draws and, on a declared graph, the transition draw).
/// `training::session::iteration_range` is 1-based
/// (`start_iteration + 1 ..= max_iterations`), so `0` never collides with a
/// real training iteration — domain separation from the training forward
/// pass follows from this alone, structurally, with no scenario-index offset
/// required for that purpose.
pub(crate) const SIMULATION_ITERATION: u32 = 0;

/// Per-worker scenario cost accumulation: `(scenario_id, total_cost, category_costs)`.
pub(crate) type WorkerCosts = Vec<(u32, f64, ScenarioCategoryCosts)>;

/// Per-worker solver statistics: `(scenario_id, opening, delta)`.
///
/// `opening` is always `-1` for simulation (no opening loop); the sentinel maps
/// to a NULL `Int32` in the parquet schema.
pub(crate) type WorkerStats = Vec<(u32, i32, SolverStatsDelta)>;

/// Result of a simulation run, containing per-scenario costs and solver statistics.
#[derive(Debug)]
pub struct SimulationRunResult {
    /// Per-scenario `(scenario_id, total_cost, category_costs)`, sorted by `scenario_id`.
    pub costs: Vec<(u32, f64, ScenarioCategoryCosts)>,
    /// Per-scenario `(scenario_id, opening, delta)`, sorted by `scenario_id`.
    pub solver_stats: Vec<(u32, i32, SolverStatsDelta)>,
    /// The run's resolved census leaf-path weights (canonical path order) when
    /// the traversal was `Enumerated`, else `None` — the exact
    /// [`crate::simulation::SimulationWeighting::Census`] input the caller feeds
    /// to [`crate::simulation::aggregate_simulation`], carried out here so the
    /// aggregation reuses the one `EnumeratedPlan` this run already built rather
    /// than re-resolving the `Traversal` a second time.
    pub census_weights: Option<Vec<f64>>,
}

/// Output-related inputs bundled from the caller for [`simulate`].
///
/// Groups the output channel, optional event sender, and the study-level
/// extraction and rolling-seed inputs that would otherwise push the argument
/// count of `simulate` beyond seven.
pub struct SimulationOutputSpec<'a> {
    /// Bounded channel used to stream completed scenario results to the caller.
    pub result_tx: &'a SyncSender<SimulationScenarioResult>,

    /// Optional event sender for streaming progress events to the CLI/UI.
    pub event_sender: Option<Sender<TrainingEvent>>,

    /// Study-level inputs to per-stage result extraction.
    pub extraction: StudyExtractionInputs<'a>,

    /// Inputs to the per-scenario rolling-seed emitter.
    pub transit_seed: TransitSeedInputs<'a>,
}

/// Per-scenario context bundled for `process_scenario_stages`.
///
/// Groups the scenario identifiers, scratch buffers, and noise sampler so the
/// processor does not exceed the clippy `too_many_arguments` budget.
pub(crate) struct ScenarioIds<'a> {
    /// Global scenario index (0-based), equal to `global_scenario`.
    pub(crate) scenario_id: u32,
    /// This scenario's "path" identity passed to `ForwardSampler::sample` and
    /// the transition draw — the scenario's own native id, mirroring how a
    /// training forward pass's global scenario index plays the same role.
    pub(crate) global_scenario: u32,
    /// Total simulation scenario count, passed to `SampleRequest::total_scenarios`.
    pub(crate) total_scenarios: u32,
    /// Caller-owned buffer for raw noise output (reused across stages).
    pub(crate) raw_noise_buf: &'a mut [f64],
    /// Caller-owned gather/correlate scratch for wide correlation groups (reused across stages).
    pub(crate) corr_scratch: &'a mut [f64],
    /// Noise sampler used to draw per-stage stochastic values.
    pub(crate) sampler: &'a ForwardSampler<'a>,
    /// Per-run scenario-invariant tables backing `sampler`'s `OutOfSample` draws.
    pub(crate) noise_tables: &'a ForwardNoiseTables,
    /// The stage-0 root's canonical `NodeGraph` position — this scenario's
    /// sampled walk starts here, mirroring the training forward pass.
    pub(crate) root_node: NodePos,
}

/// Load-path inputs for `solve_simulation_stage`, indexed by node via
/// [`Self::stage`].
pub(crate) struct SimScenarioLoadSpec<'a> {
    /// Frozen template per pool; always populated after the startup re-freeze.
    pub(crate) frozen_templates: &'a [StageTemplate],
    /// Warm-start basis cache, one entry per canonical `NodeGraph` position
    /// (`build_basis_cache_from_checkpoint`'s and the training session's own
    /// `BasisStore`'s shape) — never per stage: on a branching graph several
    /// nodes share a stage, and a stage-keyed lookup would silently warm-start
    /// from whichever node's basis happened to land at that stage index,
    /// going cold for every other node sharing it.
    pub(crate) node_bases: &'a [Option<CapturedBasis>],
    /// `primal_feasibility_tolerance` of the simulation solver profile, which
    /// resolves an absent `violation_tolerance`. The tolerance is not exercised
    /// in simulation: the lazy solve seeds every active cut, so no candidate is
    /// left to score.
    pub(crate) solver_tolerance: f64,
    /// The cuts `frozen_templates` hold.
    pub(crate) cut_set: CutSet,
}

impl<'a> SimScenarioLoadSpec<'a> {
    /// `pool_id` indexes the per-pool frozen overlay; `node` indexes the
    /// node-keyed warm-start basis cache — both the visited node's own.
    #[inline]
    pub(crate) fn stage(
        &self,
        node: NodePos,
        pool_id: usize,
    ) -> (StageModel<'a>, Option<&'a CapturedBasis>) {
        (
            StageModel {
                frozen: &self.frozen_templates[pool_id],
            },
            self.node_bases.get(node.0).and_then(Option::as_ref),
        )
    }
}

/// Map a stage-solve [`SddpError`] to a
/// [`SimulationError`], carrying the scenario/stage ids. Shared by the frozen and
/// lazy modes of [`StageOpeningSolver`] so both report failures identically.
fn map_sim_solver_error(e: SddpError, ids: &SimStageIds) -> SimulationError {
    match e {
        NonFiniteGenericConstraint {
            constraint_id,
            location,
            value,
            block,
            ..
        } => SimulationError::NonFiniteGenericConstraint {
            scenario_id: ids.scenario_id,
            stage_id: ids.stage_id_u32,
            block,
            constraint_id,
            location,
            value,
        },
        Infeasible { .. } => SimulationError::LpInfeasible {
            scenario_id: ids.scenario_id,
            stage_id: ids.stage_id_u32,
            solver_message: "LP infeasible".to_string(),
        },
        Solver(other) => SimulationError::SolverError {
            scenario_id: ids.scenario_id,
            stage_id: ids.stage_id_u32,
            solver_message: other.to_string(),
        },
        other => SimulationError::SolverError {
            scenario_id: ids.scenario_id,
            stage_id: ids.stage_id_u32,
            solver_message: format!("{other}"),
        },
    }
}

/// Solve one stage for one simulation scenario, updating workspace in-place.
///
/// Returns `(immediate_cost, SimulationStageResult)`. The warm-start basis is a
/// read-only, per-stage training artifact, so determinism is preserved. Under
/// dynamic cut-selection the stage is solved lazily against the cut pool from the
/// cut-free base template (the frozen cut rows are unused); the realized primal is
/// identical at the optimum by exactness. The lazy solve seeds every active cut, so
/// scoring finds no candidate and `dcs.violation_tolerance` is never exercised.
pub(crate) fn solve_simulation_stage<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    ctx: &StageContext<'_>,
    fcf: &FutureCostFunction,
    training_ctx: &TrainingContext<'_>,
    load_spec: &SimScenarioLoadSpec<'_>,
    output: &SimulationOutputSpec<'_>,
    ids: &SimStageIds,
    lookups: &SimLookups,
    raw_noise: &[f64],
) -> Result<(f64, SimulationStageResult), SimulationError> {
    let pool_id = training_ctx.node_graph.nodes[ids.node].pool_id;
    let (model, warm_basis) = load_spec.stage(ids.node, pool_id);
    let opening_solver = StageOpeningSolver::from_dcs_params(
        training_ctx
            .dcs
            .map(|config| config.resolve(load_spec.solver_tolerance)),
    );
    let mut result = None;
    let cost = solve_stage_node(
        ws,
        ctx,
        training_ctx,
        &StageNodeSolve {
            t: ids.t,
            node: ids.node,
            scenario_index: ids.scenario_id as usize,
            raw_noise,
            model,
            policy: StagePolicy {
                pool: &fcf.pools[pool_id],
                cut_set: load_spec.cut_set,
                iteration: None,
                opening_solver: &opening_solver,
                terminal_theta: TerminalTheta::Free,
            },
            basis: StageBasis {
                stored: if opening_solver.captures_basis() {
                    warm_basis
                } else {
                    None
                },
                apply: BasisApply::SlotReconstruct,
            },
            fusion_cut_state: None,
        },
        StageNodeOutputs {
            fused: None,
            recording: Some(StageRecording {
                extraction: &output.extraction,
                lookups,
                ids,
                out: &mut result,
            }),
        },
    )
    .map_err(|e| map_sim_solver_error(e, ids))?;
    let Some(result) = result else {
        unreachable!("a recorded solve fills its result slot whenever it returns Ok");
    };
    Ok((cost, result))
}

/// Reset workspace state to the initial conditions for a new scenario.
pub(crate) fn reset_scenario_state<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    sampler: &ForwardSampler<'_>,
    global_scenario: u32,
    total_scenarios: u32,
    inflow_lags_start: usize,
    training_ctx: &TrainingContext<'_>,
    root_node: NodePos,
) {
    // Reset solver simplex state at the scenario boundary so a scenario's result
    // cannot depend on which scenarios ran before it (determinism across thread/
    // rank counts). No-op for HiGHS; recreates the model for CLP, whose
    // `Clp_loadProblem` leaves the rim/pricing state stale.
    ws.solver.reset_solver_state();

    let TrainingContext {
        initial_state,
        lag_accum_seed,
        lag_weight_seed,
        node_graph,
        ..
    } = training_ctx;
    let (node_opening_offset, node_opening_len) = node_graph.node_opening_range(root_node);
    ws.current_state.clear();
    ws.current_state.extend_from_slice(initial_state);
    sampler.apply_initial_state(
        &ClassSampleRequest {
            iteration: SIMULATION_ITERATION,
            scenario: global_scenario,
            stage: 0,
            stage_idx: 0,
            total_scenarios,
            noise_group_id: 0,
            node_opening_offset,
            node_opening_len,
            pinned_scenario: node_graph.node_pinned_scenario(root_node),
        },
        &mut ws.current_state,
        inflow_lags_start,
    );
    // Seed (or zero) the lag accumulator so it does not carry state across
    // scenarios; a non-empty seed pre-fills the partial period with pre-study data.
    if lag_accum_seed.is_empty() {
        ws.scratch.lag_accumulator.fill(0.0);
        ws.scratch.lag_weight_accum.fill(0.0);
    } else {
        ws.scratch.lag_accumulator[..lag_accum_seed.len()].copy_from_slice(lag_accum_seed);
        ws.scratch.lag_weight_accum[..lag_weight_seed.len()].copy_from_slice(lag_weight_seed);
    }
    ws.scratch.downstream_accumulator.fill(0.0);
    ws.scratch.downstream_weight_accum = 0.0;
    ws.scratch.downstream_completed_lags.fill(0.0);
    ws.scratch.downstream_n_completed = 0;
}

/// Advance `node` to the one this scenario visits at `t + 1` (chain-parity
/// contract stated once at
/// [`advance_sampled_node`]).
fn advance_simulation_node(
    training_ctx: &TrainingContext<'_>,
    node: NodePos,
    stage_id_u32: u32,
    global_scenario: u32,
) -> NodePos {
    advance_sampled_node(
        training_ctx.node_graph,
        node,
        SIMULATION_ITERATION,
        global_scenario,
        stage_id_u32,
    )
}

pub(crate) fn process_scenario_stages<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    ctx: &StageContext<'_>,
    fcf: &FutureCostFunction,
    training_ctx: &TrainingContext<'_>,
    load_spec: &SimScenarioLoadSpec<'_>,
    output: &SimulationOutputSpec<'_>,
    ids: &mut ScenarioIds<'_>,
    lookups: &SimLookups,
) -> Result<(f64, Vec<SimulationStageResult>), SimulationError> {
    let TrainingContext {
        horizon,
        state,
        node_graph,
        ..
    } = training_ctx;
    let num_stages = horizon.num_stages();
    reset_scenario_state(
        ws,
        ids.sampler,
        ids.global_scenario,
        ids.total_scenarios,
        state.state_dim_lag_range().start,
        training_ctx,
        ids.root_node,
    );
    let mut total_cost = 0.0_f64;
    let mut stage_results = Vec::with_capacity(num_stages);
    let mut node = ids.root_node;

    for t in (0..num_stages).map(StageIdx) {
        // Seeds key off the positional stage index `t` (unchanged — a re-key here
        // would perturb the noise/transition draws).
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let stage_seed = t.0 as u32;
        let noise = ids.sampler.sample(ctx.sample_request(
            node_graph,
            t,
            node,
            SampleDraw {
                iteration: SIMULATION_ITERATION,
                scenario: ids.global_scenario,
                total_scenarios: ids.total_scenarios,
                tables: ids.noise_tables,
                noise_buf: ids.raw_noise_buf,
                corr_scratch: ids.corr_scratch,
            },
        ))?;
        let raw_noise = noise.as_slice();

        let (cost, result) = solve_simulation_stage(
            ws,
            ctx,
            fcf,
            training_ctx,
            load_spec,
            output,
            &SimStageIds::at(ctx, node_graph, t, node, ids.scenario_id),
            lookups,
            raw_noise,
        )?;
        total_cost += ctx.cumulative_discount_factor(t) * cost;
        stage_results.push(result);

        if t.next().0 < num_stages {
            node = advance_simulation_node(training_ctx, node, stage_seed, ids.global_scenario);
        }
    }
    Ok((total_cost, stage_results))
}

/// Emit an in-progress simulation event if a sender is available.
pub(crate) fn emit_sim_progress(
    sender: Option<&Sender<TrainingEvent>>,
    scenario_cost: f64,
    solve_time_ms: f64,
    lp_solves: u64,
    completed: u32,
    total: u32,
    elapsed_ms: u64,
) {
    if let Some(s) = sender {
        let _ = s.send(TrainingEvent::SimulationProgress {
            scenarios_complete: completed,
            scenarios_total: total,
            elapsed_ms,
            scenario_cost,
            solve_time_ms,
            lp_solves,
        });
    }
}

/// Assembles the scenario result, sends it through the channel, and returns a
/// compact `(scenario_id, total_cost, category_costs)` tuple for MPI aggregation.
pub(crate) fn dispatch_scenario_result(
    output: &SimulationOutputSpec<'_>,
    scenario_id: u32,
    total_cost: f64,
    stage_results: Vec<SimulationStageResult>,
) -> Result<(u32, f64, ScenarioCategoryCosts), SimulationError> {
    let result = assemble_scenario_result(
        &output.extraction,
        &output.transit_seed,
        scenario_id,
        total_cost,
        stage_results,
    );
    let compact_category = result.per_category_costs.clone();
    output
        .result_tx
        .send(result)
        .map_err(|_| SimulationError::ChannelClosed)?;
    Ok((scenario_id, total_cost, compact_category))
}

/// Evaluate the trained SDDP policy on a set of scenarios, with the active cuts
/// in every stage LP.
///
/// # Errors
///
/// Returns `Err(SimulationError::LpInfeasible { .. })` when a stage LP has no
/// feasible solution, `Err(SimulationError::SolverError { .. })` for other
/// terminal LP solver failures, and `Err(SimulationError::ChannelClosed)` when
/// the channel receiver has been dropped.
// RATIONALE: splitting would only relocate the parameter list, not reduce it —
// SimulationInputs already bundles what can be bundled.
#[allow(clippy::too_many_arguments)]
pub fn simulate<S, C: Communicator>(
    workspaces: &mut [SolverWorkspace<S>],
    ctx: &StageContext<'_>,
    fcf: &FutureCostFunction,
    training_ctx: &TrainingContext<'_>,
    config: &SimulationConfig,
    output: SimulationOutputSpec<'_>,
    frozen_templates: Option<&[StageTemplate]>,
    node_bases: &[Option<CapturedBasis>],
    comm: &C,
    traversal: &Traversal,
) -> Result<SimulationRunResult, SimulationError>
where
    S: SolverInterface<Profile = ActiveProfile> + Send,
{
    run_simulation(&mut SimulationInputs {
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
    })
}

/// Evaluate the trained SDDP policy with the cuts of `inputs.cut_set` in every
/// stage LP.
///
/// All scheduling, freeze logic, and rayon parallelism live in
/// `crate::simulation::state`.
///
/// # Errors
///
/// Same as [`simulate`].
pub(crate) fn run_simulation<S, C: Communicator>(
    inputs: &mut SimulationInputs<'_, S, C>,
) -> Result<SimulationRunResult, SimulationError>
where
    S: SolverInterface<Profile = ActiveProfile> + Send,
{
    let mut state = SimulationState::new();
    state.set_profile(inputs.config.profile);
    state.run(inputs)
}

#[cfg(test)]
mod tests;
