//! A kernel-level probe: one trained policy's trajectory walked stage by stage through
//! `solve_stage_node`, with the descriptor values that differ between the production callers
//! chosen by the caller.

use novomodelo_comm::LocalBackend;
use novomodelo_solver::{ActiveSolver, FreezeScratch, StageTemplate, freeze_rows_into_template};
use novomodelo_stochastic::context::ClassSchemes;
use novomodelo_stochastic::{ForwardNoiseTables, ForwardSamplerConfig, build_forward_sampler};

use super::empty_row_batch;
use crate::{
    SddpError, StudySetup,
    context::SampleDraw,
    cut::{CutSet, row::build_cut_set_row_batch_into},
    setup::node_graph::StageIdx,
    simulation::{
        pipeline::{SimLookups, SimStageIds, reset_scenario_state},
        types::SimulationStageResult,
    },
    solve::{
        StageOpeningSolver,
        node_solve::{
            BasisApply, StageBasis, StageModel, StageNodeOutputs, StageNodeSolve, StagePolicy,
            StageRecording, TerminalTheta, solve_stage_node,
        },
        solver_phase::SolverProfiles,
    },
};

/// The kernel descriptor values that differ between the production callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbePolicy {
    /// Pin the terminal stage's theta unless boundary cuts are loaded; `false` leaves it free.
    pub terminal_theta_pinned: bool,
    /// Solve against every cut of the pool instead of its active cuts.
    pub cut_set_all: bool,
    /// The iteration clock the solve reads; `None` where none applies.
    pub iteration: Option<u64>,
}

impl ProbePolicy {
    /// The sampled forward pass's values at `iteration`.
    #[must_use]
    pub fn forward(iteration: u64) -> Self {
        Self {
            terminal_theta_pinned: true,
            cut_set_all: false,
            iteration: Some(iteration),
        }
    }

    /// The simulation's values.
    #[must_use]
    pub fn simulation() -> Self {
        Self {
            terminal_theta_pinned: false,
            cut_set_all: true,
            iteration: None,
        }
    }
}

/// Trains `setup` for `iterations` iterations, then walks scenario `scenario`'s chain trajectory
/// through `solve_stage_node` on a fresh workspace, recording every stage's result.
///
/// `setup` must be untrained and stop at `iterations`. The stage noise is the forward sampler's
/// draw for `(iterations, scenario)`, so equal calls solve equal noise whatever `policy` is. The
/// initial lags come from the simulation's scenario reset, which is exact for in-sample noise.
///
/// # Errors
///
/// Returns the training's, the sampler's and the stage solves' errors, and
/// `SddpError::Validation` when training stops before `iterations` or a stage has no alive node.
pub fn walk_trajectory(
    setup: &mut StudySetup,
    iterations: u32,
    scenario: usize,
    policy: ProbePolicy,
) -> Result<Vec<SimulationStageResult>, SddpError> {
    train(setup, iterations)?;

    let setup = &*setup;
    let ctx = setup.stage_ctx();
    let training_ctx = setup.training_ctx();
    let node_graph = training_ctx.node_graph;
    let extraction = setup.stage_extraction();
    let lookups = SimLookups::build(
        training_ctx.study_dims,
        ctx.geometry_per_stage,
        extraction.hydro_cell_index,
        extraction.entity_counts.hydro_ids.len(),
    );
    let cut_set = if policy.cut_set_all {
        CutSet::All
    } else {
        CutSet::Active
    };
    let frozen = frozen_templates(setup, cut_set);

    let total_scenarios = setup.fcf.forward_passes;
    let scenario_id = u32::try_from(scenario)
        .map_err(|_| SddpError::Validation(format!("scenario {scenario} does not fit a u32")))?;
    let sampler = build_forward_sampler(ForwardSamplerConfig {
        class_schemes: ClassSchemes {
            inflow: Some(training_ctx.inflow_scheme),
            load: Some(training_ctx.load_scheme),
            ncs: Some(training_ctx.ncs_scheme),
        },
        ctx: training_ctx.stochastic,
        forward_seed: training_ctx.stochastic.forward_seed(),
        stages: training_ctx.stages,
        historical_library: training_ctx.historical_library,
        external_inflow_library: training_ctx.external_inflow_library,
        external_load_library: training_ctx.external_load_library,
        external_ncs_library: training_ctx.external_ncs_library,
    })?;
    let mut tables = ForwardNoiseTables::default();
    sampler.rebuild_noise_tables(
        iterations,
        total_scenarios,
        ctx.noise_group_ids,
        &mut tables,
    )?;
    let noise_dim = training_ctx.stochastic.dim();
    let mut noise_buf = vec![0.0; noise_dim];
    let mut corr_scratch = vec![0.0; 2 * noise_dim];

    let node_at = |t: StageIdx| {
        node_graph.frontier_node(t).ok_or_else(|| {
            SddpError::Validation(format!("node graph: stage {t} carries no alive node"))
        })
    };
    let mut workspaces = setup
        .create_workspace_pool(&LocalBackend, 1, ActiveSolver::new)
        .map_err(SddpError::Solver)?
        .workspaces;
    let ws = &mut workspaces[0];
    reset_scenario_state(
        ws,
        &sampler,
        scenario_id,
        total_scenarios,
        training_ctx.state.state_dim_lag_range().start,
        &training_ctx,
        node_at(StageIdx(0))?,
    );

    let terminal_theta = if policy.terminal_theta_pinned {
        TerminalTheta::PinnedUnlessBoundary
    } else {
        TerminalTheta::Free
    };
    let num_stages = training_ctx.horizon.num_stages();
    let mut results = Vec::with_capacity(num_stages);
    for t in (0..num_stages).map(StageIdx) {
        let node = node_at(t)?;
        let pool_id = node_graph.nodes[node].pool_id;
        let noise = sampler.sample(ctx.sample_request(
            node_graph,
            t,
            node,
            SampleDraw {
                iteration: iterations,
                scenario: scenario_id,
                total_scenarios,
                tables: &tables,
                noise_buf: &mut noise_buf,
                corr_scratch: &mut corr_scratch,
            },
        ))?;
        #[expect(
            clippy::cast_sign_loss,
            reason = "declared study stage ids are non-negative"
        )]
        let stage_id_u32 = ctx.study_stage_id(t) as u32;
        let ids = SimStageIds {
            t,
            stage_id_u32,
            scenario_id,
            node,
            node_id: node_graph.node_ids[node],
        };
        let mut result = None;
        solve_stage_node(
            ws,
            &ctx,
            &training_ctx,
            &StageNodeSolve {
                t,
                node,
                scenario_index: scenario,
                raw_noise: noise.as_slice(),
                model: StageModel {
                    frozen: &frozen[pool_id],
                },
                policy: StagePolicy {
                    pool: &setup.fcf.pools[pool_id],
                    cut_set,
                    iteration: policy.iteration,
                    opening_solver: &StageOpeningSolver::Frozen,
                    terminal_theta,
                },
                basis: StageBasis {
                    stored: None,
                    apply: BasisApply::SlotReconstruct,
                },
                fusion_cut_state: None,
            },
            StageNodeOutputs {
                fused: None,
                recording: Some(StageRecording {
                    extraction: &extraction,
                    lookups: &lookups,
                    ids: &ids,
                    out: &mut result,
                }),
            },
        )?;
        results.extend(result);
    }
    Ok(results)
}

fn train(setup: &mut StudySetup, iterations: u32) -> Result<(), SddpError> {
    let mut solver = ActiveSolver::new().map_err(SddpError::Solver)?;
    let outcome = setup.train_with_solver_profiles(
        &mut solver,
        &LocalBackend,
        1,
        ActiveSolver::new,
        SolverProfiles::default(),
    )?;
    if let Some(error) = outcome.error {
        return Err(error);
    }
    if outcome.result.iterations != u64::from(iterations) {
        return Err(SddpError::Validation(format!(
            "training ran {} iterations, the probe needs {iterations}",
            outcome.result.iterations
        )));
    }
    Ok(())
}

fn frozen_templates(setup: &StudySetup, cut_set: CutSet) -> Vec<StageTemplate> {
    let ctx = setup.stage_ctx();
    let training_ctx = setup.training_ctx();
    let node_graph = training_ctx.node_graph;
    let mut freeze_batch = empty_row_batch();
    let mut freeze_scratch = FreezeScratch::new();
    (0..node_graph.n_pools)
        .map(|pool| {
            let template = ctx.template(node_graph.pool_stage[pool]);
            build_cut_set_row_batch_into(
                &mut freeze_batch,
                &setup.fcf,
                pool,
                cut_set,
                training_ctx.state,
                &training_ctx.cut_state_layouts[pool],
                &template.col_scale,
            );
            let mut frozen = StageTemplate::empty();
            freeze_rows_into_template(template, &freeze_batch, &mut frozen, &mut freeze_scratch);
            frozen
        })
        .collect()
}
