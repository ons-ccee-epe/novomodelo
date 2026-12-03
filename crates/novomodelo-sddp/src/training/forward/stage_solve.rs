//! Per-(scenario, stage) LP solve kernel for the forward pass.
//!
//! All scratch is owned by the workspace and reused across scenarios; no
//! allocation occurs on this hot path.

use novomodelo_solver::SolverInterface;

use crate::{
    context::{StageContext, TrainingContext},
    cut::CutSet,
    error::SddpError,
    solve::{
        StageOpeningSolver,
        node_solve::{
            BasisApply, StageBasis, StageModel, StageNodeOutputs, StageNodeSolve, StagePolicy,
            StageRecording, TerminalTheta, solve_stage_node,
        },
    },
    training::stage_solve_prep::closing_partial_sum,
    trajectory::TrajectoryRecord,
    workspace::{BasisStoreSliceMut, SolverWorkspace},
};

use super::{StageKey, capture_forward_basis};

/// Execute the stage-level LP solve for one (scenario, stage) pair.
///
/// Returns the stage cost on success.
///
/// # Errors
///
/// Returns `Err(SddpError::Infeasible)` when the stage LP is infeasible, or
/// `Err(SddpError::Solver)` for any other terminal solver failure.
pub(crate) fn run_forward_stage<S: SolverInterface + Send>(
    ws: &mut SolverWorkspace<S>,
    basis_slice: &mut BasisStoreSliceMut<'_>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    key: &StageKey<'_>,
    worker_records: &mut [TrajectoryRecord],
) -> Result<f64, SddpError> {
    forward_stage(
        ws,
        basis_slice,
        ctx,
        training_ctx,
        key,
        worker_records,
        None,
    )
}

/// [`run_forward_stage`] that also writes the stage's simulation-style result to `recording`.
///
/// # Errors
///
/// As [`run_forward_stage`].
pub(crate) fn run_forward_stage_recorded<S: SolverInterface + Send>(
    ws: &mut SolverWorkspace<S>,
    basis_slice: &mut BasisStoreSliceMut<'_>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    key: &StageKey<'_>,
    worker_records: &mut [TrajectoryRecord],
    recording: StageRecording<'_>,
) -> Result<f64, SddpError> {
    forward_stage(
        ws,
        basis_slice,
        ctx,
        training_ctx,
        key,
        worker_records,
        Some(recording),
    )
}

fn forward_stage<S: SolverInterface + Send>(
    ws: &mut SolverWorkspace<S>,
    basis_slice: &mut BasisStoreSliceMut<'_>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    key: &StageKey<'_>,
    worker_records: &mut [TrajectoryRecord],
    recording: Option<StageRecording<'_>>,
) -> Result<f64, SddpError> {
    let StageKey {
        t,
        m,
        local_m,
        iteration,
        raw_noise,
        basis_row_capacity,
        frozen,
        pool,
        dcs,
        node,
    } = *key;
    let node_id = training_ctx.node_graph.node_ids[node];
    let template = ctx.template(t);
    let rec = &mut worker_records[local_m * training_ctx.horizon.num_stages() + t.0];
    let lag_point =
        training_ctx.cut_state_layouts[training_ctx.node_graph.nodes[node].pool_id].lag_point();
    if let Some(partial_sum) = closing_partial_sum(lag_point, &ws.scratch.lag_accumulator) {
        rec.partial_sum.clear();
        rec.partial_sum.extend_from_slice(partial_sum);
    }

    let opening_solver = StageOpeningSolver::from_dcs_params(dcs);
    let stage_cost = solve_stage_node(
        ws,
        ctx,
        training_ctx,
        &StageNodeSolve {
            t,
            node,
            scenario_index: m,
            raw_noise,
            model: StageModel { frozen },
            policy: StagePolicy {
                pool,
                cut_set: CutSet::Active,
                iteration: Some(iteration),
                opening_solver: &opening_solver,
                terminal_theta: TerminalTheta::PinnedUnlessBoundary,
            },
            basis: StageBasis {
                // Warm-start basis keyed by NODE, matching the backward pass and the
                // store's node axis; keying by stage would alias sibling nodes that
                // share a stage, forcing every branching warm-start cold.
                stored: if opening_solver.captures_basis() {
                    basis_slice.get_mut(m, node).as_ref()
                } else {
                    None
                },
                apply: BasisApply::SlotReconstruct,
            },
            fusion_cut_state: None,
        },
        StageNodeOutputs {
            fused: None,
            recording,
        },
    )
    .inspect_err(|e| {
        // Invalidate the stored basis on Infeasible so the next warm-start
        // attempt cold-solves.
        if opening_solver.captures_basis() && matches!(e, SddpError::Infeasible { .. }) {
            *basis_slice.get_mut(m, node) = None;
        }
    })?;

    rec.stage_cost = stage_cost;
    rec.node_id = node_id;
    rec.state.clear();
    rec.state.extend_from_slice(&ws.current_state);
    if t.0 > 0 && opening_solver.solves_frozen_rows() {
        rec.frozen_brackets
            .write(iteration, node_id, &ws.scratch.cut_bracket_buf);
    }

    if opening_solver.captures_basis() {
        capture_forward_basis(
            &mut ws.solver,
            basis_slice.get_mut(m, node),
            template,
            basis_row_capacity,
            pool,
            node_id,
        );
    }
    Ok(stage_cost)
}
