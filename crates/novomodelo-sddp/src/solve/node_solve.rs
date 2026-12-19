//! The per-node stage solve the forward and simulation drivers run: model load,
//! prep, solve, stage cost, outgoing state.

use novomodelo_io::config::DualFamily;
use novomodelo_solver::{SolverInterface, StageTemplate};

use crate::{
    context::{StageContext, TrainingContext},
    cut::{
        CutPool, CutSet,
        chain_rule::ChainRuleScratch,
        duals_extraction::{
            ChainRuleStageInputs, DualExtractionSpec, OpeningDualBuffers, extract_opening_cut,
        },
    },
    error::SddpError,
    indexer::{ChainRuleSlots, CutStateProjection},
    setup::node_graph::{NodePos, StageIdx},
    simulation::{
        extraction::{SimLookups, SimStageIds, StudyExtractionInputs, extract_sim_stage_result},
        types::SimulationStageResult,
    },
    workspace::{CapturedBasis, SolverWorkspace},
};

use super::{
    LazyInputs, StageOpeningSolver,
    stage_solve::{
        StageInputs, advance_worker_state, fill_unscaled, fill_unscaled_dual,
        fill_unscaled_reduced_cost, run_stage_solve_terminal_static,
    },
    stage_solve_prep::{
        SingleSolvePrepParams, StageSolvePrep, StateSource, debug_assert_live_weight_is_replayed,
    },
};

/// A node's terminal-leaf subgradient, captured on the forward for the
/// backward to consume instead of re-solving (`NodeGraph::is_external_terminal_leaf`).
/// `captured` is `false` for every non-eligible node; `objective`/`subgradient`
/// are meaningful only when it is `true`.
#[derive(Clone, Default)]
pub(crate) struct FusedTerminalSlice {
    pub(crate) captured: bool,
    pub(crate) objective: f64,
    /// The opening's cut coefficients in the parent projection: the chain-rule result.
    pub(crate) subgradient: Vec<f64>,
}

impl FusedTerminalSlice {
    /// An uncaptured slice whose subgradient never grows past `n_state` entries.
    pub(crate) fn with_capacity(n_state: usize) -> Self {
        Self {
            subgradient: Vec::with_capacity(n_state),
            ..Self::default()
        }
    }
}

/// The LP the kernel solves: `frozen` is the all-cuts template of the frozen
/// path; the lazy path loads the stage's cut-free base instead.
#[derive(Clone, Copy)]
pub(crate) struct StageModel<'a> {
    pub(crate) frozen: &'a StageTemplate,
}

/// How a terminal stage prices theta. `PinnedUnlessBoundary` zeroes it, except
/// where boundary cuts are loaded: those constrain theta from below. `Free`
/// keeps the builder's bounds.
#[derive(Clone, Copy)]
pub(crate) enum TerminalTheta {
    PinnedUnlessBoundary,
    Free,
}

/// The cuts the stage is solved against: those of `cut_set`. `iteration` is
/// `None` where no iteration clock applies; the kernel then reads it as 0.
#[derive(Clone, Copy)]
pub(crate) struct StagePolicy<'a> {
    pub(crate) pool: &'a CutPool,
    pub(crate) cut_set: CutSet,
    pub(crate) iteration: Option<u64>,
    pub(crate) opening_solver: &'a StageOpeningSolver,
    pub(crate) terminal_theta: TerminalTheta,
}

/// How a frozen solve applies its stored basis. `TerminalOneToOne` is the sole
/// licensed bypass of `reconstruct_basis`: forward-only, frozen-only, active-set
/// only, and only where the pool's cut set is provably invariant (the terminal
/// leaf).
#[derive(Clone, Copy)]
pub(crate) enum BasisApply {
    SlotReconstruct,
    TerminalOneToOne,
}

/// The warm-start basis and how to apply it; the only route by which the
/// kernel reads a stored basis.
#[derive(Clone, Copy)]
pub(crate) struct StageBasis<'a> {
    pub(crate) stored: Option<&'a CapturedBasis>,
    pub(crate) apply: BasisApply,
}

#[derive(Clone, Copy)]
pub(crate) struct StageNodeSolve<'a> {
    pub(crate) t: StageIdx,
    pub(crate) node: NodePos,
    pub(crate) scenario_index: usize,
    pub(crate) raw_noise: &'a [f64],
    pub(crate) model: StageModel<'a>,
    pub(crate) policy: StagePolicy<'a>,
    pub(crate) basis: StageBasis<'a>,
    pub(crate) fusion_cut_state: Option<&'a CutStateProjection>,
}

/// The simulation's per-stage extraction request: the solve's duals are
/// unscaled from its own view and the result is written to `out`.
pub(crate) struct StageRecording<'o> {
    pub(crate) extraction: &'o StudyExtractionInputs<'o>,
    pub(crate) lookups: &'o SimLookups,
    pub(crate) ids: &'o SimStageIds,
    pub(crate) out: &'o mut Option<SimulationStageResult>,
}

/// What the kernel writes besides its return value. `fused` is filled from the
/// solved view in either solve mode, or marked uncaptured when
/// `fusion_cut_state` is `None`. `recording` is filled after the outgoing state
/// is advanced.
pub(crate) struct StageNodeOutputs<'o> {
    pub(crate) fused: Option<&'o mut FusedTerminalSlice>,
    pub(crate) recording: Option<StageRecording<'o>>,
}

/// Loads the model, solves one node at the incoming state on `ws.current_state`,
/// leaves the outgoing state there and returns the raw stage cost. The caller
/// owns `reset_solver_state`, the basis capture and the trajectory record.
///
/// # Errors
///
/// Propagates `SddpError::NonFiniteGenericConstraint` from the prep and
/// `SddpError::Infeasible`/`SddpError::Solver` from the LP solve.
pub(crate) fn solve_stage_node<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    solve: &StageNodeSolve<'_>,
    outputs: StageNodeOutputs<'_>,
) -> Result<f64, SddpError> {
    let StageNodeSolve {
        t,
        node,
        scenario_index,
        policy,
        basis,
        fusion_cut_state,
        ..
    } = *solve;
    let StagePolicy {
        pool,
        cut_set,
        iteration,
        opening_solver,
        ..
    } = policy;
    let StageNodeOutputs {
        fused: fused_out,
        recording,
    } = outputs;
    let node_graph = training_ctx.node_graph;
    let pool_id = node_graph.nodes[node].pool_id;
    let resident = &training_ctx.cut_state_layouts[pool_id];
    let state = training_ctx.state;
    let is_terminal = training_ctx.horizon.is_terminal(t.next().0);

    prepare_stage_solve(ws, ctx, training_ctx, solve, resident)?;

    let col_scale = &ctx.template(t).col_scale;
    let row_scale = &ctx.template(t).row_scale;

    let fuses = fused_out.is_some() && fusion_cut_state.is_some();

    // Taken out before the solve so they can be filled from `view` slices tied to
    // `ws`; restored after the last read so the next stage reuses the allocation.
    let mut unscaled_primal = std::mem::take(&mut ws.scratch.unscaled_primal);
    let mut unscaled_dual = std::mem::take(&mut ws.scratch.unscaled_dual);
    let mut unscaled_reduced_cost = std::mem::take(&mut ws.scratch.unscaled_reduced_cost);
    let (cut_row_slots, mut state_duals, mut coupled_duals, mut cut_dual_slots) = if fuses {
        (
            std::mem::take(&mut ws.scratch.cut_slots_buf),
            std::mem::take(&mut ws.backward_accum.state_duals_buf),
            std::mem::take(&mut ws.backward_accum.coupled_duals_buf),
            std::mem::take(&mut ws.backward_accum.cut_dual_slots),
        )
    } else {
        Default::default()
    };
    let mut opening_duals = OpeningDualBuffers {
        state_duals: &mut state_duals,
        coupled_duals: &mut coupled_duals,
        cut_dual_slots: &mut cut_dual_slots,
    };
    let mut chain_scratch = if fuses {
        std::mem::take(&mut ws.backward_accum.chain_scratch)
    } else {
        ChainRuleScratch::default()
    };

    let inputs = StageInputs {
        stage_context: ctx,
        pool,
        stored_basis: basis.stored,
        stage_index: t,
        scenario_index,
        iteration,
        node_id: node_graph.node_ids[node],
    };
    let lazy = LazyInputs {
        state,
        cut_layout: resident,
        continue_carry: false,
    };
    let view = match (opening_solver, basis.apply, cut_set) {
        (StageOpeningSolver::Frozen, BasisApply::TerminalOneToOne, _) => {
            run_stage_solve_terminal_static(ws, &inputs)?
        }
        (_, _, CutSet::Active) => {
            opening_solver.solve_over(ws, &inputs, pool.active_cuts(), lazy)?
        }
        (_, _, CutSet::All) => {
            opening_solver.solve_over(ws, &inputs, pool.cuts_in(CutSet::All), lazy)?
        }
    };
    fill_unscaled(&mut unscaled_primal, view.primal, col_scale);
    if recording.is_some() {
        // On the lazy path `view.dual` is longer than the structural template (the
        // resident cut rows follow it) and the reader takes structural indices
        // only: never check `dual.len()` against the template's row count.
        fill_unscaled_dual(&mut unscaled_dual, view.dual, row_scale);
        fill_unscaled_reduced_cost(&mut unscaled_reduced_cost, view.reduced_costs, col_scale);
    }
    // The terminal boundary theta prices the post-horizon value-to-go and stays in
    // the cost; the interior form would drop it from the UB alone.
    let include_terminal_theta = is_terminal && pool.has_prefix_cuts();
    let view_objective = view.objective;
    let stage_cost = if include_terminal_theta {
        view_objective * ctx.cost_scale_factor
    } else {
        (view_objective - ctx.discount_factor(t) * unscaled_primal[state.theta])
            * ctx.cost_scale_factor
    };

    match (fused_out, fusion_cut_state) {
        (Some(out), Some(parent)) => {
            let template = ctx.template(t);
            out.subgradient.resize(parent.n_slots(), 0.0);
            // `resident` is the solved leaf's own projection and `parent` the extracted one;
            // swapping them compiles.
            out.objective = extract_opening_cut(
                &view,
                &DualExtractionSpec {
                    extracted: parent,
                    col_scale: &template.col_scale,
                    row_scale: &template.row_scale,
                    coupling: &ctx.inflow_coupling[t.0],
                    first_cut_row: template.num_rows,
                    cut_row_slots: &cut_row_slots,
                    read_cut_duals: resident.has_lag_slots(),
                },
                &ChainRuleStageInputs {
                    slots: &ChainRuleSlots::compose(training_ctx.state, resident, parent),
                    resident_pool: pool,
                    resident_lag_point: resident.lag_point(),
                    par: training_ctx.stochastic.par(),
                    stage: t.0,
                },
                &mut opening_duals,
                &mut chain_scratch,
                &mut out.subgradient,
            );
            out.captured = true;
            ws.backward_accum.chain_scratch = chain_scratch;
            ws.scratch.cut_slots_buf = cut_row_slots;
            ws.backward_accum.state_duals_buf = state_duals;
            ws.backward_accum.coupled_duals_buf = coupled_duals;
            ws.backward_accum.cut_dual_slots = cut_dual_slots;
        }
        (Some(out), None) => out.captured = false,
        (None, _) => {}
    }

    ws.scratch.unscaled_primal = unscaled_primal;
    ws.scratch.unscaled_dual = unscaled_dual;
    ws.scratch.unscaled_reduced_cost = unscaled_reduced_cost;
    advance_worker_state(
        ws,
        state,
        ctx.state_box(t),
        ctx.stage_lag(t),
        training_ctx.study_dims.downstream_par_order,
    );

    if let Some(recording) = recording {
        record_stage(
            ws,
            &policy,
            ctx,
            training_ctx,
            t,
            recording,
            stage_cost,
            view_objective,
            include_terminal_theta,
        );
    }

    Ok(stage_cost)
}

fn record_stage<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    policy: &StagePolicy<'_>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    t: StageIdx,
    recording: StageRecording<'_>,
    stage_cost: f64,
    view_objective: f64,
    include_terminal_theta: bool,
) {
    let StageRecording {
        extraction,
        lookups,
        ids,
        out,
    } = recording;
    // Read before the extraction borrows the scratch: the cut rows' duals sit past
    // the structural rows the extraction reads.
    let mut cut_row_duals = std::mem::take(&mut ws.scratch.cut_row_duals);
    cut_row_duals.clear();
    if extraction.duals_export.exports(DualFamily::CutWeights) {
        let first_cut_row = ctx.template(t).num_rows;
        policy
            .opening_solver
            .fill_cut_row_duals(ws, first_cut_row, &mut cut_row_duals);
        for (slot, _) in &mut cut_row_duals {
            *slot = policy.pool.policy_slot(*slot);
        }
    }
    ws.scratch.cut_row_duals = cut_row_duals;
    let (extraction_cost, result) = extract_sim_stage_result(
        &mut ws.scratch,
        view_objective,
        include_terminal_theta,
        ctx,
        extraction,
        training_ctx,
        ids,
        ctx.study_stage_id(t),
        training_ctx.stochastic.n_stochastic_ncs(),
        lookups,
    );
    debug_assert_eq!(
        stage_cost.to_bits(),
        extraction_cost.to_bits(),
        "the kernel and the extraction price the stage differently: the template's theta \
         objective must equal the stage's discount factor"
    );
    *out = Some(result);
}

fn prepare_stage_solve<S: SolverInterface>(
    ws: &mut SolverWorkspace<S>,
    ctx: &StageContext<'_>,
    training_ctx: &TrainingContext<'_>,
    solve: &StageNodeSolve<'_>,
    resident: &CutStateProjection,
) -> Result<(), SddpError> {
    let StageNodeSolve {
        t,
        scenario_index,
        raw_noise,
        model,
        policy:
            StagePolicy {
                pool,
                cut_set,
                iteration,
                opening_solver,
                terminal_theta,
            },
        ..
    } = *solve;
    // The lazy loop appends the cuts itself: loading the frozen template there
    // would double-append the embedded cut rows.
    ws.solver.load_model(match opening_solver {
        StageOpeningSolver::Frozen => model.frozen,
        StageOpeningSolver::Lazy(_) => ctx.template(t),
    });
    debug_assert_live_weight_is_replayed(&ws.scratch, resident.lag_point(), t);
    let params = SingleSolvePrepParams {
        state_source: StateSource::live(&ws.current_state),
        raw_noise,
        pool,
        projection: resident,
        opening_solver,
    };
    match cut_set {
        CutSet::Active => StageSolvePrep::prepare_single(
            &mut ws.solver,
            &mut ws.patch_buf,
            &mut ws.scratch,
            ctx,
            training_ctx,
            t,
            &params,
            pool.active_cuts().map(|(slot, _, _)| slot),
        ),
        CutSet::All => StageSolvePrep::prepare_single(
            &mut ws.solver,
            &mut ws.patch_buf,
            &mut ws.scratch,
            ctx,
            training_ctx,
            t,
            &params,
            pool.cuts_in(CutSet::All).map(|(slot, _, _)| slot),
        ),
    }
    .map_err(|fault| fault.at_solve(t.0, iteration.unwrap_or(0), scenario_index))?;
    // Zero theta at the terminal stage (no successor to penalise), but NOT when
    // boundary cuts are loaded: those constrain theta from below and must stay
    // visible in the objective.
    let pins_theta = match terminal_theta {
        TerminalTheta::PinnedUnlessBoundary => {
            training_ctx.horizon.is_terminal(t.next().0) && !pool.has_prefix_cuts()
        }
        TerminalTheta::Free => false,
    };
    if pins_theta {
        ws.solver
            .set_col_bounds(&[training_ctx.state.theta], &[0.0], &[0.0]);
    }
    if !opening_solver.captures_basis() {
        assert_eq!(
            pool.count_in(cut_set),
            pool.active_count(),
            "the lazy solve reads the active cuts, so the chosen set must equal them; \
             check_full_fcf_load refuses every load kind, and reconcile_boundary_policy \
             refuses policy.boundary, where it does not"
        );
    }
    opening_solver.seed_resident_set(ws, pool, iteration.unwrap_or(0));
    Ok(())
}
