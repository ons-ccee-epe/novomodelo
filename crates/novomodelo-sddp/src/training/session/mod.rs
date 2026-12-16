//! Training session state container and iteration loop.
//!
//! [`TrainingSession`] owns all scratch buffers for a single [`crate::training::train`] call.
//! No hot-path allocations; forward and backward passes encapsulated in their own state structs.

use novomodelo_comm::CommError::CollectiveFailed;
use novomodelo_io::StageStatesReadResult;
use novomodelo_io::config::InflowResidualDistribution;
use novomodelo_solver::SolverError;
use novomodelo_solver::freeze_rows_into_template;

use crate::cut_selection::CutSelectionStrategy::Dynamic;
use crate::cut_selection::CutSelectionStrategy::Level1;

use std::ops::RangeInclusive;
pub(crate) mod iteration_scratch;
pub(crate) mod rank_distribution;
pub(crate) mod results;
pub(crate) mod runtime;
use self::iteration_scratch::IterationScratch;
use self::rank_distribution::RankDistribution;
use self::results::TrainingResults;
use self::runtime::RuntimeHandles;

use std::sync::mpsc::{Sender, SyncSender};
use std::time::Instant;

use novomodelo_comm::{Communicator, ReduceOp, per_rank_counts};
use novomodelo_core::{PoolRowCounts, TrainingEvent};
use novomodelo_solver::SolverInterface;

#[cfg(any(test, feature = "test-support"))]
use crate::forward::ForwardRecorder;
use crate::{
    CutPool, SddpError, SolverProfiles, TrainingConfig,
    backward::BackwardResult,
    backward_pass_state::{BackwardPassInputs, BackwardPassState},
    context::{StageContext, TrainingContext},
    convergence::convergence::ConvergenceMonitor,
    cut::fcf::FutureCostFunction,
    cut::row::build_cut_row_batch_into,
    cut_selection::CutActivityUpdates,
    cut_sync::CutSyncBuffers,
    forward::{
        ForwardBound, ForwardPassRecord, ForwardRecording, ForwardResult, SyncResult, sync_forward,
    },
    forward_pass_state::{ForwardPassInputs, ForwardPassState},
    lower_bound::{LbEvalScratchBundle, evaluate_lower_bound, lb_root_pool},
    policy::orchestration::CheckpointState,
    rank_reconcile::{StopInputs, agree_stop_inputs, reconcile_error_flag, reconcile_result},
    risk_measure::{RiskMeasure, uniform_effective_measure},
    setup::node_graph::{NodePos, StageIdx, Traversal, enumerated_requires_state_exchange},
    setup::{ForwardCapture, NodeGraph},
    simulation::extraction::{StudyExtractionInputs, TransitSeedInputs},
    solver_stats::{
        SOLVER_STATS_DELTA_SCALAR_FIELDS, SolverStatsDelta, SolverStatsLogEntry,
        aggregate_solver_statistics, pack_delta_scalars, unpack_delta_scalars,
    },
    state_exchange::ExchangeBuffers,
    training::forward_export::{
        ExportProgress, ForwardPassExport, commit_iteration, export_writer_count,
        prepare_export_tree,
    },
    training::storage_grid::GridTrials,
    training::training::{CheckpointBasisStore, LoadedPolicy, gather_basis_store, global_scenario},
    training::{TrainingOutcome, TrainingResult, broadcast_basis_cache},
    workspace::{BasisStore, NoisePreallocation, WorkspacePool, WorkspaceSizing},
};

// ---------------------------------------------------------------------------
// emit helper (mirrors training.rs emit)
// ---------------------------------------------------------------------------

#[inline]
fn emit(sender: Option<&Sender<TrainingEvent>>, event: TrainingEvent) {
    if let Some(s) = sender {
        let _ = s.send(event);
    }
}

/// A rank's cumulative lazy-solve counters, or the delta between two snapshots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct LazySolveTotals {
    rows_in_lp_sum: u64,
    rows_in_lp_count: u64,
    round_cap_hits: u64,
}

/// Sums the delta from `before` to `after` over ranks in one `Sum` reduction
/// that every rank enters.
///
/// # Errors
///
/// [`SddpError::Communication`] when the reduction fails.
fn reduce_lazy_totals_delta<C: Communicator>(
    before: LazySolveTotals,
    after: LazySolveTotals,
    comm: &C,
) -> Result<LazySolveTotals, SddpError> {
    #[allow(clippy::cast_precision_loss)]
    let local = [
        (after.rows_in_lp_sum - before.rows_in_lp_sum) as f64,
        (after.rows_in_lp_count - before.rows_in_lp_count) as f64,
        (after.round_cap_hits - before.round_cap_hits) as f64,
    ];
    let mut global = [0.0_f64; 3];
    comm.allreduce(&local, &mut global, ReduceOp::Sum)
        .map_err(SddpError::Communication)?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Ok(LazySolveTotals {
        rows_in_lp_sum: global[0].round() as u64,
        rows_in_lp_count: global[1].round() as u64,
        round_cap_hits: global[2].round() as u64,
    })
}

// ---------------------------------------------------------------------------
// IterationOutcome
// ---------------------------------------------------------------------------

/// Result of a single training iteration.
///
/// Returned by [`TrainingSession::run_iteration`] to let the outer orchestrator
/// in [`crate::training::train`] decide whether to continue, stop, or handle
/// an error.
#[derive(Debug)]
pub(crate) enum IterationOutcome {
    /// The iteration completed normally; the loop should continue.
    Continue,
    /// A configured stop was met or the iteration budget ran out; the loop
    /// should break.
    Converged,
    /// A shutdown request ended training with neither; the loop should break.
    Shutdown,
}

/// What the forward upper-bound estimator was handed, as `sync_forward` read it; a vector is empty
/// when the estimator in use takes no such input.
#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, Default)]
pub struct ForwardObservation {
    /// This rank's per-pass trajectory costs.
    pub scenario_costs: Vec<f64>,
    /// The path weights of an enumerated traversal under the risk-neutral bound.
    pub path_weights: Vec<f64>,
    /// The per-path per-stage costs of the nested-risk bound, path-major.
    pub stage_costs: Vec<f64>,
}

// ---------------------------------------------------------------------------
// TrainingSession
// ---------------------------------------------------------------------------

/// Owns all per-training-run scratch state for one call to `train`, borrowing
/// `solver`, `fcf`, `stage_ctx`, `training_ctx`, and `comm` for the lifetime
/// `'a` of the run.
pub(crate) struct TrainingSession<'a, S: SolverInterface + Send, C: Communicator> {
    // ── Borrowed inputs (live for 'a) ─────────────────────────────────────
    solver: &'a mut S,
    fcf: &'a mut FutureCostFunction,
    stage_ctx: &'a StageContext<'a>,
    training_ctx: &'a TrainingContext<'a>,
    comm: &'a C,

    // ── Training configuration for this run ───────────────────────────────
    config: TrainingConfig,

    // ── Runtime handles (per-invocation hooks; set once in new) ───────────
    runtime: RuntimeHandles,
    recording_inputs: Option<(StudyExtractionInputs<'a>, TransitSeedInputs<'a>)>,
    forward_capture: Option<ForwardCapture>,
    export_progress: ExportProgress,

    // ── Rank math (constant for the run) ──────────────────────────────────
    ranks: RankDistribution,

    // ── Per-run scratch buffers (owned; reused across iterations) ─────────
    fwd_pool: WorkspacePool<S>,
    sizing: WorkspaceSizing,
    basis_store: BasisStore,
    exchange_bufs: ExchangeBuffers,
    cut_sync_bufs: CutSyncBuffers,
    /// Interior cut-generating nodes (canonical order), the loop-invariant filter
    /// cut management sweeps each cycle; the graph topology is fixed for the run,
    /// so it is resolved once here rather than re-derived per cut-selection cycle.
    interior_cut_nodes: Vec<NodePos>,
    scratch: IterationScratch,
    convergence_monitor: ConvergenceMonitor,

    // ── Forward-pass owned scratch ────────────────────────────────────────
    fwd_state: ForwardPassState,

    // ── Backward-pass owned scratch ───────────────────────────────────────
    bwd_state: BackwardPassState,

    // ── Result accumulators (updated each iteration; finalized in finalize()) ─
    results: TrainingResults,
}

impl<'a, S, C: Communicator> TrainingSession<'a, S, C>
where
    S: SolverInterface<Profile = novomodelo_solver::ActiveProfile> + Send,
{
    /// Allocate all per-training-run scratch and emit the `TrainingStarted` event.
    ///
    /// # Errors
    ///
    /// Returns `SddpError::Solver(e)` if the workspace pool cannot be constructed.
    // Rationale: allocates and wires every per-run scratch buffer in one place;
    // splitting it would thread each field through a helper for no clarity gain.
    #[allow(clippy::too_many_lines)]
    fn new(
        solver: &'a mut S,
        mut config: TrainingConfig,
        fcf: &'a mut FutureCostFunction,
        stage_ctx: &'a StageContext<'a>,
        training_ctx: &'a TrainingContext<'a>,
        comm: &'a C,
        solver_factory: impl Fn() -> Result<S, SolverError>,
        loaded_trial_states: Vec<StageStatesReadResult>,
        solver_profiles: SolverProfiles,
    ) -> Result<Self, SddpError> {
        let horizon = training_ctx.horizon;
        let state = training_ctx.state;
        let num_stages = horizon.num_stages();
        let total_forward_passes = config.loop_config.forward_passes as usize;
        let ranks = RankDistribution::new(comm, total_forward_passes);

        // Iteration 1 maps to slot `slot_base`, resumed run included: the loop's
        // cuts continue at the slots the uninterrupted run gives them.
        fcf.set_iteration_base(1);

        // Per-slot backward buffers (`slot_increments`, `metadata_sync_contribution`,
        // the recon lookup) are indexed by cut-pool slot, so they must cover the
        // LARGEST pool a worker's sweep may touch — sizing from `pools[0]` alone
        // truncates a pool whose heterogeneous visit bound exceeds pool 0's. On a
        // chain every pool has identical capacity, so this equals `pools[0]`.
        let max_pool_capacity = fcf.pools.iter().map(|p| p.capacity).max().unwrap_or(0);

        let n_threads = config.loop_config.n_fwd_threads.max(1);
        // The wrong-but-compiling alternative is the per-stage term alone: on a
        // declared multi-successor node (a fan-out), `n_openings` is the
        // FLATTENED successor-outcome count (`assemble_outcome_weights`), which
        // can exceed every stage's own opening-tree size and overflow
        // `StageWorkerStatsBuffer`; the per-node term below covers it. On a chain
        // a node's successor IS the next stage, so it is already covered here.
        let max_openings = (0..num_stages)
            .map(|t| training_ctx.stochastic.opening_tree().n_openings(t))
            .max()
            .unwrap_or(0)
            .max(training_ctx.node_graph.max_successor_outcome_count());
        let sizing = WorkspaceSizing {
            max_openings,
            initial_pool_capacity: max_pool_capacity,
            max_local_fwd: ranks.max_local_fwd,
            noise: NoisePreallocation::StochasticDim,
        };
        let mut fwd_pool = WorkspacePool::try_new(
            ranks.fwd_rank,
            n_threads,
            training_ctx,
            stage_ctx,
            sizing,
            solver_factory,
        )
        .map_err(SddpError::Solver)?;
        // Pre-size scratch_basis to the largest template: `reconstruct_basis`
        // runs on every stored-basis apply, so this keeps the hot path
        // allocation-free.
        let max_cols = stage_ctx
            .templates
            .iter()
            .map(|t| t.num_cols)
            .max()
            .unwrap_or(0);
        let max_rows = stage_ctx
            .templates
            .iter()
            .map(|t| t.num_rows)
            .max()
            .unwrap_or(0);
        fwd_pool.resize_scratch_bases(max_cols, max_rows);

        fwd_pool.reserve_backward_scratch(
            training_ctx,
            sizing,
            &solver_profiles.backward_scheduler,
        );

        // Sized for max local forward passes so scenario indices stay stable
        // across iterations, which leaves spare rows on a rank holding fewer:
        // the passes split only `my_actual_fwd` of them (`split_workers_into`).
        // The second axis is the node count (== num_stages on the chain) so the
        // backward warm-start keys by successor node position.
        let basis_store = BasisStore::new(ranks.max_local_fwd, training_ctx.node_graph.nodes.len());

        let actual_per_rank = per_rank_counts(total_forward_passes, ranks.num_ranks);
        let exchange_bufs = ExchangeBuffers::with_actual_counts(
            state,
            ranks.max_local_fwd,
            ranks.num_ranks,
            &actual_per_rank,
        );
        let cut_sync_bufs = CutSyncBuffers::with_distribution(
            state.n_state,
            ranks.max_local_fwd,
            ranks.num_ranks,
            total_forward_passes,
        );

        let interior_cut_nodes = interior_cut_nodes(training_ctx.node_graph);
        let export_states = config.events.export_states;
        let strategy = config.cut_management.cut_selection.as_ref();
        for &node_pos in &interior_cut_nodes {
            let pool = &mut fcf.pools[training_ctx.node_graph.nodes[node_pos].pool_id];
            match strategy {
                Some(Level1 {
                    check_frequency,
                    lookback_iterations: Some(lookback),
                    ..
                }) => pool.enable_trial_states_within(*lookback, *check_frequency),
                Some(Level1 { .. }) => pool.enable_trial_states(),
                Some(Dynamic { .. }) | None => {
                    if export_states {
                        pool.enable_trial_states();
                    }
                }
            }
        }
        if export_states && let Some(root) = root_cut_node(training_ctx.node_graph) {
            fcf.pools[training_ctx.node_graph.nodes[root].pool_id].enable_trial_states();
        }
        store_loaded_trial_states(fcf, loaded_trial_states);

        // `.take()` the non-Copy handles so `config` stays valid and can be
        // stored by value.
        let event_sender = config.events.event_sender.take();
        let shutdown_flag = config.events.shutdown_flag.take();
        let periodic_checkpoint = config.events.periodic_checkpoint.take();

        let mut convergence_monitor = ConvergenceMonitor::with_iteration_budget(
            config.loop_config.stopping_rules.clone(),
            config.loop_config.max_iterations,
        );
        convergence_monitor.resume_at(
            config.loop_config.start_iteration,
            &config.loop_config.resume_lower_bound_history,
        );

        // Emit before the locals move into RuntimeHandles, while `event_sender`
        // is still bound here.
        #[allow(clippy::cast_possible_truncation)]
        emit(
            event_sender.as_ref(),
            TrainingEvent::TrainingStarted {
                stages: num_stages as u32,
                hydros: state.hydro_count as u32,
                thermals: 0,
                ranks: ranks.num_ranks as u32,
                threads_per_rank: n_threads as u32,
            },
        );

        let runtime = RuntimeHandles::new(event_sender, shutdown_flag, periodic_checkpoint);

        let mut results = TrainingResults::new(config.loop_config.start_iteration);

        let mut scratch = IterationScratch::new(
            ranks.max_local_fwd,
            &training_ctx.node_graph.pool_stage,
            fcf.pools[lb_root_pool(training_ctx.node_graph)?].capacity,
            stage_ctx.template(StageIdx(0)).num_rows,
            training_ctx,
            stage_ctx,
        );

        let n_workers_local = fwd_pool.workspaces.len();
        let mut fwd_state = ForwardPassState::new(n_workers_local, num_stages, ranks.max_local_fwd);
        fwd_state.set_profile(solver_profiles.forward);
        // Resolved once here, at training start — the study's node graph has
        // existed since `StudySetup` construction, and `resolve_enumerated_training_count`
        // already ran the enumerated admissibility guards there (a `StudySetup`
        // that failed them never reaches a `TrainingSession::new` call), so this
        // resolution is representational, not a second admissibility check.
        fwd_state.set_traversal(Traversal::resolve(
            training_ctx.node_graph,
            config.loop_config.training_enumerated,
            config.loop_config.forward_passes,
        ));

        // Enumerated forward leaves a node's persisted outgoing state
        // zero-filled on any rank whose assigned paths never visit it
        // (`EnumeratedForwardScratch::ensure_sized`), while the replicated
        // backward (`run_backward_node_replicated`) partitions every non-leaf
        // node's openings across ALL ranks regardless — sound only absent
        // interior branching. Hard-reject before any solve rather than let a
        // world >= 2 interior-branching run cut against a zeroed state.
        if comm.size() > 1
            && matches!(fwd_state.traversal(), Traversal::Enumerated(_))
            && let Some(node_id) = enumerated_requires_state_exchange(training_ctx.node_graph)
        {
            return Err(SddpError::Validation(format!(
                "enumerated training at world >= 2 requires a graph with no interior \
                 branching (a deterministic trunk + terminal fan): node {node_id} is a \
                 non-leaf node not shared by every root→leaf path — the enumerated \
                 forward's per-rank state exchange is elided for it, so the replicated \
                 backward would cut against a zeroed incoming state on any rank that never \
                 visits it, pending the interior-node state-exchange fix"
            )));
        }

        let mut bwd_state = BackwardPassState::new(
            n_workers_local,
            ranks.num_ranks,
            max_openings,
            ranks.max_local_fwd,
            state,
            horizon,
        );
        bwd_state.reserve_statistics_histograms(
            fwd_pool
                .workspaces
                .first()
                .map_or(0, |ws| ws.backward_accum.retry_histogram_len),
        );
        bwd_state.set_profile(solver_profiles.backward);
        bwd_state.set_scheduler(solver_profiles.backward_scheduler);
        bwd_state.set_hardest_first_claim_order(solver_profiles.hardest_first_claim_order);
        bwd_state.set_binding_tracking(config.cut_management.tracks_binding_activity());
        #[cfg(any(test, feature = "test-support"))]
        bwd_state.set_solve_cache_bypass(solver_profiles.bypass_solve_caches);
        reserve_for_pool_capacity(
            &mut fwd_pool,
            &mut bwd_state,
            &mut scratch,
            training_ctx,
            sizing,
            fcf,
        )?;
        bwd_state.reserve_stage_stats(training_ctx.node_graph);
        results
            .solver_stats_log
            .reserve(iteration_stats_entries(num_stages, &bwd_state));

        Ok(Self {
            solver,
            fcf,
            stage_ctx,
            training_ctx,
            comm,
            config,
            runtime,
            recording_inputs: None,
            forward_capture: None,
            export_progress: ExportProgress::default(),
            ranks,
            fwd_pool,
            sizing,
            basis_store,
            exchange_bufs,
            cut_sync_bufs,
            interior_cut_nodes,
            scratch,
            convergence_monitor,
            fwd_state,
            bwd_state,
            results,
        })
    }

    /// Builds the session, seeds its basis store from `loaded`, and freezes the loaded cuts into
    /// the stage templates.
    ///
    /// # Errors
    ///
    /// Returns what [`Self::new`] returns.
    pub(crate) fn start(
        solver: &'a mut S,
        config: TrainingConfig,
        fcf: &'a mut FutureCostFunction,
        stage_ctx: &'a StageContext<'a>,
        training_ctx: &'a TrainingContext<'a>,
        comm: &'a C,
        solver_factory: impl Fn() -> Result<S, SolverError>,
        mut loaded: LoadedPolicy,
        solver_profiles: SolverProfiles,
    ) -> Result<Self, SddpError> {
        let mut session = Self::new(
            solver,
            config,
            fcf,
            stage_ctx,
            training_ctx,
            comm,
            solver_factory,
            std::mem::take(&mut loaded.trial_states),
            solver_profiles,
        )?;
        // Must seed the basis store before `prime_frozen_templates` freezes the loaded
        // cuts into the templates.
        session.seed_basis_store(&loaded);
        session.prime_frozen_templates();
        Ok(session)
    }

    /// Records the sampled forward passes of the iterations `recorder` lists.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn attach_forward_recorder(
        &mut self,
        recorder: ForwardRecorder,
        extraction: StudyExtractionInputs<'a>,
        transit_seed: TransitSeedInputs<'a>,
    ) {
        self.recording_inputs = Some((extraction, transit_seed));
        self.forward_capture = Some(ForwardCapture::Recorder(recorder));
    }

    /// Writes the forward passes of the iterations `export` lists.
    pub(crate) fn attach_forward_export(
        &mut self,
        export: ForwardPassExport,
        extraction: StudyExtractionInputs<'a>,
        transit_seed: TransitSeedInputs<'a>,
    ) {
        self.recording_inputs = Some((extraction, transit_seed));
        self.forward_capture = Some(ForwardCapture::Export(export));
    }

    /// Runs every iteration of the range and finalizes the session.
    ///
    /// # Errors
    ///
    /// Returns what [`Self::finalize`] returns. An iteration error is carried in the returned
    /// outcome by [`Self::finalize_with_error`].
    pub(crate) fn run_to_completion(mut self) -> Result<TrainingOutcome, SddpError> {
        if let Some(ForwardCapture::Export(export)) = &self.forward_capture
            && let Err(e) = prepare_export_tree(
                export,
                &mut self.export_progress,
                self.config.loop_config.start_iteration,
                self.comm,
                &mut self.fwd_state.reconcile_scratch,
            )
        {
            return Ok(self.finalize_with_error(e));
        }
        for iteration in self.iteration_range() {
            match self.run_iteration(iteration) {
                Ok(IterationOutcome::Continue) => {}
                Ok(IterationOutcome::Converged | IterationOutcome::Shutdown) => break,
                Err(e) => return Ok(self.finalize_with_error(e)),
            }
        }
        self.finalize()
    }

    /// Returns the range of iteration indices this session should run.
    pub(crate) fn iteration_range(&self) -> RangeInclusive<u64> {
        (self.config.loop_config.start_iteration + 1)..=self.config.loop_config.max_iterations
    }

    /// Sum the cumulative lazy-solve accumulators across this rank's
    /// forward-pass workspaces. Zero for non-lazy methods — only the lazy solve
    /// path touches these accumulators.
    fn lazy_solve_local_totals(&self) -> LazySolveTotals {
        self.fwd_pool
            .workspaces
            .iter()
            .fold(LazySolveTotals::default(), |t, w| {
                let d = &w.backward_accum.dcs_solve;
                LazySolveTotals {
                    rows_in_lp_sum: t.rows_in_lp_sum + d.rows_in_lp_sum,
                    rows_in_lp_count: t.rows_in_lp_count + d.rows_in_lp_count,
                    round_cap_hits: t.round_cap_hits + d.round_cap_hits,
                }
            })
    }

    /// Frozen pins that recomputed B across this rank's workspaces.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn slab_miss_local_total(&self) -> u64 {
        self.fwd_pool
            .workspaces
            .iter()
            .map(|w| w.scratch.slab_misses)
            .sum()
    }

    /// Cut rows last frozen into the templates of the pools past stage 0, the rows a backward pin reads from the slab.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn frozen_rows_past_root(&self) -> usize {
        let node_graph = self.training_ctx.node_graph;
        (0..node_graph.n_pools)
            .filter(|&p| node_graph.pool_stage[p] >= StageIdx(1))
            .map(|p| self.scratch.freeze_row_batches[p].num_rows)
            .sum()
    }

    /// Largest resident-set size observed across this rank's forward-pass
    /// workspaces (zero when the lazy path never ran).
    fn rows_in_lp_local_max(&self) -> u64 {
        self.fwd_pool
            .workspaces
            .iter()
            .map(|w| w.backward_accum.dcs_solve.rows_in_lp_max)
            .max()
            .unwrap_or(0)
    }

    /// Execute one training iteration.
    ///
    /// On `Err(e)` the caller must call `finalize_with_error(e)`.
    ///
    /// # Errors
    ///
    /// Propagates `SddpError` from forward pass, sync, backward pass, or lower
    /// bound evaluation failures.
    pub(crate) fn run_iteration(&mut self, iteration: u64) -> Result<IterationOutcome, SddpError> {
        let iter_start = Instant::now();

        // Snapshot before this iteration's solves so the post-backward delta
        // isolates this iteration's contribution.
        let lazy_totals_before = self.lazy_solve_local_totals();

        let (forward_result, sync_result, fwd_solve_time_ms) = self.run_forward_phase(iteration)?;
        self.place_first_iteration_on_storage_grid(iteration);
        let (backward_result, bwd_solve_time_ms) = self.run_backward_phase(iteration)?;

        // Reduced across ranks so the reported figures are work-distribution
        // invariant (Sum for the per-iteration delta, Max for the running peak).
        // Forward + backward are the only lazy solves; LB is all-cuts.
        let lazy_totals = reduce_lazy_totals_delta(
            lazy_totals_before,
            self.lazy_solve_local_totals(),
            self.comm,
        )?;
        let rows_in_lp_max = {
            #[allow(clippy::cast_precision_loss)]
            let local_max = [self.rows_in_lp_local_max() as f64];
            let mut global_max = [0.0_f64; 1];
            self.comm
                .allreduce(&local_max, &mut global_max, ReduceOp::Max)
                .map_err(SddpError::Communication)?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                global_max[0].round() as u64
            }
        };

        self.run_cut_management(iteration);

        self.prepare_next_iteration()?;

        let (lb, lb_lp_solves, lb_wall_ms, lb_solve_time_ms) = self.run_lower_bound(iteration)?;

        let local = StopInputs {
            shutdown: self.runtime.shutdown_requested(),
            wall_time_seconds: self.results.start_time.elapsed().as_secs_f64(),
        };
        let agreed = agree_stop_inputs(local, self.comm).map_err(SddpError::Communication)?;
        if let Some(source) = agreed.shutdown {
            self.convergence_monitor.set_shutdown(source);
        }
        let decision = self
            .convergence_monitor
            .update(lb, &sync_result, agreed.wall_time_seconds);

        self.results.final_lb = self.convergence_monitor.lower_bound();
        self.results.final_ub = self.convergence_monitor.upper_bound();
        self.results.final_ub_std = self.convergence_monitor.upper_bound_std();
        self.results.final_gap = self.convergence_monitor.gap();

        emit(
            self.runtime.event_sender(),
            TrainingEvent::ConvergenceUpdate {
                iteration,
                lower_bound: self.results.final_lb,
                upper_bound: self.results.final_ub,
                upper_bound_std: self.results.final_ub_std,
                gap: self.results.final_gap,
            },
        );

        #[allow(clippy::cast_possible_truncation)]
        let wall_time_ms = self.results.start_time.elapsed().as_millis() as u64;
        #[allow(clippy::cast_possible_truncation)]
        let iteration_time_ms = iter_start.elapsed().as_millis() as u64;

        // Sum across ranks: forward/backward solves partition across ranks and the
        // lower bound runs only on rank 0, so the per-rank sum scales with rank
        // count while the global total is rank-count invariant.
        let lp_solves = {
            #[allow(clippy::cast_precision_loss)]
            let local =
                [(forward_result.lp_solves + backward_result.lp_solves + lb_lp_solves) as f64];
            let mut global = [0.0_f64; 1];
            self.comm
                .allreduce(&local, &mut global, ReduceOp::Sum)
                .map_err(SddpError::Communication)?;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                global[0].round() as u64
            }
        };

        emit(
            self.runtime.event_sender(),
            TrainingEvent::IterationSummary {
                iteration,
                lower_bound: self.results.final_lb,
                upper_bound: self.results.final_ub,
                gap: self.results.final_gap,
                wall_time_ms,
                iteration_time_ms,
                forward_ms: forward_result.elapsed_ms,
                backward_ms: backward_result.elapsed_ms,
                lp_solves,
                solve_time_ms: fwd_solve_time_ms + bwd_solve_time_ms + lb_solve_time_ms,
                lower_bound_eval_ms: lb_wall_ms,
                fwd_setup_time_ms: forward_result.setup_time_ms,
                fwd_load_imbalance_ms: forward_result.load_imbalance_ms,
                fwd_scheduling_overhead_ms: forward_result.scheduling_overhead_ms,
                rows_in_lp_sum: lazy_totals.rows_in_lp_sum,
                rows_in_lp_count: lazy_totals.rows_in_lp_count,
                rows_in_lp_max,
                lazy_round_cap_hits: lazy_totals.round_cap_hits,
            },
        );

        self.results.completed_iterations = iteration;

        if let Some(reason) = decision.termination_reason() {
            self.results.stop_decision = decision;
            self.results.termination_reason = reason.to_string();

            if decision.ended_by_shutdown() {
                return Ok(IterationOutcome::Shutdown);
            }
            return Ok(IterationOutcome::Converged);
        }

        self.write_periodic_checkpoint(iteration)?;

        Ok(IterationOutcome::Continue)
    }

    /// Grows the pools and every buffer sized from them, and reserves the solver-statistics log
    /// for the rest of this iteration and one more, so the next sweeps never grow it.
    ///
    /// # Errors
    ///
    /// Propagates the [`lb_root_pool`] error.
    pub(crate) fn prepare_next_iteration(&mut self) -> Result<(), SddpError> {
        grow_pools_for_next_iteration(
            self.fcf,
            u64::from(self.config.loop_config.forward_passes),
            self.training_ctx.node_graph,
            self.training_ctx.horizon.num_stages(),
        );
        // Never inside the sweep itself: re-reserve before the next sweep touches it.
        reserve_for_pool_capacity(
            &mut self.fwd_pool,
            &mut self.bwd_state,
            &mut self.scratch,
            self.training_ctx,
            self.sizing,
            self.fcf,
        )?;
        let node_graph = self.training_ctx.node_graph;
        let (stage_ctx, pools) = (self.stage_ctx, &self.fcf.pools);
        let forward_passes = self.config.loop_config.forward_passes;
        let cut_bound = |pool_id: usize| next_iteration_cut_bound(&pools[pool_id], forward_passes);
        self.basis_store.reserve_cut_rows(|node| {
            let runtime = &node_graph.nodes[node];
            let cut_rows = cut_bound(runtime.pool_id);
            (
                stage_ctx.template(runtime.stage).num_rows + cut_rows,
                cut_rows,
            )
        });
        let successor_slots = node_graph
            .successors
            .iter()
            .map(|edges| {
                edges
                    .iter()
                    .map(|edge| cut_bound(node_graph.nodes[edge.child].pool_id))
                    .sum()
            })
            .max()
            .unwrap_or(0);
        self.bwd_state.reserve_successor_slots(successor_slots);
        // This iteration's lower-bound entry is still to come, then one full iteration.
        let next_iteration =
            iteration_stats_entries(self.training_ctx.horizon.num_stages(), &self.bwd_state);
        self.results.solver_stats_log.reserve(1 + next_iteration);
        Ok(())
    }

    /// When the schedule fires at `iteration`, every rank gathers the basis store
    /// and rank 0 writes the periodic checkpoint; every rank then agrees on the
    /// outcome, so a failed gather or write ends training on every rank at this
    /// iteration.
    ///
    /// # Errors
    ///
    /// [`SddpError::CheckpointWrite`] on rank 0 when the write fails, the
    /// [`gather_basis_store`] error on the rank that met it, and the peer failure
    /// from [`reconcile_error_flag`] on every other rank.
    fn write_periodic_checkpoint(&mut self, iteration: u64) -> Result<(), SddpError> {
        let Some(periodic) = self.runtime.periodic_checkpoint() else {
            return Ok(());
        };
        if !periodic.fires_at(iteration) {
            return Ok(());
        }

        let start = Instant::now();
        let local = match gather_basis_store(&self.basis_store, &self.ranks, self.comm) {
            Ok(Some(bases)) => periodic
                .write(
                    self.fcf,
                    self.training_ctx.node_graph,
                    CheckpointState {
                        iterations: iteration,
                        final_lb: self.results.final_lb,
                        final_ub: self.results.final_ub,
                        bases: &bases,
                        lower_bound_history: self.convergence_monitor.lower_bound_history(),
                    },
                )
                .map_err(|source| SddpError::CheckpointWrite { iteration, source }),
            Ok(None) => Ok(()),
            Err(e) => Err(e),
        };
        let elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        reconcile_error_flag(local, self.comm, &mut self.fwd_state.reconcile_scratch)?;

        if self.comm.rank() == 0 {
            emit(
                self.runtime.event_sender(),
                TrainingEvent::CheckpointComplete {
                    iteration,
                    checkpoint_path: periodic.policy_dir().display().to_string(),
                    elapsed_ms,
                },
            );
        }
        Ok(())
    }

    /// Assemble and return the successful `TrainingOutcome`.
    ///
    /// # Errors
    ///
    /// Returns what [`gather_basis_store`] or `broadcast_basis_cache` returns
    /// when either fails. A gather failure on one rank is agreed across ranks
    /// before the broadcast, so every rank returns and none blocks in it.
    pub(crate) fn finalize(mut self) -> Result<TrainingOutcome, SddpError> {
        // Reconcile finalize arrival before the basis-store gather and the
        // basis-cache broadcast so both are entered by all ranks or none: a peer
        // that failed makes this clean rank take the same no-collective exit in
        // lockstep, rather than block alone in a collective.
        if let Err(peer_err) =
            reconcile_error_flag(Ok(()), self.comm, &mut self.fwd_state.reconcile_scratch)
        {
            return Ok(self.finalize_without_broadcast(peer_err));
        }

        #[allow(clippy::cast_possible_truncation)]
        let total_time_ms = (self.results.start_time.elapsed().as_millis() as u64).max(1);

        #[cfg(any(test, feature = "test-support"))]
        let slab_misses = self.slab_miss_local_total();
        let frozen_templates = self.scratch.frozen_templates;
        let TrainingResults {
            final_lb,
            final_ub,
            final_ub_std,
            final_gap,
            completed_iterations,
            termination_reason,
            stop_decision,
            solver_stats_log,
            ..
        } = self.results;

        #[allow(clippy::cast_possible_truncation)]
        emit(
            self.runtime.event_sender(),
            TrainingEvent::TrainingFinished {
                reason: termination_reason.clone(),
                iterations: completed_iterations,
                final_lb,
                final_ub,
                total_time_ms,
                total_rows: self.fcf.total_active_cuts() as u64,
            },
        );

        let checkpoint_bases = reconcile_result(
            gather_basis_store(&self.basis_store, &self.ranks, self.comm),
            self.comm,
            &mut self.fwd_state.reconcile_scratch,
        )?
        .unwrap_or_default();
        let basis_cache = broadcast_basis_cache(&self.basis_store, self.comm)?;

        let mut result = TrainingResult::new(
            final_lb,
            final_ub,
            final_ub_std,
            final_gap,
            completed_iterations,
            termination_reason,
            total_time_ms,
            basis_cache,
            solver_stats_log,
            Some(frozen_templates),
            checkpoint_bases,
        );
        result.stop_decision = stop_decision;
        result.lower_bound_history =
            committed_lower_bound_history(&self.convergence_monitor, completed_iterations).to_vec();

        Ok(TrainingOutcome {
            result,
            error: None,
            #[cfg(any(test, feature = "test-support"))]
            slab_misses,
        })
    }

    /// Emit `TrainingFinished` with `reason = "error"` and return a partial
    /// `TrainingOutcome` carrying the original error, taking the coordinated
    /// no-collective exit so no rank blocks in the basis-store gather or
    /// `broadcast_basis_cache`.
    pub(crate) fn finalize_with_error(mut self, err: SddpError) -> TrainingOutcome {
        // Announce this rank's failure to peers still in the clean `finalize` so they
        // skip their basis-cache broadcast in lockstep; reconcile over a local Err
        // hands this rank's own error back (single-rank: the same error unchanged).
        let err = reconcile_error_flag(Err(err), self.comm, &mut self.fwd_state.reconcile_scratch)
            .err()
            .unwrap_or_else(|| {
                SddpError::Communication(CollectiveFailed {
                    operation: "reconcile_error_flag",
                    mpi_error_code: 0,
                    message: "reconcile over a local failure unexpectedly reported agreement"
                        .to_string(),
                })
            });
        self.finalize_without_broadcast(err)
    }

    /// Build the error-exit `TrainingOutcome` WITHOUT entering a collective. Used
    /// once the ranks did not all agree to broadcast (a rank-local or peer
    /// failure), so the basis cache is empty and the checkpoint bases are rank
    /// 0's own, marked incomplete — no collective is safe on this path. The
    /// caller must have already reconciled the failure across ranks so every
    /// rank takes this exit in lockstep.
    fn finalize_without_broadcast(self, err: SddpError) -> TrainingOutcome {
        let checkpoint_bases = if self.comm.rank() == 0 {
            CheckpointBasisStore::rank_local(&self.basis_store, &self.ranks)
        } else {
            CheckpointBasisStore::default()
        };
        #[cfg(any(test, feature = "test-support"))]
        let slab_misses = self.slab_miss_local_total();
        let frozen_templates = self.scratch.frozen_templates;
        let TrainingResults {
            final_lb,
            final_ub,
            final_ub_std,
            final_gap,
            completed_iterations,
            solver_stats_log,
            start_time,
            ..
        } = self.results;

        #[allow(clippy::cast_possible_truncation)]
        let total_time_ms = (start_time.elapsed().as_millis() as u64).max(1);

        #[allow(clippy::cast_possible_truncation)]
        emit(
            self.runtime.event_sender(),
            TrainingEvent::TrainingFinished {
                reason: "error".to_string(),
                iterations: completed_iterations,
                final_lb,
                final_ub,
                total_time_ms,
                total_rows: self.fcf.total_active_cuts() as u64,
            },
        );

        let mut result = TrainingResult::new(
            final_lb,
            final_ub,
            final_ub_std,
            final_gap,
            completed_iterations,
            "error".to_string(),
            total_time_ms,
            Vec::new(),
            solver_stats_log,
            Some(frozen_templates),
            checkpoint_bases,
        );
        result.lower_bound_history =
            committed_lower_bound_history(&self.convergence_monitor, completed_iterations).to_vec();

        TrainingOutcome {
            result,
            error: Some(err),
            #[cfg(any(test, feature = "test-support"))]
            slab_misses,
        }
    }

    // ── Private phase helpers ──────────────────────────────────────────────

    /// Moves the first iteration's trial points onto the configured storage grid.
    /// A resumed run never reaches iteration 1.
    fn place_first_iteration_on_storage_grid(&mut self, iteration: u64) {
        if iteration != 1 {
            return;
        }
        if let Some(grid) = &self.config.loop_config.storage_grid {
            grid.overwrite_storage(
                &mut self.scratch.records,
                self.stage_ctx.state_boxes,
                self.training_ctx.state.state_dim_storage_range(),
                self.training_ctx.horizon.num_stages(),
                GridTrials {
                    first: self.ranks.my_fwd_offset,
                    local: self.ranks.my_actual_fwd,
                    total: self.ranks.num_total_forward_passes,
                },
            );
        }
    }

    /// Runs this rank's forward pass, with no collective.
    ///
    /// # Errors
    ///
    /// Propagates the pass's [`SddpError`].
    pub(crate) fn run_forward_pass_local(
        &mut self,
        iteration: u64,
    ) -> Result<ForwardResult, SddpError> {
        self.run_forward_pass_sending(iteration, None)
    }

    /// Runs this rank's forward pass, sending its passes on `export_tx` or, with none, to the
    /// attached recorder.
    fn run_forward_pass_sending(
        &mut self,
        iteration: u64,
        export_tx: Option<&SyncSender<ForwardPassRecord>>,
    ) -> Result<ForwardResult, SddpError> {
        let recording = match (&self.recording_inputs, export_tx, &self.forward_capture) {
            (Some((extraction, transit_seed)), Some(tx), _) => Some(ForwardRecording {
                tx,
                extraction,
                transit_seed,
            }),
            #[cfg(any(test, feature = "test-support"))]
            (Some((extraction, transit_seed)), None, Some(ForwardCapture::Recorder(recorder))) => {
                recorder.recording(iteration, extraction, transit_seed)
            }
            _ => None,
        };
        let mut inputs = ForwardPassInputs::from_session_fields(
            &mut self.fwd_pool,
            &mut self.basis_store,
            self.stage_ctx,
            &mut self.scratch,
            self.fcf,
            self.training_ctx,
            &self.ranks,
            &self.runtime,
            iteration,
        );
        inputs.recording = recording;
        self.fwd_state.run(&mut inputs)
    }

    /// Runs the local forward pass, writing its passes through a pool of writer threads that is
    /// joined before it returns.
    fn run_forward_pass_exporting(&mut self, iteration: u64) -> Result<ForwardResult, SddpError> {
        let Some(ForwardCapture::Export(export)) = self.forward_capture.take_if(|capture| {
            matches!(
                capture,
                ForwardCapture::Export(export) if export.iterations().records(iteration)
            )
        }) else {
            return self.run_forward_pass_local(iteration);
        };
        let writers = export_writer_count(self.fwd_pool.workspaces.len());
        // Joined before the caller's reconcile, which agrees a writer failure across ranks.
        let written = export.write_passes(iteration, writers, |tx| {
            self.run_forward_pass_sending(iteration, Some(&tx))
        });
        self.forward_capture = Some(ForwardCapture::Export(export));
        let (pass, identity) = written?;
        self.export_progress.pending = Some(identity);
        pass
    }

    /// Run the forward pass and forward synchronisation for one iteration.
    pub(crate) fn run_forward_phase(
        &mut self,
        iteration: u64,
    ) -> Result<(ForwardResult, SyncResult, f64), SddpError> {
        self.run_forward_phase_observing(
            iteration,
            #[cfg(any(test, feature = "test-support"))]
            None,
        )
    }

    /// Runs [`Self::run_forward_phase`] and returns what its upper-bound estimator was handed.
    ///
    /// # Errors
    ///
    /// Propagates the phase's [`SddpError`].
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn run_forward_phase_observed(
        &mut self,
        iteration: u64,
    ) -> Result<ForwardObservation, SddpError> {
        let mut observation = ForwardObservation::default();
        self.run_forward_phase_observing(iteration, Some(&mut observation))
            .map(|_| observation)
    }

    fn run_forward_phase_observing(
        &mut self,
        iteration: u64,
        #[cfg(any(test, feature = "test-support"))] observation: Option<&mut ForwardObservation>,
    ) -> Result<(ForwardResult, SyncResult, f64), SddpError> {
        let fwd_stats_before = aggregate_solver_statistics(
            self.fwd_pool
                .workspaces
                .iter()
                .map(|w| w.solver.statistics()),
        );

        // Reconcile the rank-local forward result before the forward phase's first
        // collective (the stage-stats allreduce and sync_forward's allgatherv): a
        // solve failure on any rank makes every rank return Err here and break
        // toward a coordinated finalize, so no rank enters those collectives while a
        // peer has skipped them.
        let forward_local = self.run_forward_pass_exporting(iteration);
        let forward_result = reconcile_result(
            forward_local,
            self.comm,
            &mut self.fwd_state.reconcile_scratch,
        )?;

        let fwd_solve_time_ms = {
            let fwd_stats_after = aggregate_solver_statistics(
                self.fwd_pool
                    .workspaces
                    .iter()
                    .map(|w| w.solver.statistics()),
            );
            SolverStatsDelta::from_snapshots(&fwd_stats_before, &fwd_stats_after).solve_time_ms
        };

        // Aggregate per-stage forward stats across ranks: `write_training_outputs`
        // is rank-0-gated, so without this only rank 0's workers would reach
        // `iterations.parquet` and `lp_solves` would understate the global count.
        // `retry_level_histogram` is not packed here, so it is absent from the
        // aggregated forward rows (backward keeps it via per-worker rows).
        let num_stages = forward_result.stage_stats.len();
        self.scratch.fwd_stats_unpacked.clear();
        if num_stages != 0 {
            let n_packed = num_stages * SOLVER_STATS_DELTA_SCALAR_FIELDS;
            self.scratch.fwd_stats_pack_local.clear();
            self.scratch.fwd_stats_pack_local.resize(n_packed, 0.0);
            for (i, delta) in forward_result.stage_stats.iter().enumerate() {
                let packed = pack_delta_scalars(delta);
                self.scratch.fwd_stats_pack_local[i * SOLVER_STATS_DELTA_SCALAR_FIELDS..]
                    [..SOLVER_STATS_DELTA_SCALAR_FIELDS]
                    .copy_from_slice(&packed);
            }
            self.scratch.fwd_stats_pack_global.clear();
            self.scratch.fwd_stats_pack_global.resize(n_packed, 0.0);
            self.comm
                .allreduce(
                    &self.scratch.fwd_stats_pack_local,
                    &mut self.scratch.fwd_stats_pack_global,
                    ReduceOp::Sum,
                )
                .map_err(SddpError::Communication)?;
            let mut unpacked = std::mem::take(&mut self.scratch.fwd_stats_unpacked);
            for chunk in self
                .scratch
                .fwd_stats_pack_global
                .chunks_exact(SOLVER_STATS_DELTA_SCALAR_FIELDS)
            {
                #[allow(clippy::expect_used)]
                let arr: [f64; SOLVER_STATS_DELTA_SCALAR_FIELDS] = chunk.try_into().expect(
                    "chunks_exact yields slices of exactly SOLVER_STATS_DELTA_SCALAR_FIELDS",
                );
                unpacked.push(unpack_delta_scalars(&arr));
            }
            self.scratch.fwd_stats_unpacked = unpacked;
        }

        for (stage_idx, delta) in self.scratch.fwd_stats_unpacked.iter().enumerate() {
            let mut entry = SolverStatsDelta::default();
            delta.clone_into_reuse(&mut entry);
            self.results
                .solver_stats_log
                .push(SolverStatsLogEntry::from_raw(
                    iteration,
                    "forward",
                    Some(self.stage_ctx.study_stage_id(StageIdx(stage_idx))),
                    -1,
                    self.ranks.fwd_rank,
                    -1,
                    entry,
                ));
        }

        let local_n = forward_result.scenario_costs.len();
        let local_cost_sum: f64 = forward_result.scenario_costs.iter().sum();
        emit(
            self.runtime.event_sender(),
            TrainingEvent::ForwardPassComplete {
                iteration,
                scenarios: self.config.loop_config.forward_passes,
                #[allow(clippy::cast_precision_loss)]
                ub_mean: if local_n > 0 {
                    local_cost_sum / local_n as f64
                } else {
                    0.0
                },
                ub_std: 0.0,
                elapsed_ms: forward_result.elapsed_ms,
            },
        );

        let sync_result = self.sync_forward_bound(&forward_result)?;

        if let Some(ForwardCapture::Export(export)) = &self.forward_capture
            && export.iterations().records(iteration)
        {
            commit_iteration(
                export,
                &mut self.export_progress,
                iteration,
                self.training_ctx.horizon.num_stages(),
                self.ranks.num_total_forward_passes,
                self.comm,
                &mut self.fwd_state.reconcile_scratch,
            )?;
        }

        #[cfg(any(test, feature = "test-support"))]
        if let Some(observation) = observation {
            observation
                .scenario_costs
                .clone_from(&forward_result.scenario_costs);
            observation
                .path_weights
                .clone_from(&self.scratch.ub_path_weights);
            observation
                .stage_costs
                .clone_from(&self.scratch.ub_stage_costs);
        }

        emit(
            self.runtime.event_sender(),
            TrainingEvent::ForwardSyncComplete {
                iteration,
                global_ub_mean: sync_result.global_ub_mean,
                global_ub_std: sync_result.global_ub_std,
                sync_time_ms: sync_result.sync_time_ms,
            },
        );

        Ok((forward_result, sync_result, fwd_solve_time_ms))
    }

    /// Aggregate this rank's forward-pass upper bound across ranks, selecting the
    /// estimator from the traversal and effective risk measure: `Statistical` for
    /// a sampled forward, the risk-neutral `Exact` `Σ w·c` or the nested-risk
    /// recursion for an enumerated one. `sync_forward` owns all three estimators;
    /// weights/costs are read off the `Traversal` resolved once at training start.
    ///
    /// # Errors
    ///
    /// Propagates the `allgatherv` failure from [`sync_forward`].
    fn sync_forward_bound(
        &mut self,
        forward_result: &ForwardResult,
    ) -> Result<SyncResult, SddpError> {
        let global_n = self.ranks.num_total_forward_passes;
        if let Traversal::Enumerated(plan) = self.fwd_state.traversal() {
            debug_assert_eq!(
                plan.paths.weight.len(),
                global_n,
                "enumerated path count must equal the resolved forward-pass count"
            );
            let ub_measure = uniform_effective_measure(&self.config.cut_management.risk_measures)
                .unwrap_or(RiskMeasure::Expectation);
            if ub_measure == RiskMeasure::Expectation {
                self.scratch.ub_path_weights.clear();
                self.scratch
                    .ub_path_weights
                    .extend_from_slice(&plan.paths.weight);
                sync_forward(
                    forward_result,
                    self.comm,
                    global_n,
                    ForwardBound::Exact {
                        path_weights: &self.scratch.ub_path_weights,
                        scratch: &mut self.scratch.ub_gather,
                    },
                )
            } else {
                // Uniform effective CVaR: gather per-path per-stage costs and apply
                // the nested risk recursion (the end-of-horizon `Σ w·c` cannot
                // represent a nested measure — it can fall below the nested LB).
                let num_stages = self.training_ctx.horizon.num_stages();
                let local_n = forward_result.scenario_costs.len();
                self.scratch.ub_stage_costs.clear();
                self.scratch.ub_stage_costs.extend(
                    self.scratch.records[..local_n * num_stages]
                        .iter()
                        .map(|record| record.stage_cost),
                );
                sync_forward(
                    forward_result,
                    self.comm,
                    global_n,
                    ForwardBound::NestedRisk {
                        path_stage_costs: &self.scratch.ub_stage_costs,
                        topology: &plan.nested_ub_topology,
                        cumulative_discounts: self.stage_ctx.cumulative_discount_factors,
                        risk_measure: ub_measure,
                        num_stages,
                        scratch: &mut self.scratch.nested_ub,
                    },
                )
            }
        } else {
            sync_forward(
                forward_result,
                self.comm,
                global_n,
                ForwardBound::Statistical {
                    scratch: &mut self.scratch.ub_gather,
                },
            )
        }
    }

    /// Run the backward pass for one iteration.
    // Rationale: the `i32::try_from(*omega).expect(...)` cannot fire — opening
    // indices derive from `branching_factor: u16` and stay well below `i32::MAX`.
    #[allow(clippy::expect_used)]
    pub(crate) fn run_backward_phase(
        &mut self,
        iteration: u64,
    ) -> Result<(BackwardResult, f64), SddpError> {
        // Borrow bwd_state and each disjoint `self.scratch` sub-field separately
        // so they can be co-borrowed mutably without a whole-struct conflict.
        let bwd = &mut self.bwd_state;
        let mut inputs = BackwardPassInputs::from_session_fields(
            &mut self.fwd_pool,
            &mut self.basis_store,
            self.stage_ctx,
            &self.scratch.frozen_templates,
            &mut self.scratch.cut_batches,
            &self.scratch.records,
            self.fcf,
            &mut self.exchange_bufs,
            &mut self.cut_sync_bufs,
            self.training_ctx,
            self.comm,
            &self.config.cut_management,
            &self.ranks,
            &self.runtime,
            iteration,
            self.fwd_state.traversal(),
            self.fwd_state.enumerated_state(),
        );
        let backward_result = bwd.run(&mut inputs)?;

        let bwd_solve_time_ms = {
            let agg = SolverStatsDelta::aggregate(
                self.bwd_state
                    .stage_stats()
                    .flat_map(|(_, entries)| entries.iter().map(|(_, _, _, d)| d)),
            );
            for (stage_idx, entries) in self.bwd_state.stage_stats() {
                for (rank, worker_id, omega, delta) in entries {
                    let mut entry = SolverStatsDelta::default();
                    delta.clone_into_reuse(&mut entry);
                    self.results
                        .solver_stats_log
                        .push(SolverStatsLogEntry::from_raw(
                            iteration,
                            "backward",
                            Some(self.stage_ctx.study_stage_id(StageIdx(stage_idx))),
                            i32::try_from(*omega)
                                .expect("opening index is bounded well below i32::MAX"),
                            *rank,
                            *worker_id,
                            entry,
                        ));
                }
            }
            agg.solve_time_ms
        };

        #[allow(clippy::cast_possible_truncation)]
        emit(
            self.runtime.event_sender(),
            TrainingEvent::BackwardPassComplete {
                iteration,
                rows_generated: backward_result.cuts_generated as u32,
                stages_processed: self.training_ctx.horizon.num_stages().saturating_sub(1) as u32,
                elapsed_ms: backward_result.elapsed_ms,
                state_exchange_time_ms: backward_result.state_exchange_time_ms,
                row_batch_build_time_ms: backward_result.cut_batch_build_time_ms,
                setup_time_ms: backward_result.setup_time_ms,
                load_imbalance_ms: backward_result.load_imbalance_ms,
                scheduling_overhead_ms: backward_result.scheduling_overhead_ms,
            },
        );

        #[allow(clippy::cast_possible_truncation)]
        emit(
            self.runtime.event_sender(),
            TrainingEvent::PolicySyncComplete {
                iteration,
                rows_distributed: backward_result.cuts_generated as u32,
                rows_active: self.fcf.total_active_cuts() as u32,
                sync_time_ms: backward_result.cut_sync_time_ms,
            },
        );

        Ok((backward_result, bwd_solve_time_ms))
    }

    /// Run the periodic cut selection, the budget, and the template refreeze,
    /// then report every pool's row counts.
    pub(crate) fn run_cut_management(&mut self, iteration: u64) {
        let reports_pools = self.config.cut_management.cut_selection.is_some()
            || self.config.cut_management.budget.is_some();
        let mut pools = if reports_pools {
            self.pool_counts_before_row_management()
        } else {
            Vec::new()
        };
        let mut selection_complete = None;

        if let Some(strategy) = self.config.cut_management.cut_selection.as_ref()
            && strategy.should_run(iteration)
        {
            let sel_start = Instant::now();
            let node_graph = self.training_ctx.node_graph;

            // Sequential (not `into_par_iter`): the ownership scan already
            // saturates the cores via its inner parallelism.
            let mut deactivations: Vec<(usize, CutActivityUpdates, f64)> =
                Vec::with_capacity(self.interior_cut_nodes.len());
            for &node_pos in &self.interior_cut_nodes {
                let pool_id = node_graph.nodes[node_pos].pool_id;
                let (deact, elapsed_ms) = match strategy {
                    Level1 { .. } => {
                        let pool = &mut self.fcf.pools[pool_id];
                        let start = Instant::now();
                        pool.expire_trial_states(iteration);
                        pool.update_ownership();
                        let deact = pool.ownership_activity_updates();
                        (deact, start.elapsed().as_secs_f64() * 1000.0)
                    }
                    Dynamic { .. } => {
                        unreachable!(
                            "DCS never runs as a periodic pool pass; should_run is always false"
                        )
                    }
                };
                deactivations.push((pool_id, deact, elapsed_ms));
            }

            let mut rows_deactivated = 0u32;
            #[allow(clippy::cast_possible_truncation)]
            let stages_processed = deactivations.len() as u32;
            #[allow(clippy::cast_possible_truncation)]
            for (pool_id, deact, stage_sel_time_ms) in deactivations {
                let pool = &mut self.fcf.pools[pool_id];
                let n_deact = deact.updates.len() as u32;
                let n_reactivated = deact.reactivations.len() as u32;
                rows_deactivated += n_deact;

                pool.apply_updates(&deact);

                let counts = &mut pools[pool_id];
                counts.rows_deactivated = Some(n_deact);
                counts.rows_reactivated = Some(n_reactivated);
                counts.selection_time_ms = Some(stage_sel_time_ms);
                counts.rows_active_after = pool.active_count() as u32;
            }

            #[allow(clippy::cast_possible_truncation)]
            let selection_time_ms = sel_start.elapsed().as_millis() as u64;
            selection_complete = Some(TrainingEvent::PolicySelectionComplete {
                iteration,
                rows_deactivated,
                stages_processed,
                selection_time_ms,
            });
        }

        // Enforced every iteration when set; selection's `check_frequency` does
        // not gate it.
        if let Some(b) = self.config.cut_management.budget {
            let budget_start = Instant::now();
            let mut total_evicted = 0u32;
            // Interior pools only; the root and terminal pools are exempt
            // (`budget_caps_only_interior_pools_and_templates_match_their_pools`).
            for &node_pos in &self.interior_cut_nodes {
                let pool_id = self.training_ctx.node_graph.nodes[node_pos].pool_id;
                let result = self.fcf.pools[pool_id].enforce_budget(b, iteration);
                total_evicted += result.evicted_count;
                let counts = &mut pools[pool_id];
                counts.budget_evicted = Some(result.evicted_count);
                counts.active_after_budget = Some(result.active_after);
            }
            #[allow(clippy::cast_possible_truncation)]
            let enforcement_time_ms = budget_start.elapsed().as_millis() as u64;
            emit(
                self.runtime.event_sender(),
                #[allow(clippy::cast_possible_truncation)]
                TrainingEvent::PolicyBudgetEnforcementComplete {
                    iteration,
                    rows_evicted: total_evicted,
                    stages_processed: self.interior_cut_nodes.len() as u32,
                    enforcement_time_ms,
                },
            );
        }

        if let Some(event) = selection_complete {
            emit(self.runtime.event_sender(), event);
        }

        let freeze_start = Instant::now();
        let total_rows_frozen = self.freeze_active_cuts_into_templates(true);
        #[allow(clippy::cast_possible_truncation)]
        let freeze_time_ms = freeze_start.elapsed().as_millis() as u64;
        emit(
            self.runtime.event_sender(),
            #[allow(clippy::cast_possible_truncation)]
            TrainingEvent::PolicyTemplateFreezeComplete {
                iteration,
                stages_processed: self.training_ctx.horizon.num_stages() as u32,
                total_rows_frozen,
                freeze_time_ms,
            },
        );

        if reports_pools {
            let lazy = matches!(
                self.config.cut_management.cut_selection,
                Some(Dynamic { .. })
            );
            #[allow(clippy::cast_possible_truncation)]
            for (counts, batch) in pools.iter_mut().zip(&self.scratch.freeze_row_batches) {
                counts.rows_in_lp = (!lazy).then_some(batch.num_rows as u32);
            }
            emit(
                self.runtime.event_sender(),
                TrainingEvent::PolicyPoolSummary { iteration, pools },
            );
        }
    }

    /// One [`PoolRowCounts`] per pool id, holding the counts a pool has before
    /// any row management of the iteration; the later phases fill the rest.
    #[allow(clippy::cast_possible_truncation)]
    fn pool_counts_before_row_management(&self) -> Vec<PoolRowCounts> {
        let node_graph = self.training_ctx.node_graph;
        (0..node_graph.n_pools)
            .map(|pool_id| {
                let pool = &self.fcf.pools[pool_id];
                let rows_active = pool.active_count() as u32;
                PoolRowCounts {
                    pool_id: pool_id as u32,
                    stage_id: self
                        .stage_ctx
                        .study_stage_id(node_graph.pool_stage[pool_id]),
                    node_id: node_graph.sole_pool_owner(pool_id).map(|node| node.0),
                    rows_in_pool: pool.generated() as u32,
                    rows_active_before: rows_active,
                    rows_deactivated: None,
                    rows_reactivated: None,
                    selection_time_ms: None,
                    rows_active_after: rows_active,
                    budget_evicted: None,
                    active_after_budget: None,
                    rows_in_lp: None,
                }
            })
            .collect()
    }

    /// Rebuild every pool's frozen template from the current active cut set,
    /// returning the total number of cut rows frozen.
    ///
    /// Each `frozen_templates[p]` becomes pool `p`'s base stage template
    /// (`templates[pool_stage[p]]`) plus one structural row per active cut in
    /// pool `p` (`active_cuts()` order). Indexing the overlay by POOL, not stage,
    /// is the whole correction: a branching stage holds several nodes with
    /// distinct pools, so freezing one pool per stage would bake one node's cuts
    /// into a sibling's (or the terminal leaf's) LP. With no active cuts (a fresh
    /// start) every batch is empty and the freeze is a structural copy of the
    /// base template — identical to the pre-freeze done in `IterationScratch::new`.
    ///
    /// `skip_static_terminal` skips any pool whose base stage is the terminal
    /// stage (`pool_stage[p] == StageIdx(num_stages - 1)`): a terminal leaf never
    /// adds or removes a cut, so its template is baked once by
    /// [`Self::prime_frozen_templates`] (`false`) and left untouched by every
    /// per-iteration refreeze (`true`). Skipping is deliberately confined to this
    /// flag, never a `pool_stage`-derived early return baked into the loop bounds,
    /// so the priming call still bakes the terminal pool.
    ///
    /// Each frozen pool also reserves its frozen row count on every trajectory
    /// record of its stage, the only sizing of the forward's bracket write.
    ///
    /// Deliberately left unoptimized: the refreeze is quadratic in the active-cut
    /// count only in the no-cut-selection default, which production never runs at
    /// scale. An append-only fast path would fire only there, so the full refreeze
    /// is kept.
    fn freeze_active_cuts_into_templates(&mut self, skip_static_terminal: bool) -> u64 {
        let mut total_rows_frozen: u64 = 0;
        let state = self.training_ctx.state;
        let node_graph = self.training_ctx.node_graph;
        let num_stages = self.training_ctx.horizon.num_stages();
        let terminal_stage = (num_stages > 0).then(|| StageIdx(num_stages - 1));
        for p in 0..node_graph.n_pools {
            let t = node_graph.pool_stage[p];
            if skip_static_terminal && terminal_stage == Some(t) {
                continue;
            }
            build_cut_row_batch_into(
                &mut self.scratch.freeze_row_batches[p],
                self.fcf,
                p,
                state,
                &self.training_ctx.cut_state_layouts[p],
                &self.stage_ctx.template(t).col_scale,
            );
            #[allow(clippy::cast_possible_truncation)]
            {
                total_rows_frozen += self.scratch.freeze_row_batches[p].num_rows as u64;
            }
            if num_stages > 0 && t.0 > 0 {
                let rows = self.scratch.freeze_row_batches[p].num_rows;
                for rec in self
                    .scratch
                    .records
                    .iter_mut()
                    .skip(t.0)
                    .step_by(num_stages)
                {
                    rec.frozen_brackets.reserve(rows);
                }
            }
            freeze_rows_into_template(
                self.stage_ctx.template(t),
                &self.scratch.freeze_row_batches[p],
                &mut self.scratch.frozen_templates[p],
                &mut self.scratch.freeze_scratch,
            );
        }
        total_rows_frozen
    }

    /// Seed this rank's rows of the basis store from a loaded checkpoint before
    /// the first training iteration runs: local row `m` of every canonical node
    /// takes [`LoadedPolicy::seed_basis`] of global scenario `fwd_offset + m`.
    /// The padding rows `my_actual_fwd..max_local_fwd` stay empty, and so does
    /// every row for a fresh start.
    fn seed_basis_store(&mut self, loaded: &LoadedPolicy) {
        for node in 0..self.basis_store.num_nodes() {
            for m in 0..self.ranks.my_actual_fwd {
                let scenario = global_scenario(self.ranks.my_fwd_offset, m);
                *self.basis_store.get_mut(m, NodePos(node)) =
                    loaded.seed_basis(NodePos(node), scenario).cloned();
            }
        }
    }

    /// Freeze the warm-start / resume pre-loaded cuts into the stage templates
    /// before the first training iteration runs.
    ///
    /// `IterationScratch::new` pre-freezes with an empty cut batch, and iteration
    /// 1's passes read `scratch.frozen_templates` before `run_cut_management`
    /// refreezes; without this, the first post-resume iteration would solve a
    /// cut-less, myopic policy. No-op for a fresh start (no active cuts).
    fn prime_frozen_templates(&mut self) {
        if self.fcf.total_active_cuts() > 0 {
            let _ = self.freeze_active_cuts_into_templates(false);
        }
    }

    /// Evaluate the lower bound and push the solver stats entry.
    fn run_lower_bound(&mut self, iteration: u64) -> Result<(f64, u64, u64, f64), SddpError> {
        let lb_wall_start = Instant::now();
        let lb_stats_before = self.solver.statistics();

        let mut lb_bundle = LbEvalScratchBundle::from_scratch_fields(
            &mut self.scratch.patch_buf,
            &mut self.scratch.lb_cut_batch,
            Some(&mut self.scratch.lb_cut_row_map),
            &mut self.scratch.lb_noise_scratch,
            &mut self.scratch.lb_scratch,
        );
        let lb = evaluate_lower_bound(
            self.solver,
            self.fcf,
            self.stage_ctx,
            self.training_ctx,
            &self.config.cut_management.risk_measures[0],
            &mut lb_bundle,
            self.comm,
        )?;

        let lb_stats_after = self.solver.statistics();
        let lb_lp_solves = lb_stats_after.solve_count - lb_stats_before.solve_count;
        let lb_delta = SolverStatsDelta::from_snapshots(&lb_stats_before, &lb_stats_after);
        let lb_solve_time_ms = lb_delta.solve_time_ms;
        self.results
            .solver_stats_log
            .push(SolverStatsLogEntry::from_raw(
                iteration,
                "lower_bound",
                None,
                -1,
                self.ranks.fwd_rank,
                -1,
                lb_delta,
            ));
        #[allow(clippy::cast_possible_truncation)]
        let lb_wall_ms = lb_wall_start.elapsed().as_millis() as u64;

        Ok((lb, lb_lp_solves, lb_wall_ms, lb_solve_time_ms))
    }
}

/// The monitor's lower-bound series without the trailing entries of iterations
/// the run did not commit: a failed collective after the stop decision leaves
/// the monitor one iteration ahead of `completed_iterations`.
fn committed_lower_bound_history(
    monitor: &ConvergenceMonitor,
    completed_iterations: u64,
) -> &[f64] {
    let history = monitor.lower_bound_history();
    let uncommitted =
        usize::try_from(monitor.iteration_count() - completed_iterations).unwrap_or(usize::MAX);
    &history[..history.len().saturating_sub(uncommitted)]
}

/// The nodes whose pools selection and the budget visit: stage 1 or later,
/// with a successor. Every non-leaf node owns its pool and the leaves share
/// one, so their pools are those that are neither the root's nor the
/// terminal's.
pub(crate) fn interior_cut_nodes(node_graph: &NodeGraph) -> Vec<NodePos> {
    node_graph
        .nodes
        .iter_indexed()
        .filter(|&(pos, n)| n.stage >= StageIdx(1) && !node_graph.successors[pos].is_empty())
        .map(|(pos, _)| pos)
        .collect()
}

/// Solver-statistics log entries one iteration appends: a forward entry per stage, the
/// backward stage statistics at their bound, and the lower bound's.
fn iteration_stats_entries(num_stages: usize, bwd_state: &BackwardPassState) -> usize {
    num_stages + bwd_state.stage_stats_entry_bound() + 1
}

/// Grows every buffer sized from the resident pools' capacity, growth-only: the per-worker
/// cut scratch and the per-node aggregate and noise tables, which cover the LARGEST pool a
/// sweep may touch (a worker's scratch is shared across pools, not per pool), and the lower
/// bound's cut rows, which cover the root's pool. The one owner of these reservations: the
/// session calls it at construction and again after the pools grow.
///
/// # Errors
///
/// Propagates the [`lb_root_pool`] error.
fn reserve_for_pool_capacity<S: SolverInterface + Send>(
    fwd_pool: &mut WorkspacePool<S>,
    bwd_state: &mut BackwardPassState,
    scratch: &mut IterationScratch,
    training_ctx: &TrainingContext<'_>,
    sizing: WorkspaceSizing,
    fcf: &FutureCostFunction,
) -> Result<(), SddpError> {
    let max_pool_capacity = fcf.pools.iter().map(|p| p.capacity).max().unwrap_or(0);
    fwd_pool.reserve_pool_scratch(training_ctx, sizing, max_pool_capacity);
    bwd_state.reserve_by_node_aggregate(training_ctx.cut_state_layouts, max_pool_capacity);
    if training_ctx.inflow_residual == InflowResidualDistribution::Normal {
        bwd_state.reserve_stage_noise(
            training_ctx.stochastic.class_dimensions().total(),
            max_pool_capacity,
        );
    }
    scratch
        .lb_noise_scratch
        .reserve_cut_rows(fcf.pools[lb_root_pool(training_ctx.node_graph)?].capacity);
    Ok(())
}

/// The study's root when it generates cuts: stage 0 with a successor.
fn root_cut_node(node_graph: &NodeGraph) -> Option<NodePos> {
    node_graph
        .frontier_node(StageIdx(0))
        .filter(|&pos| !node_graph.successors[pos].is_empty())
}

/// Rows of a pool that does not store trial states are dropped: the enabling
/// in [`TrainingSession::new`] alone decides which pools store.
fn store_loaded_trial_states(fcf: &mut FutureCostFunction, loaded: Vec<StageStatesReadResult>) {
    for states in loaded {
        let pool = &mut fcf.pools[states.stage_id as usize];
        if !pool.stores_trial_states() {
            continue;
        }
        let dimension = pool.state_dimension;
        for (position, &slot) in states.slots.iter().enumerate() {
            let row = &states.data[position * dimension..(position + 1) * dimension];
            pool.load_trial_state(slot as usize, row);
        }
    }
}

/// Between-iteration capacity growth: doubles a pool's capacity via
/// [`crate::cut::CutPool::grow`] (`Vec::resize`, position-stable — the
/// append-only/slot-identity contract survives) when `realized_visits`
/// exceeds its remaining free slots. Runs once per iteration from
/// [`TrainingSession::run_iteration`], never inside the forward/backward
/// sweep, and is fed the configured forward-pass count. A chain pool's
/// construction-time floor equals exactly `forward_passes` per iteration
/// ([`crate::setup::node_graph::NodeGraph::pool_cut_stride`]), so a chain never
/// grows. An enumerated run with two or more paths grows by its final
/// iteration, and a sampled branching pool whose stride is below
/// `forward_passes` can grow.
///
/// Skips the terminal-stage pool (`node_graph.pool_stage[p] ==
/// StageIdx(num_stages - 1)`): a leaf's populated count never advances, so an
/// unconditional grow would re-introduce the growable slack a fixed
/// boundary-injected pool (`CutPool::new_with_warm_start` at
/// `max_iterations = 0`) was built without.
fn grow_pools_for_next_iteration(
    fcf: &mut FutureCostFunction,
    realized_visits: u64,
    node_graph: &NodeGraph,
    num_stages: usize,
) {
    let terminal_stage = (num_stages > 0).then(|| StageIdx(num_stages - 1));
    for (p, pool) in fcf.pools.iter_mut().enumerate() {
        if terminal_stage == Some(node_graph.pool_stage[p]) {
            continue;
        }
        let populated = pool.populated();
        // Cast cannot truncate: SDDP runs only on 64-bit targets.
        #[allow(clippy::cast_possible_truncation)]
        let remaining = (pool.capacity - populated) as u64;
        if realized_visits <= remaining {
            continue;
        }
        let mut new_capacity = pool.capacity.max(1);
        loop {
            #[allow(clippy::cast_possible_truncation)]
            let free = (new_capacity - populated) as u64;
            if free >= realized_visits {
                break;
            }
            new_capacity *= 2;
        }
        pool.grow(new_capacity);
    }
}

/// Active cuts plus one iteration's appends: the bound `grow_pools_for_next_iteration` shares.
fn next_iteration_cut_bound(pool: &CutPool, forward_passes: u32) -> usize {
    pool.active_count() + forward_passes as usize
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::needless_range_loop
)]
mod tests {
    use novomodelo_io::config::InflowResidualDistribution;
    use std::collections::BTreeMap;
    use std::sync::mpsc;

    use crate::test_support::RankStub;
    use novomodelo_comm::{CommData, CommError, Communicator, ReduceOp};
    use novomodelo_core::{
        EntityId, PoolRowCounts, SystemBuilder, TrainingEvent, WorkerTimingPhase,
        scenario::{
            CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile, InflowModel,
            SamplingScheme,
        },
        temporal::{Block, NoiseMethod, ScenarioSourceConfig, Stage},
    };
    use novomodelo_io::OwnedPolicyCutRecord;
    use novomodelo_io::config::BackwardScheduler;
    use novomodelo_io::test_support::owned_piece_defaults;
    use novomodelo_solver::{
        ActiveSolver, Basis, RowBatch, SolverError, SolverInterface, SolverStatistics,
        StageTemplate,
    };
    use novomodelo_stochastic::{
        ClassSchemes, OpeningTreeInputs, StochasticContext, build_stochastic_context,
    };

    use super::{
        IterationOutcome, LazySolveTotals, TrainingSession, grow_pools_for_next_iteration,
        reduce_lazy_totals_delta,
    };
    use crate::training::training::MissingScenarioBasis;
    use crate::workspace::CapturedBasis;
    use crate::{
        CutPool, LoadedPolicy, SolverProfiles, StoppingMode, StoppingRule, StoppingRuleSet,
        TrainingConfig, TrajectoryRecord,
        config::{CutManagementConfig, EventConfig, LoopConfig},
        context::TrainingContext,
        cut::fcf::FutureCostFunction,
        error::SddpError,
        horizon_mode::HorizonMode,
        inflow_method::InflowNonNegativityMethod,
        lp::builder::{StageGeometry, StateBox},
        lp::indexer::{CutStateProjection, StateSpace, StudyDimensions},
        risk_measure::RiskMeasure,
        setup::node_graph::StageIdx,
        setup::{
            NodeGraph, NodeId, NodeOpenings, NodePos, NodeRuntime, NodeSuccessor, OpeningSource,
        },
        solver_stats::WORKER_STATS_ENTRY_STRIDE,
        test_support::{
            self, LagFold, StageContextFixture, dual_folding_setup, equipment_free_geometry,
            permissive_state_boxes,
        },
    };

    // ── Shared helpers (mirrors training.rs test helpers) ──────────────────

    fn minimal_template() -> StageTemplate {
        StageTemplate {
            num_cols: 4,
            num_rows: 2,
            num_nz: 1,
            col_starts: vec![0_i32, 0, 0, 1, 1],
            row_indices: vec![0_i32],
            values: vec![1.0],
            col_lower: vec![0.0, f64::NEG_INFINITY, 0.0, 0.0],
            col_upper: vec![f64::INFINITY; 4],
            objective: vec![0.0, 0.0, 0.0, 1.0],
            row_lower: vec![0.0, 0.0],
            row_upper: vec![0.0, 0.0],
            col_scale: Vec::new(),
            row_scale: Vec::new(),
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
        type Profile = novomodelo_solver::ActiveProfile;

        fn apply_profile(&mut self, _profile: &novomodelo_solver::ActiveProfile) {}

        fn solver_name_version(&self) -> String {
            "MockSolver 0.0.0".to_string()
        }
        fn load_model(&mut self, _t: &StageTemplate) {}
        fn add_rows(&mut self, _r: &RowBatch) {}
        fn set_row_bounds(&mut self, _i: &[usize], _l: &[f64], _u: &[f64]) {}
        fn set_row_lower_bounds_range(&mut self, _first_row: usize, _lower: &[f64]) {}
        fn set_col_bounds(&mut self, _i: &[usize], _l: &[f64], _u: &[f64]) {}

        fn solve(
            &mut self,
            _basis: Option<&Basis>,
        ) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
            let call = self.call_count;
            self.call_count += 1;
            let obj = self.objectives[call % self.objectives.len()];
            Ok(novomodelo_solver::SolutionView {
                objective: obj,
                primal: &[0.0, 0.0, 0.0, 0.0],
                dual: &[0.0, 0.0],
                reduced_costs: &[0.0, 0.0, 0.0, 0.0],
                iterations: 0,
                solve_time_seconds: 0.0,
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
            "Mock"
        }
    }

    struct StubComm;

    impl Communicator for StubComm {
        fn allgatherv<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            _counts: &[usize],
            _displs: &[usize],
        ) -> Result<(), CommError> {
            recv[..send.len()].clone_from_slice(send);
            Ok(())
        }

        fn allreduce<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            _op: ReduceOp,
        ) -> Result<(), CommError> {
            recv.clone_from_slice(send);
            Ok(())
        }

        fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
            Ok(())
        }

        fn barrier(&self) -> Result<(), CommError> {
            Ok(())
        }

        fn rank(&self) -> usize {
            0
        }

        fn size(&self) -> usize {
            1
        }

        fn abort(&self, error_code: i32) -> ! {
            std::process::exit(error_code)
        }
    }

    /// Two ranks that send the same values: an `f64` `Sum` reduction writes twice
    /// the sent values.
    struct TwoIdenticalRanks;

    impl Communicator for TwoIdenticalRanks {
        fn allgatherv<T: CommData>(
            &self,
            _send: &[T],
            _recv: &mut [T],
            _counts: &[usize],
            _displs: &[usize],
        ) -> Result<(), CommError> {
            unreachable!("the lazy-totals reduction does not call allgatherv")
        }

        fn allreduce<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            op: ReduceOp,
        ) -> Result<(), CommError> {
            use std::any::Any;
            assert_eq!(op, ReduceOp::Sum, "the lazy-totals reduction is a Sum");
            for (s, r) in send.iter().zip(recv.iter_mut()) {
                let value = *(s as &dyn Any)
                    .downcast_ref::<f64>()
                    .expect("the lazy-totals reduction sends f64");
                let doubled = 2.0 * value;
                *r = *(&doubled as &dyn Any)
                    .downcast_ref::<T>()
                    .expect("the lazy-totals reduction sends f64");
            }
            Ok(())
        }

        fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
            unreachable!("the lazy-totals reduction does not call broadcast")
        }

        fn barrier(&self) -> Result<(), CommError> {
            unreachable!("the lazy-totals reduction does not call barrier")
        }

        fn rank(&self) -> usize {
            0
        }

        fn size(&self) -> usize {
            2
        }

        fn abort(&self, error_code: i32) -> ! {
            std::process::exit(error_code)
        }
    }

    #[test]
    fn lazy_totals_reduce_the_iteration_delta_over_ranks() {
        let before = LazySolveTotals {
            rows_in_lp_sum: 10,
            rows_in_lp_count: 2,
            round_cap_hits: 1,
        };
        let after = LazySolveTotals {
            rows_in_lp_sum: 25,
            rows_in_lp_count: 5,
            round_cap_hits: 4,
        };
        let totals = |sum, count, hits| LazySolveTotals {
            rows_in_lp_sum: sum,
            rows_in_lp_count: count,
            round_cap_hits: hits,
        };

        assert_eq!(
            reduce_lazy_totals_delta(before, after, &StubComm).unwrap(),
            totals(15, 3, 3)
        );
        assert_eq!(
            reduce_lazy_totals_delta(before, after, &TwoIdenticalRanks).unwrap(),
            totals(30, 6, 6)
        );

        let distinct_deltas = LazySolveTotals {
            round_cap_hits: 6,
            ..after
        };
        assert_eq!(
            reduce_lazy_totals_delta(before, distinct_deltas, &StubComm).unwrap(),
            totals(15, 3, 5)
        );
        assert_eq!(
            reduce_lazy_totals_delta(before, distinct_deltas, &TwoIdenticalRanks).unwrap(),
            totals(30, 6, 10)
        );
    }

    #[allow(clippy::cast_possible_wrap)]
    fn make_stochastic_context(n_stages: usize, n_openings: usize) -> StochasticContext {
        use crate::test_support::builders::{self, BusSpec, HydroSpec, StageSpec};
        use novomodelo_core::entities::hydro::HydroPenalties;

        let bus = builders::make_bus(
            EntityId(0),
            BusSpec {
                name: "B0".to_string(),
                deficit_segments: vec![novomodelo_core::DeficitSegment {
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
                            branching_factor: n_openings,
                            noise_method: NoiseMethod::Saa,
                        },
                        ..StageSpec::default()
                    },
                )
            })
            .collect();

        let inflow_models: Vec<_> = (0..n_stages)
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

    fn make_stages(n_stages: usize) -> Vec<Stage> {
        use crate::test_support::builders::{self, StageSpec};

        (0..n_stages)
            .map(|i| {
                builders::make_stage(
                    i,
                    StageSpec {
                        season_id: Some(0),
                        blocks: vec![Block {
                            index: 0,
                            name: "S".to_string(),
                            duration_hours: 744.0,
                        }],
                        ..StageSpec::default()
                    },
                )
            })
            .collect()
    }

    fn make_fcf(
        n_stages: usize,
        n_state: usize,
        forward_passes: u32,
        max_iter: u64,
    ) -> FutureCostFunction {
        FutureCostFunction::new(
            n_stages,
            n_state,
            forward_passes,
            max_iter,
            &vec![0; n_stages],
        )
    }

    fn iteration_limit_rules(limit: u64) -> StoppingRuleSet {
        StoppingRuleSet {
            rules: vec![StoppingRule::IterationLimit { limit }],
            mode: StoppingMode::Any,
        }
    }

    fn make_config(
        forward_passes: u32,
        max_iterations: u64,
        limit: u64,
        n_stages: usize,
    ) -> TrainingConfig {
        TrainingConfig {
            loop_config: LoopConfig {
                forward_passes,
                training_enumerated: false,
                max_iterations,
                start_iteration: 0,
                resume_lower_bound_history: Vec::new(),
                n_fwd_threads: 1,
                stopping_rules: iteration_limit_rules(limit),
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
        }
    }

    fn make_stage_ctx<'a>(
        templates: &'a [StageTemplate],
        geometry_per_stage: &'a [StageGeometry],
        state_boxes: &'a [StateBox],
    ) -> StageContextFixture<'a> {
        StageContextFixture::new(templates, state_boxes, geometry_per_stage)
            .without_inflow_entries(1)
    }

    fn make_training_ctx<'a>(
        horizon: &'a HorizonMode,
        study_dims: &'a StudyDimensions,
        state: &'a StateSpace,
        cut_state_layouts: &'a [CutStateProjection],
        stochastic: &'a StochasticContext,
        initial_state: &'a [f64],
        stages: &'a [Stage],
        node_graph: &'a NodeGraph,
    ) -> TrainingContext<'a> {
        TrainingContext {
            horizon,
            state,
            cut_state_layouts,
            study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic,
            initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
            node_graph,
        }
    }

    // ── Test: training_session_new_preallocates_all_buffers ────────────────

    /// Verify that `TrainingSession::new` pre-allocates all scratch buffers to
    /// their expected sizes before the first iteration.
    #[test]
    fn training_session_new_preallocates_all_buffers() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        let config = make_config(1, 10, 1, n_stages);
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        // forward_passes=1, num_ranks=1 → max_local_fwd=1
        let max_local_fwd = 1usize;
        assert_eq!(
            session.scratch.records.len(),
            max_local_fwd * n_stages,
            "records must be pre-sized to max_local_fwd * num_stages"
        );
        assert_eq!(
            session.scratch.cut_batches.len(),
            n_stages,
            "cut_batches must have one RowBatch per stage"
        );
        assert_eq!(
            session.scratch.frozen_templates.len(),
            n_stages,
            "frozen_templates must have one per stage"
        );
        // send_stride = n_workers_local * max_openings * WORKER_STATS_ENTRY_STRIDE
        // n_fwd_threads=1 → n_workers_local=1; max_openings=1 for this fixture
        let expected_send_stride = WORKER_STATS_ENTRY_STRIDE;
        assert_eq!(
            session.bwd_state.bwd_stats_send_buf.len(),
            expected_send_stride,
            "bwd_stats_send_buf must equal send_stride"
        );
    }

    // ── Test: per-iteration freeze skips the terminal pool ────────────────

    /// The terminal pool's frozen template is baked once by
    /// `prime_frozen_templates` and left byte-identical by a subsequent
    /// per-iteration `freeze_active_cuts_into_templates(true)` call, while a
    /// non-terminal pool is re-baked with a newly added cut.
    #[test]
    fn per_iteration_freeze_skips_terminal_pool_but_rebakes_others() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        fcf.pools[0].add_cut(NodeId(0), 0, 0, 1.0, &[1.0]);
        fcf.pools[1].add_cut(NodeId(0), 0, 0, 2.0, &[2.0]);

        let config = make_config(1, 10, 1, n_stages);
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        session.prime_frozen_templates();

        let terminal_pool = n_stages - 1;
        let terminal_after_priming = session.scratch.frozen_templates[terminal_pool].clone();
        let non_terminal_after_priming = session.scratch.frozen_templates[0].clone();

        // Add a second cut to the non-terminal pool only; the terminal pool's
        // active-cut set is untouched.
        session.fcf.pools[0].add_cut(NodeId(0), 2, 0, 3.0, &[3.0]);

        let _ = session.freeze_active_cuts_into_templates(true);

        let terminal_after_iteration = &session.scratch.frozen_templates[terminal_pool];
        assert_eq!(
            terminal_after_iteration.num_rows, terminal_after_priming.num_rows,
            "terminal pool's row count must be unchanged by the per-iteration refreeze"
        );
        assert_eq!(
            terminal_after_iteration.row_indices, terminal_after_priming.row_indices,
            "terminal template rows must stay byte-identical across the per-iteration freeze"
        );
        assert_eq!(
            terminal_after_iteration.values, terminal_after_priming.values,
            "terminal template coefficients must stay byte-identical across the per-iteration freeze"
        );
        assert_eq!(
            terminal_after_iteration.row_lower, terminal_after_priming.row_lower,
            "terminal template row bounds must stay byte-identical across the per-iteration freeze"
        );
        assert_eq!(
            terminal_after_iteration.row_upper, terminal_after_priming.row_upper,
            "terminal template row bounds must stay byte-identical across the per-iteration freeze"
        );

        let non_terminal_after_iteration = &session.scratch.frozen_templates[0];
        assert_ne!(
            non_terminal_after_iteration.num_rows, non_terminal_after_priming.num_rows,
            "non-terminal pool must be re-baked to include the newly added cut"
        );
    }

    #[test]
    fn budget_caps_only_interior_pools_and_templates_match_their_pools() {
        let n_stages = 3;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        for pool in &mut fcf.pools[..2] {
            for iteration in 1..=3 {
                pool.add_cut(NodeId(0), iteration, 0, 1.0, &[1.0]);
            }
        }
        let boundary: Vec<OwnedPolicyCutRecord> = (0..3)
            .map(|slot_index| OwnedPolicyCutRecord {
                slot_index,
                iteration: 0,
                intercept: 1.0,
                coefficients: vec![1.0],
                is_active: true,
                ..owned_piece_defaults()
            })
            .collect();
        fcf.pools[2] = CutPool::new_with_warm_start(1, 1, 0, &boundary);

        let mut config = make_config(1, 10, 1, n_stages);
        config.cut_management.budget = Some(1);
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        session.prime_frozen_templates();
        session.run_cut_management(4);

        let pools = &session.fcf.pools;
        let active: Vec<usize> = pools.iter().map(CutPool::active_count).collect();
        assert_eq!(active, vec![3, 1, 3], "root and terminal pools are exempt");
        let survivors: Vec<u64> = pools[1]
            .active_cuts()
            .map(|(slot, _, _)| pools[1].metadata(slot).iteration_generated)
            .collect();
        assert_eq!(survivors, vec![3], "the freshest interior cut survives");
        for (pool_id, pool) in pools.iter().enumerate() {
            assert_eq!(
                session.scratch.frozen_templates[pool_id].num_rows - templates[0].num_rows,
                pool.active_count(),
                "pool {pool_id}: the template must hold exactly the pool's active cuts"
            );
        }
    }

    /// derived: pools 0 and 1 hold `CUTS_PER_POOL` cuts of iterations
    /// 1..=`CUTS_PER_POOL`, the terminal pool holds `CUTS_PER_POOL` boundary
    /// cuts, and a cap of `CAP` at iteration `CUTS_PER_POOL + 1` evicts the
    /// excess of the interior pool 1 only.
    #[test]
    fn a_budget_iteration_reports_every_pool() {
        const CUTS_PER_POOL: u32 = 3;
        const CAP: u32 = 1;
        let n_stages = 3;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        for pool in &mut fcf.pools[..2] {
            for iteration in 1..=u64::from(CUTS_PER_POOL) {
                pool.add_cut(NodeId(0), iteration, 0, 1.0, &[1.0]);
            }
        }
        let boundary: Vec<OwnedPolicyCutRecord> = (0..CUTS_PER_POOL)
            .map(|slot_index| OwnedPolicyCutRecord {
                slot_index,
                iteration: 0,
                intercept: 1.0,
                coefficients: vec![1.0],
                is_active: true,
                ..owned_piece_defaults()
            })
            .collect();
        fcf.pools[2] = CutPool::new_with_warm_start(1, 1, 0, &boundary);

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let mut config = make_config(1, 10, 1, n_stages);
        config.cut_management.budget = Some(CAP);
        config.events.event_sender = Some(tx);
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        session.prime_frozen_templates();
        session.run_cut_management(u64::from(CUTS_PER_POOL) + 1);

        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, TrainingEvent::PolicySelectionComplete { .. })),
            "no selection method is set"
        );
        let summaries: Vec<&Vec<PoolRowCounts>> = events
            .iter()
            .filter_map(|event| match event {
                TrainingEvent::PolicyPoolSummary { pools, .. } => Some(pools),
                _ => None,
            })
            .collect();
        assert_eq!(summaries.len(), 1, "one summary for the one iteration");
        let pools = summaries[0];
        assert_eq!(pools.len(), n_stages);

        let cuts = CUTS_PER_POOL;
        let evicted = cuts - CAP;
        for (pool_id, counts) in pools.iter().enumerate() {
            assert_eq!(counts.pool_id as usize, pool_id);
            assert_eq!(counts.stage_id, pool_id as i32, "pool {pool_id}");
            assert_eq!(counts.node_id, Some(pool_id as i32), "pool {pool_id}");
            assert_eq!(counts.rows_in_pool, cuts, "pool {pool_id}");
            assert_eq!(counts.rows_active_before, cuts, "pool {pool_id}");
            assert_eq!(counts.rows_active_after, cuts, "pool {pool_id}");
            assert_eq!(counts.rows_deactivated, None, "pool {pool_id}");
            assert_eq!(counts.rows_reactivated, None, "pool {pool_id}");
            assert_eq!(counts.selection_time_ms, None, "pool {pool_id}");
        }
        for pool_id in [0, 2] {
            assert_eq!(pools[pool_id].budget_evicted, None, "pool {pool_id}");
            assert_eq!(pools[pool_id].active_after_budget, None, "pool {pool_id}");
            assert_eq!(pools[pool_id].rows_in_lp, Some(cuts), "pool {pool_id}");
        }
        assert_eq!(pools[1].budget_evicted, Some(evicted));
        assert_eq!(pools[1].active_after_budget, Some(CAP));
        assert_eq!(pools[1].rows_in_lp, Some(CAP));
    }

    // ── Test: training_session_finalize_emits_training_finished ───────────

    /// Verify that `finalize()` emits exactly one `TrainingFinished` event.
    #[test]
    fn training_session_finalize_emits_training_finished() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let mut config = make_config(1, 10, 1, n_stages);
        config.events.event_sender = Some(tx);

        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        // finalize without running any iterations
        let outcome = session.finalize().unwrap();

        assert!(outcome.error.is_none(), "no error expected");
        assert_eq!(outcome.result.iterations, 0);

        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let last = events.last().unwrap();
        assert!(
            matches!(last, TrainingEvent::TrainingFinished { iterations: 0, .. }),
            "last event must be TrainingFinished with iterations=0, got: {last:?}"
        );
    }

    // ── Test: training_session_finalize_with_error_emits_training_finished_with_error_reason ──

    /// Verify that `finalize_with_error` emits `TrainingFinished` with `reason = "error"`.
    #[test]
    fn training_session_finalize_with_error_emits_training_finished_with_error_reason() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let mut config = make_config(1, 10, 1, n_stages);
        config.events.event_sender = Some(tx);

        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        let outcome = session.finalize_with_error(SddpError::Validation("test error".to_string()));

        assert!(outcome.error.is_some(), "expected error in outcome");
        assert_eq!(outcome.result.reason, "error");

        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        // Events: TrainingStarted + TrainingFinished(reason="error")
        let last = events.last().unwrap();
        assert!(
            matches!(last, TrainingEvent::TrainingFinished { .. }),
            "last event must be TrainingFinished"
        );
        if let TrainingEvent::TrainingFinished { reason, .. } = last {
            assert_eq!(reason, "error");
        }
    }

    // ── Test: training_session_run_iteration_returns_continue_when_not_converged ──

    /// Verify that `run_iteration` returns `Continue` when stopping rules have not triggered.
    #[test]
    fn training_session_run_iteration_returns_continue_when_not_converged() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        // iteration_limit=5, so iteration 1 should return Continue
        let config = make_config(1, 10, 5, n_stages);

        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        let result = session.run_iteration(1).unwrap();
        assert!(
            matches!(result, IterationOutcome::Continue),
            "expected Continue when limit is 5, got: {result:?}"
        );
    }

    // ── Test: training_session_run_iteration_returns_converged_when_gap_closes ──

    /// Verify that `run_iteration` eventually returns `Converged` when a stopping
    /// rule triggers.
    #[test]
    fn training_session_run_iteration_returns_converged_when_gap_closes() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);
        // iteration_limit=1 so the first iteration triggers convergence
        let config = make_config(1, 10, 1, n_stages);

        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        let mut last_outcome = IterationOutcome::Continue;
        for iter in session.iteration_range() {
            last_outcome = session.run_iteration(iter).unwrap();
            if !matches!(last_outcome, IterationOutcome::Continue) {
                break;
            }
        }
        assert!(
            matches!(last_outcome, IterationOutcome::Converged),
            "expected Converged after iteration limit triggers, got: {last_outcome:?}"
        );
    }

    // ── Test: training_session_run_iteration_emits_correct_event_sequence ───

    /// Verify that one call to `run_iteration(1)` followed by `finalize()` emits
    /// exactly 11 events in the correct order:
    ///
    /// 1  × `TrainingStarted`   (emitted by `new`)
    /// 9  × per-iteration events (emitted by `run_iteration`):
    ///        `WorkerTiming(Forward)`, `ForwardPassComplete`, `ForwardSyncComplete`,
    ///        `WorkerTiming(Backward)`, `BackwardPassComplete`, `PolicySyncComplete`,
    ///        `PolicyTemplateFreezeComplete`, `ConvergenceUpdate`, `IterationSummary`
    /// 1  × `TrainingFinished`  (emitted by `finalize`)
    ///
    /// Total = 11 events.
    #[test]
    fn training_session_run_iteration_emits_correct_event_sequence() {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 1, 10);

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let mut config = make_config(1, 10, 10, n_stages);
        config.events.event_sender = Some(tx);

        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );

        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        // Run exactly one iteration (does not trigger the stopping rule since limit=10).
        let outcome = session.run_iteration(1).unwrap();
        assert!(
            matches!(outcome, IterationOutcome::Continue),
            "expected Continue for iteration 1 with limit=10, got: {outcome:?}"
        );

        // Finalize emits TrainingFinished.
        session.finalize().unwrap();

        let events: Vec<TrainingEvent> = rx.try_iter().collect();

        // ── Count assertion ────────────────────────────────────────────────
        // 1 (TrainingStarted) + 9 (per-iteration) + 1 (TrainingFinished) = 11
        assert_eq!(
            events.len(),
            11,
            "expected 11 events for 1 iteration, got {} ({events:?})",
            events.len()
        );

        // ── Order assertion ────────────────────────────────────────────────
        assert!(
            matches!(events[0], TrainingEvent::TrainingStarted { .. }),
            "events[0] must be TrainingStarted, got: {:?}",
            events[0]
        );

        // Per-iteration block (events[1..=9])
        assert!(
            matches!(
                events[1],
                TrainingEvent::WorkerTiming {
                    phase: WorkerTimingPhase::Forward,
                    ..
                }
            ),
            "events[1] must be WorkerTiming(Forward), got: {:?}",
            events[1]
        );
        assert!(
            matches!(events[2], TrainingEvent::ForwardPassComplete { .. }),
            "events[2] must be ForwardPassComplete, got: {:?}",
            events[2]
        );
        assert!(
            matches!(events[3], TrainingEvent::ForwardSyncComplete { .. }),
            "events[3] must be ForwardSyncComplete, got: {:?}",
            events[3]
        );
        assert!(
            matches!(
                events[4],
                TrainingEvent::WorkerTiming {
                    phase: WorkerTimingPhase::Backward,
                    ..
                }
            ),
            "events[4] must be WorkerTiming(Backward), got: {:?}",
            events[4]
        );
        assert!(
            matches!(events[5], TrainingEvent::BackwardPassComplete { .. }),
            "events[5] must be BackwardPassComplete, got: {:?}",
            events[5]
        );
        assert!(
            matches!(events[6], TrainingEvent::PolicySyncComplete { .. }),
            "events[6] must be PolicySyncComplete, got: {:?}",
            events[6]
        );
        assert!(
            matches!(
                events[7],
                TrainingEvent::PolicyTemplateFreezeComplete { .. }
            ),
            "events[7] must be PolicyTemplateFreezeComplete, got: {:?}",
            events[7]
        );
        assert!(
            matches!(events[8], TrainingEvent::ConvergenceUpdate { .. }),
            "events[8] must be ConvergenceUpdate, got: {:?}",
            events[8]
        );
        assert!(
            matches!(events[9], TrainingEvent::IterationSummary { .. }),
            "events[9] must be IterationSummary, got: {:?}",
            events[9]
        );

        assert!(
            matches!(events[10], TrainingEvent::TrainingFinished { .. }),
            "events[10] must be TrainingFinished, got: {:?}",
            events[10]
        );
    }

    // ── grow_pools_for_next_iteration ───────────────────────────────────────

    #[test]
    fn grow_pools_for_next_iteration_doubles_when_floor_exceeded_and_preserves_slots() {
        // A deliberately undersized "sampled-general" floor: one pool, one
        // populated slot, one remaining slot.
        let mut fcf = FutureCostFunction::new_per_pool(&[1], 1, 1, 2, &[0], &[1]);
        assert_eq!(fcf.pools[0].capacity, 2);
        fcf.pools[0].add_cut(NodeId(0), 0, 0, 7.0, &[3.0]);
        let prior_capacity = fcf.pools[0].capacity;
        let stochastic = make_stochastic_context(2, 1);
        let node_graph = test_support::chain_node_graph(&stochastic);

        grow_pools_for_next_iteration(&mut fcf, 3, &node_graph, 2);

        assert!(
            fcf.pools[0].capacity > prior_capacity,
            "capacity must grow when realized visits exceed the remaining slots"
        );
        assert!(
            fcf.pools[0].is_active(0),
            "slot 0 stays active after growth"
        );
        assert_eq!(fcf.pools[0].intercept(0), 7.0);
        assert_eq!(fcf.pools[0].coefficient_row(0), &[3.0]);
    }

    #[test]
    fn grow_pools_for_next_iteration_is_noop_when_floor_suffices() {
        let mut fcf = FutureCostFunction::new_per_pool(&[1], 1, 1, 10, &[0], &[1]);
        fcf.pools[0].add_cut(NodeId(0), 0, 0, 1.0, &[1.0]);
        let prior_capacity = fcf.pools[0].capacity;
        let stochastic = make_stochastic_context(2, 1);
        let node_graph = test_support::chain_node_graph(&stochastic);

        grow_pools_for_next_iteration(&mut fcf, 1, &node_graph, 2);

        assert_eq!(
            fcf.pools[0].capacity, prior_capacity,
            "no growth (no allocation) when the floor already suffices"
        );
    }

    #[test]
    fn grow_pools_for_next_iteration_chain_never_triggers() {
        // A chain-shaped FCF (visit_bound == forward_passes for every pool,
        // pool_cut_stride): remaining capacity after any iteration is always
        // >= forward_passes, so a chain never grows.
        let forward_passes = 4u32;
        let max_iterations = 3u64;
        let mut fcf = FutureCostFunction::new(2, 1, forward_passes, max_iterations, &[0, 0]);
        for pool in &mut fcf.pools {
            for fp in 0..forward_passes {
                pool.add_cut(NodeId(0), 0, fp, 1.0, &[1.0]);
            }
        }
        let capacities_before: Vec<usize> = fcf.pools.iter().map(|p| p.capacity).collect();
        let stochastic = make_stochastic_context(2, 1);
        let node_graph = test_support::chain_node_graph(&stochastic);

        grow_pools_for_next_iteration(&mut fcf, u64::from(forward_passes), &node_graph, 2);

        let capacities_after: Vec<usize> = fcf.pools.iter().map(|p| p.capacity).collect();
        assert_eq!(capacities_before, capacities_after);
    }

    /// The fixed terminal pool [`inject_boundary_cuts`](crate::inject_boundary_cuts)
    /// builds (`CutPool::new_with_warm_start` at `max_iterations = 0`, so
    /// `capacity == prefix_len() == populated`, `remaining == 0`) must never
    /// grow: the unguarded loop would double it the moment any realized visit
    /// count is positive, silently re-introducing the growable slack removed at
    /// injection.
    #[test]
    fn grow_pools_for_next_iteration_skips_a_fixed_capacity_terminal_pool() {
        let n_stages = 2;
        let forward_passes = 4u32;
        let mut fcf = make_fcf(n_stages, 1, forward_passes, 10);
        let terminal_idx = n_stages - 1;
        let records = vec![OwnedPolicyCutRecord {
            slot_index: 0,
            coefficients: vec![1.0],
            intercept: 5.0,
            is_active: true,
            iteration: 0,
            ..owned_piece_defaults()
        }];
        fcf.pools[terminal_idx] = CutPool::new_with_warm_start(1, forward_passes, 0, &records);
        let capacity_before = fcf.pools[terminal_idx].capacity;
        assert_eq!(
            capacity_before,
            records.len(),
            "fixed terminal pool starts with no growable slack"
        );

        let stochastic = make_stochastic_context(n_stages, 1);
        let node_graph = test_support::chain_node_graph(&stochastic);
        grow_pools_for_next_iteration(&mut fcf, u64::from(forward_passes), &node_graph, n_stages);

        assert_eq!(
            fcf.pools[terminal_idx].capacity, capacity_before,
            "the terminal pool must never grow, even though its remaining capacity is 0"
        );
    }

    /// On a branching graph whose root is not its smallest-id node, pool ids,
    /// node positions and declared node ids all differ: each count lands at its
    /// own pool id and carries that pool's own owner.
    ///
    /// Declared ids 1, 2 (leaves, positions 0, 1), 3, 7 (fan nodes, positions
    /// 2, 3), 10 (root, position 4); pools: fan 3 -> 0, fan 7 -> 1, root -> 2,
    /// shared leaf pool -> 3.
    #[test]
    fn pool_counts_are_indexed_by_pool_id_on_a_branching_graph() {
        const CUTS_PER_POOL: u32 = 3;
        const CAP: u32 = 1;
        let n_stages = 3;
        let leaf = |pool_id| NodeRuntime {
            stage: StageIdx(2),
            pool_id,
            openings: gen_openings(),
        };
        let fan = |pool_id| NodeRuntime {
            stage: StageIdx(1),
            pool_id,
            openings: gen_openings(),
        };
        let root = NodeRuntime {
            stage: StageIdx(0),
            pool_id: 2,
            openings: gen_openings(),
        };
        let succ = |child: NodePos| NodeSuccessor {
            child,
            probability: 1.0,
        };
        let node_graph = NodeGraph::new(
            vec![NodeId(1), NodeId(2), NodeId(3), NodeId(7), NodeId(10)].into(),
            vec![leaf(3), leaf(3), fan(0), fan(1), root].into(),
            vec![
                Vec::new(),
                Vec::new(),
                vec![succ(NodePos(0))],
                vec![succ(NodePos(1))],
                vec![succ(NodePos(2)), succ(NodePos(3))],
            ]
            .into(),
            4,
            vec![StageIdx(1), StageIdx(1), StageIdx(0), StageIdx(2)],
        );
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = FutureCostFunction::new(
            node_graph.n_pools,
            state.n_state,
            1,
            10,
            &vec![0; node_graph.n_pools],
        );
        for pool in &mut fcf.pools[..3] {
            for iteration in 1..=u64::from(CUTS_PER_POOL) {
                pool.add_cut(NodeId(0), iteration, 0, 1.0, &[1.0]);
            }
        }

        let (tx, rx) = mpsc::channel::<TrainingEvent>();
        let mut config = make_config(1, 10, 1, n_stages);
        config.cut_management.budget = Some(CAP);
        config.events.event_sender = Some(tx);
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts =
            test_support::all_enabled_cut_state_layouts(&state, node_graph.n_pools);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph,
        );
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        session.prime_frozen_templates();
        session.run_cut_management(u64::from(CUTS_PER_POOL) + 1);

        let events: Vec<TrainingEvent> = rx.try_iter().collect();
        let pools = events
            .iter()
            .find_map(|event| match event {
                TrainingEvent::PolicyPoolSummary { pools, .. } => Some(pools),
                _ => None,
            })
            .expect("a cap is set, so the pools are reported");
        let owners: Vec<Option<i32>> = pools.iter().map(|counts| counts.node_id).collect();
        assert_eq!(owners, [Some(3), Some(7), Some(10), None]);
        let stage_ids: Vec<i32> = pools.iter().map(|counts| counts.stage_id).collect();
        assert_eq!(stage_ids, [1, 1, 0, 2]);
        let capped: Vec<Option<u32>> = pools.iter().map(|counts| counts.budget_evicted).collect();
        assert_eq!(
            capped,
            [
                Some(CUTS_PER_POOL - CAP),
                Some(CUTS_PER_POOL - CAP),
                None,
                None
            ],
            "the cap reaches the two fan pools, not the pools at their node positions"
        );
        let in_lp: Vec<Option<u32>> = pools.iter().map(|counts| counts.rows_in_lp).collect();
        assert_eq!(in_lp, [Some(CAP), Some(CAP), Some(CUTS_PER_POOL), Some(0)]);
    }

    fn gen_openings() -> NodeOpenings {
        NodeOpenings {
            source: OpeningSource::Generated,
            offset: 0,
            len: 1,
            q: 1.0,
        }
    }

    // ── seed_basis_store: each rank restores its own scenarios ─────────────

    /// The local rows of the store after seeding `loaded` on `comm`, with
    /// three forward passes on a two-stage chain: per node, each row's
    /// `cut_row_slots`, which the fixture sets to the basis's scenario.
    fn seeded_rows<C: Communicator>(comm: &C, loaded: &LoadedPolicy) -> Vec<Vec<Option<Vec<u32>>>> {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 3, 10);
        let config = make_config(3, 10, 1, n_stages);
        let mut solver = MockSolver::with_fixed(100.0);
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();

        session.seed_basis_store(loaded);

        (0..n_stages)
            .map(|node| {
                (0..session.basis_store.num_scenarios())
                    .map(|row| {
                        session
                            .basis_store
                            .get(row, NodePos(node))
                            .map(|basis| basis.cut_row_slots.clone())
                    })
                    .collect()
            })
            .collect()
    }

    /// Node 0 holds the bases of scenarios 0, 1 and 2, node 1 that of scenario
    /// 0 only (a source that ran one forward pass at it). Rank 0 owns scenarios
    /// 0 and 1, rank 1 scenario 2 and one padding row.
    #[test]
    fn seeding_gives_each_local_row_its_global_scenario_and_leaves_padding_empty() {
        let tagged = |node: i32, scenario: u32| {
            (
                scenario,
                CapturedBasis {
                    basis: Basis {
                        col_status: Vec::new(),
                        row_status: Vec::new(),
                    },
                    base_row_count: 0,
                    cut_row_slots: vec![scenario],
                    node_id: NodeId(node),
                },
            )
        };
        let loaded = LoadedPolicy {
            scenario_bases: vec![
                vec![tagged(0, 0), tagged(0, 1), tagged(0, 2)],
                vec![tagged(1, 0)],
            ],
            missing_scenario_basis: MissingScenarioBasis::NodeLowestScenario,
            ..LoadedPolicy::default()
        };

        assert_eq!(
            seeded_rows(&RankStub::of_two(0), &loaded),
            [
                vec![Some(vec![0]), Some(vec![1])],
                vec![Some(vec![0]), Some(vec![0])],
            ]
        );
        assert_eq!(
            seeded_rows(&RankStub::of_two(1), &loaded),
            [vec![Some(vec![2]), None], vec![Some(vec![0]), None]]
        );
        assert_eq!(
            seeded_rows(&RankStub::of_two(1), &LoadedPolicy::default()),
            [vec![None, None], vec![None, None]],
            "a fresh start seeds nothing"
        );
    }

    // ── finalize: every rank leaves a failed gather together ───────────────

    /// One rank of a two-rank world that records the collectives it issues.
    /// `allgatherv` writes this rank's segment only; with `corrupt_payload` it
    /// then corrupts the format tag of node 0's `i32` payload, which rank 0
    /// cannot decode. The gather-status `allreduce` reads 1 from the peer when
    /// `peer_fails_the_gather`. `broadcast` leaves the buffer as it is.
    struct RecordingRank {
        rank: usize,
        corrupt_payload: bool,
        peer_fails_the_gather: bool,
        log: std::sync::Mutex<Vec<&'static str>>,
    }

    impl RecordingRank {
        fn new(rank: usize, corrupt_payload: bool, peer_fails_the_gather: bool) -> Self {
            Self {
                rank,
                corrupt_payload,
                peer_fails_the_gather,
                log: std::sync::Mutex::new(Vec::new()),
            }
        }

        /// Records `op` and returns how many calls of it came before.
        fn record(&self, op: &'static str) -> usize {
            let mut log = self.log.lock().unwrap();
            let before = log.iter().filter(|&&logged| logged == op).count();
            log.push(op);
            before
        }

        fn issued(&self) -> Vec<&'static str> {
            self.log.lock().unwrap().clone()
        }
    }

    impl Communicator for RecordingRank {
        fn allgatherv<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            _counts: &[usize],
            displs: &[usize],
        ) -> Result<(), CommError> {
            use std::any::Any;
            let nth = self.record("allgatherv");
            let start = displs[self.rank];
            recv[start..start + send.len()].clone_from_slice(send);
            if self.corrupt_payload && nth == 1 {
                let tag: &mut dyn Any = &mut recv[start + 1];
                *tag.downcast_mut::<i32>().unwrap() += 1;
            }
            Ok(())
        }

        fn allreduce<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            _op: ReduceOp,
        ) -> Result<(), CommError> {
            use std::any::Any;
            let nth = self.record("allreduce");
            recv.clone_from_slice(send);
            if self.peer_fails_the_gather && nth == 1 {
                let flag: &mut dyn Any = &mut recv[0];
                *flag.downcast_mut::<i32>().unwrap() = 1;
            }
            Ok(())
        }

        fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
            self.record("broadcast");
            Ok(())
        }

        fn barrier(&self) -> Result<(), CommError> {
            Ok(())
        }

        fn rank(&self) -> usize {
            self.rank
        }

        fn size(&self) -> usize {
            2
        }

        fn abort(&self, error_code: i32) -> ! {
            std::process::exit(error_code)
        }
    }

    /// `finalize` on one rank of a two-rank world over a two-stage chain with
    /// three forward passes, the rank's first row holding a basis at node 0.
    fn finalize_on(comm: &RecordingRank) -> Result<crate::TrainingOutcome, SddpError> {
        let n_stages = 2;
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = make_fcf(n_stages, state.n_state, 3, 10);
        let config = make_config(3, 10, 1, n_stages);
        let mut solver = MockSolver::with_fixed(100.0);
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts = test_support::all_enabled_cut_state_layouts(&state, n_stages);
        let node_graph_fixture = test_support::chain_node_graph(&stochastic);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph_fixture,
        );
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();
        *session.basis_store.get_mut(0, NodePos(0)) = Some(CapturedBasis {
            basis: Basis {
                col_status: Vec::new(),
                row_status: Vec::new(),
            },
            base_row_count: 0,
            cut_row_slots: Vec::new(),
            node_id: NodeId(0),
        });

        session.finalize()
    }

    /// Per node, one `allgatherv` of the payload lengths and one of the payloads.
    const GATHERS_OF_TWO_NODES: usize = 4;

    #[test]
    fn a_gather_failure_on_rank_zero_does_not_leave_a_peer_in_the_broadcast() {
        let root = RecordingRank::new(0, true, false);
        let peer = RecordingRank::new(1, false, true);

        let root_error = finalize_on(&root).expect_err("rank 0 cannot decode its own segment");
        let peer_error = finalize_on(&peer).expect_err("the peer learns that rank 0 failed");

        assert!(
            matches!(&root_error, SddpError::Validation(msg) if msg.contains("unsupported wire version")),
            "{root_error:?}"
        );
        assert!(
            matches!(&peer_error, SddpError::Communication(_)),
            "{peer_error:?}"
        );
        let mut expected = vec!["allreduce"];
        expected.extend(["allgatherv"; GATHERS_OF_TWO_NODES]);
        expected.push("allreduce");
        assert_eq!(root.issued(), expected, "neither rank enters the broadcast");
        assert_eq!(peer.issued(), expected);
    }

    #[test]
    fn a_clean_finalize_broadcasts_the_basis_cache_after_agreeing_on_the_gather() {
        let root = RecordingRank::new(0, false, false);

        assert!(finalize_on(&root).is_ok());

        let mut expected = vec!["allreduce"];
        expected.extend(["allgatherv"; GATHERS_OF_TWO_NODES]);
        expected.push("allreduce");
        expected.extend(["broadcast"; 2]);
        assert_eq!(root.issued(), expected);
    }

    // ── TrainingSession::new: enumerated world >= 2 interior-branching guard ─

    /// Root branches into two non-leaf nodes at stage 1, each fanning into
    /// its own leaf at stage 2 — node 1 (and node 2) sit on only one of the
    /// two root→leaf paths, never on both.
    fn interior_branching_node_graph() -> NodeGraph {
        let leaf = |pool_id| NodeRuntime {
            stage: StageIdx(2),
            pool_id,
            openings: gen_openings(),
        };
        let branch = |pool_id| NodeRuntime {
            stage: StageIdx(1),
            pool_id,
            openings: gen_openings(),
        };
        let root = NodeRuntime {
            stage: StageIdx(0),
            pool_id: 0,
            openings: gen_openings(),
        };
        NodeGraph::new(
            vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3), NodeId(4)].into(),
            vec![root, branch(1), branch(2), leaf(3), leaf(3)].into(),
            vec![
                vec![
                    NodeSuccessor {
                        child: NodePos(1),
                        probability: 0.5,
                    },
                    NodeSuccessor {
                        child: NodePos(2),
                        probability: 0.5,
                    },
                ],
                vec![NodeSuccessor {
                    child: NodePos(3),
                    probability: 1.0,
                }],
                vec![NodeSuccessor {
                    child: NodePos(4),
                    probability: 1.0,
                }],
                Vec::new(),
                Vec::new(),
            ]
            .into(),
            4,
            vec![StageIdx(0), StageIdx(1), StageIdx(1), StageIdx(2)],
        )
    }

    /// Root → trunk → three leaves: every non-leaf node (root, trunk) lies on
    /// every root→leaf path — the deterministic-trunk + terminal-fan shape.
    fn trunk_terminal_fan_node_graph() -> NodeGraph {
        let leaf = || NodeRuntime {
            stage: StageIdx(2),
            pool_id: 2,
            openings: gen_openings(),
        };
        let trunk = NodeRuntime {
            stage: StageIdx(1),
            pool_id: 1,
            openings: gen_openings(),
        };
        let root = NodeRuntime {
            stage: StageIdx(0),
            pool_id: 0,
            openings: gen_openings(),
        };
        let succ = |child: NodePos| NodeSuccessor {
            child,
            probability: 1.0 / 3.0,
        };
        NodeGraph::new(
            vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3), NodeId(4)].into(),
            vec![root, trunk, leaf(), leaf(), leaf()].into(),
            vec![
                vec![NodeSuccessor {
                    child: NodePos(1),
                    probability: 1.0,
                }],
                vec![succ(NodePos(2)), succ(NodePos(3)), succ(NodePos(4))],
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ]
            .into(),
            3,
            vec![StageIdx(0), StageIdx(1), StageIdx(2)],
        )
    }

    /// World >= 2 enumerated training over an interior-branching graph is a
    /// named `SddpError::Validation`, never a panic and never a silent
    /// rank-shape-dependent wrong cut.
    #[test]
    fn training_session_new_rejects_interior_branching_enumerated_at_world_ge_2() {
        let n_stages = 3;
        let node_graph = interior_branching_node_graph();
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = FutureCostFunction::new(
            node_graph.n_pools,
            state.n_state,
            1,
            10,
            &vec![0; node_graph.n_pools],
        );
        let mut config = make_config(1, 10, 1, n_stages);
        config.loop_config.training_enumerated = true;
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = RankStub::of_two(0);
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts =
            test_support::all_enabled_cut_state_layouts(&state, node_graph.n_pools);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph,
        );

        // `TrainingSession` carries no `Debug` impl, so `.err().expect(..)`
        // (never `.expect_err(..)`, which requires `Debug` on the `Ok` side).
        let err = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .err()
        .expect(
            "interior branching under enumerated at world >= 2 must be rejected, not \
             silently wrong",
        );

        match err {
            SddpError::Validation(msg) => {
                assert!(
                    msg.contains("interior branching"),
                    "message must name the interior-branching condition: {msg}"
                );
                assert!(
                    msg.contains(&format!("node {}", NodeId(1))),
                    "message must name the offending node: {msg}"
                );
            }
            other => panic!("expected SddpError::Validation, got {other:?}"),
        }
    }

    /// The same interior-branching graph at world = 1 is always sound (a
    /// single rank holds every node's state), so `TrainingSession::new`
    /// succeeds.
    #[test]
    fn training_session_new_accepts_interior_branching_enumerated_at_world_1() {
        let n_stages = 3;
        let node_graph = interior_branching_node_graph();
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = FutureCostFunction::new(
            node_graph.n_pools,
            state.n_state,
            1,
            10,
            &vec![0; node_graph.n_pools],
        );
        let mut config = make_config(1, 10, 1, n_stages);
        config.loop_config.training_enumerated = true;
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = StubComm;
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts =
            test_support::all_enabled_cut_state_layouts(&state, node_graph.n_pools);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph,
        );

        let _session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .expect("world = 1 is always sound, even with interior branching");
    }

    /// The deterministic-trunk + terminal-fan shape at world >= 2 does NOT
    /// trip the guard — the DECOMP shape stays live.
    #[test]
    fn training_session_new_accepts_trunk_terminal_fan_enumerated_at_world_ge_2() {
        let n_stages = 3;
        let node_graph = trunk_terminal_fan_node_graph();
        let state = test_support::state_layout(1, 0);
        let templates = vec![minimal_template(); n_stages];
        let initial_state = vec![0.0_f64; state.n_state];
        let stochastic = make_stochastic_context(n_stages, 1);
        let stages = make_stages(n_stages);
        let horizon = HorizonMode::Finite {
            num_stages: n_stages,
        };
        let mut fcf = FutureCostFunction::new(
            node_graph.n_pools,
            state.n_state,
            1,
            10,
            &vec![0; node_graph.n_pools],
        );
        let mut config = make_config(1, 10, 1, n_stages);
        config.loop_config.training_enumerated = true;
        let mut solver = MockSolver::with_fixed(100.0);
        let comm = RankStub::of_two(0);
        let block_counts = vec![1usize; n_stages];
        let state_boxes = permissive_state_boxes(state.n_state, n_stages);
        let geometry = equipment_free_geometry(&block_counts);
        let fixture = make_stage_ctx(&templates, &geometry, &state_boxes);
        let stage_ctx = fixture.ctx();
        let study_dims = test_support::study_dims();
        let cut_state_layouts =
            test_support::all_enabled_cut_state_layouts(&state, node_graph.n_pools);
        let training_ctx = make_training_ctx(
            &horizon,
            &study_dims,
            &state,
            &cut_state_layouts,
            &stochastic,
            &initial_state,
            &stages,
            &node_graph,
        );

        let _session = TrainingSession::new(
            &mut solver,
            config,
            &mut fcf,
            &stage_ctx,
            &training_ctx,
            &comm,
            || Ok(MockSolver::with_fixed(100.0)),
            Vec::new(),
            SolverProfiles::default(),
        )
        .expect("a deterministic trunk + terminal fan stays sound at world >= 2");
    }

    #[test]
    fn the_bracket_slab_grows_only_when_the_templates_are_frozen() {
        let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 4);
        let stage_ctx = setup.inputs.stage_ctx();
        let training_ctx = setup.inputs.training_ctx();
        let n_stages = training_ctx.horizon.num_stages();
        let node_graph = training_ctx.node_graph;
        let root = node_graph.frontier_node(StageIdx(0)).unwrap();
        let root_node_id = node_graph.node_ids[root];
        let read_node = node_graph.frontier_node(StageIdx(1)).unwrap();
        let read_node_id = node_graph.node_ids[read_node];
        assert!(
            training_ctx.cut_state_layouts[node_graph.nodes[read_node].pool_id].has_lag_slots(),
            "the stage-1 pool has no lag slots, so its cut rows carry no bracket"
        );
        let config = make_config(setup.loop_params.forward_passes, 4, 4, n_stages);
        let mut solver = ActiveSolver::new().unwrap();
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut setup.fcf,
            &stage_ctx,
            &training_ctx,
            &StubComm,
            ActiveSolver::new,
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();
        session.prime_frozen_templates();

        let allocations = |records: &[TrajectoryRecord]| -> Vec<(usize, usize)> {
            records
                .iter()
                .map(|record| record.frozen_brackets.allocation())
                .collect()
        };
        let assert_unmoved = |iteration: u64,
                              phase: &str,
                              before: &[(usize, usize)],
                              records: &[TrajectoryRecord]| {
            let after = allocations(records);
            if let Some(i) = before.iter().zip(&after).position(|(b, a)| b != a) {
                panic!(
                    "iteration {iteration}: the {phase} phase moved the slab of record {i} \
                     from {:?} to {:?}",
                    before[i], after[i]
                );
            }
        };

        let mut freeze_moved_a_capacity = false;
        for iteration in 1..=4_u64 {
            let before = allocations(&session.scratch.records);
            let read_rows =
                session.scratch.freeze_row_batches[node_graph.nodes[read_node].pool_id].num_rows;
            let root_rows =
                session.scratch.freeze_row_batches[node_graph.nodes[root].pool_id].num_rows;
            let _ = session.run_forward_phase(iteration).unwrap();
            assert_unmoved(iteration, "forward", &before, &session.scratch.records);
            if iteration >= 2 {
                for (pass, record) in session
                    .scratch
                    .records
                    .iter()
                    .skip(1)
                    .step_by(n_stages)
                    .enumerate()
                {
                    let brackets = record
                        .frozen_brackets
                        .read(iteration, read_node_id, read_rows);
                    assert!(
                        brackets.is_some_and(|b| !b.is_empty()),
                        "iteration {iteration}: the forward wrote no stage-1 bracket on pass {pass}"
                    );
                }
            }
            for record in session.scratch.records.iter().step_by(n_stages) {
                assert_eq!(
                    record.frozen_brackets.allocation().1,
                    0,
                    "iteration {iteration}: a stage-0 slab holds capacity"
                );
                assert!(
                    record
                        .frozen_brackets
                        .read(iteration, root_node_id, root_rows)
                        .is_none(),
                    "iteration {iteration}: the forward wrote a stage-0 bracket"
                );
            }

            let _ = session.run_backward_phase(iteration).unwrap();
            assert_unmoved(iteration, "backward", &before, &session.scratch.records);

            session.run_cut_management(iteration);
            freeze_moved_a_capacity |= before
                .iter()
                .zip(allocations(&session.scratch.records))
                .any(|(b, a)| b.1 != a.1);

            session.prepare_next_iteration().unwrap();
        }
        assert!(
            freeze_moved_a_capacity,
            "no cut management moved a slab capacity, so the snapshots compare nothing the freeze moves"
        );
    }

    fn vec_allocation<T>(vec: &Vec<T>) -> (usize, usize) {
        (vec.as_ptr().addr(), vec.capacity())
    }

    fn statistics_buffer_allocations(
        session: &TrainingSession<'_, ActiveSolver, StubComm>,
    ) -> Vec<(String, (usize, usize))> {
        let mut records = Vec::new();
        let mut record =
            |name: String, allocation: (usize, usize)| records.push((name, allocation));
        for (w, ws) in session.fwd_pool.workspaces.iter().enumerate() {
            let accum = &ws.backward_accum;
            record(
                format!("worker {w} per_opening_stats"),
                vec_allocation(&accum.per_opening_stats),
            );
            for (k, slot) in accum.per_opening_stats.iter().enumerate() {
                record(
                    format!("worker {w} per_opening_stats[{k}] histogram"),
                    vec_allocation(&slot.retry_level_histogram),
                );
            }
            record(
                format!("worker {w} opening_delta_buf histogram"),
                vec_allocation(&accum.opening_delta_buf.retry_level_histogram),
            );
            record(
                format!("worker {w} stats_before_buf histogram"),
                vec_allocation(&accum.stats_before_buf.retry_level_histogram),
            );
            record(
                format!("worker {w} stats_after_buf histogram"),
                vec_allocation(&accum.stats_after_buf.retry_level_histogram),
            );
            let forward = &ws.forward_stats;
            record(
                format!("worker {w} forward_stats before histogram"),
                vec_allocation(&forward.before.retry_level_histogram),
            );
            record(
                format!("worker {w} forward_stats after histogram"),
                vec_allocation(&forward.after.retry_level_histogram),
            );
            record(
                format!("worker {w} forward_stats delta histogram"),
                vec_allocation(&forward.delta.retry_level_histogram),
            );
        }
        let state = &session.bwd_state;
        record(
            "worker_stats_before".to_string(),
            vec_allocation(&state.worker_stats_before),
        );
        for (w, stats) in state.worker_stats_before.iter().enumerate() {
            record(
                format!("worker_stats_before[{w}] histogram"),
                vec_allocation(&stats.retry_level_histogram),
            );
        }
        record(
            "worker_stats_after".to_string(),
            vec_allocation(&state.worker_stats_after),
        );
        for (w, stats) in state.worker_stats_after.iter().enumerate() {
            record(
                format!("worker_stats_after[{w}] histogram"),
                vec_allocation(&stats.retry_level_histogram),
            );
        }
        record(
            "worker_deltas".to_string(),
            vec_allocation(&state.worker_deltas),
        );
        for (w, delta) in state.worker_deltas.iter().enumerate() {
            record(
                format!("worker_deltas[{w}] histogram"),
                vec_allocation(&delta.retry_level_histogram),
            );
        }
        for (i, slot) in state.stage_worker_stats_buf.as_slice().iter().enumerate() {
            record(
                format!("stage_worker_stats_buf[{i}] histogram"),
                vec_allocation(&slot.retry_level_histogram),
            );
        }
        records
    }

    #[test]
    fn a_warm_backward_phase_reuses_its_solver_statistics_buffers() {
        for backward_scheduler in [
            BackwardScheduler::ByScenario {},
            BackwardScheduler::ByNode { block_size: None },
        ] {
            let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 4);
            let stage_ctx = setup.inputs.stage_ctx();
            let training_ctx = setup.inputs.training_ctx();
            let n_stages = training_ctx.horizon.num_stages();
            let mut config = make_config(setup.loop_params.forward_passes, 4, 4, n_stages);
            config.loop_config.n_fwd_threads = 2;
            let mut solver = ActiveSolver::new().unwrap();
            let mut session = TrainingSession::new(
                &mut solver,
                config,
                &mut setup.fcf,
                &stage_ctx,
                &training_ctx,
                &StubComm,
                ActiveSolver::new,
                Vec::new(),
                SolverProfiles {
                    backward_scheduler,
                    ..SolverProfiles::default()
                },
            )
            .unwrap();
            session.prime_frozen_templates();
            let _ = session.run_iteration(1).unwrap();
            let _ = session.run_forward_phase(2).unwrap();

            let before = statistics_buffer_allocations(&session);
            let _ = session.run_backward_phase(2).unwrap();
            let after = statistics_buffer_allocations(&session);

            assert_eq!(
                before.len(),
                after.len(),
                "{backward_scheduler:?}: the backward phase changed the number of statistics buffers"
            );
            if let Some(((name, was), (_, now))) =
                before.iter().zip(&after).find(|(b, a)| b.1 != a.1)
            {
                panic!(
                    "{backward_scheduler:?}: the backward phase moved {name} from {was:?} to {now:?}"
                );
            }
            assert!(
                !cfg!(feature = "highs")
                    || before
                        .iter()
                        .any(|(name, (_, capacity))| name.ends_with("histogram") && *capacity > 0),
                "{backward_scheduler:?}: no statistics histogram holds capacity, so the snapshots compare nothing"
            );
        }
    }

    #[test]
    fn a_warm_forward_phase_reuses_its_solver_statistics_buffers() {
        let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 4);
        let stage_ctx = setup.inputs.stage_ctx();
        let training_ctx = setup.inputs.training_ctx();
        let n_stages = training_ctx.horizon.num_stages();
        let mut config = make_config(setup.loop_params.forward_passes, 4, 4, n_stages);
        config.loop_config.n_fwd_threads = 2;
        let mut solver = ActiveSolver::new().unwrap();
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut setup.fcf,
            &stage_ctx,
            &training_ctx,
            &StubComm,
            ActiveSolver::new,
            Vec::new(),
            SolverProfiles::default(),
        )
        .unwrap();
        session.prime_frozen_templates();
        let _ = session.run_iteration(1).unwrap();

        let before = statistics_buffer_allocations(&session);
        let _ = session.run_forward_phase(2).unwrap();
        let after = statistics_buffer_allocations(&session);

        assert_eq!(
            before.len(),
            after.len(),
            "the forward phase changed the number of statistics buffers"
        );
        if let Some(((name, was), (_, now))) = before.iter().zip(&after).find(|(b, a)| b.1 != a.1) {
            panic!("the forward phase moved {name} from {was:?} to {now:?}");
        }
        assert!(
            !cfg!(feature = "highs")
                || before
                    .iter()
                    .any(|(name, (_, capacity))| name.contains("forward_stats")
                        && name.ends_with("histogram")
                        && *capacity > 0),
            "no forward statistics histogram holds capacity, so the snapshots compare nothing"
        );
    }

    #[test]
    fn the_backward_stage_statistics_and_the_log_keep_their_buffers() {
        for backward_scheduler in [
            BackwardScheduler::ByScenario {},
            BackwardScheduler::ByNode { block_size: None },
        ] {
            let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 4);
            let stage_ctx = setup.inputs.stage_ctx();
            let training_ctx = setup.inputs.training_ctx();
            let n_stages = training_ctx.horizon.num_stages();
            let mut config = make_config(setup.loop_params.forward_passes, 4, 4, n_stages);
            config.loop_config.n_fwd_threads = 2;
            let mut solver = ActiveSolver::new().unwrap();
            let mut session = TrainingSession::new(
                &mut solver,
                config,
                &mut setup.fcf,
                &stage_ctx,
                &training_ctx,
                &StubComm,
                ActiveSolver::new,
                Vec::new(),
                SolverProfiles {
                    backward_scheduler,
                    ..SolverProfiles::default()
                },
            )
            .unwrap();
            session.prime_frozen_templates();

            let allocations = |session: &TrainingSession<'_, ActiveSolver, StubComm>| {
                [
                    (
                        "stage_stats_entries",
                        vec_allocation(&session.bwd_state.stage_stats_entries),
                    ),
                    (
                        "stage_stats_spans",
                        vec_allocation(&session.bwd_state.stage_stats_spans),
                    ),
                    (
                        "solver_stats_log",
                        vec_allocation(&session.results.solver_stats_log),
                    ),
                ]
            };
            let reserved = allocations(&session);
            let _ = session.run_iteration(1).unwrap();
            let mut first_log_capacity = None;
            for iteration in 2..=5_u64 {
                let _ = session.run_forward_phase(iteration).unwrap();
                let before = allocations(&session);
                first_log_capacity.get_or_insert(before[2].1.1);
                let log_len = session.results.solver_stats_log.len();

                let _ = session.run_backward_phase(iteration).unwrap();
                let after = allocations(&session);

                if let Some(((name, was), (_, now))) =
                    before.iter().zip(&after).find(|(b, a)| b.1 != a.1)
                {
                    panic!(
                        "{backward_scheduler:?} iteration {iteration}: the backward phase moved {name} from {was:?} to {now:?}"
                    );
                }
                assert!(
                    session.results.solver_stats_log.len() > log_len,
                    "{backward_scheduler:?} iteration {iteration}: the backward phase logged nothing"
                );

                session.run_cut_management(iteration);
                session.prepare_next_iteration().unwrap();
            }
            assert_eq!(
                allocations(&session)[..2],
                reserved[..2],
                "{backward_scheduler:?}: the stage statistics buffers left their reserved allocation"
            );
            assert!(
                first_log_capacity.is_some_and(|c| session.results.solver_stats_log.len() > c),
                "{backward_scheduler:?}: the log never outgrew its first capacity, so no boundary reserve was exercised"
            );
        }
    }

    fn fan_out_container_allocations(
        session: &TrainingSession<'_, ActiveSolver, StubComm>,
    ) -> Vec<(String, (usize, usize))> {
        let mut records = vec![
            (
                "worker_basis_slices".to_string(),
                vec_allocation(&session.bwd_state.worker_basis_slices),
            ),
            (
                "staged_cuts_buf".to_string(),
                vec_allocation(&session.bwd_state.staged_cuts_buf),
            ),
        ];
        for (w, ws) in session.fwd_pool.workspaces.iter().enumerate() {
            records.push((
                format!("worker {w} staged_cuts_buf"),
                vec_allocation(&ws.backward_accum.staged_cuts_buf),
            ));
        }
        records
    }

    #[test]
    fn the_backward_worker_fan_out_reuses_its_containers() {
        for backward_scheduler in [
            BackwardScheduler::ByScenario {},
            BackwardScheduler::ByNode { block_size: None },
        ] {
            let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 4);
            let stage_ctx = setup.inputs.stage_ctx();
            let training_ctx = setup.inputs.training_ctx();
            let n_stages = training_ctx.horizon.num_stages();
            let mut config = make_config(setup.loop_params.forward_passes, 4, 4, n_stages);
            config.loop_config.n_fwd_threads = 2;
            let mut solver = ActiveSolver::new().unwrap();
            let mut session = TrainingSession::new(
                &mut solver,
                config,
                &mut setup.fcf,
                &stage_ctx,
                &training_ctx,
                &StubComm,
                ActiveSolver::new,
                Vec::new(),
                SolverProfiles {
                    backward_scheduler,
                    ..SolverProfiles::default()
                },
            )
            .unwrap();
            session.prime_frozen_templates();
            let sized_at_construction = fan_out_container_allocations(&session)[..2].to_vec();
            let _ = session.run_iteration(1).unwrap();
            assert_eq!(
                fan_out_container_allocations(&session)[..2],
                sized_at_construction,
                "{backward_scheduler:?}: the first iteration moved a container sized at construction"
            );
            let _ = session.run_forward_phase(2).unwrap();

            let before = fan_out_container_allocations(&session);
            let _ = session.run_backward_phase(2).unwrap();
            let after = fan_out_container_allocations(&session);

            assert_eq!(
                before.len(),
                after.len(),
                "{backward_scheduler:?}: the backward phase changed the number of containers"
            );
            if let Some(((name, was), (_, now))) =
                before.iter().zip(&after).find(|(b, a)| b.1 != a.1)
            {
                panic!(
                    "{backward_scheduler:?}: the backward phase moved {name} from {was:?} to {now:?}"
                );
            }
            if matches!(backward_scheduler, BackwardScheduler::ByScenario {}) {
                let (_, (_, slice_capacity)) = before[0];
                let (_, (_, staged_capacity)) = before[1];
                assert!(
                    slice_capacity >= 2 && staged_capacity > 0,
                    "{backward_scheduler:?}: the slice scratch holds {slice_capacity} and the staged cuts {staged_capacity}, so the snapshots compare nothing"
                );
            }
        }
    }

    fn cut_count_buffer_allocations(
        session: &TrainingSession<'_, ActiveSolver, StubComm>,
    ) -> Vec<(String, (usize, usize))> {
        let store = &session.basis_store;
        let mut records = Vec::new();
        for scenario in 0..store.num_scenarios() {
            for node in 0..store.num_nodes() {
                if let Some(captured) = store.get(scenario, NodePos(node)) {
                    records.push((
                        format!("scenario {scenario} node {node} cut_row_slots"),
                        vec_allocation(&captured.cut_row_slots),
                    ));
                    records.push((
                        format!("scenario {scenario} node {node} row_status"),
                        vec_allocation(&captured.basis.row_status),
                    ));
                }
            }
        }
        records.push((
            "successor_active_slots_buf".to_string(),
            vec_allocation(&session.bwd_state.successor_active_slots_buf),
        ));
        records
    }

    fn cut_count_buffer_lengths(
        session: &TrainingSession<'_, ActiveSolver, StubComm>,
    ) -> Vec<usize> {
        let store = &session.basis_store;
        let mut lengths: Vec<usize> = (0..store.num_scenarios())
            .flat_map(|scenario| (0..store.num_nodes()).map(move |node| (scenario, node)))
            .filter_map(|(scenario, node)| store.get(scenario, NodePos(node)))
            .flat_map(|captured| {
                [
                    captured.cut_row_slots.len(),
                    captured.basis.row_status.len(),
                ]
            })
            .collect();
        lengths.push(session.bwd_state.successor_active_slots_buf.len());
        lengths
    }

    #[test]
    fn the_cut_count_buffers_keep_their_capacity_as_the_pool_grows() {
        let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 6);
        let stage_ctx = setup.inputs.stage_ctx();
        let training_ctx = setup.inputs.training_ctx();
        let n_stages = training_ctx.horizon.num_stages();
        let mut config = make_config(setup.loop_params.forward_passes, 6, 6, n_stages);
        config.loop_config.n_fwd_threads = 2;
        let mut solver = ActiveSolver::new().unwrap();
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut setup.fcf,
            &stage_ctx,
            &training_ctx,
            &StubComm,
            ActiveSolver::new,
            Vec::new(),
            SolverProfiles {
                backward_scheduler: BackwardScheduler::ByScenario {},
                ..SolverProfiles::default()
            },
        )
        .unwrap();
        session.prime_frozen_templates();
        let _ = session.run_iteration(1).unwrap();

        let mut first_capacities = Vec::new();
        for iteration in 2..=6_u64 {
            let _ = session.run_forward_phase(iteration).unwrap();
            let before = cut_count_buffer_allocations(&session);
            if iteration == 2 {
                first_capacities = before
                    .iter()
                    .filter(|(name, _)| name.ends_with("cut_row_slots"))
                    .map(|(_, (_, capacity))| *capacity)
                    .collect();
            }

            let _ = session.run_backward_phase(iteration).unwrap();
            let after = cut_count_buffer_allocations(&session);

            assert_eq!(
                before.len(),
                after.len(),
                "iteration {iteration}: the backward phase created a basis"
            );
            if let Some(((name, was), (_, now))) =
                before.iter().zip(&after).find(|(b, a)| b.1 != a.1)
            {
                panic!(
                    "iteration {iteration}: the backward phase moved {name} from {was:?} to {now:?}"
                );
            }

            session.run_cut_management(iteration);
            let lengths = cut_count_buffer_lengths(&session);
            session.prepare_next_iteration().unwrap();
            assert_eq!(
                cut_count_buffer_lengths(&session),
                lengths,
                "iteration {iteration}: the boundary reserves changed a length"
            );
        }

        let final_cut_rows = cut_count_buffer_lengths(&session);
        assert!(
            first_capacities
                .iter()
                .zip(final_cut_rows.iter().step_by(2))
                .any(|(capacity, len)| len > capacity),
            "no basis outgrew its first cut-row capacity, so the pin never crossed a doubling"
        );
    }

    fn stage_noise_capacities(session: &TrainingSession<'_, ActiveSolver, StubComm>) -> [usize; 4] {
        session
            .bwd_state
            .stage_noise()
            .buffer_identity()
            .map(|(_, capacity)| capacity)
    }

    #[test]
    fn lognormal_lag_study_reserves_no_stage_noise_table() {
        {
            let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 6);
            let stage_ctx = setup.inputs.stage_ctx();
            let training_ctx = setup.inputs.training_ctx();
            let n_stages = training_ctx.horizon.num_stages();
            let config = make_config(setup.loop_params.forward_passes, 6, 6, n_stages);
            let mut solver = ActiveSolver::new().unwrap();
            let session = TrainingSession::new(
                &mut solver,
                config,
                &mut setup.fcf,
                &stage_ctx,
                &training_ctx,
                &StubComm,
                ActiveSolver::new,
                Vec::new(),
                SolverProfiles {
                    backward_scheduler: BackwardScheduler::ByScenario {},
                    ..SolverProfiles::default()
                },
            )
            .unwrap();
            assert!(
                stage_noise_capacities(&session).iter().any(|&c| c > 0),
                "normal: the session reserved no stage noise table"
            );
        }

        let mut setup = dual_folding_setup(LagFold::Unfolded, 2, 6);
        let stage_ctx = setup.inputs.stage_ctx();
        let training_ctx = TrainingContext {
            inflow_residual: InflowResidualDistribution::Lognormal3p,
            ..setup.inputs.training_ctx()
        };
        let n_stages = training_ctx.horizon.num_stages();
        let config = make_config(setup.loop_params.forward_passes, 6, 6, n_stages);
        let mut solver = ActiveSolver::new().unwrap();
        let mut session = TrainingSession::new(
            &mut solver,
            config,
            &mut setup.fcf,
            &stage_ctx,
            &training_ctx,
            &StubComm,
            ActiveSolver::new,
            Vec::new(),
            SolverProfiles {
                backward_scheduler: BackwardScheduler::ByScenario {},
                ..SolverProfiles::default()
            },
        )
        .unwrap();
        assert_eq!(
            stage_noise_capacities(&session),
            [0; 4],
            "lognormal: construction reserved a stage noise table"
        );
        session.prime_frozen_templates();
        let _ = session.run_iteration(1).unwrap();
        assert_eq!(
            stage_noise_capacities(&session),
            [0; 4],
            "lognormal: the boundary reserve grew a stage noise table"
        );
    }
}
