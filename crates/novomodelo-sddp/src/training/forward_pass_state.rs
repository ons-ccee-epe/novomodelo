//! Forward pass state management and entry point.
//!
//! [`ForwardPassState`] owns pre-allocated scratch buffers reused each iteration.
//! [`ForwardPassInputs`] bundles per-call borrowed inputs (no allocation on hot path).

use std::sync::mpsc::Sender;
use std::time::Instant;

use novomodelo_core::{TrainingEvent, WorkerPhaseTimings, WorkerTimingPhase};
use novomodelo_solver::{ActiveProfile, SolverInterface, SolverStatistics, StageTemplate};
use novomodelo_stochastic::context::ClassSchemes;
#[cfg(test)]
use novomodelo_stochastic::select_transition_child;
use novomodelo_stochastic::{
    ClassDraws, ClassSampleRequest, ForwardNoiseTables, ForwardSampler, ForwardSamplerConfig,
    build_forward_sampler,
};
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefMutIterator, ParallelIterator,
};

#[cfg(test)]
use crate::setup::node_graph::NodeId;
use crate::training_session::iteration_scratch::IterationScratch;
use crate::training_session::rank_distribution::RankDistribution;
use crate::training_session::runtime::RuntimeHandles;
use crate::workspace::WorkspacePool;
use crate::{
    context::{SampleDraw, StageContext, TrainingContext},
    cut::FutureCostFunction,
    dcs::DcsParams,
    error::SddpError,
    forward::{
        EnumeratedForwardResult, EnumeratedForwardScratch, EnumeratedParams, ForwardRecording,
        ForwardResult, StageKey, run_enumerated_forward, run_forward_stage,
        run_forward_stage_recorded,
    },
    noise::AccumSnapshot,
    setup::node_graph::{EnumeratedPlan, NodePos, StageIdx, Traversal, advance_sampled_node},
    simulation::{
        pipeline::{SimLookups, SimStageIds},
        types::SimulationStageResult,
    },
    solve::node_solve::StageRecording,
    solver_phase::Phase,
    solver_stats::SolverStatsDelta,
    trajectory::TrajectoryRecord,
    workspace::{BasisStore, BasisStoreSliceMut, SolverWorkspace, workspace::recycle},
};

/// Per-iteration argument bundle for [`ForwardPassState::run`].
///
/// Groups all borrowed inputs that vary between calls: solver workspaces,
/// basis store, stage context, records, and the per-iteration batch scalars.
/// Owned scratch buffers live on [`ForwardPassState`] and are not repeated here.
pub(crate) struct ForwardPassInputs<'a, S: SolverInterface + Send> {
    /// Solver workspaces (one per rayon worker thread).
    pub workspaces: &'a mut [SolverWorkspace<S>],
    /// Basis warm-start store (one slot per `(scenario, stage)` pair).
    pub basis_store: &'a mut BasisStore,
    /// Stage-level LP context (templates, row counts, noise scales).
    pub ctx: &'a StageContext<'a>,
    /// Frozen LP templates including pre-appended prior-iteration cuts.
    pub frozen: &'a [StageTemplate],
    /// Future-cost function — read-only for the forward pass.
    pub fcf: &'a FutureCostFunction,
    /// Study-level training context (horizon, indexer, stochastic model).
    pub training_ctx: &'a TrainingContext<'a>,
    /// Trajectory output records; pre-allocated by the caller.
    ///
    /// Length must equal `local_forward_passes * num_stages`.
    pub records: &'a mut [TrajectoryRecord],

    // ── Per-iteration batch scalars ──────
    /// Number of forward-pass scenarios assigned to this rank.
    pub local_forward_passes: usize,
    /// Total forward passes across all MPI ranks.
    pub total_forward_passes: usize,
    /// Current training iteration index (1-based).
    pub iteration: u64,
    /// Global index of this rank's first forward pass for seed derivation.
    pub fwd_offset: usize,
    /// Optional channel for emitting [`TrainingEvent::WorkerTiming`] events.
    pub event_sender: Option<&'a Sender<TrainingEvent>>,
    /// Records the sampled passes of this iteration when `Some`.
    pub recording: Option<ForwardRecording<'a>>,
}

impl<'a, S: SolverInterface + Send> ForwardPassInputs<'a, S> {
    /// Construct inputs from the fields of a `TrainingSession`, minus `fwd_state`
    /// (which the caller takes separately as a disjoint field borrow).
    // RATIONALE: 9 args are disjoint borrows of `TrainingSession` fields required because
    // Rust NLL cannot split a single `&mut TrainingSession` borrow when `fwd_state` is also
    // borrowed mutably. Each arg maps to a distinct session field; no grouping is possible
    // without adding indirection or invalidating the disjoint-borrow design.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_session_fields(
        fwd_pool: &'a mut WorkspacePool<S>,
        basis_store: &'a mut BasisStore,
        ctx: &'a StageContext<'a>,
        scratch: &'a mut IterationScratch,
        fcf: &'a FutureCostFunction,
        training_ctx: &'a TrainingContext<'a>,
        ranks: &RankDistribution,
        runtime: &'a RuntimeHandles,
        iteration: u64,
    ) -> Self {
        let fwd_record_len = ranks.my_actual_fwd * training_ctx.horizon.num_stages();
        Self {
            workspaces: &mut fwd_pool.workspaces,
            basis_store,
            ctx,
            frozen: &scratch.frozen_templates,
            fcf,
            training_ctx,
            records: &mut scratch.records[..fwd_record_len],
            local_forward_passes: ranks.my_actual_fwd,
            total_forward_passes: ranks.num_total_forward_passes,
            iteration,
            fwd_offset: ranks.my_fwd_offset,
            event_sender: runtime.event_sender(),
            recording: None,
        }
    }
}

/// Read-only captures shared across all rayon workers in the forward pass.
///
/// Built once before the parallel region and passed by shared reference to every
/// [`run_forward_worker`] invocation; no field is mutated inside the worker.
pub(crate) struct ForwardWorkerParams<'a> {
    /// Total forward passes across all MPI ranks (for seed derivation).
    pub total_forward_passes: usize,
    /// Current training iteration index (1-based).
    pub iteration: u64,
    /// Global index of this rank's first forward pass (for seed derivation).
    pub fwd_offset: usize,
    /// The stage-0 root's canonical `NodeGraph` position — every trajectory's
    /// walk starts here. A chain-degenerate graph's root is `nodes[0]`.
    pub root_node: NodePos,
    /// Stage-level LP context (templates, row counts, noise scales).
    pub ctx: &'a StageContext<'a>,
    /// Frozen LP templates including pre-appended prior-iteration cuts.
    pub frozen: &'a [StageTemplate],
    /// Future-cost function — read-only for the forward pass.
    pub fcf: &'a FutureCostFunction,
    /// Study-level training context (horizon, indexer, stochastic model).
    pub training_ctx: &'a TrainingContext<'a>,
    /// Forward sampler that drives per-scenario-per-stage noise generation.
    pub sampler: &'a ForwardSampler<'a>,
    /// Per-iteration scenario-invariant tables backing `sampler`'s
    /// `OutOfSample` draws.
    pub noise_tables: &'a ForwardNoiseTables,
    /// Lazy-solve parameters for this pass: `Some` only when configured and
    /// active at this iteration; constant across all stages and scenarios.
    pub dcs: Option<DcsParams>,
    /// Records each pass when `Some`; the worker then solves one pass at a time.
    pub recording: Option<ForwardRecording<'a>>,
}

/// Return bundle from [`run_forward_worker`].
pub(crate) struct ForwardWorkerResult {
    /// Number of LP solves performed by this worker.
    pub local_solves: u64,
    /// Per-stage solver-stats accumulators for this worker.
    pub per_stage_stats: Vec<SolverStatsDelta>,
}

/// Scalar context threaded from [`ForwardPassState::run`] into
/// [`ForwardPassState::post_process_worker_results`].
///
/// Bundles the scalar values that are computed before the parallel region and
/// consumed during sequential post-processing, keeping the post-process helper's
/// argument count within the 8-parameter budget.
struct PostProcessContext {
    /// Total number of rayon workers used in the parallel region.
    n_workers: usize,
    /// Wall-clock duration of the parallel region in milliseconds.
    parallel_wall_ms: u64,
    /// `Instant` captured at the start of the entire `run()` call.
    start: Instant,
}

/// Owned scratch buffers for the forward pass, allocated once and reused.
///
/// Pre-sized from the study dimensions and reused across every iteration; every
/// field is cleared and repopulated each `run()`, so no allocation occurs on the
/// hot path. Per-iteration inputs are passed via [`ForwardPassInputs`].
// The `worker_` prefix on the per-worker scratch fields is what struct_field_names flags.
#[allow(clippy::struct_field_names)]
pub(crate) struct ForwardPassState {
    /// Per-worker, per-stage solver-stats accumulators (`n_workers × num_stages`).
    worker_stage_stats: Vec<Vec<SolverStatsDelta>>,

    /// The workers' basis-store views, kept across passes by recycling their
    /// lifetime; empty between passes.
    worker_basis_slices: Vec<BasisStoreSliceMut<'static>>,

    /// Per-worker solver statistics snapshot taken **before** the parallel region.
    worker_stats_before: Vec<SolverStatistics>,

    /// Per-worker solver statistics snapshot taken **after** the parallel region.
    worker_stats_after: Vec<SolverStatistics>,

    /// Per-worker solver-statistics delta (after − before).
    worker_deltas: Vec<SolverStatsDelta>,

    /// Per-worker wall-time total for load-imbalance decomposition.
    worker_totals: Vec<f64>,

    /// Per-iteration scenario cost accumulator. Taken via `std::mem::take` into
    /// the [`ForwardResult`] each run and left empty; capacity grows only when
    /// `forward_passes` exceeds the previous maximum.
    scenario_costs: Vec<f64>,

    /// Per-stage solver-stats accumulator for the merged forward result. Swapped
    /// out via `std::mem::replace` into the [`ForwardResult`] each run, leaving a
    /// pre-sized empty vec so the next iteration's resize does not allocate.
    stage_stats: Vec<SolverStatsDelta>,

    /// Cross-rank error-reconciliation scratch, reused each iteration by the
    /// pre-`sync_forward` reconcile so that reconciliation never allocates.
    pub(crate) reconcile_scratch: [i32; 1],

    /// Resolved forward-phase solver profile applied at [`Self::run`] entry.
    /// Defaults to `Phase::Forward.profile()`; override with
    /// [`Self::set_profile`] before the first `run()` call.
    profile: ActiveProfile,

    /// The resolved forward-traversal axis: [`Self::run`] dispatches on this
    /// directly (no separate flag), so "selected enumerated but carries no
    /// plan" is unrepresentable. Set once via [`Self::set_traversal`];
    /// defaults to `Traversal::Sampled { forward_passes: 0 }` — the
    /// `run_forward_pass` test shim never calls `set_traversal`, matching its
    /// existing sampled-only behavior.
    traversal: Traversal,

    /// Reused per-run mutable scratch for the enumerated engine (arena,
    /// per-worker capture buffers). Meaningful only while `traversal` is
    /// `Enumerated`; always present (never `Option`) and grows to size on the
    /// first enumerated `run()`, so no allocation occurs after warm-up.
    enumerated_scratch: EnumeratedForwardScratch,

    /// Scenario-invariant per-class noise tables, rebuilt once per iteration
    /// in [`Self::run`] and shared by reference across every worker's draws.
    noise_tables: ForwardNoiseTables,
}

impl ForwardPassState {
    /// Allocate all scratch buffers sized for the given study dimensions.
    ///
    /// # Parameters
    ///
    /// - `n_workers`: number of rayon worker threads on this rank.
    /// - `num_stages`: total number of stages in the study horizon.
    /// - `max_local_fwd`: maximum number of forward-pass scenarios assigned to
    ///   this rank across all iterations. Used to pre-size `scenario_costs`.
    pub(crate) fn new(n_workers: usize, num_stages: usize, max_local_fwd: usize) -> Self {
        let worker_stage_stats = (0..n_workers)
            .map(|_| {
                (0..num_stages)
                    .map(|_| SolverStatsDelta::default())
                    .collect()
            })
            .collect();
        let stage_stats = (0..num_stages)
            .map(|_| SolverStatsDelta::default())
            .collect();
        Self {
            worker_stage_stats,
            worker_basis_slices: Vec::with_capacity(n_workers),
            worker_stats_before: Vec::with_capacity(n_workers),
            worker_stats_after: Vec::with_capacity(n_workers),
            worker_deltas: Vec::with_capacity(n_workers),
            worker_totals: Vec::with_capacity(n_workers),
            scenario_costs: Vec::with_capacity(max_local_fwd),
            stage_stats,
            reconcile_scratch: [0_i32; 1],
            profile: Phase::Forward.profile(),
            traversal: Traversal::default(),
            enumerated_scratch: EnumeratedForwardScratch::default(),
            noise_tables: ForwardNoiseTables::default(),
        }
    }

    /// Overrides the forward-phase solver profile applied at [`Self::run`]
    /// entry (default: `Phase::Forward.profile()`). Call before `run()`.
    pub(crate) fn set_profile(&mut self, profile: ActiveProfile) {
        self.profile = profile;
    }

    /// Routes [`Self::run`] to the enumerated all-paths engine
    /// (`Traversal::Enumerated`) or the sampled by-scenario driver
    /// (`Traversal::Sampled`, the default). Set once from the resolved
    /// selection; there is no separate forward-scheduler knob.
    pub(crate) fn set_traversal(&mut self, traversal: Traversal) {
        self.traversal = traversal;
    }

    /// The resolved forward-traversal axis, for a caller (the training
    /// session) that needs to read it after `run()` returns — e.g.
    /// `Traversal::path_weights()` for the exact upper-bound reduction.
    pub(crate) fn traversal(&self) -> &Traversal {
        &self.traversal
    }

    /// The persisted per-node outgoing-state arena from the most recent
    /// enumerated forward pass, handed to `BackwardPassInputs` so the
    /// enumerated backward fork reads a cut-generating node's own trial state
    /// directly instead of `records`/`exchange.state_at`. Empty (never
    /// indexed) under `Traversal::Sampled`.
    pub(crate) fn enumerated_state(&self) -> &EnumeratedForwardScratch {
        &self.enumerated_scratch
    }

    /// Execute the forward pass for one training iteration on this rank.
    ///
    /// Simulates `inputs.local_forward_passes` scenario trajectories through
    /// the full stage horizon, solving the stage LP at each `(scenario, stage)`
    /// pair with the current Future Cost Function approximation.
    ///
    /// # Errors
    ///
    /// Returns `Err(SddpError::Infeasible { .. })` when a stage LP has no
    /// feasible solution. Returns `Err(SddpError::Solver(_))` for all other
    /// terminal LP solver failures. Returns `Err(SddpError::Stochastic(_))` if
    /// `build_forward_sampler` fails, or if `rebuild_noise_tables` rejects an
    /// out-of-sample class wider than the Sobol dimension capacity.
    ///
    /// # Panics (debug builds only)
    ///
    /// Panics if any of the following debug preconditions are violated:
    ///
    /// - `inputs.records.len() != inputs.local_forward_passes * num_stages`
    /// - `inputs.training_ctx.initial_state.len() != state.n_state`
    /// - `inputs.frozen.len() != n_pools`
    pub(crate) fn run<S>(
        &mut self,
        inputs: &mut ForwardPassInputs<'_, S>,
    ) -> Result<ForwardResult, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let training_ctx = inputs.training_ctx;
        let TrainingContext {
            horizon,
            state,
            stochastic,
            initial_state,
            ..
        } = training_ctx;

        let num_stages = horizon.num_stages();
        let forward_passes = inputs.local_forward_passes;

        debug_assert_eq!(inputs.records.len(), forward_passes * num_stages);
        debug_assert_eq!(initial_state.len(), state.n_state);
        let n_pools = training_ctx.node_graph.n_pools;
        debug_assert_eq!(
            inputs.frozen.len(),
            n_pools,
            "frozen templates length mismatch: expected {n_pools} pools, got {}",
            inputs.frozen.len()
        );

        let sampler = build_forward_sampler(ForwardSamplerConfig {
            class_schemes: ClassSchemes {
                inflow: Some(training_ctx.inflow_scheme),
                load: Some(training_ctx.load_scheme),
                ncs: Some(training_ctx.ncs_scheme),
            },
            ctx: stochastic,
            forward_seed: stochastic.forward_seed(),
            stages: training_ctx.stages,
            historical_library: training_ctx.historical_library,
            external_inflow_library: training_ctx.external_inflow_library,
            external_load_library: training_ctx.external_load_library,
            external_ncs_library: training_ctx.external_ncs_library,
        })?;
        #[allow(clippy::cast_possible_truncation)]
        sampler.rebuild_noise_tables(
            inputs.iteration as u32,
            inputs.total_forward_passes as u32,
            inputs.ctx.noise_group_ids,
            &mut self.noise_tables,
        )?;

        // Taken out for the match's duration so `self` stays freely `&mut`-usable
        // inside both arms (the `Enumerated` arm's `plan` borrows this local, not
        // `self`); restored before returning. Zero-allocation: `Traversal::default()`
        // is a stack-only `Sampled` variant.
        let traversal = std::mem::take(&mut self.traversal);
        let result = match &traversal {
            Traversal::Enumerated(plan) => {
                // Taken out for the call's duration, mirroring `traversal` above: `self`
                // must stay `&mut`-usable for `run_enumerated`'s receiver while this
                // reference is also passed as an argument. Restored right after.
                let noise_tables = std::mem::take(&mut self.noise_tables);
                let r = self.run_enumerated(inputs, &sampler, &noise_tables, plan);
                self.noise_tables = noise_tables;
                r
            }
            Traversal::Sampled { .. } => self.run_sampled(inputs, &sampler),
        };
        self.traversal = traversal;
        result
    }

    /// Monte-Carlo forward for one iteration: dispatched from [`Self::run`]
    /// under `Traversal::Sampled`. Partitions `inputs.local_forward_passes`
    /// trajectories across rayon workers, each walking the sampled node
    /// graph one stage at a time via [`run_forward_worker`].
    ///
    /// # Errors
    ///
    /// Propagates `SddpError::Infeasible`/`SddpError::Solver` from any stage
    /// solve, and `SddpError::Validation` from [`Self::resolve_root_node`] if
    /// stage 0 or the terminal stage carries no alive node.
    fn run_sampled<S>(
        &mut self,
        inputs: &mut ForwardPassInputs<'_, S>,
        sampler: &ForwardSampler<'_>,
    ) -> Result<ForwardResult, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let training_ctx = inputs.training_ctx;
        let num_stages = training_ctx.horizon.num_stages();
        let forward_passes = inputs.local_forward_passes;

        let n_workers = inputs.workspaces.len().max(1);
        let start = Instant::now();

        let root_node = Self::resolve_root_node(training_ctx)?;

        let mut basis_slices: Vec<BasisStoreSliceMut<'_>> =
            recycle(std::mem::take(&mut self.worker_basis_slices));
        inputs
            .basis_store
            .split_workers_into(forward_passes, n_workers, &mut basis_slices);
        let mut remaining: &mut [TrajectoryRecord] = inputs.records;
        let mut record_slices: Vec<&mut [TrajectoryRecord]> = Vec::with_capacity(n_workers);
        for basis_slice in &basis_slices {
            let (start_m, end_m) = basis_slice.scenario_window();
            let (slice, rest) = remaining.split_at_mut((end_m - start_m) * num_stages);
            record_slices.push(slice);
            remaining = rest;
        }
        debug_assert!(remaining.is_empty(), "worker windows must tile the records");

        // The worker count may differ from `new()` if the pool shrank.
        let shape_matches = self.worker_stage_stats.len() == n_workers
            && self.worker_stage_stats.first().map_or(0, Vec::len) == num_stages;
        if shape_matches {
            for inner in &mut self.worker_stage_stats {
                for d in inner.iter_mut() {
                    d.reset_in_place();
                }
            }
        } else {
            self.worker_stage_stats.clear();
            for _ in 0..n_workers {
                self.worker_stage_stats.push(
                    (0..num_stages)
                        .map(|_| SolverStatsDelta::default())
                        .collect(),
                );
            }
        }

        self.worker_stats_before.clear();
        self.worker_stats_before
            .extend(inputs.workspaces.iter().map(|ws| ws.solver.statistics()));

        // `set_profile` is delta-tracked: it issues solver-option FFI calls only
        // for fields that differ from each solver's current state.
        let forward_profile = self.profile;
        for ws in inputs.workspaces.iter_mut() {
            ws.solver.set_profile(&forward_profile);
            debug_assert!(
                ws.solver.current_profile() == &forward_profile,
                "solver profile must equal the profile passed to set_profile"
            );
            ws.worker_timing_buf = WorkerPhaseTimings::default();
        }

        let parallel_start = Instant::now();
        // Drain `worker_stage_stats` into the parallel closure; the updated stats
        // come back via each `ForwardWorkerResult` so the allocation is recycled.
        let worker_stage_stats_for_par: Vec<Vec<SolverStatsDelta>> =
            std::mem::take(&mut self.worker_stage_stats);

        let params = ForwardWorkerParams {
            total_forward_passes: inputs.total_forward_passes,
            iteration: inputs.iteration,
            fwd_offset: inputs.fwd_offset,
            root_node,
            ctx: inputs.ctx,
            frozen: inputs.frozen,
            fcf: inputs.fcf,
            training_ctx,
            sampler,
            noise_tables: &self.noise_tables,
            dcs: training_ctx
                .dcs
                .map(|p| p.resolve(forward_profile.primal_feasibility_tolerance))
                .filter(|p| p.is_active(inputs.iteration)),
            recording: inputs.recording,
        };
        let worker_results: Vec<Result<ForwardWorkerResult, SddpError>> = inputs
            .workspaces
            .par_iter_mut()
            .zip(record_slices.par_iter_mut())
            .zip(basis_slices.par_iter_mut())
            .zip(worker_stage_stats_for_par.into_par_iter())
            .map(
                |(((ws, worker_records), basis_slice), mut per_stage_stats)| {
                    run_forward_worker(
                        ws,
                        worker_records,
                        basis_slice,
                        &mut per_stage_stats,
                        &params,
                    )
                },
            )
            .collect();
        self.worker_basis_slices = recycle(basis_slices);

        #[allow(clippy::cast_possible_truncation)]
        let parallel_wall_ms = parallel_start.elapsed().as_millis() as u64;

        let ppc = PostProcessContext {
            n_workers,
            parallel_wall_ms,
            start,
        };
        self.post_process_worker_results(inputs, worker_results, &ppc)
    }

    /// Enumerated all-paths forward for one iteration: dispatched from
    /// [`Self::run`] under `Traversal::Enumerated`. Applies the forward
    /// profile and drives the by-node engine against the already-resolved
    /// `plan` (built once, at `Traversal` resolution — never re-derived
    /// here), whose per-path costs feed the exact `Σ P(ℓ)·C(ℓ)` bound.
    ///
    /// # Errors
    ///
    /// Propagates `SddpError::Infeasible`/`SddpError::Solver` from any node solve.
    fn run_enumerated<S>(
        &mut self,
        inputs: &mut ForwardPassInputs<'_, S>,
        sampler: &ForwardSampler<'_>,
        noise_tables: &ForwardNoiseTables,
        plan: &EnumeratedPlan,
    ) -> Result<ForwardResult, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let start = Instant::now();
        let training_ctx = inputs.training_ctx;

        let forward_profile = self.profile;
        for ws in inputs.workspaces.iter_mut() {
            ws.solver.set_profile(&forward_profile);
            ws.worker_timing_buf = WorkerPhaseTimings::default();
        }

        Self::require_terminal_node(training_ctx)?;

        let dcs_params = training_ctx
            .dcs
            .map(|p| p.resolve(forward_profile.primal_feasibility_tolerance))
            .filter(|p| p.is_active(inputs.iteration));

        let params = EnumeratedParams {
            iteration: inputs.iteration,
            fwd_offset: inputs.fwd_offset,
            local_forward_passes: inputs.local_forward_passes,
            total_forward_passes: inputs.total_forward_passes,
            ctx: inputs.ctx,
            frozen: inputs.frozen,
            fcf: inputs.fcf,
            training_ctx,
            sampler,
            noise_tables,
            dcs: dcs_params,
            event_sender: inputs.event_sender,
            recording: inputs.recording,
        };

        let EnumeratedForwardResult {
            scenario_costs,
            lp_solves,
            stage_stats,
        } = run_enumerated_forward(
            plan,
            &mut self.enumerated_scratch,
            inputs.workspaces,
            inputs.basis_store,
            inputs.records,
            &params,
        )?;

        #[allow(clippy::cast_possible_truncation)]
        let elapsed_ms = start.elapsed().as_millis() as u64;
        Ok(ForwardResult {
            scenario_costs,
            elapsed_ms,
            lp_solves,
            setup_time_ms: 0,
            load_imbalance_ms: 0,
            scheduling_overhead_ms: 0,
            stage_stats,
        })
    }

    /// Validate that the terminal stage carries an alive node. `Ok(())` for a
    /// zero-stage horizon.
    ///
    /// # Errors
    ///
    /// Returns [`SddpError::Validation`] if the terminal stage carries no alive node.
    fn require_terminal_node(training_ctx: &TrainingContext<'_>) -> Result<(), SddpError> {
        let num_stages = training_ctx.horizon.num_stages();
        if num_stages == 0 {
            return Ok(());
        }
        training_ctx
            .node_graph
            .any_stage_node(StageIdx(num_stages - 1))
            .ok_or_else(|| {
                SddpError::Validation(
                    "forward pass: terminal stage carries no alive node".to_string(),
                )
            })?;
        Ok(())
    }

    /// Resolve the sampled traversal's root node, and validate that the
    /// terminal stage carries an alive node.
    ///
    /// # Errors
    ///
    /// Returns [`SddpError::Validation`] if stage 0 or the terminal stage
    /// carries no alive node.
    fn resolve_root_node(training_ctx: &TrainingContext<'_>) -> Result<NodePos, SddpError> {
        let root_node = training_ctx
            .node_graph
            .frontier_node(StageIdx(0))
            .ok_or_else(|| {
                SddpError::Validation("forward pass: stage 0 carries no alive node".to_string())
            })?;
        Self::require_terminal_node(training_ctx)?;
        Ok(root_node)
    }

    /// Sequential post-processing after the rayon parallel region.
    ///
    /// # Errors
    ///
    /// Returns `Err(SddpError::*)` if any worker result is an `Err`.
    fn post_process_worker_results<S: SolverInterface + Send>(
        &mut self,
        inputs: &mut ForwardPassInputs<'_, S>,
        worker_results: Vec<Result<ForwardWorkerResult, SddpError>>,
        ppc: &PostProcessContext,
    ) -> Result<ForwardResult, SddpError> {
        let PostProcessContext {
            n_workers,
            parallel_wall_ms,
            start,
        } = *ppc;
        let num_stages = inputs.training_ctx.horizon.num_stages();

        self.worker_stats_after.clear();
        self.worker_stats_after
            .extend(inputs.workspaces.iter().map(|ws| ws.solver.statistics()));

        self.worker_deltas.clear();
        self.worker_deltas.extend(
            self.worker_stats_before
                .iter()
                .zip(&self.worker_stats_after)
                .map(|(b, a)| SolverStatsDelta::from_snapshots(b, a)),
        );

        let fwd_setup_ms: f64 = self
            .worker_deltas
            .iter()
            .map(|d| d.load_model_time_ms + d.set_bounds_time_ms + d.basis_set_time_ms)
            .sum();

        self.worker_totals.clear();
        self.worker_totals
            .extend(self.worker_deltas.iter().map(|d| {
                d.solve_time_ms + d.load_model_time_ms + d.set_bounds_time_ms + d.basis_set_time_ms
            }));

        #[allow(clippy::cast_precision_loss)]
        let n_workers_f = n_workers as f64;
        let max_worker_ms = self.worker_totals.iter().copied().fold(0.0_f64, f64::max);
        let avg_worker_ms = if self.worker_totals.is_empty() {
            0.0_f64
        } else {
            self.worker_totals.iter().sum::<f64>() / n_workers_f
        };

        let fwd_imbalance_ms = (max_worker_ms - avg_worker_ms).max(0.0);
        #[allow(clippy::cast_precision_loss)]
        let fwd_scheduling_ms = (parallel_wall_ms as f64 - max_worker_ms).max(0.0);

        for (ws, delta) in inputs.workspaces.iter_mut().zip(&self.worker_deltas) {
            ws.worker_timing_buf.fwd_setup_ms +=
                delta.load_model_time_ms + delta.set_bounds_time_ms + delta.basis_set_time_ms;
        }
        if let Some(sender) = inputs.event_sender {
            for ws in inputs.workspaces.iter() {
                let _ = sender.send(TrainingEvent::WorkerTiming {
                    rank: ws.rank,
                    worker_id: ws.worker_id,
                    iteration: inputs.iteration,
                    phase: WorkerTimingPhase::Forward,
                    timings: ws.worker_timing_buf,
                });
            }
        }

        // Merge per-worker cost vectors in canonical global scenario index order,
        // and per-stage stats by element-wise summation across workers. The
        // canonical order keeps the merged result rank-count-invariant.
        let mut scenario_costs = std::mem::take(&mut self.scenario_costs);
        scenario_costs.clear();

        self.stage_stats
            .resize_with(num_stages, SolverStatsDelta::default);
        for d in &mut self.stage_stats {
            d.reset_in_place();
        }

        let mut lp_solves = 0u64;
        self.worker_stage_stats.clear();
        for (ws, result) in inputs.workspaces.iter().zip(worker_results) {
            let ForwardWorkerResult {
                local_solves: w_solves,
                per_stage_stats: worker_stage_stats,
            } = result?;
            scenario_costs.extend_from_slice(&ws.scratch.trajectory_costs_buf);
            lp_solves += w_solves;
            for (dst, src) in self.stage_stats.iter_mut().zip(&worker_stage_stats) {
                SolverStatsDelta::accumulate_into(dst, src);
            }
            // Move the buffer back so the next iteration can reset in place.
            self.worker_stage_stats.push(worker_stage_stats);
        }

        let stage_stats = std::mem::replace(&mut self.stage_stats, Vec::with_capacity(num_stages));

        #[allow(clippy::cast_possible_truncation)]
        let elapsed_ms = start.elapsed().as_millis() as u64;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(ForwardResult {
            scenario_costs,
            elapsed_ms,
            lp_solves,
            setup_time_ms: fwd_setup_ms as u64,
            load_imbalance_ms: fwd_imbalance_ms as u64,
            scheduling_overhead_ms: fwd_scheduling_ms as u64,
            stage_stats,
        })
    }
}

/// Execute the forward pass for one rayon worker's scenarios — the
/// `basis_slice` window, which `worker_records` covers — through every stage,
/// accumulating trajectory costs and per-stage solver statistics.
///
/// `per_stage_stats` (length `num_stages`) is accumulated in place and taken via
/// `mem::take` into the result at return, recycling the allocation across
/// iterations.
///
/// Without `params.recording` the window is solved stage-outer, pass-inner. With it, one pass at
/// a time, stage-inner, so each completed pass can be sent; each (stage, pass) solve reads only
/// its own pass's state and basis slot, so the order changes no result.
///
/// # Errors
///
/// Propagates `Err(SddpError::Stochastic(_))` from `sampler.sample(...)`,
/// `Err(SddpError::Infeasible/Solver(_))` from [`run_forward_stage`], and
/// `Err(SddpError::ForwardPassExport(_))` from a recorded pass's send.
// RATIONALE: one sequential per-(stage, trajectory) pipeline — node/state
// resolution, LP solve, and the transition-draw advance are load-bearing
// ordering, not independent steps a split would clarify; the numerical work
// itself is already delegated to `run_forward_stage`/`advance_sampled_node`.
#[allow(clippy::too_many_lines)]
pub(crate) fn run_forward_worker<S: SolverInterface + Send>(
    ws: &mut SolverWorkspace<S>,
    worker_records: &mut [TrajectoryRecord],
    basis_slice: &mut BasisStoreSliceMut<'_>,
    per_stage_stats: &mut Vec<SolverStatsDelta>,
    params: &ForwardWorkerParams<'_>,
) -> Result<ForwardWorkerResult, SddpError> {
    let worker_wall_start = Instant::now();
    // Snapshot the cumulative lazy-scoring accumulator; the region-end delta
    // attributes this pass's scoring to the forward phase. The accumulator is
    // never reset, so a snapshot-delta is the only correct attribution; it stays
    // zero on the frozen path.
    let scoring_seconds_before = ws.backward_accum.dcs_solve.scoring_time_seconds;
    let (start_m, end_m) = basis_slice.scenario_window();
    let n_local = end_m - start_m;
    let num_stages = params.training_ctx.horizon.num_stages();

    ws.scratch.trajectory_costs_buf.clear();
    ws.scratch.trajectory_costs_buf.resize(n_local, 0.0_f64);

    // Sampling scratch taken out of ws so it can stay live while
    // run_forward_stage borrows ws (and so the allocation is reused).
    let mut raw_noise_buf = std::mem::take(&mut ws.scratch.raw_noise_buf);
    raw_noise_buf.resize(params.training_ctx.stochastic.dim(), 0.0_f64);
    let mut corr_scratch = std::mem::take(&mut ws.scratch.corr_scratch);
    corr_scratch.resize(2 * params.training_ctx.stochastic.dim(), 0.0_f64);

    // Per-trajectory sampled-walk node carrier, root-initialized: each
    // trajectory advances its own entry by the transition draw at the end of
    // every stage below. On a chain the root is the only node at every stage
    // (single out-edge, short-circuited — see the transition-draw call site),
    // so this reduces to reading `nodes[t]` byte-for-byte.
    let mut current_node_buf = std::mem::take(&mut ws.scratch.current_node_buf);
    current_node_buf.clear();
    current_node_buf.resize(n_local, params.root_node);

    let mut trial_lag_chains = std::mem::take(&mut ws.scratch.trial_lag_chains);
    if trial_lag_chains.len() < n_local {
        trial_lag_chains.resize_with(n_local, AccumSnapshot::default);
    }

    ws.solver.statistics_into(&mut ws.forward_stats.before);
    let local_solve_count_before = ws.forward_stats.before.solve_count;
    #[allow(clippy::cast_possible_truncation)]
    let total_scenarios_u32 = params.total_forward_passes as u32;

    let recorded = params.recording.map(|recording| {
        let lookups = SimLookups::build(
            params.training_ctx.study_dims,
            params.ctx.geometry_per_stage,
            recording.extraction.hydro_cell_index,
            recording.extraction.entity_counts.hydro_ids.len(),
        );
        (recording, lookups)
    });
    let mut pass_draws: Vec<ClassDraws> = Vec::new();
    let mut pass_stages: Vec<SimulationStageResult> = Vec::new();
    let batch = if recorded.is_some() {
        1
    } else {
        n_local.max(1)
    };
    for chunk_start in (start_m..end_m).step_by(batch) {
        let chunk_end = (chunk_start + batch).min(end_m);
        if recorded.is_some() {
            pass_draws = Vec::with_capacity(num_stages);
            pass_stages = Vec::with_capacity(num_stages);
        }
        for t in (0..num_stages).map(StageIdx) {
            let cum_d = params
                .ctx
                .cumulative_discount_factors
                .get(t.0)
                .copied()
                .unwrap_or(1.0);

            for m in chunk_start..chunk_end {
                let local_m = m - start_m;
                // Each trajectory resolves its OWN visited node — the sampled walk;
                // below a recombination join, or on a declared fan, distinct
                // trajectories may sit at distinct nodes at the same stage `t`.
                let node = current_node_buf[local_m];
                let node_graph = params.training_ctx.node_graph;
                let pool_id = node_graph.nodes[node].pool_id;

                // Reset the solver's simplex state at the per-scenario boundary so
                // this scenario's landed vertex cannot depend on which scenarios the
                // worker solved before it (determinism across thread/rank counts).
                // No-op for HiGHS; for CLP recreates the model (`Clp_loadProblem`
                // leaves rim/pricing state stale). Must precede the per-scenario load
                // so the fresh CLP handle is the one repopulated — the load
                // `run_forward_stage` makes through `solve_stage_node`.
                ws.solver.reset_solver_state();

                ws.current_state.clear();
                // Each trajectory's incoming state is its OWN previous-stage record —
                // a per-trajectory walk needs no parent-node lookup: every edge is
                // t -> t+1, so the state that fed this visit is always this same
                // trajectory's own `t - 1` solve, on a chain or a declared graph alike.
                let src: &[f64] = if t.0 == 0 {
                    params.training_ctx.initial_state
                } else {
                    &worker_records[local_m * num_stages + (t.0 - 1)].state
                };
                ws.current_state.extend_from_slice(src);

                if t.0 == 0 {
                    if params.training_ctx.lag_accum_seed.is_empty() {
                        ws.scratch.lag_accumulator.fill(0.0);
                        ws.scratch.lag_weight_accum.fill(0.0);
                    } else {
                        ws.scratch.lag_accumulator[..params.training_ctx.lag_accum_seed.len()]
                            .copy_from_slice(params.training_ctx.lag_accum_seed);
                        ws.scratch.lag_weight_accum[..params.training_ctx.lag_weight_seed.len()]
                            .copy_from_slice(params.training_ctx.lag_weight_seed);
                    }
                    ws.scratch.downstream_accumulator.fill(0.0);
                    ws.scratch.downstream_weight_accum = 0.0;
                    ws.scratch.downstream_completed_lags.fill(0.0);
                    ws.scratch.downstream_n_completed = 0;
                } else {
                    trial_lag_chains[local_m].restore_into(&mut ws.scratch);
                }

                let global_scenario = params.fwd_offset + m;
                #[allow(clippy::cast_possible_truncation)]
                let (i32, s32, t32) = (params.iteration as u32, global_scenario as u32, t.0 as u32);

                if t.0 == 0 {
                    let (node_opening_offset, node_opening_len) =
                        node_graph.node_opening_range(node);
                    let class_req = ClassSampleRequest {
                        iteration: i32,
                        scenario: s32,
                        stage: 0,
                        stage_idx: 0,
                        total_scenarios: total_scenarios_u32,
                        noise_group_id: 0,
                        node_opening_offset,
                        node_opening_len,
                        pinned_scenario: None,
                    };
                    params.sampler.apply_initial_state(
                        &class_req,
                        &mut ws.current_state,
                        params.training_ctx.state.state_dim_lag_range().start,
                    );
                }
                let request = params.ctx.sample_request(
                    node_graph,
                    t,
                    node,
                    SampleDraw {
                        iteration: i32,
                        scenario: s32,
                        total_scenarios: total_scenarios_u32,
                        tables: params.noise_tables,
                        noise_buf: &mut raw_noise_buf,
                        corr_scratch: &mut corr_scratch,
                    },
                );
                if recorded.is_some() {
                    pass_draws.push(params.sampler.draws(&request));
                }
                let noise = params.sampler.sample(request)?;
                let raw_noise = noise.as_slice();

                let key = StageKey {
                    t,
                    m,
                    local_m,
                    iteration: params.iteration,
                    raw_noise,
                    basis_row_capacity: params.frozen[pool_id].num_rows,
                    frozen: &params.frozen[pool_id],
                    pool: &params.fcf.pools[pool_id],
                    dcs: params.dcs,
                    node,
                };
                ws.solver.statistics_into(&mut ws.forward_stats.before);
                let stage_cost = match &recorded {
                    Some((recording, lookups)) => {
                        #[expect(
                            clippy::cast_sign_loss,
                            reason = "declared study stage ids are non-negative"
                        )]
                        let stage_id_u32 = params.ctx.study_stage_id(t) as u32;
                        let ids = SimStageIds {
                            t,
                            stage_id_u32,
                            scenario_id: s32,
                            node,
                            node_id: node_graph.node_ids[node],
                        };
                        let mut stage_result = None;
                        let stage_cost = run_forward_stage_recorded(
                            ws,
                            basis_slice,
                            params.ctx,
                            params.training_ctx,
                            &key,
                            worker_records,
                            StageRecording {
                                extraction: recording.extraction,
                                lookups,
                                ids: &ids,
                                out: &mut stage_result,
                            },
                        )?;
                        pass_stages.extend(stage_result);
                        stage_cost
                    }
                    None => run_forward_stage(
                        ws,
                        basis_slice,
                        params.ctx,
                        params.training_ctx,
                        &key,
                        worker_records,
                    )?,
                };
                trial_lag_chains[local_m].capture_from(&ws.scratch);
                ws.solver.statistics_into(&mut ws.forward_stats.after);
                let stats = &mut ws.forward_stats;
                SolverStatsDelta::from_snapshots_into(
                    &mut stats.delta,
                    &stats.before,
                    &stats.after,
                );
                SolverStatsDelta::accumulate_into(&mut per_stage_stats[t.0], &stats.delta);
                ws.scratch.trajectory_costs_buf[local_m] += cum_d * stage_cost;

                // Advance this trajectory to the node it will visit at t + 1
                // (chain-parity contract stated once at `advance_sampled_node`).
                if t.next().0 < num_stages {
                    current_node_buf[local_m] =
                        advance_sampled_node(node_graph, node, i32, s32, t32);
                }
            }
        }
        if let Some((recording, _)) = &recorded {
            #[allow(clippy::cast_possible_truncation)]
            let forward_pass = (params.fwd_offset + chunk_start) as u32;
            recording.send_pass(
                params.iteration,
                forward_pass,
                None,
                ws.scratch.trajectory_costs_buf[chunk_start - start_m],
                std::mem::take(&mut pass_draws),
                std::mem::take(&mut pass_stages),
            )?;
        }
    }

    ws.scratch.raw_noise_buf = raw_noise_buf;
    ws.scratch.corr_scratch = corr_scratch;
    ws.scratch.current_node_buf = current_node_buf;
    ws.scratch.trial_lag_chains = trial_lag_chains;

    ws.solver.statistics_into(&mut ws.forward_stats.after);
    let local_solves = ws.forward_stats.after.solve_count - local_solve_count_before;
    ws.worker_timing_buf.forward_wall_ms += worker_wall_start.elapsed().as_secs_f64() * 1_000.0;
    // Fold the forward-region lazy-scoring delta into the timing buffer (ms),
    // mirroring the `forward_wall_ms` fold above. Zero on the frozen path.
    ws.worker_timing_buf.scoring_ms +=
        (ws.backward_accum.dcs_solve.scoring_time_seconds - scoring_seconds_before) * 1_000.0;
    Ok(ForwardWorkerResult {
        local_solves,
        per_stage_stats: std::mem::take(per_stage_stats),
    })
}

#[cfg(test)]
mod tests {
    use novomodelo_io::config::InflowResidualDistribution;
    use std::collections::BTreeMap;

    use crate::test_support::RankStub;
    use novomodelo_core::entities::hydro::HydroPenalties;
    use novomodelo_core::scenario::{
        CorrelationEntity, CorrelationGroup, CorrelationModel, CorrelationProfile, InflowModel,
        SamplingScheme,
    };
    use novomodelo_core::temporal::{Block, NoiseMethod, ScenarioSourceConfig, Stage};
    use novomodelo_core::{DeficitSegment, EntityId, SystemBuilder, WorkerPhaseTimings};
    use novomodelo_solver::{
        Basis, LpSolution, ProfiledSolver, RowBatch, SolverError, SolverInterface,
        SolverStatistics, StageTemplate,
    };
    use novomodelo_stochastic::StochasticContext;
    use novomodelo_stochastic::context::{
        ClassSchemes, OpeningTreeInputs, build_stochastic_context,
    };

    use super::*;
    use crate::{
        context::TrainingContext,
        cut::FutureCostFunction,
        horizon_mode::HorizonMode,
        inflow_method::InflowNonNegativityMethod,
        lp::builder::PatchBuffer,
        lp::indexer::{StateSpace, StudyDimensions},
        test_support::{
            StageContextFixture, all_enabled_cut_state_layouts, equipment_free_geometry,
            permissive_state_boxes, state_layout, study_dims,
        },
        training::session::rank_distribution::RankDistribution,
        trajectory::TrajectoryRecord,
        workspace::{
            BackwardAccumulators, BasisStore, ScratchBuffers, SolverWorkspace,
            workspace::ForwardStatsScratch,
        },
    };

    // ── Minimal mock solver ────────────────────────────────────────────────

    struct MockSolver {
        solution: LpSolution,
        buf_primal: Vec<f64>,
        buf_dual: Vec<f64>,
        buf_reduced_costs: Vec<f64>,
        stats: SolverStatistics,
    }

    impl MockSolver {
        fn always_ok(solution: LpSolution) -> Self {
            let buf_primal = solution.primal.clone();
            let buf_dual = solution.dual.clone();
            let buf_reduced_costs = solution.reduced_costs.clone();
            Self {
                solution,
                buf_primal,
                buf_dual,
                buf_reduced_costs,
                stats: SolverStatistics::default(),
            }
        }
    }

    impl SolverInterface for MockSolver {
        type Profile = novomodelo_solver::ActiveProfile;

        fn apply_profile(&mut self, _profile: &novomodelo_solver::ActiveProfile) {}

        fn load_model(&mut self, _template: &StageTemplate) {}
        fn add_rows(&mut self, _rows: &RowBatch) {}
        fn set_row_bounds(&mut self, _i: &[usize], _lo: &[f64], _hi: &[f64]) {}
        fn set_row_lower_bounds_range(&mut self, _first_row: usize, _lower: &[f64]) {}
        fn set_col_bounds(&mut self, _i: &[usize], _lo: &[f64], _hi: &[f64]) {}
        fn solve(
            &mut self,
            _basis: Option<&Basis>,
        ) -> Result<novomodelo_solver::SolutionView<'_>, SolverError> {
            self.stats.solve_count += 1;
            self.buf_primal.copy_from_slice(&self.solution.primal);
            self.buf_dual.copy_from_slice(&self.solution.dual);
            self.buf_reduced_costs
                .copy_from_slice(&self.solution.reduced_costs);
            Ok(novomodelo_solver::SolutionView {
                objective: self.solution.objective,
                primal: &self.buf_primal,
                dual: &self.buf_dual,
                reduced_costs: &self.buf_reduced_costs,
                iterations: 0,
                solve_time_seconds: 0.0,
            })
        }
        fn get_basis(&mut self, out: &mut Basis) {
            crate::test_support::fill_consistent_basis(out);
        }
        fn statistics(&self) -> SolverStatistics {
            self.stats.clone()
        }
        fn statistics_into(&self, out: &mut SolverStatistics) {
            out.copy_from(&self.stats);
        }
        fn name(&self) -> &'static str {
            "MockSolver"
        }
        fn solver_name_version(&self) -> String {
            "MockSolver 0.0.0".to_string()
        }
    }

    // ── Fixture helpers ────────────────────────────────────────────────────

    fn minimal_template_1_0() -> StageTemplate {
        StageTemplate {
            num_cols: 4,
            num_rows: 1,
            num_nz: 1,
            col_starts: vec![0_i32, 0, 0, 1, 1],
            row_indices: vec![0_i32],
            values: vec![1.0],
            col_lower: vec![0.0, f64::NEG_INFINITY, 0.0, 0.0],
            col_upper: vec![f64::INFINITY; 4],
            objective: vec![0.0, 0.0, 0.0, 1.0],
            row_lower: vec![0.0],
            row_upper: vec![0.0],
            col_scale: Vec::new(),
            row_scale: Vec::new(),
        }
    }

    fn fixed_solution_1_0() -> LpSolution {
        LpSolution {
            objective: 0.0,
            primal: vec![0.0; 4],
            dual: vec![0.0; 1],
            reduced_costs: vec![0.0; 4],
            iterations: 0,
            solve_time_seconds: 0.0,
        }
    }

    fn single_workspace(solver: MockSolver, state: &StateSpace) -> SolverWorkspace<MockSolver> {
        SolverWorkspace {
            rank: 0,
            worker_id: 0,
            solver: ProfiledSolver::new(solver),
            patch_buf: PatchBuffer::new(state, &[], &[], &[]),
            current_state: Vec::with_capacity(state.n_state),
            scratch: ScratchBuffers {
                lag_accumulator: vec![0.0_f64; state.hydro_count],
                lag_weight_accum: vec![0.0_f64; state.hydro_count],
                ..ScratchBuffers::for_test(state.hydro_count)
            },
            scratch_basis: Basis::new(0, 0),
            basis_reconstructions: 0,
            backward_accum: BackwardAccumulators::default(),
            forward_stats: ForwardStatsScratch::default(),
            worker_timing_buf: WorkerPhaseTimings::default(),
        }
    }

    #[allow(
        clippy::too_many_lines,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap
    )]
    fn make_stochastic_context_2_stages() -> StochasticContext {
        use crate::test_support::builders::{self, BusSpec, HydroSpec};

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
        let stages: Vec<Stage> = make_stages_2();
        let inflow_models: Vec<InflowModel> = (0_i32..2)
            .map(|idx| InflowModel {
                hydro_id: EntityId(1),
                stage_id: idx,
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

    fn make_stages_2() -> Vec<Stage> {
        use crate::test_support::builders::{self, StageSpec};

        (0..2)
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
                            branching_factor: 2,
                            noise_method: NoiseMethod::Saa,
                        },
                        ..StageSpec::default()
                    },
                )
            })
            .collect()
    }

    // ── Fixture helper ────────────────────────────────────────────────────

    /// Owned data bundle for the 2-stage, 1-hydro, 2-scenario forward-pass fixture.
    ///
    /// Holds all owned values whose borrows must live long enough to create a
    /// `ForwardPassInputs`. Callers build `ForwardPassInputs` inline using the
    /// fields of this struct, which avoids lifetime issues that arise from
    /// returning borrows.
    struct ForwardFixture {
        n_stages: usize,
        n_scenarios: usize,
        state: StateSpace,
        templates: Vec<StageTemplate>,
        initial_state: Vec<f64>,
        fcf: FutureCostFunction,
        horizon: HorizonMode,
        stochastic: novomodelo_stochastic::StochasticContext,
        stages: Vec<Stage>,
        workspaces: Vec<SolverWorkspace<MockSolver>>,
        basis_store: BasisStore,
        records: Vec<TrajectoryRecord>,
    }

    impl ForwardFixture {
        fn new() -> Self {
            let n_stages = 2_usize;
            let n_scenarios = 2_usize;
            let state = state_layout(1, 0);
            let stochastic = make_stochastic_context_2_stages();
            let stages = make_stages_2();
            let solution = fixed_solution_1_0();
            let solver = MockSolver::always_ok(solution);
            let templates = vec![minimal_template_1_0(); n_stages];
            let initial_state = vec![0.0_f64; state.n_state];
            let fcf = FutureCostFunction::new(n_stages, state.n_state, 2, 10, &vec![0; n_stages]);
            let horizon = HorizonMode::Finite {
                num_stages: n_stages,
            };
            let workspaces = vec![single_workspace(solver, &state)];
            let basis_store = BasisStore::new(n_scenarios, n_stages);
            let records = (0..n_scenarios * n_stages)
                .map(|_| TrajectoryRecord::default())
                .collect();
            Self {
                n_stages,
                n_scenarios,
                state,
                templates,
                initial_state,
                fcf,
                horizon,
                stochastic,
                stages,
                workspaces,
                basis_store,
                records,
            }
        }
    }

    // ── Tests ──────────────────────────────────────────────────────────────

    #[test]
    fn forward_pass_state_new_preallocates_per_worker_buffers() {
        let state = ForwardPassState::new(3, 5, 8);
        assert_eq!(state.worker_stage_stats.len(), 3);
        for inner in &state.worker_stage_stats {
            assert_eq!(inner.len(), 5);
        }
        assert_eq!(state.worker_stats_before.capacity(), 3);
        assert_eq!(state.worker_stats_after.capacity(), 3);
        assert_eq!(state.worker_deltas.capacity(), 3);
        assert_eq!(state.worker_totals.capacity(), 3);
    }

    /// Minimal 2-stage, 1-hydro, 2-scenario fixture driven through
    /// `ForwardPassState::run`. Asserts that the result carries exactly 2
    /// scenario costs (one per forward pass).
    #[test]
    fn forward_pass_state_run_produces_expected_scenario_count() {
        let mut fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let mut state = ForwardPassState::new(1, fx.n_stages, fx.n_scenarios);
        let mut inputs = ForwardPassInputs {
            workspaces: &mut fx.workspaces,
            basis_store: &mut fx.basis_store,
            ctx: &ctx,
            frozen: &fx.templates,
            fcf: &fx.fcf,
            training_ctx: &training_ctx,
            records: &mut fx.records,
            local_forward_passes: fx.n_scenarios,
            total_forward_passes: fx.n_scenarios,
            iteration: 1,
            fwd_offset: 0,
            event_sender: None,
            recording: None,
        };

        let result = state.run(&mut inputs).expect("forward pass must not error");

        assert_eq!(
            result.scenario_costs.len(),
            fx.n_scenarios,
            "result must carry one cost per forward-pass scenario"
        );
    }

    /// A rank holding fewer trajectories than the rank-uniform basis store — the
    /// second rank of an 11-pass, 2-rank run (6 + 5) — splits its 5 records and its
    /// basis store into the same worker windows, so every worker warm-starts from
    /// its own trajectories' slots and the spare slot stays empty.
    #[test]
    fn forward_pass_on_a_rank_with_fewer_passes_than_store_rows_captures_its_own_slots() {
        let mut fx = ForwardFixture::new();
        let (store_rows, local_passes, n_workers) = (6_usize, 5_usize, 4_usize);
        fx.workspaces = (0..n_workers)
            .map(|w| {
                let mut ws =
                    single_workspace(MockSolver::always_ok(fixed_solution_1_0()), &fx.state);
                ws.worker_id = i32::try_from(w).expect("fits i32");
                ws
            })
            .collect();
        fx.basis_store = BasisStore::new(store_rows, fx.n_stages);
        fx.records = (0..local_passes * fx.n_stages)
            .map(|_| TrajectoryRecord::default())
            .collect();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let mut state = ForwardPassState::new(n_workers, fx.n_stages, store_rows);
        let mut inputs = ForwardPassInputs {
            workspaces: &mut fx.workspaces,
            basis_store: &mut fx.basis_store,
            ctx: &ctx,
            frozen: &fx.templates,
            fcf: &fx.fcf,
            training_ctx: &training_ctx,
            records: &mut fx.records,
            local_forward_passes: local_passes,
            total_forward_passes: store_rows + local_passes,
            iteration: 1,
            fwd_offset: store_rows,
            event_sender: None,
            recording: None,
        };

        let result = state.run(&mut inputs).expect("forward pass must not error");

        assert_eq!(result.scenario_costs.len(), local_passes);
        for m in 0..store_rows {
            for t in 0..fx.n_stages {
                assert_eq!(
                    fx.basis_store.get(m, NodePos(t)).is_some(),
                    m < local_passes,
                    "basis slot (scenario {m}, stage {t}) is populated iff the rank owns scenario {m}"
                );
            }
        }
    }

    /// A profile installed via `set_profile` before `run()` is the one
    /// `ProfiledSolver::current_profile()` reports afterwards.
    #[test]
    fn forward_pass_state_set_profile_reaches_current_profile_after_run() {
        let mut fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let mut state = ForwardPassState::new(1, fx.n_stages, fx.n_scenarios);
        let resolved = Phase::Forward.resolve_profile(Some(
            &novomodelo_io::config::PhaseSolverProfileConfig {
                dual_edge_weight: Some(novomodelo_io::config::DualEdgeWeight::Dantzig),
                scale: None,
                price: None,
                primal_feasibility_tolerance: None,
                dual_feasibility_tolerance: None,
                presolve: None,
                simplex_update_limit: None,
                cost_perturbation: None,
                factor_pivot_threshold: None,
                use_warm_start: None,
                steepest_edge_devex_fallback_threshold: None,
            },
        ));
        state.set_profile(resolved);
        let mut inputs = ForwardPassInputs {
            workspaces: &mut fx.workspaces,
            basis_store: &mut fx.basis_store,
            ctx: &ctx,
            frozen: &fx.templates,
            fcf: &fx.fcf,
            training_ctx: &training_ctx,
            records: &mut fx.records,
            local_forward_passes: fx.n_scenarios,
            total_forward_passes: fx.n_scenarios,
            iteration: 1,
            fwd_offset: 0,
            event_sender: None,
            recording: None,
        };

        let _ = state.run(&mut inputs).expect("forward pass must not error");

        assert_eq!(
            inputs.workspaces[0].solver.current_profile(),
            &resolved,
            "the profile installed via set_profile must be the one stored on \
             current_profile after run()"
        );
    }

    /// Verify that `run_forward_worker` produces exactly `n_local` trajectory
    /// costs for the worker's scenario partition.
    #[test]
    fn run_forward_worker_produces_expected_trajectory_costs() {
        let fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let sampler = build_forward_sampler(ForwardSamplerConfig {
            class_schemes: ClassSchemes {
                inflow: Some(SamplingScheme::InSample),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
            ctx: &fx.stochastic,
            forward_seed: fx.stochastic.forward_seed(),
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
        })
        .expect("sampler build must not error");
        let mut noise_tables = ForwardNoiseTables::default();
        sampler
            .rebuild_noise_tables(
                1,
                u32::try_from(fx.n_scenarios).expect("fits u32"),
                &[],
                &mut noise_tables,
            )
            .expect("test fixture never exceeds the Sobol dimension cap");

        let params = ForwardWorkerParams {
            total_forward_passes: fx.n_scenarios,
            iteration: 1,
            fwd_offset: 0,
            root_node: NodePos(0),
            ctx: &ctx,
            frozen: &fx.templates,
            fcf: &fx.fcf,
            training_ctx: &training_ctx,
            sampler: &sampler,
            noise_tables: &noise_tables,
            dcs: None,
            recording: None,
        };

        // Mutable per-call state: independent allocations, not borrows of fx.
        let mut ws = single_workspace(MockSolver::always_ok(fixed_solution_1_0()), &fx.state);
        let mut basis_store = BasisStore::new(fx.n_scenarios, fx.n_stages);
        let mut basis_slices = Vec::new();
        basis_store.split_workers_into(fx.n_scenarios, 1, &mut basis_slices);
        let mut basis_slice = basis_slices.remove(0);
        let mut records: Vec<TrajectoryRecord> = (0..fx.n_scenarios * fx.n_stages)
            .map(|_| TrajectoryRecord::default())
            .collect();
        let mut per_stage_stats: Vec<SolverStatsDelta> = (0..fx.n_stages)
            .map(|_| SolverStatsDelta::default())
            .collect();

        run_forward_worker(
            &mut ws,
            &mut records,
            &mut basis_slice,
            &mut per_stage_stats,
            &params,
        )
        .expect("run_forward_worker must not error");

        assert_eq!(
            ws.scratch.trajectory_costs_buf.len(),
            fx.n_scenarios,
            "worker 0 owns all scenarios when n_workers=1; expected {} costs",
            fx.n_scenarios
        );
    }

    /// After two calls to `ForwardPassState::run` with the same dimensions,
    /// the shape is unchanged and the INNER per-stage stats buffers are
    /// recycled (reset in place, round-tripped through the workers, never
    /// reallocated). The OUTER Vec's buffer is deliberately not asserted:
    /// `run` takes it (`std::mem::take`) into the parallel region and rebuilds
    /// it in post-processing, so its address is an allocator coincidence, not
    /// a contract.
    #[test]
    fn forward_pass_state_run_preserves_worker_stage_stats_shape() {
        let mut fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let mut state = ForwardPassState::new(1, fx.n_stages, fx.n_scenarios);

        {
            let mut inputs = ForwardPassInputs {
                workspaces: &mut fx.workspaces,
                basis_store: &mut fx.basis_store,
                ctx: &ctx,
                frozen: &fx.templates,
                fcf: &fx.fcf,
                training_ctx: &training_ctx,
                records: &mut fx.records,
                local_forward_passes: fx.n_scenarios,
                total_forward_passes: fx.n_scenarios,
                iteration: 1,
                fwd_offset: 0,
                event_sender: None,
                recording: None,
            };
            let _ = state.run(&mut inputs).expect("first run must not error");
        }

        // Capture the INNER buffer's heap address after the first run; moves of
        // the Vec header (worker round-trip) do not move the heap buffer.
        let inner_ptr_after_first = state.worker_stage_stats[0].as_ptr();
        let inner_cap_after_first = state.worker_stage_stats[0].capacity();
        let len_after_first = state.worker_stage_stats.len();
        let inner_len_after_first = state.worker_stage_stats[0].len();

        {
            let mut inputs = ForwardPassInputs {
                workspaces: &mut fx.workspaces,
                basis_store: &mut fx.basis_store,
                ctx: &ctx,
                frozen: &fx.templates,
                fcf: &fx.fcf,
                training_ctx: &training_ctx,
                records: &mut fx.records,
                local_forward_passes: fx.n_scenarios,
                total_forward_passes: fx.n_scenarios,
                iteration: 2,
                fwd_offset: 0,
                event_sender: None,
                recording: None,
            };
            let _ = state.run(&mut inputs).expect("second run must not error");
        }

        assert_eq!(
            state.worker_stage_stats[0].as_ptr(),
            inner_ptr_after_first,
            "inner per-stage stats buffer must be recycled, not reallocated"
        );
        assert_eq!(
            state.worker_stage_stats[0].capacity(),
            inner_cap_after_first,
            "inner per-stage stats buffer must not grow between runs"
        );
        assert_eq!(
            state.worker_stage_stats.len(),
            len_after_first,
            "outer Vec length must be unchanged"
        );
        assert_eq!(
            state.worker_stage_stats[0].len(),
            inner_len_after_first,
            "inner Vec length must be unchanged"
        );
    }

    /// `ForwardPassState::new` pre-allocates `scenario_costs` with capacity
    /// >= `max_local_fwd` so the first iteration never needs to grow the buffer.
    #[test]
    fn forward_pass_state_scenario_costs_are_preallocated() {
        let state = ForwardPassState::new(4, 12, 8);
        assert!(
            state.scenario_costs.capacity() >= 8,
            "scenario_costs must be pre-allocated with capacity >= max_local_fwd (8), got {}",
            state.scenario_costs.capacity()
        );
    }

    /// After two `run()` calls the returned `ForwardResult.scenario_costs` must
    /// retain capacity >= `n_scenarios` on both runs, proving that the
    /// pre-allocated buffer from `new()` is used on run 1 and that run 2 does
    /// not allocate a smaller buffer (`Vec::extend` preserves existing capacity).
    #[test]
    fn forward_pass_state_run_reuses_scenario_costs_allocation() {
        let mut fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&fx.stochastic),
            horizon: &fx.horizon,
            state: &fx.state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&fx.state, fx.n_stages),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &fx.stochastic,
            initial_state: &fx.initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &fx.stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };

        let mut state = ForwardPassState::new(1, fx.n_stages, fx.n_scenarios);

        let result1 = {
            let mut inputs = ForwardPassInputs {
                workspaces: &mut fx.workspaces,
                basis_store: &mut fx.basis_store,
                ctx: &ctx,
                frozen: &fx.templates,
                fcf: &fx.fcf,
                training_ctx: &training_ctx,
                records: &mut fx.records,
                local_forward_passes: fx.n_scenarios,
                total_forward_passes: fx.n_scenarios,
                iteration: 1,
                fwd_offset: 0,
                event_sender: None,
                recording: None,
            };
            state.run(&mut inputs).expect("run 1 must not error")
        };

        assert!(
            result1.scenario_costs.capacity() >= fx.n_scenarios,
            "run 1: scenario_costs capacity {} must be >= n_scenarios {}",
            result1.scenario_costs.capacity(),
            fx.n_scenarios
        );

        let result2 = {
            let mut inputs = ForwardPassInputs {
                workspaces: &mut fx.workspaces,
                basis_store: &mut fx.basis_store,
                ctx: &ctx,
                frozen: &fx.templates,
                fcf: &fx.fcf,
                training_ctx: &training_ctx,
                records: &mut fx.records,
                local_forward_passes: fx.n_scenarios,
                total_forward_passes: fx.n_scenarios,
                iteration: 2,
                fwd_offset: 0,
                event_sender: None,
                recording: None,
            };
            state.run(&mut inputs).expect("run 2 must not error")
        };

        assert!(
            result2.scenario_costs.capacity() >= fx.n_scenarios,
            "run 2: scenario_costs capacity {} must be >= n_scenarios {}",
            result2.scenario_costs.capacity(),
            fx.n_scenarios
        );
    }

    // ── Per-entity weight-seed reset fixture (2 hydros, 1 stage) ────────────

    fn minimal_template_2_hydros() -> StageTemplate {
        StageTemplate {
            num_cols: 7,
            num_rows: 2,
            num_nz: 2,
            col_starts: vec![0, 0, 0, 0, 0, 1, 2, 2],
            row_indices: vec![0, 1],
            values: vec![1.0, 1.0],
            col_lower: vec![
                0.0,
                0.0,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
            ],
            col_upper: vec![f64::INFINITY; 7],
            objective: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            row_lower: vec![0.0, 0.0],
            row_upper: vec![0.0, 0.0],
            col_scale: Vec::new(),
            row_scale: Vec::new(),
        }
    }

    fn make_stage_1_2_hydros() -> Vec<Stage> {
        use crate::test_support::builders::{self, StageSpec};

        vec![builders::make_stage(
            0,
            StageSpec {
                season_id: Some(0),
                blocks: vec![Block {
                    index: 0,
                    name: "S".to_string(),
                    duration_hours: 744.0,
                }],
                ..StageSpec::default()
            },
        )]
    }

    #[allow(clippy::too_many_lines)]
    fn make_stochastic_context_2_hydros_1_stage(stages: &[Stage]) -> StochasticContext {
        use crate::test_support::builders::{self, BusSpec, HydroSpec};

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
        let make_hydro = |id: i32, name: &str| {
            builders::make_hydro(
                EntityId(id),
                HydroSpec {
                    name: name.to_string(),
                    max_storage_hm3: 100.0,
                    max_turbined_m3s: 100.0,
                    max_generation_mw: 100.0,
                    penalties: HydroPenalties {
                        inflow_nonnegativity_cost: 1000.0,
                        ..HydroPenalties::uniform(0.0)
                    },
                    ..HydroSpec::default()
                },
            )
        };
        let inflow_models: Vec<InflowModel> = [1_i32, 2]
            .into_iter()
            .map(|hid| InflowModel {
                hydro_id: EntityId(hid),
                stage_id: 0,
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
                    entities: vec![
                        CorrelationEntity {
                            entity_type: "inflow".to_string(),
                            id: EntityId(1),
                        },
                        CorrelationEntity {
                            entity_type: "inflow".to_string(),
                            id: EntityId(2),
                        },
                    ],
                    matrix: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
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
            .hydros(vec![make_hydro(1, "H1"), make_hydro(2, "H2")])
            .stages(stages.to_vec())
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

    /// Two hydros, one stage: hydro A carries a full-coverage weight seed
    /// (1.0), hydro B a half-coverage weight seed (0.5). After the
    /// trajectory-start reset, `ws.scratch.lag_weight_accum` must carry each
    /// hydro's OWN weight — a shared scalar would instead broadcast one value
    /// to both entities.
    #[test]
    fn forward_reset_copies_per_entity_weight_seed() {
        let state = state_layout(2, 0);
        let stages = make_stage_1_2_hydros();
        let stochastic = make_stochastic_context_2_hydros_1_stage(&stages);
        let templates = vec![minimal_template_2_hydros()];
        let initial_state = vec![0.0_f64; state.n_state];
        let fcf = FutureCostFunction::new(1, state.n_state, 1, 10, &[0_u32]);
        let horizon = HorizonMode::Finite { num_stages: 1 };

        let state_boxes = permissive_state_boxes(state.n_state, 1);
        let geometry = equipment_free_geometry(&vec![0; templates.len()]);
        let fixture =
            StageContextFixture::new(&templates, &state_boxes, &geometry).without_inflow_entries(2);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let lag_accum_seed = [0.0_f64, 0.0_f64];
        let lag_weight_seed = [1.0_f64, 0.5_f64];
        let training_ctx = TrainingContext {
            node_graph: &crate::test_support::chain_node_graph(&stochastic),
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&state, 1),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &lag_accum_seed,
            lag_weight_seed: &lag_weight_seed,
            dcs: None,
        };

        let sampler = build_forward_sampler(ForwardSamplerConfig {
            class_schemes: ClassSchemes {
                inflow: Some(SamplingScheme::InSample),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
            ctx: &stochastic,
            forward_seed: stochastic.forward_seed(),
            stages: &stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
        })
        .expect("sampler build must not error");
        let mut noise_tables = ForwardNoiseTables::default();
        sampler
            .rebuild_noise_tables(1, 1, &[], &mut noise_tables)
            .expect("test fixture never exceeds the Sobol dimension cap");

        let params = ForwardWorkerParams {
            total_forward_passes: 1,
            iteration: 1,
            fwd_offset: 0,
            root_node: NodePos(0),
            ctx: &ctx,
            frozen: &templates,
            fcf: &fcf,
            training_ctx: &training_ctx,
            sampler: &sampler,
            noise_tables: &noise_tables,
            dcs: None,
            recording: None,
        };

        let solution = LpSolution {
            objective: 0.0,
            primal: vec![0.0; 7],
            dual: vec![0.0; 2],
            reduced_costs: vec![0.0; 7],
            iterations: 0,
            solve_time_seconds: 0.0,
        };
        let mut ws = single_workspace(MockSolver::always_ok(solution), &state);
        let mut basis_store = BasisStore::new(1, 1);
        let mut basis_slices = Vec::new();
        basis_store.split_workers_into(1, 1, &mut basis_slices);
        let mut basis_slice = basis_slices.remove(0);
        let mut records: Vec<TrajectoryRecord> = vec![TrajectoryRecord::default()];
        let mut per_stage_stats = vec![SolverStatsDelta::default()];

        // Reset happens at trajectory start (t == 0), before any LP solve;
        // the mock solver's outcome is irrelevant to this assertion.
        let _ = run_forward_worker(
            &mut ws,
            &mut records,
            &mut basis_slice,
            &mut per_stage_stats,
            &params,
        );

        assert_eq!(
            ws.scratch.lag_weight_accum[0], 1.0,
            "hydro A (full coverage) weight should be 1.0, got {}",
            ws.scratch.lag_weight_accum[0]
        );
        assert_eq!(
            ws.scratch.lag_weight_accum[1], 0.5,
            "hydro B (half coverage) weight should be 0.5, got {}",
            ws.scratch.lag_weight_accum[1]
        );
    }

    // ── Declared-graph frontier resolution (branching coverage) ─────────────

    /// A root fanning into 4 leaves at stage 1. Each leaf's frontier visit
    /// must read its OWN pool id (the shared leaf pool) and node id — never a
    /// positional `nodes[t]` read, which on this declared graph would land on
    /// whichever leaf happens to occupy canonical position 1 — and its
    /// incoming state must resolve to the root's own outgoing state.
    #[test]
    fn declared_k_fan_frontier_resolves_each_leaf_own_pool_and_node_id_with_root_incoming_state() {
        use novomodelo_core::HorizonGraph;
        use novomodelo_core::temporal::{Node, PolicyGraphType, Transition};
        use novomodelo_io::StageIdResolver;

        use crate::setup::node_graph::build_node_graph;

        fn node(id: i32, stage_id: i32) -> Node {
            Node {
                id,
                stage_id,
                scenario_id: None,
                label: None,
            }
        }
        fn transition(source_id: i32, target_id: i32, probability: f64) -> Transition {
            Transition {
                source_id,
                target_id,
                probability,
                annual_discount_rate_override: None,
            }
        }

        let stochastic = make_stochastic_context_2_stages();
        let study_stage_ids = [0_i32, 1_i32];
        let resolver = StageIdResolver::from_study_stage_ids(&study_stage_ids);
        let graph = HorizonGraph {
            graph_type: PolicyGraphType::FiniteHorizon,
            annual_discount_rate: 0.0,
            nodes: vec![node(0, 0), node(1, 1), node(2, 1), node(3, 1), node(4, 1)],
            transitions: vec![
                transition(0, 1, 0.25),
                transition(0, 2, 0.25),
                transition(0, 3, 0.25),
                transition(0, 4, 0.25),
            ],
            stage_discount_rate_overrides: std::collections::BTreeMap::new(),
            season_map: None,
        };
        let node_graph = build_node_graph(&graph, 2, &resolver, &stochastic)
            .expect("declared K-fan graph must build");

        let root = NodePos(0);
        let leaves: Vec<NodePos> = node_graph.stage_frontier(StageIdx(1)).collect();
        assert_eq!(leaves.len(), 4, "all 4 leaves must be alive at stage 1");

        let expected_leaf_pool = node_graph.nodes[leaves[0]].pool_id;
        assert_ne!(
            expected_leaf_pool, node_graph.nodes[root].pool_id,
            "the shared leaf pool must differ from the root's own pool"
        );
        let leaf_node_ids: Vec<NodeId> = leaves.iter().map(|&l| node_graph.node_ids[l]).collect();
        assert_eq!(
            leaf_node_ids,
            vec![NodeId(1), NodeId(2), NodeId(3), NodeId(4)],
            "each leaf must resolve its OWN declared node id"
        );

        let root_state = vec![7.0_f64, 8.0_f64];
        let num_stages = 2_usize;
        let mut worker_records: Vec<TrajectoryRecord> = (0..num_stages)
            .map(|_| TrajectoryRecord::default())
            .collect();
        worker_records[0].state = root_state.clone();
        worker_records[0].node_id = node_graph.node_ids[root];

        for &leaf in &leaves {
            assert_eq!(
                node_graph.nodes[leaf].pool_id, expected_leaf_pool,
                "leaf {leaf} must read its own pool_id (the shared leaf pool)"
            );

            let parent = node_graph.node_parent(leaf);
            assert_eq!(
                parent,
                Some(root),
                "leaf {leaf}'s parent must resolve to the root"
            );
            let parent_stage = node_graph.nodes[parent.unwrap()].stage;
            assert_eq!(
                worker_records[parent_stage.0].state, root_state,
                "leaf {leaf}'s incoming state must equal the root's own outgoing state"
            );
        }
    }

    /// A full `run_forward_worker` pass over a declared K-fan: each
    /// trajectory's recorded leaf must equal `select_transition_child`'s own
    /// pinned-seed choice for that trajectory's `(iteration, global_scenario)`
    /// — never a stage-uniform node — and the pinned range must resolve more
    /// than one leaf, proving the walk is not collapsed to one node per
    /// stage (the exact restriction the singleton-frontier resolver used to
    /// impose).
    // Rationale: a real `run_forward_worker` call needs the full fixture
    // (graph, LP template, sampler, workspace) the sibling declared-K-fan
    // test above builds by hand; splitting the assembly out would scatter a
    // single-use fixture across helpers with no other caller.
    #[allow(clippy::too_many_lines)]
    #[test]
    fn run_forward_worker_k_fan_pinned_trajectories_match_selected_transitions() {
        use novomodelo_core::HorizonGraph;
        use novomodelo_core::temporal::{Node, PolicyGraphType, Transition};
        use novomodelo_io::StageIdResolver;

        use crate::setup::node_graph::build_node_graph;

        fn node(id: i32, stage_id: i32) -> Node {
            Node {
                id,
                stage_id,
                scenario_id: None,
                label: None,
            }
        }
        fn transition(source_id: i32, target_id: i32, probability: f64) -> Transition {
            Transition {
                source_id,
                target_id,
                probability,
                annual_discount_rate_override: None,
            }
        }

        let stochastic = make_stochastic_context_2_stages();
        let study_stage_ids = [0_i32, 1_i32];
        let resolver = StageIdResolver::from_study_stage_ids(&study_stage_ids);
        let graph = HorizonGraph {
            graph_type: PolicyGraphType::FiniteHorizon,
            annual_discount_rate: 0.0,
            nodes: vec![node(0, 0), node(1, 1), node(2, 1), node(3, 1), node(4, 1)],
            transitions: vec![
                transition(0, 1, 0.25),
                transition(0, 2, 0.25),
                transition(0, 3, 0.25),
                transition(0, 4, 0.25),
            ],
            stage_discount_rate_overrides: std::collections::BTreeMap::new(),
            season_map: None,
        };
        let node_graph = build_node_graph(&graph, 2, &resolver, &stochastic)
            .expect("declared K-fan graph must build");
        let root = NodePos(0);

        let state = state_layout(1, 0);
        let templates = vec![minimal_template_1_0(); 2];
        let initial_state = vec![0.0_f64; state.n_state];
        let fcf = FutureCostFunction::new(
            node_graph.n_pools,
            state.n_state,
            2,
            10,
            &vec![0; node_graph.n_pools],
        );
        let horizon = HorizonMode::Finite { num_stages: 2 };
        let state_boxes = permissive_state_boxes(state.n_state, 2);
        let geometry = equipment_free_geometry(&vec![0; templates.len()]);
        let fixture =
            StageContextFixture::new(&templates, &state_boxes, &geometry).without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let stages = make_stages_2();
        let training_ctx = TrainingContext {
            node_graph: &node_graph,
            horizon: &horizon,
            state: &state,
            cut_state_layouts: &all_enabled_cut_state_layouts(&state, node_graph.n_pools),
            study_dims: &study_dims,
            inflow_method: &InflowNonNegativityMethod::None,
            inflow_residual: InflowResidualDistribution::Normal,
            stochastic: &stochastic,
            initial_state: &initial_state,
            inflow_scheme: SamplingScheme::InSample,
            load_scheme: SamplingScheme::InSample,
            ncs_scheme: SamplingScheme::InSample,
            stages: &stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
            lag_accum_seed: &[],
            lag_weight_seed: &[],
            dcs: None,
        };
        let sampler = build_forward_sampler(ForwardSamplerConfig {
            class_schemes: ClassSchemes {
                inflow: Some(SamplingScheme::InSample),
                load: Some(SamplingScheme::InSample),
                ncs: Some(SamplingScheme::InSample),
            },
            ctx: &stochastic,
            forward_seed: stochastic.forward_seed(),
            stages: &stages,
            historical_library: None,
            external_inflow_library: None,
            external_load_library: None,
            external_ncs_library: None,
        })
        .expect("sampler build must not error");

        let forward_passes = 6_usize;
        let pinned_iteration = 3_u64;
        let mut noise_tables = ForwardNoiseTables::default();
        sampler
            .rebuild_noise_tables(
                u32::try_from(pinned_iteration).expect("fits u32"),
                u32::try_from(forward_passes).expect("fits u32"),
                &[],
                &mut noise_tables,
            )
            .expect("test fixture never exceeds the Sobol dimension cap");
        let params = ForwardWorkerParams {
            total_forward_passes: forward_passes,
            iteration: pinned_iteration,
            fwd_offset: 0,
            root_node: root,
            ctx: &ctx,
            frozen: &templates,
            fcf: &fcf,
            training_ctx: &training_ctx,
            sampler: &sampler,
            noise_tables: &noise_tables,
            dcs: None,
            recording: None,
        };

        let mut ws = single_workspace(MockSolver::always_ok(fixed_solution_1_0()), &state);
        // Basis store axis is NODE: the K-fan visits leaf nodes at positions
        // beyond `num_stages`, so the store must span every node, not the stages.
        let mut basis_store = BasisStore::new(forward_passes, node_graph.nodes.len());
        let mut basis_slices = Vec::new();
        basis_store.split_workers_into(forward_passes, 1, &mut basis_slices);
        let mut basis_slice = basis_slices.remove(0);
        let mut records: Vec<TrajectoryRecord> = (0..forward_passes * 2)
            .map(|_| TrajectoryRecord::default())
            .collect();
        let mut per_stage_stats = vec![SolverStatsDelta::default(); 2];

        run_forward_worker(
            &mut ws,
            &mut records,
            &mut basis_slice,
            &mut per_stage_stats,
            &params,
        )
        .expect("run_forward_worker must not error");

        let successors = &node_graph.successors[root];
        let weights: Vec<f64> = successors.iter().map(|s| s.probability).collect();
        let mut resolved_leaves: std::collections::BTreeSet<NodeId> =
            std::collections::BTreeSet::new();
        #[allow(clippy::cast_possible_truncation)]
        let pinned_iteration_u32 = pinned_iteration as u32;
        for m in 0..forward_passes {
            #[allow(clippy::cast_possible_truncation)]
            let global_scenario = m as u32;
            let expected_idx = select_transition_child(
                pinned_iteration_u32,
                global_scenario,
                0,
                weights.iter().copied(),
            );
            let expected_leaf_node_id = node_graph.node_ids[successors[expected_idx].child];

            assert_eq!(
                records[m * 2].node_id,
                node_graph.node_ids[root],
                "trajectory {m}'s stage-0 record must carry the root's own node id"
            );
            assert_eq!(
                records[m * 2 + 1].node_id,
                expected_leaf_node_id,
                "trajectory {m}'s recorded leaf must match select_transition_child's own \
                 pinned-seed choice"
            );
            resolved_leaves.insert(expected_leaf_node_id);
        }
        assert!(
            resolved_leaves.len() > 1,
            "the pinned iteration/scenario range must resolve more than one leaf, or this \
             test cannot distinguish a per-trajectory walk from a collapsed stage-uniform one"
        );
    }

    // ── No graph-shape dispatch in the forward path ──────────────────────────

    /// The forward path carries no graph-shape dispatch — chain parity is
    /// degeneracy (the node-native path running on the one-node-per-stage
    /// graph), never a shape-selected fork. Banned tokens are
    /// assembled from char arrays so this check is not itself a false-positive
    /// hit for the same predicate it looks for.
    #[test]
    fn forward_path_has_no_shape_selected_layout_branch() {
        let banned: Vec<String> = vec![
            ['i', 's', '_', 'c', 'h', 'a', 'i', 'n'].iter().collect(),
            [
                'n', 'o', 'd', 'e', 's', '.', 'i', 's', '_', 'e', 'm', 'p', 't', 'y', '(', ')',
            ]
            .iter()
            .collect(),
            [
                'g', 'r', 'a', 'p', 'h', '.', 'i', 's', '_', 'n', 'o', 'n', 'e', '(', ')',
            ]
            .iter()
            .collect(),
        ];
        let sources: [(&str, &str); 3] = [
            (
                "forward_pass_state.rs",
                include_str!("forward_pass_state.rs"),
            ),
            ("forward/mod.rs", include_str!("forward/mod.rs")),
            (
                "forward/stage_solve.rs",
                include_str!("forward/stage_solve.rs"),
            ),
        ];
        for (name, src) in sources {
            for token in &banned {
                assert!(
                    !src.contains(token.as_str()),
                    "{name}: forward path must not branch on a graph-shape predicate ({token})"
                );
            }
        }
    }

    // ── `require_terminal_node` validates the terminal stage ────────────────

    /// Build a minimal 2-stage chain `TrainingContext` (pool id == stage) for
    /// the `require_terminal_node` fixture below; only the `node_graph`/
    /// `horizon` fields it reads matter.
    fn terminal_boundary_test_ctx<'a>(
        stochastic: &'a StochasticContext,
        node_graph: &'a crate::setup::node_graph::NodeGraph,
        state: &'a StateSpace,
        cut_state_layouts: &'a [crate::lp::indexer::CutStateProjection],
        stages: &'a [Stage],
        study_dims: &'a StudyDimensions,
        initial_state: &'a [f64],
    ) -> TrainingContext<'a> {
        TrainingContext {
            node_graph,
            horizon: &HorizonMode::Finite { num_stages: 2 },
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
        }
    }

    /// `require_terminal_node` accepts a zero-stage horizon — there is no
    /// terminal stage to require.
    #[test]
    fn require_terminal_node_accepts_a_zero_stage_horizon() {
        let stochastic = make_stochastic_context_2_stages();
        let node_graph = crate::test_support::chain_node_graph(&stochastic);
        let state = state_layout(1, 0);
        let stages = make_stages_2();
        let study_dims = study_dims();
        let initial_state = vec![0.0; state.n_state];
        let layouts = all_enabled_cut_state_layouts(&state, node_graph.n_pools);
        let training_ctx = TrainingContext {
            horizon: &HorizonMode::Finite { num_stages: 0 },
            ..terminal_boundary_test_ctx(
                &stochastic,
                &node_graph,
                &state,
                &layouts,
                &stages,
                &study_dims,
                &initial_state,
            )
        };

        assert!(
            ForwardPassState::require_terminal_node(&training_ctx).is_ok(),
            "a zero-stage horizon never reaches the alive-node check"
        );
    }

    #[test]
    fn a_rank_with_fewer_passes_than_store_rows_keeps_each_scenario_basis_in_its_own_row() {
        let ranks = RankDistribution::new(&RankStub::of_two(1), 5);
        assert!(
            ranks.my_actual_fwd < ranks.max_local_fwd,
            "the fixture must leave this rank a row with no forward pass"
        );
        let n_workers = 2;
        let fx = ForwardFixture::new();
        let state_boxes = permissive_state_boxes(fx.state.n_state, fx.n_stages);
        let geometry = equipment_free_geometry(&vec![0; fx.templates.len()]);
        let fixture = StageContextFixture::new(&fx.templates, &state_boxes, &geometry)
            .without_inflow_entries(1);
        let ctx = fixture.ctx();
        let study_dims = study_dims();
        let node_graph = crate::test_support::chain_node_graph(&fx.stochastic);
        let layouts = all_enabled_cut_state_layouts(&fx.state, fx.n_stages);
        let training_ctx = terminal_boundary_test_ctx(
            &fx.stochastic,
            &node_graph,
            &fx.state,
            &layouts,
            &fx.stages,
            &study_dims,
            &fx.initial_state,
        );

        let mut workspaces: Vec<SolverWorkspace<MockSolver>> = (0..n_workers)
            .map(|w| {
                let mut ws =
                    single_workspace(MockSolver::always_ok(fixed_solution_1_0()), &fx.state);
                ws.worker_id = i32::try_from(w).expect("worker id fits i32");
                ws
            })
            .collect();
        let mut basis_store = BasisStore::new(ranks.max_local_fwd, fx.n_stages);
        let mut records: Vec<TrajectoryRecord> = (0..ranks.my_actual_fwd * fx.n_stages)
            .map(|_| TrajectoryRecord::default())
            .collect();

        let mut state = ForwardPassState::new(n_workers, fx.n_stages, ranks.max_local_fwd);
        let mut inputs = ForwardPassInputs {
            workspaces: &mut workspaces,
            basis_store: &mut basis_store,
            ctx: &ctx,
            frozen: &fx.templates,
            fcf: &fx.fcf,
            training_ctx: &training_ctx,
            records: &mut records,
            local_forward_passes: ranks.my_actual_fwd,
            total_forward_passes: ranks.num_total_forward_passes,
            iteration: 1,
            fwd_offset: ranks.my_fwd_offset,
            event_sender: None,
            recording: None,
        };
        let _ = state.run(&mut inputs).expect("forward pass must not error");

        for t in 0..fx.n_stages {
            for m in 0..ranks.my_actual_fwd {
                assert!(
                    basis_store.get(m, NodePos(t)).is_some(),
                    "scenario {m} must store its stage-{t} basis in row {m}"
                );
            }
            for m in ranks.my_actual_fwd..ranks.max_local_fwd {
                assert!(
                    basis_store.get(m, NodePos(t)).is_none(),
                    "row {m} has no forward pass on this rank and must stay empty"
                );
            }
        }
    }
}
