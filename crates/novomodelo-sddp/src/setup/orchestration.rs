//! Orchestration methods: train, simulate, and workspace pool construction.

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{Sender, SyncSender};

use chrono::NaiveDate;
use novomodelo_comm::Communicator;
use novomodelo_core::{HydroPastDefluence, TrainingEvent};
use novomodelo_io::TrainingOutput;
use novomodelo_io::config::DualsExportConfig;
use novomodelo_solver::{ActiveProfile, SolverError, SolverInterface, StageTemplate};
use novomodelo_stochastic::LibraryDraw;

use crate::{
    EnergyConversionSet,
    config::{CutManagementConfig, EventConfig, LoopConfig, TrainingConfig},
    error::SddpError,
    hydro_models::ProductionModelSet,
    simulation::{
        SimulationOutputSpec, SimulationTailrace, StudyExtractionInputs, TransitSeedInputs,
        error::SimulationError, extraction::TransitSeedArc, pipeline::SimulationRunResult,
        types::SimulationScenarioResult,
    },
    solve::solver_phase::SolverProfiles,
    training::{TrainingOutcome, TrainingResult},
    training_session::TrainingSession,
    workspace::{
        CapturedBasis, NoisePreallocation, SolverWorkspace, WorkspacePool, WorkspaceSizing,
    },
};

use super::node_graph::pool_fill_basis_cache;
use super::{
    ExtendedStageDates, ForwardCapture, SimulationCountRequest, SolveInputs, StudySetup, Traversal,
};
use crate::build_training_output;
use crate::simulation::pipeline::run_simulation;
use crate::simulation::state::SimulationInputs;

impl StudySetup {
    /// Execute the training loop. Mutates `self.fcf` to store generated cuts.
    ///
    /// # Errors
    ///
    /// Returns `SddpError::Infeasible`, `SddpError::Solver`, or
    /// `SddpError::Communication` on LP, solver, or MPI failure.
    #[expect(
        clippy::redundant_closure_for_method_calls,
        reason = "the method path does not infer the session lifetime as higher-ranked"
    )]
    pub fn train<S, C: Communicator>(
        &mut self,
        solver: &mut S,
        comm: &C,
        n_threads: usize,
        solver_factory: impl Fn() -> Result<S, SolverError>,
        event_sender: Option<Sender<TrainingEvent>>,
        shutdown_flag: Option<&Arc<AtomicUsize>>,
    ) -> Result<TrainingOutcome, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let solver_profiles = SolverProfiles {
            forward: self.forward_profile,
            backward: self.backward_profile,
            backward_scheduler: self.backward_scheduler,
            hardest_first_claim_order: self.hardest_first_claim_order,
            #[cfg(any(test, feature = "test-support"))]
            bypass_solve_caches: false,
        };
        self.with_training_session(
            solver,
            comm,
            n_threads,
            solver_factory,
            event_sender,
            shutdown_flag,
            solver_profiles,
            |session| session.run_to_completion(),
        )
    }

    /// Test-support hook: [`Self::train`] with an explicit [`SolverProfiles`]
    /// override, bypassing the config-resolved `self.forward_profile`/
    /// `self.backward_profile`. Exists to force a low `simplex_iteration_limit`
    /// for the retry-armed determinism gate — a value the config surface
    /// deliberately does not expose (see `PhaseSolverProfileConfig`).
    ///
    /// # Errors
    ///
    /// Returns `SddpError::Infeasible`, `SddpError::Solver`, or
    /// `SddpError::Communication` on LP, solver, or MPI failure.
    #[cfg(any(test, feature = "test-support"))]
    #[expect(
        clippy::redundant_closure_for_method_calls,
        reason = "the method path does not infer the session lifetime as higher-ranked"
    )]
    pub fn train_with_solver_profiles<S, C: Communicator>(
        &mut self,
        solver: &mut S,
        comm: &C,
        n_threads: usize,
        solver_factory: impl Fn() -> Result<S, SolverError>,
        solver_profiles: SolverProfiles,
    ) -> Result<TrainingOutcome, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        self.with_training_session(
            solver,
            comm,
            n_threads,
            solver_factory,
            None,
            None,
            solver_profiles,
            |session| session.run_to_completion(),
        )
    }

    /// Starts a [`TrainingSession`] over this setup and hands it to `run`.
    ///
    /// # Errors
    ///
    /// Returns the session start's error, or `run`'s.
    pub(crate) fn with_training_session<S, C: Communicator, R>(
        &mut self,
        solver: &mut S,
        comm: &C,
        n_threads: usize,
        solver_factory: impl Fn() -> Result<S, SolverError>,
        event_sender: Option<Sender<TrainingEvent>>,
        shutdown_flag: Option<&Arc<AtomicUsize>>,
        solver_profiles: SolverProfiles,
        run: impl FnOnce(TrainingSession<'_, S, C>) -> Result<R, SddpError>,
    ) -> Result<R, SddpError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let training_config = TrainingConfig {
            loop_config: LoopConfig {
                forward_passes: self.loop_params.forward_passes,
                training_enumerated: self.loop_params.training_enumerated,
                max_iterations: self.loop_params.max_iterations,
                start_iteration: self.loop_params.start_iteration,
                resume_lower_bound_history: self.loop_params.resume_lower_bound_history.clone(),
                n_fwd_threads: n_threads,
                stopping_rules: self.loop_params.stopping_rules.clone(),
                storage_grid: self.loop_params.storage_grid.clone(),
            },
            cut_management: CutManagementConfig {
                cut_selection: self.inputs.cut_management.cut_selection.clone(),
                budget: self.inputs.cut_management.budget,
                cut_activity_tolerance: self.inputs.cut_management.cut_activity_tolerance,
                risk_measures: self.inputs.cut_management.risk_measures.clone(),
            },
            events: EventConfig {
                event_sender,
                periodic_checkpoint: self.periodic_checkpoint.clone(),
                shutdown_flag: shutdown_flag.map(Arc::clone),
                export_states: self.events.export_states,
            },
        };

        let stage_ctx = self.inputs.stage_ctx();
        let training_ctx = self.inputs.training_ctx();

        let mut session = TrainingSession::start(
            solver,
            training_config,
            &mut self.fcf,
            &stage_ctx,
            &training_ctx,
            comm,
            solver_factory,
            std::mem::take(&mut self.loaded),
            solver_profiles,
        )?;
        if let Some(capture) = self.forward_capture.clone() {
            let extraction = stage_extraction_of(
                &self.inputs,
                &self.simulation_tailrace,
                &self.energy_conversion,
                &self.hydro_min_storage_hm3,
                &self.extended_stage_dates,
                &self.duals_export,
                &self.hydro_models.production,
            );
            let transit_seed = transit_seed_inputs_of(
                &self.study_stage_dates,
                &self.transit_seed_arcs,
                &self.past_defluences,
            );
            match capture {
                ForwardCapture::Export(export) => {
                    session.attach_forward_export(export, extraction, transit_seed);
                }
                #[cfg(any(test, feature = "test-support"))]
                ForwardCapture::Recorder(recorder) => {
                    session.attach_forward_recorder(recorder, extraction, transit_seed);
                }
            }
        }
        run(session)
    }

    /// Run simulation using the trained future cost function.
    ///
    /// The caller provides channels, event sender, and thread management.
    /// `frozen_templates` is used only when it holds the cuts of
    /// [`simulation_cut_set`](Self::simulation_cut_set); otherwise, and with
    /// `None`, simulation builds its own templates from that set.
    /// `stage_bases` enables warm-start; pass `&[]` for cold-start.
    ///
    /// # Errors
    ///
    /// Returns `SimulationError` on LP infeasibility, solver failure, channel closure,
    /// or if `frozen_templates.len() != n_pools`.
    pub fn simulate<S, C: Communicator>(
        &self,
        workspaces: &mut [SolverWorkspace<S>],
        comm: &C,
        result_tx: &SyncSender<SimulationScenarioResult>,
        event_sender: Option<Sender<TrainingEvent>>,
        frozen_templates: Option<&[StageTemplate]>,
        stage_bases: &[Option<CapturedBasis>],
    ) -> Result<SimulationRunResult, SimulationError>
    where
        S: SolverInterface<Profile = ActiveProfile> + Send,
    {
        let stage_ctx = self.stage_ctx();
        let training_ctx = self.simulation_ctx();
        let is_enumerated = matches!(self.simulation_count, SimulationCountRequest::Enumerated);
        let traversal = Traversal::resolve(
            &self.inputs.node_graph,
            is_enumerated,
            self.simulation_config().n_scenarios,
        );

        // Pool-fill confined to this simulate-local buffer: the source cache
        // (and any checkpoint exported from it) stays sparse, so a warm-start
        // resume-training reseeds only genuine captures — never a filled leaf.
        let filled_bases: Option<Vec<Option<CapturedBasis>>> = is_enumerated.then(|| {
            let mut owned = stage_bases.to_vec();
            pool_fill_basis_cache(
                &mut owned,
                &self.inputs.node_graph.node_pool_ids(),
                &self.inputs.node_graph.node_ids,
            );
            owned
        });
        let stage_bases = filled_bases.as_deref().unwrap_or(stage_bases);

        let output = SimulationOutputSpec {
            result_tx,
            event_sender,
            extraction: self.stage_extraction(),
            transit_seed: self.transit_seed_inputs(),
        };

        run_simulation(&mut SimulationInputs {
            workspaces,
            ctx: &stage_ctx,
            fcf: &self.fcf,
            training_ctx: &training_ctx,
            config: self.simulation_config(),
            output,
            frozen_templates,
            cut_set: self.simulation_cut_set,
            node_bases: stage_bases,
            comm,
            traversal: &traversal,
            library_draw: match self.simulation_count {
                SimulationCountRequest::Replay => LibraryDraw::ScenarioIndex,
                SimulationCountRequest::Sampled | SimulationCountRequest::Enumerated => {
                    LibraryDraw::Hashed
                }
            },
        })
    }

    /// The study-level inputs per-stage result extraction reads.
    #[must_use]
    pub fn stage_extraction(&self) -> StudyExtractionInputs<'_> {
        stage_extraction_of(
            &self.inputs,
            &self.simulation_tailrace,
            &self.energy_conversion,
            &self.hydro_min_storage_hm3,
            &self.extended_stage_dates,
            &self.duals_export,
            &self.hydro_models.production,
        )
    }

    /// The study-level inputs the per-scenario rolling-seed emitter reads.
    #[must_use]
    pub fn transit_seed_inputs(&self) -> TransitSeedInputs<'_> {
        transit_seed_inputs_of(
            &self.study_stage_dates,
            &self.transit_seed_arcs,
            &self.past_defluences,
        )
    }

    /// Convert [`TrainingResult`] and events into training output.
    #[must_use]
    pub fn build_training_output(
        &self,
        result: &TrainingResult,
        events: &[TrainingEvent],
    ) -> TrainingOutput {
        build_training_output(
            result,
            events,
            &self.fcf,
            self.loop_params.training_enumerated,
        )
    }

    /// Create a [`WorkspacePool`] of `n_threads` workspaces sized for this study, with the
    /// backward sweep's scratch reserved for the widest resident pool. It serves simulation and
    /// any caller that sweeps backward outside a training session; it holds no forward-trial
    /// scratch.
    ///
    /// # Errors
    ///
    /// Returns `SolverError` if solver creation fails.
    ///
    /// # Panics
    ///
    /// Panics if `comm.rank() > i32::MAX`. MPI world sizes are bounded well
    /// below this on all real systems.
    #[expect(
        clippy::expect_used,
        reason = "an MPI rank is a C int, so its i32 conversion cannot fail"
    )]
    pub fn create_workspace_pool<S: SolverInterface + Send, C: Communicator>(
        &self,
        comm: &C,
        n_threads: usize,
        solver_factory: impl Fn() -> Result<S, SolverError>,
    ) -> Result<WorkspacePool<S>, SolverError> {
        let rank = i32::try_from(comm.rank()).expect("MPI rank fits in i32");
        let sizing = WorkspaceSizing {
            max_openings: (0..self.inputs.stage_data.stage_templates.templates.len())
                .map(|t| self.inputs.stochastic.opening_tree().n_openings(t))
                .max()
                .unwrap_or(0),
            initial_pool_capacity: 0,
            max_local_fwd: 0,
            noise: NoisePreallocation::OnDemand,
        };
        let mut pool = WorkspacePool::try_new(
            rank,
            n_threads,
            &self.training_ctx(),
            &self.stage_ctx(),
            sizing,
            solver_factory,
        )?;
        // Always pre-size scratch bases — basis reconstruction runs
        // unconditionally on every forward/backward apply with a stored basis.
        let templates = &self.inputs.stage_data.stage_templates.templates;
        let max_cols = templates.iter().map(|t| t.num_cols).max().unwrap_or(0);
        let max_rows = templates.iter().map(|t| t.num_rows).max().unwrap_or(0);
        pool.resize_scratch_bases(max_cols, max_rows);
        let max_pool_capacity = self.fcf.pools.iter().map(|p| p.capacity).max().unwrap_or(0);
        pool.reserve_pool_scratch(&self.training_ctx(), sizing, max_pool_capacity);
        pool.reserve_backward_scratch(&self.training_ctx(), sizing, &self.backward_scheduler);
        Ok(pool)
    }
}

/// [`StudySetup::stage_extraction`] over borrowed fields, so a caller holding a disjoint
/// `&mut` field of the setup can build it.
fn stage_extraction_of<'a>(
    inputs: &'a SolveInputs,
    tailrace: &'a SimulationTailrace,
    energy_conversion: &'a EnergyConversionSet,
    hydro_min_storage_hm3: &'a [f64],
    extended_stage_dates: &'a ExtendedStageDates,
    duals_export: &'a DualsExportConfig,
    production_models: &'a ProductionModelSet,
) -> StudyExtractionInputs<'a> {
    StudyExtractionInputs {
        block_hours_per_stage: &inputs.stage_data.stage_templates.block_hours_per_stage,
        entity_counts: &inputs.stage_data.entity_counts,
        generic_constraint_row_entries: &inputs
            .stage_data
            .stage_templates
            .generic_constraint_row_entries,
        hydro_cell_index: &inputs.stage_data.hydro_cell_index,
        pumping_consumption_mw_per_m3s: &inputs.stage_data.pumping_consumption_mw_per_m3s,
        contract_prices_per_stage: &inputs.stage_data.contract_prices_per_stage,
        line_capacities_per_stage: &inputs.stage_data.line_capacities_per_stage,
        delivery_total_hours: inputs.stage_data.time_value.calendar().total_hours(),
        contract_slots: &inputs.stage_data.contract_slots,
        diversion_upstream: &inputs.stage_data.stage_templates.diversion_upstream,
        tailrace,
        hydro_productivities_per_stage: &inputs
            .stage_data
            .stage_templates
            .hydro_productivities_per_stage,
        energy_conversion,
        hydro_min_storage_hm3,
        extended_stage_dates,
        duals_export,
        production_models,
    }
}

/// [`StudySetup::transit_seed_inputs`] over borrowed fields, so a caller holding a disjoint
/// `&mut` field of the setup can build it.
fn transit_seed_inputs_of<'a>(
    study_stage_dates: &'a [(NaiveDate, NaiveDate)],
    transit_seed_arcs: &'a [TransitSeedArc],
    past_defluences: &'a [HydroPastDefluence],
) -> TransitSeedInputs<'a> {
    TransitSeedInputs {
        study_stage_dates,
        transit_seed_arcs,
        past_defluences,
    }
}
