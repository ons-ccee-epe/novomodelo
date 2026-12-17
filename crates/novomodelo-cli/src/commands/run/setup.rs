//! Case-load, communicator setup, broadcast, and pre-training phases for `novomodelo run`.
//!
//! Rank 0 loads from disk; `System` and config are broadcast to all ranks, which
//! then build `StudySetup` from the shared data. Hydro model preprocessing is the
//! exception: it is not broadcast. Rank 0 reuses the artifacts
//! `load_case_with_artifacts` already parsed (`prepare_hydro_models_from_artifacts`);
//! non-root ranks independently re-read the case directory from disk
//! (`prepare_hydro_models`), relying on a shared filesystem instead.

use std::path::Path;

use console::Term;

use novomodelo_comm::{Communicator, TopologyProvider, create_communicator, min_max_across_ranks};
use novomodelo_core::ScalarParameter;
use novomodelo_core::System;
use novomodelo_io::BroadcastScalarParameter;
use novomodelo_io::Config;
use novomodelo_io::PolicyMode;
use novomodelo_io::SetupTimings;
use novomodelo_io::constraints::ScenarioLayer;
use novomodelo_io::load_case_with_artifacts;
use novomodelo_io::parse_config;
use novomodelo_io::remove_conditional_training_outputs;
use novomodelo_io::remove_simulation_outputs;
use novomodelo_io::remove_success_marker;
use novomodelo_io::write_hydro_model_summary;
use novomodelo_io::write_provenance_report;
use novomodelo_io::write_scaling_report;
use novomodelo_sddp::EstimationPath;
use novomodelo_sddp::HydroFitTimings;
use novomodelo_sddp::build_post_study_provenance;
use novomodelo_sddp::build_provenance_report;
use novomodelo_sddp::hydro_models::prepare_hydro_models_from_artifacts;
use novomodelo_sddp::policy::orchestration::export_stochastic_artifacts;
use novomodelo_sddp::reconcile_global_ok;
use novomodelo_sddp::{
    CorrelationOrigin, EstimationReport, PrepareHydroModelsResult, PrepareStochasticResult,
    StudySetup, build_hydro_model_summary, build_stochastic_context_for_study,
    prepare_hydro_models, prepare_stochastic, resolve_boundary_state_requirements,
    setup::StudyParams,
};
use novomodelo_solver::active_solver_name;
use novomodelo_solver::active_solver_version;
use novomodelo_stochastic::HistoricalScenarioLibrary;
use novomodelo_stochastic::context::OpeningTree;
use novomodelo_stochastic::provenance::ComponentProvenance;

use crate::error::CliError;
use crate::i18n::{Active as T, CommandText, ErrorText};

use crate::commands::broadcast::{
    BroadcastConfig, BroadcastOpeningTree, broadcast_value, stopping_rules_from_broadcast,
};
use crate::commands::resolve_output_dir;

use super::{RunArgs, RunContext};
use crate::banner::print_banner;
use crate::progress::RenderMode;
use crate::progress::resolve_term_width;
use crate::summary::print_execution_topology;
use crate::summary::print_hydro_model_summary;
use crate::summary::print_provenance_summary;
use crate::summary::print_setup_summary;

pub(super) fn resolve_thread_count(cli_threads: Option<u32>) -> usize {
    match cli_threads {
        Some(n) => n as usize,
        None => 1,
    }
}

/// Values loaded on rank 0 by [`load_case_and_config`]. `timings` leaves
/// `broadcast_seconds` zero; [`broadcast_and_build_setup`] fills it after the
/// broadcast region runs.
struct LoadCaseResult {
    prepared: PrepareStochasticResult,
    hydro_models: PrepareHydroModelsResult,
    bcast: BroadcastConfig,
    config: Config,
    scalar_parameters: Vec<ScalarParameter>,
    generic_scenario: ScenarioLayer,
    timings: SetupTimings,
}

/// Load case and config on rank 0, capturing errors for MPI collective participation.
fn load_case_and_config(
    args: &RunArgs,
    output_dir: &Path,
    quiet: bool,
    out: &Term,
) -> Result<LoadCaseResult, CliError> {
    if !args.case_dir.exists() {
        return Err(CliError::Io {
            source: std::io::Error::new(std::io::ErrorKind::NotFound, T::CASE_DIR_DOES_NOT_EXIST),
            context: args.case_dir.display().to_string(),
        });
    }
    if !quiet {
        let _ = out.write_line(&T.loading_case(args.case_dir.display()));
    }
    let mut timings = SetupTimings::default();

    let load_start = std::time::Instant::now();
    let novomodelo_io::LoadedCase { system, artifacts } = load_case_with_artifacts(&args.case_dir)?;
    let config_path = args.case_dir.join("config.json");
    let config = parse_config(&config_path)?;
    config
        .policy
        .check_dir(&config_path, output_dir, config.policy_dir_intent())?;
    timings.load_seconds = load_start.elapsed().as_secs_f64();

    // Resolved once on rank 0 and carried on the broadcast config, so the state
    // layout and the boundary-load reject see identical requirements on every rank.
    let boundary_requirements =
        resolve_boundary_state_requirements(&args.case_dir, &config, &system)?;
    if !quiet && let Some(d) = boundary_requirements.inflow_lag_depth() {
        let _ = out.write_line(&T.boundary_inflow_lag_depth(d));
    }

    let mut bcast = BroadcastConfig::from_config(&config)?;
    bcast.boundary = boundary_requirements;

    let stochastic_start = std::time::Instant::now();
    let prepared = prepare_stochastic(
        system,
        &args.case_dir,
        &artifacts,
        &config,
        bcast.seed,
        &bcast.training_source,
        bcast.boundary.inflow_lag_depth(),
    )?;
    timings.stochastic_fit_seconds = stochastic_start.elapsed().as_secs_f64();

    let mut hydro_timings = HydroFitTimings::default();
    let hydro_models = prepare_hydro_models_from_artifacts(
        &prepared.system,
        &artifacts,
        config.exports.fpha_deviation_points,
        Some(&mut hydro_timings),
    )?;
    timings.production_fit_seconds = hydro_timings.production_fit_seconds;
    timings.evaporation_fit_seconds = hydro_timings.evaporation_fit_seconds;

    Ok(LoadCaseResult {
        prepared,
        hydro_models,
        bcast,
        config,
        scalar_parameters: artifacts.scalar_parameters,
        generic_scenario: artifacts.generic_scenario,
        timings,
    })
}

/// Output of [`broadcast_and_build_setup`]. `root_*` fields are `Some` only on
/// rank 0 (used for output writing); the flag fields are broadcast from rank 0.
pub(super) struct LoadBroadcastResult {
    pub(super) system: System,
    pub(super) setup: StudySetup,
    pub(super) root_config: Option<Config>,
    pub(super) root_estimation_report: Option<EstimationReport>,
    pub(super) root_estimation_path: Option<EstimationPath>,
    pub(super) root_correlation_origin: Option<CorrelationOrigin>,
    pub(super) training_enabled: bool,
    pub(super) policy_mode: PolicyMode,
    /// `None` on non-root ranks, which reconstruct setup independently and never
    /// write metadata.
    pub(super) setup_timings: Option<SetupTimings>,
}

/// Set up the communicator, terminal, rayon pool, and resolve the output directory.
pub(super) fn setup_communicator(
    args: &RunArgs,
) -> Result<RunContext<impl Communicator>, CliError> {
    let comm = create_communicator(args.comm_backend.into())?;
    if comm.size() > 1 && comm.rank() != 0 {
        crate::mark_non_root_rank();
    }
    let is_root = comm.rank() == 0;
    let quiet = args.quiet || !is_root;

    // mpiexec pipes rank 0's stdout and stderr without a PTY, so force colors
    // on; console would otherwise disable them on the non-TTY pipes.
    let mpi_active = comm.size() > 1;
    if mpi_active && is_root && !args.quiet {
        console::set_colors_enabled(true);
        console::set_colors_enabled_stderr(true);
    }

    let stdout = Term::stdout();
    let stderr = Term::stderr();

    // Gather topology while the concrete backend type is still in scope.
    let topology = comm.topology().clone();

    let configured_threads = resolve_thread_count(args.threads);
    let actual_threads = match rayon::ThreadPoolBuilder::new()
        .num_threads(configured_threads)
        .build_global()
    {
        Ok(()) => configured_threads,
        Err(err) => {
            let actual = rayon::current_num_threads();
            tracing::warn!(
                configured = configured_threads,
                actual,
                %err,
                "{}",
                T::RAYON_POOL_INIT_FAILED,
            );
            actual
        }
    };
    if actual_threads == 0 {
        return Err(CliError::Internal {
            message: T::RAYON_ZERO_THREADS.to_string(),
        });
    }

    let solver_version = active_solver_version();

    if !quiet {
        print_banner(&stdout);
        print_execution_topology(
            &stdout,
            &topology,
            actual_threads,
            active_solver_name(),
            Some(&solver_version),
        );
    }

    let output_dir = resolve_output_dir(&args.case_dir, args.output.as_deref());
    let term_width = resolve_term_width();
    let render_mode = RenderMode::auto();

    Ok(RunContext {
        comm,
        is_root,
        quiet,
        n_threads: actual_threads,
        output_dir,
        case_dir: args.case_dir.clone(),
        term_width,
        stdout,
        stderr,
        render_mode,
        topology,
        solver_version,
    })
}

/// Load the case on rank 0, broadcast system/config/tree, and build `StudySetup` on all ranks.
// Rationale: one MPI coordination seam — splitting it would scatter the ordered
// broadcast-receive-build sequence across callsites.
#[allow(clippy::too_many_lines)]
pub(super) fn broadcast_and_build_setup(
    ctx: &RunContext<impl Communicator>,
    args: &RunArgs,
) -> Result<LoadBroadcastResult, CliError> {
    // Kept out of the broadcast tuple: timings are never broadcast — only rank 0
    // writes metadata.
    let mut root_setup_timings: Option<SetupTimings> = None;
    let (
        raw_system,
        raw_bcast_config,
        root_config,
        root_stochastic,
        root_estimation_report,
        root_estimation_path,
        root_correlation_origin,
        raw_bcast_tree,
        root_hydro_models,
        raw_scalar_parameters,
        raw_generic_scenario,
        load_err,
    ) = if ctx.is_root {
        match load_case_and_config(args, &ctx.output_dir, ctx.quiet, &ctx.stdout) {
            Ok(LoadCaseResult {
                prepared,
                hydro_models,
                bcast,
                config,
                scalar_parameters,
                generic_scenario,
                timings,
            }) => {
                root_setup_timings = Some(timings);
                let bcast_tree = user_supplied_opening_tree(&prepared.stochastic);
                let PrepareStochasticResult {
                    system,
                    stochastic,
                    estimation_report,
                    estimation_path,
                    correlation_origin,
                } = prepared;
                let bcast_params: Vec<BroadcastScalarParameter> = scalar_parameters
                    .iter()
                    .map(BroadcastScalarParameter::from)
                    .collect();
                (
                    Some(system),
                    Some(bcast),
                    Some(config),
                    Some(stochastic),
                    estimation_report,
                    Some(estimation_path),
                    Some(correlation_origin),
                    Some(bcast_tree),
                    Some(hydro_models),
                    Some(bcast_params),
                    Some(generic_scenario),
                    None,
                )
            }
            Err(e) => (
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(e),
            ),
        }
    } else {
        (
            None, None, None, None, None, None, None, None, None, None, None, None,
        )
    };
    let broadcast_start = std::time::Instant::now();
    let system_result = broadcast_value(raw_system, &ctx.comm);
    let bcast_config_result = broadcast_value(raw_bcast_config, &ctx.comm);
    let scalar_parameters_result = broadcast_value(raw_scalar_parameters, &ctx.comm);
    let generic_scenario_result = broadcast_value(raw_generic_scenario, &ctx.comm);

    let tree_result = broadcast_value(raw_bcast_tree, &ctx.comm);

    if let Some(e) = load_err {
        return Err(e);
    }
    let system = system_result?;
    let mut bcast_config = bcast_config_result?;

    let seed = bcast_config.seed;

    // Non-root reconstruction must reproduce rank 0's factor entries (load, NCS)
    // and forward seed exactly, for MPI reproducibility.
    let stochastic = if ctx.is_root {
        drop(tree_result);
        root_stochastic.ok_or_else(|| CliError::Internal {
            message: T::STOCHASTIC_CONTEXT_MISSING_ON_ROOT.to_string(),
        })?
    } else {
        let user_tree: Option<OpeningTree> =
            tree_result?.map(|bt| OpeningTree::from_parts(bt.data, bt.openings_per_stage, bt.dim));
        reconstruct_stochastic_context_non_root(&system, &bcast_config, user_tree, seed)?
    };

    let hydro_models = if ctx.is_root {
        root_hydro_models.ok_or_else(|| CliError::Internal {
            message: T::HYDRO_MODELS_MISSING_ON_ROOT.to_string(),
        })?
    } else {
        // Deviation-points opt-in is `false` regardless of the run-level export
        // flag: non-root ranks never reach the write site (only rank 0 writes).
        prepare_hydro_models(&system, &args.case_dir, false).map_err(|e| CliError::Internal {
            message: T.non_root_hydro_preprocessing_error(T.sddp_error(&e)),
        })?
    };

    let training_enabled = bcast_config.training_enabled;
    let policy_mode = bcast_config.policy_mode;
    let scalar_parameters: Vec<ScalarParameter> = scalar_parameters_result?
        .into_iter()
        .map(ScalarParameter::from)
        .collect();
    let setup = build_study_setup(
        &system,
        &mut bcast_config,
        stochastic,
        hydro_models,
        scalar_parameters,
        generic_scenario_result?,
    )?;

    if ctx.comm.size() > 1 {
        refuse_rank_disagreement(
            &ctx.comm,
            &T::RANK_CHECKED_ARTIFACTS,
            rank_checked_fingerprints(&setup),
        )?;
    }

    if let Some(timings) = root_setup_timings.as_mut() {
        timings.broadcast_seconds = broadcast_start.elapsed().as_secs_f64();
    }

    Ok(LoadBroadcastResult {
        system,
        setup,
        root_config,
        root_estimation_report,
        root_estimation_path,
        root_correlation_origin,
        training_enabled,
        policy_mode,
        setup_timings: root_setup_timings,
    })
}

/// Element `i` is named by `T::RANK_CHECKED_ARTIFACTS[i]`.
fn rank_checked_fingerprints(setup: &StudySetup) -> [u64; T::RANK_CHECKED_ARTIFACTS.len()] {
    let stochastic = &setup.inputs.stochastic;
    let libraries = &setup.inputs.scenario_libraries;
    [
        stochastic.opening_tree().fingerprint(),
        stochastic.par().fingerprint(),
        setup.hydro_models.fingerprint(),
        stochastic.normal().fingerprint(),
        stochastic.ncs_normal().fingerprint(),
        libraries
            .training
            .historical
            .as_ref()
            .map_or(0, HistoricalScenarioLibrary::fingerprint),
        libraries
            .simulation
            .historical
            .as_ref()
            .map_or(0, HistoricalScenarioLibrary::fingerprint),
        setup.template_digest(),
    ]
}

fn refuse_rank_disagreement<C: Communicator, const N: usize>(
    comm: &C,
    labels: &[&str; N],
    fingerprints: [u64; N],
) -> Result<(), CliError> {
    let ranges = min_max_across_ranks(comm, &fingerprints).map_err(|e| CliError::Internal {
        message: T.rank_fingerprint_exchange_failed(T.comm_error(&e)),
    })?;
    let Some(first) = ranges.iter().position(|(min, max)| min != max) else {
        return Ok(());
    };
    let (what, (min, max)) = (labels[first], ranges[first]);
    Err(CliError::Internal {
        message: T.rank_fingerprint_mismatch(what, min, max),
    })
}

fn user_supplied_opening_tree(
    stochastic: &novomodelo_stochastic::StochasticContext,
) -> Option<BroadcastOpeningTree> {
    (stochastic.provenance().opening_tree == ComponentProvenance::UserSupplied).then(|| {
        let t = stochastic.opening_tree();
        BroadcastOpeningTree {
            data: t.data().to_vec(),
            openings_per_stage: t.openings_per_stage_slice().to_vec(),
            dim: t.dim(),
        }
    })
}

/// Reconstruct the non-root `StochasticContext` from broadcast parameters.
fn reconstruct_stochastic_context_non_root(
    system: &System,
    bcast_config: &BroadcastConfig,
    user_tree: Option<OpeningTree>,
    seed: u64,
) -> Result<novomodelo_stochastic::StochasticContext, CliError> {
    build_stochastic_context_for_study(
        system,
        seed,
        &bcast_config.training_source,
        bcast_config.boundary.inflow_lag_depth(),
        user_tree,
    )
    .map_err(CliError::from)
}

/// Construct `StudySetup` on all ranks from broadcast parameters.
// Rationale: by-value because `StudySetup` construction moves these in; a
// reference would force an internal clone.
#[allow(clippy::needless_pass_by_value)]
fn build_study_setup(
    system: &System,
    bcast_config: &mut BroadcastConfig,
    stochastic: novomodelo_stochastic::StochasticContext,
    hydro_models: PrepareHydroModelsResult,
    scalar_parameters: Vec<ScalarParameter>,
    generic_scenario: ScenarioLayer,
) -> Result<StudySetup, CliError> {
    let stopping_rule_set = stopping_rules_from_broadcast(bcast_config);
    let cut_selection = bcast_config.cut_selection.take();
    let training_solver_backward = bcast_config.training_solver_backward.take();
    let training_solver_forward = bcast_config.training_solver_forward.take();
    let simulation_solver = bcast_config.simulation_solver.take();
    let config = StudyParams {
        seed: bcast_config.seed,
        forward_passes: bcast_config.forward_passes,
        training_enumerated: bcast_config.training_enumerated,
        first_iteration_trial_storage: bcast_config.first_iteration_trial_storage,
        stopping_rule_set,
        n_scenarios: bcast_config.n_scenarios,
        simulation_count: bcast_config.simulation_count,
        simulation_cut_set: bcast_config.simulation_cut_set,
        io_channel_capacity: bcast_config.io_channel_capacity,
        policy_path: bcast_config.policy_path.clone(),
        inflow_method: bcast_config.inflow_method,
        inflow_residual: bcast_config.inflow_residual,
        cut_selection,
        cut_activity_tolerance: bcast_config.cut_activity_tolerance,
        budget: bcast_config.budget,
        export_states: bcast_config.export_states,
        checkpoint_schedule: bcast_config.checkpoint_schedule,
        forward_pass_iterations: bcast_config.forward_pass_iterations.take().map(Into::into),
        duals_export: bcast_config.duals_export.clone().into(),
        scalar_parameters,
        generic_scenario,
        training_solver_backward,
        training_solver_forward,
        simulation_solver,
        backward_scheduler: bcast_config.backward_scheduler.into(),
        cost_scale_factor: bcast_config.cost_scale_factor,
        boundary: bcast_config.boundary.clone(),
    };
    StudySetup::from_broadcast_params(
        system,
        stochastic,
        config,
        hydro_models,
        &bcast_config.training_source,
        &bcast_config.simulation_source,
    )
    .map_err(CliError::from)
}

pub(super) fn run_pre_training(
    ctx: &RunContext<impl Communicator>,
    system: &System,
    setup: &StudySetup,
    root_config: Option<&Config>,
    root_estimation_report: Option<&EstimationReport>,
    root_estimation_path: Option<EstimationPath>,
    root_correlation_origin: Option<CorrelationOrigin>,
    setup_timings: Option<&SetupTimings>,
) -> Result<(), CliError> {
    if ctx.is_root
        && !ctx.quiet
        && let Some(timings) = setup_timings
    {
        print_setup_summary(&ctx.stdout, timings);
    }

    let export_result: Result<(), CliError> = if ctx.is_root {
        run_root_exports(
            ctx,
            system,
            setup,
            root_config,
            root_estimation_report,
            root_estimation_path,
            root_correlation_origin,
        )
    } else {
        Ok(())
    };

    // Reconcile the rank-0-only export writes BEFORE the barrier: a rank-0 I/O
    // failure (disk full, permissions) would otherwise strand every peer at the
    // barrier while rank 0 returned early.
    let mut reconcile_scratch = [0_i32];
    let global_ok = reconcile_global_ok(export_result.is_ok(), &ctx.comm, &mut reconcile_scratch)
        .map_err(|e| CliError::Internal {
        message: T.pre_training_export_reconcile_error(T.comm_error(&e)),
    })?;
    export_result?;
    if !global_ok {
        return Err(CliError::Internal {
            message: T::PRE_TRAINING_EXPORT_FAILED.to_string(),
        });
    }

    ctx.comm.barrier().map_err(|e| CliError::Internal {
        message: T.post_export_barrier_error(T.comm_error(&e)),
    })?;

    Ok(())
}

/// Rank-0 pre-training exports: removes the stale `_SUCCESS` of each planned
/// phase, an earlier run's simulation outputs when simulation is planned and an
/// earlier run's conditional training outputs when training is planned, then
/// writes the hydro model summary, provenance report, stochastic artifacts
/// (non-fatal), and scaling report. Called only on rank 0; the returned
/// `Result` is reconciled across ranks before the post-export barrier.
fn run_root_exports(
    ctx: &RunContext<impl Communicator>,
    system: &System,
    setup: &StudySetup,
    root_config: Option<&Config>,
    root_estimation_report: Option<&EstimationReport>,
    root_estimation_path: Option<EstimationPath>,
    root_correlation_origin: Option<CorrelationOrigin>,
) -> Result<(), CliError> {
    if root_config.is_some_and(|c| c.training.enabled) {
        remove_success_marker(&ctx.output_dir.join("training"))?;
    }
    if setup.simulation_config.n_scenarios > 0 {
        remove_success_marker(&ctx.output_dir.join("simulation"))?;
        remove_simulation_outputs(&ctx.output_dir)?;
    }
    if root_config.is_some_and(|c| c.training.enabled) {
        remove_conditional_training_outputs(&ctx.output_dir)?;
    }

    // Built regardless of `quiet`: it feeds the `training/hydro_models.json`
    // output file, not just the optional print.
    let hydro_summary = build_hydro_model_summary(&setup.hydro_models, system);
    if !ctx.quiet {
        print_hydro_model_summary(&ctx.stdout, &hydro_summary);
    }
    let hydro_models_path = ctx.output_dir.join("training/hydro_models.json");
    write_hydro_model_summary(&hydro_models_path, &hydro_summary).map_err(|e| {
        CliError::Internal {
            message: T.hydro_model_summary_write_failed(T.output_error(&e)),
        }
    })?;

    if let Some(path) = root_estimation_path {
        let Some(correlation_origin) = root_correlation_origin else {
            return Err(CliError::Internal {
                message: T::ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN.to_string(),
            });
        };
        let mut provenance = build_provenance_report(
            path,
            root_estimation_report,
            correlation_origin,
            setup.inputs.stochastic.provenance(),
            system.hydros(),
            &setup.hydro_models.provenance,
            build_post_study_provenance(system),
        );
        // Stale-library detection compares this digest on later runs.
        provenance.inflow.historical_library_seed_digest = setup
            .inputs
            .scenario_libraries
            .training
            .historical
            .as_ref()
            .map(HistoricalScenarioLibrary::seed_digest);
        if !ctx.quiet {
            print_provenance_summary(&ctx.stdout, &provenance);
        }
        let provenance_path = ctx.output_dir.join("training/model_provenance.json");
        write_provenance_report(&provenance_path, &provenance).map_err(|e| CliError::Internal {
            message: T.provenance_report_write_failed(T.output_error(&e)),
        })?;
    }

    if root_config.is_some_and(|c| c.exports.stochastic) {
        if !ctx.quiet {
            let _ = ctx.stdout.write_line(T::EXPORTING_STOCHASTIC_ARTIFACTS);
        }
        let stderr = &ctx.stderr;
        let quiet = ctx.quiet;
        let mut on_warning = |msg: &str| {
            if !quiet {
                let _ = stderr.write_line(&format!(
                    "{} {}",
                    T::WARNING_LABEL,
                    T.stochastic_export_failed(msg)
                ));
            }
        };
        export_stochastic_artifacts(
            &ctx.output_dir,
            &setup.inputs.stochastic,
            system,
            root_estimation_report,
            &mut on_warning,
        );
    }

    let scaling_path = ctx.output_dir.join("training/scaling_report.json");
    write_scaling_report(&scaling_path, &setup.inputs.stage_data.scaling_report).map_err(|e| {
        CliError::Internal {
            message: T.scaling_report_write_failed(T.output_error(&e)),
        }
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::any::Any;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use console::Term;
    use serde::Serialize;
    use serde::de::DeserializeOwned;
    use tempfile::TempDir;

    use novomodelo_comm::{CommData, CommError, Communicator, ReduceOp};
    use novomodelo_core::ScalarParameter;
    use novomodelo_core::System;
    use novomodelo_io::BroadcastScalarParameter;
    use novomodelo_sddp::PrepareStochasticResult;
    use novomodelo_sddp::StudySetup;
    use novomodelo_sddp::cut::CutSet;
    use novomodelo_sddp::prepare_hydro_models;
    use novomodelo_sddp::setup::study_stage_noise_group_ids;
    use novomodelo_sddp::test_support::decks::{Deck, SLOW_DECKS, committed_decks};
    use novomodelo_sddp::test_support::template_fact_groups;
    use novomodelo_stochastic::StochasticContext;
    use novomodelo_stochastic::context::OpeningTree;

    use super::{
        LoadCaseResult, build_study_setup, load_case_and_config, rank_checked_fingerprints,
        reconstruct_stochastic_context_non_root, refuse_rank_disagreement,
        user_supplied_opening_tree,
    };
    use crate::commands::broadcast::BroadcastOpeningTree;
    use crate::commands::resolve_output_dir;
    use crate::commands::run::{CommBackendArg, RunArgs};
    use crate::error::CliError;
    use crate::i18n::en::En;
    use crate::i18n::{Active as T, CommandText, ErrorText};

    const RANK_CHECKED_ARTIFACTS: [&str; En::RANK_CHECKED_ARTIFACTS.len()] =
        En::RANK_CHECKED_ARTIFACTS;

    fn d29_case_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/deterministic/d29-weekly-par-noise-sharing")
    }

    /// D29's 4 weekly study stages all declare `season_id=0`, so
    /// `study_stage_noise_group_ids` groups them into a single shared noise
    /// group — the sharing case a monthly (all-unique-groups) fixture cannot
    /// exercise.
    #[test]
    fn non_root_opening_tree_matches_rank_0_under_shared_noise_groups() {
        let case = TempDir::new().expect("tempdir");
        copy_dir_recursive(&d29_case_dir(), case.path());
        let (system, rank0, non_root) = load_rank0_and_rebuild_non_root(case.path());
        let ids = study_stage_noise_group_ids(&system);
        assert!(
            ids.windows(2).any(|w| w[0] == w[1]),
            "D29 fixture must exercise shared noise groups; got {ids:?}",
        );
        assert_same_tree(
            rank0.opening_tree(),
            non_root.opening_tree(),
            "shared noise groups",
        );
        assert_hydro_openings_sum_to_zero(rank0.opening_tree());
    }

    #[test]
    fn non_root_opening_tree_matches_rank_0_when_external_scenarios_clamp_openings() {
        let case = d56_with_num_openings(3);
        let (_system, rank0, non_root) = load_rank0_and_rebuild_non_root(case.path());
        assert_eq!(
            rank0.opening_tree().openings_per_stage_slice(),
            &[1, 1],
            "fixture must clamp every stage to the external library's scenario count"
        );
        assert_same_tree(
            rank0.opening_tree(),
            non_root.opening_tree(),
            "external clamp",
        );
    }

    #[test]
    fn non_root_opening_tree_matches_rank_0_when_external_scenarios_clamp_a_matched_tree() {
        let case = TempDir::new().expect("tempdir");
        copy_dir_recursive(&d56_case_dir(), case.path());
        crate::varying_external_deck::write_varying_external_deck(case.path());
        let (_system, rank0, non_root) = load_rank0_and_rebuild_non_root(case.path());
        assert_eq!(
            rank0.opening_tree().openings_per_stage_slice(),
            &[3, 3],
            "fixture must clamp the 5 openings of every stage to the 3 external scenarios"
        );
        assert_same_tree(
            rank0.opening_tree(),
            non_root.opening_tree(),
            "external clamp",
        );
        assert_hydro_openings_sum_to_zero(rank0.opening_tree());
    }

    fn local_run_args(case_dir: &Path) -> RunArgs {
        RunArgs {
            case_dir: case_dir.to_path_buf(),
            output: None,
            quiet: true,
            threads: None,
            comm_backend: CommBackendArg::Local,
        }
    }

    fn load_rank0_and_rebuild_non_root(
        case_dir: &Path,
    ) -> (System, StochasticContext, StochasticContext) {
        let args = local_run_args(case_dir);
        let LoadCaseResult {
            prepared, bcast, ..
        } = load_case_and_config(
            &args,
            &resolve_output_dir(&args.case_dir, None),
            true,
            &Term::stderr(),
        )
        .expect("case must load and prepare the stochastic context on rank 0");
        let bcast_tree = user_supplied_opening_tree(&prepared.stochastic);
        let PrepareStochasticResult {
            system, stochastic, ..
        } = prepared;
        let non_root_system = broadcast_round_trip(&system).expect("System must survive the wire");
        let non_root_bcast =
            broadcast_round_trip(&bcast).expect("BroadcastConfig must survive the wire");
        let non_root_tree: Option<BroadcastOpeningTree> =
            broadcast_round_trip(&bcast_tree).expect("opening tree must survive the wire");
        let user_tree =
            non_root_tree.map(|bt| OpeningTree::from_parts(bt.data, bt.openings_per_stage, bt.dim));
        let non_root = reconstruct_stochastic_context_non_root(
            &non_root_system,
            &non_root_bcast,
            user_tree,
            non_root_bcast.seed,
        )
        .expect("non-root reconstruction must succeed");
        (system, stochastic, non_root)
    }

    fn assert_same_tree(rank0: &OpeningTree, non_root: &OpeningTree, what: &str) {
        assert_eq!(
            non_root.openings_per_stage_slice(),
            rank0.openings_per_stage_slice(),
            "non-root openings per stage must match rank 0's ({what})"
        );
        assert_eq!(
            non_root.dim(),
            rank0.dim(),
            "non-root dim must match rank 0's ({what})"
        );
        assert_eq!(
            tree_bits(non_root),
            tree_bits(rank0),
            "non-root tree data must match rank 0's bit for bit ({what})"
        );
    }

    fn tree_bits(tree: &OpeningTree) -> Vec<u64> {
        tree.data().iter().map(|v| v.to_bits()).collect()
    }

    fn assert_hydro_openings_sum_to_zero(tree: &OpeningTree) {
        assert!(
            tree.openings_per_stage_slice().iter().any(|&n| n >= 2),
            "the tree must hold a stage with several openings, or per-coordinate matching is not exercised"
        );
        for stage in 0..tree.n_stages() {
            let n = tree.n_openings(stage);
            if n < 2 {
                continue;
            }
            let sum: f64 = (0..n).map(|k| tree.opening(stage, k)[0]).sum();
            assert!(
                sum.abs() < 1e-12,
                "stage {stage}: the first hydro's openings must sum to zero, got {sum}"
            );
        }
    }

    fn d56_case_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/deterministic/d56-external-authoritative")
    }

    fn d56_with_num_openings(num_openings: u32) -> TempDir {
        let case = TempDir::new().expect("tempdir");
        copy_dir_recursive(&d56_case_dir(), case.path());
        crate::varying_external_deck::edit_json(&case.path().join("stages.json"), |stages| {
            for stage in stages["stages"]
                .as_array_mut()
                .expect("stages.json must hold a stages array")
            {
                stage["num_openings"] = serde_json::json!(num_openings);
            }
        });
        case
    }

    fn copy_dir_recursive(src: &Path, dst: &Path) {
        fs::create_dir_all(dst).expect("destination directory must be creatable");
        for entry in fs::read_dir(src).expect("source directory must be readable") {
            let entry = entry.expect("directory entry must be readable");
            let to = dst.join(entry.file_name());
            if entry
                .file_type()
                .expect("file type must be readable")
                .is_dir()
            {
                copy_dir_recursive(&entry.path(), &to);
            } else {
                fs::copy(entry.path(), &to).expect("file must be copyable");
            }
        }
    }

    /// Rank 0's own `broadcast_value` returns its input undecoded, so this is
    /// the actual wire a non-root rank exercises, not `broadcast_value` over a
    /// single-rank communicator.
    fn broadcast_round_trip<T: Serialize + DeserializeOwned>(value: &T) -> Result<T, CliError> {
        let bytes = postcard::to_allocvec(value).map_err(|e| CliError::Internal {
            message: format!("serialization error: {e}"),
        })?;
        postcard::from_bytes(&bytes).map_err(|e| CliError::Internal {
            message: format!("deserialization error: {e}"),
        })
    }

    /// Rank 0's and a non-root rank's `StudySetup` of `deck`, in that order.
    fn rank_0_and_non_root_setups(deck: &Deck) -> Result<[StudySetup; 2], CliError> {
        let args = local_run_args(&deck.dir);
        let LoadCaseResult {
            prepared,
            hydro_models,
            mut bcast,
            scalar_parameters: scalars,
            generic_scenario,
            ..
        } = load_case_and_config(
            &args,
            &resolve_output_dir(&args.case_dir, None),
            true,
            &Term::stderr(),
        )?;

        let bcast_tree = user_supplied_opening_tree(&prepared.stochastic);
        let bcast_params: Vec<BroadcastScalarParameter> =
            scalars.iter().map(BroadcastScalarParameter::from).collect();

        let PrepareStochasticResult {
            system, stochastic, ..
        } = prepared;

        // Encode/decode every payload before rank 0's build_study_setup
        // takes fields from bcast and consumes stochastic.
        let non_root_system = broadcast_round_trip(&system)?;
        let mut non_root_bcast = broadcast_round_trip(&bcast)?;
        let non_root_tree: Option<BroadcastOpeningTree> = broadcast_round_trip(&bcast_tree)?;
        let non_root_params: Vec<BroadcastScalarParameter> = broadcast_round_trip(&bcast_params)?;
        let non_root_generic_scenario = broadcast_round_trip(&generic_scenario)?;

        let user_tree: Option<OpeningTree> =
            non_root_tree.map(|bt| OpeningTree::from_parts(bt.data, bt.openings_per_stage, bt.dim));
        let non_root_stochastic = reconstruct_stochastic_context_non_root(
            &non_root_system,
            &non_root_bcast,
            user_tree,
            non_root_bcast.seed,
        )?;
        assert_same_tree(
            stochastic.opening_tree(),
            non_root_stochastic.opening_tree(),
            &deck.key,
        );
        let non_root_hydro_models = prepare_hydro_models(&non_root_system, &deck.dir, false)
            .map_err(|e| CliError::Internal {
                message: format!("hydro model preprocessing error on non-root rank: {e}"),
            })?;
        let non_root_scalars: Vec<ScalarParameter> = non_root_params
            .into_iter()
            .map(ScalarParameter::from)
            .collect();
        let non_root_setup = build_study_setup(
            &non_root_system,
            &mut non_root_bcast,
            non_root_stochastic,
            non_root_hydro_models,
            non_root_scalars,
            non_root_generic_scenario,
        )?;

        let rank0_scalars: Vec<ScalarParameter> = bcast_params
            .into_iter()
            .map(ScalarParameter::from)
            .collect();
        let rank0_setup = build_study_setup(
            &system,
            &mut bcast,
            stochastic,
            hydro_models,
            rank0_scalars,
            generic_scenario,
        )?;

        Ok([rank0_setup, non_root_setup])
    }

    /// A non-root rank rebuilds the stochastic context and hydro models from
    /// the case directory instead of rank 0's broadcast/artifact path, and
    /// this must produce byte-identical stage-LP template facts on every
    /// committed deck.
    #[test]
    fn non_root_rebuild_matches_rank_0_template_facts_on_every_committed_deck() {
        let slow_tests_enabled = cfg!(feature = "slow-tests");
        let mut failures: Vec<String> = Vec::new();
        let mut compared = 0_usize;
        let mut skipped = 0_usize;

        for deck in committed_decks() {
            if !slow_tests_enabled && SLOW_DECKS.contains(&deck.key.as_str()) {
                skipped += 1;
                continue;
            }
            let deck_key = deck.key.as_str();
            match rank_0_and_non_root_setups(&deck) {
                Err(e) => failures.push(format!("{deck_key}: {e}")),
                Ok(setups) => {
                    compared += 1;
                    let [rank_0, non_root] = setups.each_ref().map(template_fact_groups);
                    if rank_0.is_empty() {
                        failures.push(format!("{deck_key}: rank 0 has no template fact groups"));
                    }
                    for (group, bytes0) in &rank_0 {
                        match non_root.get(group) {
                            None => failures
                                .push(format!("{deck_key}: fact group `{group}` only on rank 0")),
                            Some(bytes1) => {
                                if bytes0 != bytes1 {
                                    let first_diff = bytes0
                                        .iter()
                                        .zip(bytes1.iter())
                                        .position(|(a, b)| a != b)
                                        .unwrap_or_else(|| bytes0.len().min(bytes1.len()));
                                    failures.push(format!(
                                        "{deck_key}: fact group `{group}` differs (rank 0 {} bytes, non-root {} bytes, first difference at byte {first_diff})",
                                        bytes0.len(),
                                        bytes1.len()
                                    ));
                                }
                            }
                        }
                    }
                    for group in non_root.keys() {
                        if !rank_0.contains_key(group) {
                            failures.push(format!(
                                "{deck_key}: fact group `{group}` only on the non-root rank"
                            ));
                        }
                    }
                }
            }
        }

        assert!(compared > 0, "no committed deck was compared");
        assert_eq!(
            compared,
            committed_decks().len() - skipped,
            "every committed deck (minus SLOW_DECKS skips) must be compared"
        );
        assert!(
            failures.is_empty(),
            "non-root setup diverges from rank 0 on {} item(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn non_root_rebuild_matches_rank_0_fingerprints_on_every_committed_deck() {
        let slow_tests_enabled = cfg!(feature = "slow-tests");
        let mut failures: Vec<String> = Vec::new();
        let mut compared = 0_usize;
        let mut skipped = 0_usize;

        for deck in committed_decks() {
            if !slow_tests_enabled && SLOW_DECKS.contains(&deck.key.as_str()) {
                skipped += 1;
                continue;
            }
            let deck_key = deck.key.as_str();
            match rank_0_and_non_root_setups(&deck) {
                Err(e) => failures.push(format!("{deck_key}: {e}")),
                Ok(setups) => {
                    compared += 1;
                    let [rank_0, non_root] = setups.each_ref().map(rank_checked_fingerprints);
                    if let Some(first) = rank_0.iter().zip(&non_root).position(|(a, b)| a != b) {
                        failures.push(format!(
                            "{deck_key}: {} differs (rank 0 {:#018x}, non-root {:#018x})",
                            RANK_CHECKED_ARTIFACTS[first], rank_0[first], non_root[first]
                        ));
                    }
                }
            }
        }

        assert!(compared > 0, "no committed deck was compared");
        assert_eq!(
            compared,
            committed_decks().len() - skipped,
            "every committed deck (minus SLOW_DECKS skips) must be compared"
        );
        assert!(
            failures.is_empty(),
            "non-root fingerprints diverge from rank 0 on {} deck(s):\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn rank_fingerprints_end_with_the_template_digest() {
        let deck = Deck {
            key: "examples/deterministic/d29-weekly-par-noise-sharing".to_owned(),
            dir: d29_case_dir(),
        };
        let [rank_0, _] = rank_0_and_non_root_setups(&deck).expect("D29 must build on both ranks");
        let fingerprints = rank_checked_fingerprints(&rank_0);
        assert_eq!(fingerprints.len(), RANK_CHECKED_ARTIFACTS.len());
        assert_eq!(fingerprints.last(), Some(&rank_0.template_digest()));
    }

    #[test]
    fn a_scenario_layer_survives_the_broadcast_wire() {
        use novomodelo_core::{EntityId, ScalarExpr};
        use novomodelo_io::constraints::scenario::{
            AvailabilityAtom, CompareOp, ConditionalScalar, DataAtom, ResolvedCondition,
        };
        use novomodelo_io::constraints::{ConstraintScenario, ScenarioLayer};

        let load_above = |threshold: f64| ResolvedCondition::Compare {
            lhs: ScalarExpr::param(EntityId(1)),
            op: CompareOp::Gt,
            rhs: ScalarExpr::literal(threshold),
        };
        let layer = ScenarioLayer {
            data_atoms: vec![(
                EntityId(1),
                DataAtom::BusLoadValue {
                    bus_id: EntityId(3),
                    block_id: Some(1),
                },
            )],
            availability_atoms: vec![(
                EntityId(2),
                AvailabilityAtom {
                    hydro_id: EntityId(5),
                    block_id: None,
                },
            )],
            selectors: vec![(
                EntityId(3),
                ConditionalScalar {
                    cond: load_above(80.0),
                    then: ScalarExpr::literal(1.5),
                    else_: ScalarExpr::literal(-0.5),
                },
            )],
            constraints: vec![ConstraintScenario {
                constraint_id: EntityId(7),
                active_when: Some(load_above(95.0)),
                endpoint_shift: Some(ScalarExpr::param(EntityId(2))),
            }],
        };

        let received = broadcast_round_trip(&layer).expect("scenario layer must survive the wire");

        assert_eq!(received, layer);
    }

    #[test]
    fn non_root_rebuild_carries_the_simulation_cut_set() {
        let case_dir = d29_case_dir();
        let args = local_run_args(&case_dir);
        let LoadCaseResult {
            prepared,
            mut bcast,
            scalar_parameters: scalars,
            generic_scenario,
            ..
        } = load_case_and_config(
            &args,
            &resolve_output_dir(&args.case_dir, None),
            true,
            &Term::stderr(),
        )
        .expect("D29 must load on rank 0");
        let system = broadcast_round_trip(&prepared.system).expect("system round trip");

        for cut_set in [CutSet::All, CutSet::Active] {
            bcast.simulation_cut_set = cut_set;
            let mut non_root_bcast = broadcast_round_trip(&bcast).expect("config round trip");
            let stochastic = reconstruct_stochastic_context_non_root(
                &system,
                &non_root_bcast,
                None,
                non_root_bcast.seed,
            )
            .expect("non-root reconstruction must succeed for D29");
            let hydro_models = prepare_hydro_models(&system, &case_dir, false)
                .expect("hydro model preprocessing must succeed for D29");
            let setup = build_study_setup(
                &system,
                &mut non_root_bcast,
                stochastic,
                hydro_models,
                scalars.clone(),
                generic_scenario.clone(),
            )
            .expect("non-root setup must build for D29");

            assert_eq!(setup.simulation_cut_set, cut_set);
        }
    }

    #[test]
    fn non_root_rebuild_carries_the_io_channel_capacity() {
        let case_dir = d29_case_dir();
        let args = local_run_args(&case_dir);
        let LoadCaseResult {
            prepared,
            mut bcast,
            scalar_parameters: scalars,
            generic_scenario,
            ..
        } = load_case_and_config(
            &args,
            &resolve_output_dir(&args.case_dir, None),
            true,
            &Term::stderr(),
        )
        .expect("D29 must load on rank 0");
        let system = broadcast_round_trip(&prepared.system).expect("system round trip");

        bcast.io_channel_capacity = 7;
        let mut non_root_bcast = broadcast_round_trip(&bcast).expect("config round trip");
        let stochastic = reconstruct_stochastic_context_non_root(
            &system,
            &non_root_bcast,
            None,
            non_root_bcast.seed,
        )
        .expect("non-root reconstruction must succeed for D29");
        let hydro_models = prepare_hydro_models(&system, &case_dir, false)
            .expect("hydro model preprocessing must succeed for D29");
        let setup = build_study_setup(
            &system,
            &mut non_root_bcast,
            stochastic,
            hydro_models,
            scalars,
            generic_scenario,
        )
        .expect("non-root setup must build for D29");

        assert_eq!(setup.simulation_config().io_channel_capacity, 7);
    }

    struct TwoRankComm {
        peer: Option<Vec<u64>>,
        allreduce_calls: AtomicUsize,
    }

    impl TwoRankComm {
        fn with_peer(peer: &[u64]) -> Self {
            Self {
                peer: Some(peer.to_vec()),
                allreduce_calls: AtomicUsize::new(0),
            }
        }

        fn failing() -> Self {
            Self {
                peer: None,
                allreduce_calls: AtomicUsize::new(0),
            }
        }
    }

    fn refused(operation: &'static str) -> CommError {
        CommError::CollectiveFailed {
            operation,
            mpi_error_code: 1,
            message: "the stub peer refused the collective".to_string(),
        }
    }

    impl Communicator for TwoRankComm {
        fn allgatherv<T: CommData>(
            &self,
            _send: &[T],
            _recv: &mut [T],
            _counts: &[usize],
            _displs: &[usize],
        ) -> Result<(), CommError> {
            Err(refused("allgatherv"))
        }

        fn allreduce<T: CommData>(
            &self,
            send: &[T],
            recv: &mut [T],
            op: ReduceOp,
        ) -> Result<(), CommError> {
            self.allreduce_calls.fetch_add(1, Ordering::Relaxed);
            let Some(peer) = &self.peer else {
                return Err(refused("allreduce"));
            };
            let theirs: Vec<u64> = peer
                .iter()
                .map(|&v| !v)
                .chain(peer.iter().copied())
                .collect();
            if op != ReduceOp::Max || send.len() != theirs.len() || recv.len() != theirs.len() {
                return Err(refused("allreduce"));
            }
            for ((mine, out), theirs) in send.iter().zip(recv.iter_mut()).zip(theirs) {
                let (Some(&mine), Some(out)) = (
                    (mine as &dyn Any).downcast_ref::<u64>(),
                    (out as &mut dyn Any).downcast_mut::<u64>(),
                ) else {
                    return Err(refused("allreduce"));
                };
                *out = mine.max(theirs);
            }
            Ok(())
        }

        fn broadcast<T: CommData>(&self, _buf: &mut [T], _root: usize) -> Result<(), CommError> {
            Err(refused("broadcast"))
        }

        fn barrier(&self) -> Result<(), CommError> {
            Err(refused("barrier"))
        }

        fn rank(&self) -> usize {
            0
        }

        fn size(&self) -> usize {
            2
        }

        fn abort(&self, _error_code: i32) -> ! {
            unreachable!("refuse_rank_disagreement never aborts")
        }
    }

    fn fingerprints_starting_with(leading: &[u64]) -> [u64; RANK_CHECKED_ARTIFACTS.len()] {
        let mut fingerprints = [0x0000_0000_0000_0100; RANK_CHECKED_ARTIFACTS.len()];
        fingerprints[..leading.len()].copy_from_slice(leading);
        fingerprints
    }

    fn assert_refuses_with(
        local: [u64; RANK_CHECKED_ARTIFACTS.len()],
        peer: [u64; RANK_CHECKED_ARTIFACTS.len()],
        expected: &str,
    ) {
        let err = refuse_rank_disagreement(
            &TwoRankComm::with_peer(&peer),
            &RANK_CHECKED_ARTIFACTS,
            local,
        )
        .expect_err("ranks holding different fingerprints must refuse");
        assert!(
            matches!(&err, CliError::Internal { message } if message == expected),
            "local {local:x?}, peer {peer:x?}: got {err:?}"
        );
    }

    #[test]
    fn refuse_rank_disagreement_passes_when_every_rank_agrees() {
        let fingerprints =
            fingerprints_starting_with(&[0x0000_0000_0000_0011, 0x0000_0000_0000_00aa]);
        let comm = TwoRankComm::with_peer(&fingerprints);
        refuse_rank_disagreement(&comm, &RANK_CHECKED_ARTIFACTS, fingerprints)
            .expect("ranks holding the same fingerprints must pass");
    }

    #[test]
    fn refuse_rank_disagreement_names_both_fingerprints_when_ranks_differ() {
        let expected = T.rank_fingerprint_mismatch(
            RANK_CHECKED_ARTIFACTS[1],
            0x0000_0000_0000_00aa,
            0x0000_0000_0000_00bb,
        );
        for (local, peer) in [
            (0x0000_0000_0000_00aa, 0x0000_0000_0000_00bb),
            (0x0000_0000_0000_00bb, 0x0000_0000_0000_00aa),
        ] {
            let tree = 0x0000_0000_0000_0011;
            assert_refuses_with(
                fingerprints_starting_with(&[tree, local]),
                fingerprints_starting_with(&[tree, peer]),
                &expected,
            );
        }
    }

    #[test]
    fn refuse_rank_disagreement_names_the_first_artifact_that_differs() {
        assert_refuses_with(
            fingerprints_starting_with(&[0x0000_0000_0000_0001, 0x0000_0000_0000_00aa]),
            fingerprints_starting_with(&[0x0000_0000_0000_0002, 0x0000_0000_0000_00bb]),
            &T.rank_fingerprint_mismatch(
                RANK_CHECKED_ARTIFACTS[0],
                0x0000_0000_0000_0001,
                0x0000_0000_0000_0002,
            ),
        );
        assert_refuses_with(
            fingerprints_starting_with(&[0x0000_0000_0000_0001, 0x0000_0000_0000_00aa]),
            fingerprints_starting_with(&[0x0000_0000_0000_0001, 0x0000_0000_0000_00bb]),
            &T.rank_fingerprint_mismatch(
                RANK_CHECKED_ARTIFACTS[1],
                0x0000_0000_0000_00aa,
                0x0000_0000_0000_00bb,
            ),
        );
    }

    #[test]
    fn refuse_rank_disagreement_names_the_hydro_model_set_when_only_it_differs() {
        const HYDRO_MODEL_SET: usize = 2;
        let local = fingerprints_starting_with(&[]);
        let mut peer = local;
        peer[HYDRO_MODEL_SET] = 0x0000_0000_0000_0200;
        assert_refuses_with(
            local,
            peer,
            &T.rank_fingerprint_mismatch(
                RANK_CHECKED_ARTIFACTS[HYDRO_MODEL_SET],
                0x0000_0000_0000_0100,
                0x0000_0000_0000_0200,
            ),
        );
    }

    #[test]
    fn refuse_rank_disagreement_names_the_stage_lp_templates_when_only_they_differ() {
        let local = fingerprints_starting_with(&[]);
        let mut peer = local;
        peer[RANK_CHECKED_ARTIFACTS.len() - 1] = 0x0000_0000_0000_0200;
        assert_refuses_with(
            local,
            peer,
            &T.rank_fingerprint_mismatch(
                RANK_CHECKED_ARTIFACTS[RANK_CHECKED_ARTIFACTS.len() - 1],
                0x0000_0000_0000_0100,
                0x0000_0000_0000_0200,
            ),
        );
    }

    #[test]
    fn refuse_rank_disagreement_exchanges_every_fingerprint_in_one_collective() {
        let fingerprints =
            fingerprints_starting_with(&[0x0000_0000_0000_0011, 0x0000_0000_0000_00aa]);
        let comm = TwoRankComm::with_peer(&fingerprints);
        refuse_rank_disagreement(&comm, &RANK_CHECKED_ARTIFACTS, fingerprints)
            .expect("one exchange of the whole vector must pass");
        assert_eq!(comm.allreduce_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn refuse_rank_disagreement_reports_a_failed_exchange() {
        let err = refuse_rank_disagreement(
            &TwoRankComm::failing(),
            &RANK_CHECKED_ARTIFACTS,
            fingerprints_starting_with(&[0x0000_0000_0000_0011, 0x0000_0000_0000_00aa]),
        )
        .expect_err("a failed exchange must refuse");
        let expected = T.rank_fingerprint_exchange_failed(T.comm_error(&refused("allreduce")));
        assert!(
            matches!(&err, CliError::Internal { message } if *message == expected),
            "got {err:?}"
        );
    }

    #[test]
    fn en_setup_messages_match_base_literals() {
        let cases = [
            (En.loading_case("/case"), "Loading case: /case"),
            (
                En.boundary_inflow_lag_depth(3),
                "Boundary policy: inflow-lag depth 3",
            ),
            (
                En::RAYON_POOL_INIT_FAILED.to_string(),
                "rayon global thread pool init failed; using existing pool",
            ),
            (
                En::EXPORTING_STOCHASTIC_ARTIFACTS.to_string(),
                "Exporting stochastic artifacts...",
            ),
            (
                format!(
                    "{} {}",
                    En::WARNING_LABEL,
                    En.stochastic_export_failed("disk full")
                ),
                "warning: stochastic export failed (disk full)",
            ),
            (
                En::CASE_DIR_DOES_NOT_EXIST.to_string(),
                "case directory does not exist",
            ),
            (
                En::RAYON_ZERO_THREADS.to_string(),
                "rayon reported zero active threads — unexpected state",
            ),
            (
                En::STOCHASTIC_CONTEXT_MISSING_ON_ROOT.to_string(),
                "stochastic context missing on rank 0 after successful load",
            ),
            (
                En::HYDRO_MODELS_MISSING_ON_ROOT.to_string(),
                "hydro models missing on rank 0 after successful load",
            ),
            (
                En.non_root_hydro_preprocessing_error("peer lost"),
                "hydro model preprocessing error on non-root rank: peer lost",
            ),
            (
                En.rank_fingerprint_exchange_failed("peer lost"),
                "rank fingerprint exchange failed: peer lost",
            ),
            (
                En.rank_fingerprint_mismatch("PAR model", 0xaa, 0xbb),
                "PAR model differs across MPI ranks (fingerprints 0x00000000000000aa to \
                 0x00000000000000bb); every rank must build the same PAR model from the \
                 same inputs",
            ),
            (
                En.pre_training_export_reconcile_error("peer lost"),
                "pre-training export reconcile error: peer lost",
            ),
            (
                En::PRE_TRAINING_EXPORT_FAILED.to_string(),
                "rank 0 pre-training export failed; failing on every rank in lockstep",
            ),
            (
                En.post_export_barrier_error("peer lost"),
                "post-export barrier error: peer lost",
            ),
            (
                En.hydro_model_summary_write_failed("disk full"),
                "failed to write hydro model summary: disk full",
            ),
            (
                En::ESTIMATION_PATH_WITHOUT_CORRELATION_ORIGIN.to_string(),
                "rank 0 resolved an estimation path but no correlation origin",
            ),
            (
                En.provenance_report_write_failed("disk full"),
                "failed to write provenance report: disk full",
            ),
            (
                En.scaling_report_write_failed("disk full"),
                "failed to write scaling report: disk full",
            ),
        ];
        for (actual, expected) in cases {
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn en_rank_checked_artifacts_match_base_labels() {
        assert_eq!(
            En::RANK_CHECKED_ARTIFACTS,
            [
                "opening tree",
                "PAR model",
                "hydro model set",
                "load model",
                "non-controllable source model",
                "training historical inflow library",
                "simulation historical inflow library",
                "stage LP template set",
            ]
        );
    }
}
