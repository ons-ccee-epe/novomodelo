//! Shared output-writing helpers consumed by both the CLI binary and the
//! Python bindings.
//!
//! Both front ends call this one implementation of the policy-checkpoint writer
//! and the stochastic-artifacts exporter, so their outputs cannot drift (Python
//! parity is a hard rule). Callers thread their own diagnostics via the
//! `on_warning` callback on [`export_stochastic_artifacts`].

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use chrono::NaiveDate;
use novomodelo_io::config::CheckpointSchedule;
use novomodelo_io::output::policy::{
    CheckpointManifest, FORMAT_VERSION, GraphManifest, HydroSeasonOrders, ProducerBlock,
    SEASON_CYCLE_CODE_ABSENT, SEASON_CYCLE_CODE_CUSTOM, SEASON_CYCLE_CODE_MONTHLY,
    SEASON_CYCLE_CODE_WEEKLY, SeasonManifest, StateHistory, write_policy_checkpoint,
};
use novomodelo_io::output::{
    OutputError, write_correlation_json, write_fitting_report, write_inflow_annual_component,
    write_inflow_ar_coefficients, write_inflow_seasonal_stats, write_load_seasonal_stats,
    write_noise_openings,
};
use novomodelo_io::scenarios::LoadSeasonalStatsRow;
use novomodelo_io::scenarios::estimation::EstimationReport;
use novomodelo_io::scenarios::resolve_model_stage_seasons;
use novomodelo_io::{EntitySlot, SOFTWARE_NAME, SOFTWARE_VERSION, StageIdResolver};
use novomodelo_stochastic::StochasticContext;

use crate::TrainingResult;
use crate::cut::FutureCostFunction;
use crate::policy_export::{
    BindingCounters, build_basis_store_entries, build_pool_states_payloads,
    build_stage_basis_records, build_stage_cut_records, build_stage_cuts_payloads,
    build_stage_entity_manifest, collect_stored_pool_states, convert_basis_store,
};
use crate::setup::{NodeGraph, StudySetup};
use crate::stochastic_summary::{
    estimation_report_to_fitting_report, inflow_models_to_annual_component_rows,
    inflow_models_to_ar_rows, inflow_models_to_stats_rows,
};
use crate::training::session::interior_cut_nodes;
use crate::training::training::CheckpointBasisStore;

use novomodelo_core::scenario::{LoadModel, SamplingScheme};
use novomodelo_core::{BlockMode, InflowModel, SeasonCycleType, System};

// ── Policy checkpoint ─────────────────────────────────────────────────────────

fn block_mode_label(mode: BlockMode) -> &'static str {
    match mode {
        BlockMode::Parallel => "parallel",
        BlockMode::Chronological => "chronological",
    }
}

fn training_block_provenance(modes: &[BlockMode]) -> (String, Vec<String>) {
    match modes.first() {
        None => (String::new(), Vec::new()),
        Some(&first) if modes.iter().all(|&m| m == first) => {
            (block_mode_label(first).to_string(), Vec::new())
        }
        Some(_) => (
            "mixed".to_string(),
            modes
                .iter()
                .map(|&m| block_mode_label(m).to_string())
                .collect(),
        ),
    }
}

/// One hydro's per-season autoregressive order, as the loading study itself
/// observes it. `orders[s] == None` means no inflow model of this hydro maps
/// to a stage on dense season ordinal `s` — the study has no PAR opinion
/// there. `orders[s] == Some(k)` is a fitted order, including `Some(0)`.
#[derive(Debug, Clone)]
pub struct StudyHydroSeasonOrders {
    /// Owning hydro's id.
    pub hydro_id: i32,
    /// Fitted AR order per dense season ordinal. Length equals
    /// [`StudySeasonManifest::n_seasons`].
    pub orders: Vec<Option<u32>>,
}

/// Study-side season-cycle and per-hydro PAR-order descriptor: the shape
/// [`SeasonManifest`] carries on the checkpoint wire, except each per-season
/// entry can be absent rather than zero-filled. A study whose horizon spans
/// only part of the declared cycle references a strict subset of its
/// seasons; this type lets the boundary-load season/PAR-identity gate tell
/// "the study never reached this season" from "the study fitted order zero
/// here", which a dense `u32` vector cannot.
#[derive(Debug, Clone)]
pub struct StudySeasonManifest {
    /// Season cycle discriminant; one of the `SEASON_CYCLE_CODE_*` constants.
    pub cycle_code: u8,
    /// Number of distinct seasons in the cycle; the length of every
    /// [`StudyHydroSeasonOrders::orders`] vector.
    pub n_seasons: u32,
    /// Per-hydro AR order opinions, in canonical ascending `hydro_id` order.
    pub hydro_orders: Vec<StudyHydroSeasonOrders>,
    /// Per dense season ordinal: `true` iff a study stage (non-negative id)
    /// maps to it, `false` for a season only pre-study stages reach. Length
    /// equals [`Self::n_seasons`]; never projected onto the wire.
    pub study_reached: Vec<bool>,
}

impl Default for StudySeasonManifest {
    /// The absent descriptor, mirroring [`SeasonManifest`]'s own `Default`.
    fn default() -> Self {
        Self {
            cycle_code: SEASON_CYCLE_CODE_ABSENT,
            n_seasons: 0,
            hydro_orders: Vec::new(),
            study_reached: Vec::new(),
        }
    }
}

impl StudySeasonManifest {
    /// Projects this descriptor onto the checkpoint wire type, mapping each
    /// `None` entry to `0`: the "no opinion" state lives only on this
    /// study-side type, never on the wire.
    #[must_use]
    pub fn to_season_manifest(&self) -> SeasonManifest {
        SeasonManifest {
            cycle_code: self.cycle_code,
            n_seasons: self.n_seasons,
            hydro_orders: self
                .hydro_orders
                .iter()
                .map(|h| HydroSeasonOrders {
                    hydro_id: h.hydro_id,
                    orders: h.orders.iter().map(|o| o.unwrap_or(0)).collect(),
                })
                .collect(),
        }
    }
}

/// Builds the study's season-cycle and per-hydro PAR-order descriptor.
///
/// This is the single owner both the checkpoint writer ([`write_checkpoint`],
/// via [`StudySeasonManifest::to_season_manifest`]) and the boundary-load
/// season/PAR-identity gate
/// ([`crate::policy::policy_load::BoundaryLoadRequest::with_study_seasons`])
/// build their descriptor from, so the two sides can never construct
/// incomparable descriptors.
///
/// Sources `n_seasons` from [`resolve_model_stage_seasons`]'s dense ordinals,
/// not raw `season_id`s — a sparse cycle (e.g. `Weekly` ids 21/26) would index
/// `orders` out of bounds otherwise. Resolving through the inflow models'
/// stage ids (not just `system.stages()`) keeps fitted models at synthesized
/// pre-study stage ids — partial-year studies whose AR lags reach past the
/// horizon — from silently dropping out of the descriptor.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // season/AR-order counts are small
pub fn build_season_manifest(system: &System) -> StudySeasonManifest {
    let Some(season_map) = system.policy_graph().season_map.as_ref() else {
        return StudySeasonManifest::default();
    };

    let cycle_code = match season_map.cycle_type {
        SeasonCycleType::Monthly => SEASON_CYCLE_CODE_MONTHLY,
        SeasonCycleType::Weekly => SEASON_CYCLE_CODE_WEEKLY,
        SeasonCycleType::Custom => SEASON_CYCLE_CODE_CUSTOM,
    };

    let (stage_to_season, n_seasons) = resolve_model_stage_seasons(
        system.stages(),
        system.inflow_models().iter().map(|m| m.stage_id),
        season_map,
    );
    let hydro_orders = hydro_season_orders(system.inflow_models(), &stage_to_season, n_seasons);

    let mut study_reached = vec![false; n_seasons];
    for (_, &season) in stage_to_season.iter().filter(|(id, _)| **id >= 0) {
        study_reached[season] = true;
    }

    StudySeasonManifest {
        cycle_code,
        n_seasons: n_seasons as u32,
        hydro_orders,
        study_reached,
    }
}

#[allow(clippy::cast_possible_truncation)] // season/AR-order counts are small
fn hydro_season_orders(
    inflow_models: &[InflowModel],
    stage_to_season: &HashMap<i32, usize>,
    n_seasons: usize,
) -> Vec<StudyHydroSeasonOrders> {
    // BTreeMap, not HashMap: ascending hydro_id order must not depend on
    // insertion order or hash-seed randomization.
    let mut orders_by_hydro = BTreeMap::new();
    for model in inflow_models {
        let Some(&season) = stage_to_season.get(&model.stage_id) else {
            continue;
        };
        let orders = orders_by_hydro
            .entry(model.hydro_id.0)
            .or_insert_with(|| vec![None; n_seasons]);
        orders[season] = Some(model.ar_order() as u32);
    }

    orders_by_hydro
        .into_iter()
        .map(|(hydro_id, orders)| {
            debug_assert_eq!(orders.len(), n_seasons, "orders must span every season");
            StudyHydroSeasonOrders { hydro_id, orders }
        })
        .collect()
}

/// Run-derived inputs to [`write_checkpoint`] (independent of the training
/// result). Stored in the checkpoint metadata for resume validation and
/// reproducibility; field types match `CheckpointManifest` widths to keep
/// the casts at this site.
#[derive(Debug, Clone, Copy)]
pub struct CheckpointParams {
    /// Maximum iteration count from the active stopping rules.
    pub max_iterations: u64,
    /// Number of forward passes per iteration.
    pub forward_passes: u32,
    /// Random seed used for noise generation.
    pub seed: u64,
}

fn pool_entity_manifests(
    setup: &StudySetup,
    system: &System,
    n_pools: usize,
) -> Vec<Vec<EntitySlot>> {
    let global_layout = setup.stage_state();
    (0..n_pools)
        .map(|p| {
            // `p` is a pool ordinal; its owning stage resolves through
            // `pool_stage` — indexing `study_stage_ids` by `p` is OOB once
            // `n_pools > n_stages` on a branching graph (see `NodeGraph::pool_stage`).
            let stage_id = setup.inputs.study_stage_ids[setup.inputs.node_graph.pool_stage[p].0];
            build_stage_entity_manifest(
                system,
                global_layout,
                &setup.inputs.stage_data.study_dims.anticipated_plants,
                &setup.inputs.cut_state_layouts[p],
                stage_id,
            )
        })
        .collect()
}

/// The checkpoint inputs fixed for the whole run; a training-dependent value
/// belongs in [`CheckpointState`], or a repeated [`CheckpointLayout::write`]
/// would carry stale data.
#[derive(Debug, Clone)]
pub(crate) struct CheckpointLayout {
    stage_manifests: Vec<Vec<EntitySlot>>,
    study_stage_ids: Vec<i32>,
    study_stage_end_dates: Vec<NaiveDate>,
    cost_scale_factor: f64,
    n_stages: usize,
    graph_manifest: GraphManifest,
    season_manifest: SeasonManifest,
    training_block_mode: String,
    training_block_mode_per_stage: Vec<String>,
    activity_counters: bool,
    params: CheckpointParams,
}

#[derive(Clone, Copy)]
pub(crate) struct CheckpointState<'a> {
    pub(crate) iterations: u64,
    pub(crate) final_lb: f64,
    pub(crate) final_ub: f64,
    pub(crate) bases: &'a CheckpointBasisStore,
    pub(crate) lower_bound_history: &'a [f64],
}

impl<'a> CheckpointState<'a> {
    pub(crate) fn of(result: &'a TrainingResult) -> Self {
        Self {
            iterations: result.iterations,
            final_lb: result.final_lb,
            final_ub: result.final_ub,
            bases: &result.checkpoint_bases,
            lower_bound_history: &result.lower_bound_history,
        }
    }
}

impl CheckpointLayout {
    pub(crate) fn new(setup: &StudySetup, system: &System, params: CheckpointParams) -> Self {
        // `n_pools` sizes the pool-indexed manifests; `n_stages` is the metadata
        // field and comes from `setup.num_stages()` — NOT `fcf.pools.len()`, which
        // counts pools, equal to the stage count only on the chain degeneracy.
        let n_pools = setup.fcf.pools.len();
        let n_stages = setup.num_stages();

        let stage_manifests = pool_entity_manifests(setup, system, n_pools);

        let study_stage_end_dates: Vec<NaiveDate> = system
            .stages()
            .iter()
            .filter(|s| s.id >= 0)
            .map(|s| s.end_date)
            .collect();

        let study_modes: Vec<BlockMode> = system
            .stages()
            .iter()
            .filter(|s| s.id >= 0)
            .map(|s| s.block_mode)
            .collect();
        let (training_block_mode, training_block_mode_per_stage) =
            training_block_provenance(&study_modes);

        Self {
            stage_manifests,
            study_stage_ids: setup.inputs.study_stage_ids.clone(),
            study_stage_end_dates,
            cost_scale_factor: setup.inputs.stage_data.stage_templates.cost_scale_factor,
            n_stages,
            graph_manifest: setup.build_graph_manifest(),
            season_manifest: build_season_manifest(system).to_season_manifest(),
            training_block_mode,
            training_block_mode_per_stage,
            activity_counters: setup.inputs.cut_management.tracks_binding_activity(),
            params,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn write(
        &self,
        policy_dir: &Path,
        fcf: &FutureCostFunction,
        node_graph: &NodeGraph,
        state: CheckpointState<'_>,
    ) -> Result<(), OutputError> {
        let cost_scale_factor = self.cost_scale_factor;
        let counters = if self.activity_counters {
            BindingCounters::Carried
        } else {
            BindingCounters::Omitted
        };
        let stage_records = build_stage_cut_records(fcf, counters)?;
        let stage_cuts = build_stage_cuts_payloads(
            fcf,
            node_graph,
            &self.study_stage_ids,
            &self.study_stage_end_dates,
            cost_scale_factor,
            &stage_records,
            &self.stage_manifests,
        );
        debug_assert!(
            stage_cuts
                .iter()
                .all(|p| p.cost_scale_factor.to_bits() == cost_scale_factor.to_bits()),
            "every pool must carry the study's single resolved cost_scale_factor"
        );

        let basis_statuses = convert_basis_store(state.bases);
        let basis_entries = build_basis_store_entries(state.bases, &basis_statuses);
        let stage_bases = build_stage_basis_records(&basis_entries, state.iterations)?;

        let stored_states = collect_stored_pool_states(fcf);
        let stage_states =
            build_pool_states_payloads(&stored_states, fcf, &self.stage_manifests, node_graph);
        let total_visited_states = stored_states.iter().map(|s| s.slots.len() as u64).sum();

        let warm_start_counts: Vec<u32> = fcf.pools.iter().map(|p| p.prefix_len() as u32).collect();

        let metadata = CheckpointManifest {
            format_version: FORMAT_VERSION,
            software: Some(SOFTWARE_NAME.to_string()),
            software_version: SOFTWARE_VERSION.to_string(),
            created_at: novomodelo_io::now_iso8601(),
            num_stages: self.n_stages as u32,
            graph_manifest: self.graph_manifest.clone(),
            producer: ProducerBlock {
                completed_iterations: manifest_count("completed_iterations", state.iterations)?,
                final_lower_bound: state.final_lb,
                best_upper_bound: Some(state.final_ub),
                max_iterations: manifest_count("max_iterations", self.params.max_iterations)?,
                forward_passes: self.params.forward_passes,
                warm_start_cuts: warm_start_counts.iter().copied().max().unwrap_or(0),
                warm_start_counts,
                rng_seed: self.params.seed,
                total_visited_states,
                training_block_mode: self.training_block_mode.clone(),
                training_block_mode_per_stage: self.training_block_mode_per_stage.clone(),
                cost_scale_factor: Some(cost_scale_factor),
                lower_bound_history: state.lower_bound_history.to_vec(),
                state_history: interior_state_history(fcf, node_graph)?,
                activity_counters: self.activity_counters,
                basis_store_complete: state.bases.complete,
            },
            season_manifest: self.season_manifest.clone(),
        };

        write_policy_checkpoint(
            policy_dir,
            &stage_cuts,
            &stage_bases,
            &metadata,
            &stage_states,
        )
    }
}

/// `value` as a 32-bit manifest count.
///
/// # Errors
///
/// [`OutputError::SerializationError`] naming `field` when `value` does not fit.
fn manifest_count(field: &str, value: u64) -> Result<u32, OutputError> {
    u32::try_from(value).map_err(|_| {
        OutputError::serialization(
            "policy_checkpoint",
            format!("manifest {field} {value} does not fit a 32-bit field"),
        )
    })
}

/// Which trial points the interior pools store ([`interior_cut_nodes`]'s
/// pools): `Whole` when each stores every state, `Window(w)` when each stores
/// within window `w`, `None` when none stores states.
///
/// # Errors
///
/// [`OutputError::SerializationError`] when the interior pools disagree, or a
/// window does not fit the manifest's 32-bit field.
fn interior_state_history(
    fcf: &FutureCostFunction,
    node_graph: &NodeGraph,
) -> Result<StateHistory, OutputError> {
    let mut scopes = interior_cut_nodes(node_graph).into_iter().map(|pos| {
        let pool = &fcf.pools[node_graph.nodes[pos].pool_id];
        match (pool.stores_trial_states(), pool.trial_state_window()) {
            (false, _) => Ok(StateHistory::None),
            (true, None) => Ok(StateHistory::Whole),
            (true, Some(window)) => u32::try_from(window.get())
                .ok()
                .and_then(NonZeroU32::new)
                .map(StateHistory::Window)
                .ok_or_else(|| {
                    OutputError::serialization(
                        "policy_checkpoint",
                        format!("trial-state window {window} does not fit a 32-bit field"),
                    )
                }),
        }
    });
    let Some(first) = scopes.next().transpose()? else {
        return Ok(StateHistory::None);
    };
    for scope in scopes {
        let scope = scope?;
        if scope != first {
            return Err(OutputError::serialization(
                "policy_checkpoint",
                format!(
                    "the interior pools store different trial-state histories: {first:?} and \
                     {scope:?}"
                ),
            ));
        }
    }
    Ok(first)
}

/// The sibling of `policy_dir` that [`write_checkpoint`] writes a failed run's
/// partial policy to: `<policy dir name>.partial`. `None` for a path with no
/// file name, which the checkpoint writer refuses too.
#[must_use]
pub fn partial_policy_dir(policy_dir: &Path) -> Option<PathBuf> {
    let mut name = policy_dir.file_name()?.to_os_string();
    name.push(".partial");
    Some(policy_dir.with_file_name(name))
}

/// Write the trained policy (cuts, bases, stored trial states, metadata) as
/// `FlatBuffers` files and return the directory written.
///
/// The directory is `policy_dir` when `training_result` holds every rank's
/// bases (`checkpoint_bases.complete`) and [`partial_policy_dir`] otherwise,
/// so `policy_dir` only ever holds whole checkpoints and a failed run never
/// replaces one. The choice reads the result alone, never the directory.
///
/// The single implementation shared by the CLI and the Python bindings, so the
/// on-disk format and write ordering cannot drift between them. `system` is
/// passed explicitly because [`StudySetup`] does not own it.
///
/// # Errors
///
/// Propagates [`OutputError`] from
/// [`novomodelo_io::output::policy::write_policy_checkpoint`] if any of the
/// `FlatBuffers` files cannot be written, and [`OutputError::IoError`]
/// (`InvalidInput`) when a partial policy is due and `policy_dir` has no file
/// name.
pub fn write_checkpoint(
    policy_dir: &Path,
    setup: &StudySetup,
    system: &System,
    training_result: &TrainingResult,
    params: &CheckpointParams,
) -> Result<PathBuf, OutputError> {
    let dir = if training_result.checkpoint_bases.complete {
        policy_dir.to_path_buf()
    } else {
        partial_policy_dir(policy_dir).ok_or_else(|| {
            OutputError::io(
                policy_dir,
                std::io::Error::from(std::io::ErrorKind::InvalidInput),
            )
        })?
    };
    CheckpointLayout::new(setup, system, *params).write(
        &dir,
        &setup.fcf,
        &setup.inputs.node_graph,
        CheckpointState::of(training_result),
    )?;
    Ok(dir)
}

/// The checkpoint a run writes on the iterations its `policy.checkpointing`
/// schedule fires, built once by
/// [`StudySetup::enable_periodic_checkpoints`](crate::setup::StudySetup::enable_periodic_checkpoints)
/// with the final checkpoint's parameters and directory.
#[derive(Debug, Clone)]
pub struct PeriodicCheckpoint {
    schedule: CheckpointSchedule,
    policy_dir: PathBuf,
    layout: CheckpointLayout,
}

impl PeriodicCheckpoint {
    pub(crate) fn new(
        schedule: CheckpointSchedule,
        policy_dir: PathBuf,
        layout: CheckpointLayout,
    ) -> Self {
        Self {
            schedule,
            policy_dir,
            layout,
        }
    }

    pub(crate) fn fires_at(&self, iteration: u64) -> bool {
        self.schedule.fires_at(iteration)
    }

    pub(crate) fn policy_dir(&self) -> &Path {
        &self.policy_dir
    }

    pub(crate) fn write(
        &self,
        fcf: &FutureCostFunction,
        node_graph: &NodeGraph,
        state: CheckpointState<'_>,
    ) -> Result<(), OutputError> {
        self.layout.write(&self.policy_dir, fcf, node_graph, state)
    }
}

// ── Stochastic artifacts ──────────────────────────────────────────────────────

/// Write all applicable stochastic preprocessing artifacts to
/// `{output_dir}/stochastic/`.
///
/// Called when `exports.stochastic` is `true` in `config.json`. Each writer
/// invocation is independent: a failure produces a one-line message routed
/// through the caller-supplied `on_warning` callback and does not prevent
/// the remaining files (or training) from proceeding.
///
/// The three inflow files hold [`StochasticContext::inflow_models`] and
/// `load_seasonal_stats.parquet` holds [`StochasticContext::load_models`], not the
/// declared ones, so an `in_sample` study that reads them draws from the model
/// training used.
///
/// Every file is written unconditionally except `load_seasonal_stats.parquet`
/// (only when one of those load models [is a noise member](LoadModel::is_noise_member)
/// under the load scheme: it has `std_mw > 0`, or the scheme is `external`) and
/// `fitting_report.json`
/// (only when `estimation_report` is `Some`).
pub fn export_stochastic_artifacts(
    output_dir: &Path,
    stochastic: &StochasticContext,
    system: &System,
    estimation_report: Option<&EstimationReport>,
    on_warning: &mut dyn FnMut(&str),
) {
    let stochastic_dir = output_dir.join("stochastic");

    let study_stage_ids: Vec<i32> = system.study_stages().iter().map(|s| s.id).collect();
    if let Err(e) = write_noise_openings(
        &stochastic_dir.join("noise_openings.parquet"),
        stochastic.opening_tree(),
        &StageIdResolver::from_study_stage_ids(&study_stage_ids),
    ) {
        on_warning(&format!("noise_openings: {e}"));
    }

    write_inflow_model_files(&stochastic_dir, stochastic.inflow_models(), on_warning);

    if let Err(e) = write_correlation_json(
        &stochastic_dir.join("correlation.json"),
        system.correlation(),
    ) {
        on_warning(&format!("correlation: {e}"));
    }

    write_load_model_file(
        &stochastic_dir,
        stochastic.load_models(),
        stochastic
            .provenance()
            .load_scheme
            .unwrap_or(SamplingScheme::InSample),
        on_warning,
    );

    if let Some(report) = estimation_report {
        let fitting = estimation_report_to_fitting_report(report);
        if let Err(e) = write_fitting_report(&stochastic_dir.join("fitting_report.json"), &fitting)
        {
            on_warning(&format!("fitting_report: {e}"));
        }
    }
}

fn write_load_model_file(
    stochastic_dir: &Path,
    load_models: &[LoadModel],
    load_scheme: SamplingScheme,
    on_warning: &mut dyn FnMut(&str),
) {
    if !load_models.iter().any(|m| m.is_noise_member(load_scheme)) {
        return;
    }
    let rows: Vec<LoadSeasonalStatsRow> = load_models
        .iter()
        .map(|m| LoadSeasonalStatsRow {
            bus_id: m.bus_id,
            stage_id: m.stage_id,
            mean_mw: m.mean_mw,
            std_mw: m.std_mw,
        })
        .collect();
    if let Err(e) =
        write_load_seasonal_stats(&stochastic_dir.join("load_seasonal_stats.parquet"), &rows)
    {
        on_warning(&format!("load_seasonal_stats: {e}"));
    }
}

fn write_inflow_model_files(
    stochastic_dir: &Path,
    inflow_models: &[InflowModel],
    on_warning: &mut dyn FnMut(&str),
) {
    let stats_rows = inflow_models_to_stats_rows(inflow_models);
    if let Err(e) = write_inflow_seasonal_stats(
        &stochastic_dir.join("inflow_seasonal_stats.parquet"),
        &stats_rows,
    ) {
        on_warning(&format!("inflow_seasonal_stats: {e}"));
    }

    let ar_rows = inflow_models_to_ar_rows(inflow_models);
    if let Err(e) = write_inflow_ar_coefficients(
        &stochastic_dir.join("inflow_ar_coefficients.parquet"),
        &ar_rows,
    ) {
        on_warning(&format!("inflow_ar_coefficients: {e}"));
    }

    let annual_rows = inflow_models_to_annual_component_rows(inflow_models);
    if let Err(e) = write_inflow_annual_component(
        &stochastic_dir.join("inflow_annual_component.parquet"),
        &annual_rows,
    ) {
        on_warning(&format!("inflow_annual_component: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow::util::pretty::pretty_format_batches;
    use chrono::NaiveDate;
    use novomodelo_core::scenario::{
        AnnualComponent, ExternalLoadRow, ExternalScenarioRow, LoadModel, SamplingScheme,
    };
    use novomodelo_core::temporal::Block;
    use novomodelo_core::{
        EntityId, HorizonGraph, SeasonDefinition, SeasonMap, Stage, SystemBuilder,
    };
    use novomodelo_io::StageIdResolver;
    use novomodelo_io::output::policy::SEASON_CYCLE_CODE_ABSENT;
    use novomodelo_stochastic::test_support::{deficit_bus, saa_stage, sized_hydro};
    use novomodelo_stochastic::{ClassSchemes, OpeningTreeInputs, build_stochastic_context};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    use super::{
        BlockMode, CheckpointParams, InflowModel, SEASON_CYCLE_CODE_WEEKLY, SeasonCycleType,
        StochasticContext, StudySeasonManifest, System, build_season_manifest,
        export_stochastic_artifacts, hydro_season_orders, partial_policy_dir,
        training_block_provenance, write_checkpoint,
    };
    use crate::test_support::builders::{StageSpec, make_stage};
    use crate::test_support::{k_fan_setup, k_fan_system, snapshot_files};
    use crate::{CheckpointBasisStore, TrainingResult};

    /// A four-stage chain: nodes 1 and 2 are the interior ones, node 0 the
    /// root and node 3 the terminal.
    fn four_stage_chain() -> crate::setup::NodeGraph {
        use crate::setup::{
            NodeId, NodeOpenings, NodePos, NodeRuntime, NodeSuccessor, OpeningSource, StageIdx,
        };
        let openings = NodeOpenings {
            source: OpeningSource::Generated,
            offset: 0,
            len: 1,
            q: 1.0,
        };
        crate::setup::NodeGraph::new(
            (0..4).map(NodeId).collect(),
            (0..4)
                .map(|t| NodeRuntime {
                    stage: StageIdx(t),
                    pool_id: t,
                    openings,
                })
                .collect(),
            (0..4)
                .map(|t| {
                    if t < 3 {
                        vec![NodeSuccessor {
                            child: NodePos(t + 1),
                            probability: 1.0,
                        }]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            4,
            (0..4).map(StageIdx).collect(),
        )
    }

    /// The manifest's history is read from the interior pools only: none
    /// storing is `None`, each storing every state is `Whole`, each storing a
    /// window is that window, a storing root changes nothing, and interior pools
    /// that disagree are refused.
    #[test]
    fn the_state_history_is_read_from_the_interior_pools() {
        use std::num::{NonZeroU32, NonZeroU64};

        use super::{StateHistory, interior_state_history};
        use crate::cut::FutureCostFunction;

        let graph = four_stage_chain();
        let fresh = || FutureCostFunction::new(4, 1, 1, 4, &[0; 4]);

        let mut fcf = fresh();
        fcf.pools[0].enable_trial_states();
        assert_eq!(
            interior_state_history(&fcf, &graph).unwrap(),
            StateHistory::None
        );

        for pool in &mut fcf.pools[1..3] {
            pool.enable_trial_states();
        }
        assert_eq!(
            interior_state_history(&fcf, &graph).unwrap(),
            StateHistory::Whole
        );

        let mut fcf = fresh();
        for pool in &mut fcf.pools[1..3] {
            pool.enable_trial_states_within(NonZeroU64::new(3).unwrap(), 1);
        }
        assert_eq!(
            interior_state_history(&fcf, &graph).unwrap(),
            StateHistory::Window(NonZeroU32::new(3).unwrap())
        );

        let mut fcf = fresh();
        fcf.pools[1].enable_trial_states();
        let msg = interior_state_history(&fcf, &graph)
            .unwrap_err()
            .to_string();
        assert!(msg.contains("different trial-state histories"), "{msg}");
    }

    #[test]
    fn uniform_parallel_study_summarizes_without_per_stage_list() {
        let (summary, per_stage) =
            training_block_provenance(&[BlockMode::Parallel, BlockMode::Parallel]);
        assert_eq!(summary, "parallel");
        assert!(per_stage.is_empty());
    }

    #[test]
    fn uniform_chronological_study_summarizes_without_per_stage_list() {
        let (summary, per_stage) =
            training_block_provenance(&[BlockMode::Chronological, BlockMode::Chronological]);
        assert_eq!(summary, "chronological");
        assert!(per_stage.is_empty());
    }

    #[test]
    fn mixed_study_reports_mixed_summary_and_full_per_stage_list() {
        let (summary, per_stage) = training_block_provenance(&[
            BlockMode::Parallel,
            BlockMode::Chronological,
            BlockMode::Parallel,
        ]);
        assert_eq!(summary, "mixed");
        assert_eq!(per_stage, vec!["parallel", "chronological", "parallel"]);
    }

    fn stage_with_season(id: i32, season_id: Option<usize>) -> Stage {
        let mut stage = make_stage(
            0,
            StageSpec {
                season_id,
                blocks: vec![Block {
                    index: 0,
                    name: "SINGLE".to_string(),
                    duration_hours: 744.0,
                }],
                ..StageSpec::default()
            },
        );
        stage.id = id;
        stage
    }

    fn season_map(cycle_type: SeasonCycleType, n_seasons: usize) -> SeasonMap {
        SeasonMap {
            cycle_type,
            seasons: (0..n_seasons)
                .map(|id| SeasonDefinition {
                    id,
                    label: format!("S{id}"),
                    month_start: u32::try_from(id + 1).expect("season id fits a month"),
                    day_start: None,
                    month_end: None,
                    day_end: None,
                })
                .collect(),
        }
    }

    /// A 2-season `Weekly` cycle with sparse, non-contiguous ids `21`/`26` —
    /// mirrors the fixture that pinned `resolve_stage_seasons`'s densification.
    fn sparse_two_season_map() -> SeasonMap {
        SeasonMap {
            cycle_type: SeasonCycleType::Weekly,
            seasons: vec![
                SeasonDefinition {
                    id: 21,
                    label: "W22".to_string(),
                    month_start: 1,
                    day_start: None,
                    month_end: None,
                    day_end: None,
                },
                SeasonDefinition {
                    id: 26,
                    label: "W27".to_string(),
                    month_start: 1,
                    day_start: None,
                    month_end: None,
                    day_end: None,
                },
            ],
        }
    }

    fn inflow_model(hydro_id: i32, stage_id: i32, ar_coefficients: Vec<f64>) -> InflowModel {
        InflowModel {
            hydro_id: EntityId(hydro_id),
            stage_id,
            mean_m3s: 100.0,
            std_m3s: 20.0,
            ar_coefficients,
            residual_std_ratio: 1.0,
            annual: None,
        }
    }

    fn system_with(
        stages: Vec<Stage>,
        season_map: Option<SeasonMap>,
        inflow_models: Vec<InflowModel>,
    ) -> System {
        SystemBuilder::new()
            .stages(stages)
            .policy_graph(HorizonGraph {
                season_map,
                ..HorizonGraph::default()
            })
            .inflow_models(inflow_models)
            .build()
            .expect("test system must be valid")
    }

    #[test]
    fn season_descriptor_reports_dense_ordinals_for_a_sparse_weekly_cycle() {
        let stages = vec![
            stage_with_season(0, Some(21)),
            stage_with_season(1, Some(26)),
        ];
        let system = system_with(
            stages,
            Some(sparse_two_season_map()),
            vec![
                inflow_model(1, 0, vec![0.4]),
                inflow_model(1, 1, vec![0.25, 0.1]),
            ],
        );

        let manifest = build_season_manifest(&system).to_season_manifest();

        assert_eq!(manifest.cycle_code, SEASON_CYCLE_CODE_WEEKLY);
        assert_eq!(manifest.n_seasons, 2);
        assert_eq!(manifest.hydro_orders.len(), 1);
        assert_eq!(manifest.hydro_orders[0].hydro_id, 1);
        assert_eq!(manifest.hydro_orders[0].orders, vec![1, 2]);
    }

    #[test]
    fn season_descriptor_absent_when_no_season_map_is_declared() {
        let system = SystemBuilder::new()
            .build()
            .expect("empty system must be valid");

        let manifest = build_season_manifest(&system);

        assert_eq!(manifest.cycle_code, SEASON_CYCLE_CODE_ABSENT);
        assert_eq!(manifest.n_seasons, 0);
        assert!(manifest.hydro_orders.is_empty());
    }

    #[test]
    fn season_descriptor_orders_vector_length_equals_n_seasons() {
        let stages = vec![
            stage_with_season(0, Some(0)),
            stage_with_season(1, Some(1)),
            stage_with_season(2, Some(2)),
            stage_with_season(3, Some(3)),
        ];
        let system = system_with(
            stages,
            Some(season_map(SeasonCycleType::Monthly, 4)),
            vec![inflow_model(1, 0, vec![0.3])],
        );

        let manifest = build_season_manifest(&system).to_season_manifest();

        assert_eq!(manifest.n_seasons, 4);
        assert_eq!(manifest.hydro_orders.len(), 1);
        assert_eq!(manifest.hydro_orders[0].orders, vec![1, 0, 0, 0]);
    }

    /// [`hydro_season_orders`] is fed the same multiset of models in two
    /// different orders (bypassing `SystemBuilder`, which requires
    /// `inflow_models` pre-sorted) — the `BTreeMap` grouping must not leak
    /// input order into the output.
    #[test]
    fn season_descriptor_is_invariant_to_hydro_declaration_order() {
        let stage_to_season: HashMap<i32, usize> = [(0, 0), (1, 1)].into_iter().collect();

        let hydro_2_stage_0 = inflow_model(2, 0, vec![0.4]);
        let hydro_2_stage_1 = inflow_model(2, 1, vec![0.1]);
        let hydro_5_stage_0 = inflow_model(5, 0, vec![0.2, 0.05]);
        let hydro_5_stage_1 = inflow_model(5, 1, vec![0.3]);

        let declared_5_first = vec![
            hydro_5_stage_0.clone(),
            hydro_5_stage_1.clone(),
            hydro_2_stage_0.clone(),
            hydro_2_stage_1.clone(),
        ];
        let declared_2_first = vec![
            hydro_2_stage_0,
            hydro_2_stage_1,
            hydro_5_stage_0,
            hydro_5_stage_1,
        ];

        let from_5_first = hydro_season_orders(&declared_5_first, &stage_to_season, 2);
        let from_2_first = hydro_season_orders(&declared_2_first, &stage_to_season, 2);

        assert_eq!(from_5_first.len(), 2);
        assert_eq!(from_5_first[0].hydro_id, 2);
        assert_eq!(from_5_first[0].orders, vec![Some(1), Some(1)]);
        assert_eq!(from_5_first[1].hydro_id, 5);
        assert_eq!(from_5_first[1].orders, vec![Some(2), Some(1)]);
        assert_eq!(
            format!("{from_5_first:?}"),
            format!("{from_2_first:?}"),
            "hydro declaration order must not affect the descriptor"
        );
    }

    #[test]
    fn season_descriptor_records_zero_for_a_missing_hydro_season_pair() {
        let stages = vec![
            stage_with_season(0, Some(0)),
            stage_with_season(1, Some(1)),
            stage_with_season(2, Some(2)),
        ];
        // Hydro 7 has no inflow model for season 1.
        let system = system_with(
            stages,
            Some(season_map(SeasonCycleType::Monthly, 3)),
            vec![
                inflow_model(7, 0, vec![0.4]),
                inflow_model(7, 2, vec![0.2, 0.1]),
            ],
        );

        let manifest = build_season_manifest(&system).to_season_manifest();

        assert_eq!(manifest.n_seasons, 3);
        assert_eq!(manifest.hydro_orders.len(), 1);
        assert_eq!(manifest.hydro_orders[0].hydro_id, 7);
        assert_eq!(manifest.hydro_orders[0].orders, vec![1, 0, 2]);
    }

    /// The study-side descriptor tells "no inflow model reaches this season"
    /// (`None`) from "the study fitted order zero here" (`Some(0)`), which the
    /// zero-filled checkpoint wire vector above cannot: hydro 7 has no model
    /// at season 1, so its study-side entry is `None`, not `Some(0)`.
    #[test]
    fn season_descriptor_marks_a_season_with_no_inflow_model_as_no_opinion() {
        let stages = vec![
            stage_with_season(0, Some(0)),
            stage_with_season(1, Some(1)),
            stage_with_season(2, Some(2)),
        ];
        let system = system_with(
            stages,
            Some(season_map(SeasonCycleType::Monthly, 3)),
            vec![
                inflow_model(7, 0, vec![0.4]),
                inflow_model(7, 2, vec![0.2, 0.1]),
            ],
        );

        let manifest = build_season_manifest(&system);

        assert_eq!(manifest.hydro_orders.len(), 1);
        assert_eq!(manifest.hydro_orders[0].hydro_id, 7);
        assert_eq!(
            manifest.hydro_orders[0].orders,
            vec![Some(1), None, Some(2)]
        );
    }

    /// A synthesized pre-study season a partial-year study's AR lags reach
    /// back into counts as referenced, the same as any of the study's own
    /// stages: its study-side entry is `Some`, never the `None` an unvisited
    /// season carries.
    #[test]
    fn season_descriptor_keeps_gap_season_orders_from_synthesized_prestudy_stages() {
        // Declared study stages: ids 0..3, seasons 8..11 (Sep-Dec).
        let month_stage = |id: i32, season: usize, start: (i32, u32), end: (i32, u32)| {
            let mut stage = stage_with_season(id, Some(season));
            stage.start_date = NaiveDate::from_ymd_opt(start.0, start.1, 1).expect("valid date");
            stage.end_date = NaiveDate::from_ymd_opt(end.0, end.1, 1).expect("valid date");
            stage
        };
        let stages = vec![
            month_stage(0, 8, (2024, 9), (2024, 10)),
            month_stage(1, 9, (2024, 10), (2024, 11)),
            month_stage(2, 10, (2024, 11), (2024, 12)),
            month_stage(3, 11, (2024, 12), (2025, 1)),
        ];
        let system = system_with(
            stages,
            Some(season_map(SeasonCycleType::Monthly, 12)),
            vec![
                // Synthesized pre-study ids: -1 -> season 7 (Aug), -2 -> season 6 (Jul).
                inflow_model(1, -2, vec![0.1, 0.05, 0.02]),
                inflow_model(1, -1, vec![0.2, 0.1]),
                inflow_model(1, 0, vec![0.3]),
                inflow_model(1, 1, vec![0.3]),
                inflow_model(1, 2, vec![0.3]),
                inflow_model(1, 3, vec![0.3]),
            ],
        );

        let manifest = build_season_manifest(&system);

        assert_eq!(manifest.n_seasons, 12);
        assert_eq!(manifest.hydro_orders.len(), 1);
        let orders = &manifest.hydro_orders[0].orders;
        assert_eq!(orders.len(), 12);
        assert_eq!(
            orders[7],
            Some(2),
            "gap season 7 (Aug) must keep the synthesized stage -1's order"
        );
        assert_eq!(
            orders[6],
            Some(3),
            "gap season 6 (Jul) must keep the synthesized stage -2's order"
        );
        for &season in &[0_usize, 1, 2, 3, 4, 5] {
            assert_eq!(
                orders[season], None,
                "untouched gap season {season} has no inflow model and carries no opinion"
            );
        }

        let wire_orders = manifest.to_season_manifest().hydro_orders[0].orders.clone();
        assert_eq!(
            wire_orders,
            orders.iter().map(|o| o.unwrap_or(0)).collect::<Vec<u32>>(),
            "the wire projection reads every None as 0, leaving the checkpoint byte-identical"
        );
    }

    #[test]
    fn build_season_manifest_marks_only_seasons_study_stages_reach() {
        let mut stage = stage_with_season(0, Some(8));
        stage.start_date = NaiveDate::from_ymd_opt(2024, 9, 1).expect("valid date");
        stage.end_date = NaiveDate::from_ymd_opt(2024, 10, 1).expect("valid date");
        let system = system_with(
            vec![stage],
            Some(season_map(SeasonCycleType::Monthly, 12)),
            vec![
                inflow_model(1, -1, vec![0.2, 0.1]),
                inflow_model(1, 0, vec![0.3]),
            ],
        );

        let manifest = build_season_manifest(&system);

        assert_eq!(manifest.hydro_orders[0].orders[7], Some(2));
        let mut expected = vec![false; 12];
        expected[8] = true;
        assert_eq!(manifest.study_reached, expected);

        let all_reached = StudySeasonManifest {
            study_reached: vec![true; 12],
            ..manifest.clone()
        };
        assert_eq!(
            format!("{:?}", manifest.to_season_manifest()),
            format!("{:?}", all_reached.to_season_manifest()),
            "the mask never reaches the checkpoint wire"
        );
    }

    fn try_write_fan_checkpoint(
        policy_dir: &std::path::Path,
        complete: bool,
    ) -> Result<std::path::PathBuf, novomodelo_io::output::OutputError> {
        let fixture = k_fan_setup(2, 2, 1);
        let result = TrainingResult::new(
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            "test".to_string(),
            0,
            Vec::new(),
            Vec::new(),
            None,
            CheckpointBasisStore {
                complete,
                ..CheckpointBasisStore::default()
            },
        );
        let params = CheckpointParams {
            max_iterations: 1,
            forward_passes: 2,
            seed: 0,
        };
        write_checkpoint(
            policy_dir,
            &fixture.setup,
            &k_fan_system(2, false),
            &result,
            &params,
        )
    }

    fn write_fan_checkpoint(policy_dir: &std::path::Path, complete: bool) -> std::path::PathBuf {
        try_write_fan_checkpoint(policy_dir, complete).expect("write_checkpoint must succeed")
    }

    #[test]
    fn a_result_without_every_ranks_bases_is_written_beside_the_policy_directory() {
        let root = tempfile::tempdir().unwrap();
        let policy = root.path().join("policy");
        assert_eq!(write_fan_checkpoint(&policy, true), policy);
        let whole = snapshot_files(&policy);
        assert!(whole.contains_key(std::path::Path::new("manifest.bin")));

        let partial = write_fan_checkpoint(&policy, false);

        assert_eq!(Some(partial.clone()), partial_policy_dir(&policy));
        assert!(partial.join("manifest.bin").is_file());
        assert_eq!(
            snapshot_files(&policy),
            whole,
            "a partial policy leaves the whole checkpoint byte for byte"
        );
        assert_eq!(write_fan_checkpoint(&policy, false), partial);
        assert_eq!(snapshot_files(&policy), whole);
    }

    #[test]
    fn a_failed_runs_partial_policy_is_written_without_a_whole_checkpoint_present() {
        let root = tempfile::tempdir().unwrap();
        let policy = root.path().join("policy");

        let partial = write_fan_checkpoint(&policy, false);

        assert!(partial.join("manifest.bin").is_file());
        assert!(
            !policy.exists(),
            "the policy directory is not touched on the failure exit"
        );
    }

    #[test]
    fn a_result_with_every_ranks_bases_is_written_to_the_policy_directory() {
        let root = tempfile::tempdir().unwrap();
        let policy = root.path().join("policy");

        assert_eq!(write_fan_checkpoint(&policy, true), policy);

        assert!(policy.join("manifest.bin").is_file());
        assert!(!partial_policy_dir(&policy).unwrap().exists());
    }

    #[test]
    fn a_partial_policy_is_refused_for_a_policy_path_with_no_file_name() {
        let err = try_write_fan_checkpoint(std::path::Path::new(".."), false)
            .expect_err("a sibling of a path with no file name does not exist");

        assert!(
            matches!(&err, novomodelo_io::output::OutputError::IoError { source, .. }
                if source.kind() == std::io::ErrorKind::InvalidInput),
            "{err:?}"
        );
    }

    #[test]
    fn the_partial_policy_directory_is_a_sibling_named_after_the_policy_directory() {
        for policy in ["out/policy", "out/./policy", "out/policy/", "policy"] {
            let policy = std::path::Path::new(policy);
            let partial = partial_policy_dir(policy).expect("a path with a file name");
            assert_ne!(partial, policy, "{policy:?}");
            assert_eq!(partial.parent(), policy.parent(), "{policy:?}");
            assert!(
                partial
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("policy"),
                "{partial:?}"
            );
        }
        assert_eq!(partial_policy_dir(std::path::Path::new("..")), None);
    }

    /// Two stages of a declared AR(0) hydro 1 whose stage-0 row is missing, an AR(1)
    /// hydro 2, a hydro 3 with no declared row and an AR(0) hydro 4 with an annual
    /// component; external scenarios exist for every hydro.
    fn mixed_order_external_system() -> System {
        let annual = |stage_id| InflowModel {
            annual: Some(AnnualComponent {
                coefficient: 0.15,
                mean_m3s: 90.0,
                std_m3s: 12.0,
            }),
            ..inflow_model(4, stage_id, vec![])
        };
        let external_scenarios = [
            (0, 1, [10.0, 30.0]),
            (0, 2, [500.0, 700.0]),
            (0, 3, [1.0, 5.0]),
            (0, 4, [500.0, 700.0]),
            (1, 1, [40.0, 60.0]),
            (1, 2, [500.0, 700.0]),
            (1, 3, [7.0, 7.0]),
            (1, 4, [500.0, 700.0]),
        ]
        .into_iter()
        .flat_map(|(stage_id, hydro_id, values)| {
            (0..)
                .zip(values)
                .map(move |(scenario_id, value_m3s)| ExternalScenarioRow {
                    stage_id,
                    scenario_id,
                    hydro_id: EntityId(hydro_id),
                    value_m3s,
                })
        })
        .collect();
        SystemBuilder::new()
            .buses(vec![deficit_bus(0)])
            .hydros((1..=4).map(sized_hydro).collect())
            .stages(vec![saa_stage(0, 0, 2), saa_stage(1, 1, 2)])
            .inflow_models(vec![
                inflow_model(1, 1, vec![]),
                inflow_model(2, 0, vec![0.4]),
                inflow_model(2, 1, vec![0.3]),
                annual(0),
                annual(1),
            ])
            .external_scenarios(external_scenarios)
            .build()
            .expect("test system must be valid")
    }

    fn context_with(system: &System, schemes: ClassSchemes) -> StochasticContext {
        build_stochastic_context(
            system,
            42,
            None,
            &[],
            &[],
            OpeningTreeInputs::default(),
            schemes,
        )
        .expect("test context must build")
    }

    fn stochastic_context(system: &System, inflow_scheme: SamplingScheme) -> StochasticContext {
        context_with(
            system,
            ClassSchemes {
                inflow: Some(inflow_scheme),
                load: None,
                ncs: None,
            },
        )
    }

    fn export_to(system: &System, stochastic: &StochasticContext) -> tempfile::TempDir {
        let output = tempfile::tempdir().expect("tempdir");
        let mut warnings = Vec::new();
        export_stochastic_artifacts(output.path(), stochastic, system, None, &mut |message| {
            warnings.push(message.to_string());
        });
        assert!(warnings.is_empty(), "the export warned: {warnings:?}");
        output
    }

    /// The rows of an exported `stochastic/` file, in file order.
    fn exported_rows(output: &tempfile::TempDir, file: &str) -> Vec<String> {
        let reader = std::fs::File::open(output.path().join("stochastic").join(file))
            .unwrap_or_else(|error| panic!("{file} is exported: {error}"));
        let batches: Vec<_> = ParquetRecordBatchReaderBuilder::try_new(reader)
            .expect("parquet metadata")
            .build()
            .expect("parquet reader")
            .collect::<Result<_, _>>()
            .expect("parquet rows");
        pretty_format_batches(&batches)
            .expect("printable rows")
            .to_string()
            .lines()
            .filter(|line| line.starts_with('|'))
            .skip(1)
            .map(|line| line.split_whitespace().collect::<String>())
            .collect()
    }

    /// The rows of the three exported inflow files, in file order.
    fn exported_inflow_rows(system: &System, inflow_scheme: SamplingScheme) -> [Vec<String>; 3] {
        let output = export_to(system, &stochastic_context(system, inflow_scheme));

        [
            "inflow_seasonal_stats.parquet",
            "inflow_ar_coefficients.parquet",
            "inflow_annual_component.parquet",
        ]
        .map(|file| exported_rows(&output, file))
    }

    #[test]
    fn external_export_writes_the_effective_inflow_model_sorted_by_hydro_and_stage() {
        let [stats, ar, annual] =
            exported_inflow_rows(&mixed_order_external_system(), SamplingScheme::External);

        assert_eq!(
            stats,
            [
                "|1|0|20.0|10.0|",
                "|1|1|50.0|10.0|",
                "|2|0|100.0|20.0|",
                "|2|1|100.0|20.0|",
                "|3|0|3.0|2.0|",
                "|3|1|7.0|0.0|",
                "|4|0|100.0|20.0|",
                "|4|1|100.0|20.0|",
            ]
        );
        assert_eq!(ar, ["|2|0|1|0.4|", "|2|1|1|0.3|"]);
        assert_eq!(annual, ["|4|0|0.15|90.0|12.0|", "|4|1|0.15|90.0|12.0|"]);
    }

    #[test]
    fn in_sample_export_writes_the_declared_inflow_model() {
        let [stats, ar, annual] =
            exported_inflow_rows(&mixed_order_external_system(), SamplingScheme::InSample);

        assert_eq!(
            stats,
            [
                "|1|1|100.0|20.0|",
                "|2|0|100.0|20.0|",
                "|2|1|100.0|20.0|",
                "|4|0|100.0|20.0|",
                "|4|1|100.0|20.0|",
            ]
        );
        assert_eq!(ar, ["|2|0|1|0.4|", "|2|1|1|0.3|"]);
        assert_eq!(annual, ["|4|0|0.15|90.0|12.0|", "|4|1|0.15|90.0|12.0|"]);
    }

    #[test]
    fn an_inflow_model_error_warns_and_leaves_the_other_files_written() {
        let system = mixed_order_external_system();
        let stochastic = stochastic_context(&system, SamplingScheme::External);
        let output = tempfile::tempdir().expect("tempdir");
        let exported = output.path().join("stochastic");
        std::fs::create_dir_all(exported.join("inflow_seasonal_stats.parquet"))
            .expect("a directory where the stats file goes");
        let mut warnings = Vec::new();

        export_stochastic_artifacts(output.path(), &stochastic, &system, None, &mut |m| {
            warnings.push(m.to_string());
        });

        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with("inflow_seasonal_stats: "),
            "{warnings:?}"
        );
        for file in [
            "noise_openings.parquet",
            "inflow_ar_coefficients.parquet",
            "inflow_annual_component.parquet",
            "correlation.json",
        ] {
            assert!(exported.join(file).is_file(), "{file}");
        }
    }

    #[test]
    fn exported_noise_openings_read_back_on_renumbered_study_stages() {
        use novomodelo_io::scenarios::{
            assemble_opening_tree, parse_noise_openings, validate_noise_openings,
        };

        let system = SystemBuilder::new()
            .buses(vec![deficit_bus(0)])
            .hydros(vec![sized_hydro(1)])
            .stages(vec![saa_stage(0, 3, 2), saa_stage(1, 7, 3)])
            .inflow_models(vec![inflow_model(1, 3, vec![]), inflow_model(1, 7, vec![])])
            .build()
            .expect("test system must be valid");
        let stochastic = stochastic_context(&system, SamplingScheme::InSample);
        let output = export_to(&system, &stochastic);

        let rows = parse_noise_openings(
            &output
                .path()
                .join("stochastic")
                .join("noise_openings.parquet"),
        )
        .expect("the exported file parses");
        let mut stage_ids: Vec<i32> = rows.iter().map(|row| row.stage_id).collect();
        stage_ids.dedup();
        assert_eq!(stage_ids, [3, 7]);

        let resolver = StageIdResolver::from_study_stage_ids(&[3, 7]);
        let tree = stochastic.opening_tree();
        validate_noise_openings(&rows, tree.dim(), &[2, 3], &resolver)
            .expect("the exported file validates as an input");
        let read_back = assemble_opening_tree(rows, tree.dim(), &resolver);
        assert_eq!(
            read_back.openings_per_stage_slice(),
            tree.openings_per_stage_slice()
        );
        assert_eq!(read_back.data(), tree.data());
    }

    const LOAD_FILE: &str = "load_seasonal_stats.parquet";

    fn load_model(bus_id: i32, stage_id: i32, mean_mw: f64, std_mw: f64) -> LoadModel {
        LoadModel {
            bus_id: EntityId(bus_id),
            stage_id,
            mean_mw,
            std_mw,
        }
    }

    /// External load samples as `(stage_id, bus_id, value per scenario)`, out of
    /// canonical order, over buses 1 to 3 and stages 0 and 1.
    const SCATTERED_LOAD_SAMPLES: [(i32, i32, [f64; 2]); 6] = [
        (1, 3, [7.0, 7.0]),
        (0, 2, [500.0, 700.0]),
        (0, 1, [10.0, 30.0]),
        (1, 1, [40.0, 60.0]),
        (0, 3, [1.0, 5.0]),
        (1, 2, [500.0, 700.0]),
    ];

    fn external_load_system(declared: Vec<LoadModel>, samples: &[(i32, i32, [f64; 2])]) -> System {
        let external_rows = samples
            .iter()
            .flat_map(|&(stage_id, bus_id, values)| {
                (0..)
                    .zip(values)
                    .map(move |(scenario_id, value_mw)| ExternalLoadRow {
                        stage_id,
                        scenario_id,
                        bus_id: EntityId(bus_id),
                        value_mw,
                    })
            })
            .collect();
        SystemBuilder::new()
            .buses((0..=3).map(deficit_bus).collect())
            .hydros(vec![sized_hydro(1)])
            .stages(vec![saa_stage(0, 0, 2), saa_stage(1, 1, 2)])
            .inflow_models(vec![inflow_model(1, 0, vec![]), inflow_model(1, 1, vec![])])
            .load_models(declared)
            .external_load_scenarios(external_rows)
            .build()
            .expect("test system must be valid")
    }

    fn exported_with_load_scheme(
        system: &System,
        load_scheme: SamplingScheme,
    ) -> tempfile::TempDir {
        let schemes = ClassSchemes {
            inflow: None,
            load: Some(load_scheme),
            ncs: None,
        };
        export_to(system, &context_with(system, schemes))
    }

    #[test]
    fn external_export_writes_the_effective_load_model_sorted_by_bus_and_stage() {
        let declared = [
            vec![],
            vec![load_model(1, 0, 999.0, 0.0), load_model(1, 1, 999.0, 0.0)],
            vec![load_model(1, 0, 999.0, 5.0), load_model(1, 1, 999.0, 5.0)],
        ];

        for declared in declared {
            let system = external_load_system(declared.clone(), &SCATTERED_LOAD_SAMPLES);

            let output = exported_with_load_scheme(&system, SamplingScheme::External);

            assert_eq!(
                exported_rows(&output, LOAD_FILE),
                [
                    "|1|0|20.0|10.0|",
                    "|1|1|50.0|10.0|",
                    "|2|0|600.0|100.0|",
                    "|2|1|600.0|100.0|",
                    "|3|0|3.0|2.0|",
                    "|3|1|7.0|0.0|",
                ],
                "{declared:?}"
            );
        }
    }

    #[test]
    fn in_sample_export_writes_the_declared_load_model() {
        let declared = vec![
            load_model(1, 0, 999.0, 5.0),
            load_model(1, 1, 999.0, 0.0),
            load_model(2, 0, 111.0, 0.0),
        ];
        let system = external_load_system(declared, &SCATTERED_LOAD_SAMPLES);

        let output = exported_with_load_scheme(&system, SamplingScheme::InSample);

        assert_eq!(
            exported_rows(&output, LOAD_FILE),
            ["|1|0|999.0|5.0|", "|1|1|999.0|0.0|", "|2|0|111.0|0.0|"]
        );
    }

    #[test]
    fn the_load_file_is_written_when_a_load_model_is_a_noise_member_and_not_otherwise() {
        let deterministic = vec![load_model(1, 0, 999.0, 0.0), load_model(1, 1, 999.0, 0.0)];
        let stochastic = vec![load_model(1, 0, 999.0, 5.0), load_model(1, 1, 999.0, 5.0)];
        let constant_samples = [(0, 1, [50.0, 50.0]), (1, 1, [60.0, 60.0])];
        let constant_rows = Some(vec!["|1|0|50.0|0.0|", "|1|1|60.0|0.0|"]);
        let cases = [
            (
                deterministic.clone(),
                SCATTERED_LOAD_SAMPLES.to_vec(),
                SamplingScheme::InSample,
                None,
            ),
            (
                stochastic,
                constant_samples.to_vec(),
                SamplingScheme::External,
                constant_rows.clone(),
            ),
            (
                deterministic,
                constant_samples.to_vec(),
                SamplingScheme::External,
                constant_rows,
            ),
        ];

        for (declared, samples, scheme, rows) in cases {
            let system = external_load_system(declared, &samples);

            let output = exported_with_load_scheme(&system, scheme);

            match rows {
                None => assert!(
                    !output.path().join("stochastic").join(LOAD_FILE).exists(),
                    "{scheme:?}"
                ),
                Some(rows) => assert_eq!(exported_rows(&output, LOAD_FILE), rows, "{scheme:?}"),
            }
        }
    }
}
