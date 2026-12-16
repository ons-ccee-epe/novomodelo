use std::collections::HashMap;
#[cfg(any(test, feature = "test-support"))]
use std::ops::Range;

use novomodelo_core::{EntityId, Stage, System};
use novomodelo_solver::StageTemplate;
use novomodelo_stochastic::normal::precompute::PrecomputedNormal;
use novomodelo_stochastic::par::precompute::PrecomputedPar;

use crate::SddpError;
use crate::bucket_topology::TransitBucketTopology;
use crate::hydro_models::{EvaporationModelSet, ProductionModelSet};

use super::inflow_coupling::{InflowCoupling, InflowCouplingSink};
#[cfg(any(test, feature = "test-support"))]
use super::layout::RowFamily;
use super::layout::{ResolvedTables, StageGeometry, StageLayout, TemplateBuildCtx};
use super::{
    GenericConstraintRowEntry, LoadBusTerms, LpBuildInputs, StateBox, columns, entries, rows,
    scaling,
};
use crate::lp::indexer::StateSpace;

pub(crate) mod canonical;

/// Outcome of [`build_stage_templates`]: one [`StageTemplate`] per study stage
/// plus the per-stage offsets and counts the forward/backward/simulation passes
/// need. The per-stage `Vec`s are parallel — index `s` of each refers to stage `s`.
#[derive(Debug, Clone)]
pub struct StageTemplates {
    /// One structural LP template per study stage, in stage order.
    pub templates: Vec<StageTemplate>,
    /// Per-stage admissible box for every outgoing state dimension, built by
    /// `postprocess_templates` from the physical column bounds before column
    /// scaling. Empty until then; read it through `state_boxes()`.
    state_boxes: Vec<StateBox>,
    /// `templates` as built, before `postprocess_templates` scaled them.
    #[cfg(any(test, feature = "test-support"))]
    pre_scaling_templates: Vec<StageTemplate>,
    /// Per-stage structural row families, in allocation order.
    #[cfg(any(test, feature = "test-support"))]
    row_families: Vec<Vec<(RowFamily, Range<usize>)>>,
    /// Per-stage block durations in hours (`block_hours_per_stage[stage]` is length
    /// `n_blocks`). Converts load-balance duals $/MW → $/`MWh`:
    /// `spot_price = dual / block_hours`.
    pub block_hours_per_stage: Vec<Vec<f64>>,
    /// Resolved objective cost-scale factor (`modeling.cost_scale_factor`,
    /// the resolved `cost_scale_factor` scalar). Every non-theta objective
    /// coefficient was divided by this at template build time; cost-domain
    /// reporting boundaries multiply back by it.
    pub cost_scale_factor: f64,
    /// Position in the `buses` slice of each bus patched with load noise, one per
    /// row of `load_bus_terms`, in the order of the first member each serves. Bus
    /// `i`'s load-balance base row is [`StageGeometry::load_balance_row`].
    pub load_bus_indices: Vec<usize>,
    /// The loads of each bus in `load_bus_indices`, row for row.
    pub load_bus_terms: LoadBusTerms,
    /// Per-stage metadata for the constraint rows at stage `s`: one
    /// [`GenericConstraintRowEntry`] per active generic `(constraint, block)`
    /// pair.
    pub generic_constraint_row_entries: Vec<Vec<GenericConstraintRowEntry>>,
    /// Per-stage equipment geometry for simulation extraction.
    ///
    /// `geometry_per_stage[stage_idx]` holds the stage-correct column and row
    /// ranges for every block-major equipment family at that stage, sourced from
    /// the per-stage `StageLayout`. A single global stage-0 geometry would carry
    /// `n_blks`-striped bases/lengths that misread any stage with a differing
    /// block count. Length equals `templates.len()`. Threaded into
    /// `StageExtractionSpec` so the simulation read-path addresses the columns the
    /// solved primal occupies at the stage being extracted.
    pub geometry_per_stage: Vec<StageGeometry>,
    /// Per-stage realized-inflow coupling; length equals `templates.len()`.
    pub inflow_coupling_per_stage: Vec<InflowCoupling>,
    /// Per-stage deterministic bus load (MW, bus-major and block-minor; `0` for a load-noise
    /// member), unscaled: the load-balance RHS before row scaling, and what a solve reads for a
    /// bus without load noise. Length equals `templates.len()`.
    pub deterministic_loads_per_stage: Vec<Vec<f64>>,
    /// Mapping from target hydro ID to source hydro indices that divert to it.
    ///
    /// Used by the simulation extraction pipeline to compute `diverted_inflow_m3s`.
    /// Empty when no hydros have diversion.
    pub diversion_upstream: HashMap<EntityId, Vec<usize>>,
    /// Per-stage hydro productivities (MW per m³/s) for simulation extraction.
    ///
    /// `hydro_productivities_per_stage[stage][h]` is the productivity of hydro `h`
    /// at stage `stage`, accounting for per-stage overrides.  FPHA hydros have 0.0.
    pub hydro_productivities_per_stage: Vec<Vec<f64>>,
}

impl StageTemplates {
    /// All-empty [`StageTemplates`] for a study with zero stages.
    /// `cost_scale_factor` carries through — a system-level value well-defined
    /// even with no stages.
    #[must_use]
    pub(crate) fn empty(cost_scale_factor: f64) -> Self {
        Self {
            templates: Vec::new(),
            state_boxes: Vec::new(),
            #[cfg(any(test, feature = "test-support"))]
            pre_scaling_templates: Vec::new(),
            #[cfg(any(test, feature = "test-support"))]
            row_families: Vec::new(),
            block_hours_per_stage: Vec::new(),
            cost_scale_factor,
            load_bus_indices: Vec::new(),
            load_bus_terms: LoadBusTerms::EMPTY,
            generic_constraint_row_entries: Vec::new(),
            geometry_per_stage: Vec::new(),
            inflow_coupling_per_stage: Vec::new(),
            deterministic_loads_per_stage: Vec::new(),
            diversion_upstream: HashMap::new(),
            hydro_productivities_per_stage: Vec::new(),
        }
    }

    /// Number of buses patched with load noise (CSR rows).
    #[inline]
    #[must_use]
    pub fn n_loads(&self) -> usize {
        self.load_bus_indices.len()
    }

    /// The per-stage state boxes, one per template.
    ///
    /// # Panics
    ///
    /// In debug builds, when read before `postprocess_templates` fills them.
    pub(crate) fn state_boxes(&self) -> &[StateBox] {
        debug_assert_eq!(
            self.state_boxes.len(),
            self.templates.len(),
            "state_boxes read before postprocess_templates filled them"
        );
        &self.state_boxes
    }

    /// Fills the per-stage state boxes, one per template.
    pub(crate) fn set_state_boxes(&mut self, state_boxes: Vec<StateBox>) {
        debug_assert_eq!(
            state_boxes.len(),
            self.templates.len(),
            "set_state_boxes needs one state box per stage"
        );
        self.state_boxes = state_boxes;
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn record_pre_scaling(&mut self) {
        self.pre_scaling_templates.clone_from(&self.templates);
    }

    /// The templates as built, before `postprocess_templates` scaled them;
    /// empty until it runs.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn pre_scaling_templates(&self) -> &[StageTemplate] {
        &self.pre_scaling_templates
    }

    /// Per-stage structural row families, in allocation order.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn row_families(&self) -> &[Vec<(RowFamily, Range<usize>)>] {
        &self.row_families
    }
}

/// Per-stage outputs of [`build_single_stage_template`], transposed by
/// [`assemble_stage_templates_output`] into the parallel per-stage `Vec`s of
/// [`StageTemplates`]. Adding a per-stage datum is one field here plus one
/// transpose line in the assembler.
pub(super) struct StageBuildOutput {
    pub template: StageTemplate,
    pub gc_entries: Vec<GenericConstraintRowEntry>,
    /// Stage-correct equipment column ranges for simulation extraction, computed
    /// from this stage's [`StageLayout`].
    pub equipment_geometry: StageGeometry,
    pub inflow_coupling: InflowCoupling,
    pub deterministic_loads: Vec<f64>,
    #[cfg(any(test, feature = "test-support"))]
    pub row_families: Vec<(RowFamily, Range<usize>)>,
}

/// Construct the [`StageBuildOutput`] for a single study stage.
///
/// # Errors
///
/// [`SddpError::LpIndexOverflow`] when the stage LP does not fit the solver's `i32`
/// indices.
pub(super) fn build_single_stage_template(
    ctx: &TemplateBuildCtx<'_>,
    stage: &Stage,
    stage_idx: usize,
) -> Result<StageBuildOutput, SddpError> {
    let layout = StageLayout::new(ctx, stage, stage_idx);

    let (col_lower, mut col_upper, mut objective) =
        columns::fill_stage_columns(ctx, stage, stage_idx, &layout);
    let (mut row_lower, mut row_upper) = rows::fill_stage_rows(ctx, stage, stage_idx, &layout);
    let mut inflow_sink = InflowCouplingSink::new(layout.state.hydro_count);
    let mut col_entries =
        entries::build_stage_matrix_entries(ctx, stage, stage_idx, &layout, &mut inflow_sink);

    let mut buffers = entries::LpMatrixBuffers {
        col_entries: &mut col_entries,
        col_upper: &mut col_upper,
        objective: &mut objective,
        row_lower: &mut row_lower,
        row_upper: &mut row_upper,
    };
    entries::fill_generic_constraint_entries(
        ctx,
        stage,
        stage_idx,
        &layout,
        &mut buffers,
        &mut inflow_sink,
    );

    let inflow_coupling = inflow_sink.finish(&row_lower, &row_upper);

    finalize_stage_objective(ctx, stage_idx, &layout, &mut objective);

    // CSC invariant: each column's entries must be row-sorted.
    for col_entry_vec in &mut col_entries {
        col_entry_vec.sort_unstable_by_key(|&(row, _)| row);
    }

    let (col_starts, row_indices, values) = entries::assemble_csc(&col_entries, stage.id)?;

    let template = StageTemplate {
        num_cols: layout.num_cols,
        num_rows: layout.rows.num_rows,
        num_nz: col_entries.iter().map(Vec::len).sum(),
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
    };

    #[cfg(any(test, feature = "test-support"))]
    let row_families = layout.row_families();

    Ok(StageBuildOutput {
        template,
        gc_entries: layout.generic_constraint_rows,
        equipment_geometry: layout.geometry,
        inflow_coupling,
        deterministic_loads: layout.deterministic_loads,
        #[cfg(any(test, feature = "test-support"))]
        row_families,
    })
}

/// Turn the stage's raw costs into its final objective: every coefficient but
/// θ's is divided by the cost scale factor, and θ takes the stage's one-step
/// discount factor, which cascades every later stage's cost to the root exactly
/// once.
///
/// θ is not divided because the Benders cuts already bound it by the scaled
/// future cost.
fn finalize_stage_objective(
    ctx: &TemplateBuildCtx<'_>,
    stage_idx: usize,
    layout: &StageLayout,
    objective: &mut [f64],
) {
    debug_assert_eq!(
        ctx.time_value.discount_factors().len(),
        ctx.resolved.bounds.n_stages(),
        "time_value.discount_factors must have length n_stages"
    );
    let theta_col = layout.col_theta();
    let cost_scale_factor = ctx.resolved.resolved_parameters.cost_scale_factor;
    for (i, coeff) in objective.iter_mut().enumerate() {
        if i != theta_col {
            *coeff /= cost_scale_factor;
        }
    }
    objective[theta_col] = ctx.time_value.discount_factors()[stage_idx];
}

/// Synthesize one entity-model per `(entity, stage)` for every entity in
/// `entity_ids`, reading `(mean, std)` from `normal_lp` at its own canonical
/// position. `entity_ids`/`study_stages` MUST be exactly the shape `normal_lp`
/// was built over (a `debug_assert` enforces it) — this is a pure positional
/// read, never a re-derivation from raw rows. Shared by the external library
/// builders' standardization-moment derivation
/// (`build_external_load_library` / `build_external_ncs_library`), so a
/// library's standardization and `novomodelo_stochastic::context`'s
/// reconstruction read the identical moments rather than each re-deriving
/// independently.
pub(crate) fn models_from_normal<M>(
    normal_lp: &PrecomputedNormal,
    entity_ids: &[EntityId],
    study_stages: &[&Stage],
    constructor: impl Fn(EntityId, i32, f64, f64) -> M,
) -> Vec<M> {
    debug_assert_eq!(
        normal_lp.n_entities(),
        entity_ids.len(),
        "normal_lp must be built over exactly entity_ids"
    );
    debug_assert_eq!(
        normal_lp.n_stages(),
        study_stages.len(),
        "normal_lp must be built over exactly study_stages"
    );
    let mut models = Vec::with_capacity(study_stages.len() * entity_ids.len());
    for (stage_idx, stage) in study_stages.iter().enumerate() {
        for (entity_idx, &entity_id) in entity_ids.iter().enumerate() {
            models.push(constructor(
                entity_id,
                stage.id,
                normal_lp.mean(stage_idx, entity_idx),
                normal_lp.std(stage_idx, entity_idx),
            ));
        }
    }
    models
}

/// Build one [`StageTemplate`] per study stage from a fully loaded [`System`].
///
/// The templates encode the complete structural LP for each SDDP subproblem
/// in CSC format, ready for bulk-loading via `SolverInterface::load_model`.
/// They are constructed once at solver initialisation and shared read-only
/// across all solver threads.
///
/// ## Column and row layout
///
/// See the module-level documentation for the full LP layout.
/// Key dimensions for a stage with N hydros, T thermals, Lines lines,
/// B buses, K blocks per stage, and F FPHA hydros each with M planes:
///
/// - `num_cols` and `num_rows` are computed by `layout::StageLayout` —
///   see `layout.rs` for the authoritative column and row counts
///
/// ## Objective coefficients
///
/// Costs are expressed in `$/MWh` (thermal, deficit, excess, lines) multiplied
/// by the block duration in hours so they integrate to $/block.  Storage, lag,
/// incoming-storage, theta, turbine, and spillage columns carry zero or small
/// regularization costs drawn from the resolved penalty tables.
///
/// Each inflow-slack column `sigma_inf_h` carries `inflow_nonnegativity_cost *
/// total_stage_hours` under `penalty` and `truncation_with_penalty`, and 0 under
/// `truncation`.
///
/// FPHA generation columns carry objective coefficient 0.0 by default.
///
/// ## Inflow non-negativity
///
/// When `inflow_method.has_slack_columns()` is `true`, each hydro has one
/// inflow-slack column carrying exactly z's water-row entries (its own rows, or a
/// `PreFilling` plant's short-circuit target's). Its template bounds are `[0, ∞)`
/// under `penalty` and `[0, 0]` under the truncation methods, whose bounds are
/// patched per solve.
///
/// ## FPHA hydros
///
/// For hydros whose resolved production model at a given stage is FPHA,
/// generation becomes a free variable `g_{h,k} ∈ [0, max_generation_mw]`
/// bounded by M hyperplane constraints:
///
/// ```text
/// g_{h,k} - gamma_v/2*v - gamma_v/2*v_in - gamma_q*q_{h,k} - gamma_s*s_{h,k} <= gamma_0
/// ```
///
/// The `v_in` contribution propagates through the LP via the matrix coefficient
/// `-gamma_v/2` on the incoming-storage column; when `v_in` is pinned by that
/// column's bounds its value automatically enters the FPHA constraint
/// right-hand side.
///
/// Returns empty templates for a system with zero stages.  All entity counts
/// may be zero (valid for degenerate test systems).
///
/// ## Evaporation hydros
///
/// For hydros whose evaporation model is
/// `EvaporationModel::Linearized`,
/// three stage-level columns are added per hydro (evaporation outflow,
/// `f_evap_plus`, `f_evap_minus`).  The evaporation-outflow column is bounded
/// symmetrically `[-q_max, +q_max]` so a negative value can absorb net rainfall
/// input on the lake surface; `f_evap_plus` and `f_evap_minus` are bounded
/// `[0, +inf)`.  The evaporation-outflow column carries objective coefficient
/// 0.0; the violation slacks carry the evaporation penalty.  One equality
/// constraint row is added per evaporation hydro with
/// `row_lower == row_upper == intercept_m3s`.
///
/// # Errors
///
/// [`SddpError::LpIndexOverflow`] when a stage LP does not fit the solver's `i32`
/// indices.
pub(crate) fn build_stage_templates(
    system: &System,
    par_lp: &PrecomputedPar,
    production_models: &ProductionModelSet,
    evaporation_models: &EvaporationModelSet,
    state_layout: &StateSpace,
    topology: &TransitBucketTopology,
    inputs: LpBuildInputs<'_>,
) -> Result<StageTemplates, SddpError> {
    let study_stages: Vec<_> = system.stages().iter().filter(|s| s.id >= 0).collect();
    let n_hydros = system.hydros().len();

    debug_assert!(
        par_lp.n_stages() == 0
            || (par_lp.n_stages() == study_stages.len() && par_lp.n_hydros() == n_hydros),
        "PrecomputedPar has {} stages x {} hydros but system has {} stages x {} hydros",
        par_lp.n_stages(),
        par_lp.n_hydros(),
        study_stages.len(),
        n_hydros
    );

    if study_stages.is_empty() {
        return Ok(StageTemplates::empty(
            inputs.resolved_parameters.cost_scale_factor,
        ));
    }

    let ctx = build_template_build_ctx(
        system,
        production_models,
        evaporation_models,
        state_layout,
        topology,
        &inputs,
    );

    let stage_outputs = study_stages
        .iter()
        .enumerate()
        .map(|(stage_idx, stage)| build_single_stage_template(&ctx, stage, stage_idx))
        .collect::<Result<_, _>>()?;

    Ok(assemble_stage_templates_output(
        stage_outputs,
        inputs.load_bus_indices,
        inputs.load_bus_terms,
        inputs.diversion_upstream,
        inputs.hydro_productivities_per_stage,
        &study_stages,
        inputs.resolved_parameters.cost_scale_factor,
    ))
}

/// Build the [`TemplateBuildCtx`] shared across all per-stage builds from
/// `system`'s slices and the fields it borrows from `inputs`.
fn build_template_build_ctx<'a>(
    system: &'a System,
    production_models: &'a ProductionModelSet,
    evaporation_models: &'a EvaporationModelSet,
    state: &'a StateSpace,
    topology: &'a TransitBucketTopology,
    inputs: &'a LpBuildInputs<'a>,
) -> TemplateBuildCtx<'a> {
    let ctx = TemplateBuildCtx {
        hydros: system.hydros(),
        thermals: system.thermals(),
        lines: system.lines(),
        buses: system.buses(),
        loads: system.loads(),
        load_centers: &inputs.load_centers,
        load_noise_members: &inputs.load_noise_members,
        cascade: system.cascade(),
        hydro_cell_index: inputs.hydro_cell_index,
        resolved: ResolvedTables {
            bounds: system.bounds(),
            penalties: system.penalties(),
            resolved_generic_bounds: system.resolved_generic_bounds(),
            resolved_ncs_bounds: system.resolved_ncs_bounds(),
            resolved_ncs_factors: system.resolved_ncs_factors(),
            resolved_parameters: inputs.resolved_parameters,
            resolved_generic_coefficients: inputs.resolved_generic_coefficients,
        },
        positions: &inputs.positions,
        production_models,
        evaporation_models,
        generic_constraints: system.generic_constraints(),
        non_controllable_sources: system.non_controllable_sources(),
        pumping_stations: system.pumping_stations(),
        contracts: system.contracts(),
        diversion_upstream: &inputs.diversion_upstream,
        state,
        study_dims: inputs.study_dims,
        time_value: inputs.time_value,
        filling_v_target: &inputs.filling_v_target,
        topology,
        tailrace_lateral: &inputs.tailrace_lateral,
    };
    debug_assert_eq!(
        ctx.tailrace_lateral.len(),
        ctx.hydros.len(),
        "one tailrace-flow record per hydro"
    );
    ctx
}

/// Transpose the per-stage `Vec<StageBuildOutput>` into the parallel per-stage
/// `Vec`s of [`StageTemplates`], moving in the resolved load-bus indices and
/// terms, diversion map, and hydro productivities.
fn assemble_stage_templates_output(
    stage_outputs: Vec<StageBuildOutput>,
    load_bus_indices: Vec<usize>,
    load_bus_terms: LoadBusTerms,
    diversion_upstream: HashMap<EntityId, Vec<usize>>,
    hydro_productivities_per_stage: Vec<Vec<f64>>,
    study_stages: &[&Stage],
    cost_scale_factor: f64,
) -> StageTemplates {
    let n_study = stage_outputs.len();
    let mut templates = Vec::with_capacity(n_study);
    let mut generic_constraint_row_entries = Vec::with_capacity(n_study);
    let mut geometry_per_stage = Vec::with_capacity(n_study);
    let mut inflow_coupling_per_stage = Vec::with_capacity(n_study);
    let mut deterministic_loads_per_stage = Vec::with_capacity(n_study);
    #[cfg(any(test, feature = "test-support"))]
    let mut row_families = Vec::with_capacity(n_study);
    for out in stage_outputs {
        templates.push(out.template);
        generic_constraint_row_entries.push(out.gc_entries);
        geometry_per_stage.push(out.equipment_geometry);
        inflow_coupling_per_stage.push(out.inflow_coupling);
        deterministic_loads_per_stage.push(out.deterministic_loads);
        #[cfg(any(test, feature = "test-support"))]
        row_families.push(out.row_families);
    }

    let block_hours_per_stage = scaling::compute_stage_hours(study_stages);

    StageTemplates {
        templates,
        state_boxes: Vec::new(),
        #[cfg(any(test, feature = "test-support"))]
        pre_scaling_templates: Vec::new(),
        #[cfg(any(test, feature = "test-support"))]
        row_families,
        block_hours_per_stage,
        cost_scale_factor,
        load_bus_indices,
        load_bus_terms,
        generic_constraint_row_entries,
        geometry_per_stage,
        inflow_coupling_per_stage,
        deterministic_loads_per_stage,
        diversion_upstream,
        hydro_productivities_per_stage,
    }
}

#[cfg(test)]
mod tests;
