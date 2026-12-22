//! Production model resolution: per-`(hydro, stage)` constant productivity or FPHA.
//!
//! Resolves each hydro's production function from the case directory: constant
//! productivity from the entity definition / parquet override, precomputed FPHA
//! hyperplanes, or FPHA hyperplanes fitted from reservoir geometry via the
//! `crate::fpha_fitting` pipeline. Produces the `ProductionModelSet`, the
//! per-hydro `ProductionModelSource` provenance, the `ρ_eq` override carried for
//! energy-conversion derivation, and the computed-FPHA export rows.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;

use novomodelo_core::temporal::Stage;
use novomodelo_core::{
    EntityId, EntityLabel, Hydro, StageId, StudyPos, System, entities::hydro::HydroGenerationModel,
    long_term_mean_inflow_by_hydro,
};
use novomodelo_io::CaseArtifacts;
use novomodelo_io::FphaDeviationPointRow;
use novomodelo_io::HydroReferenceVolumeFractions;
use novomodelo_io::extensions::PlaneReductionConfig;
use novomodelo_io::extensions::{
    FphaColumnLayout, FphaHyperplaneRow, HydroGeometryRow, ProductionModelConfig, ReferenceVolume,
    build_hydro_reference_volumes_resolved,
};

use super::types::{
    FphaFitDeviationEntry, FphaPlane, ProductionModelSet, ProductionModelSource,
    ResolvedProductionModel,
};
use crate::SddpError;
use crate::energy_conversion::{
    HydroEnergyProductivityOverride, build_hydro_energy_productivity_override,
};
use crate::fpha_fitting::{
    ForebayTable, FphaDeviationPoint, FphaFitDeviation, FphaFitResult, FphaFittingError,
    ProductionFunction, TailraceFamilies, TailraceSource, build_tailrace_families_map,
    fit_fpha_planes,
};
use crate::validation_reason::{ComputedPrerequisite, ProductionModelReason, ValidationReason};
// ── FPHA production model resolution ─────────────────────────────────────────

/// Return type for [`resolve_production_models_from_artifacts`]. Export rows are non-empty only
/// when at least one hydro uses `source: "computed"`; this function never does I/O.
type ResolveProductionResult = (
    ProductionModelSet,
    HydroEnergyProductivityOverride,
    Vec<(EntityId, ProductionModelSource)>,
    Vec<FphaHyperplaneRow>,
    Vec<(EntityId, StudyPos, f64)>,
    Vec<FphaFitDeviationEntry>,
    Vec<FphaDeviationPointRow>,
);

/// Resolve per-hydro per-stage production models from a pre-parsed
/// [`novomodelo_io::CaseArtifacts`] bundle.
///
/// Absent a `hydro_production_models.json` entry, every hydro falls back to its
/// entity [`HydroGenerationModel`]. `collect_deviation_points` is the run-level
/// opt-in from `config.exports.fpha_deviation_points`: `false` leaves the
/// deviation rows empty and the fit bit-identical (zero collection overhead). The
/// provenance vector is in canonical hydro ID order.
///
/// # Errors
///
/// | Condition                                                       | Error variant              |
/// | --------------------------------------------------------------- | -------------------------- |
/// | `Fpha` entity model with no config entry                        | [`SddpError::Validation`]  |
/// | `source: "computed"` with missing tailrace/losses/efficiency    | [`SddpError::Validation`]  |
/// | `source: "computed"` with no geometry rows for the hydro        | [`SddpError::Validation`]  |
/// | FPHA fitting pipeline error                                     | [`SddpError::Validation`]  |
/// | `gamma_v < 0` for any precomputed hyperplane                    | [`SddpError::Validation`]  |
/// | `gamma_s > 0` for any precomputed hyperplane                    | [`SddpError::Validation`]  |
/// | `gamma_q < 0` for any precomputed hyperplane                    | [`SddpError::Validation`]  |
/// | `kappa` not in `(0, 1]` for precomputed hyperplane              | [`SddpError::Validation`]  |
/// | Zero hyperplanes for an FPHA hydro at any stage                 | [`SddpError::Validation`]  |
/// | No precomputed hyperplane with `gamma_q > 0` for an FPHA hydro at a stage | [`SddpError::Validation`]  |
// RATIONALE: the lookup tables, the parallel per-hydro fit and the sequential flatten share one
// canonical-order determinism contract, so splitting would scatter it.
#[allow(clippy::too_many_lines)]
pub fn resolve_production_models_from_artifacts(
    system: &System,
    artifacts: &CaseArtifacts,
    collect_deviation_points: bool,
) -> Result<ResolveProductionResult, SddpError> {
    let override_table = build_hydro_energy_productivity_override(
        &artifacts.hydro_energy_productivity,
    )
    .map_err(|e| {
        SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::ProductivityOverride(Box::new(e)),
        ))
    })?;

    let prod_configs: &[ProductionModelConfig] = &artifacts.production_models;

    let plane_reduction = artifacts.plane_reduction.as_ref();

    let config_map: HashMap<EntityId, &ProductionModelConfig> =
        prod_configs.iter().map(|c| (c.hydro_id, c)).collect();

    let mut hyperplane_map: HashMap<(EntityId, Option<i32>), Vec<&FphaHyperplaneRow>> =
        HashMap::new();
    if prod_configs
        .iter()
        .any(ProductionModelConfig::uses_precomputed_fpha)
    {
        for row in &artifacts.fpha_hyperplanes {
            hyperplane_map
                .entry((row.hydro_id, row.stage_id))
                .or_default()
                .push(row);
        }
    }

    let uses_computed_fpha = prod_configs
        .iter()
        .any(ProductionModelConfig::uses_computed_fpha);

    let geometry_map: HashMap<EntityId, Vec<&HydroGeometryRow>> = if uses_computed_fpha {
        build_geometry_map(&artifacts.hydro_geometry)
    } else {
        HashMap::new()
    };

    let downstream_forebays = build_downstream_forebays(system, &geometry_map);

    let families_map: HashMap<EntityId, TailraceFamilies> =
        if uses_computed_fpha && !artifacts.tailrace_curves.is_empty() {
            build_tailrace_families_map(&artifacts.tailrace_curves, system.hydros())?
        } else {
            HashMap::new()
        };

    let long_term_mean_inflow_table: BTreeMap<EntityId, f64> = if uses_computed_fpha {
        long_term_mean_inflow_by_hydro(system.inflow_history())
    } else {
        BTreeMap::new()
    };

    let study_stages: Vec<&Stage> = system.stages().iter().filter(|s| s.id >= 0).collect();
    let n_stages = study_stages.len();
    let n_hydros = system.hydros().len();

    // The same resolved table feeds the energy-conversion reference in
    // `setup::build_energy_and_templates`, so the backwater level and the
    // productivity reference share one source of truth.
    let reference_volumes_hm3: Vec<(EntityId, StudyPos, f64)> = system
        .hydros()
        .iter()
        .flat_map(|hydro| {
            study_stages.iter().enumerate().map(|(stage_pos, stage)| {
                let rv = config_map
                    .get(&hydro.id)
                    .and_then(|config| config.resolve_stage(stage).reference_volume);
                let resolved =
                    resolve_reference_volume_hm3(rv, hydro.min_storage_hm3, hydro.max_storage_hm3);
                // Key by the 0-based `study_stages` position, NOT `stage.index`:
                // both consumers (`resolve_downstream_level`,
                // `build_energy_conversion_set`) query by study position;
                // `stage.index` shifts every key by the pre-study-stage count.
                (hydro.id, StudyPos(stage_pos), resolved)
            })
        })
        .collect();
    let reference_volume_fractions =
        build_hydro_reference_volumes_resolved(&reference_volumes_hm3, 0.0);

    let mut all_models: Vec<Vec<ResolvedProductionModel>> = Vec::with_capacity(n_hydros);
    let mut all_production_functions: Vec<Vec<Option<Arc<ProductionFunction>>>> =
        Vec::with_capacity(n_hydros);
    let mut all_declared_plane_ids: Vec<Vec<Vec<i32>>> = Vec::with_capacity(n_hydros);
    let mut provenance: Vec<(EntityId, ProductionModelSource)> = Vec::with_capacity(n_hydros);
    let mut export_rows: Vec<FphaHyperplaneRow> = Vec::new();
    let mut fpha_fit_deviations: Vec<FphaFitDeviationEntry> = Vec::new();
    // Per-sampled-point deviation rows, concatenated below in the same sequential
    // canonical-order flatten as `export_rows`. Empty unless the opt-in is on.
    let mut fpha_deviation_point_rows: Vec<FphaDeviationPointRow> = Vec::new();

    // Determinism: `par_iter().collect()` reassembles the fits in canonical
    // hydro order regardless of thread scheduling, and the sequential `Result`
    // collect returns the first failing hydro in that order (a parallel `Result`
    // collect returns whichever failure a thread reached first). The SEQUENTIAL
    // flatten below preserves `(hydro_id, stage_id, plane_id)` export ordering
    // bit-for-bit.
    // Collecting into a shared `Mutex<Vec>`, pushing rows from worker threads, or
    // keying the reduction seed on merge history would reorder the stream and break
    // bit-determinism.
    let fits: Vec<PerHydroFit> = system
        .hydros()
        .par_iter()
        .map(|hydro| {
            fit_one_hydro(
                hydro,
                &config_map,
                &geometry_map,
                &downstream_forebays,
                &families_map,
                &reference_volume_fractions,
                &hyperplane_map,
                &override_table,
                &study_stages,
                plane_reduction,
                n_stages,
                collect_deviation_points,
                &long_term_mean_inflow_table,
            )
        })
        .collect::<Vec<Result<PerHydroFit, SddpError>>>()
        .into_iter()
        .collect::<Result<Vec<_>, SddpError>>()?;
    for (hydro, fit) in system.hydros().iter().zip(fits) {
        if fit.provenance.1 == ProductionModelSource::NoTurbineCapacity {
            tracing::warn!(
                code = "sddp.production.fpha_no_turbine_capacity",
                arg.hydro_name = %hydro.name,
                arg.hydro_id = hydro.id.0,
                arg.max_turbined_m3s = hydro.max_turbined_m3s,
                arg.max_generation_mw = hydro.max_generation_mw,
                "{} requests FPHA but has no turbine capacity \
                 (max_turbined_m3s = {}, max_generation_mw = {}); modeling it with zero \
                 productivity",
                hydro.label(),
                hydro.max_turbined_m3s,
                hydro.max_generation_mw
            );
        }
        provenance.push(fit.provenance);
        export_rows.extend(fit.export_rows);
        fpha_deviation_point_rows.extend(fit.deviation_point_rows);
        all_models.push(fit.stage_models);
        all_production_functions.push(fit.fpha_production_functions);
        all_declared_plane_ids.push(fit.declared_plane_ids);
        let mut largest_volume_spread: Option<f64> = None;
        for diag in fit.fpha_deviations {
            if let Some(ratio) = diag.volume_spread_ratio {
                largest_volume_spread =
                    Some(largest_volume_spread.map_or(ratio, |largest| largest.max(ratio)));
            }
            fpha_fit_deviations.push(FphaFitDeviationEntry {
                hydro_id: hydro.id,
                stage_id: diag.stage_id,
                mean_abs_mw: diag.deviation.mean_abs_mw,
                max_abs_mw: diag.deviation.max_abs_mw,
                mean_signed_mw: diag.deviation.mean_signed_mw,
                relative: diag.deviation.relative,
            });
            if diag.deviation.exceeds_warn_threshold() {
                tracing::warn!(
                    code = "sddp.production.fpha_fit_deviation",
                    arg.hydro_name = %hydro.name,
                    arg.hydro_id = hydro.id.0,
                    arg.stage_id = diag.stage_id,
                    arg.deviation_percent = diag.deviation.relative * 100.0,
                    arg.mean_abs_mw = diag.deviation.mean_abs_mw,
                    arg.max_abs_mw = diag.deviation.max_abs_mw,
                    "{}",
                    poor_fit_warning(&hydro.label(), diag.stage_id, &diag.deviation)
                );
            }
        }
        if let Some(ratio) = largest_volume_spread {
            tracing::warn!(
                code = "sddp.production.fpha_volume_projection",
                arg.hydro_name = %hydro.name,
                arg.hydro_id = hydro.id.0,
                arg.volume_spread_ratio = ratio,
                "{}",
                volume_projection_warning(&hydro.label(), ratio)
            );
        }
    }

    let set = ProductionModelSet::new(all_models, system.hydros(), n_stages)
        .with_fpha_production_functions(all_production_functions)
        .with_declared_plane_ids(all_declared_plane_ids)?;
    Ok((
        set,
        override_table,
        provenance,
        export_rows,
        reference_volumes_hm3,
        fpha_fit_deviations,
        fpha_deviation_point_rows,
    ))
}

/// One computed-FPHA fit's deviation, recorded once per distinct fit (per
/// `SelectionMode` entry). `stage_id` is the first study stage the entry covers.
struct FphaDeviationDiagnostic {
    stage_id: i32,
    deviation: FphaFitDeviation,
    volume_spread_ratio: Option<f64>,
}

fn volume_projection_warning(hydro: &EntityLabel, volume_spread_ratio: f64) -> String {
    format!(
        "the FPHA fit for {hydro} treats generation as independent of storage, although \
         it varies with storage by up to {volume_spread_ratio:.5e} of the largest \
         generation on the fitting grid; the fitted planes have gamma_v = 0"
    )
}

fn poor_fit_warning(hydro: &EntityLabel, stage_id: i32, deviation: &FphaFitDeviation) -> String {
    format!(
        "FPHA fit for {hydro} (stage {stage_id}) deviates {:.1}% from the exact \
         production function (mean |Δ| {:.1} MW, max {:.1} MW); the \
         convex-hull approximation is poor here — typically a strongly \
         non-concave production surface that no single α correction can track",
        deviation.relative * 100.0,
        deviation.mean_abs_mw,
        deviation.max_abs_mw,
    )
}

/// One hydro's fit outputs, owned by value so the parallel fit shares no `&mut`
/// accumulator. Each `Vec` is in this hydro's stage order; the caller concatenates
/// them in `system.hydros()` order for a declaration-order-invariant result.
struct PerHydroFit {
    stage_models: Vec<ResolvedProductionModel>,
    provenance: (EntityId, ProductionModelSource),
    export_rows: Vec<FphaHyperplaneRow>,
    fpha_deviations: Vec<FphaDeviationDiagnostic>,
    /// Per-sampled-point rows; empty unless `collect_deviation_points` is on.
    deviation_point_rows: Vec<FphaDeviationPointRow>,
    /// `Some` at a computed-FPHA stage, `None` at every other.
    fpha_production_functions: Vec<Option<Arc<ProductionFunction>>>,
    /// Per stage, the plane ids of the input hyperplane rows; empty where none were read.
    declared_plane_ids: Vec<Vec<i32>>,
}

fn no_turbine_capacity_fit(hydro_id: EntityId, n_stages: usize) -> PerHydroFit {
    PerHydroFit {
        stage_models: vec![
            ResolvedProductionModel::ConstantProductivity { productivity: 0.0 };
            n_stages
        ],
        provenance: (hydro_id, ProductionModelSource::NoTurbineCapacity),
        export_rows: Vec::new(),
        fpha_deviations: Vec::new(),
        deviation_point_rows: Vec::new(),
        fpha_production_functions: vec![None; n_stages],
        declared_plane_ids: vec![Vec::new(); n_stages],
    }
}

fn has_hyperplane_rows(
    hyperplane_map: &HashMap<(EntityId, Option<i32>), Vec<&FphaHyperplaneRow>>,
    hydro_id: EntityId,
) -> bool {
    hyperplane_map.keys().any(|(id, _)| *id == hydro_id)
}

/// Resolve every study-stage production model for ONE hydro, returning the
/// per-hydro result by value with no shared `&mut` capture.
///
/// # Errors
///
/// Propagates the first [`SddpError`] from `determine_source`,
/// `fit_computed_planes_per_stage`, or `resolve_stage_model` for this hydro.
// Rationale: each argument is a distinct already-resolved upstream datum; a
// context struct would only relocate the same fields.
#[allow(clippy::too_many_arguments)]
fn fit_one_hydro(
    hydro: &Hydro,
    config_map: &HashMap<EntityId, &ProductionModelConfig>,
    geometry_map: &HashMap<EntityId, Vec<&HydroGeometryRow>>,
    downstream_forebays: &DownstreamForebays,
    families_map: &HashMap<EntityId, TailraceFamilies>,
    reference_volume_fractions: &HydroReferenceVolumeFractions,
    hyperplane_map: &HashMap<(EntityId, Option<i32>), Vec<&FphaHyperplaneRow>>,
    override_table: &HydroEnergyProductivityOverride,
    study_stages: &[&Stage],
    plane_reduction: Option<&PlaneReductionConfig>,
    n_stages: usize,
    collect_deviation_points: bool,
    long_term_mean_inflow_table: &BTreeMap<EntityId, f64>,
) -> Result<PerHydroFit, SddpError> {
    let config_entry = config_map.get(&hydro.id).copied();

    let source = determine_source(hydro, config_entry)?;

    if !hydro.has_turbine_capacity() {
        match source {
            ProductionModelSource::ComputedFromGeometry => {
                validate_computed_prerequisites(hydro, geometry_map)?;
                return Ok(no_turbine_capacity_fit(hydro.id, n_stages));
            }
            ProductionModelSource::PrecomputedHyperplanes
                if !has_hyperplane_rows(hyperplane_map, hydro.id) =>
            {
                return Ok(no_turbine_capacity_fit(hydro.id, n_stages));
            }
            _ => {}
        }
    }

    let mut export_rows: Vec<FphaHyperplaneRow> = Vec::new();
    let mut fpha_deviations: Vec<FphaDeviationDiagnostic> = Vec::new();
    let mut deviation_point_rows: Vec<FphaDeviationPointRow> = Vec::new();

    // Fit once per distinct `SelectionMode` entry (via the dedup in
    // `fit_computed_planes_per_stage`); each study stage carries the plane set of
    // the entry covering it.
    let (computed_planes_per_stage, fpha_production_functions) =
        if source == ProductionModelSource::ComputedFromGeometry {
            // Without `spillage_fit_max_m3s`, drives the lateral-secant
            // `S_max = 2·long-term mean inflow`; a history-less hydro yields `0.0`,
            // falling back to `2 × max_turbined`.
            let long_term_mean_inflow_m3s = long_term_mean_inflow_table
                .get(&hydro.id)
                .copied()
                .unwrap_or(0.0);
            let (planes_per_stage, production_functions) = fit_computed_planes_per_stage(
                hydro,
                config_entry,
                geometry_map,
                downstream_forebays,
                families_map,
                reference_volume_fractions,
                study_stages,
                long_term_mean_inflow_m3s,
                plane_reduction,
                collect_deviation_points,
                &mut export_rows,
                &mut fpha_deviations,
                &mut deviation_point_rows,
            )?;
            (Some(planes_per_stage), production_functions)
        } else {
            (None, vec![None; n_stages])
        };

    let mut stage_models: Vec<ResolvedProductionModel> = Vec::with_capacity(n_stages);
    let mut declared_plane_ids: Vec<Vec<i32>> = Vec::with_capacity(n_stages);
    for (stage_idx, stage) in study_stages.iter().enumerate() {
        let cached_stage_planes = computed_planes_per_stage
            .as_ref()
            .map(|per_stage| per_stage[stage_idx].as_slice());
        let model = resolve_stage_model(
            hydro,
            stage,
            config_entry,
            source,
            hyperplane_map,
            cached_stage_planes,
            Some(override_table),
        )?;
        let declared = match (&model, source) {
            (
                ResolvedProductionModel::Fpha { .. },
                ProductionModelSource::PrecomputedHyperplanes,
            ) => hyperplane_rows(hyperplane_map, hydro.id, stage.id)
                .map(|rows| rows.iter().map(|row| row.plane_id).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        declared_plane_ids.push(declared);
        stage_models.push(model);
    }

    Ok(PerHydroFit {
        stage_models,
        provenance: (hydro.id, source),
        export_rows,
        fpha_deviations,
        deviation_point_rows,
        fpha_production_functions,
        declared_plane_ids,
    })
}

/// O(1) lookup: `hydro_id` → geometry rows, sorted by volume.
fn build_geometry_map(
    geometry_rows: &[HydroGeometryRow],
) -> HashMap<EntityId, Vec<&HydroGeometryRow>> {
    let mut geometry_map: HashMap<EntityId, Vec<&HydroGeometryRow>> = HashMap::new();
    for row in geometry_rows {
        geometry_map.entry(row.hydro_id).or_default().push(row);
    }
    for rows in geometry_map.values_mut() {
        rows.sort_by(|a, b| a.volume_hm3.total_cmp(&b.volume_hm3));
    }
    geometry_map
}

type DownstreamForebays = HashMap<EntityId, Result<ForebayTable, FphaFittingError>>;

/// The forebay table of every plant some hydro discharges into, built once per
/// run; a table that fails to build is kept as its `Err`.
fn build_downstream_forebays(
    system: &System,
    geometry_map: &HashMap<EntityId, Vec<&HydroGeometryRow>>,
) -> DownstreamForebays {
    let downstream_ids: HashSet<EntityId> = system
        .hydros()
        .iter()
        .filter_map(|hydro| hydro.downstream_id)
        .collect();
    system
        .hydros()
        .iter()
        .filter(|downstream| downstream_ids.contains(&downstream.id))
        .filter_map(|downstream| {
            let geo_refs = geometry_map
                .get(&downstream.id)
                .filter(|rows| !rows.is_empty())?;
            let geo_rows: Vec<HydroGeometryRow> = geo_refs.iter().map(|r| (*r).clone()).collect();
            Some((
                downstream.id,
                ForebayTable::new(&geo_rows, downstream.label()),
            ))
        })
        .collect()
}

/// Resolve a plant's downstream reservoir level (m): the forebay surface
/// elevation of the plant `hydro` discharges into, at that plant's stage
/// reference volume. `None` when there is no downstream plant, or
/// `downstream_forebays` holds no table for it (the plant is absent or has no
/// geometry).
///
/// `stage_pos` is keyed to match the reference-volume resolver and
/// `build_energy_conversion_set`. The resolver already holds `v_ref` resolved to
/// absolute hm³, so it is consumed verbatim — do NOT re-apply the
/// `v_min + fraction·(..)` span formula here.
///
/// # Errors
///
/// [`SddpError::Validation`] naming both plants when the downstream plant's table
/// failed to build.
fn resolve_downstream_level(
    hydro: &Hydro,
    stage_pos: StudyPos,
    downstream_forebays: &DownstreamForebays,
    reference_volume_fractions: &HydroReferenceVolumeFractions,
) -> Result<Option<f64>, SddpError> {
    let Some(downstream_id) = hydro.downstream_id else {
        return Ok(None);
    };
    let Some(forebay) = downstream_forebays.get(&downstream_id) else {
        return Ok(None);
    };
    let forebay = forebay.as_ref().map_err(|err| {
        SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::DownstreamForebayUnreadable {
                hydro: hydro.label(),
                source: err.clone(),
            },
        ))
    })?;

    let v_ref = reference_volume_fractions.get(downstream_id, stage_pos);

    Ok(Some(forebay.height(v_ref)))
}

/// Fit FPHA planes for one `SelectionMode` entry's `FphaColumnLayout`, after
/// validating prerequisites (tailrace, losses, efficiency present).
///
/// `tailrace_source` changes only the `tailrace_level` the secant reads — never
/// the hull/α/secant procedure. `plane_reduction` `None` skips the merge pass.
/// `entry_level_bits` seeds the `Distance` reduction arm (with `hydro.id.0`);
/// `stage_id` is the stage the fit errors name.
fn fit_planes_for_hydro(
    hydro: &Hydro,
    config: &FphaColumnLayout,
    geometry_map: &HashMap<EntityId, Vec<&HydroGeometryRow>>,
    long_term_mean_inflow_m3s: f64,
    tailrace_source: TailraceSource,
    plane_reduction: Option<&PlaneReductionConfig>,
    stage_id: i32,
    entry_level_bits: u64,
    collect_deviation_points: bool,
) -> Result<FphaFitResult, SddpError> {
    validate_computed_prerequisites(hydro, geometry_map)?;

    let geo_rows_owned: Vec<HydroGeometryRow> = geometry_map
        .get(&hydro.id)
        .map_or(&[][..], Vec::as_slice)
        .iter()
        .map(|r| (*r).clone())
        .collect();

    Ok(fit_fpha_planes(
        &geo_rows_owned,
        hydro,
        config,
        long_term_mean_inflow_m3s,
        tailrace_source,
        plane_reduction,
        stage_id,
        entry_level_bits,
        collect_deviation_points,
    )?)
}

/// Resolve the [`TailraceSource`] for one (hydro, stage) pair: exact backwater
/// families coupled to the resolved downstream level when the plant is in
/// `families_map`, else the entity [`novomodelo_core::TailraceModel`] fallback.
///
/// # Errors
///
/// Propagates [`resolve_downstream_level`]'s error.
fn resolve_tailrace_source(
    hydro: &Hydro,
    stage_pos: StudyPos,
    families_map: &HashMap<EntityId, TailraceFamilies>,
    downstream_forebays: &DownstreamForebays,
    reference_volume_fractions: &HydroReferenceVolumeFractions,
) -> Result<TailraceSource, SddpError> {
    if let Some(families) = families_map.get(&hydro.id) {
        let downstream_level_m = resolve_downstream_level(
            hydro,
            stage_pos,
            downstream_forebays,
            reference_volume_fractions,
        )?;
        Ok(TailraceSource::Families {
            families: families.clone(),
            downstream_level_m,
        })
    } else {
        Ok(TailraceSource::Entity(hydro.tailrace.clone()))
    }
}

/// One per-hydro dedup-cache entry: the `(config, downstream-level bits)` key, the
/// fitted plane set, that fit's per-sampled-point deviation points and its
/// production function. The `Option<u64>` is the resolved `downstream_level_m` as
/// `f64::to_bits` (`None` for the entity fallback / unresolved level).
///
/// The deviation points and the production function are cached beside the planes so
/// a dedup'd stage reuses the same per-point rows and shares the same function —
/// they are a pure function of (config + level).
type FittedCacheEntry<'a> = (
    (&'a FphaColumnLayout, Option<u64>),
    Vec<FphaPlane>,
    Vec<FphaDeviationPoint>,
    Option<Arc<ProductionFunction>>,
);

/// Per-stage planes and production functions of one hydro's computed-FPHA fit.
type StageFits = (Vec<Vec<FphaPlane>>, Vec<Option<Arc<ProductionFunction>>>);

/// Fit computed-FPHA planes per study stage for one hydro, deduplicating
/// identical `SelectionMode` entries. Returns one plane set and one production
/// function per study stage (in `study_stages` order; empty and `None` for a stage
/// whose entry selects a non-FPHA model) and appends export rows,
/// per-distinct-fit diagnostics, and (opt-in) per-point rows in canonical
/// `(stage_id, …)` order.
///
/// ## Contract — the dedup key MUST include the downstream level
///
/// The key is `(FphaColumnLayout, Option<u64>)`: the config paired with the
/// resolved `downstream_level_m` as `f64::to_bits`. Keying on the
/// `FphaColumnLayout` ALONE is the wrong-but-compiling alternative — two stages
/// with the same config but different backwater levels would collapse to one fit,
/// silently using one stage's tailrace for the other. `to_bits` makes the match
/// exact and order-invariant (no `f64` `PartialEq`).
///
/// # Errors
///
/// - An FPHA stage, or a stage no entry covers, mapping to no `fpha_config`
///   → [`SddpError::Validation`].
/// - Fitting errors propagate via [`fit_planes_for_hydro`], naming the hydro.
// Rationale: each argument is a distinct already-resolved input; a context struct
// would only relocate the same fields.
#[allow(clippy::too_many_arguments)]
fn fit_computed_planes_per_stage(
    hydro: &Hydro,
    config_entry: Option<&ProductionModelConfig>,
    geometry_map: &HashMap<EntityId, Vec<&HydroGeometryRow>>,
    downstream_forebays: &DownstreamForebays,
    families_map: &HashMap<EntityId, TailraceFamilies>,
    reference_volume_fractions: &HydroReferenceVolumeFractions,
    study_stages: &[&Stage],
    long_term_mean_inflow_m3s: f64,
    plane_reduction: Option<&PlaneReductionConfig>,
    collect_deviation_points: bool,
    export_rows: &mut Vec<FphaHyperplaneRow>,
    diagnostics: &mut Vec<FphaDeviationDiagnostic>,
    deviation_point_rows: &mut Vec<FphaDeviationPointRow>,
) -> Result<StageFits, SddpError> {
    // Linear scan over `PartialEq` rather than a hash map: `FphaColumnLayout` holds
    // f64 fields (no `Eq`/`Hash`) and the per-hydro entry count is small.
    let mut fitted: Vec<FittedCacheEntry> = Vec::new();
    let mut per_stage: Vec<Vec<FphaPlane>> = Vec::with_capacity(study_stages.len());
    let mut production_functions: Vec<Option<Arc<ProductionFunction>>> =
        Vec::with_capacity(study_stages.len());

    for (stage_pos, stage) in study_stages.iter().enumerate() {
        let resolution = config_entry.map(|c| c.resolve_stage(stage));
        if resolution
            .as_ref()
            .and_then(|r| r.model)
            .is_some_and(|model| model != HydroGenerationModel::Fpha)
        {
            per_stage.push(Vec::new());
            production_functions.push(None);
            continue;
        }
        let config = resolution.and_then(|r| r.fpha_config).ok_or_else(|| {
            SddpError::from(ValidationReason::ProductionModel(
                ProductionModelReason::ComputedStageUncovered {
                    hydro: hydro.label(),
                    stage: stage.id,
                },
            ))
        })?;

        let tailrace_source = resolve_tailrace_source(
            hydro,
            StudyPos(stage_pos),
            families_map,
            downstream_forebays,
            reference_volume_fractions,
        )?;
        let level_bits = match &tailrace_source {
            TailraceSource::Families {
                downstream_level_m, ..
            } => downstream_level_m.map(f64::to_bits),
            TailraceSource::Entity(_) => None,
        };

        let key = (config, level_bits);
        let (planes, deviation_points, production_function) =
            if let Some((_, planes, points, function)) =
                fitted.iter().find(|(k, _, _, _)| *k == key)
            {
                (planes.clone(), points.clone(), function.clone())
            } else {
                let fit_result = fit_planes_for_hydro(
                    hydro,
                    config,
                    geometry_map,
                    long_term_mean_inflow_m3s,
                    tailrace_source,
                    plane_reduction,
                    stage.id,
                    // Level bits double as the `Distance`-arm seed; `None` → 0.
                    level_bits.unwrap_or(0),
                    collect_deviation_points,
                )?;
                // One push per distinct fit (the caller applies the warn threshold).
                diagnostics.push(FphaDeviationDiagnostic {
                    stage_id: stage.id,
                    deviation: fit_result.deviation,
                    volume_spread_ratio: fit_result.volume_spread_ratio,
                });
                fitted.push((
                    key,
                    fit_result.planes.clone(),
                    fit_result.deviation_points.clone(),
                    fit_result.production_function.clone(),
                ));
                (
                    fit_result.planes,
                    fit_result.deviation_points,
                    fit_result.production_function,
                )
            };

        for point in &deviation_points {
            deviation_point_rows.push(FphaDeviationPointRow {
                hydro_id: hydro.id,
                stage_id: Some(stage.id),
                v: point.v,
                q: point.q,
                fph_exact: point.fph_exact,
                fpha_fitted: point.fpha_fitted,
                deviation: point.deviation,
                relative: point.relative_to_peak,
            });
        }

        for (plane_id, plane) in planes.iter().enumerate() {
            // The in-memory plane already carries the α-scaled coefficients;
            // exporting with `kappa = 1.0` makes the precomputed read-back
            // (`intercept = gamma_0 * kappa`) reproduce them verbatim. `kappa` MUST
            // stay 1.0 — any other value re-scales already-corrected coefficients on
            // read-back (double-correction).
            //
            // Rationale: a plane count is its fitted hull's facet count, which the
            // fitting grid bounds far below i32::MAX, so truncation and wrap are
            // unreachable.
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            export_rows.push(FphaHyperplaneRow {
                hydro_id: hydro.id,
                stage_id: Some(stage.id),
                plane_id: plane_id as i32,
                gamma_0: plane.intercept,
                gamma_v: plane.gamma_v,
                gamma_q: plane.gamma_q,
                gamma_s: plane.gamma_s,
                kappa: 1.0,
                valid_v_min_hm3: None,
                valid_v_max_hm3: None,
                valid_q_max_m3s: None,
            });
        }

        per_stage.push(planes);
        production_functions.push(production_function);
    }

    Ok((per_stage, production_functions))
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Default reference operating volume as a fraction of the `[v_min, v_max]`
/// operating band [dimensionless, in `[0, 1]`], applied when no entry declares a
/// `reference_volume`. The sole owner of this literal: changing it shifts every
/// undeclared plant's resolved reference volume.
pub(crate) const DEFAULT_REFERENCE_VOLUME_FRACTION: f64 = 0.65;

/// Resolve a [`ReferenceVolume`] to an absolute storage value (`hm³`) against the
/// plant's `[v_min, v_max]` operating band.
///
/// The percentile and default arms multiply the span `(v_max − v_min)` — never
/// divide — so a degenerate `v_max == v_min` band yields `v_min`, not a `0/0` NaN.
pub(crate) fn resolve_reference_volume_hm3(
    rv: Option<&ReferenceVolume>,
    v_min: f64,
    v_max: f64,
) -> f64 {
    match rv {
        Some(ReferenceVolume::AbsoluteHm3(volume_hm3)) => *volume_hm3,
        Some(ReferenceVolume::Percentile(percentile)) => v_min + percentile * (v_max - v_min),
        None => v_min + DEFAULT_REFERENCE_VOLUME_FRACTION * (v_max - v_min),
    }
}

/// Validate that a hydro with `source: "computed"` has `tailrace`,
/// `hydraulic_losses`, `efficiency`, and at least one geometry row.
///
/// # Policy rationale
///
/// The production-function math could default each missing field (zero tailrace,
/// lossless penstock, 100% efficiency), but requiring all three as `Some` forces
/// the operator to declare them explicitly rather than silently accept partial
/// geometry that yields physically inconsistent envelopes.
///
/// # Errors
///
/// Returns `SddpError::Validation` naming the first missing prerequisite and the hydro.
fn validate_computed_prerequisites(
    hydro: &Hydro,
    geometry_map: &HashMap<EntityId, Vec<&HydroGeometryRow>>,
) -> Result<(), SddpError> {
    let missing = if hydro.tailrace.is_none() {
        Some(ComputedPrerequisite::Tailrace)
    } else if hydro.hydraulic_losses.is_none() {
        Some(ComputedPrerequisite::HydraulicLosses)
    } else if hydro.efficiency.is_none() {
        Some(ComputedPrerequisite::Efficiency)
    } else if geometry_map.get(&hydro.id).is_none_or(Vec::is_empty) {
        Some(ComputedPrerequisite::GeometryData)
    } else {
        None
    };

    if let Some(missing_item) = missing {
        return Err(SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::ComputedPrerequisiteMissing {
                hydro: hydro.label(),
                missing: missing_item,
            },
        )));
    }

    Ok(())
}

/// Determine the [`ProductionModelSource`] for one hydro (the high-level
/// classification only), rejecting unsupported cases before any Parquet load.
fn determine_source(
    hydro: &Hydro,
    config_entry: Option<&ProductionModelConfig>,
) -> Result<ProductionModelSource, SddpError> {
    if let Some(config) = config_entry {
        if config.uses_computed_fpha() {
            return Ok(ProductionModelSource::ComputedFromGeometry);
        }
        Ok(if config.uses_fpha() {
            ProductionModelSource::PrecomputedHyperplanes
        } else {
            ProductionModelSource::DefaultConstant
        })
    } else {
        match &hydro.generation_model {
            HydroGenerationModel::ConstantProductivity => {
                Ok(ProductionModelSource::DefaultConstant)
            }
            HydroGenerationModel::Fpha => Err(SddpError::from(ValidationReason::ProductionModel(
                ProductionModelReason::FphaWithoutConfigEntry {
                    hydro: hydro.label(),
                },
            ))),
        }
    }
}

/// Resolve the production model for one (hydro, stage) pair.
///
/// `cached_computed_planes` carries planes fitted once per hydro by the outer
/// loop (when `source == ComputedFromGeometry`), so the fitting pipeline does not
/// re-run per stage.
fn resolve_stage_model(
    hydro: &Hydro,
    stage: &Stage,
    config_entry: Option<&ProductionModelConfig>,
    source: ProductionModelSource,
    hyperplane_map: &HashMap<(EntityId, Option<i32>), Vec<&FphaHyperplaneRow>>,
    cached_computed_planes: Option<&[FphaPlane]>,
    productivity_override: Option<&HydroEnergyProductivityOverride>,
) -> Result<ResolvedProductionModel, SddpError> {
    // `novomodelo_io::validation::productivity_resolution` rejects both-JSON-and-parquet
    // at load time, so this override lookup never silently masks a JSON value.
    let parquet_productivity =
        productivity_override.and_then(|o| o.equivalent_productivity(hydro.id, StageId(stage.id)));

    if let Some(config) = config_entry {
        let resolution = config.resolve_stage(stage);

        if resolution.model == Some(HydroGenerationModel::Fpha) {
            if source == ProductionModelSource::ComputedFromGeometry {
                let planes = cached_computed_planes
                    .ok_or_else(|| {
                        SddpError::from(ValidationReason::Internal(format!(
                            "{} is ComputedFromGeometry but no cached planes \
                             were provided to resolve_stage_model",
                            hydro.label()
                        )))
                    })?
                    .to_vec();
                Ok(ResolvedProductionModel::Fpha { planes })
            } else {
                build_fpha_model(hydro, stage, hyperplane_map)
            }
        } else {
            // Resolution order (matches build_energy_conversion_set): parquet
            // override first, then JSON. The validator guarantees exactly one
            // source supplies the value, so a `None` here is a validator gap.
            let productivity = parquet_productivity
                .or(resolution.productivity)
                .unwrap_or_else(|| {
                    debug_assert!(
                        false,
                        "non-FPHA {}/{} reached resolve_stage_model with productivity=None; \
                         see novomodelo_io::validation::productivity_resolution",
                        hydro.name, stage.id
                    );
                    0.0
                });
            Ok(ResolvedProductionModel::ConstantProductivity { productivity })
        }
    } else {
        // No JSON entry: the parquet override is the supplier; the sentinel is
        // unreachable in production (the validator rejects this case at load time).
        let productivity = parquet_productivity.unwrap_or_else(|| {
            debug_assert!(
                false,
                "non-FPHA {}/{} reached resolve_stage_model with productivity=None; \
                 see novomodelo_io::validation::productivity_resolution",
                hydro.name, stage.id
            );
            0.0
        });
        Ok(ResolvedProductionModel::ConstantProductivity { productivity })
    }
}

/// The hyperplane rows of one (hydro, stage): the stage-specific ones, else the all-stage ones.
fn hyperplane_rows<'a, 'r>(
    hyperplane_map: &'a HashMap<(EntityId, Option<i32>), Vec<&'r FphaHyperplaneRow>>,
    hydro_id: EntityId,
    stage_id: i32,
) -> Option<&'a [&'r FphaHyperplaneRow]> {
    hyperplane_map
        .get(&(hydro_id, Some(stage_id)))
        .or_else(|| hyperplane_map.get(&(hydro_id, None)))
        .map(Vec::as_slice)
}

/// Build an `Fpha` `ResolvedProductionModel` for one (hydro, stage) pair.
///
/// Stage-specific rows `(hydro_id, Some(stage.id))` take priority over the global
/// `(hydro_id, None)` all-stage rows. Each `FphaPlane` intercept is the pre-scaled
/// `gamma_0 * kappa`. At least one row must have `gamma_q > 0`, otherwise generation
/// would not depend on turbined flow.
fn build_fpha_model(
    hydro: &Hydro,
    stage: &Stage,
    hyperplane_map: &HashMap<(EntityId, Option<i32>), Vec<&FphaHyperplaneRow>>,
) -> Result<ResolvedProductionModel, SddpError> {
    let rows = hyperplane_rows(hyperplane_map, hydro.id, stage.id).ok_or_else(|| {
        SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::NoHyperplaneRowsForStage {
                hydro: hydro.label(),
                stage: stage.id,
            },
        ))
    })?;

    if rows.is_empty() {
        return Err(SddpError::from(ValidationReason::Internal(format!(
            "{} has zero hyperplane rows for stage {}.",
            hydro.label(),
            stage.id
        ))));
    }

    let mut planes: Vec<FphaPlane> = Vec::with_capacity(rows.len());
    for row in rows {
        validate_hyperplane_row(hydro, stage, row)?;
        planes.push(FphaPlane {
            intercept: row.gamma_0 * row.kappa,
            gamma_v: row.gamma_v,
            gamma_q: row.gamma_q,
            gamma_s: row.gamma_s,
        });
    }

    if !rows.iter().any(|row| row.gamma_q > 0.0) {
        return Err(SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::NoPositiveTurbinedCoefficient {
                hydro: hydro.label(),
                stage: stage.id,
            },
        )));
    }

    Ok(ResolvedProductionModel::Fpha { planes })
}

/// Validate the physical constraints for one `FphaHyperplaneRow`.
///
/// Returns `Err(SddpError::Validation(...))` when any constraint is violated.
///
/// Constraints:
///
/// - `gamma_v >= 0` — higher storage must not decrease generation; zero is valid
///   for constant-head plants where head does not depend on volume
/// - `gamma_s <= 0` — spillage reduces generation
/// - `gamma_q >= 0` — more turbined flow must not decrease generation; zero is valid
///   where the capacity ceiling flattens the surface
/// - `kappa ∈ (0, 1]` — correction factor range
fn validate_hyperplane_row(
    hydro: &Hydro,
    stage: &Stage,
    row: &FphaHyperplaneRow,
) -> Result<(), SddpError> {
    let ctx = format!(
        "{} plane {} stage {}",
        hydro.label(),
        row.plane_id,
        stage.id
    );

    if row.gamma_v < 0.0 {
        return Err(SddpError::from(ValidationReason::Internal(format!(
            "{ctx}: gamma_v must be >= 0 (higher storage must not decrease generation; \
             zero is valid for constant-head plants), got gamma_v = {}",
            row.gamma_v
        ))));
    }

    if row.gamma_s > 0.0 {
        return Err(SddpError::from(ValidationReason::Internal(format!(
            "{ctx}: gamma_s must be <= 0 (spillage reduces generation), \
             got gamma_s = {}",
            row.gamma_s
        ))));
    }

    if row.gamma_q < 0.0 {
        return Err(SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::TurbinedCoefficientNegative {
                hydro: hydro.label(),
                plane: row.plane_id,
                stage: stage.id,
                gamma_q: row.gamma_q,
            },
        )));
    }

    if row.kappa <= 0.0 || row.kappa > 1.0 {
        return Err(SddpError::from(ValidationReason::ProductionModel(
            ProductionModelReason::CorrectionFactorOutOfRange {
                hydro: hydro.label(),
                plane: row.plane_id,
                stage: stage.id,
                kappa: row.kappa,
            },
        )));
    }

    Ok(())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests;
