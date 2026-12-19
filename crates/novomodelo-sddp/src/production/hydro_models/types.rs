//! Runtime data types for the hydro production and evaporation pipelines.
//!
//! These are the preprocessed output types the LP builder, energy-conversion
//! derivation, and CLI/Python summary display read:
//!
//! - `ResolvedProductionModel` and `ProductionModelSet` — resolved production
//!   functions (constant productivity or FPHA hyperplanes) indexed by hydro and stage.
//! - `EvaporationModel` and `EvaporationModelSet` — linearized evaporation
//!   coefficients indexed by hydro plant.
//! - `HydroModelProvenance` — tracks the source of each hydro's production and
//!   evaporation model for display and auditing.
//! - `HydroModelSummary` — aggregated statistics for display after preprocessing.
//! - `PrepareHydroModelsResult` — bundles all pipeline outputs.
//!
//! These types live in `novomodelo-sddp` because they are algorithm-specific (FPHA
//! hyperplane approximation is an SDDP concept). They must not be placed in
//! `novomodelo-core`.

use std::collections::HashMap;
use std::sync::Arc;

use novomodelo_core::{EntityId, Hydro, StudyPos, System};
use novomodelo_io::FphaDeviationPointRow;
use novomodelo_io::FphaHyperplaneRow;
use novomodelo_io::HydroGeometryRow;
use novomodelo_stochastic::{FNV1A_OFFSET, fnv1a_fold};
use serde::{Deserialize, Serialize};

use crate::SddpError;
use crate::energy_conversion::HydroEnergyProductivityOverride;
use crate::fpha_fitting::ProductionFunction;
use crate::validation_reason::ValidationReason;

// ── Fingerprint folding ───────────────────────────────────────────────────────

fn fold_count(hash: u64, count: usize) -> u64 {
    fnv1a_fold(hash, &(count as u64).to_le_bytes())
}

fn fold_bits(hash: u64, values: &[f64]) -> u64 {
    values.iter().fold(hash, |hash, value| {
        fnv1a_fold(hash, &value.to_bits().to_le_bytes())
    })
}

// ── Hyperplane types ──────────────────────────────────────────────────────────

/// A single FPHA hyperplane. The intercept is the pre-scaled `gamma_0 * kappa`,
/// added to the constraint RHS verbatim — the LP builder must not re-scale it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FphaPlane {
    /// Pre-scaled intercept (`gamma_0 * kappa`).
    pub intercept: f64,
    /// Storage (volume) coefficient.
    pub gamma_v: f64,
    /// Turbined-flow coefficient.
    pub gamma_q: f64,
    /// Tailrace lateral-flow coefficient (MW per m³/s): spill times the own-outflow factor
    /// plus the declared influences of other plants; the spill coefficient when the hydro
    /// declares no `tailrace_flow`.
    pub gamma_s: f64,
}

// ── Resolved production model ─────────────────────────────────────────────────

/// A fully-resolved hydro production model for one (hydro, stage) pair.
#[derive(Debug, Clone)]
pub enum ResolvedProductionModel {
    /// Constant productivity: generation = `productivity * turbined_flow`.
    ConstantProductivity {
        /// Productivity coefficient (MW per m³/s).
        productivity: f64,
    },
    /// FPHA hyperplane approximation with `M` linearisation planes.
    Fpha {
        /// Ordered set of hyperplanes; each constrains the generation variable.
        planes: Vec<FphaPlane>,
    },
}

// ── Production model set ──────────────────────────────────────────────────────

/// Resolved production models for all (hydro, stage) combinations, indexed
/// `stage_models[hydro][stage]`. Access via [`model`](ProductionModelSet::model).
#[derive(Debug, Clone)]
pub struct ProductionModelSet {
    /// `stage_models[h][t]` is the resolved production model for hydro `h` at stage `t`.
    stage_models: Vec<Vec<ResolvedProductionModel>>,
    /// Number of stages (inner dimension).
    n_stages: usize,
    /// `[h][t]` is the fit's production function at a computed-FPHA stage; empty when
    /// none are kept.
    fpha_production_functions: Vec<Vec<Option<Arc<ProductionFunction>>>>,
    /// `[h][t]` holds the plane ids an input file declared, in plane order; empty for a
    /// computed stage, whose plane id is its position. Empty when no stage declares any.
    declared_plane_ids: Vec<Vec<Vec<i32>>>,
}

impl ProductionModelSet {
    /// Construct a `ProductionModelSet` from `models[hydro][stage]`.
    ///
    /// # Panics
    ///
    /// Panics if `models.len() != hydros.len()` or any inner `Vec` length
    /// differs from `n_stages`.
    #[must_use]
    pub fn new(
        models: Vec<Vec<ResolvedProductionModel>>,
        hydros: &[Hydro],
        n_stages: usize,
    ) -> Self {
        assert_eq!(
            models.len(),
            hydros.len(),
            "outer dimension must equal hydros.len()"
        );
        assert!(
            models.iter().all(|row| row.len() == n_stages),
            "each hydro's stage vector must have length n_stages"
        );
        Self {
            stage_models: models,
            n_stages,
            fpha_production_functions: Vec::new(),
            declared_plane_ids: Vec::new(),
        }
    }

    /// Keeps the plane ids each input hyperplane row declared, `per_hydro[h][t]`.
    ///
    /// # Errors
    ///
    /// [`SddpError::Validation`] when a non-empty list differs in length from the plane
    /// count of its `(hydro, stage)`.
    pub(crate) fn with_declared_plane_ids(
        mut self,
        per_hydro: Vec<Vec<Vec<i32>>>,
    ) -> Result<Self, SddpError> {
        debug_assert_eq!(
            per_hydro.len(),
            self.n_hydros(),
            "outer dimension must equal n_hydros"
        );
        for (hydro, per_stage) in per_hydro.iter().enumerate() {
            for (stage, ids) in per_stage.iter().enumerate() {
                let n_planes = match self.model(hydro, stage) {
                    ResolvedProductionModel::Fpha { planes } => planes.len(),
                    ResolvedProductionModel::ConstantProductivity { .. } => 0,
                };
                if !ids.is_empty() && ids.len() != n_planes {
                    return Err(SddpError::from(ValidationReason::Internal(format!(
                        "hydro index {hydro} stage index {stage} declares {} plane ids for {n_planes} planes",
                        ids.len()
                    ))));
                }
            }
        }
        self.declared_plane_ids = per_hydro;
        Ok(self)
    }

    /// The id of plane `position` of `(hydro, stage)`: the declared one, or the position
    /// when the planes were computed.
    #[must_use]
    pub fn plane_id(&self, hydro: usize, stage: usize, position: usize) -> i32 {
        self.declared_plane_ids
            .get(hydro)
            .and_then(|per_stage| per_stage.get(stage))
            .and_then(|ids| ids.get(position))
            .copied()
            .unwrap_or_else(|| i32::try_from(position).unwrap_or(i32::MAX))
    }

    /// Keeps each hydro's per-stage production functions, `per_hydro[h][t]`.
    pub(crate) fn with_fpha_production_functions(
        mut self,
        per_hydro: Vec<Vec<Option<Arc<ProductionFunction>>>>,
    ) -> Self {
        debug_assert_eq!(
            per_hydro.len(),
            self.n_hydros(),
            "outer dimension must equal n_hydros"
        );
        debug_assert!(
            per_hydro.iter().all(|row| row.len() == self.n_stages),
            "each hydro's stage vector must have length n_stages"
        );
        self.fpha_production_functions = per_hydro;
        self
    }

    /// The production function fitted for `(h, t)`; `None` at a stage without one or
    /// out of range.
    pub(crate) fn fpha_production_function(
        &self,
        h: usize,
        t: usize,
    ) -> Option<&Arc<ProductionFunction>> {
        self.fpha_production_functions.get(h)?.get(t)?.as_ref()
    }

    /// Resolved production model at `(hydro, stage)`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `hydro >= n_hydros` or `stage >= n_stages`.
    #[must_use]
    pub fn model(&self, hydro: usize, stage: usize) -> &ResolvedProductionModel {
        debug_assert!(
            hydro < self.stage_models.len(),
            "hydro index {hydro} out of bounds (n_hydros = {})",
            self.stage_models.len()
        );
        debug_assert!(
            stage < self.n_stages,
            "stage index {stage} out of bounds (n_stages = {})",
            self.n_stages
        );
        &self.stage_models[hydro][stage]
    }

    /// Number of hydro plants.
    #[must_use]
    pub fn n_hydros(&self) -> usize {
        self.stage_models.len()
    }

    /// Number of stages.
    #[must_use]
    pub fn n_stages(&self) -> usize {
        self.n_stages
    }

    fn fold_fingerprint(&self, hash: u64) -> u64 {
        let hash = fold_count(fold_count(hash, self.n_hydros()), self.n_stages);
        self.stage_models
            .iter()
            .flatten()
            .fold(hash, |hash, model| match model {
                ResolvedProductionModel::ConstantProductivity { productivity } => {
                    fold_bits(fnv1a_fold(hash, &[0]), &[*productivity])
                }
                ResolvedProductionModel::Fpha { planes } => planes.iter().fold(
                    fold_count(fnv1a_fold(hash, &[1]), planes.len()),
                    |hash, plane| {
                        fold_bits(
                            hash,
                            &[plane.intercept, plane.gamma_v, plane.gamma_q, plane.gamma_s],
                        )
                    },
                ),
            })
    }
}

// ── Linearized evaporation ────────────────────────────────────────────────────

/// Sign of a month's evaporation coefficient (`coefficients_mm`).
///
/// Set during model preparation from the coefficient itself, never derived from
/// the linearization's intercept or slope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaporationCoefficientSign {
    /// Net evaporation: the coefficient is greater than zero.
    Positive,
    /// Net rain: the coefficient is less than zero.
    Negative,
    /// The coefficient is exactly zero.
    Zero,
}

/// Linearized evaporation coefficients for one (hydro, stage) pair.
///
/// The stage-averaged evaporation outflow (m³/s) is approximated as:
///
/// ```text
/// evaporation_outflow = intercept_m3s + volume_slope_m3s_per_hm3 · V
/// ```
///
/// where `V` is the reservoir volume (hm³). The coefficients absorb the
/// `1 / (3.6 · hours of the stage's calendar month)` factor that converts the
/// `monthly_evaporation_mm · A(V)` volume per month (mm·km²/month) into the
/// stage-averaged flow consumed by the water balance row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearizedEvaporation {
    /// Constant term of the linearized evaporation outflow (m³/s).
    pub intercept_m3s: f64,
    /// Volume-dependent slope of the linearized evaporation outflow ((m³/s)/hm³).
    pub volume_slope_m3s_per_hm3: f64,
    /// Sign of the stage's calendar-month evaporation coefficient.
    pub coefficient_sign: EvaporationCoefficientSign,
}

// ── Evaporation model ─────────────────────────────────────────────────────────

/// Resolved evaporation model for a single hydro plant.
#[derive(Debug, Clone)]
pub enum EvaporationModel {
    /// No evaporation for this hydro plant.
    None,
    /// Linearized evaporation with per-stage coefficients.
    Linearized {
        /// Per-stage linearization coefficients; indexed by stage position.
        coefficients: Vec<LinearizedEvaporation>,
        /// Reference storage volumes (hm³) at which the linearization was computed,
        /// one entry per stage. When using the midpoint fallback all entries are
        /// identical; when using user-supplied seasonal volumes each entry reflects
        /// the reference volume for that stage's calendar month.
        reference_volumes_hm3: Vec<f64>,
    },
}

// ── Evaporation model set ─────────────────────────────────────────────────────

/// Evaporation models for all hydro plants, indexed by hydro position.
#[derive(Debug, Clone)]
pub struct EvaporationModelSet {
    /// `models[h]` is the evaporation model for hydro plant at position `h`.
    models: Vec<EvaporationModel>,
}

impl EvaporationModelSet {
    /// Construct an `EvaporationModelSet` from a vector of per-hydro models.
    #[must_use]
    pub fn new(models: Vec<EvaporationModel>) -> Self {
        Self { models }
    }

    /// Return the evaporation model for hydro plant at position `hydro`.
    ///
    /// # Panics
    ///
    /// In debug builds, panics if `hydro >= models.len()`.
    #[must_use]
    pub fn model(&self, hydro: usize) -> &EvaporationModel {
        debug_assert!(
            hydro < self.models.len(),
            "hydro index {hydro} out of bounds (n_hydros = {})",
            self.models.len()
        );
        &self.models[hydro]
    }

    /// `true` if any hydro plant has a [`Linearized`](EvaporationModel::Linearized) model.
    #[must_use]
    pub fn has_evaporation(&self) -> bool {
        self.models
            .iter()
            .any(|m| matches!(m, EvaporationModel::Linearized { .. }))
    }

    /// Number of hydro plants in the set.
    #[must_use]
    pub fn n_hydros(&self) -> usize {
        self.models.len()
    }

    fn fold_fingerprint(&self, hash: u64) -> u64 {
        self.models.iter().fold(
            fold_count(hash, self.models.len()),
            |hash, model| match model {
                EvaporationModel::None => fnv1a_fold(hash, &[0]),
                EvaporationModel::Linearized {
                    coefficients,
                    reference_volumes_hm3,
                } => {
                    let hash = coefficients.iter().fold(
                        fold_count(fnv1a_fold(hash, &[1]), coefficients.len()),
                        |hash, coefficient| {
                            let hash = fold_bits(
                                hash,
                                &[
                                    coefficient.intercept_m3s,
                                    coefficient.volume_slope_m3s_per_hm3,
                                ],
                            );
                            fnv1a_fold(hash, &[coefficient.coefficient_sign as u8])
                        },
                    );
                    fold_bits(
                        fold_count(hash, reference_volumes_hm3.len()),
                        reference_volumes_hm3,
                    )
                }
            },
        )
    }
}

// ── Provenance types ──────────────────────────────────────────────────────────

/// Source of the production model used for a given hydro plant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProductionModelSource {
    /// Constant productivity from the entity definition; no geometric data.
    DefaultConstant,
    /// FPHA hyperplanes loaded from a precomputed Parquet file.
    PrecomputedHyperplanes,
    /// FPHA hyperplanes computed from reservoir geometry during preprocessing.
    ComputedFromGeometry,
    /// FPHA was requested, computed or precomputed with no hyperplane rows, but
    /// the plant has no turbine capacity, so it resolves to zero productivity and
    /// a `tracing::warn!` names it.
    NoTurbineCapacity,
}

/// Source of the evaporation model used for a given hydro plant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaporationSource {
    /// Evaporation is not included for this hydro plant.
    NotModeled,
    /// Evaporation coefficients were linearized from reservoir geometry.
    LinearizedFromGeometry,
    /// Evaporation coefficients were supplied, but the reservoir has no usable
    /// surface-area data (no geometry rows, or every `area_km2` is zero), so
    /// evaporation is disabled for this hydro and a `tracing::warn!` is emitted
    /// at resolution. Zero surface area yields zero evaporation, so disabling is
    /// the physically-correct degradation rather than a hard error — a new or
    /// being-filled reservoir legitimately may not have an area-volume curve yet.
    DisabledNoArea,
}

/// Source of the reference volume used for evaporation linearization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaporationReferenceSource {
    /// User-supplied per-season reference volumes from the entity definition.
    UserSupplied,
    /// Default midpoint: `(min_storage + max_storage) / 2`.
    DefaultMidpoint,
}

/// Provenance record for all hydro plants' production and evaporation models.
///
/// One entry per hydro plant in canonical `(operational_start_date, id)` order.
#[derive(Debug, Clone)]
pub struct HydroModelProvenance {
    /// `(entity_id, source)` pairs for each hydro's production model.
    pub production_sources: Vec<(EntityId, ProductionModelSource)>,
    /// `(entity_id, source)` pairs for each hydro's evaporation model.
    pub evaporation_sources: Vec<(EntityId, EvaporationSource)>,
    /// `(entity_id, source)` pairs for each hydro's evaporation reference volume.
    ///
    /// For hydros with [`EvaporationSource::NotModeled`], this is set to
    /// [`EvaporationReferenceSource::DefaultMidpoint`] (irrelevant but consistent).
    pub evaporation_reference_sources: Vec<(EntityId, EvaporationReferenceSource)>,
}

// ── Summary types ─────────────────────────────────────────────────────────────

/// Per-hydro detail for FPHA production models, carried in [`HydroModelSummary`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FphaHydroDetail {
    /// Entity identifier of the hydro plant.
    pub hydro_id: EntityId,
    /// Human-readable name of the hydro plant.
    pub name: String,
    /// Source from which the FPHA hyperplanes were obtained.
    pub source: ProductionModelSource,
    /// Number of hyperplanes in the FPHA approximation for this hydro.
    pub n_planes: usize,
}

/// A hydro plant listed in [`HydroModelSummary::no_turbine_capacity`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NoTurbineCapacityHydro {
    /// Entity identifier of the hydro plant.
    pub hydro_id: EntityId,
    /// Human-readable name of the hydro plant.
    pub name: String,
}

/// A hydro plant with a study stage without turbine capacity, or with a
/// turbined or generation minimum the LP does not charge.
///
/// Both stage lists hold ascending study stage ids, are disjoint, and come from
/// the resolved bounds, independent of commissioning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrozenTurbiningHydro {
    /// Entity identifier of the hydro plant.
    pub hydro_id: EntityId,
    /// Human-readable name of the hydro plant.
    pub name: String,
    /// Stages where no (cell, block) of the plant has capacity.
    pub no_capacity_stage_ids: Vec<i32>,
    /// Stages where some but not all of the plant's (cell, block)s have capacity.
    pub partial_capacity_stage_ids: Vec<i32>,
    /// Minima the LP does not charge.
    pub dropped_floors: Vec<DroppedFloor>,
}

/// A turbined or generation minimum the LP does not charge at one stage
/// block, on the plant or on one of its unit groups.
///
/// `hydro_unit_group_id` and `bus_id` are both `None` (`null`) exactly when
/// `level` is [`DroppedFloorLevel::Plant`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedFloor {
    /// Study stage id.
    pub stage_id: i32,
    /// The stage block's `index`.
    pub block_id: usize,
    /// Which minimum is dropped.
    pub floor: DroppedFloorKind,
    /// Whether the minimum is the plant's or a unit group's.
    pub level: DroppedFloorLevel,
    /// The unit group's id.
    pub hydro_unit_group_id: Option<EntityId>,
    /// The unit group's bus.
    pub bus_id: Option<EntityId>,
    /// The resolved minimum the LP does not charge, in the floor's own unit;
    /// always > 0.
    pub value: f64,
    /// Why the LP does not charge it.
    pub reason: DroppedFloorReason,
}

/// The minimum a [`DroppedFloor`] drops, serialized as its
/// `constraints/hydro_bounds.parquet` column name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroppedFloorKind {
    /// Turbined-flow minimum (m³/s).
    MinTurbinedM3s,
    /// Generation minimum (MW).
    MinGenerationMw,
}

/// Whether a [`DroppedFloor`] is the plant's own minimum or a unit group's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroppedFloorLevel {
    /// The plant's own minimum.
    Plant,
    /// One unit group's minimum.
    UnitGroup,
}

/// Why the LP does not charge a [`DroppedFloor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DroppedFloorReason {
    /// The plant, or the unit group, has no turbine capacity at the block.
    NoCapacity,
    /// The plant is commissioning (`PreFilling` or `Filling`) at the stage.
    Commissioning,
}

/// Aggregated production- and evaporation-model counts for `novomodelo-cli` display.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HydroModelSummary {
    /// Number of hydro plants using [`ResolvedProductionModel::ConstantProductivity`].
    pub n_constant: usize,
    /// Number of hydro plants using [`ResolvedProductionModel::Fpha`].
    pub n_fpha: usize,
    /// Total number of hyperplanes across all FPHA hydro plants.
    pub total_planes: usize,
    /// Per-hydro detail for each FPHA hydro plant.
    pub fpha_details: Vec<FphaHydroDetail>,
    /// Hydro plants that requested FPHA but have no turbine capacity
    /// ([`ProductionModelSource::NoTurbineCapacity`]), sorted ascending by
    /// `hydro_id`. They are also counted in `n_constant`.
    pub no_turbine_capacity: Vec<NoTurbineCapacityHydro>,
    /// Hydro plants with a study stage without turbine capacity or a minimum the
    /// LP does not charge, as computed by `frozen_turbining_hydros`, sorted
    /// ascending by `hydro_id`.
    pub frozen_turbining: Vec<FrozenTurbiningHydro>,
    /// Number of hydro plants with linearized evaporation.
    pub n_evaporation: usize,
    /// Number of hydro plants with no evaporation model.
    pub n_no_evaporation: usize,
    /// Number of hydro plants with evaporation that used user-supplied reference volumes.
    pub n_user_supplied_ref: usize,
    /// Number of hydro plants with evaporation that used the default midpoint reference volume.
    pub n_default_midpoint_ref: usize,
}

// ── FPHA fit deviation ──────────────────────────────────────────────────────────

/// One computed-FPHA fit's deviation magnitudes, one entry per DISTINCT fit
/// (tagged with the first study stage it covers), in canonical `(hydro, stage)`
/// order.
///
/// The magnitudes are plain `f64`s rather than the `pub(crate)`
/// `crate::fpha_fitting::FphaFitDeviation`: that crate-internal type must not cross
/// into `novomodelo-io`'s generic metadata aggregate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FphaFitDeviationEntry {
    /// Entity id of the hydro plant this fit belongs to.
    pub hydro_id: EntityId,
    /// Domain-level stage id the fitted entry first covers.
    pub stage_id: i32,
    /// Mean of `|fitted − exact|` over the fit grid \[MW\].
    pub mean_abs_mw: f64,
    /// Maximum of `|fitted − exact|` over the fit grid \[MW\].
    pub max_abs_mw: f64,
    /// Mean of the signed residual `fitted − exact` over the fit grid \[MW\].
    pub mean_signed_mw: f64,
    /// `mean_abs_mw` relative to the grid's peak exact generation (dimensionless,
    /// `>= 0`).
    pub relative: f64,
}

// ── Pipeline result ───────────────────────────────────────────────────────────

/// Result of the hydro model preprocessing pipeline, consumed by `StudySetup`
/// construction and the summary builder.
///
/// Every computed-FPHA-only field below is non-empty only when some hydro uses
/// `source: "computed"`; the resolver builds each in canonical `(hydro, stage)`
/// order, so all are declaration-order invariant.
#[derive(Debug)]
pub struct PrepareHydroModelsResult {
    /// Resolved production models for all (hydro, stage) pairs. For non-FPHA
    /// hydros, `productivity` already reflects the
    /// `hydro_energy_productivity.parquet` override — the single source of truth
    /// for downstream consumers.
    pub production: ProductionModelSet,
    /// Per-`(hydro, stage)` override table from `hydro_energy_productivity.parquet`
    /// (empty when absent). Carried because the FPHA derivation in
    /// [`crate::energy_conversion::build_energy_conversion_set`] still needs the raw
    /// override entries to override its VHA + `ρ_esp` derivation; for non-FPHA
    /// hydros the override is already folded into `production`.
    pub productivity_override: HydroEnergyProductivityOverride,
    /// Resolved evaporation models for all hydro plants.
    pub evaporation: EvaporationModelSet,
    /// Provenance records for all hydro plants.
    pub provenance: HydroModelProvenance,
    /// Computed-FPHA hyperplane rows. The CLI/Python entry point writes these to
    /// `hydro_models/fpha_hyperplanes.parquet`; non-root MPI ranks reach no write
    /// site but hold an identical copy via the deterministic preprocessing path.
    pub fpha_export_rows: Vec<FphaHyperplaneRow>,
    /// Per-`(hydro, study-stage)` reference operating volume in absolute hm³
    /// (`(hydro_id, stage_pos, volume_hm3)`). The energy-conversion build and the
    /// FPHA backwater path read this one source.
    pub reference_volumes_hm3: Vec<(EntityId, StudyPos, f64)>,
    /// Per-hydro VHA geometry (volume → forebay height), sorted by ascending
    /// volume. The energy-conversion build derives `ρ_eq` from this + `ρ_esp` for an
    /// FPHA plant with no parquet `equivalent_productivity` override (the parquet
    /// value takes priority). Empty when the case ships no `hydro_geometry`, leaving
    /// the override required.
    pub vha_geometry_by_hydro: HashMap<EntityId, Vec<HydroGeometryRow>>,
    /// Computed-FPHA fit deviations, one entry per distinct fit. The CLI/Python
    /// write site rolls these into the [`novomodelo_io::DeviationSummary`] in
    /// `training/metadata.json`; an empty vector yields no metadata section.
    pub fpha_fit_deviations: Vec<FphaFitDeviationEntry>,
    /// Per-sampled-point computed-FPHA deviations, one row per `(hydro, stage, V, Q)`
    /// grid point at spillage = 0, already in canonical `(hydro_id, stage_id, grid)`
    /// order — consumers must not re-sort. Empty unless the run opts in via
    /// `config.exports.fpha_deviation_points`; the write site emits
    /// `hydro_models/fpha_deviation_points.parquet` only for a non-empty vector.
    pub fpha_deviation_point_rows: Vec<FphaDeviationPointRow>,
}

impl PrepareHydroModelsResult {
    /// 64-bit FNV-1a hash of the production models, evaporation models,
    /// productivity override, reference volumes and VHA geometry the study setup
    /// consumes, in that order; equal results give equal values.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let hash = self.production.fold_fingerprint(FNV1A_OFFSET);
        let hash = self.evaporation.fold_fingerprint(hash);
        let hash = self.productivity_override.fold_fingerprint(hash);
        let hash = self.reference_volumes_hm3.iter().fold(
            fold_count(hash, self.reference_volumes_hm3.len()),
            |hash, &(id, pos, volume)| {
                let hash = fold_count(fnv1a_fold(hash, &id.0.to_le_bytes()), pos.0);
                fold_bits(hash, &[volume])
            },
        );
        let mut hydros: Vec<_> = self.vha_geometry_by_hydro.iter().collect();
        hydros.sort_unstable_by_key(|&(id, _)| *id);
        let hash = fold_count(hash, hydros.len());
        hydros.into_iter().fold(hash, |hash, (id, rows)| {
            let hash = fold_count(fnv1a_fold(hash, &id.0.to_le_bytes()), rows.len());
            rows.iter().fold(hash, |hash, row| {
                fold_bits(hash, &[row.volume_hm3, row.height_m, row.area_km2])
            })
        })
    }

    /// Build a default result for a system with no FPHA and no evaporation data.
    ///
    /// Used in tests and where the full `prepare_hydro_models` pipeline is not
    /// available (e.g. non-root MPI ranks reconstructing the result independently).
    #[must_use]
    pub fn default_from_system(system: &System) -> Self {
        let n_stages = system.stages().iter().filter(|s| s.id >= 0).count();

        let production_models: Vec<Vec<ResolvedProductionModel>> = system
            .hydros()
            .iter()
            .map(|_hydro| {
                // 0.0 placeholder: the real coefficient lives in
                // hydro_production_models.json, which this factory does not read.
                vec![ResolvedProductionModel::ConstantProductivity { productivity: 0.0 }; n_stages]
            })
            .collect();

        let production = ProductionModelSet::new(production_models, system.hydros(), n_stages);

        let evaporation_models: Vec<EvaporationModel> = system
            .hydros()
            .iter()
            .map(|_| EvaporationModel::None)
            .collect();
        let evaporation = EvaporationModelSet::new(evaporation_models);

        let production_sources: Vec<(EntityId, ProductionModelSource)> = system
            .hydros()
            .iter()
            .map(|h| (h.id, ProductionModelSource::DefaultConstant))
            .collect();
        let evaporation_sources: Vec<(EntityId, EvaporationSource)> = system
            .hydros()
            .iter()
            .map(|h| (h.id, EvaporationSource::NotModeled))
            .collect();

        let evaporation_reference_sources: Vec<(EntityId, EvaporationReferenceSource)> = system
            .hydros()
            .iter()
            .map(|h| (h.id, EvaporationReferenceSource::DefaultMidpoint))
            .collect();

        // Resolve through `resolve_reference_volume_hm3(None, ..)` — the single
        // owner of the default fraction — not an inline formula, so the undeclared
        // value stays bit-identical to the JSON-fed path.
        let reference_volumes_hm3: Vec<(EntityId, StudyPos, f64)> = system
            .hydros()
            .iter()
            .flat_map(|hydro| {
                let resolved = super::production::resolve_reference_volume_hm3(
                    None,
                    hydro.min_storage_hm3,
                    hydro.max_storage_hm3,
                );
                (0..n_stages).map(move |stage_index| (hydro.id, StudyPos(stage_index), resolved))
            })
            .collect();

        Self {
            production,
            productivity_override: HydroEnergyProductivityOverride::default(),
            evaporation,
            provenance: HydroModelProvenance {
                production_sources,
                evaporation_sources,
                evaporation_reference_sources,
            },
            fpha_export_rows: Vec::new(),
            reference_volumes_hm3,
            vha_geometry_by_hydro: HashMap::new(),
            fpha_fit_deviations: Vec::new(),
            fpha_deviation_point_rows: Vec::new(),
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(
    clippy::doc_markdown,
    clippy::match_wildcard_for_single_variants,
    clippy::cast_precision_loss,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic
)]
mod tests {
    use novomodelo_core::EntityId;

    use super::*;
    use crate::HydroEnergyProductivityOverride;
    use crate::test_support::minimal_hydros;

    fn sample_frozen_turbining_row() -> FrozenTurbiningHydro {
        FrozenTurbiningHydro {
            hydro_id: EntityId(7),
            name: "P".to_owned(),
            no_capacity_stage_ids: vec![0],
            partial_capacity_stage_ids: vec![1],
            dropped_floors: vec![
                DroppedFloor {
                    stage_id: 2,
                    block_id: 1,
                    floor: DroppedFloorKind::MinGenerationMw,
                    level: DroppedFloorLevel::Plant,
                    hydro_unit_group_id: None,
                    bus_id: None,
                    value: 6.0,
                    reason: DroppedFloorReason::Commissioning,
                },
                DroppedFloor {
                    stage_id: 2,
                    block_id: 1,
                    floor: DroppedFloorKind::MinTurbinedM3s,
                    level: DroppedFloorLevel::UnitGroup,
                    hydro_unit_group_id: Some(EntityId(4)),
                    bus_id: Some(EntityId(10)),
                    value: 2.5,
                    reason: DroppedFloorReason::NoCapacity,
                },
            ],
        }
    }

    /// derived: the wire names of the `frozen_turbining` rows of
    /// `training/hydro_models.json`.
    #[test]
    fn frozen_turbining_row_serializes_with_the_wire_names() {
        assert_eq!(
            serde_json::to_value(sample_frozen_turbining_row()).expect("row serializes"),
            serde_json::json!({
                "hydro_id": 7,
                "name": "P",
                "no_capacity_stage_ids": [0],
                "partial_capacity_stage_ids": [1],
                "dropped_floors": [
                    {
                        "stage_id": 2,
                        "block_id": 1,
                        "floor": "min_generation_mw",
                        "level": "plant",
                        "hydro_unit_group_id": null,
                        "bus_id": null,
                        "value": 6.0,
                        "reason": "commissioning",
                    },
                    {
                        "stage_id": 2,
                        "block_id": 1,
                        "floor": "min_turbined_m3s",
                        "level": "unit_group",
                        "hydro_unit_group_id": 4,
                        "bus_id": 10,
                        "value": 2.5,
                        "reason": "no_capacity",
                    },
                ],
            })
        );
    }

    #[test]
    fn frozen_turbining_row_round_trips_and_refuses_an_unknown_reason() {
        let row = sample_frozen_turbining_row();
        let mut value = serde_json::to_value(&row).expect("row serializes");
        assert_eq!(
            serde_json::from_value::<FrozenTurbiningHydro>(value.clone())
                .expect("row deserializes"),
            row
        );

        value["dropped_floors"][0]["reason"] = serde_json::json!("dormant");
        assert!(serde_json::from_value::<FrozenTurbiningHydro>(value).is_err());
    }

    /// 4-hydro 12-stage system with 2 FPHA and 2 constant hydros: model(h, s) returns correct variant.
    #[test]
    fn mixed_system_model_returns_correct_variant_for_all_pairs() {
        let n_stages = 12;
        let n_hydros = 4;

        // Hydros 0 and 1 are constant; hydros 2 and 3 are FPHA.
        let mut all_models: Vec<Vec<ResolvedProductionModel>> = Vec::with_capacity(n_hydros);

        for productivity in [0.90f64, 0.91f64] {
            let row: Vec<_> = (0..n_stages)
                .map(|_| ResolvedProductionModel::ConstantProductivity { productivity })
                .collect();
            all_models.push(row);
        }
        for _h in 2..4usize {
            let row: Vec<_> = (0..n_stages)
                .map(|_| ResolvedProductionModel::Fpha {
                    planes: vec![FphaPlane {
                        intercept: 800.0,
                        gamma_v: 0.002,
                        gamma_q: 0.85,
                        gamma_s: -0.01,
                    }],
                })
                .collect();
            all_models.push(row);
        }

        let set = ProductionModelSet::new(all_models, &minimal_hydros(n_hydros), n_stages);

        // Constant hydros (0, 1) at all stages.
        for s in 0..n_stages {
            assert!(
                matches!(
                    set.model(0, s),
                    ResolvedProductionModel::ConstantProductivity { .. }
                ),
                "hydro 0 stage {s} must be ConstantProductivity"
            );
            assert!(
                matches!(
                    set.model(1, s),
                    ResolvedProductionModel::ConstantProductivity { .. }
                ),
                "hydro 1 stage {s} must be ConstantProductivity"
            );
        }
        // FPHA hydros (2, 3) at all stages.
        for s in 0..n_stages {
            assert!(
                matches!(set.model(2, s), ResolvedProductionModel::Fpha { .. }),
                "hydro 2 stage {s} must be Fpha"
            );
            assert!(
                matches!(set.model(3, s), ResolvedProductionModel::Fpha { .. }),
                "hydro 3 stage {s} must be Fpha"
            );
        }
    }

    // ── Compile-time trait assertions ─────────────────────────────────────────

    #[test]
    fn fpha_plane_is_copy() {
        let plane = FphaPlane {
            intercept: 1.0,
            gamma_v: 0.1,
            gamma_q: 0.2,
            gamma_s: 0.3,
        };
        // Copy: assign to a new binding, then use the original — both must be accessible.
        let plane2 = plane;
        assert_eq!(plane.intercept, plane2.intercept);
    }

    #[test]
    fn linearized_evaporation_is_copy() {
        let coeff = LinearizedEvaporation {
            intercept_m3s: 0.5,
            volume_slope_m3s_per_hm3: 0.01,
            coefficient_sign: EvaporationCoefficientSign::Positive,
        };
        let coeff2 = coeff;
        assert_eq!(coeff.intercept_m3s, coeff2.intercept_m3s);
    }

    #[test]
    fn all_types_implement_debug() {
        let plane = FphaPlane {
            intercept: 1.0,
            gamma_v: 0.1,
            gamma_q: 0.2,
            gamma_s: 0.3,
        };
        let _ = format!("{plane:?}");

        let model_const = ResolvedProductionModel::ConstantProductivity { productivity: 0.95 };
        let _ = format!("{model_const:?}");

        let model_fpha = ResolvedProductionModel::Fpha {
            planes: vec![plane],
        };
        let _ = format!("{model_fpha:?}");

        let coeff = LinearizedEvaporation {
            intercept_m3s: 0.5,
            volume_slope_m3s_per_hm3: 0.01,
            coefficient_sign: EvaporationCoefficientSign::Positive,
        };
        let _ = format!("{coeff:?}");

        let evap_none = EvaporationModel::None;
        let _ = format!("{evap_none:?}");

        let evap_lin = EvaporationModel::Linearized {
            coefficients: vec![coeff],
            reference_volumes_hm3: vec![100.0],
        };
        let _ = format!("{evap_lin:?}");

        let detail = FphaHydroDetail {
            hydro_id: EntityId(1),
            name: "H1".to_string(),
            source: ProductionModelSource::PrecomputedHyperplanes,
            n_planes: 5,
        };
        let _ = format!("{detail:?}");

        let summary = HydroModelSummary {
            n_constant: 3,
            n_fpha: 1,
            total_planes: 5,
            fpha_details: vec![detail],
            no_turbine_capacity: Vec::new(),
            frozen_turbining: Vec::new(),
            n_evaporation: 2,
            n_no_evaporation: 2,
            n_user_supplied_ref: 1,
            n_default_midpoint_ref: 1,
        };
        let _ = format!("{summary:?}");

        let prov = HydroModelProvenance {
            production_sources: vec![(EntityId(1), ProductionModelSource::DefaultConstant)],
            evaporation_sources: vec![(EntityId(1), EvaporationSource::NotModeled)],
            evaporation_reference_sources: vec![(
                EntityId(1),
                EvaporationReferenceSource::DefaultMidpoint,
            )],
        };
        let _ = format!("{prov:?}");

        let prod_set = ProductionModelSet::new(
            vec![vec![ResolvedProductionModel::ConstantProductivity {
                productivity: 0.95,
            }]],
            &minimal_hydros(1),
            1,
        );
        let evap_set = EvaporationModelSet::new(vec![EvaporationModel::None]);
        let result = PrepareHydroModelsResult {
            production: prod_set,
            productivity_override: HydroEnergyProductivityOverride::default(),
            evaporation: evap_set,
            provenance: prov,
            fpha_export_rows: Vec::new(),
            reference_volumes_hm3: Vec::new(),
            vha_geometry_by_hydro: std::collections::HashMap::new(),
            fpha_fit_deviations: Vec::new(),
            fpha_deviation_point_rows: Vec::new(),
        };
        let _ = format!("{result:?}");
    }

    // ── ProductionModelSet tests ──────────────────────────────────────────────

    #[test]
    fn production_model_set_model_returns_correct_variant() {
        // 2 hydros × 3 stages
        let models = vec![
            vec![
                ResolvedProductionModel::ConstantProductivity { productivity: 0.90 },
                ResolvedProductionModel::ConstantProductivity { productivity: 0.91 },
                ResolvedProductionModel::Fpha {
                    planes: vec![FphaPlane {
                        intercept: 10.0,
                        gamma_v: 0.1,
                        gamma_q: -0.5,
                        gamma_s: -0.2,
                    }],
                },
            ],
            vec![
                ResolvedProductionModel::Fpha {
                    planes: vec![
                        FphaPlane {
                            intercept: 5.0,
                            gamma_v: 0.05,
                            gamma_q: -0.3,
                            gamma_s: -0.1,
                        },
                        FphaPlane {
                            intercept: 8.0,
                            gamma_v: 0.08,
                            gamma_q: -0.4,
                            gamma_s: -0.15,
                        },
                    ],
                },
                ResolvedProductionModel::ConstantProductivity { productivity: 0.80 },
                ResolvedProductionModel::ConstantProductivity { productivity: 0.85 },
            ],
        ];

        let set = ProductionModelSet::new(models, &minimal_hydros(2), 3);

        // hydro 0, stage 0 → ConstantProductivity 0.90
        assert!(
            matches!(
                set.model(0, 0),
                ResolvedProductionModel::ConstantProductivity { productivity }
                    if (*productivity - 0.90).abs() < f64::EPSILON
            ),
            "model(0, 0) must be ConstantProductivity with productivity 0.90"
        );

        // hydro 0, stage 2 → Fpha with 1 plane
        assert!(
            matches!(set.model(0, 2), ResolvedProductionModel::Fpha { planes, .. } if planes.len() == 1),
            "model(0, 2) must be Fpha with 1 plane"
        );

        // hydro 1, stage 0 → Fpha with 2 planes
        assert!(
            matches!(set.model(1, 0), ResolvedProductionModel::Fpha { planes, .. } if planes.len() == 2),
            "model(1, 0) must be Fpha with 2 planes"
        );

        // hydro 1, stage 2 → ConstantProductivity 0.85
        assert!(
            matches!(
                set.model(1, 2),
                ResolvedProductionModel::ConstantProductivity { productivity }
                    if (*productivity - 0.85).abs() < f64::EPSILON
            ),
            "model(1, 2) must be ConstantProductivity with productivity 0.85"
        );
    }

    #[test]
    fn plane_id_is_the_declared_id_or_the_position() {
        let fpha = || ResolvedProductionModel::Fpha {
            planes: vec![
                FphaPlane {
                    intercept: 1.0,
                    gamma_v: 0.0,
                    gamma_q: 1.0,
                    gamma_s: 0.0,
                };
                3
            ],
        };
        let set = ProductionModelSet::new(vec![vec![fpha(), fpha()]], &minimal_hydros(1), 2)
            .with_declared_plane_ids(vec![vec![vec![10, 20, 40], Vec::new()]])
            .expect("three ids for three planes");

        let declared: Vec<i32> = (0..3)
            .map(|position| set.plane_id(0, 0, position))
            .collect();
        let computed: Vec<i32> = (0..3)
            .map(|position| set.plane_id(0, 1, position))
            .collect();
        assert_eq!(declared, [10, 20, 40]);
        assert_eq!(computed, [0, 1, 2]);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "hydro index 2 out of bounds")]
    fn production_model_set_out_of_bounds_hydro_panics_in_debug() {
        let set = ProductionModelSet::new(
            vec![
                vec![
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.90 },
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.91 },
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.92 },
                ],
                vec![
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.80 },
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.81 },
                    ResolvedProductionModel::ConstantProductivity { productivity: 0.82 },
                ],
            ],
            &minimal_hydros(2),
            3,
        );
        // hydro index 2 is out of bounds for n_hydros = 2 → debug_assert! fires
        let _ = set.model(2, 0);
    }

    #[test]
    #[should_panic(expected = "outer dimension must equal hydros.len()")]
    fn production_model_set_new_panics_on_hydro_count_mismatch() {
        let _ = ProductionModelSet::new(
            vec![vec![ResolvedProductionModel::ConstantProductivity {
                productivity: 0.9,
            }]],
            &minimal_hydros(2),
            1,
        );
    }

    // ── EvaporationModelSet tests ─────────────────────────────────────────────

    #[test]
    fn evaporation_model_set_has_evaporation_true_when_any_linearized() {
        let set = EvaporationModelSet::new(vec![
            EvaporationModel::None,
            EvaporationModel::Linearized {
                coefficients: vec![
                    LinearizedEvaporation {
                        intercept_m3s: 0.5,
                        volume_slope_m3s_per_hm3: 0.01,
                        coefficient_sign: EvaporationCoefficientSign::Positive,
                    },
                    LinearizedEvaporation {
                        intercept_m3s: 0.6,
                        volume_slope_m3s_per_hm3: 0.02,
                        coefficient_sign: EvaporationCoefficientSign::Positive,
                    },
                ],
                reference_volumes_hm3: vec![200.0, 200.0],
            },
            EvaporationModel::None,
            EvaporationModel::Linearized {
                coefficients: vec![LinearizedEvaporation {
                    intercept_m3s: 0.3,
                    volume_slope_m3s_per_hm3: 0.005,
                    coefficient_sign: EvaporationCoefficientSign::Positive,
                }],
                reference_volumes_hm3: vec![50.0],
            },
        ]);

        assert!(
            set.has_evaporation(),
            "has_evaporation() must return true when at least one hydro is Linearized"
        );
    }

    #[test]
    fn evaporation_model_set_has_evaporation_false_when_all_none() {
        let set = EvaporationModelSet::new(vec![
            EvaporationModel::None,
            EvaporationModel::None,
            EvaporationModel::None,
        ]);

        assert!(
            !set.has_evaporation(),
            "has_evaporation() must return false when all hydros have None"
        );
    }

    #[test]
    fn evaporation_model_set_model_returns_correct_variant() {
        let coeff0 = LinearizedEvaporation {
            intercept_m3s: 1.0,
            volume_slope_m3s_per_hm3: 0.1,
            coefficient_sign: EvaporationCoefficientSign::Positive,
        };
        let coeff1 = LinearizedEvaporation {
            intercept_m3s: 2.0,
            volume_slope_m3s_per_hm3: 0.2,
            coefficient_sign: EvaporationCoefficientSign::Positive,
        };

        let set = EvaporationModelSet::new(vec![
            EvaporationModel::None,
            EvaporationModel::Linearized {
                coefficients: vec![coeff0, coeff1],
                reference_volumes_hm3: vec![100.0, 100.0],
            },
            EvaporationModel::None,
        ]);

        assert!(
            matches!(set.model(0), EvaporationModel::None),
            "model(0) must be None"
        );
        assert!(
            matches!(
                set.model(1),
                EvaporationModel::Linearized { coefficients, .. } if coefficients.len() == 2
            ),
            "model(1) must be Linearized with 2 coefficients"
        );
        assert!(
            matches!(set.model(2), EvaporationModel::None),
            "model(2) must be None"
        );
    }

    #[test]
    fn evaporation_model_set_empty_has_no_evaporation() {
        let set = EvaporationModelSet::new(vec![]);
        assert!(
            !set.has_evaporation(),
            "has_evaporation() must return false for an empty set"
        );
    }

    // ── Fingerprint tests ─────────────────────────────────────────────────────

    fn fingerprint_fixture() -> PrepareHydroModelsResult {
        let plane = |scale: f64| FphaPlane {
            intercept: 10.0 * scale,
            gamma_v: 0.1 * scale,
            gamma_q: -0.5 * scale,
            gamma_s: -0.2 * scale,
        };
        let production = ProductionModelSet::new(
            vec![
                vec![ResolvedProductionModel::Fpha {
                    planes: vec![plane(1.0), plane(2.0)],
                }],
                vec![ResolvedProductionModel::ConstantProductivity { productivity: 0.9 }],
            ],
            &minimal_hydros(2),
            1,
        );
        let evaporation = EvaporationModelSet::new(vec![
            EvaporationModel::None,
            EvaporationModel::Linearized {
                coefficients: vec![LinearizedEvaporation {
                    intercept_m3s: 0.5,
                    volume_slope_m3s_per_hm3: 0.01,
                    coefficient_sign: EvaporationCoefficientSign::Positive,
                }],
                reference_volumes_hm3: vec![200.0],
            },
        ]);
        PrepareHydroModelsResult {
            production,
            productivity_override: HydroEnergyProductivityOverride::default(),
            evaporation,
            provenance: HydroModelProvenance {
                production_sources: Vec::new(),
                evaporation_sources: Vec::new(),
                evaporation_reference_sources: Vec::new(),
            },
            fpha_export_rows: Vec::new(),
            reference_volumes_hm3: vec![
                (EntityId(0), StudyPos(0), 150.0),
                (EntityId(1), StudyPos(0), 75.0),
            ],
            vha_geometry_by_hydro: HashMap::from([(
                EntityId(0),
                vec![HydroGeometryRow {
                    hydro_id: EntityId(0),
                    volume_hm3: 10.0,
                    height_m: 300.0,
                    area_km2: 4.2,
                }],
            )]),
            fpha_fit_deviations: Vec::new(),
            fpha_deviation_point_rows: Vec::new(),
        }
    }

    type FieldEdit = fn(&mut PrepareHydroModelsResult);

    fn bump_ulp(value: &mut f64) {
        *value = f64::from_bits(value.to_bits() + 1);
    }

    fn fpha_plane_mut(result: &mut PrepareHydroModelsResult) -> &mut FphaPlane {
        let ResolvedProductionModel::Fpha { planes } = &mut result.production.stage_models[0][0]
        else {
            panic!("hydro 0 is Fpha");
        };
        &mut planes[1]
    }

    fn linearized_mut(result: &mut PrepareHydroModelsResult) -> &mut LinearizedEvaporation {
        let EvaporationModel::Linearized { coefficients, .. } = &mut result.evaporation.models[1]
        else {
            panic!("hydro 1 is Linearized");
        };
        &mut coefficients[0]
    }

    #[test]
    fn fingerprint_changes_with_one_ulp_in_each_lp_input() {
        let base = fingerprint_fixture().fingerprint();
        assert_eq!(base, fingerprint_fixture().fingerprint());

        let edits: [(&str, FieldEdit); 9] = [
            ("productivity", |r| {
                let ResolvedProductionModel::ConstantProductivity { productivity } =
                    &mut r.production.stage_models[1][0]
                else {
                    panic!("hydro 1 is ConstantProductivity");
                };
                bump_ulp(productivity);
            }),
            ("plane intercept", |r| {
                bump_ulp(&mut fpha_plane_mut(r).intercept);
            }),
            ("plane gamma_v", |r| {
                bump_ulp(&mut fpha_plane_mut(r).gamma_v);
            }),
            ("plane gamma_q", |r| {
                bump_ulp(&mut fpha_plane_mut(r).gamma_q);
            }),
            ("plane gamma_s", |r| {
                bump_ulp(&mut fpha_plane_mut(r).gamma_s);
            }),
            ("intercept_m3s", |r| {
                bump_ulp(&mut linearized_mut(r).intercept_m3s);
            }),
            ("volume_slope_m3s_per_hm3", |r| {
                bump_ulp(&mut linearized_mut(r).volume_slope_m3s_per_hm3);
            }),
            ("reference volume", |r| {
                bump_ulp(&mut r.reference_volumes_hm3[0].2);
            }),
            ("height_m", |r| {
                let rows = r.vha_geometry_by_hydro.get_mut(&EntityId(0)).unwrap();
                bump_ulp(&mut rows[0].height_m);
            }),
        ];
        for (input, edit) in edits {
            let mut changed = fingerprint_fixture();
            edit(&mut changed);
            assert_ne!(base, changed.fingerprint(), "{input} is not covered");
        }
    }

    // ── Serde round-trip tests ─────────────────────────────────────────────────

    fn sample_hydro_model_summary() -> HydroModelSummary {
        HydroModelSummary {
            n_constant: 3,
            n_fpha: 2,
            total_planes: 7,
            fpha_details: vec![
                FphaHydroDetail {
                    hydro_id: EntityId(11),
                    name: "Reservoir A".to_string(),
                    source: ProductionModelSource::PrecomputedHyperplanes,
                    n_planes: 4,
                },
                FphaHydroDetail {
                    hydro_id: EntityId(12),
                    name: "Reservoir B".to_string(),
                    source: ProductionModelSource::ComputedFromGeometry,
                    n_planes: 3,
                },
            ],
            no_turbine_capacity: vec![NoTurbineCapacityHydro {
                hydro_id: EntityId(13),
                name: "Reservoir C".to_string(),
            }],
            frozen_turbining: Vec::new(),
            n_evaporation: 1,
            n_no_evaporation: 4,
            n_user_supplied_ref: 1,
            n_default_midpoint_ref: 0,
        }
    }

    #[test]
    fn production_model_source_serializes_snake_case() {
        assert_eq!(
            serde_json::to_string(&ProductionModelSource::DefaultConstant).unwrap(),
            "\"default_constant\""
        );
        assert_eq!(
            serde_json::to_string(&ProductionModelSource::PrecomputedHyperplanes).unwrap(),
            "\"precomputed_hyperplanes\""
        );
        assert_eq!(
            serde_json::to_string(&ProductionModelSource::ComputedFromGeometry).unwrap(),
            "\"computed_from_geometry\""
        );
        assert_eq!(
            serde_json::to_string(&ProductionModelSource::NoTurbineCapacity).unwrap(),
            "\"no_turbine_capacity\""
        );

        for source in [
            ProductionModelSource::DefaultConstant,
            ProductionModelSource::PrecomputedHyperplanes,
            ProductionModelSource::ComputedFromGeometry,
            ProductionModelSource::NoTurbineCapacity,
        ] {
            let json = serde_json::to_string(&source).unwrap();
            let back: ProductionModelSource = serde_json::from_str(&json).unwrap();
            assert_eq!(source, back);
        }
    }

    #[test]
    fn entity_id_serializes_as_bare_integer() {
        // EntityId is a transparent newtype: its wire form is a bare integer,
        // exercised here via the FphaHydroDetail field that embeds it.
        let detail = FphaHydroDetail {
            hydro_id: EntityId(42),
            name: "Plant".to_string(),
            source: ProductionModelSource::DefaultConstant,
            n_planes: 1,
        };
        let value: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&detail).unwrap()).unwrap();
        assert_eq!(value["hydro_id"], serde_json::json!(42));
    }

    #[test]
    fn hydro_model_summary_round_trips_through_json() {
        let summary = sample_hydro_model_summary();

        let json = serde_json::to_string(&summary).unwrap();

        // Structural counts and the relocated source qualifier are present.
        assert!(json.contains("\"n_fpha\":2"));
        assert!(json.contains("\"source\":\"precomputed_hyperplanes\""));

        let back: HydroModelSummary = serde_json::from_str(&json).unwrap();

        assert_eq!(back.n_constant, summary.n_constant);
        assert_eq!(back.n_fpha, summary.n_fpha);
        assert_eq!(back.total_planes, summary.total_planes);
        assert_eq!(back.n_evaporation, summary.n_evaporation);
        assert_eq!(back.n_no_evaporation, summary.n_no_evaporation);
        assert_eq!(back.n_user_supplied_ref, summary.n_user_supplied_ref);
        assert_eq!(back.n_default_midpoint_ref, summary.n_default_midpoint_ref);
        assert_eq!(back.fpha_details.len(), summary.fpha_details.len());
        for (got, want) in back.fpha_details.iter().zip(&summary.fpha_details) {
            assert_eq!(got.hydro_id, want.hydro_id);
            assert_eq!(got.name, want.name);
            assert_eq!(got.source, want.source);
            assert_eq!(got.n_planes, want.n_planes);
        }
        assert_eq!(
            back.fpha_details[0].source,
            ProductionModelSource::PrecomputedHyperplanes
        );
        assert_eq!(back.no_turbine_capacity, summary.no_turbine_capacity);
    }

    #[test]
    fn hydro_model_summary_serialization_is_deterministic() {
        let summary = sample_hydro_model_summary();
        let first = serde_json::to_string(&summary).unwrap();
        let second = serde_json::to_string(&summary).unwrap();
        assert_eq!(first, second);
    }
}
