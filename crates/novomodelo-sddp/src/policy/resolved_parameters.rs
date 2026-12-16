//! Pre-materialised lookup table: `(parameter_id, stage_idx, block_idx)` → `f64`.
//!
//! ## Basis-cache invariance
//!
//! Resolved values freeze into [`StageTemplate`](novomodelo_solver::StageTemplate)
//! entries at construction and are never rebuilt; the hot-path solver patches
//! only row bounds, so LP matrix coefficients stay identical across iterations
//! and the warm-start basis cache needs no invalidation. A future change that
//! mutates parameter values across iterations (adaptive updates) breaks this and
//! must rebuild or invalidate the affected `StageTemplate` entries.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use novomodelo_core::{
    Bus, ComputedParameter, EntityId, Hydro, Load, ParameterKind, ScalarExpr, ScalarParameter,
    StageId,
};
use novomodelo_stochastic::EffectiveLoadMoments;
use thiserror::Error;

use crate::energy_conversion::{
    ENERGY_FACTOR_MWH_PER_HM3_PER_MW_PER_M3S, EnergyConversionSet, HydroEnergyProductivityOverride,
};

// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

/// Errors returned by [`build_resolved_parameters`].
#[derive(Debug, Error, PartialEq)]
pub enum ResolvedParametersError {
    /// A `PerStage` parameter vector has the wrong length.
    #[error("parameter '{name}': PerStage vector has {got} values but n_stages = {expected}")]
    PerStageLengthMismatch {
        /// Parameter name from the source record.
        name: String,
        /// Required length (`n_stages`).
        expected: usize,
        /// Actual vector length.
        got: usize,
    },

    /// A `Seasonal` parameter has no entry for the season required by a stage.
    #[error(
        "parameter '{name}': no seasonal value for season_id={season_id} (needed by stage {stage_idx})"
    )]
    MissingSeason {
        /// Parameter name from the source record.
        name: String,
        /// The season ID that had no matching entry.
        season_id: i32,
        /// The stage index that needed the season.
        stage_idx: usize,
    },

    /// A `Computed` parameter references a hydro plant that is not in [`ComputedSources::hydros`].
    #[error("parameter '{name}': computed variant references unknown hydro_id={hydro_id:?}")]
    UnknownHydro {
        /// Parameter name from the source record.
        name: String,
        /// The hydro entity ID that was not found.
        hydro_id: EntityId,
    },

    /// A `Computed` parameter references a load that is not in [`ComputedSources::loads`].
    #[error("parameter '{name}': computed variant references unknown load_id={load_id:?}")]
    UnknownLoad {
        /// Parameter name from the source record.
        name: String,
        /// The load entity ID that was not found.
        load_id: EntityId,
    },

    /// A `Computed` parameter references a bus that is not in [`ComputedSources::buses`].
    #[error("parameter '{name}': computed variant references unknown bus_id={bus_id:?}")]
    UnknownBus {
        /// Parameter name from the source record.
        name: String,
        /// The bus entity ID that was not found.
        bus_id: EntityId,
    },

    /// A `SpecificProductivity` variant could not be resolved because neither
    /// the override table nor the hydro entity record has a value.
    #[error(
        "parameter '{name}': no specific productivity (`ρ_esp`) available for hydro_id={hydro_id:?}"
    )]
    MissingSpecificProductivity {
        /// Parameter name from the source record.
        name: String,
        /// The hydro entity ID whose `ρ_esp` could not be found.
        hydro_id: EntityId,
    },

    /// A `PerStageBlock` parameter's triples do not tile every `(stage, block)`
    /// cell of the study grid exactly once.
    #[error("parameter '{name}': PerStageBlock cell (stage={stage}, block={block}) {issue}")]
    PerStageBlockCoverage {
        /// Parameter name from the source record.
        name: String,
        /// The offending stage index (raw triple value).
        stage: i32,
        /// The offending block index (raw triple value).
        block: i32,
        /// Why the cell failed coverage.
        issue: PerStageBlockCoverageIssue,
    },

    /// An `Expression` parameter reads an id that no parameter declares.
    #[error("parameter '{name}': expression reads undeclared parameter id={id:?}")]
    UnknownExpressionLeaf {
        /// Parameter name from the source record.
        name: String,
        /// The undeclared parameter id the expression reads.
        id: EntityId,
    },

    /// An `Expression` parameter evaluates to NaN or an infinity at some cell.
    #[error(
        "parameter '{name}': expression resolves to the non-finite value {value} at stage {stage}, block {block}"
    )]
    NonFiniteExpression {
        /// Parameter name from the source record.
        name: String,
        /// Domain stage id of the offending cell.
        stage: i32,
        /// Block index of the offending cell.
        block: usize,
        /// The non-finite value.
        value: f64,
    },

    /// `Expression` parameters read each other in a cycle.
    #[error(
        "expression parameters form or depend on a reference cycle: {}",
        .names.iter().map(|name| format!("'{name}'")).collect::<Vec<_>>().join(", ")
    )]
    ExpressionCycle {
        /// Every unresolved expression parameter in ascending id: the cycle
        /// members and everything that depends on them.
        names: Vec<String>,
    },
}

/// Why a [`ParameterKind::PerStageBlock`] cell failed the exact-coverage check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerStageBlockCoverageIssue {
    /// No triple supplied a value for this cell.
    Missing,
    /// More than one triple targeted this in-range cell.
    Duplicated,
    /// The triple lies outside `0..n_stages × 0..blocks(stage)`.
    OutOfRange,
}

impl fmt::Display for PerStageBlockCoverageIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Missing => "is not covered by any triple",
            Self::Duplicated => "is covered by more than one triple",
            Self::OutOfRange => "lies outside the study's (stage, block) grid",
        })
    }
}

// ---------------------------------------------------------------------------
// ResolvedParameters
// ---------------------------------------------------------------------------

/// Dense lookup table mapping `(parameter_id, stage_idx, block_idx)` → `f64`.
///
/// `id_to_slot` is sorted ascending by key — for declaration-order invariance
/// (a `HashMap` would not be deterministic) and `O(log n)` binary-search lookup.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ResolvedParameters {
    /// Jagged storage indexed slot → `stage_idx` → block. A stage-/block-invariant
    /// parameter stores a length-1 inner vector per stage that broadcasts to every
    /// block; a `PerStageBlock` parameter stores one entry per block of that stage.
    pub per_param: Vec<Vec<Vec<f64>>>,
    /// Maps `EntityId.0` of the parameter to its slot in `per_param`.
    pub id_to_slot: Vec<(i32, usize)>,
    /// Resolved `modeling.cost_scale_factor` (default `1_000_000.0`): the
    /// divisor applied to every non-theta objective coefficient at template
    /// build time, multiplied back at every cost-domain reporting boundary.
    pub cost_scale_factor: f64,
}

impl Default for ResolvedParameters {
    /// `cost_scale_factor` defaults to [`crate::DEFAULT_COST_SCALE_FACTOR`],
    /// never `#[derive(Default)]`'s `0.0` — a template built against a
    /// zero factor divides every non-theta objective coefficient by zero.
    fn default() -> Self {
        Self {
            per_param: Vec::new(),
            id_to_slot: Vec::new(),
            cost_scale_factor: crate::DEFAULT_COST_SCALE_FACTOR,
        }
    }
}

impl ResolvedParameters {
    /// Whether the table holds parameter `id`; [`get`](Self::get) asserts on an
    /// id it does not.
    #[must_use]
    pub fn contains(&self, id: EntityId) -> bool {
        self.id_to_slot
            .binary_search_by_key(&id.0, |(k, _)| *k)
            .is_ok()
    }

    /// Return the resolved `f64` value for `(id, stage_idx, block_idx)`.
    ///
    /// A length-1 inner block vector broadcasts to every `block_idx`; otherwise
    /// `block_idx` indexes it. On a miss returns `0.0` — mirroring the LP-build
    /// site sentinel — and `debug_assert`s in debug builds, with a distinct
    /// message per miss class (unknown id, out-of-range stage, out-of-range block).
    #[must_use]
    pub fn get(&self, id: EntityId, stage_idx: usize, block_idx: usize) -> f64 {
        let Ok(pos) = self.id_to_slot.binary_search_by_key(&id.0, |(k, _)| *k) else {
            debug_assert!(
                false,
                "ResolvedParameters miss: unknown id={id:?} (stage={stage_idx}, block={block_idx})"
            );
            return 0.0;
        };
        let slot = self.id_to_slot[pos].1;
        let Some(blocks) = self.per_param[slot].get(stage_idx) else {
            debug_assert!(
                false,
                "ResolvedParameters miss: id={id:?}, stage={stage_idx} out of range (n_stages={})",
                self.per_param[slot].len()
            );
            return 0.0;
        };
        if blocks.len() == 1 {
            return blocks[0];
        }
        if block_idx < blocks.len() {
            blocks[block_idx]
        } else {
            debug_assert!(
                false,
                "ResolvedParameters block miss: id={id:?}, stage={stage_idx}, block={block_idx} out of range (n_blocks={})",
                blocks.len()
            );
            0.0
        }
    }

    /// Whether parameter `id` resolves to per-block values at any stage — i.e. some
    /// stage stores more than one block value. A stage-/block-invariant parameter
    /// (length-1 inner everywhere) and an unknown `id` both return `false`.
    #[must_use]
    pub fn is_block_varying(&self, id: EntityId) -> bool {
        self.id_to_slot
            .binary_search_by_key(&id.0, |(k, _)| *k)
            .is_ok_and(|pos| {
                let slot = self.id_to_slot[pos].1;
                self.per_param[slot].iter().any(|blocks| blocks.len() > 1)
            })
    }
}

// ---------------------------------------------------------------------------
// Constructor
// ---------------------------------------------------------------------------

/// The system data `Computed` parameters are derived from. `buses` and `loads` are in
/// [`System::buses`](novomodelo_core::System::buses) and
/// [`System::loads`](novomodelo_core::System::loads) order (ascending id), and a load's position
/// in `loads` is its `load_idx` in `load_centers`.
#[derive(Debug, Clone, Copy)]
pub struct ComputedSources<'a> {
    /// The hydro plants, in system order.
    pub hydros: &'a [Hydro],
    /// Every declared bus.
    pub buses: &'a [Bus],
    /// Every declared load.
    pub loads: &'a [Load],
    /// The effective center of every load of `loads`.
    pub load_centers: &'a EffectiveLoadMoments,
}

/// Build a [`ResolvedParameters`] table from assembled scalar parameters and
/// energy-conversion data.
///
/// # Errors
///
/// Returns a [`ResolvedParametersError`] on the first failure encountered:
/// - [`PerStageLengthMismatch`](ResolvedParametersError::PerStageLengthMismatch)
///   when a `PerStage` vector length ≠ `n_stages`.
/// - [`MissingSeason`](ResolvedParametersError::MissingSeason) when a
///   `Seasonal` entry is absent for a required season.
/// - [`UnknownHydro`](ResolvedParametersError::UnknownHydro) when a `Computed`
///   variant references a `hydro_id` not present in `sources.hydros`.
/// - [`UnknownLoad`](ResolvedParametersError::UnknownLoad) when a `Computed`
///   variant references a `load_id` not present in `sources.loads`.
/// - [`UnknownBus`](ResolvedParametersError::UnknownBus) when a `Computed`
///   variant references a `bus_id` not present in `sources.buses`.
/// - [`MissingSpecificProductivity`](ResolvedParametersError::MissingSpecificProductivity)
///   when neither the override table nor the hydro entity record has a `ρ_esp`
///   value.
/// - [`PerStageBlockCoverage`](ResolvedParametersError::PerStageBlockCoverage)
///   when a `PerStageBlock` cell is missing, duplicated or out of range.
/// - [`UnknownExpressionLeaf`](ResolvedParametersError::UnknownExpressionLeaf)
///   when an `Expression` reads a parameter id that no parameter declares.
/// - [`NonFiniteExpression`](ResolvedParametersError::NonFiniteExpression)
///   when an `Expression` evaluates to NaN or an infinity at some stage and block.
/// - [`ExpressionCycle`](ResolvedParametersError::ExpressionCycle) when
///   `Expression` parameters read each other in a cycle.
///
/// The constructor never panics; `n_stages == 0` produces an empty table.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{EntityId, ParameterKind, ScalarParameter, StageId};
/// use novomodelo_sddp::energy_conversion::{
///     EnergyConversionSet, HydroEnergyProductivityOverride,
/// };
/// use novomodelo_sddp::resolved_parameters::{ComputedSources, build_resolved_parameters};
/// use novomodelo_stochastic::EffectiveLoadMoments;
///
/// let params = vec![ScalarParameter {
///     id: EntityId(1),
///     name: "constant_coeff".to_string(),
///     kind: ParameterKind::Constant { value: 3.6 },
/// }];
/// let ec = EnergyConversionSet::new(vec![], vec![], &[], 4);
/// let overrides = HydroEnergyProductivityOverride::default();
/// let stage_ids = [StageId(0), StageId(1), StageId(2), StageId(3)];
///
/// let sources = ComputedSources {
///     hydros: &[],
///     buses: &[],
///     loads: &[],
///     load_centers: &EffectiveLoadMoments::default(),
/// };
///
/// let table = build_resolved_parameters(
///     &params, &ec, &overrides, &sources, &[0, 0, 1, 1], &stage_ids, &[1, 1, 1, 1],
///     1_000_000.0,
/// )
///     .unwrap();
///
/// // A block-invariant kind broadcasts to every block.
/// assert!((table.get(EntityId(1), 0, 0) - 3.6).abs() < 1e-12);
/// assert!((table.get(EntityId(1), 3, 0) - 3.6).abs() < 1e-12);
/// ```
pub fn build_resolved_parameters(
    parameters: &[ScalarParameter],
    energy_conversion: &EnergyConversionSet,
    override_table: &HydroEnergyProductivityOverride,
    sources: &ComputedSources<'_>,
    stage_to_season: &[i32],
    stage_ids: &[StageId],
    stage_block_counts: &[usize],
    cost_scale_factor: f64,
) -> Result<ResolvedParameters, ResolvedParametersError> {
    debug_assert_eq!(
        stage_block_counts.len(),
        stage_ids.len(),
        "stage_block_counts must carry one block count per study stage"
    );
    let hydro_index: HashMap<EntityId, usize> = sources
        .hydros
        .iter()
        .enumerate()
        .map(|(idx, h)| (h.id, idx))
        .collect();
    let stage_axis = StageAxis {
        ids: stage_ids,
        to_season: stage_to_season,
        block_counts: stage_block_counts,
    };

    let mut per_param: Vec<Vec<Vec<f64>>> = Vec::with_capacity(parameters.len());
    let mut id_to_slot: Vec<(i32, usize)> = Vec::with_capacity(parameters.len());

    for (slot, param) in parameters.iter().enumerate() {
        let values = resolve_kind(
            &param.kind,
            &param.name,
            &stage_axis,
            energy_conversion,
            override_table,
            sources,
            &hydro_index,
        )?;
        per_param.push(values);
        id_to_slot.push((param.id.0, slot));
    }

    // Uniqueness is enforced upstream (the JSON reader); the debug_assert makes
    // a duplicate observable at the resolver boundary.
    id_to_slot.sort_by_key(|(k, _)| *k);
    debug_assert!(
        id_to_slot.windows(2).all(|w| w[0].0 != w[1].0),
        "duplicate EntityId.0 values in parameters: {:?}",
        id_to_slot
            .windows(2)
            .filter(|w| w[0].0 == w[1].0)
            .map(|w| w[0].0)
            .collect::<Vec<_>>()
    );

    let mut resolved = ResolvedParameters {
        per_param,
        id_to_slot,
        cost_scale_factor,
    };
    resolve_expression_parameters(parameters, &mut resolved, &stage_axis)?;
    Ok(resolved)
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Per-stage inputs shared by [`resolve_kind`]'s match arms: the domain
/// `StageId`, season id, and block count for each study stage. `n_stages` is
/// always `stage_ids.len()` — never stored separately, so it cannot drift
/// from the slice it counts.
struct StageAxis<'a> {
    ids: &'a [StageId],
    to_season: &'a [i32],
    block_counts: &'a [usize],
}

struct PendingExpression<'a> {
    slot: usize,
    name: &'a str,
    expression: &'a ScalarExpr,
    in_degree: usize,
    dependents: Vec<i32>,
}

/// Fill the series of every `Expression` parameter, reading only parameters
/// already resolved: the other kinds first, then expressions in dependency order
/// (smallest ready id first, so the reported error is declaration-order
/// invariant).
fn resolve_expression_parameters(
    parameters: &[ScalarParameter],
    resolved: &mut ResolvedParameters,
    stage_axis: &StageAxis<'_>,
) -> Result<(), ResolvedParametersError> {
    let mut pending: BTreeMap<i32, PendingExpression<'_>> = parameters
        .iter()
        .enumerate()
        .filter_map(|(slot, param)| match &param.kind {
            ParameterKind::Expression { expression } => Some((
                param.id.0,
                PendingExpression {
                    slot,
                    name: &param.name,
                    expression,
                    in_degree: 0,
                    dependents: Vec::new(),
                },
            )),
            _ => None,
        })
        .collect();
    if pending.is_empty() {
        return Ok(());
    }

    for node in pending.values() {
        if let Some(id) = node.expression.params().find(|id| !resolved.contains(*id)) {
            return Err(ResolvedParametersError::UnknownExpressionLeaf {
                name: node.name.to_string(),
                id,
            });
        }
    }

    let edges: Vec<(i32, i32)> = pending
        .iter()
        .flat_map(|(&id, node)| {
            node.expression
                .params()
                .map(|leaf| leaf.0)
                .filter(|leaf| pending.contains_key(leaf))
                .collect::<BTreeSet<i32>>()
                .into_iter()
                .map(move |leaf| (leaf, id))
        })
        .collect();
    for (leaf, dependent) in edges {
        if let Some(node) = pending.get_mut(&dependent) {
            node.in_degree += 1;
        }
        if let Some(node) = pending.get_mut(&leaf) {
            node.dependents.push(dependent);
        }
    }

    let mut ready: BTreeSet<i32> = pending
        .iter()
        .filter(|(_, node)| node.in_degree == 0)
        .map(|(&id, _)| id)
        .collect();
    while let Some(id) = ready.pop_first() {
        let Some(node) = pending.remove(&id) else {
            continue;
        };
        let series = evaluate_expression(node.name, node.expression, resolved, stage_axis)?;
        resolved.per_param[node.slot] = series;
        for dependent in node.dependents {
            if let Some(waiting) = pending.get_mut(&dependent) {
                waiting.in_degree -= 1;
                if waiting.in_degree == 0 {
                    ready.insert(dependent);
                }
            }
        }
    }

    if pending.is_empty() {
        Ok(())
    } else {
        Err(ResolvedParametersError::ExpressionCycle {
            names: pending.values().map(|node| node.name.to_string()).collect(),
        })
    }
}

/// Evaluate one expression at every study stage: at every block when any leaf is
/// block-varying, else at block 0 only, so a stage-level value is never stored
/// per block.
fn evaluate_expression(
    name: &str,
    expression: &ScalarExpr,
    resolved: &ResolvedParameters,
    stage_axis: &StageAxis<'_>,
) -> Result<Vec<Vec<f64>>, ResolvedParametersError> {
    let block_varying = expression
        .params()
        .any(|leaf| resolved.is_block_varying(leaf));
    let mut series = Vec::with_capacity(stage_axis.ids.len());
    for (t, (stage_id, &block_count)) in stage_axis
        .ids
        .iter()
        .zip(stage_axis.block_counts)
        .enumerate()
    {
        let n_blocks = if block_varying { block_count } else { 1 };
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let value = expression.evaluate(|leaf| resolved.get(leaf, t, b));
            if !value.is_finite() {
                return Err(ResolvedParametersError::NonFiniteExpression {
                    name: name.to_string(),
                    stage: stage_id.0,
                    block: b,
                    value,
                });
            }
            blocks.push(value);
        }
        series.push(blocks);
    }
    Ok(series)
}

/// Resolve a single [`ParameterKind`] into the jagged `stage → block` storage.
///
/// The four stage-/block-invariant kinds each produce a length-1 inner block
/// vector per stage (it broadcasts to every block in [`ResolvedParameters::get`]);
/// `PerStageBlock` produces one entry per block of each stage.
fn resolve_kind(
    kind: &ParameterKind,
    name: &str,
    stage_axis: &StageAxis<'_>,
    energy_conversion: &EnergyConversionSet,
    override_table: &HydroEnergyProductivityOverride,
    sources: &ComputedSources<'_>,
    hydro_index: &HashMap<EntityId, usize>,
) -> Result<Vec<Vec<f64>>, ResolvedParametersError> {
    let n_stages = stage_axis.ids.len();
    match kind {
        ParameterKind::Constant { value: c } => Ok(vec![vec![*c]; n_stages]),

        ParameterKind::PerStage { values: v } => {
            if v.len() != n_stages {
                return Err(ResolvedParametersError::PerStageLengthMismatch {
                    name: name.to_string(),
                    expected: n_stages,
                    got: v.len(),
                });
            }
            Ok(v.iter().map(|&x| vec![x]).collect())
        }

        ParameterKind::Seasonal { values: pairs } => {
            let mut values = Vec::with_capacity(n_stages);
            for (t, &season_id) in stage_axis.to_season.iter().enumerate() {
                // `pairs` is sorted ascending by season_id (invariant from
                // `ParameterKind::new_seasonal`).
                match pairs.binary_search_by_key(&season_id, |(k, _)| *k) {
                    Ok(pos) => values.push(vec![pairs[pos].1]),
                    Err(_) => {
                        return Err(ResolvedParametersError::MissingSeason {
                            name: name.to_string(),
                            season_id,
                            stage_idx: t,
                        });
                    }
                }
            }
            Ok(values)
        }

        ParameterKind::Computed { computed_spec: cp } => match cp.hydro_id() {
            Some(hydro_id) => {
                let per_stage = resolve_computed(
                    *cp,
                    hydro_id,
                    name,
                    stage_axis.ids,
                    energy_conversion,
                    override_table,
                    sources,
                    hydro_index,
                )?;
                Ok(per_stage.into_iter().map(|x| vec![x]).collect())
            }
            None => resolve_load_computed(*cp, name, stage_axis, sources),
        },

        ParameterKind::PerStageBlock { values } => {
            resolve_per_stage_block(values, name, n_stages, stage_axis.block_counts)
        }

        // Filled by `resolve_expression_parameters` once every other kind is resolved.
        ParameterKind::Expression { .. } => Ok(Vec::new()),
    }
}

/// Resolve a [`ParameterKind::PerStageBlock`] into per-`(stage, block)` values.
///
/// The triples must tile `0..n_stages × 0..stage_block_counts[stage]` exactly
/// once: a gap, a duplicate, or an out-of-range cell (no sensible default for a
/// missing cell) returns a
/// [`PerStageBlockCoverage`](ResolvedParametersError::PerStageBlockCoverage)
/// naming the parameter and the offending cell.
fn resolve_per_stage_block(
    values: &[(i32, i32, f64)],
    name: &str,
    n_stages: usize,
    stage_block_counts: &[usize],
) -> Result<Vec<Vec<f64>>, ResolvedParametersError> {
    let mut grid: Vec<Vec<Option<f64>>> = (0..n_stages)
        .map(|s| vec![None; stage_block_counts[s]])
        .collect();

    for &(stage, block, value) in values {
        let out_of_range = || ResolvedParametersError::PerStageBlockCoverage {
            name: name.to_string(),
            stage,
            block,
            issue: PerStageBlockCoverageIssue::OutOfRange,
        };
        let Ok(s) = usize::try_from(stage) else {
            return Err(out_of_range());
        };
        if s >= n_stages {
            return Err(out_of_range());
        }
        let Ok(b) = usize::try_from(block) else {
            return Err(out_of_range());
        };
        if b >= stage_block_counts[s] {
            return Err(out_of_range());
        }
        if grid[s][b].is_some() {
            return Err(ResolvedParametersError::PerStageBlockCoverage {
                name: name.to_string(),
                stage,
                block,
                issue: PerStageBlockCoverageIssue::Duplicated,
            });
        }
        grid[s][b] = Some(value);
    }

    let mut resolved: Vec<Vec<f64>> = Vec::with_capacity(n_stages);
    for (s, row) in grid.into_iter().enumerate() {
        let mut inner: Vec<f64> = Vec::with_capacity(row.len());
        for (b, cell) in row.into_iter().enumerate() {
            let Some(v) = cell else {
                return Err(ResolvedParametersError::PerStageBlockCoverage {
                    name: name.to_string(),
                    stage: i32::try_from(s).unwrap_or(i32::MAX),
                    block: i32::try_from(b).unwrap_or(i32::MAX),
                    issue: PerStageBlockCoverageIssue::Missing,
                });
            };
            inner.push(v);
        }
        resolved.push(inner);
    }
    Ok(resolved)
}

/// Resolve a hydro [`ComputedParameter`] (`hydro_id` is `cp.hydro_id()`) into a
/// `Vec<f64>` of length `stage_ids.len()`.
fn resolve_computed(
    cp: ComputedParameter,
    hydro_id: EntityId,
    name: &str,
    stage_ids: &[StageId],
    energy_conversion: &EnergyConversionSet,
    override_table: &HydroEnergyProductivityOverride,
    sources: &ComputedSources<'_>,
    hydro_index: &HashMap<EntityId, usize>,
) -> Result<Vec<f64>, ResolvedParametersError> {
    let hydro_idx = hydro_index.get(&hydro_id).copied().ok_or_else(|| {
        ResolvedParametersError::UnknownHydro {
            name: name.to_string(),
            hydro_id,
        }
    })?;

    let hydro = &sources.hydros[hydro_idx];

    // SpecificProductivity is resolved per-stage below, not replicated once: it may
    // carry stage-specific overrides.
    match cp {
        ComputedParameter::MinStorage { .. } => {
            return Ok(vec![hydro.min_storage_hm3; stage_ids.len()]);
        }
        ComputedParameter::MaxStorage { .. } => {
            return Ok(vec![hydro.max_storage_hm3; stage_ids.len()]);
        }
        _ => {}
    }

    let mut values = Vec::with_capacity(stage_ids.len());
    for (t, &stage_id) in stage_ids.iter().enumerate() {
        let value = match cp {
            ComputedParameter::EquivalentProductivity { .. } => {
                energy_conversion
                    .conversion(hydro_idx, t)
                    .equivalent_productivity_mw_per_m3s
            }
            ComputedParameter::AccumulatedProductivity { .. } => {
                energy_conversion.accumulated_productivity(hydro_idx, t)
            }
            ComputedParameter::IntegratedEquivalentProductivity { .. } => {
                energy_conversion.integrated_equivalent_productivity(hydro_idx, t)
            }
            ComputedParameter::IntegratedAccumulatedProductivity { .. } => {
                energy_conversion.integrated_accumulated_productivity(hydro_idx, t)
            }
            ComputedParameter::ReferenceVolume { .. } => {
                // Intentionally NO parquet `v_ref` override tier — unlike the
                // sibling `ReferenceTurbine` below, which consults the `q_ref`
                // override. Adding one "for symmetry" creates a second source of
                // truth that silently shadows the JSON value.
                energy_conversion
                    .conversion(hydro_idx, t)
                    .reference_volume_hm3
            }
            ComputedParameter::ReferenceTurbine { .. } => {
                // Keyed by the domain StageId (matches how the override table is
                // built and validated), never by the study position `t` used for
                // the position-indexed `energy_conversion` fallback below.
                override_table
                    .reference_outflow(hydro_id, stage_id)
                    .unwrap_or(
                        energy_conversion
                            .conversion(hydro_idx, t)
                            .reference_outflow_m3s,
                    )
            }
            ComputedParameter::MinStorage { .. } => {
                // Handled above via early return; unreachable here.
                hydro.min_storage_hm3
            }
            ComputedParameter::MaxStorage { .. } => {
                // Handled above via early return; unreachable here.
                hydro.max_storage_hm3
            }
            ComputedParameter::SpecificProductivity { .. } => override_table
                .resolve_specific_productivity(
                    hydro_id,
                    stage_id,
                    hydro.specific_productivity_mw_per_m3s_per_m,
                )
                .ok_or_else(|| ResolvedParametersError::MissingSpecificProductivity {
                    name: name.to_string(),
                    hydro_id,
                })?,
            ComputedParameter::MaxStoredEnergy { .. } => {
                energy_conversion.integrated_accumulated_productivity(hydro_idx, t)
                    * (hydro.max_storage_hm3 - hydro.min_storage_hm3)
            }
            ComputedParameter::IntegratedAccumulatedProductivityMwhPerHm3 { .. } => {
                energy_conversion.integrated_accumulated_productivity(hydro_idx, t)
                    * ENERGY_FACTOR_MWH_PER_HM3_PER_MW_PER_M3S
            }
            ComputedParameter::MaxStoredEnergyMwh { .. } => {
                energy_conversion.integrated_accumulated_productivity(hydro_idx, t)
                    * (hydro.max_storage_hm3 - hydro.min_storage_hm3)
                    * ENERGY_FACTOR_MWH_PER_HM3_PER_MW_PER_M3S
            }
            ComputedParameter::IntegratedEquivalentProductivityMwhPerHm3 { .. } => {
                energy_conversion.integrated_equivalent_productivity(hydro_idx, t)
                    * ENERGY_FACTOR_MWH_PER_HM3_PER_MW_PER_M3S
            }
            ComputedParameter::LoadMeanMw { .. }
            | ComputedParameter::BusLoadMeanMw { .. }
            | ComputedParameter::SystemLoadMeanMw => {
                unreachable!("a load variant has no hydro_id and resolves in resolve_load_computed")
            }
        };
        values.push(value);
    }
    Ok(values)
}

/// Resolve a load, bus or system [`ComputedParameter`] (`cp.hydro_id()` is `None`) into
/// `stage_axis.block_counts[s]` effective load centers per stage `s`.
fn resolve_load_computed(
    cp: ComputedParameter,
    name: &str,
    stage_axis: &StageAxis<'_>,
    sources: &ComputedSources<'_>,
) -> Result<Vec<Vec<f64>>, ResolvedParametersError> {
    match cp {
        ComputedParameter::LoadMeanMw { load_id } => {
            let load_idx = sources
                .loads
                .binary_search_by_key(&load_id, |load| load.id)
                .map_err(|_| ResolvedParametersError::UnknownLoad {
                    name: name.to_string(),
                    load_id,
                })?;
            Ok(per_block(stage_axis, |s, b| {
                sources.load_centers.center(load_idx, s, b)
            }))
        }
        ComputedParameter::BusLoadMeanMw { bus_id } => {
            sources
                .buses
                .binary_search_by_key(&bus_id, |bus| bus.id)
                .map_err(|_| ResolvedParametersError::UnknownBus {
                    name: name.to_string(),
                    bus_id,
                })?;
            Ok(per_block(stage_axis, |s, b| {
                bus_load_mean(sources, bus_id, s, b)
            }))
        }
        ComputedParameter::SystemLoadMeanMw => Ok(per_block(stage_axis, |s, b| {
            sources
                .buses
                .iter()
                .map(|bus| bus_load_mean(sources, bus.id, s, b))
                .reduce(|acc, mean| acc + mean)
                .unwrap_or(0.0)
        })),
        _ => unreachable!("a hydro variant resolves in resolve_computed"),
    }
}

fn per_block(stage_axis: &StageAxis<'_>, value: impl Fn(usize, usize) -> f64) -> Vec<Vec<f64>> {
    stage_axis
        .block_counts
        .iter()
        .enumerate()
        .map(|(stage_idx, &n_blocks)| (0..n_blocks).map(|b| value(stage_idx, b)).collect())
        .collect()
}

/// The fold of the centers of the loads served at `bus_id`, in `sources.loads` order.
/// The same fold as the stage template's deterministic bus load, so the bits agree.
fn bus_load_mean(
    sources: &ComputedSources<'_>,
    bus_id: EntityId,
    stage_idx: usize,
    block_idx: usize,
) -> f64 {
    sources
        .loads
        .iter()
        .enumerate()
        .filter(|(_, load)| load.bus_id == bus_id)
        .map(|(load_idx, _)| sources.load_centers.center(load_idx, stage_idx, block_idx))
        .reduce(|acc, center| acc + center)
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use std::sync::LazyLock;

    use novomodelo_core::{
        CascadeTopology, ComputedParameter, EntityId, ParameterKind, ScalarParameter, StudyPos,
        entities::hydro::HydroPenalties,
    };

    use novomodelo_io::{
        HydroEnergyProductivityRow, HydroGeometryRow, build_hydro_reference_volumes_resolved,
    };

    use super::*;
    use crate::energy_conversion::{
        EnergyConversion, EnergyConversionSet, build_energy_conversion_set,
        build_hydro_energy_productivity_override,
    };
    use crate::fpha_fitting::ForebayTable;
    use crate::test_support;
    use crate::test_support::builders::HydroSpec;

    // -------------------------------------------------------------------------
    // Shared test helpers
    // -------------------------------------------------------------------------

    fn hydro_sources(hydros: &[Hydro]) -> ComputedSources<'_> {
        static NO_CENTERS: LazyLock<EffectiveLoadMoments> =
            LazyLock::new(EffectiveLoadMoments::default);
        ComputedSources {
            hydros,
            buses: &[],
            loads: &[],
            load_centers: &NO_CENTERS,
        }
    }

    /// Build a minimal [`Hydro`] with the given storage limits and optional
    /// `specific_productivity_mw_per_m3s_per_m`.
    fn make_hydro(
        id: i32,
        min_storage: f64,
        max_storage: f64,
        specific_productivity: Option<f64>,
    ) -> Hydro {
        test_support::builders::make_hydro(
            EntityId(id),
            HydroSpec {
                name: format!("h{id}"),
                bus_id: EntityId(1),
                min_storage_hm3: min_storage,
                max_storage_hm3: max_storage,
                max_turbined_m3s: 500.0,
                specific_productivity_mw_per_m3s_per_m: specific_productivity,
                max_generation_mw: 100.0,
                penalties: HydroPenalties {
                    inflow_nonnegativity_cost: 1000.0,
                    ..HydroPenalties::uniform(0.0)
                },
                ..HydroSpec::default()
            },
        )
    }

    /// Build an [`EnergyConversionSet`] with `n_hydros` hydros, each with
    /// `n_stages` stages. Every `(hydro, stage)` cell is populated with
    /// predictable values derived from the hydro and stage indices.
    fn make_energy_conversion(n_hydros: usize, n_stages: usize) -> EnergyConversionSet {
        let per_hydro_stage: Vec<Vec<EnergyConversion>> = (0..n_hydros)
            .map(|h| {
                (0..n_stages)
                    .map(|t| EnergyConversion {
                        equivalent_productivity_mw_per_m3s: 0.42 + h as f64 + t as f64 * 0.01,
                        reference_volume_hm3: 1000.0 + h as f64 * 100.0 + t as f64,
                        reference_outflow_m3s: 500.0 + h as f64 * 50.0 + t as f64 * 0.1,
                    })
                    .collect()
            })
            .collect();
        let accumulated: Vec<Vec<f64>> = (0..n_hydros)
            .map(|h| {
                (0..n_stages)
                    .map(|t| 0.90 + h as f64 * 0.05 + t as f64 * 0.001)
                    .collect()
            })
            .collect();
        EnergyConversionSet::new(
            per_hydro_stage,
            accumulated,
            &test_support::minimal_hydros(n_hydros),
            n_stages,
        )
    }

    /// `StageId(0)..StageId(n_stages - 1)`: the 0-based domain ids every test
    /// fixture in this module uses (no pre-study-stage offset), so study
    /// position and domain id coincide.
    fn stage_ids_0_based(n_stages: usize) -> Vec<StageId> {
        (0..n_stages)
            .map(|s| StageId(i32::try_from(s).expect("test stage count fits in i32")))
            .collect()
    }

    /// One block per stage: the block counts every block-invariant fixture uses,
    /// under which `get(id, stage, b)` broadcasts identically for every `b`.
    fn one_block_per_stage(n_stages: usize) -> Vec<usize> {
        vec![1; n_stages]
    }

    /// Return `(hydros, energy_conversion, override_table, stage_to_season, stage_ids)`
    /// for tests that need a consistent set of inputs.
    fn make_setup_inputs(
        n_stages: usize,
    ) -> (
        Vec<Hydro>,
        EnergyConversionSet,
        HydroEnergyProductivityOverride,
        Vec<i32>,
        Vec<StageId>,
    ) {
        let hydros = vec![
            make_hydro(0, 50.0, 2000.0, Some(0.0085)),
            make_hydro(1, 100.0, 5000.0, Some(0.0090)),
        ];
        let energy_conversion = make_energy_conversion(2, n_stages);
        let override_table = HydroEnergyProductivityOverride::default();
        let stage_to_season: Vec<i32> = (0..n_stages).map(|t| (t % 4) as i32).collect();
        let stage_ids = stage_ids_0_based(n_stages);
        (
            hydros,
            energy_conversion,
            override_table,
            stage_to_season,
            stage_ids,
        )
    }

    fn make_param(id: i32, kind: ParameterKind) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: format!("param_{id}"),
            kind,
        }
    }

    // -------------------------------------------------------------------------
    // Constant kind fills all stages
    // -------------------------------------------------------------------------

    #[test]
    fn constant_kind_fills_all_stages() {
        let params = vec![make_param(0, ParameterKind::Constant { value: 3.6 })];
        let ec = EnergyConversionSet::new(vec![], vec![], &[], 4);
        let overrides = HydroEnergyProductivityOverride::default();
        let stage_to_season = vec![0i32; 4];
        let stage_ids = stage_ids_0_based(4);

        let table = build_resolved_parameters(
            &params,
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(4),
            1_000_000.0,
        )
        .unwrap();

        assert!((table.get(EntityId(0), 0, 0) - 3.6).abs() < 1e-12);
        assert!((table.get(EntityId(0), 1, 0) - 3.6).abs() < 1e-12);
        assert!((table.get(EntityId(0), 2, 0) - 3.6).abs() < 1e-12);
        assert!((table.get(EntityId(0), 3, 0) - 3.6).abs() < 1e-12);
    }

    // -------------------------------------------------------------------------
    // PerStage length mismatch errors
    // -------------------------------------------------------------------------

    #[test]
    fn per_stage_kind_length_mismatch_errors() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStage {
                values: vec![1.0, 2.0],
            },
        )];
        let ec = EnergyConversionSet::new(vec![], vec![], &[], 3);
        let overrides = HydroEnergyProductivityOverride::default();
        let stage_to_season = vec![0i32; 3];
        let stage_ids = stage_ids_0_based(3);

        let result = build_resolved_parameters(
            &params,
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(3),
            1_000_000.0,
        );

        assert!(matches!(
            result,
            Err(ResolvedParametersError::PerStageLengthMismatch {
                expected: 3,
                got: 2,
                ..
            })
        ));
    }

    // -------------------------------------------------------------------------
    // Seasonal kind maps stage to value
    // -------------------------------------------------------------------------

    #[test]
    fn seasonal_kind_maps_stage_to_value() {
        let params = vec![make_param(
            0,
            ParameterKind::Seasonal {
                values: vec![(0, 0.5), (1, 1.5)],
            },
        )];
        let ec = EnergyConversionSet::new(vec![], vec![], &[], 3);
        let overrides = HydroEnergyProductivityOverride::default();
        let stage_to_season = vec![0i32, 1, 0];
        let stage_ids = stage_ids_0_based(3);

        let table = build_resolved_parameters(
            &params,
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(3),
            1_000_000.0,
        )
        .unwrap();

        assert!((table.get(EntityId(0), 0, 0) - 0.5).abs() < 1e-12);
        assert!((table.get(EntityId(0), 1, 0) - 1.5).abs() < 1e-12);
        assert!((table.get(EntityId(0), 2, 0) - 0.5).abs() < 1e-12);
    }

    // -------------------------------------------------------------------------
    // Computed EquivalentProductivity reads EnergyConversionSet
    // -------------------------------------------------------------------------

    #[test]
    fn computed_equivalent_productivity_reads_energy_conversion() {
        let n_stages = 4;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(0),
                },
            },
        )];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        let expected = energy_conversion
            .conversion(0, 0)
            .equivalent_productivity_mw_per_m3s;
        assert!((table.get(EntityId(0), 0, 0) - expected).abs() < 1e-12);
        // Validate all stages
        for t in 0..n_stages {
            let exp_t = energy_conversion
                .conversion(0, t)
                .equivalent_productivity_mw_per_m3s;
            assert!(
                (table.get(EntityId(0), t, 0) - exp_t).abs() < 1e-12,
                "stage {t}: expected {exp_t}, got {}",
                table.get(EntityId(0), t, 0)
            );
        }
    }

    // -------------------------------------------------------------------------
    // Integrated productivity reads the integrated grids, not the reference-point
    // cells — installed distinct so a resolve arm that read `conversion` /
    // `accumulated_productivity` instead would fail bit-for-bit.
    // -------------------------------------------------------------------------

    #[test]
    fn computed_integrated_productivity_reads_integrated_grids() {
        let n_stages = 4;
        let (hydros, base_ec, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let integrated_equivalent: Vec<Vec<f64>> = (0..2usize)
            .map(|h| {
                (0..n_stages)
                    .map(|t| 7.0 + h as f64 + t as f64 * 0.1)
                    .collect()
            })
            .collect();
        let integrated_accumulated: Vec<Vec<f64>> = (0..2usize)
            .map(|h| {
                (0..n_stages)
                    .map(|t| 3.0 + h as f64 + t as f64 * 0.2)
                    .collect()
            })
            .collect();
        let energy_conversion =
            base_ec.with_integrated(integrated_equivalent, integrated_accumulated);

        let params = vec![
            make_param(
                0,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::IntegratedEquivalentProductivity {
                        hydro_id: EntityId(0),
                    },
                },
            ),
            make_param(
                1,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::IntegratedAccumulatedProductivity {
                        hydro_id: EntityId(1),
                    },
                },
            ),
        ];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        for t in 0..n_stages {
            let exp_eq = energy_conversion.integrated_equivalent_productivity(0, t);
            assert_eq!(
                table.get(EntityId(0), t, 0).to_bits(),
                exp_eq.to_bits(),
                "stage {t}: IntegratedEquivalentProductivity must equal the integrated grid"
            );
            let exp_acum = energy_conversion.integrated_accumulated_productivity(1, t);
            assert_eq!(
                table.get(EntityId(1), t, 0).to_bits(),
                exp_acum.to_bits(),
                "stage {t}: IntegratedAccumulatedProductivity must equal the integrated grid"
            );
        }

        // The installed integrated grids genuinely differ from the reference-point
        // grids the non-integrated tags read, so the arms cannot pass by aliasing.
        assert_ne!(
            energy_conversion
                .integrated_equivalent_productivity(0, 0)
                .to_bits(),
            energy_conversion
                .conversion(0, 0)
                .equivalent_productivity_mw_per_m3s
                .to_bits(),
        );
        assert_ne!(
            energy_conversion
                .integrated_accumulated_productivity(1, 0)
                .to_bits(),
            energy_conversion.accumulated_productivity(1, 0).to_bits(),
        );
    }

    // -------------------------------------------------------------------------
    // ReferenceVolume reads the JSON-sourced energy-conversion cell directly
    // (no parquet `v_ref` override tier) — the surviving half of the asymmetry.
    // -------------------------------------------------------------------------

    #[test]
    fn reference_volume_reads_energy_conversion_cell() {
        let n_stages = 4;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::ReferenceVolume {
                    hydro_id: EntityId(1),
                },
            },
        )];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        // For every stage the resolved value is bit-for-bit the energy-conversion
        // cell — there is no override branch that could shadow it.
        for t in 0..n_stages {
            let expected = energy_conversion.conversion(1, t).reference_volume_hm3;
            assert_eq!(
                table.get(EntityId(0), t, 0).to_bits(),
                expected.to_bits(),
                "stage {t}: ReferenceVolume must equal the energy-conversion cell"
            );
        }
    }

    // -------------------------------------------------------------------------
    // ReferenceTurbine STILL consults the parquet `q_ref` override (the other
    // half of the intentional asymmetry documented at the resolution site).
    // -------------------------------------------------------------------------

    #[test]
    fn reference_turbine_consults_parquet_override() {
        let n_stages = 3;
        let (hydros, energy_conversion, _default_override, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        // A per-hydro-default q_ref override that differs from every
        // energy-conversion `reference_outflow_m3s` cell.
        let override_q_ref = 12_345.0;
        let override_table =
            build_hydro_energy_productivity_override(&[HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: None,
                equivalent_productivity_mw_per_m3s: None,
                reference_outflow_m3s: Some(override_q_ref),
                specific_productivity_mw_per_m3s_per_m: None,
                integrated_equivalent_productivity_mw_per_m3s: None,
            }])
            .unwrap();

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::ReferenceTurbine {
                    hydro_id: EntityId(1),
                },
            },
        )];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        for t in 0..n_stages {
            assert_eq!(
                table.get(EntityId(0), t, 0).to_bits(),
                override_q_ref.to_bits(),
                "stage {t}: ReferenceTurbine must honor the parquet q_ref override"
            );
        }
    }

    /// A stage-specific override (not the per-hydro default) resolves by
    /// domain `StageId`, not by the study position `t`. The study has a
    /// single stage whose position is 0 but whose domain id is 60; keying
    /// the lookup at position 0 would miss the `(hydro, 60)` entry and fall
    /// through to the `energy_conversion` / hydro-entity fallback instead.
    #[test]
    fn reference_turbine_and_specific_productivity_key_by_domain_stage_id_not_position() {
        let hydros = vec![make_hydro(1, 100.0, 5000.0, Some(0.0090))];
        let energy_conversion = make_energy_conversion(1, 1);
        let stage_to_season = vec![0i32];
        let stage_ids = vec![StageId(60)];

        let override_q_ref = 777.0;
        let override_esp = 0.0123;
        let override_table =
            build_hydro_energy_productivity_override(&[HydroEnergyProductivityRow {
                hydro_id: EntityId(1),
                stage_id: Some(60),
                equivalent_productivity_mw_per_m3s: None,
                reference_outflow_m3s: Some(override_q_ref),
                specific_productivity_mw_per_m3s_per_m: Some(override_esp),
                integrated_equivalent_productivity_mw_per_m3s: None,
            }])
            .unwrap();

        let params = vec![
            make_param(
                0,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::ReferenceTurbine {
                        hydro_id: EntityId(1),
                    },
                },
            ),
            make_param(
                1,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::SpecificProductivity {
                        hydro_id: EntityId(1),
                    },
                },
            ),
        ];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(1),
            1_000_000.0,
        )
        .unwrap();

        assert_eq!(
            table.get(EntityId(0), 0, 0).to_bits(),
            override_q_ref.to_bits(),
            "ReferenceTurbine must resolve the StageId(60) override at position 0"
        );
        assert_eq!(
            table.get(EntityId(1), 0, 0).to_bits(),
            override_esp.to_bits(),
            "SpecificProductivity must resolve the StageId(60) override at position 0"
        );
    }

    // -------------------------------------------------------------------------
    // SpecificProductivity missing returns error
    // -------------------------------------------------------------------------

    #[test]
    fn computed_specific_productivity_missing_returns_error() {
        let n_stages = 2;
        // Hydro with no specific_productivity
        let hydros = vec![make_hydro(0, 50.0, 2000.0, None)];
        let energy_conversion = make_energy_conversion(1, n_stages);
        let override_table = HydroEnergyProductivityOverride::default();
        let stage_to_season = vec![0i32; n_stages];
        let stage_ids = stage_ids_0_based(n_stages);

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::SpecificProductivity {
                    hydro_id: EntityId(0),
                },
            },
        )];

        let result = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        );

        assert!(matches!(
            result,
            Err(ResolvedParametersError::MissingSpecificProductivity {
                hydro_id: EntityId(0),
                ..
            })
        ));
    }

    /// The `SpecificProductivity` tag and the energy-conversion builder's mean
    /// own term resolve the override table through the same
    /// `resolve_specific_productivity` method: recomputing the mean own term as
    /// `tag_value · mean_head` from an independently built `ForebayTable`
    /// (identical VHA rows) recovers the builder's grid cell bit-for-bit.
    #[test]
    fn specific_productivity_tag_and_builder_resolve_the_same_rho_esp() {
        let hydro = make_hydro(1, 100.0, 300.0, None);
        let hydro_id = hydro.id;
        let hydros = vec![hydro];
        let cascade = CascadeTopology::build(&hydros);
        let resolver =
            build_hydro_reference_volumes_resolved(&[(hydro_id, StudyPos(0), 200.0)], 0.0);
        let rows = vec![
            HydroGeometryRow {
                hydro_id,
                volume_hm3: 0.0,
                height_m: 100.0,
                area_km2: 1.0,
            },
            HydroGeometryRow {
                hydro_id,
                volume_hm3: 1000.0,
                height_m: 200.0,
                area_km2: 1.0,
            },
        ];
        let mut vha = HashMap::new();
        vha.insert(hydro_id, rows.clone());
        let override_esp = 0.0123;
        let override_table =
            build_hydro_energy_productivity_override(&[HydroEnergyProductivityRow {
                hydro_id,
                stage_id: None,
                equivalent_productivity_mw_per_m3s: None,
                reference_outflow_m3s: None,
                specific_productivity_mw_per_m3s_per_m: Some(override_esp),
                integrated_equivalent_productivity_mw_per_m3s: None,
            }])
            .expect("override builds");
        let stage_ids = stage_ids_0_based(1);

        let energy_conversion = build_energy_conversion_set(
            &hydros,
            &stage_ids,
            &cascade,
            &resolver,
            &vha,
            Some(&override_table),
            None,
        )
        .expect("builder succeeds");

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::SpecificProductivity { hydro_id },
            },
        )];
        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &[0i32],
            &stage_ids,
            &one_block_per_stage(1),
            1_000_000.0,
        )
        .expect("tag resolves");
        let tag_value = table.get(EntityId(0), 0, 0);
        assert_eq!(
            tag_value.to_bits(),
            override_esp.to_bits(),
            "the tag resolves the same override the builder consults"
        );

        let recomputed_table = ForebayTable::new(&rows, "coherence").expect("table builds");
        let mean_head = recomputed_table.mean_height(100.0, 300.0);
        let expected_integrated = tag_value * mean_head;
        assert_eq!(
            expected_integrated.to_bits(),
            energy_conversion
                .integrated_equivalent_productivity(0, 0)
                .to_bits(),
            "the builder must apply the same resolved ρ_esp the tag resolves"
        );
    }

    // -------------------------------------------------------------------------
    // Declaration-order invariance
    // -------------------------------------------------------------------------

    #[test]
    fn declaration_order_invariance() {
        let n_stages = 3;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let param_a = make_param(10, ParameterKind::Constant { value: 1.0 });
        let param_b = make_param(
            20,
            ParameterKind::PerStage {
                values: vec![2.0, 3.0, 4.0],
            },
        );
        let param_c = make_param(
            30,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::AccumulatedProductivity {
                    hydro_id: EntityId(0),
                },
            },
        );

        let params_abc = vec![param_a.clone(), param_b.clone(), param_c.clone()];
        let params_cab = vec![param_c.clone(), param_a.clone(), param_b.clone()];

        let table_abc = build_resolved_parameters(
            &params_abc,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();
        let table_cab = build_resolved_parameters(
            &params_cab,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        for id in [EntityId(10), EntityId(20), EntityId(30)] {
            for t in 0..n_stages {
                assert_eq!(
                    table_abc.get(id, t, 0).to_bits(),
                    table_cab.get(id, t, 0).to_bits(),
                    "bit mismatch for id={id:?}, stage={t}"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // UnknownHydro variant
    // -------------------------------------------------------------------------

    #[test]
    fn unknown_hydro_in_computed_returns_error() {
        let n_stages = 2;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        // Use a hydro_id that does not exist in the hydros slice (ids 0 and 1 exist).
        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::MinStorage {
                    hydro_id: EntityId(99),
                },
            },
        )];

        let result = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        );

        assert!(matches!(
            result,
            Err(ResolvedParametersError::UnknownHydro {
                hydro_id: EntityId(99),
                ..
            })
        ));
    }

    // -------------------------------------------------------------------------
    // MinStorage / MaxStorage: stage-invariant hydro field
    // -------------------------------------------------------------------------

    #[test]
    fn min_max_storage_use_stage_invariant_hydro_field() {
        let n_stages = 5;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let params = vec![
            make_param(
                0,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::MinStorage {
                        hydro_id: EntityId(0),
                    },
                },
            ),
            make_param(
                1,
                ParameterKind::Computed {
                    computed_spec: ComputedParameter::MaxStorage {
                        hydro_id: EntityId(1),
                    },
                },
            ),
        ];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        // hydro 0: min_storage = 50.0
        for t in 0..n_stages {
            assert!(
                (table.get(EntityId(0), t, 0) - 50.0).abs() < 1e-12,
                "min_storage mismatch at stage {t}"
            );
        }
        // hydro 1: max_storage = 5000.0
        for t in 0..n_stages {
            assert!(
                (table.get(EntityId(1), t, 0) - 5000.0).abs() < 1e-12,
                "max_storage mismatch at stage {t}"
            );
        }
    }

    // -------------------------------------------------------------------------
    // MWh tags: the raw tag times 10^6/3600
    // -------------------------------------------------------------------------

    /// derived: `hm3 * MW/(m3/s)` to `MWh` is `10^6 m3/hm3 / 3600 s/h`.
    const MWH_PER_HM3_PER_MW_PER_M3S: f64 = 1.0e6 / 3600.0;

    #[test]
    fn mwh_tags_are_the_raw_tags_times_the_energy_factor() {
        let n_stages = 4;
        let (hydros, base_ec, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);
        let integrated_equivalent: Vec<Vec<f64>> = (0..2_u32)
            .map(|h| {
                (0..n_stages)
                    .map(|t| 50.0 + f64::from(h) + 0.1 * t as f64)
                    .collect()
            })
            .collect();
        let integrated_accumulated: Vec<Vec<f64>> = (0..2_u32)
            .map(|h| {
                (0..n_stages)
                    .map(|t| 100.0 + 10.0 * f64::from(h) + t as f64)
                    .collect()
            })
            .collect();
        let energy_conversion = base_ec.with_integrated(
            integrated_equivalent.clone(),
            integrated_accumulated.clone(),
        );

        let hydro_id = EntityId(1);
        let computed =
            |id, computed_spec| make_param(id, ParameterKind::Computed { computed_spec });
        let params = vec![
            computed(
                0,
                ComputedParameter::IntegratedAccumulatedProductivityMwhPerHm3 { hydro_id },
            ),
            computed(
                1,
                ComputedParameter::IntegratedEquivalentProductivityMwhPerHm3 { hydro_id },
            ),
            computed(2, ComputedParameter::MaxStoredEnergyMwh { hydro_id }),
        ];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        let physical_range = hydros[1].max_storage_hm3 - hydros[1].min_storage_hm3;
        let grids = integrated_accumulated[1]
            .iter()
            .zip(&integrated_equivalent[1]);
        for (t, (&rho_acum, &rho_eq)) in grids.enumerate() {
            let expected = [
                rho_acum * MWH_PER_HM3_PER_MW_PER_M3S,
                rho_eq * MWH_PER_HM3_PER_MW_PER_M3S,
                rho_acum * physical_range * MWH_PER_HM3_PER_MW_PER_M3S,
            ];
            for (id, value) in (0..).zip(expected) {
                assert_eq!(
                    table.get(EntityId(id), t, 0).to_bits(),
                    value.to_bits(),
                    "param {id}, stage {t}"
                );
            }
            assert_ne!(
                table.get(EntityId(0), t, 0).to_bits(),
                table.get(EntityId(1), t, 0).to_bits(),
                "cascade and own scope must differ on this fixture"
            );
        }
    }

    // -------------------------------------------------------------------------
    // Empty parameter slice: n_stages = 0 does not panic
    // -------------------------------------------------------------------------

    #[test]
    fn empty_parameters_n_stages_zero_is_ok() {
        let ec = EnergyConversionSet::new(vec![], vec![], &[], 0);
        let overrides = HydroEnergyProductivityOverride::default();

        let table = build_resolved_parameters(
            &[],
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &[],
            &[],
            &[],
            1_000_000.0,
        )
        .unwrap();
        // Nothing to query — just verify it doesn't panic.
        let _ = table;
    }

    // -------------------------------------------------------------------------
    // PerStageBlock resolves to distinct per-(stage, block) values
    // -------------------------------------------------------------------------

    /// Build a table over `n_stages` stages with `block_counts` blocks per stage,
    /// carrying only the supplied `params` (no hydros / energy conversion).
    fn build_block_table(
        params: &[ScalarParameter],
        block_counts: &[usize],
    ) -> Result<ResolvedParameters, ResolvedParametersError> {
        let n_stages = block_counts.len();
        let ec = EnergyConversionSet::new(vec![], vec![], &[], n_stages);
        let overrides = HydroEnergyProductivityOverride::default();
        let stage_to_season = vec![0i32; n_stages];
        let stage_ids = stage_ids_0_based(n_stages);
        build_resolved_parameters(
            params,
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &stage_to_season,
            &stage_ids,
            block_counts,
            1_000_000.0,
        )
    }

    #[test]
    fn per_stage_block_resolves_to_distinct_block_values() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 10.0), (0, 1, 20.0), (1, 0, 30.0), (1, 1, 40.0)],
            },
        )];

        let table = build_block_table(&params, &[2, 2]).unwrap();

        assert_eq!(table.get(EntityId(0), 1, 0).to_bits(), 30.0f64.to_bits());
        assert_eq!(table.get(EntityId(0), 1, 1).to_bits(), 40.0f64.to_bits());
        assert_ne!(
            table.get(EntityId(0), 1, 0).to_bits(),
            table.get(EntityId(0), 1, 1).to_bits(),
            "stage-1 block-0 and block-1 must resolve distinct values"
        );
    }

    #[test]
    fn block_invariant_kinds_broadcast_to_every_block() {
        // Each of the four stage-/block-invariant kinds stores a length-1 inner
        // vector that must resolve identically for any block index.
        let params = vec![
            make_param(0, ParameterKind::Constant { value: 3.6 }),
            make_param(
                1,
                ParameterKind::PerStage {
                    values: vec![1.0, 2.0],
                },
            ),
            make_param(
                2,
                ParameterKind::Seasonal {
                    values: vec![(0, 0.5)],
                },
            ),
        ];

        let table = build_block_table(&params, &[1, 1]).unwrap();

        for id in [EntityId(0), EntityId(1), EntityId(2)] {
            for stage in 0..2 {
                assert_eq!(
                    table.get(id, stage, 0).to_bits(),
                    table.get(id, stage, 3).to_bits(),
                    "id={id:?} stage={stage}: length-1 inner must broadcast to every block"
                );
            }
        }
    }

    #[test]
    fn per_stage_block_missing_cell_is_a_coverage_error() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStageBlock {
                // stage 0 covers only block 0; the (0, 1) cell is left uncovered.
                values: vec![(0, 0, 1.0), (1, 0, 2.0), (1, 1, 3.0)],
            },
        )];

        let result = build_block_table(&params, &[2, 2]);

        assert!(
            matches!(
                &result,
                Err(ResolvedParametersError::PerStageBlockCoverage {
                    name,
                    stage: 0,
                    block: 1,
                    issue: PerStageBlockCoverageIssue::Missing,
                }) if name.as_str() == "param_0"
            ),
            "expected a Missing coverage error at (0, 1) naming param_0, got {result:?}"
        );
    }

    #[test]
    fn per_stage_block_duplicate_cell_is_a_coverage_error() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 0, 9.0), (0, 1, 2.0)],
            },
        )];

        let result = build_block_table(&params, &[2]);

        assert!(
            matches!(
                &result,
                Err(ResolvedParametersError::PerStageBlockCoverage {
                    stage: 0,
                    block: 0,
                    issue: PerStageBlockCoverageIssue::Duplicated,
                    ..
                })
            ),
            "expected a Duplicated coverage error at (0, 0), got {result:?}"
        );
    }

    #[test]
    fn per_stage_block_out_of_range_cell_is_a_coverage_error() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 5, 2.0)],
            },
        )];

        let result = build_block_table(&params, &[2]);

        assert!(
            matches!(
                &result,
                Err(ResolvedParametersError::PerStageBlockCoverage {
                    stage: 0,
                    block: 5,
                    issue: PerStageBlockCoverageIssue::OutOfRange,
                    ..
                })
            ),
            "expected an OutOfRange coverage error at (0, 5), got {result:?}"
        );
    }

    #[test]
    #[should_panic(expected = "block miss")]
    fn out_of_range_block_query_fires_the_block_specific_assert() {
        let params = vec![make_param(
            0,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 1, 2.0)],
            },
        )];
        let table = build_block_table(&params, &[2]).unwrap();
        // Block 5 is out of range for a stage that stores two blocks; the miss is
        // a block-index miss, distinct from the unknown-id miss.
        let _ = table.get(EntityId(0), 0, 5);
    }

    #[test]
    fn is_block_varying_truth_table() {
        let params = vec![
            make_param(
                0,
                ParameterKind::PerStageBlock {
                    values: vec![(0, 0, 1.0), (0, 1, 2.0)],
                },
            ),
            make_param(1, ParameterKind::Constant { value: 3.6 }),
        ];

        let table = build_block_table(&params, &[2]).unwrap();

        assert!(
            table.is_block_varying(EntityId(0)),
            "PerStageBlock is block-varying"
        );
        assert!(
            !table.is_block_varying(EntityId(1)),
            "Constant broadcasts and is not block-varying"
        );
        assert!(
            !table.is_block_varying(EntityId(99)),
            "an unknown id is not block-varying"
        );
    }

    // -------------------------------------------------------------------------
    // Expression parameters
    // -------------------------------------------------------------------------

    fn make_expression(id: i32, name: &str, expression: ScalarExpr) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: name.to_string(),
            kind: ParameterKind::Expression { expression },
        }
    }

    fn leaf(id: i32) -> ScalarExpr {
        ScalarExpr::param(EntityId(id))
    }

    fn lit(value: f64) -> ScalarExpr {
        ScalarExpr::literal(value)
    }

    #[test]
    fn expression_declared_before_its_inputs_resolves() {
        let b = [1.0, 1.5, 2.0, 2.5];
        let params = vec![
            make_expression(1, "e", leaf(2) * leaf(3)),
            make_param(2, ParameterKind::Constant { value: 2.5 }),
            make_param(3, ParameterKind::PerStage { values: b.to_vec() }),
        ];

        let table = build_block_table(&params, &[1, 1, 1, 1]).unwrap();

        for (t, b_t) in b.iter().enumerate() {
            assert_eq!(
                table.get(EntityId(1), t, 0).to_bits(),
                (2.5 * b_t).to_bits()
            );
        }
        assert!(!table.is_block_varying(EntityId(1)));
    }

    #[test]
    fn expression_over_a_block_varying_leaf_is_stored_per_block() {
        let k: [[f64; 2]; 2] = [[1.5, 2.5], [3.5, 4.5]];
        let params = vec![
            make_param(
                1,
                ParameterKind::PerStageBlock {
                    values: vec![(0, 0, 1.5), (0, 1, 2.5), (1, 0, 3.5), (1, 1, 4.5)],
                },
            ),
            make_expression(2, "e", leaf(1) * lit(2.0)),
            make_param(3, ParameterKind::Constant { value: 7.0 }),
            make_expression(4, "e_twin", leaf(3) * lit(2.0)),
        ];

        let table = build_block_table(&params, &[2, 2]).unwrap();

        assert!(table.is_block_varying(EntityId(2)));
        for (t, k_t) in k.iter().enumerate() {
            for (b, k_tb) in k_t.iter().enumerate() {
                assert_eq!(
                    table.get(EntityId(2), t, b).to_bits(),
                    (k_tb * 2.0).to_bits()
                );
            }
        }
        assert!(!table.is_block_varying(EntityId(4)));
        assert_eq!(table.get(EntityId(4), 1, 1).to_bits(), 14.0f64.to_bits());
    }

    #[test]
    fn expression_chain_of_three_resolves_in_dependency_order() {
        let a = [1.0, 2.5, 4.0];
        let (z_id, y_id, x_id, a_id) = (1, 2, 3, 4);
        let params = vec![
            make_expression(z_id, "z", leaf(y_id) - leaf(a_id)),
            make_expression(y_id, "y", leaf(x_id) * lit(2.0)),
            make_expression(x_id, "x", leaf(a_id) + lit(1.0)),
            make_param(a_id, ParameterKind::PerStage { values: a.to_vec() }),
        ];

        let table = build_block_table(&params, &[1, 1, 1]).unwrap();

        for (t, &a_t) in a.iter().enumerate() {
            let x = a_t + 1.0;
            let y = x * 2.0;
            assert_eq!(
                table.get(EntityId(x_id), t, 0).to_bits(),
                x.to_bits(),
                "x at stage {t}"
            );
            assert_eq!(
                table.get(EntityId(y_id), t, 0).to_bits(),
                y.to_bits(),
                "y at stage {t}"
            );
            assert_eq!(
                table.get(EntityId(z_id), t, 0).to_bits(),
                (y - a_t).to_bits(),
                "z at stage {t}"
            );
        }
    }

    #[test]
    fn expression_reading_the_same_expression_twice_resolves() {
        let params = vec![
            make_expression(1, "square", leaf(2) * leaf(2)),
            make_expression(2, "shifted", leaf(3) + lit(1.0)),
            make_param(3, ParameterKind::Constant { value: 2.0 }),
        ];

        let table = build_block_table(&params, &[1]).unwrap();

        assert_eq!(table.get(EntityId(1), 0, 0).to_bits(), 9.0f64.to_bits());
    }

    #[test]
    fn expression_division_by_a_zero_parameter_is_non_finite() {
        let params = vec![
            make_expression(3, "e", leaf(1) / leaf(2)),
            make_param(1, ParameterKind::Constant { value: 5.0 }),
            make_param(
                2,
                ParameterKind::PerStage {
                    values: vec![1.0, 0.0, 2.0],
                },
            ),
        ];

        let err = build_block_table(&params, &[1, 1, 1]).unwrap_err();

        assert!(
            matches!(
                err,
                ResolvedParametersError::NonFiniteExpression { ref name, stage: 1, block: 0, value }
                    if name == "e" && value.is_infinite()
            ),
            "{err:?}"
        );
        assert!(
            err.to_string()
                .contains("resolves to the non-finite value inf at stage 1, block 0"),
            "{err}"
        );

        let (_, ec, overrides, _, _) = make_setup_inputs(3);
        let offset_stage_ids = [StageId(10), StageId(11), StageId(12)];
        let err = build_resolved_parameters(
            &params,
            &ec,
            &overrides,
            &hydro_sources(&[]),
            &[0, 0, 0],
            &offset_stage_ids,
            &[1, 1, 1],
            1_000_000.0,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ResolvedParametersError::NonFiniteExpression { stage: 11, .. }
            ),
            "the error carries the domain stage id, not the position: {err:?}"
        );
    }

    #[test]
    fn expression_non_finite_error_names_the_smallest_failing_id() {
        let params = vec![
            make_expression(2, "later", leaf(9) / lit(0.0)),
            make_expression(1, "earlier", leaf(9) / lit(0.0)),
            make_param(9, ParameterKind::Constant { value: 1.0 }),
        ];

        let err = build_block_table(&params, &[1]).unwrap_err();

        assert!(
            matches!(
                err,
                ResolvedParametersError::NonFiniteExpression { ref name, .. } if name == "earlier"
            ),
            "{err:?}"
        );
    }

    #[test]
    fn expression_reading_an_undeclared_parameter_is_an_error() {
        let params = vec![
            make_expression(5, "high", leaf(2) + leaf(99)),
            make_expression(3, "low", leaf(98) + leaf(99)),
            make_expression(1, "loop", leaf(1) + lit(1.0)),
            make_param(2, ParameterKind::Constant { value: 1.0 }),
        ];

        let err = build_block_table(&params, &[1]).unwrap_err();

        assert_eq!(
            err,
            ResolvedParametersError::UnknownExpressionLeaf {
                name: "low".to_string(),
                id: EntityId(98),
            },
            "the smallest-id offender, its first unknown leaf, and ahead of any cycle"
        );
    }

    #[test]
    fn expression_self_reference_is_a_cycle() {
        let params = vec![make_expression(1, "e", leaf(1) + lit(1.0))];

        let err = build_block_table(&params, &[1]).unwrap_err();

        assert_eq!(
            err,
            ResolvedParametersError::ExpressionCycle {
                names: vec!["e".to_string()],
            }
        );
        assert_eq!(
            err.to_string(),
            "expression parameters form or depend on a reference cycle: 'e'"
        );
    }

    #[test]
    fn expression_two_cycle_reports_both_names_in_id_order() {
        let params = vec![
            make_expression(2, "q", leaf(1)),
            make_expression(1, "p", leaf(2)),
        ];

        let err = build_block_table(&params, &[1]).unwrap_err();

        assert_eq!(
            err,
            ResolvedParametersError::ExpressionCycle {
                names: vec!["p".to_string(), "q".to_string()],
            }
        );
        assert_eq!(
            err.to_string(),
            "expression parameters form or depend on a reference cycle: 'p', 'q'"
        );
    }

    #[test]
    fn expression_cycle_residue_includes_its_dependents() {
        let params = vec![
            make_expression(2, "q", leaf(1)),
            make_expression(0, "r", leaf(1) * lit(2.0)),
            make_expression(1, "p", leaf(2)),
            make_expression(4, "fine", leaf(5) + lit(1.0)),
            make_param(5, ParameterKind::Constant { value: 1.0 }),
        ];

        let err = build_block_table(&params, &[1]).unwrap_err();

        assert_eq!(
            err,
            ResolvedParametersError::ExpressionCycle {
                names: vec!["r".to_string(), "p".to_string(), "q".to_string()],
            }
        );
    }

    // -------------------------------------------------------------------------
    // MaxStoredEnergy: per-stage oracle on integrated_accumulated_productivity,
    // physical-bounds source, and declaration-order invariance.
    // -------------------------------------------------------------------------

    #[test]
    fn max_stored_energy_matches_oracle_on_integrated_accumulated_grid() {
        let n_stages = 4;
        let (hydros, energy_conversion, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::MaxStoredEnergy {
                    hydro_id: EntityId(1),
                },
            },
        )];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        let physical_range = hydros[1].max_storage_hm3 - hydros[1].min_storage_hm3;
        for t in 0..n_stages {
            let expected =
                energy_conversion.integrated_accumulated_productivity(1, t) * physical_range;
            assert_eq!(
                table.get(EntityId(0), t, 0).to_bits(),
                expected.to_bits(),
                "stage {t}: MaxStoredEnergy must equal \
                 integrated_accumulated_productivity * (V_hi - V_lo)"
            );
        }

        // The resolved value still varies across stages here — driven entirely by
        // the integrated_accumulated_productivity grid; the physical range factor
        // (hydro.{min,max}_storage_hm3) is stage-invariant.
        assert_ne!(
            table.get(EntityId(0), 0, 0).to_bits(),
            table.get(EntityId(0), n_stages - 1, 0).to_bits(),
            "MaxStoredEnergy must vary across stages when the integrated productivity grid varies"
        );
    }

    /// `MaxStoredEnergy` reads the hydro entity's own `[min, max]_storage_hm3` —
    /// stage-invariant by construction. Pinning `integrated_accumulated_productivity`
    /// stage-invariant too isolates the range factor: a stage-varying resolved value
    /// here could only come from reading something other than the entity fields.
    #[test]
    fn max_stored_energy_reads_physical_bounds_not_operative_hydro_fields() {
        let n_stages = 3;
        let (hydros, base_ec, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        let integrated_accumulated: Vec<Vec<f64>> =
            (0..hydros.len()).map(|_| vec![2.0; n_stages]).collect();
        let integrated_equivalent = integrated_accumulated.clone();
        let energy_conversion =
            base_ec.with_integrated(integrated_equivalent, integrated_accumulated);

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::MaxStoredEnergy {
                    hydro_id: EntityId(0),
                },
            },
        )];

        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        let expected = 2.0 * (hydros[0].max_storage_hm3 - hydros[0].min_storage_hm3);
        for t in 0..n_stages {
            assert_eq!(
                table.get(EntityId(0), t, 0).to_bits(),
                expected.to_bits(),
                "stage {t}: MaxStoredEnergy must read hydro.{{min,max}}_storage_hm3"
            );
        }
    }

    #[test]
    fn max_stored_energy_is_invariant_to_hydro_declaration_order() {
        let n_stages = 3;
        let stage_to_season = vec![0i32; n_stages];
        let stage_ids = stage_ids_0_based(n_stages);
        let override_table = HydroEnergyProductivityOverride::default();

        // Every input is keyed by hydro ENTITY id, never by position: an
        // indexing bug that conflates the two surfaces as a mismatch between
        // the two orderings built below.
        let integrated_for = |id: i32, t: usize| 10.0 + f64::from(id) + t as f64 * 0.3;
        let min_storage_for = |id: i32| 5.0 * f64::from(id);
        let max_storage_for = |id: i32| 100.0 * f64::from(id) + 50.0;

        let build_for_order = |order: &[i32]| -> (Vec<Hydro>, EnergyConversionSet) {
            let hydros: Vec<Hydro> = order
                .iter()
                .map(|&id| make_hydro(id, min_storage_for(id), max_storage_for(id), Some(0.0085)))
                .collect();
            let n_hydros = hydros.len();

            let zero_conversion = EnergyConversion {
                equivalent_productivity_mw_per_m3s: 0.0,
                reference_volume_hm3: 0.0,
                reference_outflow_m3s: 0.0,
            };
            let per_hydro_stage = vec![vec![zero_conversion; n_stages]; n_hydros];
            let accumulated = vec![vec![0.0; n_stages]; n_hydros];
            let integrated_equivalent = vec![vec![0.0; n_stages]; n_hydros];
            let integrated_accumulated: Vec<Vec<f64>> = order
                .iter()
                .map(|&id| (0..n_stages).map(|t| integrated_for(id, t)).collect())
                .collect();
            let energy_conversion =
                EnergyConversionSet::new(per_hydro_stage, accumulated, &hydros, n_stages)
                    .with_integrated(integrated_equivalent, integrated_accumulated);

            (hydros, energy_conversion)
        };

        let order_abc = [1_i32, 2, 3];
        let order_cab = [3_i32, 1, 2];

        let (hydros_abc, ec_abc) = build_for_order(&order_abc);
        let (hydros_cab, ec_cab) = build_for_order(&order_cab);

        // Same parameters — referencing hydro identity, not position — resolved
        // against each self-consistent (hydros, energy_conversion) pair.
        let params: Vec<ScalarParameter> = order_abc
            .iter()
            .enumerate()
            .map(|(slot, &id)| {
                make_param(
                    i32::try_from(slot).unwrap(),
                    ParameterKind::Computed {
                        computed_spec: ComputedParameter::MaxStoredEnergy {
                            hydro_id: EntityId(id),
                        },
                    },
                )
            })
            .collect();

        let table_abc = build_resolved_parameters(
            &params,
            &ec_abc,
            &override_table,
            &hydro_sources(&hydros_abc),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();
        let table_cab = build_resolved_parameters(
            &params,
            &ec_cab,
            &override_table,
            &hydro_sources(&hydros_cab),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        for (slot, &id) in order_abc.iter().enumerate() {
            let param_id = EntityId(i32::try_from(slot).unwrap());
            for t in 0..n_stages {
                let a = table_abc.get(param_id, t, 0);
                let b = table_cab.get(param_id, t, 0);
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "hydro_id={id}, stage={t}: MaxStoredEnergy must not depend on hydro \
                     declaration order"
                );
                let expected = integrated_for(id, t) * (max_storage_for(id) - min_storage_for(id));
                assert_eq!(
                    a.to_bits(),
                    expected.to_bits(),
                    "hydro_id={id}, stage={t}: resolved value must match the entity-keyed oracle"
                );
            }
        }
    }

    /// On a hydro with a genuine `[V_lo, V_hi]` range whose integrated grid differs
    /// from the reference-point grid, dividing `pct * MaxStoredEnergy` by that
    /// hydro's integrated cascade productivity leaves `pct * (V_hi - V_lo)`, a pure
    /// volume quantity.
    #[test]
    fn normalized_max_stored_energy_bound_cancels_the_grid_on_a_real_range() {
        let n_stages = 1;
        let t = 0;
        let (hydros, base_ec, override_table, stage_to_season, stage_ids) =
            make_setup_inputs(n_stages);

        // Distinct from the reference-point grid, so the real-range precondition
        // below is genuinely exercised, not a collapsed-range triviality.
        let int_rho = 0.625_f64;
        let integrated_equivalent = vec![vec![int_rho; n_stages]; hydros.len()];
        let integrated_accumulated = integrated_equivalent.clone();
        let energy_conversion =
            base_ec.with_integrated(integrated_equivalent, integrated_accumulated);

        let rho_acum = energy_conversion.accumulated_productivity(0, t);
        assert_ne!(
            int_rho.to_bits(),
            rho_acum.to_bits(),
            "fixture must exercise a real range, not the collapsed-range triviality"
        );

        let params = vec![make_param(
            0,
            ParameterKind::Computed {
                computed_spec: ComputedParameter::MaxStoredEnergy {
                    hydro_id: EntityId(0),
                },
            },
        )];
        let table = build_resolved_parameters(
            &params,
            &energy_conversion,
            &override_table,
            &hydro_sources(&hydros),
            &stage_to_season,
            &stage_ids,
            &one_block_per_stage(n_stages),
            1_000_000.0,
        )
        .unwrap();

        let v_lo = hydros[0].min_storage_hm3;
        let v_hi = hydros[0].max_storage_hm3;
        let pct = 0.25_f64;
        let expected = pct * (v_hi - v_lo);
        let rel_tol = 1e-9 * expected.abs().max(1.0);

        let max_stored_energy = table.get(EntityId(0), t, 0);
        let normalized_integrated = pct * max_stored_energy / int_rho;
        assert!(
            (normalized_integrated - expected).abs() <= rel_tol,
            "normalized bound on the integrated grid: got {normalized_integrated}, expected {expected}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod load_computed_tests {
    use novomodelo_core::scenario::{LoadModel, LoadSeriesRow, SamplingScheme};
    use novomodelo_core::test_support::{LoadSpec, make_load};
    use novomodelo_core::{
        Block, ComputedParameter, EntityId, ParameterKind, ResolvedLoadFactors, ScalarParameter,
        StageId, System, SystemBuilder,
    };
    use novomodelo_stochastic::effective_load_moments;

    use super::{
        ComputedSources, ResolvedParameters, ResolvedParametersError, build_resolved_parameters,
    };
    use crate::energy_conversion::{EnergyConversionSet, HydroEnergyProductivityOverride};
    use crate::test_support::builders::{self, BusSpec, StageSpec};

    const N_BLOCKS: usize = 2;

    /// Two stages of two blocks over `bus_ids` and `(load id, bus id)` loads.
    fn deck(bus_ids: &[i32], loads: &[(i32, i32)]) -> SystemBuilder {
        let blocks = || {
            (0..N_BLOCKS)
                .map(|index| Block {
                    index,
                    name: format!("B{index}"),
                    duration_hours: 372.0,
                })
                .collect()
        };
        let stage = |index: usize, month: u32| {
            builders::make_stage(
                index,
                StageSpec {
                    start_date: crate::test_support::ymd(2024, month, 1),
                    end_date: crate::test_support::ymd(2024, month + 1, 1),
                    blocks: blocks(),
                    ..StageSpec::default()
                },
            )
        };
        SystemBuilder::new()
            .buses(
                bus_ids
                    .iter()
                    .map(|&id| builders::make_bus(EntityId(id), BusSpec::default()))
                    .collect(),
            )
            .loads(
                loads
                    .iter()
                    .map(|&(id, bus_id)| {
                        make_load(LoadSpec {
                            id,
                            name: format!("L{id}"),
                            bus_id,
                        })
                    })
                    .collect(),
            )
            .stages(vec![stage(0, 1), stage(1, 2)])
    }

    fn series(load_id: i32, stage_values: [f64; 2]) -> Vec<LoadSeriesRow> {
        stage_values
            .into_iter()
            .enumerate()
            .map(|(stage_id, value_mw)| LoadSeriesRow {
                load_id: EntityId(load_id),
                stage_id: i32::try_from(stage_id).unwrap(),
                value_mw,
            })
            .collect()
    }

    fn computed(id: i32, computed_spec: ComputedParameter) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: format!("param_{id}"),
            kind: ParameterKind::Computed { computed_spec },
        }
    }

    fn resolve(
        system: &System,
        parameters: &[ScalarParameter],
    ) -> Result<ResolvedParameters, ResolvedParametersError> {
        let load_centers = effective_load_moments(system, SamplingScheme::InSample);
        let sources = ComputedSources {
            hydros: &[],
            buses: system.buses(),
            loads: system.loads(),
            load_centers: &load_centers,
        };
        build_resolved_parameters(
            parameters,
            &EnergyConversionSet::new(vec![], vec![], &[], 2),
            &HydroEnergyProductivityOverride::default(),
            &sources,
            &[0, 0],
            &[StageId(0), StageId(1)],
            &[N_BLOCKS, N_BLOCKS],
            1_000_000.0,
        )
    }

    fn cells() -> impl Iterator<Item = (usize, usize)> {
        (0..2).flat_map(|stage| (0..N_BLOCKS).map(move |block| (stage, block)))
    }

    #[test]
    fn a_load_mean_reads_the_effective_center_per_block() {
        let mut factors = ResolvedLoadFactors::new(1, 2, N_BLOCKS);
        for (stage, block, factor) in [(0, 0, 0.5), (0, 1, 1.5), (1, 0, 0.75), (1, 1, 2.0)] {
            factors.set(0, stage, block, factor);
        }
        let system = deck(&[1, 2], &[(7, 2)])
            .load_series(series(7, [100.0, 120.0]))
            .resolved_load_factors(factors)
            .build()
            .unwrap();
        let load_centers = effective_load_moments(&system, SamplingScheme::InSample);

        let table = resolve(
            &system,
            &[computed(
                0,
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(7),
                },
            )],
        )
        .unwrap();

        for (stage, block) in cells() {
            let got = table.get(EntityId(0), stage, block);
            assert_eq!(
                got.to_bits(),
                load_centers.center(0, stage, block).to_bits()
            );
            assert_ne!(got.to_bits(), 0.0_f64.to_bits());
        }
        assert_eq!(
            table.get(EntityId(0), 1, 1).to_bits(),
            (120.0_f64 * 2.0).to_bits()
        );
        assert!(table.is_block_varying(EntityId(0)));
    }

    #[test]
    fn a_load_mean_of_a_stochastic_load_is_its_center() {
        let mut factors = ResolvedLoadFactors::new(1, 2, N_BLOCKS);
        factors.set(0, 0, 1, 0.25);
        let system = deck(&[1], &[(3, 1)])
            .load_models(
                (0..2)
                    .map(|stage_id| LoadModel {
                        load_id: EntityId(3),
                        stage_id,
                        mean_mw: 50.0,
                        std_mw: 5.0,
                    })
                    .collect(),
            )
            .resolved_load_factors(factors)
            .build()
            .unwrap();
        assert_eq!(
            system.load_noise_member_ids(SamplingScheme::InSample),
            [EntityId(3)]
        );

        let table = resolve(
            &system,
            &[computed(
                0,
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(3),
                },
            )],
        )
        .unwrap();

        assert_eq!(table.get(EntityId(0), 0, 0).to_bits(), 50.0_f64.to_bits());
        assert_eq!(
            table.get(EntityId(0), 0, 1).to_bits(),
            (50.0_f64 * 0.25).to_bits()
        );
        assert_eq!(table.get(EntityId(0), 1, 1).to_bits(), 50.0_f64.to_bits());
    }

    #[test]
    fn a_bus_load_mean_has_the_bits_of_the_template_load_of_a_deterministic_bus() {
        let system = deck(&[1, 2], &[(4, 2), (9, 2)])
            .load_series(
                [series(4, [-0.0, 0.1]), series(9, [-0.0, 0.2])]
                    .into_iter()
                    .flatten()
                    .collect(),
            )
            .build()
            .unwrap();

        let table = resolve(
            &system,
            &[computed(
                0,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(2),
                },
            )],
        )
        .unwrap();

        for block in 0..N_BLOCKS {
            assert_eq!(
                table.get(EntityId(0), 0, block).to_bits(),
                (-0.0_f64).to_bits()
            );
            assert_eq!(
                table.get(EntityId(0), 1, block).to_bits(),
                (0.1_f64 + 0.2).to_bits()
            );
        }
    }

    #[test]
    fn a_system_load_mean_is_the_sum_of_bus_means_in_bus_id_order() {
        let (c1, c2, c3) = (1.0_f64, 1.0_f64, 1e16_f64);
        let in_bus_id_order = (c3 + c2) + c1;
        let in_load_id_order = (c1 + c2) + c3;
        assert_ne!(in_bus_id_order.to_bits(), in_load_id_order.to_bits());
        let system = deck(&[1, 2, 3], &[(1, 3), (2, 2), (3, 1)])
            .load_series(
                [
                    series(1, [c1, c1]),
                    series(2, [c2, c2]),
                    series(3, [c3, c3]),
                ]
                .into_iter()
                .flatten()
                .collect(),
            )
            .build()
            .unwrap();

        let table = resolve(&system, &[computed(0, ComputedParameter::SystemLoadMeanMw)]).unwrap();

        for (stage, block) in cells() {
            assert_eq!(
                table.get(EntityId(0), stage, block).to_bits(),
                in_bus_id_order.to_bits()
            );
        }
    }

    #[test]
    fn a_system_load_mean_has_the_bits_of_the_fold_of_the_bus_means() {
        let mut factors = ResolvedLoadFactors::new(4, 2, N_BLOCKS);
        for (load_idx, stage, block, factor) in [(0, 0, 1, 0.1), (1, 1, 0, 0.3), (3, 1, 1, 0.7)] {
            factors.set(load_idx, stage, block, factor);
        }
        let system = deck(&[1, 2, 3], &[(10, 3), (20, 1), (30, 3), (40, 2)])
            .load_series(
                [
                    series(10, [0.1, 1e15]),
                    series(20, [1e16, 0.3]),
                    series(30, [0.7, 1.0]),
                    series(40, [1.0, 0.2]),
                ]
                .into_iter()
                .flatten()
                .collect(),
            )
            .resolved_load_factors(factors)
            .build()
            .unwrap();
        let parameters = [
            computed(
                1,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(1),
                },
            ),
            computed(
                2,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(2),
                },
            ),
            computed(
                3,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(3),
                },
            ),
            computed(9, ComputedParameter::SystemLoadMeanMw),
        ];

        let table = resolve(&system, &parameters).unwrap();

        for (stage, block) in cells() {
            let folded = [1, 2, 3]
                .into_iter()
                .map(|bus| table.get(EntityId(bus), stage, block))
                .reduce(|acc, bus_mean| acc + bus_mean)
                .unwrap();
            assert_eq!(
                table.get(EntityId(9), stage, block).to_bits(),
                folded.to_bits()
            );
        }
    }

    #[test]
    fn a_bus_without_loads_has_a_zero_mean_and_still_folds_into_the_system() {
        let system = deck(&[1, 2], &[(5, 2)])
            .load_series(series(5, [-0.0, -0.0]))
            .build()
            .unwrap();
        let parameters = [
            computed(
                1,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(1),
                },
            ),
            computed(
                2,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(2),
                },
            ),
            computed(9, ComputedParameter::SystemLoadMeanMw),
        ];

        let table = resolve(&system, &parameters).unwrap();

        for (stage, block) in cells() {
            assert_eq!(
                table.get(EntityId(1), stage, block).to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(
                table.get(EntityId(2), stage, block).to_bits(),
                (-0.0_f64).to_bits()
            );
            assert_eq!(
                table.get(EntityId(9), stage, block).to_bits(),
                (0.0_f64 + -0.0).to_bits()
            );
        }
    }

    #[test]
    fn a_load_mean_of_an_unknown_load_is_rejected() {
        let system = deck(&[1], &[(3, 1)]).build().unwrap();

        let result = resolve(
            &system,
            &[computed(
                0,
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(99),
                },
            )],
        );

        assert!(matches!(
            result,
            Err(ResolvedParametersError::UnknownLoad {
                load_id: EntityId(99),
                ..
            })
        ));
    }

    #[test]
    fn a_bus_load_mean_of_an_unknown_bus_is_rejected() {
        let system = deck(&[1], &[(3, 1)]).build().unwrap();

        let result = resolve(
            &system,
            &[computed(
                0,
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(99),
                },
            )],
        );

        assert!(matches!(
            result,
            Err(ResolvedParametersError::UnknownBus {
                bus_id: EntityId(99),
                ..
            })
        ));
    }
}
