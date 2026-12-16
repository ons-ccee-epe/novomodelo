//! Scalar parameter types for user-defined and computed coefficients.
//!
//! This module defines the in-memory representation of scalar parameters that
//! users or the system can attach to entities and reference from constraint
//! expressions. A [`ScalarParameter`] bundles a unique identifier, a human-readable
//! name, and a [`ParameterKind`] that describes how the numeric value is
//! determined at solve time.
//!
//! The parameter system is deliberately stratified:
//!
//! - **Resolution** (mapping kinds to concrete `f64` values) belongs to a
//!   dedicated resolver layer in the solver crate.
//! - **Loading** (reading the JSON file, validating IDs and lengths) belongs to
//!   the I/O layer.
//! - **Consumption** (substituting resolved values into LP rows) belongs to the
//!   LP builder in the solver crate.
//!
//! This module defines the structural types and the walk over the parameters
//! they reference — it contains no I/O, no resolution logic, and no LP wiring.

use std::collections::{BTreeSet, HashMap};

use crate::{EntityId, ScalarExpr};

#[cfg(feature = "serde")]
use serde::Deserializer;

/// A quantity computed from system data: a hydro plant (`hydro_id`), a load
/// (`load_id`), a bus (`bus_id`) or the whole system.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{ComputedParameter, EntityId};
///
/// let param = ComputedParameter::EquivalentProductivity {
///     hydro_id: EntityId(1),
/// };
///
/// // ComputedParameter is Copy:
/// let copy = param;
/// assert_eq!(param, copy);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(tag = "tag", rename_all = "snake_case"))]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "schema",
    schemars(
        description = "A quantity computed from system data: a hydro plant (`hydro_id`), a load (`load_id`), a bus (`bus_id`) or the whole system."
    )
)]
pub enum ComputedParameter {
    /// Equivalent productivity coefficient (`ρ_eq`).
    EquivalentProductivity {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Accumulated productivity coefficient (`ρ_acum`).
    AccumulatedProductivity {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Reference reservoir volume (`V_ref`).
    ReferenceVolume {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Reference turbine flow (`q_ref`).
    ReferenceTurbine {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Minimum operational storage (`V_min`).
    MinStorage {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Maximum operational storage (`V_max`).
    MaxStorage {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Specific productivity (`ρ_esp`).
    SpecificProductivity {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Equivalent productivity evaluated as the mean over the plant's storage
    /// range rather than at the reference volume (own scope).
    IntegratedEquivalentProductivity {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Accumulated productivity evaluated as the mean over the plant's storage
    /// range rather than at the reference volume (cascade scope).
    IntegratedAccumulatedProductivity {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// Maximum stored energy: `integrated_accumulated_productivity * (V_hi -
    /// V_lo)` over the hydro plant's physical storage range (stage-invariant).
    /// Unit is productivity `[MW/(m3/s)]` times volume `[hm3]` — the same unit
    /// as a productivity-times-storage-volume constraint term, not `MWh`
    /// (`max_stored_energy_mwh` is the `MWh` form).
    MaxStoredEnergy {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// `integrated_accumulated_productivity` in `[MWh/hm3]` (times `10⁶/3600`):
    /// times a useful volume `[hm3]` it gives stored energy `[MWh]` (cascade scope).
    IntegratedAccumulatedProductivityMwhPerHm3 {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// `max_stored_energy` in `[MWh]` (times `10⁶/3600`): the energy stored over
    /// the plant's physical storage range, valued with the cascade's productivity.
    MaxStoredEnergyMwh {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// `integrated_equivalent_productivity` in `[MWh/hm3]` (times `10⁶/3600`):
    /// times a useful volume `[hm3]` it gives the plant's own stored energy
    /// `[MWh]`, without the cascade below it.
    IntegratedEquivalentProductivityMwhPerHm3 {
        /// Hydro plant identifier.
        hydro_id: EntityId,
    },
    /// The effective center of a load in MW: the series value, or the model mean,
    /// times the block factor. One value per block, with no draw.
    LoadMeanMw {
        /// Load identifier.
        load_id: EntityId,
    },
    /// The sum of the effective centers of the loads served at a bus in MW, in
    /// ascending `load_id`; `0.0` for a bus with no load. One value per block, with
    /// no draw.
    BusLoadMeanMw {
        /// Bus identifier.
        bus_id: EntityId,
    },
    /// The system total of the effective load centers in MW: the fold, in ascending
    /// `bus_id`, of the per-bus sums of every declared bus. One value per block, with no
    /// draw.
    SystemLoadMeanMw,
}

impl ComputedParameter {
    /// The hydro plant the quantity belongs to; `None` for a load, bus or system quantity.
    #[must_use]
    pub const fn hydro_id(self) -> Option<EntityId> {
        match self {
            Self::EquivalentProductivity { hydro_id }
            | Self::AccumulatedProductivity { hydro_id }
            | Self::ReferenceVolume { hydro_id }
            | Self::ReferenceTurbine { hydro_id }
            | Self::MinStorage { hydro_id }
            | Self::MaxStorage { hydro_id }
            | Self::SpecificProductivity { hydro_id }
            | Self::IntegratedEquivalentProductivity { hydro_id }
            | Self::IntegratedAccumulatedProductivity { hydro_id }
            | Self::MaxStoredEnergy { hydro_id }
            | Self::IntegratedAccumulatedProductivityMwhPerHm3 { hydro_id }
            | Self::MaxStoredEnergyMwh { hydro_id }
            | Self::IntegratedEquivalentProductivityMwhPerHm3 { hydro_id } => Some(hydro_id),
            Self::LoadMeanMw { .. } | Self::BusLoadMeanMw { .. } | Self::SystemLoadMeanMw => None,
        }
    }
}

/// How the numeric value of a [`ScalarParameter`] is determined at solve time.
///
/// The variants cover the full range from compile-time constants to values
/// computed from physical plant data, plus a `(stage, block)`-indexed table:
///
/// - [`Constant`](ParameterKind::Constant) — one value for all stages.
/// - [`PerStage`](ParameterKind::PerStage) — one value per study stage;
///   the resolver validates `len() == n_stages`.
/// - [`Seasonal`](ParameterKind::Seasonal) — one value per season, keyed by
///   `season_id` (`i32`). Use [`ParameterKind::new_seasonal`] to construct
///   this variant with the sort-and-dedup invariant enforced.
/// - [`Computed`](ParameterKind::Computed) — derived by the resolver from
///   hydro geometry data; no explicit user value is required.
/// - [`PerStageBlock`](ParameterKind::PerStageBlock) — one value per
///   `(stage_id, block_id)` pair, keys unique and stored sorted.
/// - [`Expression`](ParameterKind::Expression) — a program over other scalar
///   parameters, resolved after them in dependency order.
///
/// # JSON schema
///
/// Serialization uses an internally-tagged JSON form. Each variant produces a
/// `"kind"` discriminant field alongside its payload fields:
///
/// ```
/// # #[cfg(feature = "serde")] {
/// use novomodelo_core::{ComputedParameter, EntityId, ParameterKind, ScalarExpr};
///
/// // {"kind":"constant","value":3.6}
/// let c = ParameterKind::Constant { value: 3.6 };
/// assert_eq!(
///     serde_json::to_string(&c).unwrap(),
///     r#"{"kind":"constant","value":3.6}"#
/// );
///
/// // {"kind":"per_stage","values":[[0,1.0],[1,1.1],[2,0.9]]}
/// let ps = ParameterKind::PerStage { values: vec![1.0, 1.1, 0.9] };
/// assert_eq!(
///     serde_json::to_string(&ps).unwrap(),
///     r#"{"kind":"per_stage","values":[[0,1.0],[1,1.1],[2,0.9]]}"#
/// );
///
/// // {"kind":"seasonal","values":[[1,0.5],[2,1.5]]}
/// let s = ParameterKind::Seasonal { values: vec![(1, 0.5), (2, 1.5)] };
/// assert_eq!(
///     serde_json::to_string(&s).unwrap(),
///     r#"{"kind":"seasonal","values":[[1,0.5],[2,1.5]]}"#
/// );
///
/// // {"kind":"computed","computed_spec":{"tag":"equivalent_productivity","hydro_id":7}}
/// let comp = ParameterKind::Computed {
///     computed_spec: ComputedParameter::EquivalentProductivity { hydro_id: EntityId(7) },
/// };
/// assert_eq!(
///     serde_json::to_string(&comp).unwrap(),
///     r#"{"kind":"computed","computed_spec":{"tag":"equivalent_productivity","hydro_id":7}}"#
/// );
///
/// // {"kind":"per_stage_block","values":[[0,0,1.0],[0,1,2.0]]}
/// let psb = ParameterKind::PerStageBlock { values: vec![(0, 0, 1.0), (0, 1, 2.0)] };
/// assert_eq!(
///     serde_json::to_string(&psb).unwrap(),
///     r#"{"kind":"per_stage_block","values":[[0,0,1.0],[0,1,2.0]]}"#
/// );
///
/// // {"kind":"expression","expression":[{"param":1},{"param":2},"mul"]}
/// let expr = ParameterKind::Expression {
///     expression: ScalarExpr::param(EntityId(1)) * ScalarExpr::param(EntityId(2)),
/// };
/// assert_eq!(
///     serde_json::to_string(&expr).unwrap(),
///     r#"{"kind":"expression","expression":[{"param":1},{"param":2},"mul"]}"#
/// );
/// # }
/// ```
///
/// Every variant round-trips through `serde_json::from_str` back to the same
/// in-memory value, provided every number in it is finite: `serde_json` writes
/// `NaN` and the infinities as `null`, which does not deserialize.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{ComputedParameter, EntityId, ParameterKind};
///
/// let constant = ParameterKind::Constant { value: 3.6 };
/// let per_stage = ParameterKind::PerStage { values: vec![1.0, 2.0, 3.0] };
/// let seasonal = ParameterKind::new_seasonal(vec![(2, 1.5), (1, 0.5)]);
/// let computed = ParameterKind::Computed {
///     computed_spec: ComputedParameter::EquivalentProductivity {
///         hydro_id: EntityId(1),
///     },
/// };
///
/// // Seasonal entries are sorted ascending by season_id:
/// assert_eq!(
///     seasonal,
///     ParameterKind::Seasonal { values: vec![(1, 0.5), (2, 1.5)] }
/// );
/// ```
// Deserialize is manual, not derived — see the impl below for why.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(into = "ParameterKindJson"))]
pub enum ParameterKind {
    /// A single scalar value applied to every stage.
    Constant {
        /// The scalar value for all stages.
        value: f64,
    },
    /// One scalar value per study stage; length must equal `n_stages`.
    PerStage {
        /// Dense array of values indexed by stage (0-based).
        values: Vec<f64>,
    },
    /// One scalar value per season, keyed by `season_id` (`i32`).
    ///
    /// Entries are stored sorted ascending by `season_id` with unique keys.
    /// Construct via [`ParameterKind::new_seasonal`] to enforce this invariant,
    /// or supply a pre-sorted, deduplicated vector directly.
    Seasonal {
        /// Sorted, deduplicated `(season_id, value)` pairs.
        values: Vec<(i32, f64)>,
    },
    /// A value derived from physical plant data by the resolver.
    Computed {
        /// The computed quantity specification.
        computed_spec: ComputedParameter,
    },
    /// One scalar value per `(stage_id, block_id)` pair.
    ///
    /// Entries are stored sorted ascending by `(stage_id, block_id)` with unique
    /// keys. A flat triple list is used rather than a nested `[stage][block]`
    /// array because block counts vary per stage, so no rectangular array
    /// expresses every study.
    PerStageBlock {
        /// Sorted, unique-keyed `(stage_id, block_id, value)` triples.
        values: Vec<(i32, i32, f64)>,
    },
    /// A program over other scalar parameters, resolved after them.
    Expression {
        /// Postfix program whose leaves are the ids of the parameters it reads.
        expression: ScalarExpr,
    },
}

impl ParameterKind {
    /// Construct a [`ParameterKind::Seasonal`] from an unsorted, possibly
    /// duplicate list of `(season_id, value)` pairs.
    ///
    /// The constructor sorts the pairs ascending by `season_id` and removes
    /// duplicate keys, keeping the **first** occurrence of each key. Downstream
    /// loaders are responsible for reporting duplicate-key errors to the user;
    /// this constructor only guarantees the invariant that the internal
    /// `Vec<(i32, f64)>` is sorted and contains unique keys.
    ///
    /// # Examples
    ///
    /// ```
    /// use novomodelo_core::ParameterKind;
    ///
    /// // Duplicates: key 1 appears twice; first occurrence (0.5) is kept.
    /// let seasonal = ParameterKind::new_seasonal(vec![(3, 1.5), (1, 0.5), (1, 0.9), (2, 1.0)]);
    /// assert_eq!(
    ///     seasonal,
    ///     ParameterKind::Seasonal { values: vec![(1, 0.5), (2, 1.0), (3, 1.5)] }
    /// );
    /// ```
    #[must_use]
    pub fn new_seasonal(mut pairs: Vec<(i32, f64)>) -> Self {
        pairs.sort_by_key(|(k, _)| *k);
        pairs.dedup_by_key(|(k, _)| *k);
        Self::Seasonal { values: pairs }
    }
}

/// A named scalar parameter whose value is resolved before LP construction.
///
/// Parameters are identified by a unique [`EntityId`] and a human-readable
/// `name`. The `kind` field describes how the numeric value is determined at
/// solve time (see [`ParameterKind`]).
///
/// Parameters are loaded from the JSON case file by the I/O layer and resolved
/// to concrete `f64` values by the resolver before the LP builder consumes them.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{EntityId, ParameterKind, ScalarParameter};
///
/// let param = ScalarParameter {
///     id: EntityId(1),
///     name: "rho_eq_h1".to_string(),
///     kind: ParameterKind::Constant { value: 3.6 },
/// };
///
/// assert_eq!(param.id, EntityId(1));
/// assert_eq!(param.name, "rho_eq_h1");
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ScalarParameter {
    /// Unique parameter identifier.
    pub id: EntityId,
    /// Short name used in reports and log output.
    pub name: String,
    /// How the numeric value of this parameter is determined at solve time.
    pub kind: ParameterKind,
}

/// The ids reachable from `roots` through expression parameters, including the roots.
///
/// An id no parameter declares is kept as a leaf, and a reference cycle terminates.
#[must_use]
pub fn expand_expression_parameters(
    roots: impl IntoIterator<Item = EntityId>,
    parameters: &[ScalarParameter],
) -> BTreeSet<EntityId> {
    let expressions: HashMap<EntityId, &ScalarExpr> = parameters
        .iter()
        .filter_map(|p| match &p.kind {
            ParameterKind::Expression { expression } => Some((p.id, expression)),
            _ => None,
        })
        .collect();
    let mut pending: Vec<EntityId> = roots.into_iter().collect();
    let mut reached = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if reached.insert(id)
            && let Some(expression) = expressions.get(&id)
        {
            pending.extend(expression.params());
        }
    }
    reached
}

// Serde intermediate: `PerStage` is a dense `Vec<f64>` in memory but
// `[[stage_id, value], ...]` on the wire; the other variants are shape-identical.

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ParameterKindJson {
    Constant { value: f64 },
    PerStage { values: Vec<(i32, f64)> },
    Seasonal { values: Vec<(i32, f64)> },
    Computed { computed_spec: ComputedParameter },
    PerStageBlock { values: Vec<(i32, i32, f64)> },
    Expression { expression: ScalarExpr },
}

#[cfg(feature = "serde")]
impl From<ParameterKind> for ParameterKindJson {
    fn from(kind: ParameterKind) -> Self {
        match kind {
            ParameterKind::Constant { value } => ParameterKindJson::Constant { value },
            ParameterKind::PerStage { values } => ParameterKindJson::PerStage {
                values: values
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| {
                        // saturate rather than panic on the impossible >i32::MAX stage count
                        (i32::try_from(i).unwrap_or(i32::MAX), v)
                    })
                    .collect(),
            },
            ParameterKind::Seasonal { values } => ParameterKindJson::Seasonal { values },
            ParameterKind::Computed { computed_spec } => {
                ParameterKindJson::Computed { computed_spec }
            }
            ParameterKind::PerStageBlock { values } => ParameterKindJson::PerStageBlock { values },
            ParameterKind::Expression { expression } => {
                ParameterKindJson::Expression { expression }
            }
        }
    }
}

// Manual (not `#[serde(from = "ParameterKindJson")]`): infallible `From` cannot
// surface the PerStage contiguity/duplicate-key error this validation requires.

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for ParameterKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let json = ParameterKindJson::deserialize(deserializer)?;
        match json {
            ParameterKindJson::Constant { value } => Ok(ParameterKind::Constant { value }),
            ParameterKindJson::PerStage { mut values } => {
                values.sort_by_key(|(k, _)| *k);

                for window in values.windows(2) {
                    if window[0].0 == window[1].0 {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate stage_id {} in per_stage values",
                            window[0].0
                        )));
                    }
                }

                for (expected, (actual, _)) in values.iter().enumerate() {
                    let expected_i32 = i32::try_from(expected).unwrap_or(i32::MAX);
                    if *actual != expected_i32 {
                        return Err(serde::de::Error::custom(format!(
                            "per_stage values must have contiguous stage_ids starting at 0; \
                             expected stage_id {expected_i32} but got {actual}"
                        )));
                    }
                }

                let dense: Vec<f64> = values.into_iter().map(|(_, v)| v).collect();
                Ok(ParameterKind::PerStage { values: dense })
            }
            ParameterKindJson::Seasonal { values } => {
                // new_seasonal silently dedups; reject duplicate season_ids first.
                let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
                for &(season_id, _) in &values {
                    if !seen.insert(season_id) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate season_id {season_id} in seasonal values"
                        )));
                    }
                }
                Ok(ParameterKind::new_seasonal(values))
            }
            ParameterKindJson::Computed { computed_spec } => {
                Ok(ParameterKind::Computed { computed_spec })
            }
            ParameterKindJson::PerStageBlock { mut values } => {
                values.sort_by_key(|&(stage_id, block_id, _)| (stage_id, block_id));

                for window in values.windows(2) {
                    if window[0].0 == window[1].0 && window[0].1 == window[1].1 {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate (stage_id, block_id) pair ({}, {}) in per_stage_block values",
                            window[0].0, window[0].1
                        )));
                    }
                }

                Ok(ParameterKind::PerStageBlock { values })
            }
            ParameterKindJson::Expression { expression } => {
                Ok(ParameterKind::Expression { expression })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{
        ComputedParameter, EntityId, ParameterKind, ScalarExpr, ScalarParameter,
        expand_expression_parameters,
    };

    fn expression_param(id: i32, expression: ScalarExpr) -> ScalarParameter {
        ScalarParameter {
            id: EntityId(id),
            name: format!("e{id}"),
            kind: ParameterKind::Expression { expression },
        }
    }

    fn ids(values: &[i32]) -> BTreeSet<EntityId> {
        values.iter().copied().map(EntityId).collect()
    }

    fn expand(roots: &[i32], parameters: &[ScalarParameter]) -> BTreeSet<EntityId> {
        expand_expression_parameters(roots.iter().copied().map(EntityId), parameters)
    }

    #[test]
    fn expand_expression_parameters_includes_the_roots() {
        let parameters = [ScalarParameter {
            id: EntityId(1),
            name: "c".to_string(),
            kind: ParameterKind::Constant { value: 1.0 },
        }];
        assert_eq!(expand(&[1, 2], &parameters), ids(&[1, 2]));
    }

    #[test]
    fn expand_expression_parameters_follows_a_chain() {
        let parameters = [
            expression_param(3, ScalarExpr::param(EntityId(2)) * ScalarExpr::literal(2.0)),
            expression_param(2, ScalarExpr::param(EntityId(1)) + ScalarExpr::literal(1.0)),
        ];
        assert_eq!(expand(&[3], &parameters), ids(&[1, 2, 3]));
    }

    #[test]
    fn expand_expression_parameters_visits_a_diamond_once() {
        let parameters = [
            expression_param(
                4,
                ScalarExpr::param(EntityId(2)) + ScalarExpr::param(EntityId(3)),
            ),
            expression_param(2, ScalarExpr::param(EntityId(1))),
            expression_param(3, ScalarExpr::param(EntityId(1))),
        ];
        assert_eq!(expand(&[4], &parameters), ids(&[1, 2, 3, 4]));
    }

    #[test]
    fn expand_expression_parameters_terminates_on_a_cycle() {
        let parameters = [
            expression_param(1, ScalarExpr::param(EntityId(2))),
            expression_param(2, ScalarExpr::param(EntityId(1))),
        ];
        assert_eq!(expand(&[1], &parameters), ids(&[1, 2]));
    }

    #[test]
    fn expand_expression_parameters_keeps_an_undeclared_id() {
        let parameters = [expression_param(1, ScalarExpr::param(EntityId(9)))];
        assert_eq!(expand(&[1], &parameters), ids(&[1, 9]));
    }

    #[test]
    fn computed_parameter_variant_coverage_is_exhaustive() {
        let variants = [
            ComputedParameter::EquivalentProductivity {
                hydro_id: EntityId(1),
            },
            ComputedParameter::AccumulatedProductivity {
                hydro_id: EntityId(2),
            },
            ComputedParameter::ReferenceVolume {
                hydro_id: EntityId(3),
            },
            ComputedParameter::ReferenceTurbine {
                hydro_id: EntityId(4),
            },
            ComputedParameter::MinStorage {
                hydro_id: EntityId(5),
            },
            ComputedParameter::MaxStorage {
                hydro_id: EntityId(6),
            },
            ComputedParameter::SpecificProductivity {
                hydro_id: EntityId(7),
            },
            ComputedParameter::IntegratedEquivalentProductivity {
                hydro_id: EntityId(8),
            },
            ComputedParameter::IntegratedAccumulatedProductivity {
                hydro_id: EntityId(9),
            },
            ComputedParameter::MaxStoredEnergy {
                hydro_id: EntityId(10),
            },
            ComputedParameter::IntegratedAccumulatedProductivityMwhPerHm3 {
                hydro_id: EntityId(11),
            },
            ComputedParameter::MaxStoredEnergyMwh {
                hydro_id: EntityId(12),
            },
            ComputedParameter::IntegratedEquivalentProductivityMwhPerHm3 {
                hydro_id: EntityId(13),
            },
            ComputedParameter::LoadMeanMw {
                load_id: EntityId(14),
            },
            ComputedParameter::BusLoadMeanMw {
                bus_id: EntityId(15),
            },
            ComputedParameter::SystemLoadMeanMw,
        ];

        assert_eq!(
            variants.len(),
            16,
            "ComputedParameter must have exactly 16 variants"
        );

        // No `_` arm: adding a variant without updating here is a compile error.
        for variant in &variants {
            let _name = match variant {
                ComputedParameter::EquivalentProductivity { .. } => "EquivalentProductivity",
                ComputedParameter::AccumulatedProductivity { .. } => "AccumulatedProductivity",
                ComputedParameter::ReferenceVolume { .. } => "ReferenceVolume",
                ComputedParameter::ReferenceTurbine { .. } => "ReferenceTurbine",
                ComputedParameter::MinStorage { .. } => "MinStorage",
                ComputedParameter::MaxStorage { .. } => "MaxStorage",
                ComputedParameter::SpecificProductivity { .. } => "SpecificProductivity",
                ComputedParameter::IntegratedEquivalentProductivity { .. } => {
                    "IntegratedEquivalentProductivity"
                }
                ComputedParameter::IntegratedAccumulatedProductivity { .. } => {
                    "IntegratedAccumulatedProductivity"
                }
                ComputedParameter::MaxStoredEnergy { .. } => "MaxStoredEnergy",
                ComputedParameter::IntegratedAccumulatedProductivityMwhPerHm3 { .. } => {
                    "IntegratedAccumulatedProductivityMwhPerHm3"
                }
                ComputedParameter::MaxStoredEnergyMwh { .. } => "MaxStoredEnergyMwh",
                ComputedParameter::IntegratedEquivalentProductivityMwhPerHm3 { .. } => {
                    "IntegratedEquivalentProductivityMwhPerHm3"
                }
                ComputedParameter::LoadMeanMw { .. } => "LoadMeanMw",
                ComputedParameter::BusLoadMeanMw { .. } => "BusLoadMeanMw",
                ComputedParameter::SystemLoadMeanMw => "SystemLoadMeanMw",
            };
        }
    }

    #[test]
    fn parameter_kind_variant_coverage_is_exhaustive() {
        let variants = [
            ParameterKind::Constant { value: 1.0 },
            ParameterKind::PerStage {
                values: vec![1.0, 2.0],
            },
            ParameterKind::Seasonal {
                values: vec![(1, 0.5)],
            },
            ParameterKind::Computed {
                computed_spec: ComputedParameter::EquivalentProductivity {
                    hydro_id: EntityId(1),
                },
            },
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0)],
            },
            ParameterKind::Expression {
                expression: ScalarExpr::literal(1.0),
            },
        ];

        // No `_` arm: adding a variant without updating here is a compile error.
        for variant in &variants {
            let _name = match variant {
                ParameterKind::Constant { .. } => "Constant",
                ParameterKind::PerStage { .. } => "PerStage",
                ParameterKind::Seasonal { .. } => "Seasonal",
                ParameterKind::Computed { .. } => "Computed",
                ParameterKind::PerStageBlock { .. } => "PerStageBlock",
                ParameterKind::Expression { .. } => "Expression",
            };
        }
    }

    #[test]
    fn seasonal_constructor_sorts_and_dedups() {
        let input = vec![(3, 1.5), (1, 0.5), (1, 0.9), (2, 1.0)];
        let result = ParameterKind::new_seasonal(input);
        assert_eq!(
            result,
            ParameterKind::Seasonal {
                values: vec![(1, 0.5), (2, 1.0), (3, 1.5)]
            }
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn scalar_parameter_seasonal_serde_roundtrip() {
        let param = ScalarParameter {
            id: EntityId(7),
            name: "rho_acum_h1".to_string(),
            kind: ParameterKind::Seasonal {
                values: vec![(1, 0.5), (2, 1.0)],
            },
        };

        let json = serde_json::to_string(&param).unwrap();
        let deserialized: ScalarParameter = serde_json::from_str(&json).unwrap();
        assert_eq!(param, deserialized);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_constant_form() {
        let kind = ParameterKind::Constant { value: 3.6 };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(json, r#"{"kind":"constant","value":3.6}"#);
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_per_stage_form() {
        let kind = ParameterKind::PerStage {
            values: vec![1.0, 1.1, 0.9],
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"per_stage","values":[[0,1.0],[1,1.1],[2,0.9]]}"#
        );
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_seasonal_form() {
        let kind = ParameterKind::Seasonal {
            values: vec![(1, 0.5), (2, 1.5)],
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(json, r#"{"kind":"seasonal","values":[[1,0.5],[2,1.5]]}"#);
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_computed_form() {
        let kind = ParameterKind::Computed {
            computed_spec: ComputedParameter::EquivalentProductivity {
                hydro_id: EntityId(7),
            },
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"computed","computed_spec":{"tag":"equivalent_productivity","hydro_id":7}}"#
        );
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn computed_parameter_integrated_tags_serialize_to_snake_case() {
        let eq = ComputedParameter::IntegratedEquivalentProductivity {
            hydro_id: EntityId(3),
        };
        let json = serde_json::to_string(&eq).unwrap();
        assert_eq!(
            json,
            r#"{"tag":"integrated_equivalent_productivity","hydro_id":3}"#
        );
        assert_eq!(
            serde_json::from_str::<ComputedParameter>(&json).unwrap(),
            eq
        );

        let acum = ComputedParameter::IntegratedAccumulatedProductivity {
            hydro_id: EntityId(5),
        };
        let json = serde_json::to_string(&acum).unwrap();
        assert_eq!(
            json,
            r#"{"tag":"integrated_accumulated_productivity","hydro_id":5}"#
        );
        assert_eq!(
            serde_json::from_str::<ComputedParameter>(&json).unwrap(),
            acum
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn computed_parameter_max_stored_energy_serializes_to_snake_case() {
        let p = ComputedParameter::MaxStoredEnergy {
            hydro_id: EntityId(4),
        };
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(json, r#"{"tag":"max_stored_energy","hydro_id":4}"#);
        assert_eq!(serde_json::from_str::<ComputedParameter>(&json).unwrap(), p);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn load_computed_tags_round_trip_through_json() {
        let cases = [
            (
                ComputedParameter::LoadMeanMw {
                    load_id: EntityId(3),
                },
                r#"{"tag":"load_mean_mw","load_id":3}"#,
            ),
            (
                ComputedParameter::BusLoadMeanMw {
                    bus_id: EntityId(5),
                },
                r#"{"tag":"bus_load_mean_mw","bus_id":5}"#,
            ),
            (
                ComputedParameter::SystemLoadMeanMw,
                r#"{"tag":"system_load_mean_mw"}"#,
            ),
        ];
        for (parameter, expected) in cases {
            let json = serde_json::to_string(&parameter).unwrap();
            assert_eq!(json, expected);
            assert_eq!(
                serde_json::from_str::<ComputedParameter>(&json).unwrap(),
                parameter
            );
        }
    }

    #[test]
    fn only_the_hydro_variants_name_a_hydro() {
        assert_eq!(
            ComputedParameter::MaxStoredEnergy {
                hydro_id: EntityId(4),
            }
            .hydro_id(),
            Some(EntityId(4))
        );
        assert_eq!(
            ComputedParameter::LoadMeanMw {
                load_id: EntityId(4),
            }
            .hydro_id(),
            None
        );
        assert_eq!(
            ComputedParameter::BusLoadMeanMw {
                bus_id: EntityId(4),
            }
            .hydro_id(),
            None
        );
        assert_eq!(ComputedParameter::SystemLoadMeanMw.hydro_id(), None);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn computed_parameter_tags_serialize_to_their_pinned_json() {
        let eq = ComputedParameter::EquivalentProductivity {
            hydro_id: EntityId(7),
        };
        assert_eq!(
            serde_json::to_string(&eq).unwrap(),
            r#"{"tag":"equivalent_productivity","hydro_id":7}"#
        );
        let acum = ComputedParameter::AccumulatedProductivity {
            hydro_id: EntityId(7),
        };
        assert_eq!(
            serde_json::to_string(&acum).unwrap(),
            r#"{"tag":"accumulated_productivity","hydro_id":7}"#
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_per_stage_block_form() {
        let kind = ParameterKind::PerStageBlock {
            values: vec![(0, 0, 1.0), (1, 0, 2.0)],
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"per_stage_block","values":[[0,0,1.0],[1,0,2.0]]}"#
        );
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_serde_expression_form() {
        let kind = ParameterKind::Expression {
            expression: ScalarExpr::param(EntityId(1)) * ScalarExpr::param(EntityId(2)),
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"expression","expression":[{"param":1},{"param":2},"mul"]}"#
        );
        let roundtrip: ParameterKind = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, kind);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_expression_with_a_non_finite_literal_does_not_round_trip() {
        let kind = ParameterKind::Expression {
            expression: ScalarExpr::literal(f64::NAN),
        };
        let json = serde_json::to_string(&kind).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"expression","expression":[{"literal":null}]}"#
        );
        assert!(serde_json::from_str::<ParameterKind>(&json).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_rejects_a_malformed_expression_program() {
        for json in [
            r#"{"kind":"expression","expression":[]}"#,
            r#"{"kind":"expression","expression":["add"]}"#,
        ] {
            assert!(
                serde_json::from_str::<ParameterKind>(json).is_err(),
                "expected an error for {json}"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_per_stage_block_sorts_on_deserialize() {
        let json = r#"{"kind":"per_stage_block","values":[[1,0,2.0],[0,1,9.0],[0,0,1.0]]}"#;
        let parsed: ParameterKind = serde_json::from_str(json).unwrap();
        assert_eq!(
            parsed,
            ParameterKind::PerStageBlock {
                values: vec![(0, 0, 1.0), (0, 1, 9.0), (1, 0, 2.0)]
            }
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_per_stage_block_rejects_duplicate_pair_via_serde() {
        let json = r#"{"kind":"per_stage_block","values":[[0,0,1.0],[0,0,2.0]]}"#;
        let result: Result<ParameterKind, _> = serde_json::from_str(json);
        let err = result.expect_err("expected an error for duplicate (stage_id, block_id) pair");
        let msg = err.to_string();
        assert!(
            msg.contains("duplicate") && msg.contains("(0, 0)"),
            "error message must mention the duplicate pair; got: {err}"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_per_stage_rejects_non_contiguous_stage_ids() {
        let json = r#"{"kind":"per_stage","values":[[0,1.0],[2,0.9]]}"#;
        let result: Result<ParameterKind, _> = serde_json::from_str(json);
        assert!(
            result.is_err(),
            "expected an error for non-contiguous stage_ids, got: {result:?}"
        );
    }

    #[cfg(feature = "serde")]
    #[test]
    fn parameter_kind_seasonal_rejects_duplicate_season_id_via_serde() {
        let json = r#"{"kind":"seasonal","values":[[1,0.5],[1,0.9],[2,1.0]]}"#;
        let result: Result<ParameterKind, _> = serde_json::from_str(json);
        let err = result.expect_err("expected an error for duplicate season_id");
        assert!(
            err.to_string().contains("duplicate season_id 1"),
            "error message must mention the duplicate id; got: {err}"
        );
    }
}
